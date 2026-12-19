//! A bounded tenant catalog published with conditional object writes.
use super::*;
use bytes::Bytes;
use object_store::ObjectStore;
use s3v_objstore::{ConditionalState, ObjectCipher, SharedObjectCipher, Versioned};
use s3v_proto::IndexId;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{Cursor, Read},
    sync::Arc,
    time::Duration,
};
use zeroize::Zeroizing;

const KIND: &str = "catalog";
const VERSION: u32 = 1;
const CAS_ATTEMPTS: usize = 12;
#[cfg(test)]
const INITIALIZATION_RESUME_GRACE: Duration = Duration::from_secs(30);
const ACTIVATE_SHARD_CONCURRENCY: usize = 32;
// Bounds aggregate active, initializing, retiring, and deleted resources
// per tenant (accommodating multiple 512-shard indexes), alongside a strict
// conditional payload ceiling of `MAX_BATCH_BYTES - 16` in `ObjectCatalog::change`.
fn cas_retry_backoff(attempt: usize) -> Duration {
    let cap_ms = 1u64 << attempt.min(5);
    s3v_proto::full_jitter_duration(Duration::from_millis(cap_ms))
}

use s3v_format::TENANT_CATALOG_RESOURCE_LIMIT as MAX_TENANT_RESOURCES;
const MAX_RETAINED_RETIRED_RECEIPTS: usize = 64;
/// Exact conditional-storage payload ceiling (`MAX_BATCH_BYTES - 16 = 1_048_560` bytes),
/// reserving 16 bytes for `s3v_objstore::ConditionalState`'s anti-ABA nonce inside the
/// `MAX_BATCH_BYTES = 1 MiB` (`1_048_576` bytes) conditional envelope. Plain JSON payloads up to
/// `CATALOG_CAS_PAYLOAD_LIMIT` are emitted verbatim for rollback compatibility; larger catalogs
/// use `S3CZ\x01` zstd framing bounded by this same ceiling.
const CATALOG_CAS_PAYLOAD_LIMIT: usize = s3v_proto::MAX_BATCH_BYTES - 16;
const CATALOG_ZSTD_MAGIC: &[u8; 5] = b"S3CZ\x01";
const CATALOG_ZSTD_HEADER_BYTES: usize = CATALOG_ZSTD_MAGIC.len() + std::mem::size_of::<u32>();
const MAX_CATALOG_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;
const CATALOG_ZSTD_LEVEL: i32 = 3;

fn insert_retired_shard_receipt(
    deleted_indexes: &mut BTreeMap<String, DeletedIndex>,
    base_record: &IndexRecord,
    shard_id: &IndexId,
    pinned_bucket: Option<&str>,
    secondary_shard: bool,
) {
    let mut shard_record = base_record.clone();
    shard_record.id = shard_id.clone();
    shard_record.shard_ids.clear();
    shard_record.virtual_partition_map = None;
    shard_record.write_fence_epoch = 0;
    shard_record.last_committed_rebalance = None;
    if secondary_shard {
        // Retain full logical tags and filter metadata keys on the primary receipt only
        // so multi-shard secondary receipts cannot multiply them past the CAS byte cap.
        shard_record.tags.clear();
        shard_record.non_filterable_metadata_keys.clear();
    }
    if let Some(bucket_name) = pinned_bucket {
        shard_record.shard_buckets = vec![bucket_name.to_owned()];
    } else {
        shard_record.shard_buckets.clear();
    }
    deleted_indexes.insert(
        shard_id.index.clone(),
        DeletedIndex {
            record: shard_record,
            cleanup_pending: true,
            secondary_shard,
            retired_revision: 0,
        },
    );
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn serialize_token_key<S>(
    key: &Zeroizing<[u8; 32]>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: Serializer,
{
    <[u8; 32]>::serialize(&**key, serializer)
}

fn deserialize_token_key<'de, D>(
    deserializer: D,
) -> std::result::Result<Zeroizing<[u8; 32]>, D::Error>
where
    D: Deserializer<'de>,
{
    <[u8; 32]>::deserialize(deserializer).map(Zeroizing::new)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogState {
    version: u32,
    tenant: String,
    revision: u64,
    #[serde(
        serialize_with = "serialize_token_key",
        deserialize_with = "deserialize_token_key"
    )]
    token_key: Zeroizing<[u8; 32]>,
    buckets: BTreeMap<String, StoredBucket>,
    deleted_buckets: BTreeMap<String, BucketRecord>,
    deleted_indexes: BTreeMap<String, DeletedIndex>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredBucket {
    record: BucketRecord,
    indexes: BTreeMap<String, CatalogIndex>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogIndex {
    record: IndexRecord,
    phase: IndexPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_rebalance: Option<PendingRebalance>,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum IndexPhase {
    Initializing,
    Active,
    Retiring,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeletedIndex {
    record: IndexRecord,
    cleanup_pending: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    secondary_shard: bool,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    retired_revision: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryCatalogResource {
    pub record: IndexRecord,
    pub retired: bool,
    pub cleanup_pending: bool,
}

/// All durable catalog resource observations from one authenticated state read.
/// Pagination key material is deliberately absent from this recovery view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryCatalogSnapshot {
    pub resources: Vec<RecoveryCatalogResource>,
    pub sha256: String,
}

impl CatalogState {
    fn empty(tenant: &str) -> CatalogResult<Self> {
        Ok(Self {
            version: VERSION,
            tenant: tenant.into(),
            revision: 0,
            token_key: generate_token_key()?,
            buckets: BTreeMap::new(),
            deleted_buckets: BTreeMap::new(),
            deleted_indexes: BTreeMap::new(),
        })
    }

    // Count active reservations and receipts against one budget, so retiring a
    // name replaces its reservation with a receipt even at the resource limit.
    fn resource_count(&self) -> usize {
        self.buckets.len()
            + self.deleted_buckets.len()
            + self.deleted_indexes.len()
            + self
                .buckets
                .values()
                .map(|b| {
                    b.indexes.len()
                        + b.indexes
                            .values()
                            .filter_map(|idx| {
                                idx.pending_rebalance
                                    .as_ref()
                                    .map(|p| p.staged_shard_ids.len())
                            })
                            .sum::<usize>()
                })
                .sum::<usize>()
    }

    fn compact_retired_receipts(&mut self, max_drained: usize) {
        let drained_count = self
            .deleted_indexes
            .values()
            .filter(|entry| !entry.cleanup_pending)
            .count();
        if drained_count <= max_drained {
            return;
        }
        let mut drained: Vec<(u64, String)> = self
            .deleted_indexes
            .iter()
            .filter(|(_, entry)| !entry.cleanup_pending)
            .map(|(id, entry)| (entry.retired_revision, id.clone()))
            .collect();
        drained.sort();
        for (_, id) in drained.into_iter().take(drained_count - max_drained) {
            self.deleted_indexes.remove(&id);
        }
    }

    fn require_capacity(&mut self, additional: usize) -> CatalogResult<()> {
        if self.resource_count().saturating_add(additional) > MAX_TENANT_RESOURCES {
            self.compact_retired_receipts(0);
        }
        if self.resource_count().saturating_add(additional) > MAX_TENANT_RESOURCES {
            return Err(CatalogError::Capacity);
        }
        Ok(())
    }

    fn index(&self, bucket: &str, name: &str) -> CatalogResult<&CatalogIndex> {
        self.buckets
            .get(bucket)
            .and_then(|b| b.indexes.get(name))
            .ok_or(CatalogError::NotFound)
    }

    fn encode_cas_payload(&self) -> CatalogResult<Bytes> {
        let encoded = serde_json::to_vec(self).map_err(|_| CatalogError::Corrupt)?;
        if encoded.len() <= CATALOG_CAS_PAYLOAD_LIMIT {
            return Ok(Bytes::from(encoded));
        }
        if encoded.len() > MAX_CATALOG_UNCOMPRESSED_BYTES {
            return Err(CatalogError::Capacity);
        }
        let uncompressed_len = u32::try_from(encoded.len()).map_err(|_| CatalogError::Capacity)?;
        let compressed = zstd::bulk::compress(&encoded, CATALOG_ZSTD_LEVEL)
            .map_err(|_| CatalogError::Corrupt)?;
        let mut framed = Vec::with_capacity(CATALOG_ZSTD_HEADER_BYTES + compressed.len());
        framed.extend_from_slice(CATALOG_ZSTD_MAGIC);
        framed.extend_from_slice(&uncompressed_len.to_le_bytes());
        framed.extend_from_slice(&compressed);
        if framed.len() > CATALOG_CAS_PAYLOAD_LIMIT {
            return Err(CatalogError::Capacity);
        }
        Ok(Bytes::from(framed))
    }

    fn validate_invariants(&self, tenant: &str) -> CatalogResult<()> {
        if self.version != VERSION
            || self.tenant != tenant
            || self.revision == 0
            || self.resource_count() > MAX_TENANT_RESOURCES
            || self.buckets.len() > MAX_CATALOG_ITEMS
        {
            return Err(CatalogError::Corrupt);
        }
        let mut ids = BTreeSet::new();
        for (name, bucket) in &self.buckets {
            if bucket.record.name != *name
                || validate_bucket_name(name).is_err()
                || uuid_valid(&bucket.record.id).is_err()
                || !ids.insert(&bucket.record.id)
                || bucket.indexes.len() > MAX_CATALOG_ITEMS
                || bucket
                    .record
                    .policy
                    .as_deref()
                    .is_some_and(|p| validate_bucket_policy(p).is_err())
                || (!bucket.record.tags.is_empty() && validate_tags(&bucket.record.tags).is_err())
            {
                return Err(CatalogError::Corrupt);
            }
            for (index_name, index) in &bucket.indexes {
                if index.record.bucket != *name
                    || index.record.name != *index_name
                    || !ids.insert(&index.record.id.index)
                {
                    return Err(CatalogError::Corrupt);
                }
                inventory_record(&index.record, tenant)?;
                for shard in index.record.effective_shards().iter().skip(1) {
                    if !ids.insert(&shard.index) {
                        return Err(CatalogError::Corrupt);
                    }
                }
                if let Some(pending) = &index.pending_rebalance {
                    validate_pending_rebalance(tenant, index, pending, &mut ids)?;
                }
            }
        }
        for (id, bucket) in &self.deleted_buckets {
            if bucket.id != *id
                || !ids.insert(id)
                || uuid_valid(id).is_err()
                || validate_bucket_name(&bucket.name).is_err()
            {
                return Err(CatalogError::Corrupt);
            }
        }
        for (id, index) in &self.deleted_indexes {
            if index.record.id.index != *id || !ids.insert(id) {
                return Err(CatalogError::Corrupt);
            }
            inventory_record(&index.record, tenant)?;
        }
        Ok(())
    }

    fn decode(tenant: &str, bytes: &[u8]) -> CatalogResult<Self> {
        let state: Self = if bytes.starts_with(b"{") {
            serde_json::from_slice(bytes).map_err(|_| CatalogError::Corrupt)?
        } else if bytes.starts_with(CATALOG_ZSTD_MAGIC) {
            if bytes.len() <= CATALOG_ZSTD_HEADER_BYTES {
                return Err(CatalogError::Corrupt);
            }
            let len_bytes: [u8; 4] = bytes[CATALOG_ZSTD_MAGIC.len()..CATALOG_ZSTD_HEADER_BYTES]
                .try_into()
                .map_err(|_| CatalogError::Corrupt)?;
            let uncompressed_len = u32::from_le_bytes(len_bytes) as usize;
            if uncompressed_len == 0 || uncompressed_len > MAX_CATALOG_UNCOMPRESSED_BYTES {
                return Err(CatalogError::Corrupt);
            }
            let compressed = &bytes[CATALOG_ZSTD_HEADER_BYTES..];
            let decoder = zstd::stream::read::Decoder::new(Cursor::new(compressed))
                .map_err(|_| CatalogError::Corrupt)?
                .single_frame();
            let mut decompressed = Vec::with_capacity(uncompressed_len);
            let mut limited = decoder.take((uncompressed_len + 1) as u64);
            limited
                .read_to_end(&mut decompressed)
                .map_err(|_| CatalogError::Corrupt)?;
            if decompressed.len() != uncompressed_len || !decompressed.starts_with(b"{") {
                return Err(CatalogError::Corrupt);
            }
            let mut reader = limited.into_inner().finish();
            let mut trailing = [0u8; 1];
            if reader
                .read(&mut trailing)
                .map_err(|_| CatalogError::Corrupt)?
                != 0
            {
                return Err(CatalogError::Corrupt);
            }
            serde_json::from_slice(&decompressed).map_err(|_| CatalogError::Corrupt)?
        } else {
            return Err(CatalogError::Corrupt);
        };
        state.validate_invariants(tenant)?;
        Ok(state)
    }

    fn page<'a, T: Clone + 'a>(
        &self,
        items: impl Iterator<Item = (&'a str, &'a T)>,
        request: ListRequest<'_>,
        hash: &[u8; 32],
        clock: &dyn s3v_commit::Clock,
    ) -> CatalogResult<Page<T>> {
        let now_ms = clock_now(clock)?;
        let cursor = resume_expiring(
            &self.token_key,
            self.revision,
            hash,
            request.next_token,
            now_ms,
        )?;
        // A continuation inherits this deadline. Failed or repeated reads
        // cannot renew it, including after the catalog process reopens.
        let expires_at_ms = match &cursor {
            Some(cursor) => cursor.expires_at_ms,
            None => now_ms
                .checked_add(LISTING_TTL_MS)
                .ok_or(CatalogError::Capacity)?,
        };
        let after = cursor.map(|cursor| cursor.after);
        let mut rows: Vec<_> = items
            .filter(|(name, _)| {
                name.starts_with(request.prefix)
                    && after.as_ref().is_none_or(|after| *name > after.as_str())
            })
            .take(request.max_results + 1)
            .collect();
        let next_token = if rows.len() > request.max_results {
            rows.pop();
            rows.last()
                .map(|(name, _)| {
                    token_at(&self.token_key, self.revision, hash, name, expires_at_ms)
                })
                .transpose()?
        } else {
            None
        };
        Ok(Page {
            items: rows.into_iter().map(|(_, value)| value.clone()).collect(),
            next_token,
        })
    }
}

pub type TenantBucketPoolResolver = Arc<dyn Fn(&str) -> Vec<String> + Send + Sync>;
pub type PlacementObserver = Arc<dyn Fn(&IndexRecord) + Send + Sync>;

pub struct ObjectCatalog {
    state: ConditionalState,
    metadata: Arc<dyn CatalogMetadata>,
    namespace: String,
    clock: Arc<dyn s3v_commit::Clock>,
    bucket_pool: Vec<String>,
    tenant_bucket_pools: Option<TenantBucketPoolResolver>,
    placement_observer: Option<PlacementObserver>,
}

fn clock_now(clock: &dyn s3v_commit::Clock) -> CatalogResult<u64> {
    clock
        .now_ms()
        .map_err(|error| metadata_error(Box::new(error)))
}

enum Change<T> {
    Store(T),
    Unchanged(T),
}

impl ObjectCatalog {
    pub fn new(
        backend: Arc<dyn ObjectStore>,
        namespace: &str,
        codec: Option<Arc<dyn ObjectCipher>>,
        metadata: Arc<dyn CatalogMetadata>,
    ) -> s3v_objstore::Result<Self> {
        Ok(Self {
            state: ConditionalState::new(
                backend,
                namespace,
                codec.map(|codec| Arc::new(SharedObjectCipher(codec))),
            )?,
            metadata,
            namespace: namespace.into(),
            clock: Arc::new(s3v_commit::SystemClock),
            bucket_pool: Vec::new(),
            tenant_bucket_pools: None,
            placement_observer: None,
        })
    }

    /// Attach a static physical bucket pool used to pin shard placements on index creation.
    pub fn with_bucket_pool(mut self, buckets: Vec<String>) -> Self {
        self.bucket_pool = buckets;
        self
    }

    /// Attach a per-tenant bucket-pool resolver overriding the static pool when non-empty.
    pub fn with_tenant_bucket_pools(mut self, resolver: TenantBucketPoolResolver) -> Self {
        self.tenant_bucket_pools = Some(resolver);
        self
    }

    /// Register an observer notified whenever pinned `IndexRecord` placements are loaded or stored.
    pub fn with_placement_observer(mut self, observer: PlacementObserver) -> Self {
        self.placement_observer = Some(observer);
        self
    }

    fn resolve_bucket_pool(&self, tenant: &str) -> Vec<String> {
        if let Some(resolver) = &self.tenant_bucket_pools {
            let pool = resolver(tenant);
            if !pool.is_empty() {
                return pool;
            }
        }
        self.bucket_pool.clone()
    }

    fn observe_record(&self, record: &IndexRecord) {
        if let Some(observer) = &self.placement_observer
            && !record.shard_buckets.is_empty()
        {
            observer(record);
        }
    }

    fn observe_state(&self, state: &CatalogState) {
        let Some(observer) = &self.placement_observer else {
            return;
        };
        for bucket in state.buckets.values() {
            for index in bucket.indexes.values() {
                if !index.record.shard_buckets.is_empty() {
                    observer(&index.record);
                }
                if let Some(pending) = &index.pending_rebalance
                    && let Some(staged_rec) = staged_observation_record(
                        &index.record,
                        &pending.staged_shard_ids,
                        &pending.staged_shard_buckets,
                    )
                {
                    observer(&staged_rec);
                }
            }
        }
        for deleted in state.deleted_indexes.values() {
            if deleted.cleanup_pending && !deleted.record.shard_buckets.is_empty() {
                observer(&deleted.record);
            }
        }
    }

    pub fn with_shared_coordination_operations(
        mut self,
        operations: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        self.state = self.state.with_shared_operations(operations);
        self
    }

    pub fn with_shared_conditional_budget(
        mut self,
        budget: &s3v_objstore::ConditionalOperationBudget,
    ) -> Self {
        self.state = self.state.with_shared_conditional_budget(budget);
        self
    }

    pub fn coordination_operation_budget(&self) -> Arc<tokio::sync::Semaphore> {
        self.state.shared_operation_budget()
    }

    pub fn conditional_budget(&self) -> s3v_objstore::ConditionalOperationBudget {
        self.state.conditional_budget()
    }

    pub fn with_clock(mut self, clock: Arc<dyn s3v_commit::Clock>) -> Self {
        self.clock = clock;
        self
    }

    pub fn with_spaces_etags(mut self, enabled: bool) -> Self {
        self.state = self.state.with_spaces_etags(enabled);
        self
    }

    pub fn with_read_backend(mut self, read_backend: Arc<dyn ObjectStore>) -> Self {
        self.state = self.state.with_read_backend(read_backend);
        self
    }

    /// Retry a bounded number of delete fences left by interrupted requests.
    pub async fn resume_retirements(&self, tenant: &str, limit: usize) -> CatalogResult<usize> {
        let state = self.read(tenant).await?;
        let pending = state
            .buckets
            .values()
            .flat_map(|bucket| bucket.indexes.values())
            .filter(|index| index.phase == IndexPhase::Retiring)
            .take(limit.min(MAX_PAGE_SIZE));
        let mut resumed = 0;
        let mut first_error = None;
        for index in pending {
            let record = &index.record;
            match self
                .guarded_delete_index(tenant, &record.bucket, &record.name, &record.id)
                .await
            {
                Ok(()) => resumed += 1,
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        first_error.map_or(Ok(resumed), Err)
    }

    /// Finish bounded reservations after a process exited during creation.
    pub async fn resume_initializations(&self, tenant: &str, limit: usize) -> CatalogResult<usize> {
        self.resume_initializations_with_grace(tenant, limit, Duration::ZERO)
            .await
    }

    /// Finish bounded reservations that are at least `min_age` old, skipping fresh in-flight creates.
    pub async fn resume_initializations_with_grace(
        &self,
        tenant: &str,
        limit: usize,
        min_age: Duration,
    ) -> CatalogResult<usize> {
        let min_age_ms = u64::try_from(min_age.as_millis()).unwrap_or(u64::MAX);
        let now_ms = if min_age_ms > 0 {
            Some(clock_now(self.clock.as_ref())?)
        } else {
            None
        };
        let state = self.read(tenant).await?;
        let pending = state
            .buckets
            .values()
            .flat_map(|bucket| bucket.indexes.values())
            .filter(|index| {
                index.phase == IndexPhase::Initializing
                    && now_ms.is_none_or(|now| {
                        now.saturating_sub(index.record.created_at_ms) >= min_age_ms
                    })
            })
            .take(limit.min(MAX_PAGE_SIZE));
        let mut resumed = 0;
        let mut first_error = None;
        for index in pending {
            // A concurrent create may activate this reservation, allowing an
            // independent deletion before this worker next reads the head.
            match self.activate_index(&index.record).await {
                Ok(_) => resumed += 1,
                Err(CatalogError::Conflict | CatalogError::NotFound) => {}
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        first_error.map_or(Ok(resumed), Err)
    }

    async fn activate_shards(
        metadata: &Arc<dyn CatalogMetadata>,
        shards: &[IndexId],
        schema: &IndexSchema,
    ) -> CatalogResult<()> {
        if shards.is_empty() {
            return Ok(());
        }
        if shards.len() == 1 {
            metadata
                .create_index(&shards[0], schema)
                .await
                .map_err(metadata_error)?;
            return Ok(());
        }
        let permits = Arc::new(tokio::sync::Semaphore::new(ACTIVATE_SHARD_CONCURRENCY));
        let mut tasks = tokio::task::JoinSet::new();
        for shard_id in shards {
            let permit = Arc::clone(&permits)
                .acquire_owned()
                .await
                .map_err(|_| CatalogError::Conflict)?;
            let metadata = Arc::clone(metadata);
            let shard_id = shard_id.clone();
            let schema = schema.clone();
            tasks.spawn(async move {
                let _permit = permit;
                metadata.create_index(&shard_id, &schema).await
            });
        }
        while let Some(joined) = tasks.join_next().await {
            match joined {
                Ok(result) => result.map_err(metadata_error)?,
                Err(_) => {
                    tasks.abort_all();
                    return Err(CatalogError::Conflict);
                }
            }
        }
        Ok(())
    }

    async fn pending_matches_rebalance_epoch(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        expected_executor_epoch: u64,
    ) -> CatalogResult<bool> {
        let state = self.read(tenant).await?;
        let Some(index) = state.buckets.get(bucket).and_then(|b| b.indexes.get(name)) else {
            return Ok(false);
        };
        if index.phase != IndexPhase::Active {
            return Ok(false);
        }
        Ok(index.pending_rebalance.as_ref().is_some_and(|pending| {
            matches!(
                pending.phase,
                PendingRebalancePhase::Staging | PendingRebalancePhase::CuttingOver
            ) && pending.expected_map_version == expected_map_version
                && pending.fencing_token == fencing_token
                && pending.executor_epoch == expected_executor_epoch
        }))
    }

    fn shard_referenced_by_live_or_pending(state: &CatalogState, shard_id: &IndexId) -> bool {
        state.buckets.values().any(|bucket| {
            bucket.indexes.values().any(|index| {
                index.record.effective_shards().contains(shard_id)
                    || index
                        .pending_rebalance
                        .as_ref()
                        .is_some_and(|pending| pending.staged_shard_ids.contains(shard_id))
            })
        })
    }

    /// Ensure an aborted or orphaned shard has a durable closed tombstone in metadata so delayed
    /// `create_index` retries from crashed workers cannot activate it later.
    async fn ensure_shard_closed_tombstone(
        &self,
        shard_id: &IndexId,
        schema: &IndexSchema,
    ) -> CatalogResult<()> {
        match self
            .metadata
            .retire_resource(shard_id)
            .await
            .map_err(metadata_error)
        {
            Ok(_) => return Ok(()),
            Err(CatalogError::NotFound) => {}
            Err(err) => return Err(err),
        }
        match self
            .metadata
            .create_index(shard_id, schema)
            .await
            .map_err(metadata_error)
        {
            Ok(()) | Err(CatalogError::Conflict | CatalogError::NotFound) => {}
            Err(err) => return Err(err),
        }
        self.metadata
            .retire_resource(shard_id)
            .await
            .map_err(metadata_error)?;
        Ok(())
    }

    async fn ensure_orphan_staged_shard_retired(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        shard_id: &IndexId,
        shard_bucket: Option<&str>,
    ) -> CatalogResult<()> {
        let authorized = self
            .change(tenant, |state| {
                if Self::shard_referenced_by_live_or_pending(state, shard_id) {
                    return Ok(Change::Unchanged(false));
                }
                let Some(index) = state.buckets.get(bucket).and_then(|b| b.indexes.get(name))
                else {
                    return Ok(Change::Unchanged(true));
                };
                if state
                    .deleted_indexes
                    .iter()
                    .any(|(_, retired)| &retired.record.id == shard_id)
                {
                    return Ok(Change::Unchanged(true));
                }
                let base_record = index.record.clone();
                insert_retired_shard_receipt(
                    &mut state.deleted_indexes,
                    &base_record,
                    shard_id,
                    shard_bucket,
                    true,
                );
                Ok(Change::Store(true))
            })
            .await?;
        if !authorized {
            return Ok(());
        }
        match self.metadata.retire_resource(shard_id).await {
            Ok(_) => Ok(()),
            Err(err) => {
                let mapped = metadata_error(err);
                if matches!(mapped, CatalogError::NotFound) {
                    Ok(())
                } else {
                    Err(mapped)
                }
            }
        }
    }

    async fn retire_orphan_staged_shards(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        activated: &[(IndexId, Option<&str>)],
    ) -> CatalogResult<()> {
        for (created_id, created_bucket) in activated {
            self.ensure_orphan_staged_shard_retired(
                tenant,
                bucket,
                name,
                created_id,
                *created_bucket,
            )
            .await?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn activate_staged_shards_checked(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        expected_executor_epoch: u64,
        shards: &[IndexId],
        shard_buckets: &[String],
        schema: &IndexSchema,
    ) -> CatalogResult<()> {
        let mut activated: Vec<(IndexId, Option<&str>)> = Vec::with_capacity(shards.len());
        for (pos, shard_id) in shards.iter().enumerate() {
            let shard_bucket = shard_buckets.get(pos).map(String::as_str);
            if !self
                .pending_matches_rebalance_epoch(
                    tenant,
                    bucket,
                    name,
                    expected_map_version,
                    fencing_token,
                    expected_executor_epoch,
                )
                .await?
            {
                self.retire_orphan_staged_shards(tenant, bucket, name, &activated)
                    .await?;
                return Err(CatalogError::Conflict);
            }
            if let Err(err) = self
                .metadata
                .create_index(shard_id, schema)
                .await
                .map_err(metadata_error)
            {
                if !self
                    .pending_matches_rebalance_epoch(
                        tenant,
                        bucket,
                        name,
                        expected_map_version,
                        fencing_token,
                        expected_executor_epoch,
                    )
                    .await?
                {
                    self.retire_orphan_staged_shards(tenant, bucket, name, &activated)
                        .await?;
                    return Err(CatalogError::Conflict);
                }
                return Err(err);
            }
            activated.push((shard_id.clone(), shard_bucket));
            if !self
                .pending_matches_rebalance_epoch(
                    tenant,
                    bucket,
                    name,
                    expected_map_version,
                    fencing_token,
                    expected_executor_epoch,
                )
                .await?
            {
                self.retire_orphan_staged_shards(tenant, bucket, name, &activated)
                    .await?;
                return Err(CatalogError::Conflict);
            }
        }
        Ok(())
    }

    async fn activate_index(&self, record: &IndexRecord) -> CatalogResult<IndexRecord> {
        self.observe_record(record);
        Self::activate_shards(&self.metadata, record.effective_shards(), &record.schema).await?;
        self.change(&record.id.tenant, |state| {
            let index = state
                .buckets
                .get_mut(&record.bucket)
                .and_then(|b| b.indexes.get_mut(&record.name))
                .ok_or(CatalogError::Conflict)?;
            if index.record.id != record.id || index.phase == IndexPhase::Retiring {
                return Err(CatalogError::Conflict);
            }
            if index.phase == IndexPhase::Active {
                return Ok(Change::Unchanged(record.clone()));
            }
            index.phase = IndexPhase::Active;
            Ok(Change::Store(record.clone()))
        })
        .await
    }

    fn key(tenant: &str) -> CatalogResult<IndexId> {
        validate_tenant(tenant)?;
        Ok(IndexId {
            tenant: tenant.into(),
            index: KIND.into(),
        })
    }

    async fn load(&self, id: &IndexId) -> CatalogResult<(CatalogState, Option<Versioned>)> {
        let prior = self
            .state
            .read(id, KIND)
            .await
            .map_err(|error| metadata_error(Box::new(error)))?;
        let state = match &prior {
            Some(entry) => CatalogState::decode(&id.tenant, &entry.bytes)?,
            None => CatalogState::empty(&id.tenant)?,
        };
        self.observe_state(&state);
        Ok((state, prior))
    }

    async fn read(&self, tenant: &str) -> CatalogResult<CatalogState> {
        Ok(self.load(&Self::key(tenant)?).await?.0)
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
        self.create_index_with_shard_options(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
            shard_count,
            None,
            shard_routing,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn create_index_with_shard_options(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: usize,
        virtual_partitions: Option<usize>,
        shard_routing: ShardRouting,
    ) -> CatalogResult<IndexRecord> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        schema_valid(schema)?;
        validate_non_filterable_metadata_keys(&non_filterable_metadata_keys)?;
        validate_shard_count(shard_count)?;
        let effective_shards = shard_count.max(1);
        let virtual_partition_map = match virtual_partitions {
            Some(vp_count) => Some(
                VirtualPartitionMap::uniform(effective_shards, vp_count, shard_routing)
                    .map_err(CatalogError::Invalid)?,
            ),
            None => None,
        };
        let pool = self.resolve_bucket_pool(tenant);
        let (record, phase) = self
            .change(tenant, |state| {
                let b = state.buckets.get(bucket).ok_or(CatalogError::NotFound)?;
                if let Some(existing) = b.indexes.get(name) {
                    if existing.phase == IndexPhase::Retiring
                        || existing.record.schema != *schema
                        || existing.record.non_filterable_metadata_keys
                            != non_filterable_metadata_keys
                        || existing.record.shard_count() != effective_shards
                        || existing.record.shard_routing != shard_routing
                        || existing.record.virtual_partition_map != virtual_partition_map
                    {
                        return Err(CatalogError::Conflict);
                    }
                    return Ok(Change::Unchanged((existing.record.clone(), existing.phase)));
                }
                state.require_capacity(effective_shards)?;
                let b = state.buckets.get_mut(bucket).ok_or(CatalogError::Corrupt)?;
                if b.indexes.len() >= MAX_CATALOG_ITEMS {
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
                    let ids = Self::balanced_shard_ids(tenant, effective_shards);
                    (ids[0].clone(), ids)
                };
                let shard_buckets = if pool.len() > 1 {
                    let targets = if shard_ids.is_empty() {
                        std::slice::from_ref(&id)
                    } else {
                        shard_ids.as_slice()
                    };
                    assign_shard_buckets(&pool, targets)
                } else {
                    Vec::new()
                };
                let record = IndexRecord {
                    bucket: bucket.into(),
                    name: name.into(),
                    id,
                    shard_ids,
                    shard_buckets,
                    shard_routing,
                    virtual_partition_map: virtual_partition_map.clone(),
                    write_fence_epoch: u64::from(virtual_partition_map.is_some()),
                    last_committed_rebalance: None,
                    schema: schema.clone(),
                    created_at_ms: clock_now(self.clock.as_ref())
                        .map_err(|error| metadata_error(Box::new(error)))?,
                    non_filterable_metadata_keys: non_filterable_metadata_keys.clone(),
                    tags: BTreeMap::new(),
                };
                b.indexes.insert(
                    name.into(),
                    CatalogIndex {
                        record: record.clone(),
                        phase: IndexPhase::Initializing,
                        pending_rebalance: None,
                    },
                );
                Ok(Change::Store((record, IndexPhase::Initializing)))
            })
            .await?;
        self.observe_record(&record);
        if phase == IndexPhase::Active {
            return Ok(record);
        }
        self.activate_index(&record).await
    }

    /// Deterministically balances generated shard IDs uniformly across power-of-2 bucket pools.
    pub fn balanced_shard_ids(tenant: &str, count: usize) -> Vec<IndexId> {
        let stride = count.max(1).next_power_of_two().min(64);
        let mut ids = Vec::with_capacity(count);
        let mut seen = BTreeSet::new();
        for shard_idx in 0..count {
            let target = shard_idx % stride;
            let index = loop {
                let candidate = uuid::Uuid::new_v4().simple().to_string();
                if s3v_format::bucket_index_for_index(&candidate, stride) == target
                    && seen.insert(candidate.clone())
                {
                    break candidate;
                }
            };
            ids.push(IndexId {
                tenant: tenant.into(),
                index,
            });
        }
        ids
    }

    /// Read hidden reservations and completed retirement history without
    /// invoking recovery, initialization, metadata retirement, or pagination.
    pub async fn recovery_snapshot(&self, tenant: &str) -> CatalogResult<RecoveryCatalogSnapshot> {
        let state = self.read(tenant).await?;
        let mut resources = BTreeMap::new();
        for bucket in state.buckets.values() {
            for index in bucket.indexes.values() {
                let (retired, cleanup_pending) = match index.phase {
                    IndexPhase::Active => (false, false),
                    IndexPhase::Retiring => (true, true),
                    IndexPhase::Initializing => return Err(CatalogError::Conflict),
                };
                let resource = RecoveryCatalogResource {
                    record: index.record.clone(),
                    retired,
                    cleanup_pending,
                };
                if resources
                    .insert(resource.record.id.index.clone(), resource)
                    .is_some()
                {
                    return Err(CatalogError::Corrupt);
                }
            }
        }
        for index in state.deleted_indexes.values() {
            let resource = RecoveryCatalogResource {
                record: index.record.clone(),
                retired: true,
                cleanup_pending: index.cleanup_pending,
            };
            if resources
                .insert(resource.record.id.index.clone(), resource)
                .is_some()
            {
                return Err(CatalogError::Corrupt);
            }
        }
        // An absent tenant has only a transient pagination key, generated by
        // `read`. Key material must not leak into the digest or destabilize an
        // otherwise unchanged empty tenant across processes/reopens.
        let digest = Sha256::digest(
            serde_json::to_vec(&serde_json::json!({
                "version": state.version,
                "tenant": tenant,
                "revision": state.revision,
                "buckets": &state.buckets,
                "deleted_buckets": &state.deleted_buckets,
                "deleted_indexes": &state.deleted_indexes,
            }))
            .map_err(|_| CatalogError::Corrupt)?,
        );
        Ok(RecoveryCatalogSnapshot {
            resources: resources.into_values().collect(),
            sha256: s3v_format::encode_hex_lower(&digest),
        })
    }

    /// The closure changes catalog data only. Any engine operation takes place
    /// after the resulting reservation is durable and before a separate CAS.
    async fn change<T>(
        &self,
        tenant: &str,
        mut update: impl FnMut(&mut CatalogState) -> CatalogResult<Change<T>> + Send,
    ) -> CatalogResult<T>
    where
        T: Send,
    {
        let id = Self::key(tenant)?;
        for attempt in 0..CAS_ATTEMPTS {
            let (mut state, prior) = self.load(&id).await?;
            let result = match update(&mut state)? {
                Change::Store(result) => result,
                Change::Unchanged(result) => return Ok(result),
            };
            state.revision = next_revision(state.revision)?;
            state.validate_invariants(tenant)?;
            let data = state.encode_cas_payload()?;
            if self
                .state
                .write(&id, KIND, prior.as_ref(), data)
                .await
                .map_err(|error| metadata_error(Box::new(error)))?
            {
                self.observe_state(&state);
                return Ok(result);
            }
            tokio::time::sleep(cas_retry_backoff(attempt)).await;
        }
        // No attempt published and the request may be retried.
        Err(CatalogError::Dependency(Box::new(CommitError::Dependency(
            "catalog write contention".into(),
        ))))
    }
}

#[async_trait]
impl Catalog for ObjectCatalog {
    async fn create_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
        validate_bucket_name(name)?;
        self.change(tenant, |state| {
            if let Some(prior) = state.buckets.get(name) {
                return Ok(Change::Unchanged(prior.record.clone()));
            }
            state.require_capacity(1)?;
            if state.buckets.len() >= MAX_CATALOG_ITEMS {
                return Err(CatalogError::Capacity);
            }
            let record = BucketRecord {
                name: name.into(),
                id: uuid::Uuid::new_v4().simple().to_string(),
                created_at_ms: clock_now(self.clock.as_ref())
                    .map_err(|error| metadata_error(Box::new(error)))?,
                policy: None,
                tags: BTreeMap::new(),
            };
            state.buckets.insert(
                name.into(),
                StoredBucket {
                    record: record.clone(),
                    indexes: BTreeMap::new(),
                },
            );
            Ok(Change::Store(record))
        })
        .await
    }

    async fn get_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
        validate_bucket_name(name)?;
        self.read(tenant)
            .await?
            .buckets
            .remove(name)
            .map(|bucket| bucket.record)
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
        list_valid(request, false)?;
        let state = self.read(tenant).await?;
        let hash = scoped_bucket_list_scope(&self.namespace, tenant, request.prefix, filter);
        state.page(
            state
                .buckets
                .iter()
                .filter(|(name, _)| filter.matches(name))
                .map(|(name, b)| (name.as_str(), &b.record)),
            request,
            &hash,
            self.clock.as_ref(),
        )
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

    #[allow(clippy::too_many_arguments)]
    async fn create_sharded_index_with_virtual_partitions(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: usize,
        virtual_partitions: usize,
        shard_routing: ShardRouting,
    ) -> CatalogResult<IndexRecord> {
        self.create_index_with_shard_options(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
            shard_count,
            Some(virtual_partitions),
            shard_routing,
        )
        .await
    }

    async fn prepare_index_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        plan: &RebalancePlan,
    ) -> CatalogResult<RebalanceStaging> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        if fencing_token.is_empty() || fencing_token.len() > 256 {
            return Err(CatalogError::Invalid(
                "rebalance fencing_token must be 1..=256 characters".into(),
            ));
        }
        plan.validate().map_err(CatalogError::Invalid)?;
        let pool = self.resolve_bucket_pool(tenant);

        let (staging, takeover_fence) = self
            .change(tenant, |state| {
                let existing = state.index(bucket, name)?;
                if existing.phase != IndexPhase::Active {
                    return Err(CatalogError::Conflict);
                }
                let Some(cur_map) = &existing.record.virtual_partition_map else {
                    return Err(CatalogError::Conflict);
                };
                if cur_map.map_version() != expected_map_version {
                    return Err(CatalogError::Conflict);
                }
                if existing.pending_rebalance.is_some() {
                    let existing = state
                        .buckets
                        .get_mut(bucket)
                        .and_then(|b| b.indexes.get_mut(name))
                        .ok_or(CatalogError::Corrupt)?;
                    let cur_shards = existing.record.effective_shards().to_vec();
                    let pending = existing
                        .pending_rebalance
                        .as_mut()
                        .ok_or(CatalogError::Corrupt)?;
                    if pending.phase == PendingRebalancePhase::Staging
                        && pending.fencing_token == fencing_token
                        && pending.expected_map_version == expected_map_version
                        && pending.plan == *plan
                    {
                        // Takeover / resume: advance durable fence barrier strictly past any
                        // prior executor and client write epoch so a paused copy worker is
                        // durably fenced out before the resuming executor proceeds.
                        let fence_barrier = pending
                            .executor_epoch
                            .max(existing.record.write_fence_epoch)
                            .max(pending.cutover_fence_epoch)
                            .saturating_add(1);
                        let new_client_epoch = fence_barrier.saturating_add(1);
                        let new_exec_epoch = fence_barrier.saturating_add(2);
                        existing.record.write_fence_epoch = new_client_epoch;
                        pending.executor_epoch = new_exec_epoch;
                        pending.cutover_fence_epoch = 0;

                        let mut target_shards = cur_shards.clone();
                        target_shards.extend(pending.staged_shard_ids.iter().cloned());
                        let mut fenced_targets = pending.staged_shard_ids.clone();
                        let mut seen: BTreeSet<usize> = BTreeSet::new();
                        for mv in pending.plan.moves() {
                            let to = usize::from(mv.to_shard);
                            if to < cur_shards.len() && seen.insert(to) {
                                fenced_targets.push(cur_shards[to].clone());
                            }
                        }
                        return Ok(Change::Store((
                            RebalanceStaging {
                                current_record: existing.record.clone(),
                                pending: pending.clone(),
                                target_shards,
                            },
                            Some((fence_barrier, fenced_targets)),
                        )));
                    }
                    return Err(CatalogError::Conflict);
                }

                let next_map = plan.next_map();
                if next_map.map_version() != expected_map_version.saturating_add(1)
                    || next_map.routing() != cur_map.routing()
                    || next_map.pin_shard_count() != cur_map.pin_shard_count()
                    || next_map.owners().len() != cur_map.owners().len()
                {
                    return Err(CatalogError::Invalid(
                        "rebalance plan disagrees with current virtual_partition_map".into(),
                    ));
                }
                let cur_shards = existing.record.shard_count();
                if next_map.shard_count() < cur_shards {
                    return Err(CatalogError::Unsupported);
                }
                let added = next_map.shard_count() - cur_shards;
                if added == 0 && plan.moves().is_empty() {
                    return Err(CatalogError::Invalid(
                        "rebalance plan must add shards or move at least one partition".into(),
                    ));
                }
                plan.validate_against(cur_map)
                    .map_err(CatalogError::Invalid)?;
                if added > 0 {
                    state.require_capacity(added)?;
                }
                let existing = state
                    .buckets
                    .get_mut(bucket)
                    .and_then(|b| b.indexes.get_mut(name))
                    .ok_or(CatalogError::Corrupt)?;
                let mut existing_ids: BTreeSet<String> = existing
                    .record
                    .effective_shards()
                    .iter()
                    .map(|id| id.index.clone())
                    .collect();
                let staged_shard_ids =
                    allocate_unique_staged_shards(tenant, added, &mut existing_ids);
                let staged_shard_buckets = if !existing.record.shard_buckets.is_empty() && added > 0
                {
                    if pool.len() > 1 {
                        assign_shard_buckets(&pool, &staged_shard_ids)
                    } else {
                        (0..added)
                            .map(|i| {
                                existing.record.shard_buckets
                                    [i % existing.record.shard_buckets.len()]
                                .clone()
                            })
                            .collect()
                    }
                } else {
                    Vec::new()
                };
                let base_epoch = existing.record.write_fence_epoch.max(1);
                existing.record.write_fence_epoch = base_epoch;
                let executor_epoch = base_epoch.saturating_add(1);
                let pending = PendingRebalance {
                    fencing_token: fencing_token.to_owned(),
                    expected_map_version,
                    plan: plan.clone(),
                    staged_shard_ids: staged_shard_ids.clone(),
                    staged_shard_buckets,
                    phase: PendingRebalancePhase::Staging,
                    executor_epoch,
                    cutover_fence_epoch: 0,
                };
                let mut target_shards = existing.record.effective_shards().to_vec();
                target_shards.extend(staged_shard_ids);
                existing.pending_rebalance = Some(pending.clone());
                Ok(Change::Store((
                    RebalanceStaging {
                        current_record: existing.record.clone(),
                        pending,
                        target_shards,
                    },
                    None,
                )))
            })
            .await?;

        if let Some(staged_obs) = staged_observation_record(
            &staging.current_record,
            &staging.pending.staged_shard_ids,
            &staging.pending.staged_shard_buckets,
        ) {
            self.observe_record(&staged_obs);
        }
        if let Err(err) = self
            .activate_staged_shards_checked(
                tenant,
                bucket,
                name,
                expected_map_version,
                fencing_token,
                staging.pending.executor_epoch,
                &staging.pending.staged_shard_ids,
                &staging.pending.staged_shard_buckets,
                &staging.current_record.schema,
            )
            .await
        {
            if !matches!(err, CatalogError::Conflict) {
                let _ = self
                    .abort_index_rebalance(
                        tenant,
                        bucket,
                        name,
                        expected_map_version,
                        fencing_token,
                        Some(staging.pending.executor_epoch),
                    )
                    .await;
            }
            return Err(err);
        }
        if let Some((fence_barrier, fenced_targets)) = takeover_fence {
            for shard_id in &fenced_targets {
                if let Err(err) = self
                    .metadata
                    .fence_rebalance_epoch(shard_id, "rebal_takeover", fence_barrier)
                    .await
                    .map_err(metadata_error)
                {
                    let _ = self
                        .abort_index_rebalance(
                            tenant,
                            bucket,
                            name,
                            expected_map_version,
                            fencing_token,
                            Some(staging.pending.executor_epoch),
                        )
                        .await;
                    return Err(err);
                }
            }
        }
        Ok(staging)
    }

    async fn begin_index_rebalance_cutover(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        expected_executor_epoch: u64,
    ) -> CatalogResult<PendingRebalance> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        if fencing_token.is_empty() {
            return Err(CatalogError::Invalid("missing fencing_token".into()));
        }
        self.change(tenant, |state| {
            let index = state
                .buckets
                .get_mut(bucket)
                .and_then(|b| b.indexes.get_mut(name))
                .ok_or(CatalogError::NotFound)?;
            if index.phase != IndexPhase::Active {
                return Err(CatalogError::Conflict);
            }
            let Some(cur_map) = &index.record.virtual_partition_map else {
                return Err(CatalogError::Corrupt);
            };
            if cur_map.map_version() != expected_map_version {
                return Err(CatalogError::Conflict);
            }
            let Some(pending) = index.pending_rebalance.as_mut() else {
                return Err(CatalogError::Conflict);
            };
            if pending.phase != PendingRebalancePhase::Staging
                || pending.expected_map_version != expected_map_version
                || pending.fencing_token != fencing_token
                || pending.executor_epoch != expected_executor_epoch
            {
                return Err(CatalogError::Conflict);
            }
            pending
                .plan
                .validate_against(cur_map)
                .map_err(|_| CatalogError::Corrupt)?;
            let cutover_fence_epoch = pending
                .executor_epoch
                .max(index.record.write_fence_epoch)
                .saturating_add(1);
            pending.phase = PendingRebalancePhase::CuttingOver;
            pending.cutover_fence_epoch = cutover_fence_epoch;
            Ok(Change::Store(pending.clone()))
        })
        .await
    }

    async fn commit_index_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        expected_executor_epoch: u64,
    ) -> CatalogResult<IndexRecord> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        if fencing_token.is_empty() {
            return Err(CatalogError::Invalid("missing fencing_token".into()));
        }
        {
            let state = self.read(tenant).await?;
            let index = state.index(bucket, name)?;
            if let Some(pending) = &index.pending_rebalance
                && matches!(
                    pending.phase,
                    PendingRebalancePhase::Staging | PendingRebalancePhase::CuttingOver
                )
                && pending.expected_map_version == expected_map_version
                && pending.fencing_token == fencing_token
                && pending.executor_epoch == expected_executor_epoch
                && !pending.staged_shard_ids.is_empty()
            {
                self.activate_staged_shards_checked(
                    tenant,
                    bucket,
                    name,
                    expected_map_version,
                    fencing_token,
                    expected_executor_epoch,
                    &pending.staged_shard_ids,
                    &pending.staged_shard_buckets,
                    &index.record.schema,
                )
                .await?;
            }
        }
        let updated = self
            .change(tenant, |state| {
                let index = state
                    .buckets
                    .get_mut(bucket)
                    .and_then(|b| b.indexes.get_mut(name))
                    .ok_or(CatalogError::NotFound)?;
                if index.phase != IndexPhase::Active {
                    return Err(CatalogError::Conflict);
                }
                let Some(pending) = &index.pending_rebalance else {
                    return Err(CatalogError::Conflict);
                };
                if pending.phase != PendingRebalancePhase::CuttingOver
                    || pending.expected_map_version != expected_map_version
                    || pending.fencing_token != fencing_token
                    || pending.executor_epoch != expected_executor_epoch
                {
                    return Err(CatalogError::Conflict);
                }
                let Some(cur_map) = &index.record.virtual_partition_map else {
                    return Err(CatalogError::Corrupt);
                };
                if cur_map.map_version() != expected_map_version {
                    return Err(CatalogError::Conflict);
                }
                pending
                    .plan
                    .validate_against(cur_map)
                    .map_err(|_| CatalogError::Corrupt)?;

                let pending = index
                    .pending_rebalance
                    .take()
                    .ok_or(CatalogError::Corrupt)?;
                if !pending.staged_shard_ids.is_empty() {
                    if index.record.shard_ids.is_empty() {
                        index.record.shard_ids.push(index.record.id.clone());
                    }
                    index.record.shard_ids.extend(pending.staged_shard_ids);
                    if !pending.staged_shard_buckets.is_empty() {
                        index
                            .record
                            .shard_buckets
                            .extend(pending.staged_shard_buckets);
                    }
                }
                let next_map = pending.plan.next_map().clone();
                index.record.write_fence_epoch = pending
                    .cutover_fence_epoch
                    .max(pending.executor_epoch)
                    .max(index.record.write_fence_epoch)
                    .saturating_add(1);
                index.record.last_committed_rebalance = Some(CommittedRebalanceReceipt {
                    fencing_token: pending.fencing_token,
                    from_version: pending.expected_map_version,
                    to_version: next_map.map_version(),
                    executor_epoch: pending.executor_epoch,
                });
                index.record.virtual_partition_map = Some(next_map);
                index
                    .record
                    .validate_virtual_partition_map()
                    .map_err(|_| CatalogError::Corrupt)?;
                Ok(Change::Store(index.record.clone()))
            })
            .await?;
        self.observe_record(&updated);
        Ok(updated)
    }

    async fn abort_index_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        expected_executor_epoch: Option<u64>,
    ) -> CatalogResult<Vec<IndexId>> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        if fencing_token.is_empty() {
            return Err(CatalogError::Invalid("missing fencing_token".into()));
        }
        // Transition durably to Aborting via CAS BEFORE fencing surviving shards or retiring any
        // staged shard so commit_index_rebalance and abort_index_rebalance are mutually exclusive.
        let abort_plan = self
            .change(tenant, |state| {
                let index = state
                    .buckets
                    .get_mut(bucket)
                    .and_then(|b| b.indexes.get_mut(name))
                    .ok_or(CatalogError::NotFound)?;
                if index.phase != IndexPhase::Active {
                    return Err(CatalogError::Conflict);
                }
                let cur_shards = index.record.effective_shards().to_vec();
                let cur_schema = index.record.schema.clone();
                let cur_write_fence = index.record.write_fence_epoch;
                let cur_map_version = index
                    .record
                    .virtual_partition_map
                    .as_ref()
                    .map(s3v_format::VirtualPartitionMap::map_version);
                match index.pending_rebalance.as_mut() {
                    None => {
                        if cur_map_version == Some(expected_map_version)
                            && expected_executor_epoch.is_none()
                        {
                            Ok(Change::Unchanged(None))
                        } else {
                            Err(CatalogError::Conflict)
                        }
                    }
                    Some(pending) => {
                        if pending.expected_map_version != expected_map_version
                            || pending.fencing_token != fencing_token
                            || expected_executor_epoch
                                .is_some_and(|epoch| pending.executor_epoch != epoch)
                        {
                            return Err(CatalogError::Conflict);
                        }
                        let target_executor_epoch = pending.executor_epoch;
                        let staged_ids = pending.staged_shard_ids.clone();
                        let mut existing_participating = Vec::new();
                        let mut seen_ord = BTreeSet::new();
                        for mv in pending.plan.moves() {
                            for ord in [usize::from(mv.from_shard), usize::from(mv.to_shard)] {
                                if ord < cur_shards.len() && seen_ord.insert(ord) {
                                    existing_participating.push(cur_shards[ord].clone());
                                }
                            }
                        }
                        if pending.phase != PendingRebalancePhase::Aborting {
                            let abort_fence_epoch = pending
                                .cutover_fence_epoch
                                .max(pending.executor_epoch)
                                .max(cur_write_fence)
                                .saturating_add(1);
                            pending.phase = PendingRebalancePhase::Aborting;
                            pending.cutover_fence_epoch = abort_fence_epoch;
                            Ok(Change::Store(Some((
                                staged_ids,
                                existing_participating,
                                abort_fence_epoch,
                                target_executor_epoch,
                                cur_schema,
                            ))))
                        } else {
                            let abort_fence_epoch = pending.cutover_fence_epoch.max(1);
                            Ok(Change::Unchanged(Some((
                                staged_ids,
                                existing_participating,
                                abort_fence_epoch,
                                target_executor_epoch,
                                cur_schema,
                            ))))
                        }
                    }
                }
            })
            .await?;

        let Some((
            staged_ids,
            existing_participating,
            abort_fence_epoch,
            target_executor_epoch,
            cur_schema,
        )) = abort_plan
        else {
            return Ok(Vec::new());
        };
        for shard_id in &existing_participating {
            match self
                .metadata
                .fence_rebalance_epoch(shard_id, "rebal_abort", abort_fence_epoch)
                .await
                .map_err(metadata_error)
            {
                Ok(()) | Err(CatalogError::NotFound) => {}
                Err(err) => return Err(err),
            }
        }
        for shard_id in &staged_ids {
            self.ensure_shard_closed_tombstone(shard_id, &cur_schema)
                .await?;
        }
        self.change(tenant, |state| {
            let index = state
                .buckets
                .get_mut(bucket)
                .and_then(|b| b.indexes.get_mut(name))
                .ok_or(CatalogError::NotFound)?;
            if index.phase != IndexPhase::Active {
                return Err(CatalogError::Conflict);
            }
            match &index.pending_rebalance {
                None => {
                    let same_version = index
                        .record
                        .virtual_partition_map
                        .as_ref()
                        .is_some_and(|m| m.map_version() == expected_map_version);
                    if same_version && expected_executor_epoch.is_none() {
                        Ok(Change::Unchanged(()))
                    } else {
                        Err(CatalogError::Conflict)
                    }
                }
                Some(pending) => {
                    if pending.phase != PendingRebalancePhase::Aborting
                        || pending.expected_map_version != expected_map_version
                        || pending.fencing_token != fencing_token
                        || pending.executor_epoch != target_executor_epoch
                    {
                        return Err(CatalogError::Conflict);
                    }
                    let taken = index
                        .pending_rebalance
                        .take()
                        .ok_or(CatalogError::Corrupt)?;
                    index.record.write_fence_epoch = taken
                        .cutover_fence_epoch
                        .max(index.record.write_fence_epoch)
                        .saturating_add(1);
                    let base_record = index.record.clone();
                    for (shard_pos, shard_id) in taken.staged_shard_ids.iter().enumerate() {
                        insert_retired_shard_receipt(
                            &mut state.deleted_indexes,
                            &base_record,
                            shard_id,
                            taken
                                .staged_shard_buckets
                                .get(shard_pos)
                                .map(String::as_str),
                            true,
                        );
                    }
                    Ok(Change::Store(()))
                }
            }
        })
        .await?;
        Ok(staged_ids)
    }

    async fn get_pending_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<Option<PendingRebalance>> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        let state = self.read(tenant).await?;
        let index = state.index(bucket, name)?;
        if index.phase != IndexPhase::Active {
            return Err(CatalogError::NotFound);
        }
        Ok(index.pending_rebalance.clone())
    }

    async fn get_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<IndexRecord> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        let state = self.read(tenant).await?;
        let index = state.index(bucket, name)?;
        if index.phase != IndexPhase::Active {
            return Err(CatalogError::NotFound);
        }
        Ok(index.record.clone())
    }

    async fn get_index_for_delete(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<IndexRecord> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        let state = self.read(tenant).await?;
        let index = state.index(bucket, name)?;
        if index.phase == IndexPhase::Initializing {
            return Err(CatalogError::NotFound);
        }
        Ok(index.record.clone())
    }

    async fn list_indexes(
        &self,
        tenant: &str,
        bucket: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        validate_bucket_name(bucket)?;
        list_valid(request, true)?;
        let state = self.read(tenant).await?;
        let b = state.buckets.get(bucket).ok_or(CatalogError::NotFound)?;
        state.page(
            b.indexes
                .iter()
                .filter(|(_, index)| index.phase == IndexPhase::Active)
                .map(|(name, index)| (name.as_str(), &index.record)),
            request,
            &scope(&self.namespace, tenant, Some(bucket), request.prefix),
            self.clock.as_ref(),
        )
    }

    async fn put_bucket_policy(
        &self,
        tenant: &str,
        bucket: &str,
        policy: String,
    ) -> CatalogResult<()> {
        validate_bucket_name(bucket)?;
        validate_bucket_policy(&policy)?;
        self.change(tenant, |state| {
            let stored = state
                .buckets
                .get_mut(bucket)
                .ok_or(CatalogError::NotFound)?;
            if stored.record.policy.as_deref() == Some(policy.as_str()) {
                return Ok(Change::Unchanged(()));
            }
            stored.record.policy = Some(policy.clone());
            Ok(Change::Store(()))
        })
        .await
    }

    async fn get_bucket_policy(&self, tenant: &str, bucket: &str) -> CatalogResult<Option<String>> {
        validate_bucket_name(bucket)?;
        let state = self.read(tenant).await?;
        let stored = state.buckets.get(bucket).ok_or(CatalogError::NotFound)?;
        Ok(stored.record.policy.clone())
    }

    async fn delete_bucket_policy(&self, tenant: &str, bucket: &str) -> CatalogResult<()> {
        validate_bucket_name(bucket)?;
        self.change(tenant, |state| {
            let stored = state
                .buckets
                .get_mut(bucket)
                .ok_or(CatalogError::NotFound)?;
            if stored.record.policy.is_none() {
                return Ok(Change::Unchanged(()));
            }
            stored.record.policy = None;
            Ok(Change::Store(()))
        })
        .await
    }

    async fn tag_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
        tags: BTreeMap<String, String>,
    ) -> CatalogResult<()> {
        validate_tag_target(target)?;
        validate_tags(&tags)?;
        self.change(tenant, |state| {
            let changed = match target {
                TagTarget::Bucket(bucket) => {
                    let stored = state
                        .buckets
                        .get_mut(bucket)
                        .ok_or(CatalogError::NotFound)?;
                    apply_tags(&mut stored.record.tags, &tags)?
                }
                TagTarget::Index { bucket, index } => {
                    let stored = state
                        .buckets
                        .get_mut(bucket)
                        .and_then(|b| b.indexes.get_mut(index))
                        .filter(|idx| idx.phase == IndexPhase::Active)
                        .ok_or(CatalogError::NotFound)?;
                    apply_tags(&mut stored.record.tags, &tags)?
                }
            };
            if changed {
                Ok(Change::Store(()))
            } else {
                Ok(Change::Unchanged(()))
            }
        })
        .await
    }

    async fn untag_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
        tag_keys: &[String],
    ) -> CatalogResult<()> {
        validate_tag_target(target)?;
        validate_tag_keys(tag_keys)?;
        self.change(tenant, |state| {
            let changed = match target {
                TagTarget::Bucket(bucket) => {
                    let stored = state
                        .buckets
                        .get_mut(bucket)
                        .ok_or(CatalogError::NotFound)?;
                    remove_tags(&mut stored.record.tags, tag_keys)
                }
                TagTarget::Index { bucket, index } => {
                    let stored = state
                        .buckets
                        .get_mut(bucket)
                        .and_then(|b| b.indexes.get_mut(index))
                        .filter(|idx| idx.phase == IndexPhase::Active)
                        .ok_or(CatalogError::NotFound)?;
                    remove_tags(&mut stored.record.tags, tag_keys)
                }
            };
            if changed {
                Ok(Change::Store(()))
            } else {
                Ok(Change::Unchanged(()))
            }
        })
        .await
    }

    async fn list_tags_for_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
    ) -> CatalogResult<BTreeMap<String, String>> {
        validate_tag_target(target)?;
        let state = self.read(tenant).await?;
        match target {
            TagTarget::Bucket(bucket) => state
                .buckets
                .get(bucket)
                .map(|b| b.record.tags.clone())
                .ok_or(CatalogError::NotFound),
            TagTarget::Index { bucket, index } => state
                .index(bucket, index)
                .ok()
                .filter(|idx| idx.phase == IndexPhase::Active)
                .map(|idx| idx.record.tags.clone())
                .ok_or(CatalogError::NotFound),
        }
    }

    async fn guarded_delete_bucket(
        &self,
        tenant: &str,
        name: &str,
        expected: &str,
    ) -> CatalogResult<()> {
        validate_bucket_name(name)?;
        uuid_valid(expected)?;
        self.change(tenant, |state| {
            if let Some(prior) = state.deleted_buckets.get(expected) {
                return if prior.name == name {
                    Ok(Change::Unchanged(()))
                } else {
                    Err(CatalogError::Conflict)
                };
            }
            let bucket = state.buckets.get(name).ok_or(CatalogError::NotFound)?;
            if bucket.record.id != expected || !bucket.indexes.is_empty() {
                return Err(CatalogError::Conflict);
            }
            let bucket = state.buckets.remove(name).ok_or(CatalogError::Corrupt)?;
            state.deleted_buckets.insert(expected.into(), bucket.record);
            Ok(Change::Store(()))
        })
        .await
    }

    async fn guarded_delete_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected: &IndexId,
    ) -> CatalogResult<()> {
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        expected_id(tenant, expected)?;
        let shards = self
            .change(tenant, |state| {
                if let Some(prior) = state.deleted_indexes.get(&expected.index) {
                    return if prior.record.id == *expected
                        && prior.record.bucket == bucket
                        && prior.record.name == name
                    {
                        Ok(Change::Unchanged(None))
                    } else {
                        Err(CatalogError::Conflict)
                    };
                }
                let index = state
                    .buckets
                    .get_mut(bucket)
                    .and_then(|b| b.indexes.get_mut(name))
                    .ok_or(CatalogError::NotFound)?;
                if index.record.id != *expected
                    || index.phase == IndexPhase::Initializing
                    || index.pending_rebalance.is_some()
                {
                    return Err(CatalogError::Conflict);
                }
                let shards = index.record.effective_shards().to_vec();
                if index.phase == IndexPhase::Retiring {
                    return Ok(Change::Unchanged(Some(shards)));
                }
                index.phase = IndexPhase::Retiring;
                Ok(Change::Store(Some(shards)))
            })
            .await?;
        let Some(shards) = shards else {
            return Ok(());
        };

        for shard_id in &shards {
            self.metadata
                .retire_resource(shard_id)
                .await
                .map_err(metadata_error)?;
        }

        self.change(tenant, |state| {
            if state.deleted_indexes.contains_key(&expected.index) {
                return Ok(Change::Unchanged(()));
            }
            let b = state.buckets.get_mut(bucket).ok_or(CatalogError::Corrupt)?;
            let index = b.indexes.get(name).ok_or(CatalogError::Corrupt)?;
            if index.record.id != *expected || index.phase != IndexPhase::Retiring {
                return Err(CatalogError::Conflict);
            }
            let index = b.indexes.remove(name).ok_or(CatalogError::Corrupt)?;
            for (shard_pos, shard_id) in index.record.effective_shards().iter().enumerate() {
                insert_retired_shard_receipt(
                    &mut state.deleted_indexes,
                    &index.record,
                    shard_id,
                    index
                        .record
                        .shard_buckets
                        .get(shard_pos)
                        .map(String::as_str),
                    shard_pos > 0,
                );
            }
            Ok(Change::Store(()))
        })
        .await
    }

    async fn list_retired_indexes(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        list_valid(request, false)?;
        let state = self.read(tenant).await?;
        state.page(
            state
                .deleted_indexes
                .iter()
                .filter(|(_, index)| index.cleanup_pending)
                .map(|(id, index)| (id.as_str(), &index.record)),
            request,
            &retired_scope(&self.namespace, tenant, request.prefix),
            self.clock.as_ref(),
        )
    }

    async fn complete_index_retirement(
        &self,
        tenant: &str,
        expected: &IndexId,
    ) -> CatalogResult<()> {
        expected_id(tenant, expected)?;
        let state = self.read(tenant).await?;
        let deleted = state
            .deleted_indexes
            .get(&expected.index)
            .ok_or(CatalogError::NotFound)?;
        if !deleted.cleanup_pending {
            return Ok(());
        }
        if Self::shard_referenced_by_live_or_pending(&state, expected) {
            return Err(CatalogError::Conflict);
        }
        let is_secondary = deleted.secondary_shard;
        let schema = deleted.record.schema.clone();
        match self
            .metadata
            .retired_lifecycle_view(expected)
            .await
            .map_err(metadata_error)
        {
            Ok(view) => check_drained(&view)?,
            Err(CatalogError::NotFound | CatalogError::Invalid(_)) if is_secondary => {
                self.ensure_shard_closed_tombstone(expected, &schema)
                    .await?;
                let view = self
                    .metadata
                    .retired_lifecycle_view(expected)
                    .await
                    .map_err(metadata_error)?;
                check_drained(&view)?;
            }
            Err(err) => return Err(err),
        }
        self.change(tenant, |state| {
            if Self::shard_referenced_by_live_or_pending(state, expected) {
                return Err(CatalogError::Conflict);
            }
            let Some(deleted) = state.deleted_indexes.get_mut(&expected.index) else {
                return Err(CatalogError::Corrupt);
            };
            if !deleted.cleanup_pending {
                return Ok(Change::Unchanged(()));
            }
            if deleted.secondary_shard {
                state.deleted_indexes.remove(&expected.index);
            } else {
                deleted.cleanup_pending = false;
                deleted.retired_revision = next_revision(state.revision)?;
                state.compact_retired_receipts(MAX_RETAINED_RETIRED_RECEIPTS);
            }
            Ok(Change::Store(()))
        })
        .await
    }
}

fn assign_shard_buckets(pool: &[String], shard_ids: &[IndexId]) -> Vec<String> {
    shard_ids
        .iter()
        .map(|shard_id| {
            pool[s3v_format::bucket_index_for_index(&shard_id.index, pool.len())].clone()
        })
        .collect()
}

fn allocate_unique_staged_shards(
    tenant: &str,
    count: usize,
    seen: &mut BTreeSet<String>,
) -> Vec<IndexId> {
    let mut out = Vec::with_capacity(count);
    for candidate in ObjectCatalog::balanced_shard_ids(tenant, count) {
        let mut id = candidate;
        while !seen.insert(id.index.clone()) {
            id.index = uuid::Uuid::new_v4().simple().to_string();
        }
        out.push(id);
    }
    out
}

fn staged_observation_record(
    base: &IndexRecord,
    staged_shard_ids: &[IndexId],
    staged_shard_buckets: &[String],
) -> Option<IndexRecord> {
    if staged_shard_ids.is_empty() || staged_shard_buckets.len() != staged_shard_ids.len() {
        return None;
    }
    let mut rec = base.clone();
    rec.id = staged_shard_ids[0].clone();
    rec.shard_ids = staged_shard_ids.to_vec();
    rec.shard_buckets = staged_shard_buckets.to_vec();
    rec.virtual_partition_map = None;
    Some(rec)
}

fn validate_pending_rebalance<'a>(
    tenant: &str,
    index: &'a CatalogIndex,
    pending: &'a PendingRebalance,
    ids: &mut BTreeSet<&'a String>,
) -> CatalogResult<()> {
    if index.phase != IndexPhase::Active
        || pending.fencing_token.is_empty()
        || pending.fencing_token.len() > 256
        || (pending.phase == PendingRebalancePhase::CuttingOver && pending.cutover_fence_epoch == 0)
        || pending.plan.validate().is_err()
    {
        return Err(CatalogError::Corrupt);
    }
    let Some(cur_map) = &index.record.virtual_partition_map else {
        return Err(CatalogError::Corrupt);
    };
    if pending.plan.validate_against(cur_map).is_err() {
        return Err(CatalogError::Corrupt);
    }
    let next_map = pending.plan.next_map();
    if cur_map.map_version() != pending.expected_map_version
        || next_map.map_version() != pending.expected_map_version.saturating_add(1)
        || next_map.routing() != cur_map.routing()
        || next_map.pin_shard_count() != cur_map.pin_shard_count()
        || next_map.owners().len() != cur_map.owners().len()
        || next_map.shard_count() < index.record.shard_count()
    {
        return Err(CatalogError::Corrupt);
    }
    let added = next_map.shard_count() - index.record.shard_count();
    if pending.staged_shard_ids.len() != added
        || (!pending.staged_shard_buckets.is_empty()
            && pending.staged_shard_buckets.len() != pending.staged_shard_ids.len())
    {
        return Err(CatalogError::Corrupt);
    }
    for shard in &pending.staged_shard_ids {
        expected_id(tenant, shard).map_err(|_| CatalogError::Corrupt)?;
        if !ids.insert(&shard.index) {
            return Err(CatalogError::Corrupt);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use s3v_proto::{FORMAT_VERSION, Metric};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TestClock(AtomicU64);
    impl s3v_commit::Clock for TestClock {
        fn now_ms(&self) -> std::result::Result<u64, CommitError> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_catalog_creates_agree_and_preserve_name_reuse() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let first =
            Arc::new(ObjectCatalog::new(backend.clone(), "test", None, metadata.clone()).unwrap());
        let second = ObjectCatalog::new(backend, "test", None, metadata.clone()).unwrap();
        let tenant = "tenant";
        let bucket = first.create_bucket(tenant, "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let start = Arc::new(tokio::sync::Barrier::new(2));
        let concurrent = tokio::spawn({
            let first = first.clone();
            let start = start.clone();
            let schema = schema.clone();
            async move {
                start.wait().await;
                first.create_index(tenant, "bucket", "index", &schema).await
            }
        });
        start.wait().await;
        let index = second
            .create_index(tenant, "bucket", "index", &schema)
            .await
            .unwrap();
        assert_eq!(index, concurrent.await.unwrap().unwrap());
        assert_eq!(metadata.schema(&index.id).await.unwrap(), schema);
        assert!(matches!(
            second
                .guarded_delete_bucket(tenant, "bucket", &bucket.id)
                .await,
            Err(CatalogError::Conflict)
        ));

        // Model cancellation after the reservation was hidden but before the
        // retirement fence was applied. Readers still see the open engine head
        // only if they had acquired the old incarnation before it was hidden.
        first
            .change(tenant, |state| {
                state
                    .buckets
                    .get_mut("bucket")
                    .unwrap()
                    .indexes
                    .get_mut("index")
                    .unwrap()
                    .phase = IndexPhase::Retiring;
                Ok(Change::Store(()))
            })
            .await
            .unwrap();

        assert!(matches!(
            second.get_index(tenant, "bucket", "index").await,
            Err(CatalogError::NotFound)
        ));
        assert_eq!(
            second
                .get_index_for_delete(tenant, "bucket", "index")
                .await
                .unwrap(),
            index
        );
        assert!(matches!(
            first.create_index(tenant, "bucket", "index", &schema).await,
            Err(CatalogError::Conflict)
        ));
        let pending_recovery = first.recovery_snapshot(tenant).await.unwrap();
        assert_eq!(pending_recovery.resources.len(), 1);
        assert!(pending_recovery.resources[0].retired);
        assert!(pending_recovery.resources[0].cleanup_pending);
        assert_eq!(second.resume_retirements(tenant, 10).await.unwrap(), 1);
        assert!(
            metadata
                .resource_retirement(&index.id)
                .await
                .unwrap()
                .is_some()
        );

        let replacement = first
            .create_index(tenant, "bucket", "index", &schema)
            .await
            .unwrap();
        assert_ne!(replacement.id, index.id);
        second
            .guarded_delete_index(tenant, "bucket", "index", &index.id)
            .await
            .unwrap();
        assert_eq!(
            first.get_index(tenant, "bucket", "index").await.unwrap(),
            replacement
        );
        assert_eq!(
            second
                .list_retired_indexes(tenant, ListRequest::default())
                .await
                .unwrap()
                .items,
            vec![index.clone()]
        );
        second
            .complete_index_retirement(tenant, &index.id)
            .await
            .unwrap();
        assert!(
            first
                .list_retired_indexes(tenant, ListRequest::default())
                .await
                .unwrap()
                .items
                .is_empty()
        );
        let completed_recovery = second.recovery_snapshot(tenant).await.unwrap();
        assert_eq!(completed_recovery.resources.len(), 2);
        assert!(
            completed_recovery
                .resources
                .iter()
                .any(|r| { r.record.id == index.id && r.retired && !r.cleanup_pending })
        );
        assert!(
            completed_recovery
                .resources
                .iter()
                .any(|r| { r.record.id == replacement.id && !r.retired && !r.cleanup_pending })
        );
    }

    #[tokio::test]
    async fn interrupted_initialization_keeps_name_reserved_until_head_is_durable() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let catalog = ObjectCatalog::new(backend, "test", None, metadata.clone()).unwrap();
        let bucket = catalog.create_bucket("tenant", "bucket").await.unwrap();
        let record = IndexRecord {
            bucket: "bucket".into(),
            name: "index".into(),
            id: IndexId {
                tenant: "tenant".into(),
                index: uuid::Uuid::new_v4().simple().to_string(),
            },
            shard_ids: Vec::new(),
            shard_buckets: Vec::new(),
            shard_routing: ShardRouting::KeyHash,
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
        catalog
            .change("tenant", |state| {
                state.buckets.get_mut("bucket").unwrap().indexes.insert(
                    record.name.clone(),
                    CatalogIndex {
                        record: record.clone(),
                        phase: IndexPhase::Initializing,
                        pending_rebalance: None,
                    },
                );
                Ok(Change::Store(()))
            })
            .await
            .unwrap();
        assert!(matches!(
            catalog.get_index("tenant", "bucket", "index").await,
            Err(CatalogError::NotFound)
        ));
        assert!(matches!(
            catalog.recovery_snapshot("tenant").await,
            Err(CatalogError::Conflict)
        ));
        assert!(matches!(
            catalog
                .guarded_delete_bucket("tenant", "bucket", &bucket.id)
                .await,
            Err(CatalogError::Conflict)
        ));
        assert_eq!(
            catalog.resume_initializations("tenant", 1).await.unwrap(),
            1
        );
        assert_eq!(metadata.schema(&record.id).await.unwrap(), record.schema);
        assert_eq!(
            catalog
                .get_index("tenant", "bucket", "index")
                .await
                .unwrap(),
            record
        );
    }

    #[tokio::test]
    async fn pagination_survives_reopen_and_detects_catalog_changes() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let first = ObjectCatalog::new(backend.clone(), "test", None, metadata.clone()).unwrap();
        first.create_bucket("tenant", "first").await.unwrap();
        first.create_bucket("tenant", "second").await.unwrap();
        let next_token = first
            .list_buckets(
                "tenant",
                ListRequest {
                    max_results: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap()
            .next_token
            .unwrap();
        let reopened = ObjectCatalog::new(backend, "test", None, metadata).unwrap();
        let next = ListRequest {
            next_token: Some(&next_token),
            ..Default::default()
        };
        let page = reopened.list_buckets("tenant", next).await.unwrap();
        assert_eq!(page.items.len(), 1);
        assert_eq!(page.items[0].name, "second");
        reopened.create_bucket("tenant", "third").await.unwrap();
        assert!(matches!(
            first.list_buckets("tenant", next).await,
            Err(CatalogError::StalePage)
        ));
    }

    #[tokio::test]
    async fn object_pages_share_one_expiring_deadline_across_restart() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let start = 1_000_000;
        let clock = Arc::new(TestClock(AtomicU64::new(start)));
        let first = ObjectCatalog::new(backend.clone(), "test", None, metadata.clone())
            .unwrap()
            .with_clock(clock.clone());
        for name in ["first", "second", "third"] {
            first.create_bucket("tenant", name).await.unwrap();
        }
        let first_page = first
            .list_buckets(
                "tenant",
                ListRequest {
                    max_results: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(first_page.items[0].name, "first");
        let first_token = first_page.next_token.unwrap();
        let state = first.read("tenant").await.unwrap();
        let hash = scope("test", "tenant", None, "");
        let expected_deadline = start + LISTING_TTL_MS;
        let continuation = resume_expiring(
            &state.token_key,
            state.revision,
            &hash,
            Some(&first_token),
            start,
        )
        .unwrap()
        .unwrap();
        assert_eq!(continuation.after, "first");
        assert_eq!(continuation.expires_at_ms, expected_deadline);

        clock.0.store(expected_deadline - 1, Ordering::SeqCst);
        let reopened = ObjectCatalog::new(backend, "test", None, metadata)
            .unwrap()
            .with_clock(clock.clone());
        let second_page = reopened
            .list_buckets(
                "tenant",
                ListRequest {
                    max_results: 1,
                    next_token: Some(&first_token),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(second_page.items[0].name, "second");
        let second_token = second_page.next_token.unwrap();
        let next = resume_expiring(
            &state.token_key,
            state.revision,
            &hash,
            Some(&second_token),
            expected_deadline - 1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(next.after, "second");
        assert_eq!(next.expires_at_ms, expected_deadline);
        assert!(matches!(
            resume(&state.token_key, state.revision, &hash, Some(&second_token)),
            Err(CatalogError::Invalid(_))
        ));

        // Rolling back rejects the newer token rather than continuing with a
        // partially understood scope. A legacy token cannot acquire a deadline.
        let legacy = token(&state.token_key, state.revision, &hash, "first");
        assert!(matches!(
            reopened
                .list_buckets(
                    "tenant",
                    ListRequest {
                        max_results: 1,
                        next_token: Some(&legacy),
                        ..Default::default()
                    }
                )
                .await,
            Err(CatalogError::StalePage)
        ));
        clock.0.store(expected_deadline, Ordering::SeqCst);
        for expired in [first_token, second_token] {
            assert!(matches!(
                reopened
                    .list_buckets(
                        "tenant",
                        ListRequest {
                            max_results: 1,
                            next_token: Some(&expired),
                            ..Default::default()
                        }
                    )
                    .await,
                Err(CatalogError::StalePage)
            ));
        }
        clock.0.store(u64::MAX, Ordering::SeqCst);
        assert!(matches!(
            reopened
                .list_buckets(
                    "tenant",
                    ListRequest {
                        max_results: 1,
                        ..Default::default()
                    }
                )
                .await,
            Err(CatalogError::Capacity)
        ));
    }

    #[tokio::test]
    async fn object_catalog_persists_non_filterable_keys_policies_and_tags_across_reload() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let catalog = ObjectCatalog::new(backend.clone(), "test", None, metadata.clone()).unwrap();
        let tenant = "tenant";
        catalog.create_bucket(tenant, "bucket").await.unwrap();

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let keys = vec!["raw_text".to_string(), "blob_id".to_string()];
        let created = catalog
            .create_index_with_metadata_config(tenant, "bucket", "index", &schema, keys.clone())
            .await
            .unwrap();
        assert_eq!(created.non_filterable_metadata_keys, keys);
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
        assert!(matches!(
            catalog
                .create_index_with_metadata_config(
                    tenant,
                    "bucket",
                    "bad",
                    &schema,
                    (0..=MAX_NON_FILTERABLE_METADATA_KEYS)
                        .map(|i| format!("k_{i}"))
                        .collect()
                )
                .await,
            Err(CatalogError::Invalid(_))
        ));

        assert_eq!(
            catalog.get_bucket_policy(tenant, "bucket").await.unwrap(),
            None
        );
        catalog
            .delete_bucket_policy(tenant, "bucket")
            .await
            .unwrap();
        let policy = r#"{"Version":"2012-10-17","Statement":[]}"#.to_string();
        catalog
            .put_bucket_policy(tenant, "bucket", policy.clone())
            .await
            .unwrap();
        assert!(matches!(
            catalog
                .put_bucket_policy(tenant, "bucket", "[]".into())
                .await,
            Err(CatalogError::Invalid(_))
        ));

        catalog
            .tag_resource(
                tenant,
                TagTarget::Bucket("bucket"),
                BTreeMap::from([
                    ("env".into(), "prod".into()),
                    ("team".into(), "core".into()),
                ]),
            )
            .await
            .unwrap();
        catalog
            .tag_resource(
                tenant,
                TagTarget::Index {
                    bucket: "bucket",
                    index: "index",
                },
                BTreeMap::from([("tier".into(), "hot".into())]),
            )
            .await
            .unwrap();
        catalog
            .untag_resource(tenant, TagTarget::Bucket("bucket"), &["team".into()])
            .await
            .unwrap();

        let reopened = ObjectCatalog::new(backend, "test", None, metadata).unwrap();
        assert_eq!(
            reopened.get_bucket_policy(tenant, "bucket").await.unwrap(),
            Some(policy)
        );
        assert_eq!(
            reopened
                .list_tags_for_resource(tenant, TagTarget::Bucket("bucket"))
                .await
                .unwrap(),
            BTreeMap::from([("env".into(), "prod".into())])
        );
        let loaded_index = reopened.get_index(tenant, "bucket", "index").await.unwrap();
        assert_eq!(loaded_index.non_filterable_metadata_keys, keys);
        assert_eq!(
            reopened
                .list_tags_for_resource(
                    tenant,
                    TagTarget::Index {
                        bucket: "bucket",
                        index: "index"
                    }
                )
                .await
                .unwrap(),
            BTreeMap::from([("tier".into(), "hot".into())])
        );
        reopened
            .delete_bucket_policy(tenant, "bucket")
            .await
            .unwrap();
        assert_eq!(
            reopened.get_bucket_policy(tenant, "bucket").await.unwrap(),
            None
        );
        assert!(matches!(
            reopened
                .list_tags_for_resource(tenant, TagTarget::Bucket("missing"))
                .await,
            Err(CatalogError::NotFound)
        ));
    }

    #[test]
    fn catalog_state_zeroizing_token_key_preserves_json_array_wire_format() {
        let mut state = CatalogState::empty("tenant").unwrap();
        state.revision = 1;
        let json_value = serde_json::to_value(&state).unwrap();
        assert_eq!(json_value["token_key"].as_array().unwrap().len(), 32);
        let decoded = CatalogState::decode("tenant", &serde_json::to_vec(&state).unwrap()).unwrap();
        assert_eq!(&*decoded.token_key, &*state.token_key);
    }

    #[tokio::test]
    async fn sharded_index_persists_across_reopen_retires_all_shards_and_allows_bucket_delete() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let catalog = ObjectCatalog::new(backend.clone(), "test", None, metadata.clone()).unwrap();
        let reopened = ObjectCatalog::new(backend, "test", None, metadata.clone()).unwrap();
        let tenant = "tenant";
        catalog.create_bucket(tenant, "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };

        // Single-shard call keeps shard_ids empty for JSON backwards compatibility.
        let unsharded = catalog
            .create_sharded_index(tenant, "bucket", "single", &schema, Vec::new(), 1)
            .await
            .unwrap();
        assert_eq!(unsharded.shard_count(), 1);
        assert!(!unsharded.is_sharded());
        assert!(unsharded.shard_ids.is_empty());
        assert_eq!(
            unsharded.effective_shards(),
            std::slice::from_ref(&unsharded.id)
        );
        assert!(
            !serde_json::to_string(&unsharded)
                .unwrap()
                .contains("shard_ids")
        );
        catalog
            .delete_index(tenant, "bucket", "single")
            .await
            .unwrap();

        // Out-of-range shard_count fails fast.
        assert!(matches!(
            catalog
                .create_sharded_index(
                    tenant,
                    "bucket",
                    "too-many",
                    &schema,
                    Vec::new(),
                    s3v_format::MAX_LOGICAL_SHARDS + 1
                )
                .await,
            Err(CatalogError::Invalid(_))
        ));

        let created = catalog
            .create_sharded_index(tenant, "bucket", "sharded-idx", &schema, Vec::new(), 8)
            .await
            .unwrap();
        assert_eq!(created.shard_count(), 8);
        assert!(created.is_sharded());
        assert_eq!(created.shard_ids.len(), 8);
        assert_eq!(created.id, created.shard_ids[0]);
        assert_eq!(created.effective_shards(), created.shard_ids.as_slice());

        // Idempotent repeat agrees; mismatched shard count conflicts.
        let retry = catalog
            .create_sharded_index(tenant, "bucket", "sharded-idx", &schema, Vec::new(), 8)
            .await
            .unwrap();
        assert_eq!(retry, created);
        assert!(matches!(
            catalog
                .create_sharded_index(tenant, "bucket", "sharded-idx", &schema, Vec::new(), 4)
                .await,
            Err(CatalogError::Conflict)
        ));

        let fetched = reopened
            .get_index(tenant, "bucket", "sharded-idx")
            .await
            .unwrap();
        assert_eq!(fetched, created);
        let listed = reopened
            .list_indexes(tenant, "bucket", ListRequest::default())
            .await
            .unwrap();
        assert_eq!(listed.items, vec![created.clone()]);

        for shard_id in created.effective_shards() {
            assert!(
                metadata.create_index(shard_id, &schema).await.is_ok(),
                "expected physical shard {} metadata to be initialized",
                shard_id.index
            );
            assert!(
                metadata.retired_lifecycle_view(shard_id).await.is_err(),
                "active shard {} must not be retired yet",
                shard_id.index
            );
        }

        reopened
            .delete_index(tenant, "bucket", "sharded-idx")
            .await
            .unwrap();
        // Idempotent delete retry succeeds cleanly.
        reopened
            .guarded_delete_index(tenant, "bucket", "sharded-idx", &created.id)
            .await
            .unwrap();

        let retired = reopened
            .list_retired_indexes(tenant, ListRequest::default())
            .await
            .unwrap();
        // 1 unsharded + 8 shards from sharded-idx = 9 physical retired entries.
        assert_eq!(retired.items.len(), 9);
        for shard_id in created.effective_shards() {
            assert!(
                retired.items.iter().any(|r| r.id == *shard_id),
                "missing retired shard {} in list_retired_indexes",
                shard_id.index
            );
            assert!(metadata.retired_lifecycle_view(shard_id).await.is_ok());
            reopened
                .complete_index_retirement(tenant, shard_id)
                .await
                .unwrap();
        }

        reopened.delete_bucket(tenant, "bucket").await.unwrap();
        assert!(matches!(
            reopened.get_bucket(tenant, "bucket").await,
            Err(CatalogError::NotFound)
        ));
    }

    #[tokio::test]
    async fn resume_initializations_honors_grace_period_and_activates_stale_reservations() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let clock = Arc::new(TestClock(AtomicU64::new(100_000)));
        let catalog = ObjectCatalog::new(backend, "test", None, metadata.clone())
            .unwrap()
            .with_clock(clock.clone());
        let tenant = "tenant";
        catalog.create_bucket(tenant, "bucket").await.unwrap();
        let fresh_record = IndexRecord {
            bucket: "bucket".into(),
            name: "fresh-index".into(),
            id: IndexId {
                tenant: tenant.into(),
                index: uuid::Uuid::new_v4().simple().to_string(),
            },
            shard_ids: Vec::new(),
            shard_buckets: Vec::new(),
            shard_routing: ShardRouting::KeyHash,
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            },
            created_at_ms: 90_000,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
        catalog
            .change(tenant, |state| {
                state.buckets.get_mut("bucket").unwrap().indexes.insert(
                    fresh_record.name.clone(),
                    CatalogIndex {
                        record: fresh_record.clone(),
                        phase: IndexPhase::Initializing,
                        pending_rebalance: None,
                    },
                );
                Ok(Change::Store(()))
            })
            .await
            .unwrap();

        // Within the 30s grace window, maintenance does not race the active creator.
        assert_eq!(
            catalog
                .resume_initializations_with_grace(tenant, 10, INITIALIZATION_RESUME_GRACE)
                .await
                .unwrap(),
            0
        );
        assert!(matches!(
            catalog.get_index(tenant, "bucket", "fresh-index").await,
            Err(CatalogError::NotFound)
        ));

        // Once the grace period elapses, maintenance completes initialization cleanly.
        clock.0.store(120_000, Ordering::SeqCst);
        assert_eq!(
            catalog
                .resume_initializations_with_grace(tenant, 10, INITIALIZATION_RESUME_GRACE)
                .await
                .unwrap(),
            1
        );
        assert_eq!(
            catalog
                .get_index(tenant, "bucket", "fresh-index")
                .await
                .unwrap(),
            fresh_record
        );

        // Zero-grace `resume_initializations` still activates an explicit reservation immediately.
        let immediate_record = IndexRecord {
            bucket: "bucket".into(),
            name: "immediate-index".into(),
            id: IndexId {
                tenant: tenant.into(),
                index: uuid::Uuid::new_v4().simple().to_string(),
            },
            shard_ids: Vec::new(),
            shard_buckets: Vec::new(),
            shard_routing: ShardRouting::KeyHash,
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            },
            created_at_ms: 120_000,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
        catalog
            .change(tenant, |state| {
                state.buckets.get_mut("bucket").unwrap().indexes.insert(
                    immediate_record.name.clone(),
                    CatalogIndex {
                        record: immediate_record.clone(),
                        phase: IndexPhase::Initializing,
                        pending_rebalance: None,
                    },
                );
                Ok(Change::Store(()))
            })
            .await
            .unwrap();
        assert_eq!(catalog.resume_initializations(tenant, 10).await.unwrap(), 1);
        assert_eq!(
            catalog
                .get_index(tenant, "bucket", "immediate-index")
                .await
                .unwrap(),
            immediate_record
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_16_shard_create_and_resume_yields_all_16_claimable_shards() {
        let backend = Arc::new(InMemory::new());
        let meta_create =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let meta_resume =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let clock = Arc::new(TestClock(AtomicU64::new(100_000)));

        let catalog_create = Arc::new(
            ObjectCatalog::new(backend.clone(), "test", None, meta_create)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let catalog_resume = Arc::new(
            ObjectCatalog::new(backend.clone(), "test", None, meta_resume)
                .unwrap()
                .with_clock(clock),
        );

        let tenant = "tenant";
        catalog_create
            .create_bucket(tenant, "bucket")
            .await
            .unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };

        let mut join = tokio::task::JoinSet::new();
        {
            let catalog_create = catalog_create.clone();
            let schema = schema.clone();
            join.spawn(async move {
                catalog_create
                    .create_sharded_index(tenant, "bucket", "idx-16", &schema, Vec::new(), 16)
                    .await
                    .map(Some)
            });
        }
        {
            let catalog_resume = catalog_resume.clone();
            join.spawn(async move {
                catalog_resume
                    .resume_initializations(tenant, 16)
                    .await
                    .map(|_| None)
            });
        }

        let mut created = None;
        while let Some(res) = join.join_next().await {
            if let Some(record) = res.unwrap().unwrap() {
                created = Some(record);
            }
        }
        let created = created.expect("create_sharded_index succeeded");
        assert_eq!(created.shard_count(), 16);

        let writer = s3v_commit::ObjectMetadata::new(backend, "test", None).unwrap();
        for (idx, shard_id) in created.effective_shards().iter().enumerate() {
            let token = writer
                .claim_writer(shard_id, "api-writer")
                .await
                .unwrap_or_else(|e| panic!("shard {idx} claim failed: {e:?}"));
            assert_eq!(token.owner, "api-writer");
        }
    }

    #[test]
    fn balanced_shard_ids_distribute_uniformly_across_power_of_two_bucket_pools() {
        let count_buckets = |shards: &[IndexId], bucket_count: usize| -> Vec<usize> {
            let mut counts = vec![0usize; bucket_count];
            for id in shards {
                counts[s3v_format::bucket_index_for_index(&id.index, bucket_count)] += 1;
            }
            counts
        };

        let s16 = ObjectCatalog::balanced_shard_ids("tenant", 16);
        assert_eq!(s16.len(), 16);
        assert_eq!(count_buckets(&s16, 4), vec![4; 4]);
        assert_eq!(count_buckets(&s16, 8), vec![2; 8]);
        assert_eq!(count_buckets(&s16, 16), vec![1; 16]);

        let s64 = ObjectCatalog::balanced_shard_ids("tenant", 64);
        assert_eq!(s64.len(), 64);
        assert_eq!(count_buckets(&s64, 64), vec![1; 64]);
        assert_eq!(count_buckets(&s64, 16), vec![4; 16]);
    }

    #[test]
    fn legacy_index_record_json_without_shard_buckets_deserializes_cleanly() {
        let legacy_json = serde_json::json!({
            "bucket": "bucket-a",
            "name": "legacy-idx",
            "id": { "tenant": "tenant", "index": "abc123" },
            "schema": { "version": FORMAT_VERSION, "dimension": 4, "metric": "cosine" },
            "created_at_ms": 42
        });
        let record: IndexRecord = serde_json::from_value(legacy_json).unwrap();
        assert!(record.shard_buckets.is_empty());
        assert!(record.shard_bucket_assignments().is_empty());
        let encoded = serde_json::to_value(&record).unwrap();
        assert!(encoded.get("shard_buckets").is_none());
    }

    #[tokio::test]
    async fn shard_buckets_pinned_across_pool_expansion_and_preserved_in_deleted_indexes() {
        use std::sync::Mutex;

        struct RecordingMetadata {
            inner: Arc<s3v_commit::ObjectMetadata>,
            created_shards: Arc<Mutex<Vec<String>>>,
        }

        #[async_trait]
        impl CatalogMetadata for RecordingMetadata {
            async fn create_index(
                &self,
                id: &IndexId,
                schema: &IndexSchema,
            ) -> std::result::Result<(), MetadataError> {
                self.created_shards.lock().unwrap().push(id.index.clone());
                self.inner
                    .create_index(id, schema)
                    .await
                    .map_err(|e| Box::new(e) as MetadataError)
            }

            async fn retire_resource(
                &self,
                id: &IndexId,
            ) -> std::result::Result<s3v_proto::ResourceRetirement, MetadataError> {
                self.inner
                    .retire_resource(id)
                    .await
                    .map_err(|e| Box::new(e) as MetadataError)
            }

            async fn retired_lifecycle_view(
                &self,
                id: &IndexId,
            ) -> std::result::Result<s3v_proto::LifecycleView, MetadataError> {
                self.inner
                    .retired_lifecycle_view(id)
                    .await
                    .map_err(|e| Box::new(e) as MetadataError)
            }

            async fn fence_rebalance_epoch(
                &self,
                id: &IndexId,
                base_owner: &str,
                rebalance_epoch: u64,
            ) -> std::result::Result<(), MetadataError> {
                self.inner
                    .fence_rebalance_epoch(id, base_owner, rebalance_epoch)
                    .await
                    .map(|_| ())
                    .map_err(|e| Box::new(e) as MetadataError)
            }
        }

        let backend = Arc::new(InMemory::new());
        let inner_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let observed = Arc::new(Mutex::new(Vec::new()));
        let created_shards = Arc::new(Mutex::new(Vec::new()));
        let recording_meta = Arc::new(RecordingMetadata {
            inner: inner_meta.clone(),
            created_shards: created_shards.clone(),
        });

        let pool_4: Vec<String> = (0..4).map(|i| format!("b-{i}")).collect();
        let pool_8: Vec<String> = (0..8).map(|i| format!("b-{i}")).collect();
        let tenant_pool: Vec<String> = (0..8).map(|i| format!("tb-{i}")).collect();

        let observer_ref = observed.clone();
        let created_ref = created_shards.clone();
        let catalog_4 = ObjectCatalog::new(backend.clone(), "test", None, recording_meta)
            .unwrap()
            .with_bucket_pool(pool_4.clone())
            .with_placement_observer(Arc::new(move |record: &IndexRecord| {
                // Initial creation must notify observer BEFORE metadata.create_index runs.
                if created_ref.lock().unwrap().is_empty() {
                    let pairs: Vec<(String, String)> = record
                        .shard_bucket_assignments()
                        .into_iter()
                        .map(|(id, b)| (id.index.clone(), b.to_string()))
                        .collect();
                    observer_ref
                        .lock()
                        .unwrap()
                        .push((record.name.clone(), pairs));
                }
            }));

        catalog_4.create_bucket("tenant-a", "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };

        // Single-shard index gets len == 1 pinned bucket.
        let single = catalog_4
            .create_index("tenant-a", "bucket", "single", &schema)
            .await
            .unwrap();
        assert_eq!(single.shard_buckets.len(), 1);
        assert_eq!(single.shard_bucket_assignments().len(), 1);
        assert!(pool_4.contains(&single.shard_buckets[0]));
        assert!(
            !observed.lock().unwrap().is_empty(),
            "observer must fire before metadata.create_index"
        );

        // 16-shard index gets len == 16 pinned buckets across b-0..b-3.
        let sharded_old = catalog_4
            .create_sharded_index("tenant-a", "bucket", "old-16", &schema, Vec::new(), 16)
            .await
            .unwrap();
        assert_eq!(sharded_old.shard_buckets.len(), 16);
        for (shard_id, bucket_name) in sharded_old.shard_bucket_assignments() {
            assert_eq!(
                bucket_name,
                pool_4[s3v_format::bucket_index_for_index(&shard_id.index, 4)]
            );
        }

        // Reopen with expanded 8-bucket pool + fresh observer: load preserves old 4-bucket pins,
        // and new 16-shard index pins across all 8 buckets (falling back to bucket_pool when tenant resolver returns empty).
        let reloaded_seen = Arc::new(Mutex::new(BTreeMap::<String, String>::new()));
        let reloaded_seen_ref = reloaded_seen.clone();
        let tenant_pool_clone = tenant_pool.clone();
        let catalog_8 = ObjectCatalog::new(backend.clone(), "test", None, inner_meta.clone())
            .unwrap()
            .with_bucket_pool(pool_8.clone())
            .with_tenant_bucket_pools(Arc::new(move |t| {
                if t == "tenant-custom" {
                    tenant_pool_clone.clone()
                } else {
                    Vec::new()
                }
            }))
            .with_placement_observer(Arc::new(move |record: &IndexRecord| {
                for (shard_id, bucket_name) in record.shard_bucket_assignments() {
                    reloaded_seen_ref
                        .lock()
                        .unwrap()
                        .insert(shard_id.index.clone(), bucket_name.to_string());
                }
            }));

        let loaded_old = catalog_8
            .get_index("tenant-a", "bucket", "old-16")
            .await
            .unwrap();
        assert_eq!(loaded_old.shard_buckets, sharded_old.shard_buckets);
        {
            let seen = reloaded_seen.lock().unwrap();
            for (shard_id, bucket_name) in sharded_old.shard_bucket_assignments() {
                assert_eq!(
                    seen.get(&shard_id.index).map(String::as_str),
                    Some(bucket_name)
                );
            }
        }

        let sharded_new = catalog_8
            .create_sharded_index("tenant-a", "bucket", "new-16", &schema, Vec::new(), 16)
            .await
            .unwrap();
        let mut counts_8 = BTreeMap::<String, usize>::new();
        for (shard_id, bucket_name) in sharded_new.shard_bucket_assignments() {
            assert_eq!(
                bucket_name,
                pool_8[s3v_format::bucket_index_for_index(&shard_id.index, 8)]
            );
            *counts_8.entry(bucket_name.to_string()).or_default() += 1;
        }
        assert_eq!(counts_8.len(), 8);
        assert!(counts_8.values().all(|&c| c == 2));

        // Tenant-specific bucket pool override applies when non-empty.
        catalog_8
            .create_bucket("tenant-custom", "bucket")
            .await
            .unwrap();
        let custom = catalog_8
            .create_sharded_index(
                "tenant-custom",
                "bucket",
                "custom-16",
                &schema,
                Vec::new(),
                16,
            )
            .await
            .unwrap();
        assert!(custom.shard_buckets.iter().all(|b| b.starts_with("tb-")));

        // Deleting old-16 under expanded catalog preserves each shard's original b-0..b-3 bucket in deleted_indexes.
        catalog_8
            .delete_index("tenant-a", "bucket", "old-16")
            .await
            .unwrap();
        reloaded_seen.lock().unwrap().clear();
        let retired = catalog_8
            .list_retired_indexes(
                "tenant-a",
                ListRequest {
                    prefix: "",
                    max_results: 100,
                    next_token: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(retired.items.len(), 16);
        let expected_old: BTreeMap<String, String> = sharded_old
            .shard_bucket_assignments()
            .into_iter()
            .map(|(id, b)| (id.index.clone(), b.to_string()))
            .collect();
        for retired_shard in &retired.items {
            assert_eq!(retired_shard.shard_buckets.len(), 1);
            assert_eq!(
                Some(&retired_shard.shard_buckets[0]),
                expected_old.get(&retired_shard.id.index)
            );
            assert_eq!(
                reloaded_seen.lock().unwrap().get(&retired_shard.id.index),
                expected_old.get(&retired_shard.id.index)
            );
        }
    }

    #[tokio::test]
    async fn hash_tag_routing_persists_conflicts_and_tenant_supports_multiple_512_shard_indexes() {
        assert_eq!(MAX_TENANT_RESOURCES, 12_288);
        let legacy_json = r#"{
            "bucket": "bucket",
            "name": "legacy-idx",
            "id": {"tenant": "tenant-a", "index": "idx-id"},
            "schema": {"version": 1, "dimension": 4, "metric": "cosine"},
            "created_at_ms": 1
        }"#;
        let legacy_rec: IndexRecord = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy_rec.shard_routing, ShardRouting::KeyHash);

        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let catalog = ObjectCatalog::new(backend.clone(), "test", None, metadata.clone()).unwrap();
        catalog.create_bucket("tenant-a", "bucket").await.unwrap();

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let created = catalog
            .create_sharded_index_with_routing(
                "tenant-a",
                "bucket",
                "idx-ht",
                &schema,
                Vec::new(),
                16,
                ShardRouting::HashTag,
            )
            .await
            .unwrap();
        assert_eq!(created.shard_routing, ShardRouting::HashTag);
        assert!(matches!(
            catalog
                .create_sharded_index_with_routing(
                    "tenant-a",
                    "bucket",
                    "idx-ht",
                    &schema,
                    Vec::new(),
                    16,
                    ShardRouting::KeyHash,
                )
                .await,
            Err(CatalogError::Conflict)
        ));

        let reopened = ObjectCatalog::new(backend, "test", None, metadata).unwrap();
        let reloaded = reopened
            .get_index("tenant-a", "bucket", "idx-ht")
            .await
            .unwrap();
        assert_eq!(reloaded.shard_routing, ShardRouting::HashTag);

        // Verify MAX_TENANT_RESOURCES=4096 allows three 512-shard indexes (1,536+ resources > 1024).
        let cap_backend = Arc::new(InMemory::new());
        let cap_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(cap_backend.clone(), "cap", None).unwrap());
        let cap_catalog = ObjectCatalog::new(cap_backend, "cap", None, cap_meta).unwrap();
        cap_catalog
            .create_bucket("tenant-512", "bucket-cap")
            .await
            .unwrap();
        for n in 0..3 {
            let rec = cap_catalog
                .create_sharded_index_with_routing(
                    "tenant-512",
                    "bucket-cap",
                    &format!("idx-512-{n}"),
                    &schema,
                    Vec::new(),
                    512,
                    ShardRouting::HashTag,
                )
                .await
                .unwrap();
            assert_eq!(rec.shard_count(), 512);
        }
    }

    #[tokio::test]
    async fn with_read_backend_routes_catalog_reads_and_keeps_writes_on_primary_backend() {
        let write_backend = Arc::new(InMemory::new());
        let read_backend = Arc::new(InMemory::new());

        let write_meta = Arc::new(
            s3v_commit::ObjectMetadata::new(write_backend.clone(), "cat_rb", None).unwrap(),
        );
        let read_meta = Arc::new(
            s3v_commit::ObjectMetadata::new(read_backend.clone(), "cat_rb", None).unwrap(),
        );

        let catalog = ObjectCatalog::new(write_backend.clone(), "cat_rb", None, write_meta.clone())
            .unwrap()
            .with_read_backend(read_backend.clone());

        // Conditional write lands on write_backend while read_backend is still empty.
        catalog
            .create_bucket("tenant-rb", "only-in-write")
            .await
            .unwrap();
        // Seed a distinct bucket directly into read_backend to distinguish read vs write stores.
        let read_seeder =
            ObjectCatalog::new(read_backend.clone(), "cat_rb", None, read_meta).unwrap();
        read_seeder
            .create_bucket("tenant-rb", "only-in-read")
            .await
            .unwrap();

        let primary_reader = ObjectCatalog::new(write_backend, "cat_rb", None, write_meta).unwrap();
        assert_eq!(
            primary_reader
                .get_bucket("tenant-rb", "only-in-write")
                .await
                .unwrap()
                .name,
            "only-in-write"
        );

        // Catalog reads go to read_backend.
        assert_eq!(
            catalog
                .get_bucket("tenant-rb", "only-in-read")
                .await
                .unwrap()
                .name,
            "only-in-read"
        );
        assert!(matches!(
            catalog.get_bucket("tenant-rb", "only-in-write").await,
            Err(CatalogError::NotFound)
        ));
    }

    #[tokio::test]
    async fn sharded_512_retirement_prunes_secondary_shards_and_preserves_primary_idempotency() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "cat512", None).unwrap());
        let pool_16: Vec<String> = (0..16).map(|i| format!("b-{i}")).collect();
        let catalog = ObjectCatalog::new(backend, "cat512", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool_16);
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let tenant = "tenant-512";
        catalog.create_bucket(tenant, "bucket").await.unwrap();
        let created = catalog
            .create_sharded_index(tenant, "bucket", "idx-512", &schema, Vec::new(), 512)
            .await
            .unwrap();
        assert_eq!(created.effective_shards().len(), 512);
        assert_eq!(created.shard_buckets.len(), 512);

        for shard_id in created.effective_shards() {
            metadata.create_index(shard_id, &schema).await.unwrap();
        }
        catalog
            .guarded_delete_index(tenant, "bucket", "idx-512", &created.id)
            .await
            .unwrap();

        let state_before = catalog.read(tenant).await.unwrap();
        assert_eq!(state_before.deleted_indexes.len(), 512);

        for shard_id in created.effective_shards() {
            catalog
                .complete_index_retirement(tenant, shard_id)
                .await
                .unwrap();
        }

        let state_after = catalog.read(tenant).await.unwrap();
        assert_eq!(
            state_after.deleted_indexes.len(),
            1,
            "511 drained secondary shard receipts must be pruned"
        );
        assert!(state_after.deleted_indexes.contains_key(&created.id.index));
        // Primary receipt remains idempotent for repeated delete/retirement completion.
        catalog
            .complete_index_retirement(tenant, &created.id)
            .await
            .unwrap();
        catalog
            .guarded_delete_index(tenant, "bucket", "idx-512", &created.id)
            .await
            .unwrap();
        assert!(
            catalog
                .list_retired_indexes(tenant, ListRequest::default())
                .await
                .unwrap()
                .items
                .is_empty()
        );
    }

    #[test]
    fn cas_retry_backoff_uses_full_jitter_within_cap() {
        for attempt in 0..CAS_ATTEMPTS {
            let cap = Duration::from_millis(1 << attempt.min(5));
            let mut seen = std::collections::BTreeSet::new();
            for _ in 0..64 {
                let delay = cas_retry_backoff(attempt);
                assert!(
                    delay < cap,
                    "attempt {attempt}: delay {delay:?} must be strictly below cap {cap:?}"
                );
                seen.insert(delay);
            }
            assert!(
                seen.len() > 1,
                "attempt {attempt}: backoff should jitter across samples"
            );
        }
    }

    #[tokio::test]
    async fn sharded_1024_cas_payload_size_and_tenant_resource_budget_with_retirement() {
        assert_eq!(s3v_format::MAX_LOGICAL_SHARDS, 4096);
        assert_eq!(MAX_TENANT_RESOURCES, 12_288);
        let max_cas_bytes = s3v_proto::MAX_BATCH_BYTES - 16;
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let pool_16: Vec<String> = (0..16).map(|i| format!("b-{i:02}")).collect();

        // 1. Measure serialized CAS payload bytes at 512 vs 1,024 shards.
        let measure_single_index_bytes = |shard_count: usize| {
            let pool_16 = pool_16.clone();
            let schema = schema.clone();
            async move {
                let backend = Arc::new(InMemory::new());
                let metadata = Arc::new(
                    s3v_commit::ObjectMetadata::new(backend.clone(), "cas", None).unwrap(),
                );
                let catalog = ObjectCatalog::new(backend, "cas", None, metadata)
                    .unwrap()
                    .with_bucket_pool(pool_16);
                let tenant = "tenant-cas";
                catalog.create_bucket(tenant, "bucket").await.unwrap();
                let rec = catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "bucket",
                        &format!("idx-{shard_count}"),
                        &schema,
                        Vec::new(),
                        shard_count,
                        ShardRouting::HashTag,
                    )
                    .await
                    .unwrap();
                assert_eq!(rec.shard_count(), shard_count);
                let state = catalog.read(tenant).await.unwrap();
                serde_json::to_vec(&state).unwrap().len()
            }
        };
        let bytes_512 = measure_single_index_bytes(512).await;
        let bytes_1024 = measure_single_index_bytes(1024).await;
        assert!(bytes_1024 > bytes_512);
        assert!(
            bytes_1024 * 4 < max_cas_bytes,
            "1024-shard CAS payload ({bytes_1024} bytes vs 512-shard {bytes_512} bytes) should retain >=4x headroom under {max_cas_bytes}"
        );

        // 2. Verify MAX_TENANT_RESOURCES = 4096 across active, initializing, and retiring 1024-shard indexes.
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "budget1024", None).unwrap());
        let catalog = ObjectCatalog::new(backend, "budget1024", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool_16);
        let tenant = "tenant-1024";
        catalog.create_bucket(tenant, "bucket").await.unwrap();

        // Out-of-range shard_count (> MAX_LOGICAL_SHARDS) fails immediately before mutating catalog state.
        for bad in [s3v_format::MAX_LOGICAL_SHARDS + 1, usize::MAX] {
            assert!(matches!(
                catalog
                    .create_sharded_index(tenant, "bucket", "bad-idx", &schema, Vec::new(), bad)
                    .await,
                Err(CatalogError::Invalid(_))
            ));
        }

        // Create an active 1,024-shard index and a deleted 1,024-shard index so both
        // active sharded entries and pending retirement receipts are serialized via real CAS writes.
        let active_idx = catalog
            .create_sharded_index_with_routing(
                tenant,
                "bucket",
                "idx-1024-active",
                &schema,
                Vec::new(),
                1024,
                ShardRouting::HashTag,
            )
            .await
            .unwrap();
        assert_eq!(active_idx.shard_count(), 1024);
        assert_eq!(active_idx.shard_buckets.len(), 1024);

        let retired_idx = catalog
            .create_sharded_index_with_routing(
                tenant,
                "bucket",
                "idx-1024-retire",
                &schema,
                Vec::new(),
                1024,
                ShardRouting::HashTag,
            )
            .await
            .unwrap();
        for shard_id in retired_idx.effective_shards() {
            metadata.create_index(shard_id, &schema).await.unwrap();
        }
        catalog
            .guarded_delete_index(tenant, "bucket", "idx-1024-retire", &retired_idx.id)
            .await
            .unwrap();
        let after_delete = catalog.read(tenant).await.unwrap();
        assert_eq!(after_delete.deleted_indexes.len(), 1024);
        let active_plus_retired_bytes = serde_json::to_vec(&after_delete).unwrap().len();
        println!(
            "Catalog CAS payload bytes: 512-shard={bytes_512}, 1024-shard={bytes_1024}, 1024-active+1024-retired={active_plus_retired_bytes}, max={max_cas_bytes}"
        );
        assert!(
            active_plus_retired_bytes < max_cas_bytes,
            "1024 active + 1024 pending retired entries ({active_plus_retired_bytes} bytes) must fit CAS ceiling ({max_cas_bytes})"
        );

        // Complete retirement for secondary shards 1..1023 on the lean catalog first so primary
        // receipt [0] (`cleanup_pending=true`) + secondary [1023] remain un-compactable.
        for shard_id in &retired_idx.effective_shards()[1..1023] {
            catalog
                .complete_index_retirement(tenant, shard_id)
                .await
                .unwrap();
        }
        assert_eq!(catalog.read(tenant).await.unwrap().deleted_indexes.len(), 2);

        // Seed Active + Initializing entries across 11 extra buckets (each <= MAX_CATALOG_ITEMS=1024)
        // so resource_count() = 12 buckets + 1 (active_idx) + 11250 (Active/Initializing) + 2 (pending) = 11265,
        // meaning a new 1,024-shard index requires 11265 + 1024 = 12289 > MAX_TENANT_RESOURCES (12288).
        catalog
            .change(tenant, |state| {
                for b_idx in 0..11usize {
                    let count = if b_idx < 10 { 1024usize } else { 1010usize };
                    let b_name = format!("fill-bkt-{b_idx:02}");
                    let mut indexes = BTreeMap::new();
                    for j in 0..count {
                        let idx_name = format!("fill-{b_idx}-{j:04}");
                        let id = IndexId {
                            tenant: tenant.into(),
                            index: uuid::Uuid::new_v4().simple().to_string(),
                        };
                        let phase = if j % 4 == 0 {
                            IndexPhase::Initializing
                        } else {
                            IndexPhase::Active
                        };
                        indexes.insert(
                            idx_name.clone(),
                            CatalogIndex {
                                record: IndexRecord {
                                    bucket: b_name.clone(),
                                    name: idx_name,
                                    id,
                                    shard_ids: Vec::new(),
                                    shard_buckets: Vec::new(),
                                    shard_routing: ShardRouting::KeyHash,
                                    virtual_partition_map: None,
                                    write_fence_epoch: 0,
                                    last_committed_rebalance: None,
                                    schema: schema.clone(),
                                    created_at_ms: 1,
                                    non_filterable_metadata_keys: Vec::new(),
                                    tags: BTreeMap::new(),
                                },
                                phase,
                                pending_rebalance: None,
                            },
                        );
                    }
                    state.buckets.insert(
                        b_name.clone(),
                        StoredBucket {
                            record: BucketRecord {
                                name: b_name,
                                id: uuid::Uuid::new_v4().simple().to_string(),
                                created_at_ms: 1,
                                policy: None,
                                tags: BTreeMap::new(),
                            },
                            indexes,
                        },
                    );
                }
                Ok(Change::Store(()))
            })
            .await
            .unwrap();

        let state_before_overflow = catalog.read(tenant).await.unwrap();
        assert_eq!(state_before_overflow.resource_count(), 11_265);
        assert!(matches!(
            catalog
                .create_sharded_index(tenant, "bucket", "overflow-1024", &schema, Vec::new(), 1024)
                .await,
            Err(CatalogError::Capacity)
        ));
        let state_after_overflow = catalog.read(tenant).await.unwrap();
        assert_eq!(
            state_after_overflow.revision, state_before_overflow.revision,
            "rejected capacity overflow must not mutate catalog revision"
        );

        // Drain the final pending secondary shard [1023]: resource_count drops 11265 -> 11264,
        // allowing a 1,024-shard creation at exact 11264 + 1024 == 12288 == MAX_TENANT_RESOURCES.
        catalog
            .complete_index_retirement(tenant, &retired_idx.effective_shards()[1023])
            .await
            .unwrap();
        let state_after_drain = catalog.read(tenant).await.unwrap();
        assert_eq!(state_after_drain.deleted_indexes.len(), 1);
        assert_eq!(state_after_drain.resource_count(), 11_264);
        let fits_after_drain = catalog
            .create_sharded_index(
                tenant,
                "bucket",
                "post-drain-1024",
                &schema,
                Vec::new(),
                1024,
            )
            .await
            .unwrap();
        assert_eq!(fits_after_drain.shard_count(), 1024);
        catalog
            .complete_index_retirement(tenant, &retired_idx.effective_shards()[0])
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn tagged_1024_shard_index_deletes_and_reopens_within_cas_ceiling() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "tagged1024", None).unwrap());
        let pool_16: Vec<String> = (0..16).map(|i| format!("b-{i:02}")).collect();
        let catalog = ObjectCatalog::new(backend.clone(), "tagged1024", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool_16);
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let tenant = "tenant-tagged-1024";
        catalog.create_bucket(tenant, "bucket").await.unwrap();

        let big_tags: BTreeMap<String, String> = (0..4)
            .map(|i| (format!("tag-key-{i}"), "x".repeat(256)))
            .collect();
        let non_filterable: Vec<String> = (0..10)
            .map(|i| format!("non_filterable_long_field_{i:02}"))
            .collect();

        catalog
            .change(tenant, |state| {
                let b = state.buckets.get_mut("bucket").unwrap();
                let ids = ObjectCatalog::balanced_shard_ids(tenant, 1024);
                let shard_buckets = ids
                    .iter()
                    .map(|sid| {
                        format!(
                            "b-{:02}",
                            s3v_format::bucket_index_for_index(&sid.index, 16)
                        )
                    })
                    .collect();
                let record = IndexRecord {
                    bucket: "bucket".into(),
                    name: "tagged-idx".into(),
                    id: ids[0].clone(),
                    shard_ids: ids,
                    shard_buckets,
                    shard_routing: ShardRouting::HashTag,
                    virtual_partition_map: None,
                    write_fence_epoch: 0,
                    last_committed_rebalance: None,
                    schema: schema.clone(),
                    created_at_ms: 1,
                    non_filterable_metadata_keys: non_filterable.clone(),
                    tags: big_tags.clone(),
                };
                b.indexes.insert(
                    "tagged-idx".into(),
                    CatalogIndex {
                        record,
                        phase: IndexPhase::Active,
                        pending_rebalance: None,
                    },
                );
                Ok(Change::Store(()))
            })
            .await
            .unwrap();

        let rec = catalog
            .get_index(tenant, "bucket", "tagged-idx")
            .await
            .unwrap();
        for shard_id in rec.effective_shards() {
            metadata.create_index(shard_id, &schema).await.unwrap();
        }

        catalog
            .guarded_delete_index(tenant, "bucket", "tagged-idx", &rec.id)
            .await
            .unwrap();

        let reopened = ObjectCatalog::new(backend, "tagged1024", None, metadata).unwrap();
        let state = reopened.read(tenant).await.unwrap();
        let bytes = serde_json::to_vec(&state).unwrap().len();
        assert!(
            bytes < s3v_proto::MAX_BATCH_BYTES - 16,
            "deleted 1024 tagged index CAS size {bytes} exceeded limit"
        );
        assert_eq!(state.deleted_indexes.len(), 1024);
        let primary = &state.deleted_indexes[&rec.id.index];
        assert_eq!(primary.record.tags, big_tags);
        assert_eq!(primary.record.non_filterable_metadata_keys, non_filterable);
        for secondary_id in rec.effective_shards().iter().skip(1) {
            let entry = &state.deleted_indexes[&secondary_id.index];
            assert!(entry.secondary_shard);
            assert!(entry.record.tags.is_empty());
            assert!(entry.record.non_filterable_metadata_keys.is_empty());
        }
    }

    #[tokio::test]
    async fn catalog_4096_resource_headroom_and_cas_conflict_with_1024_shards() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "cas4096", None).unwrap());
        let pool_16: Vec<String> = (0..16).map(|i| format!("b-{i:02}")).collect();
        let catalog = Arc::new(
            ObjectCatalog::new(backend, "cas4096", None, metadata.clone())
                .unwrap()
                .with_bucket_pool(pool_16),
        );
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let tenant = "tenant-cas-4096";
        catalog
            .create_bucket(tenant, "primary-bucket")
            .await
            .unwrap();

        for i in 0..2 {
            let rec = catalog
                .create_sharded_index(
                    tenant,
                    "primary-bucket",
                    &format!("idx-1k-{i}"),
                    &schema,
                    Vec::new(),
                    1024,
                )
                .await
                .unwrap();
            assert_eq!(rec.shard_count(), 1024);
        }
        // Populate 11 fill buckets (10 * 1024 + 1011) -> 1 + 2 + 11 + 11251 = 11265 resources
        // while staying within MAX_BATCH_BYTES - 16 via S3CZ\x01 compression under concurrent mutations.
        for b_idx in 0..11 {
            catalog
                .create_bucket(tenant, &format!("fill-bkt-{b_idx:02}"))
                .await
                .unwrap();
        }
        catalog
            .change(tenant, |state| {
                for b_idx in 0..11usize {
                    let count = if b_idx < 10 { 1024usize } else { 1011usize };
                    let b_name = format!("fill-bkt-{b_idx:02}");
                    let indexes = &mut state.buckets.get_mut(&b_name).unwrap().indexes;
                    for j in 0..count {
                        let idx_name = format!("fill-{b_idx}-{j:04}");
                        let id = IndexId {
                            tenant: tenant.into(),
                            index: uuid::Uuid::new_v4().simple().to_string(),
                        };
                        indexes.insert(
                            idx_name.clone(),
                            CatalogIndex {
                                record: IndexRecord {
                                    bucket: b_name.clone(),
                                    name: idx_name,
                                    id,
                                    shard_ids: Vec::new(),
                                    shard_buckets: Vec::new(),
                                    shard_routing: ShardRouting::HashTag,
                                    virtual_partition_map: None,
                                    write_fence_epoch: 0,
                                    last_committed_rebalance: None,
                                    schema: schema.clone(),
                                    created_at_ms: 1,
                                    non_filterable_metadata_keys: Vec::new(),
                                    tags: BTreeMap::new(),
                                },
                                phase: IndexPhase::Active,
                                pending_rebalance: None,
                            },
                        );
                    }
                }
                Ok(Change::Store(()))
            })
            .await
            .unwrap();

        let seeded_state = catalog.read(tenant).await.unwrap();
        assert_eq!(seeded_state.resource_count(), 11_265);

        // Concurrent bucket and multi-shard index mutations contend on the same tenant catalog CAS object.
        let mut futs = Vec::new();
        for b in 0..4 {
            let catalog = Arc::clone(&catalog);
            futs.push(tokio::spawn(async move {
                catalog
                    .create_bucket(tenant, &format!("extra-b-{b}"))
                    .await
                    .map(|_| 1usize)
            }));
        }
        for i in 0..4 {
            let catalog = Arc::clone(&catalog);
            let schema = schema.clone();
            futs.push(tokio::spawn(async move {
                catalog
                    .create_sharded_index(
                        tenant,
                        "primary-bucket",
                        &format!("concurrent-64-{i}"),
                        &schema,
                        Vec::new(),
                        64,
                    )
                    .await
                    .map(|_| 1usize)
            }));
        }

        let mut added_entries = 0usize;
        for handle in futs {
            added_entries += handle.await.unwrap().unwrap();
        }
        assert_eq!(added_entries, 8);

        let after_cas = catalog.read(tenant).await.unwrap();
        assert_eq!(after_cas.resource_count(), 11_265 + 8);
        assert!(after_cas.resource_count() < MAX_TENANT_RESOURCES);
        let encoded_bytes = after_cas.encode_cas_payload().unwrap().len();
        assert!(
            encoded_bytes < s3v_proto::MAX_BATCH_BYTES - 16,
            "CAS payload size {encoded_bytes} approached limit"
        );
        // Remaining 1,015 slots reject a new 1,024-shard creation cleanly without mutation.
        assert!(matches!(
            catalog
                .create_sharded_index(
                    tenant,
                    "primary-bucket",
                    "overflow-1024",
                    &schema,
                    Vec::new(),
                    1024,
                )
                .await,
            Err(CatalogError::Capacity)
        ));

        // Retire one 64-shard index and drain its shards; verify capacity is reclaimed cleanly.
        let retired = catalog
            .get_index(tenant, "primary-bucket", "concurrent-64-0")
            .await
            .unwrap();
        for shard_id in retired.effective_shards() {
            metadata.create_index(shard_id, &schema).await.unwrap();
        }
        catalog
            .guarded_delete_index(tenant, "primary-bucket", "concurrent-64-0", &retired.id)
            .await
            .unwrap();
        let after_delete = catalog.read(tenant).await.unwrap();
        assert_eq!(after_delete.resource_count(), 11_265 + 8 + 63);
        for shard_id in retired.effective_shards() {
            catalog
                .complete_index_retirement(tenant, shard_id)
                .await
                .unwrap();
        }
        let after_retire = catalog.read(tenant).await.unwrap();
        assert!(after_retire.resource_count() <= 11_265 + 8);
        assert_eq!(
            catalog
                .create_sharded_index(
                    tenant,
                    "primary-bucket",
                    "replacement-64",
                    &schema,
                    Vec::new(),
                    64,
                )
                .await
                .unwrap()
                .shard_count(),
            64
        );
    }

    #[tokio::test]
    async fn deterministic_cas_conflict_retry_between_1024_and_16_shard_create() {
        use futures::stream::BoxStream;
        use object_store::{
            CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
            ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
            path::Path as ObjPath,
        };
        use std::fmt;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Debug)]
        struct BarrierCatalogStore {
            inner: InMemory,
            armed: AtomicBool,
            catalog_gets: AtomicUsize,
            precondition_conflicts: AtomicUsize,
            read_barrier: tokio::sync::Barrier,
        }

        impl fmt::Display for BarrierCatalogStore {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("barrier catalog test store")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for BarrierCatalogStore {
            async fn put_opts(
                &self,
                location: &ObjPath,
                payload: PutPayload,
                options: PutOptions,
            ) -> object_store::Result<PutResult> {
                let res = self.inner.put_opts(location, payload, options).await;
                if matches!(res, Err(object_store::Error::Precondition { .. })) {
                    self.precondition_conflicts.fetch_add(1, Ordering::SeqCst);
                }
                res
            }

            async fn get_opts(
                &self,
                location: &ObjPath,
                options: GetOptions,
            ) -> object_store::Result<GetResult> {
                let res = self.inner.get_opts(location, options).await;
                if self.armed.load(Ordering::SeqCst) && location.as_ref().ends_with("catalog") {
                    let seq = self.catalog_gets.fetch_add(1, Ordering::SeqCst);
                    if seq < 2 {
                        let _ =
                            tokio::time::timeout(Duration::from_secs(5), self.read_barrier.wait())
                                .await;
                    }
                }
                res
            }

            fn delete_stream(
                &self,
                locations: BoxStream<'static, object_store::Result<ObjPath>>,
            ) -> BoxStream<'static, object_store::Result<ObjPath>> {
                self.inner.delete_stream(locations)
            }

            async fn put_multipart_opts(
                &self,
                location: &ObjPath,
                options: PutMultipartOptions,
            ) -> object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(location, options).await
            }

            fn list(
                &self,
                prefix: Option<&ObjPath>,
            ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&ObjPath>,
            ) -> object_store::Result<ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &ObjPath,
                to: &ObjPath,
                options: CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
        }

        let store = Arc::new(BarrierCatalogStore {
            inner: InMemory::new(),
            armed: AtomicBool::new(false),
            catalog_gets: AtomicUsize::new(0),
            precondition_conflicts: AtomicUsize::new(0),
            read_barrier: tokio::sync::Barrier::new(2),
        });
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(store.clone(), "barriercas", None).unwrap());
        let catalog =
            Arc::new(ObjectCatalog::new(store.clone(), "barriercas", None, metadata).unwrap());
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let tenant = "tenant-barrier-cas";
        catalog.create_bucket(tenant, "bucket-a").await.unwrap();

        // Arm the barrier so both concurrent creates read the exact same initial catalog ETag.
        store.armed.store(true, Ordering::SeqCst);
        let c1 = Arc::clone(&catalog);
        let s1 = schema.clone();
        let t1 = tokio::spawn(async move {
            c1.create_sharded_index(tenant, "bucket-a", "idx-1024", &s1, Vec::new(), 1024)
                .await
        });
        let c2 = Arc::clone(&catalog);
        let s2 = schema.clone();
        let t2 = tokio::spawn(async move {
            c2.create_sharded_index(tenant, "bucket-a", "idx-16", &s2, Vec::new(), 16)
                .await
        });

        let r1 = t1.await.unwrap().unwrap();
        let r2 = t2.await.unwrap().unwrap();
        assert_eq!(r1.shard_count(), 1024);
        assert_eq!(r2.shard_count(), 16);
        assert!(
            store.precondition_conflicts.load(Ordering::SeqCst) >= 1,
            "barrier must force at least one conditional PUT CAS conflict"
        );

        let final_state = catalog.read(tenant).await.unwrap();
        let bucket = &final_state.buckets["bucket-a"];
        assert_eq!(bucket.indexes["idx-1024"].record.shard_count(), 1024);
        assert_eq!(bucket.indexes["idx-16"].record.shard_count(), 16);
        assert_eq!(final_state.resource_count(), 3);
    }

    #[tokio::test]
    async fn catalog_4096_shard_counts_and_12288_resource_budget() {
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let pool_16: Vec<String> = (0..16).map(|i| format!("b-{i:02}")).collect();

        // Table-driven shard count boundaries across 1,024 / 1,025 / 2,048 / 4,096 / 4,097.
        for (shard_count, expect_ok) in [
            (1024usize, true),
            (1025, true),
            (2048, true),
            (4096, true),
            (4097, false),
        ] {
            let backend = Arc::new(InMemory::new());
            let metadata = Arc::new(
                s3v_commit::ObjectMetadata::new(backend.clone(), "shards4k", None).unwrap(),
            );
            let catalog = ObjectCatalog::new(backend.clone(), "shards4k", None, metadata.clone())
                .unwrap()
                .with_bucket_pool(pool_16.clone());
            let tenant = "tenant-4k";
            catalog.create_bucket(tenant, "bucket").await.unwrap();
            let res = catalog
                .create_sharded_index_with_routing(
                    tenant,
                    "bucket",
                    "idx-4k",
                    &schema,
                    Vec::new(),
                    shard_count,
                    ShardRouting::HashTag,
                )
                .await;
            if expect_ok {
                let rec = res.unwrap_or_else(|e| {
                    panic!("shard_count={shard_count} should succeed, got {e:?}")
                });
                assert_eq!(rec.shard_count(), shard_count);
                assert_eq!(rec.shard_buckets.len(), shard_count);
                let reopened = ObjectCatalog::new(backend, "shards4k", None, metadata).unwrap();
                let reloaded = reopened
                    .get_index(tenant, "bucket", "idx-4k")
                    .await
                    .unwrap();
                assert_eq!(reloaded.shard_count(), shard_count);
                assert_eq!(reloaded.shard_ids, rec.shard_ids);
            } else {
                assert!(
                    matches!(res, Err(CatalogError::Invalid(_))),
                    "shard_count={shard_count} should fail with Invalid, got {res:?}"
                );
            }
        }

        // Exact 12,288 vs 12,289 resource capacity boundary.
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "cap12k", None).unwrap());
        let catalog = ObjectCatalog::new(backend.clone(), "cap12k", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool_16);
        let tenant = "tenant-12k";
        for b_idx in 0..12usize {
            catalog
                .create_bucket(tenant, &format!("bkt-{b_idx:02}"))
                .await
                .unwrap();
        }
        // 12 buckets + 12,275 indexes = 12,287 resources; 12,288th succeeds, 12,289th fails.
        catalog
            .change(tenant, |state| {
                let mut remaining = 12_275usize;
                for b_idx in 0..12usize {
                    let b_name = format!("bkt-{b_idx:02}");
                    let count = remaining.min(MAX_CATALOG_ITEMS);
                    remaining -= count;
                    let indexes = &mut state.buckets.get_mut(&b_name).unwrap().indexes;
                    for j in 0..count {
                        let idx_name = format!("idx-{b_idx:02}-{j:04}");
                        let id = IndexId {
                            tenant: tenant.into(),
                            index: uuid::Uuid::new_v4().simple().to_string(),
                        };
                        indexes.insert(
                            idx_name.clone(),
                            CatalogIndex {
                                record: IndexRecord {
                                    bucket: b_name.clone(),
                                    name: idx_name,
                                    id,
                                    shard_ids: Vec::new(),
                                    shard_buckets: Vec::new(),
                                    shard_routing: ShardRouting::HashTag,
                                    virtual_partition_map: None,
                                    write_fence_epoch: 0,
                                    last_committed_rebalance: None,
                                    schema: schema.clone(),
                                    created_at_ms: 1,
                                    non_filterable_metadata_keys: Vec::new(),
                                    tags: BTreeMap::new(),
                                },
                                phase: IndexPhase::Active,
                                pending_rebalance: None,
                            },
                        );
                    }
                }
                Ok(Change::Store(()))
            })
            .await
            .unwrap();

        let state_12287 = catalog.read(tenant).await.unwrap();
        assert_eq!(state_12287.resource_count(), 12_287);

        let at_limit = catalog
            .create_sharded_index(tenant, "bkt-11", "idx-12288", &schema, Vec::new(), 1)
            .await
            .unwrap();
        assert_eq!(at_limit.name, "idx-12288");

        let state_12288 = catalog.read(tenant).await.unwrap();
        assert_eq!(state_12288.resource_count(), 12_288);
        let raw_json_12k = serde_json::to_vec(&state_12288).unwrap();
        let cas_payload_12k = state_12288.encode_cas_payload().unwrap();
        println!(
            "12,288 IndexRecords: raw_json={} bytes, S3CZv1={} bytes (limit={})",
            raw_json_12k.len(),
            cas_payload_12k.len(),
            CATALOG_CAS_PAYLOAD_LIMIT
        );
        assert!(raw_json_12k.len() > CATALOG_CAS_PAYLOAD_LIMIT);
        assert!(cas_payload_12k.starts_with(CATALOG_ZSTD_MAGIC));
        assert!(cas_payload_12k.len() <= CATALOG_CAS_PAYLOAD_LIMIT);

        assert!(matches!(
            catalog
                .create_sharded_index(tenant, "bkt-11", "idx-12289", &schema, Vec::new(), 1)
                .await,
            Err(CatalogError::Capacity)
        ));

        // Reopen and verify full S3CZ\x01 round-trip via ObjectCatalog::load.
        let reopened = ObjectCatalog::new(backend, "cap12k", None, metadata).unwrap();
        let reloaded = reopened.read(tenant).await.unwrap();
        assert_eq!(reloaded.resource_count(), 12_288);
        assert_eq!(
            reloaded.buckets["bkt-11"].indexes["idx-12288"].record.id,
            at_limit.id
        );
    }

    #[tokio::test]
    async fn catalog_two_4096_shard_indexes_compressed_size_and_zstd_framing_validation() {
        let schema = IndexSchema {
            version: 1,
            dimension: 128,
            metric: Metric::Cosine,
        };
        let pool_16: Vec<String> = (0..16).map(|i| format!("b-{i:02}")).collect();
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "two4k", None).unwrap());
        let catalog = ObjectCatalog::new(backend.clone(), "two4k", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool_16);
        let tenant = "tenant-two-4k";
        catalog.create_bucket(tenant, "bucket").await.unwrap();

        for i in 0..2 {
            let rec = catalog
                .create_sharded_index_with_routing(
                    tenant,
                    "bucket",
                    &format!("idx-4k-{i}"),
                    &schema,
                    vec!["nf_a".into(), "nf_b".into()],
                    4096,
                    ShardRouting::HashTag,
                )
                .await
                .unwrap();
            assert_eq!(rec.shard_count(), 4096);
        }
        let state_two = catalog.read(tenant).await.unwrap();
        let raw_two = serde_json::to_vec(&state_two).unwrap();
        let cas_two = state_two.encode_cas_payload().unwrap();
        println!(
            "2x 4,096-shard indexes: raw_json={} bytes, cas_payload={} bytes (limit={})",
            raw_two.len(),
            cas_two.len(),
            CATALOG_CAS_PAYLOAD_LIMIT
        );
        assert!(cas_two.len() <= CATALOG_CAS_PAYLOAD_LIMIT);

        // Delete one 4,096-shard index so 4,096 active shards + 4,096 pending retired entries
        // exceed plain JSON CAS ceiling and exercise S3CZ\x01 compression on real CAS writes.
        let retiring = catalog
            .get_index(tenant, "bucket", "idx-4k-1")
            .await
            .unwrap();
        for shard_id in retiring.effective_shards() {
            metadata.create_index(shard_id, &schema).await.unwrap();
        }
        catalog
            .guarded_delete_index(tenant, "bucket", "idx-4k-1", &retiring.id)
            .await
            .unwrap();
        let state = catalog.read(tenant).await.unwrap();
        let raw_json = serde_json::to_vec(&state).unwrap();
        let cas_payload = state.encode_cas_payload().unwrap();
        println!(
            "1x 4,096 active + 1x 4,096 retired: raw_json={} bytes, S3CZv1={} bytes (limit={})",
            raw_json.len(),
            cas_payload.len(),
            CATALOG_CAS_PAYLOAD_LIMIT
        );
        assert!(raw_json.len() > CATALOG_CAS_PAYLOAD_LIMIT);
        assert!(cas_payload.starts_with(CATALOG_ZSTD_MAGIC));
        assert!(cas_payload.len() <= CATALOG_CAS_PAYLOAD_LIMIT);

        // Small catalog stays plain JSON for 100% rollback compatibility.
        let small = CatalogState::empty("small-tenant").unwrap();
        let mut small_mut = small;
        small_mut.revision = 1;
        let small_payload = small_mut.encode_cas_payload().unwrap();
        assert!(small_payload.starts_with(b"{"));
        let decoded_legacy = CatalogState::decode("small-tenant", &small_payload).unwrap();
        assert_eq!(decoded_legacy.revision, 1);

        // S3CZ\x01 round-trip.
        let decoded_zstd = CatalogState::decode(tenant, &cas_payload).unwrap();
        assert_eq!(decoded_zstd.revision, state.revision);
        assert_eq!(
            decoded_zstd.buckets["bucket"].indexes["idx-4k-0"]
                .record
                .shard_ids,
            state.buckets["bucket"].indexes["idx-4k-0"].record.shard_ids
        );

        // Malformed / truncated / oversized / bomb S3CZ\x01 inputs must fail closed with Corrupt.
        let valid_json = serde_json::to_vec(&small_mut).unwrap();
        let valid_compressed = zstd::bulk::compress(&valid_json, CATALOG_ZSTD_LEVEL).unwrap();

        let mut wrong_smaller_len = Vec::new();
        wrong_smaller_len.extend_from_slice(CATALOG_ZSTD_MAGIC);
        wrong_smaller_len.extend_from_slice(&((valid_json.len() - 1) as u32).to_le_bytes());
        wrong_smaller_len.extend_from_slice(&valid_compressed);

        let mut wrong_larger_len = Vec::new();
        wrong_larger_len.extend_from_slice(CATALOG_ZSTD_MAGIC);
        wrong_larger_len.extend_from_slice(&((valid_json.len() + 1) as u32).to_le_bytes());
        wrong_larger_len.extend_from_slice(&valid_compressed);

        let mut zero_len = Vec::new();
        zero_len.extend_from_slice(CATALOG_ZSTD_MAGIC);
        zero_len.extend_from_slice(&0u32.to_le_bytes());
        zero_len.extend_from_slice(&valid_compressed);

        let mut over_max_len = Vec::new();
        over_max_len.extend_from_slice(CATALOG_ZSTD_MAGIC);
        over_max_len
            .extend_from_slice(&((MAX_CATALOG_UNCOMPRESSED_BYTES + 1) as u32).to_le_bytes());
        over_max_len.extend_from_slice(&valid_compressed);

        let mut trailing_garbage = Vec::new();
        trailing_garbage.extend_from_slice(CATALOG_ZSTD_MAGIC);
        trailing_garbage.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        trailing_garbage.extend_from_slice(&valid_compressed);
        trailing_garbage.extend_from_slice(b"extra");

        let empty_zstd_frame = zstd::bulk::compress(&[], CATALOG_ZSTD_LEVEL).unwrap();
        let mut trailing_second_frame = Vec::new();
        trailing_second_frame.extend_from_slice(CATALOG_ZSTD_MAGIC);
        trailing_second_frame.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        trailing_second_frame.extend_from_slice(&valid_compressed);
        trailing_second_frame.extend_from_slice(&empty_zstd_frame);

        let mut corrupt_zstd_payload = Vec::new();
        corrupt_zstd_payload.extend_from_slice(CATALOG_ZSTD_MAGIC);
        corrupt_zstd_payload.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        corrupt_zstd_payload.extend_from_slice(b"\xde\xad\xbe\xef\x00\x01");

        let bomb_payload = vec![b' '; 64 * 1024];
        let bomb_compressed = zstd::bulk::compress(&bomb_payload, CATALOG_ZSTD_LEVEL).unwrap();
        let mut bomb_framed = Vec::new();
        bomb_framed.extend_from_slice(CATALOG_ZSTD_MAGIC);
        bomb_framed.extend_from_slice(&64u32.to_le_bytes());
        bomb_framed.extend_from_slice(&bomb_compressed);

        for (case_name, bad_bytes) in [
            ("empty", Vec::new()),
            ("unknown-magic", b"S3CZ\x02\x01\x00\x00\x00{}".to_vec()),
            ("truncated-magic", b"S3CZ".to_vec()),
            ("truncated-header", b"S3CZ\x01\x01\x00".to_vec()),
            ("header-only", b"S3CZ\x01\x10\x00\x00\x00".to_vec()),
            ("claimed-zero-len", zero_len),
            ("claimed-oversized-len", over_max_len),
            ("claimed-smaller-than-actual", wrong_smaller_len),
            ("claimed-larger-than-actual", wrong_larger_len),
            ("trailing-garbage", trailing_garbage),
            ("trailing-second-frame", trailing_second_frame),
            ("corrupt-zstd-stream", corrupt_zstd_payload),
            ("zstd-bomb-small-claim", bomb_framed),
        ] {
            match CatalogState::decode("small-tenant", &bad_bytes) {
                Err(CatalogError::Corrupt) => {}
                Err(other) => panic!("case {case_name} expected Corrupt, got {other:?}"),
                Ok(_) => panic!("case {case_name} unexpectedly succeeded"),
            }
        }
    }

    #[tokio::test]
    async fn catalog_cas_payload_limit_exact_byte_boundaries() {
        assert_eq!(s3v_proto::MAX_BATCH_BYTES, 1_048_576);
        assert_eq!(CATALOG_CAS_PAYLOAD_LIMIT, 1_048_560);

        let tenant = "tenant-cas-boundary";
        let mut base = CatalogState::empty(tenant).unwrap();
        base.revision = 1;

        let mut bucket_idx = 0usize;
        let bulk_policy = format!(r#"{{"pad":"{}"}}"#, "p".repeat(10_000));
        loop {
            let bname = format!("bkt-{bucket_idx:05}");
            let bid = uuid::Uuid::new_v4().simple().to_string();
            let policy = if bucket_idx == 0 {
                None
            } else {
                Some(bulk_policy.clone())
            };
            base.buckets.insert(
                bname.clone(),
                StoredBucket {
                    record: BucketRecord {
                        id: bid,
                        name: bname,
                        created_at_ms: 1_700_000_000_000,
                        policy,
                        tags: BTreeMap::new(),
                    },
                    indexes: BTreeMap::new(),
                },
            );
            bucket_idx += 1;
            let len = serde_json::to_vec(&base).unwrap().len();
            if len + 12_000 >= CATALOG_CAS_PAYLOAD_LIMIT {
                break;
            }
        }
        assert!(base.buckets.len() <= MAX_CATALOG_ITEMS);
        assert!(base.resource_count() <= MAX_TENANT_RESOURCES);

        let pad_bucket_key = "bkt-00000".to_string();
        let mut state = base;
        let set_exact_json_len = |state: &mut CatalogState, target_bytes: usize| {
            state
                .buckets
                .get_mut(&pad_bucket_key)
                .unwrap()
                .record
                .policy = Some(r#"{"pad":""}"#.to_string());
            let base_len = serde_json::to_vec(state).unwrap().len();
            assert!(
                base_len <= target_bytes,
                "base_len={base_len} exceeded target={target_bytes}"
            );
            let pad_needed = target_bytes - base_len;
            state
                .buckets
                .get_mut(&pad_bucket_key)
                .unwrap()
                .record
                .policy = Some(format!(r#"{{"pad":"{}"}}"#, "x".repeat(pad_needed)));
            let exact_len = serde_json::to_vec(state).unwrap().len();
            assert_eq!(exact_len, target_bytes);
        };

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let conditional =
            ConditionalState::new::<SharedObjectCipher>(store, "cas-boundary", None).unwrap();
        let coord_id = IndexId {
            tenant: tenant.into(),
            index: "boundary".into(),
        };
        let mut prior = None;

        for (target_len, expect_plain_json) in [
            (CATALOG_CAS_PAYLOAD_LIMIT - 1, true),
            (CATALOG_CAS_PAYLOAD_LIMIT, true),
            (CATALOG_CAS_PAYLOAD_LIMIT + 1, false),
            (s3v_proto::MAX_BATCH_BYTES, false),
        ] {
            set_exact_json_len(&mut state, target_len);
            let payload = state.encode_cas_payload().unwrap();
            if expect_plain_json {
                assert_eq!(
                    payload.len(),
                    target_len,
                    "plain JSON boundary mismatch at {target_len}"
                );
                assert!(payload.starts_with(b"{"));
            } else {
                assert!(
                    payload.starts_with(CATALOG_ZSTD_MAGIC),
                    "expected S3CZ\\x01 at plain JSON length {target_len}"
                );
                assert!(payload.len() <= CATALOG_CAS_PAYLOAD_LIMIT);
            }

            let decoded = CatalogState::decode(tenant, &payload).unwrap();
            assert_eq!(decoded.revision, state.revision);
            assert_eq!(
                decoded.buckets[&pad_bucket_key].record.policy,
                state.buckets[&pad_bucket_key].record.policy
            );

            assert!(
                conditional
                    .write(&coord_id, "catalog", prior.as_ref(), payload)
                    .await
                    .unwrap(),
                "ConditionalState CAS write failed at plain JSON length {target_len}"
            );
            let read_back = conditional
                .read(&coord_id, "catalog")
                .await
                .unwrap()
                .unwrap();
            let decoded_from_cas = CatalogState::decode(tenant, &read_back.bytes).unwrap();
            assert_eq!(
                decoded_from_cas.buckets[&pad_bucket_key].record.policy,
                state.buckets[&pad_bucket_key].record.policy
            );
            prior = Some(read_back);
        }
    }

    #[tokio::test]
    async fn virtual_partition_map_and_rebalance_state_machine() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let pool: Vec<String> = (0..8).map(|i| format!("bkt-{i}")).collect();
        let catalog = ObjectCatalog::new(backend.clone(), "test", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool);
        let tenant = "tenant-rebal";
        catalog.create_bucket(tenant, "bucket").await.unwrap();

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let initial = catalog
            .create_sharded_index_with_virtual_partitions(
                tenant,
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                4,
                32,
                ShardRouting::HashTag,
            )
            .await
            .unwrap();
        let map_v1 = initial.virtual_partition_map.clone().unwrap();
        assert_eq!(map_v1.map_version(), 1);
        assert_eq!(map_v1.shard_count(), 4);
        assert_eq!(map_v1.owners().len(), 32);
        assert_eq!(initial.shard_ids.len(), 4);
        assert_eq!(initial.shard_buckets.len(), 4);
        assert_eq!(
            initial.shard_for_key("doc-42"),
            map_v1.shard_for_key("doc-42")
        );
        assert_eq!(initial.shard_for_key("s2__pinned"), 2);

        // Reloading from object store preserves virtual_partition_map and pins.
        let reloaded_catalog =
            ObjectCatalog::new(backend.clone(), "test", None, metadata.clone()).unwrap();
        let reloaded = reloaded_catalog
            .get_index(tenant, "bucket", "idx")
            .await
            .unwrap();
        assert_eq!(reloaded, initial);

        // Legacy JSON without virtual_partition_map decodes cleanly as None.
        let legacy_json = r#"{
            "bucket": "bucket",
            "name": "legacy-idx",
            "id": {"tenant": "tenant-rebal", "index": "idx-id"},
            "schema": {"version": 1, "dimension": 4, "metric": "cosine"},
            "created_at_ms": 1
        }"#;
        let legacy_rec: IndexRecord = serde_json::from_str(legacy_json).unwrap();
        assert!(legacy_rec.virtual_partition_map.is_none());

        // Corrupt persisted virtual_partition_map fails decode.
        let bad_map =
            s3v_format::VirtualPartitionMap::uniform(8, 32, ShardRouting::HashTag).unwrap();
        let mut corrupt_state = CatalogState::empty(tenant).unwrap();
        corrupt_state.buckets.insert(
            "bucket".into(),
            StoredBucket {
                record: BucketRecord {
                    name: "bucket".into(),
                    id: "bkt-id".into(),
                    created_at_ms: 1,
                    tags: BTreeMap::new(),
                    policy: None,
                },
                indexes: BTreeMap::from([(
                    "idx".into(),
                    CatalogIndex {
                        record: IndexRecord {
                            virtual_partition_map: Some(bad_map),
                            ..initial.clone()
                        },
                        phase: IndexPhase::Active,
                        pending_rebalance: None,
                    },
                )]),
            },
        );
        let corrupt_bytes = corrupt_state.encode_cas_payload().unwrap();
        assert!(matches!(
            CatalogState::decode(tenant, &corrupt_bytes),
            Err(CatalogError::Corrupt)
        ));

        let expand_plan = map_v1.plan_expand(8).unwrap();
        let noop_plan = s3v_format::RebalancePlan::from_parts(
            s3v_format::VirtualPartitionMap::from_parts(
                2,
                4,
                map_v1.pin_shard_count(),
                map_v1.routing(),
                map_v1.owners().to_vec(),
            )
            .unwrap(),
            Vec::new(),
        )
        .unwrap();

        // Prepare validation & fencing error cases (table-driven).
        let prepare_cases: Vec<(&str, u64, &str, &s3v_format::RebalancePlan, bool)> = vec![
            (
                "no-op plan rejected as invalid",
                1,
                "tok-noop",
                &noop_plan,
                true,
            ),
            (
                "stale expected_map_version conflicts",
                99,
                "tok-stale",
                &expand_plan,
                false,
            ),
        ];
        for (name, ver, tok, plan, expect_invalid) in prepare_cases {
            let err = catalog
                .prepare_index_rebalance(tenant, "bucket", "idx", ver, tok, plan)
                .await
                .unwrap_err();
            if expect_invalid {
                assert!(
                    matches!(err, CatalogError::Invalid(_)),
                    "{name}: got {err:?}"
                );
            } else {
                assert!(matches!(err, CatalogError::Conflict), "{name}: got {err:?}");
            }
        }

        // Prepare valid 4 -> 8 expansion.
        let staging = catalog
            .prepare_index_rebalance(tenant, "bucket", "idx", 1, "fence-1", &expand_plan)
            .await
            .unwrap();
        assert_eq!(staging.target_shards.len(), 8);
        assert_eq!(&staging.target_shards[..4], &initial.shard_ids[..4]);

        // Resume/takeover with matching token/plan advances durable executor epoch and preserves
        // staged target shards; conflicting token fails.
        let retry_staging = catalog
            .prepare_index_rebalance(tenant, "bucket", "idx", 1, "fence-1", &expand_plan)
            .await
            .unwrap();
        assert_eq!(retry_staging.target_shards, staging.target_shards);
        assert!(retry_staging.pending.executor_epoch > staging.pending.executor_epoch);
        assert!(matches!(
            catalog
                .prepare_index_rebalance(tenant, "bucket", "idx", 1, "fence-other", &expand_plan)
                .await,
            Err(CatalogError::Conflict)
        ));

        // delete_index and commit with wrong token/version/phase/epoch are rejected while rebalance is pending.
        assert!(matches!(
            catalog.delete_index(tenant, "bucket", "idx").await,
            Err(CatalogError::Conflict)
        ));
        assert!(matches!(
            catalog
                .commit_index_rebalance(
                    tenant,
                    "bucket",
                    "idx",
                    1,
                    "fence-1",
                    retry_staging.pending.executor_epoch
                )
                .await,
            Err(CatalogError::Conflict)
        ));
        assert!(matches!(
            catalog
                .begin_index_rebalance_cutover(
                    tenant,
                    "bucket",
                    "idx",
                    1,
                    "wrong-token",
                    retry_staging.pending.executor_epoch
                )
                .await,
            Err(CatalogError::Conflict)
        ));
        assert!(matches!(
            catalog
                .begin_index_rebalance_cutover(
                    tenant,
                    "bucket",
                    "idx",
                    1,
                    "fence-1",
                    staging.pending.executor_epoch
                )
                .await,
            Err(CatalogError::Conflict)
        ));

        // Abort retires staged shards first and clears pending_rebalance cleanly.
        let aborted_shards = catalog
            .abort_index_rebalance(tenant, "bucket", "idx", 1, "fence-1", None)
            .await
            .unwrap();
        assert_eq!(aborted_shards.len(), 4);
        let retired = catalog
            .list_retired_indexes(
                tenant,
                ListRequest {
                    prefix: "",
                    max_results: 50,
                    next_token: None,
                },
            )
            .await
            .unwrap();
        for staged in &aborted_shards {
            assert!(retired.items.iter().any(|r| &r.id == staged));
        }

        // Fresh prepare allocates new staged shard IDs, enters CuttingOver, and commits v2 atomically.
        let staging2 = catalog
            .prepare_index_rebalance(tenant, "bucket", "idx", 1, "fence-2", &expand_plan)
            .await
            .unwrap();
        assert!(
            staging2.target_shards[4..]
                .iter()
                .all(|s| !aborted_shards.contains(s))
        );
        let cutover = catalog
            .begin_index_rebalance_cutover(
                tenant,
                "bucket",
                "idx",
                1,
                "fence-2",
                staging2.pending.executor_epoch,
            )
            .await
            .unwrap();
        assert_eq!(cutover.phase, PendingRebalancePhase::CuttingOver);
        let committed = catalog
            .commit_index_rebalance(
                tenant,
                "bucket",
                "idx",
                1,
                "fence-2",
                staging2.pending.executor_epoch,
            )
            .await
            .unwrap();
        assert_eq!(
            committed.last_committed_rebalance,
            Some(CommittedRebalanceReceipt {
                fencing_token: "fence-2".into(),
                from_version: 1,
                to_version: 2,
                executor_epoch: staging2.pending.executor_epoch,
            })
        );
        assert_eq!(committed.shard_ids.len(), 8);
        assert_eq!(&committed.shard_ids[..4], &initial.shard_ids[..4]);
        assert_eq!(committed.shard_buckets.len(), 8);
        assert_eq!(&committed.shard_buckets[..4], &initial.shard_buckets[..4]);
        assert_eq!(
            committed
                .virtual_partition_map
                .as_ref()
                .unwrap()
                .map_version(),
            2
        );

        // Staged rebalance shards count against MAX_TENANT_RESOURCES budget (12,288).
        for b_idx in 0..12usize {
            catalog
                .create_bucket(tenant, &format!("cap-{b_idx:02}"))
                .await
                .unwrap();
        }
        catalog
            .change(tenant, |state| {
                let mut remaining = MAX_TENANT_RESOURCES - 30;
                for b_idx in 0..12usize {
                    let b_name = format!("cap-{b_idx:02}");
                    let count = remaining.min(MAX_CATALOG_ITEMS);
                    remaining -= count;
                    let bkt = state.buckets.get_mut(&b_name).unwrap();
                    for ord in 0..count {
                        let name = format!("pad-{b_idx:02}-{ord:04}");
                        bkt.indexes.insert(
                            name.clone(),
                            CatalogIndex {
                                record: IndexRecord {
                                    bucket: b_name.clone(),
                                    name,
                                    id: IndexId {
                                        tenant: tenant.into(),
                                        index: uuid::Uuid::new_v4().simple().to_string(),
                                    },
                                    shard_ids: Vec::new(),
                                    shard_buckets: Vec::new(),
                                    shard_routing: ShardRouting::KeyHash,
                                    virtual_partition_map: None,
                                    write_fence_epoch: 0,
                                    last_committed_rebalance: None,
                                    schema: schema.clone(),
                                    created_at_ms: 2,
                                    non_filterable_metadata_keys: Vec::new(),
                                    tags: BTreeMap::new(),
                                },
                                phase: IndexPhase::Active,
                                pending_rebalance: None,
                            },
                        );
                    }
                }
                Ok(Change::Store(()))
            })
            .await
            .unwrap();
        let big_expand = committed
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .plan_rebalance_balanced(32)
            .unwrap();
        let cap_err = catalog
            .prepare_index_rebalance(tenant, "bucket", "idx", 2, "fence-budget", &big_expand)
            .await
            .unwrap_err();
        assert!(
            matches!(cap_err, CatalogError::Capacity),
            "expected CatalogError::Capacity when staged shards exceed 12,288, got {cap_err:?}"
        );
    }

    #[tokio::test]
    async fn rebalance_plan_validation_rejects_incomplete_or_mismatched_moves() {
        let backend = Arc::new(InMemory::new());
        let metadata =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let catalog = ObjectCatalog::new(backend, "test", None, metadata).unwrap();
        let tenant = "tenant-c1";
        catalog.create_bucket(tenant, "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let initial = catalog
            .create_sharded_index_with_virtual_partitions(
                tenant,
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                4,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let v1_map = initial.virtual_partition_map.clone().unwrap();
        let valid_plan = v1_map.plan_expand(8).unwrap();
        assert!(valid_plan.moves().len() >= 2);

        let truncated_moves = valid_plan.moves()[..valid_plan.moves().len() - 1].to_vec();
        let incomplete_plan =
            s3v_format::RebalancePlan::from_parts(valid_plan.next_map().clone(), truncated_moves)
                .unwrap();

        let mut wrong_from_moves = valid_plan.moves().to_vec();
        wrong_from_moves[0].from_shard = (wrong_from_moves[0].from_shard + 1) % 4;
        if wrong_from_moves[0].from_shard == wrong_from_moves[0].to_shard {
            wrong_from_moves[0].from_shard = (wrong_from_moves[0].from_shard + 1) % 4;
        }
        let mismatched_from_plan =
            s3v_format::RebalancePlan::from_parts(valid_plan.next_map().clone(), wrong_from_moves)
                .unwrap();

        let mut alt_owners = valid_plan.next_map().owners().to_vec();
        alt_owners[0] = 7;
        let forged_next = s3v_format::VirtualPartitionMap::from_parts(
            2,
            8,
            valid_plan.next_map().pin_shard_count(),
            ShardRouting::KeyHash,
            alt_owners,
        )
        .unwrap();
        let forged_plan =
            s3v_format::RebalancePlan::from_parts(forged_next, valid_plan.moves().to_vec())
                .unwrap();

        for (case_name, bad_plan) in [
            ("incomplete-moves", &incomplete_plan),
            ("mismatched-from-shard", &mismatched_from_plan),
            ("missing-owner-change-move", &forged_plan),
        ] {
            let err = catalog
                .prepare_index_rebalance(tenant, "bucket", "idx", 1, case_name, bad_plan)
                .await
                .unwrap_err();
            assert!(
                matches!(err, CatalogError::Invalid(_)),
                "case {case_name}: expected Invalid, got {err:?}"
            );
        }

        // Persisted PendingRebalance failing validate_against must be rejected on CatalogState::decode.
        let mut corrupt_state = CatalogState::empty(tenant).unwrap();
        corrupt_state.buckets.insert(
            "bucket".into(),
            StoredBucket {
                record: BucketRecord {
                    name: "bucket".into(),
                    id: uuid::Uuid::new_v4().simple().to_string(),
                    created_at_ms: 1,
                    tags: BTreeMap::new(),
                    policy: None,
                },
                indexes: BTreeMap::from([(
                    "idx".into(),
                    CatalogIndex {
                        record: initial.clone(),
                        phase: IndexPhase::Active,
                        pending_rebalance: Some(PendingRebalance {
                            fencing_token: "tok-corrupt".into(),
                            expected_map_version: 1,
                            plan: incomplete_plan,
                            staged_shard_ids: (0..4)
                                .map(|_| IndexId {
                                    tenant: tenant.into(),
                                    index: uuid::Uuid::new_v4().simple().to_string(),
                                })
                                .collect(),
                            staged_shard_buckets: Vec::new(),
                            phase: PendingRebalancePhase::Staging,
                            executor_epoch: 2,
                            cutover_fence_epoch: 0,
                        }),
                    },
                )]),
            },
        );
        let corrupt_bytes = corrupt_state.encode_cas_payload().unwrap();
        assert!(matches!(
            CatalogState::decode(tenant, &corrupt_bytes),
            Err(CatalogError::Corrupt)
        ));
    }

    struct PausingRetireMetadata {
        inner: Arc<dyn CatalogMetadata>,
        pause_on_first_retire: std::sync::atomic::AtomicBool,
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        retired: tokio::sync::Mutex<Vec<IndexId>>,
        create_hook: std::sync::Mutex<
            Option<(
                tokio::sync::oneshot::Sender<IndexId>,
                tokio::sync::oneshot::Receiver<()>,
            )>,
        >,
        post_create_hook: std::sync::Mutex<
            Option<(
                tokio::sync::oneshot::Sender<IndexId>,
                tokio::sync::oneshot::Receiver<()>,
            )>,
        >,
    }

    #[async_trait]
    impl CatalogMetadata for PausingRetireMetadata {
        async fn create_index(
            &self,
            id: &IndexId,
            schema: &IndexSchema,
        ) -> std::result::Result<(), MetadataError> {
            let hook = self.create_hook.lock().unwrap().take();
            if let Some((entered_tx, release_rx)) = hook {
                let _ = entered_tx.send(id.clone());
                let _ = release_rx.await;
            }
            self.inner.create_index(id, schema).await?;
            let post_hook = self.post_create_hook.lock().unwrap().take();
            if let Some((entered_tx, release_rx)) = post_hook {
                let _ = entered_tx.send(id.clone());
                let _ = release_rx.await;
            }
            Ok(())
        }

        async fn retire_resource(
            &self,
            id: &IndexId,
        ) -> std::result::Result<s3v_proto::ResourceRetirement, MetadataError> {
            self.retired.lock().await.push(id.clone());
            if self.pause_on_first_retire.swap(false, Ordering::SeqCst) {
                let wait_release = self.release.notified();
                tokio::pin!(wait_release);
                wait_release.as_mut().enable();
                self.entered.notify_one();
                wait_release.await;
            }
            self.inner.retire_resource(id).await
        }

        async fn retired_lifecycle_view(
            &self,
            id: &IndexId,
        ) -> std::result::Result<s3v_proto::LifecycleView, MetadataError> {
            self.inner.retired_lifecycle_view(id).await
        }

        async fn fence_rebalance_epoch(
            &self,
            id: &IndexId,
            base_owner: &str,
            rebalance_epoch: u64,
        ) -> std::result::Result<(), MetadataError> {
            self.inner
                .fence_rebalance_epoch(id, base_owner, rebalance_epoch)
                .await
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_abort_and_commit_fenced_when_retire_pauses() {
        let backend = Arc::new(InMemory::new());
        let raw_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let pausing_meta = Arc::new(PausingRetireMetadata {
            inner: raw_meta,
            pause_on_first_retire: std::sync::atomic::AtomicBool::new(false),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            retired: tokio::sync::Mutex::new(Vec::new()),
            create_hook: std::sync::Mutex::new(None),
            post_create_hook: std::sync::Mutex::new(None),
        });
        let catalog = Arc::new(
            ObjectCatalog::new(backend, "test", None, pausing_meta.clone())
                .unwrap()
                .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
        );
        let tenant = "tenant-c2";
        catalog.create_bucket(tenant, "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let initial = catalog
            .create_sharded_index_with_virtual_partitions(
                tenant,
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                4,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let plan = initial
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .plan_expand(8)
            .unwrap();
        let staging = catalog
            .prepare_index_rebalance(tenant, "bucket", "idx", 1, "tok-c2", &plan)
            .await
            .unwrap();
        let expected_staged = staging.pending.staged_shard_ids.clone();

        pausing_meta
            .pause_on_first_retire
            .store(true, Ordering::SeqCst);
        let abort_catalog = Arc::clone(&catalog);
        let abort_task = tokio::spawn(async move {
            abort_catalog
                .abort_index_rebalance(tenant, "bucket", "idx", 1, "tok-c2", None)
                .await
        });

        // Wait until CAS transitioned pending_rebalance.phase to Aborting and retire_resource started.
        tokio::time::timeout(Duration::from_secs(10), entered.notified())
            .await
            .expect("abort timed out entering retire_resource");
        let pending_mid = catalog
            .get_pending_rebalance(tenant, "bucket", "idx")
            .await
            .unwrap()
            .expect("pending rebalance must remain Aborting until cleanup finishes");
        assert_eq!(pending_mid.phase, PendingRebalancePhase::Aborting);

        // Concurrent commit or re-prepare must be fenced while abort is in progress.
        assert!(matches!(
            catalog
                .commit_index_rebalance(
                    tenant,
                    "bucket",
                    "idx",
                    1,
                    "tok-c2",
                    staging.pending.executor_epoch
                )
                .await,
            Err(CatalogError::Conflict)
        ));
        assert!(matches!(
            catalog
                .prepare_index_rebalance(tenant, "bucket", "idx", 1, "tok-c2", &plan)
                .await,
            Err(CatalogError::Conflict)
        ));

        release.notify_one();
        let aborted = tokio::time::timeout(Duration::from_secs(10), abort_task)
            .await
            .expect("abort task timed out after release")
            .unwrap()
            .unwrap();
        assert_eq!(aborted, expected_staged);

        // Active v1 shards stayed intact and untouched by retire_resource; pending cleared cleanly.
        let current = catalog.get_index(tenant, "bucket", "idx").await.unwrap();
        assert_eq!(current.shard_ids, initial.shard_ids);
        assert_eq!(
            current
                .virtual_partition_map
                .as_ref()
                .unwrap()
                .map_version(),
            1
        );
        assert!(
            catalog
                .get_pending_rebalance(tenant, "bucket", "idx")
                .await
                .unwrap()
                .is_none()
        );
        let retired_calls = pausing_meta.retired.lock().await;
        for active in &initial.shard_ids {
            assert!(
                !retired_calls.contains(active),
                "active shard {active:?} must never be retired"
            );
        }
        let deleted = catalog
            .list_retired_indexes(
                tenant,
                ListRequest {
                    prefix: "",
                    max_results: 50,
                    next_token: None,
                },
            )
            .await
            .unwrap();
        for staged in &aborted {
            assert!(deleted.items.iter().any(|r| &r.id == staged));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn delayed_shard_activation_after_abort_retires_orphan() {
        let backend = Arc::new(InMemory::new());
        let raw_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let (create_entered_tx, create_entered_rx) = tokio::sync::oneshot::channel();
        let (create_release_tx, create_release_rx) = tokio::sync::oneshot::channel();
        let pausing_meta = Arc::new(PausingRetireMetadata {
            inner: raw_meta.clone(),
            pause_on_first_retire: std::sync::atomic::AtomicBool::new(false),
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            retired: tokio::sync::Mutex::new(Vec::new()),
            create_hook: std::sync::Mutex::new(None),
            post_create_hook: std::sync::Mutex::new(None),
        });
        let catalog = Arc::new(
            ObjectCatalog::new(backend, "test", None, pausing_meta.clone())
                .unwrap()
                .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
        );
        let tenant = "tenant-h3-04";
        catalog.create_bucket(tenant, "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let initial = catalog
            .create_sharded_index_with_virtual_partitions(
                tenant,
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                4,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let plan = initial
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .plan_expand(8)
            .unwrap();

        *pausing_meta.create_hook.lock().unwrap() = Some((create_entered_tx, create_release_rx));
        let prepare_catalog = Arc::clone(&catalog);
        let prepare_plan = plan.clone();
        let prepare_task = tokio::spawn(async move {
            prepare_catalog
                .prepare_index_rebalance(tenant, "bucket", "idx", 1, "tok-h3-04", &prepare_plan)
                .await
        });

        let created_shard = tokio::time::timeout(Duration::from_secs(5), create_entered_rx)
            .await
            .expect("create_index timed out")
            .unwrap();

        // Admin aborts while create_index is paused (retire sees NotFound and clears pending_rebalance).
        let aborted = catalog
            .abort_index_rebalance(tenant, "bucket", "idx", 1, "tok-h3-04", None)
            .await
            .unwrap();
        assert!(aborted.contains(&created_shard));
        assert!(
            catalog
                .get_pending_rebalance(tenant, "bucket", "idx")
                .await
                .unwrap()
                .is_none()
        );

        // Delayed create_index completes; post-create revalidation must observe abort, retire orphan, and fail with Conflict.
        let _ = create_release_tx.send(());
        let prepare_err = prepare_task
            .await
            .unwrap()
            .expect_err("delayed activation after abort must fail with Conflict");
        assert!(matches!(prepare_err, CatalogError::Conflict));

        let view = raw_meta
            .retired_lifecycle_view(&created_shard)
            .await
            .expect("orphaned staged shard must be durably closed/retired in metadata");
        assert!(view.revision >= 1);
        let deleted = catalog
            .list_retired_indexes(
                tenant,
                ListRequest {
                    prefix: "",
                    max_results: 50,
                    next_token: None,
                },
            )
            .await
            .unwrap();
        assert!(deleted.items.iter().any(|r| r.id == created_shard));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn superseded_activation_never_retires_successor_staged_or_committed_shard() {
        for commit_successor_before_release in [true, false] {
            let backend = Arc::new(InMemory::new());
            let raw_meta =
                Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
            let (post_entered_tx, post_entered_rx) = tokio::sync::oneshot::channel();
            let (post_release_tx, post_release_rx) = tokio::sync::oneshot::channel();
            let pausing_meta = Arc::new(PausingRetireMetadata {
                inner: raw_meta.clone(),
                pause_on_first_retire: std::sync::atomic::AtomicBool::new(false),
                entered: Arc::new(tokio::sync::Notify::new()),
                release: Arc::new(tokio::sync::Notify::new()),
                retired: tokio::sync::Mutex::new(Vec::new()),
                create_hook: std::sync::Mutex::new(None),
                post_create_hook: std::sync::Mutex::new(None),
            });
            let catalog_a = Arc::new(
                ObjectCatalog::new(backend.clone(), "test", None, pausing_meta.clone())
                    .unwrap()
                    .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
            );
            let catalog_b = Arc::new(
                ObjectCatalog::new(backend.clone(), "test", None, raw_meta.clone())
                    .unwrap()
                    .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
            );
            let tenant = if commit_successor_before_release {
                "tenant-c4-01-commit"
            } else {
                "tenant-c4-01-staging"
            };
            catalog_a.create_bucket(tenant, "bucket").await.unwrap();
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            };
            let initial = catalog_a
                .create_sharded_index_with_virtual_partitions(
                    tenant,
                    "bucket",
                    "idx",
                    &schema,
                    Vec::new(),
                    4,
                    16,
                    ShardRouting::KeyHash,
                )
                .await
                .unwrap();
            let plan = initial
                .virtual_partition_map
                .as_ref()
                .unwrap()
                .plan_expand(8)
                .unwrap();

            *pausing_meta.post_create_hook.lock().unwrap() =
                Some((post_entered_tx, post_release_rx));

            // Executor A stages and activates first new shard, pausing right AFTER physical creation
            // and BEFORE its post-create ownership check.
            let task_a = tokio::spawn({
                let catalog_a = Arc::clone(&catalog_a);
                let plan = plan.clone();
                async move {
                    catalog_a
                        .prepare_index_rebalance(tenant, "bucket", "idx", 1, "tok-c4-01", &plan)
                        .await
                }
            });
            let shared_shard = tokio::time::timeout(Duration::from_secs(5), post_entered_rx)
                .await
                .expect("executor A timed out at post_create_hook")
                .unwrap();

            // Successor B takes over the same staged rebalance, reusing shared_shard.
            let staged_b = catalog_b
                .prepare_index_rebalance(tenant, "bucket", "idx", 1, "tok-c4-01", &plan)
                .await
                .unwrap();
            assert!(staged_b.pending.staged_shard_ids.contains(&shared_shard));

            let committed_fence_epoch = if commit_successor_before_release {
                catalog_b
                    .begin_index_rebalance_cutover(
                        tenant,
                        "bucket",
                        "idx",
                        1,
                        "tok-c4-01",
                        staged_b.pending.executor_epoch,
                    )
                    .await
                    .unwrap();
                let committed_b = catalog_b
                    .commit_index_rebalance(
                        tenant,
                        "bucket",
                        "idx",
                        1,
                        "tok-c4-01",
                        staged_b.pending.executor_epoch,
                    )
                    .await
                    .unwrap();
                assert!(committed_b.shard_ids.contains(&shared_shard));

                // Write and acknowledge a real document through the committed successor BEFORE
                // releasing superseded Executor A.
                let writer = if committed_b.write_fence_epoch > 0 {
                    let scoped = s3v_commit::format_scoped_writer_owner(
                        "successor-doc-writer",
                        None,
                        Some(committed_b.write_fence_epoch),
                    )
                    .unwrap();
                    raw_meta
                        .claim_writer_for_fence_epochs(
                            &shared_shard,
                            &scoped,
                            s3v_commit::WriterFenceEpochs {
                                cell: 0,
                                rebalance: committed_b.write_fence_epoch,
                            },
                        )
                        .await
                        .unwrap()
                } else {
                    raw_meta
                        .claim_writer(&shared_shard, "successor-doc-writer")
                        .await
                        .unwrap()
                };
                let doc = s3v_proto::Document {
                    key: "ack-doc".into(),
                    vector: vec![0.25, 0.5, 0.75, 1.0],
                    metadata: Default::default(),
                    text: Some("acknowledged before superseded release".into()),
                };
                let batch = s3v_proto::WalBatch {
                    format_version: FORMAT_VERSION,
                    index: shared_shard.clone(),
                    schema_version: FORMAT_VERSION,
                    request_id: "req-l5-02-ack".into(),
                    mutations: vec![s3v_proto::Mutation::Upsert { document: doc }],
                };
                let digest = s3v_format::layout::checksum(&serde_json::to_vec(&batch).unwrap());
                let token = raw_meta
                    .commit_slot(&shared_shard, &writer, &batch, &digest)
                    .await
                    .unwrap();
                assert_eq!(token.last_sequence, 1);
                committed_b.write_fence_epoch
            } else {
                0
            };

            // Release superseded executor A: it MUST fail with Conflict and MUST NOT retire shared_shard.
            let _ = post_release_tx.send(());
            let err_a = task_a
                .await
                .unwrap()
                .expect_err("superseded executor A must fail with Conflict");
            assert!(matches!(err_a, CatalogError::Conflict), "{err_a:?}");

            assert!(
                raw_meta
                    .retired_lifecycle_view(&shared_shard)
                    .await
                    .is_err(),
                "authoritative/retained shard {shared_shard:?} must NEVER be retired by superseded A"
            );
            assert!(
                pausing_meta.retired.lock().await.is_empty(),
                "retire_resource must not be invoked on shard owned by B"
            );
            let retired = catalog_b
                .list_retired_indexes(tenant, ListRequest::default())
                .await
                .unwrap();
            assert!(
                !retired.items.iter().any(|r| r.id == shared_shard),
                "no retirement receipt may exist for {shared_shard:?}"
            );

            // Successor B still owns/activates shared_shard cleanly if it was still Staging.
            let final_fence_epoch = if !commit_successor_before_release {
                catalog_b
                    .begin_index_rebalance_cutover(
                        tenant,
                        "bucket",
                        "idx",
                        1,
                        "tok-c4-01",
                        staged_b.pending.executor_epoch,
                    )
                    .await
                    .unwrap();
                let committed_b = catalog_b
                    .commit_index_rebalance(
                        tenant,
                        "bucket",
                        "idx",
                        1,
                        "tok-c4-01",
                        staged_b.pending.executor_epoch,
                    )
                    .await
                    .unwrap();
                assert!(committed_b.shard_ids.contains(&shared_shard));
                assert!(
                    raw_meta
                        .retired_lifecycle_view(&shared_shard)
                        .await
                        .is_err()
                );
                committed_b.write_fence_epoch
            } else {
                // Reconstruct fresh metadata + catalog runtime and verify the acknowledged doc
                // survives and remains readable on shared_shard.
                let fresh_meta = Arc::new(
                    s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap(),
                );
                let fresh_catalog =
                    ObjectCatalog::new(backend.clone(), "test", None, fresh_meta.clone()).unwrap();
                let fresh_idx = fresh_catalog
                    .get_index(tenant, "bucket", "idx")
                    .await
                    .unwrap();
                assert!(fresh_idx.shard_ids.contains(&shared_shard));
                let snap = fresh_meta.snapshot(&shared_shard).await.unwrap();
                assert_eq!(snap.cursor, 1);
                assert_eq!(snap.wal.len(), 1);
                let reader_blob = s3v_objstore::ObjectStoreBlob::new(backend.clone());
                let (obj_ref, slot_bytes) = reader_blob
                    .observe_object(snap.wal[0].object.key.clone())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(obj_ref, snap.wal[0].object);
                let decoded_slot = s3v_format::slot::decode_slot(
                    &slot_bytes,
                    &shared_shard,
                    &schema,
                    snap.wal[0].object.key.as_str(),
                )
                .unwrap();
                match decoded_slot {
                    s3v_proto::slot::SlotRecord::Data(data) => match &data.batch.mutations[0] {
                        s3v_proto::Mutation::Upsert { document } => {
                            assert_eq!(document.key, "ack-doc");
                        }
                        other => panic!("unexpected mutation: {other:?}"),
                    },
                    other => panic!("unexpected slot record: {other:?}"),
                }
                committed_fence_epoch
            };

            // Physical shard accepts live fenced metadata writer claim after superseded A exited.
            raw_meta
                .fence_rebalance_epoch(&shared_shard, "post-a-writer", final_fence_epoch + 1)
                .await
                .unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn superseded_activation_during_aborting_never_corrupts_catalog() {
        let backend = Arc::new(InMemory::new());
        let raw_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let (post_entered_tx, post_entered_rx) = tokio::sync::oneshot::channel();
        let (post_release_tx, post_release_rx) = tokio::sync::oneshot::channel();
        let pausing_meta_a = Arc::new(PausingRetireMetadata {
            inner: raw_meta.clone(),
            pause_on_first_retire: std::sync::atomic::AtomicBool::new(false),
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            retired: tokio::sync::Mutex::new(Vec::new()),
            create_hook: std::sync::Mutex::new(None),
            post_create_hook: std::sync::Mutex::new(None),
        });
        let retire_entered = Arc::new(tokio::sync::Notify::new());
        let retire_release = Arc::new(tokio::sync::Notify::new());
        let pausing_meta_b = Arc::new(PausingRetireMetadata {
            inner: raw_meta.clone(),
            pause_on_first_retire: std::sync::atomic::AtomicBool::new(false),
            entered: retire_entered.clone(),
            release: retire_release.clone(),
            retired: tokio::sync::Mutex::new(Vec::new()),
            create_hook: std::sync::Mutex::new(None),
            post_create_hook: std::sync::Mutex::new(None),
        });
        let catalog_a = Arc::new(
            ObjectCatalog::new(backend.clone(), "test", None, pausing_meta_a.clone())
                .unwrap()
                .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
        );
        let catalog_b = Arc::new(
            ObjectCatalog::new(backend.clone(), "test", None, pausing_meta_b.clone())
                .unwrap()
                .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
        );
        let tenant = "tenant-c5-01";
        catalog_a.create_bucket(tenant, "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let initial = catalog_a
            .create_sharded_index_with_virtual_partitions(
                tenant,
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                4,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let unrelated = catalog_a
            .create_index(tenant, "bucket", "unrelated", &schema)
            .await
            .unwrap();
        let plan = initial
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .plan_expand(8)
            .unwrap();

        *pausing_meta_a.post_create_hook.lock().unwrap() = Some((post_entered_tx, post_release_rx));
        let task_a = tokio::spawn({
            let catalog_a = Arc::clone(&catalog_a);
            async move {
                catalog_a
                    .prepare_index_rebalance(tenant, "bucket", "idx", 1, "tok-c5-01", &plan)
                    .await
            }
        });
        let shard_s = tokio::time::timeout(Duration::from_secs(5), post_entered_rx)
            .await
            .expect("executor A timed out at post_create_hook")
            .unwrap();

        // Start abort on B and pause while pending_rebalance is durably in Phase::Aborting.
        pausing_meta_b
            .pause_on_first_retire
            .store(true, Ordering::SeqCst);
        let task_b = tokio::spawn({
            let catalog_b = Arc::clone(&catalog_b);
            async move {
                catalog_b
                    .abort_index_rebalance(tenant, "bucket", "idx", 1, "tok-c5-01", None)
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), retire_entered.notified())
            .await
            .expect("abort B timed out entering retire_resource");
        let mid_pending = catalog_a
            .get_pending_rebalance(tenant, "bucket", "idx")
            .await
            .unwrap()
            .expect("pending_rebalance must be Aborting");
        assert_eq!(mid_pending.phase, PendingRebalancePhase::Aborting);
        assert!(mid_pending.staged_shard_ids.contains(&shard_s));

        // Resume A while B is durably Aborting: A must fail with Conflict without corrupting the
        // tenant catalog by duplicating shard_s into deleted_indexes.
        let _ = post_release_tx.send(());
        let err_a = task_a
            .await
            .unwrap()
            .expect_err("superseded executor A must fail with Conflict during Aborting");
        assert!(matches!(err_a, CatalogError::Conflict), "{err_a:?}");
        assert!(
            pausing_meta_a.retired.lock().await.is_empty(),
            "superseded executor A must not steal retirement during Aborting"
        );

        // Reopen fresh catalog while B is still Aborting; tenant catalog must decode cleanly and
        // unrelated index access must continue working.
        let fresh_catalog =
            ObjectCatalog::new(backend.clone(), "test", None, raw_meta.clone()).unwrap();
        let loaded_unrelated = fresh_catalog
            .get_index(tenant, "bucket", "unrelated")
            .await
            .expect("unrelated index lookup must succeed while idx is Aborting");
        assert_eq!(loaded_unrelated.id, unrelated.id);
        let reopened_pending = fresh_catalog
            .get_pending_rebalance(tenant, "bucket", "idx")
            .await
            .unwrap()
            .expect("pending_rebalance must remain Aborting until B finishes");
        assert_eq!(reopened_pending.phase, PendingRebalancePhase::Aborting);
        assert!(
            !fresh_catalog
                .list_retired_indexes(tenant, ListRequest::default())
                .await
                .unwrap()
                .items
                .iter()
                .any(|r| r.id == shard_s)
        );

        // Release B: abort finishes cleanly and retires shard_s.
        retire_release.notify_one();
        let aborted = tokio::time::timeout(Duration::from_secs(10), task_b)
            .await
            .expect("abort B timed out after release")
            .unwrap()
            .unwrap();
        assert!(aborted.contains(&shard_s));
        assert!(
            raw_meta.retired_lifecycle_view(&shard_s).await.is_ok(),
            "abort completion must retire {shard_s:?}"
        );
        assert!(
            fresh_catalog
                .get_pending_rebalance(tenant, "bucket", "idx")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn crashed_delayed_activation_after_abort_recovered_by_fresh_catalog() {
        let backend = Arc::new(InMemory::new());
        let raw_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let (pre_entered_tx, pre_entered_rx) = tokio::sync::oneshot::channel();
        let (pre_release_tx, pre_release_rx) = tokio::sync::oneshot::channel();
        let pausing_meta = Arc::new(PausingRetireMetadata {
            inner: raw_meta.clone(),
            pause_on_first_retire: std::sync::atomic::AtomicBool::new(false),
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            retired: tokio::sync::Mutex::new(Vec::new()),
            create_hook: std::sync::Mutex::new(None),
            post_create_hook: std::sync::Mutex::new(None),
        });
        let catalog_a = Arc::new(
            ObjectCatalog::new(backend.clone(), "test", None, pausing_meta.clone())
                .unwrap()
                .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
        );
        let catalog_b = Arc::new(
            ObjectCatalog::new(backend.clone(), "test", None, raw_meta.clone())
                .unwrap()
                .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
        );
        let tenant = "tenant-h4-03";
        catalog_a.create_bucket(tenant, "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let initial = catalog_a
            .create_sharded_index_with_virtual_partitions(
                tenant,
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                4,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let plan = initial
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .plan_expand(8)
            .unwrap();

        *pausing_meta.create_hook.lock().unwrap() = Some((pre_entered_tx, pre_release_rx));

        let task_a = tokio::spawn({
            let catalog_a = Arc::clone(&catalog_a);
            async move {
                catalog_a
                    .prepare_index_rebalance(tenant, "bucket", "idx", 1, "tok-h4-03", &plan)
                    .await
            }
        });
        let orphan_shard = tokio::time::timeout(Duration::from_secs(5), pre_entered_rx)
            .await
            .expect("create_index pre-hook timed out")
            .unwrap();

        // Admin aborts while A's create_index is in flight: abort establishes durable closed
        // tombstone + secondary receipt and clears pending_rebalance.
        let aborted = catalog_b
            .abort_index_rebalance(tenant, "bucket", "idx", 1, "tok-h4-03", None)
            .await
            .unwrap();
        assert!(aborted.contains(&orphan_shard));
        assert!(
            catalog_b
                .get_pending_rebalance(tenant, "bucket", "idx")
                .await
                .unwrap()
                .is_none()
        );

        // Delayed create_index resumes on A: closed tombstone blocks activation and A fails.
        let _ = pre_release_tx.send(());
        let err_a = task_a.await.unwrap().unwrap_err();
        assert!(matches!(err_a, CatalogError::Conflict), "{err_a:?}");

        // Construct fresh catalog & metadata over the same store and run recovery completion.
        let fresh_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let fresh_catalog = ObjectCatalog::new(backend, "test", None, fresh_meta.clone()).unwrap();
        let retired = fresh_catalog
            .list_retired_indexes(tenant, ListRequest::default())
            .await
            .unwrap();
        assert!(retired.items.iter().any(|r| r.id == orphan_shard));
        for rec in retired.items {
            fresh_catalog
                .complete_index_retirement(tenant, &rec.id)
                .await
                .unwrap();
        }
        assert!(
            fresh_meta
                .retired_lifecycle_view(&orphan_shard)
                .await
                .is_ok(),
            "fresh recovery must retain closed tombstone for aborted orphan {orphan_shard:?}"
        );
        assert!(
            fresh_catalog
                .list_retired_indexes(tenant, ListRequest::default())
                .await
                .unwrap()
                .items
                .is_empty()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn maintenance_before_delayed_activation_blocks_orphan_permanently() {
        let backend = Arc::new(InMemory::new());
        let raw_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let (pre_entered_tx, pre_entered_rx) = tokio::sync::oneshot::channel();
        let (pre_release_tx, pre_release_rx) = tokio::sync::oneshot::channel();
        let pausing_meta = Arc::new(PausingRetireMetadata {
            inner: raw_meta.clone(),
            pause_on_first_retire: std::sync::atomic::AtomicBool::new(false),
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            retired: tokio::sync::Mutex::new(Vec::new()),
            create_hook: std::sync::Mutex::new(None),
            post_create_hook: std::sync::Mutex::new(None),
        });
        let catalog_a = Arc::new(
            ObjectCatalog::new(backend.clone(), "test", None, pausing_meta.clone())
                .unwrap()
                .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
        );
        let catalog_b = Arc::new(
            ObjectCatalog::new(backend.clone(), "test", None, raw_meta.clone())
                .unwrap()
                .with_bucket_pool((0..8).map(|i| format!("bkt-{i}")).collect()),
        );
        let tenant = "tenant-h5-01";
        catalog_a.create_bucket(tenant, "bucket").await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let initial = catalog_a
            .create_sharded_index_with_virtual_partitions(
                tenant,
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                4,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let plan = initial
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .plan_expand(8)
            .unwrap();

        *pausing_meta.create_hook.lock().unwrap() = Some((pre_entered_tx, pre_release_rx));
        let task_a = tokio::spawn({
            let catalog_a = Arc::clone(&catalog_a);
            async move {
                catalog_a
                    .prepare_index_rebalance(tenant, "bucket", "idx", 1, "tok-h5-01", &plan)
                    .await
            }
        });
        let orphan_shard = tokio::time::timeout(Duration::from_secs(5), pre_entered_rx)
            .await
            .expect("create_index pre-hook timed out")
            .unwrap();

        // Abort and run catalog retirement completion to empty BEFORE A resumes create_index.
        catalog_b
            .abort_index_rebalance(tenant, "bucket", "idx", 1, "tok-h5-01", None)
            .await
            .unwrap();
        let retired = catalog_b
            .list_retired_indexes(tenant, ListRequest::default())
            .await
            .unwrap();
        assert!(retired.items.iter().any(|r| r.id == orphan_shard));
        for rec in retired.items {
            catalog_b
                .complete_index_retirement(tenant, &rec.id)
                .await
                .unwrap();
        }
        assert!(
            catalog_b
                .list_retired_indexes(tenant, ListRequest::default())
                .await
                .unwrap()
                .items
                .is_empty()
        );

        // Resume A's delayed create_index after maintenance already finished: tombstone must block
        // delayed creation and prevent any open orphan.
        let _ = pre_release_tx.send(());
        let err_a = task_a.await.unwrap().unwrap_err();
        assert!(matches!(err_a, CatalogError::Conflict), "{err_a:?}");

        let fresh_meta =
            Arc::new(s3v_commit::ObjectMetadata::new(backend.clone(), "test", None).unwrap());
        let fresh_catalog = ObjectCatalog::new(backend, "test", None, fresh_meta.clone()).unwrap();
        assert!(
            fresh_meta
                .retired_lifecycle_view(&orphan_shard)
                .await
                .is_ok()
        );
        assert!(matches!(
            fresh_meta.claim_writer(&orphan_shard, "late-writer").await,
            Err(CommitError::NotFound)
        ));
        assert!(matches!(
            fresh_meta.create_index(&orphan_shard, &schema).await,
            Err(CommitError::NotFound)
        ));
        assert!(
            fresh_catalog
                .list_retired_indexes(tenant, ListRequest::default())
                .await
                .unwrap()
                .items
                .is_empty()
        );
    }
}
