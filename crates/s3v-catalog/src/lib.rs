//! Bounded tenant catalogs, authenticated pagination and conditional object state.
//!
//! Catalog reservations and index-head transitions are deliberately separate:
//! each catalog mutation is one observed-version CAS against its tenant object.
#![forbid(unsafe_code)]

mod object;

use async_trait::async_trait;
use hmac::{Hmac, KeyInit, Mac};
pub use object::{
    ObjectCatalog, PlacementObserver, RecoveryCatalogResource, RecoveryCatalogSnapshot,
    TenantBucketPoolResolver,
};
use s3v_commit::CommitError;
pub use s3v_format::{PartitionMove, RebalancePlan, ShardRouting, VirtualPartitionMap};
use s3v_proto::{FORMAT_VERSION, IndexSchema};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use zeroize::Zeroizing;

pub const MAX_CATALOG_ITEMS: usize = 1024;
pub const MAX_PAGE_SIZE: usize = 500;
pub const MAX_RETIRED_PENDING: usize = 1024;
pub const MAX_NON_FILTERABLE_METADATA_KEYS: usize = 10;
pub const MAX_BUCKET_POLICY_BYTES: usize = 20 * 1024;
pub const MAX_RESOURCE_TAGS: usize = 50;
pub const MAX_TAG_KEY_CHARS: usize = 128;
pub const MAX_TAG_VALUE_CHARS: usize = 256;
/// Maximum lifetime of an object-backed paginated walk, not of each retry.
pub const LISTING_TTL_MS: u64 = 30_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagTarget<'a> {
    Bucket(&'a str),
    Index { bucket: &'a str, index: &'a str },
}

#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("tenant policy denies operation")]
    PolicyDenied,
    #[error("tenant quota exceeded: {0}")]
    QuotaExceeded(&'static str),
    #[error("invalid catalog input: {0}")]
    Invalid(String),
    #[error("catalog resource not found")]
    NotFound,
    #[error("catalog resource conflicts with existing configuration")]
    Conflict,
    #[error("catalog changed; restart pagination")]
    StalePage,
    #[error("catalog capacity exceeded")]
    Capacity,
    #[error("catalog dependency unavailable")]
    Dependency(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("catalog write outcome unknown; reconcile by name")]
    UnknownOutcome,
    #[error("catalog metadata is corrupt")]
    Corrupt,
    #[error("catalog operation unsupported")]
    Unsupported,
}
pub type CatalogResult<T> = std::result::Result<T, CatalogError>;
/// Typed transport for the narrow metadata boundary. Semantic core errors are
/// recognized without flattening the original dependency or cipher source.
pub type MetadataError = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BucketRecord {
    pub name: String,
    pub id: String,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tags: BTreeMap<String, String>,
}
/// Durable receipt identifying the committed online rebalance operation on [`IndexRecord`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CommittedRebalanceReceipt {
    pub fencing_token: String,
    pub from_version: u64,
    pub to_version: u64,
    pub executor_epoch: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct IndexRecord {
    pub bucket: String,
    pub name: String,
    pub id: s3v_proto::IndexId,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_ids: Vec<s3v_proto::IndexId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_buckets: Vec<String>,
    #[serde(default, skip_serializing_if = "ShardRouting::is_default")]
    pub shard_routing: ShardRouting,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_partition_map: Option<VirtualPartitionMap>,
    #[serde(default)]
    pub write_fence_epoch: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_committed_rebalance: Option<CommittedRebalanceReceipt>,
    pub schema: IndexSchema,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub non_filterable_metadata_keys: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tags: BTreeMap<String, String>,
}

/// Lifecycle phase for a durable online rebalance control-plane record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PendingRebalancePhase {
    #[default]
    Staging,
    CuttingOver,
    Aborting,
}

/// Durable control-plane lease for an in-flight online rebalance / shard-split.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PendingRebalance {
    pub fencing_token: String,
    pub expected_map_version: u64,
    pub plan: RebalancePlan,
    pub staged_shard_ids: Vec<s3v_proto::IndexId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub staged_shard_buckets: Vec<String>,
    #[serde(default)]
    pub phase: PendingRebalancePhase,
    #[serde(default)]
    pub executor_epoch: u64,
    #[serde(default)]
    pub cutover_fence_epoch: u64,
}

/// Prepared target-shard layout returned when fencing a new online rebalance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebalanceStaging {
    pub current_record: IndexRecord,
    pub pending: PendingRebalance,
    pub target_shards: Vec<s3v_proto::IndexId>,
}

impl IndexRecord {
    /// Returns the physical shard identities backing this logical index.
    pub fn effective_shards(&self) -> &[s3v_proto::IndexId] {
        if self.shard_ids.is_empty() {
            std::slice::from_ref(&self.id)
        } else {
            &self.shard_ids
        }
    }

    /// Returns `(shard_id, bucket_name)` pairs when every shard has a pinned bucket.
    pub fn shard_bucket_assignments(&self) -> Vec<(&s3v_proto::IndexId, &str)> {
        let shards = self.effective_shards();
        if self.shard_buckets.len() != shards.len() {
            return Vec::new();
        }
        shards
            .iter()
            .zip(self.shard_buckets.iter().map(String::as_str))
            .collect()
    }

    /// Returns the logical shard count (`1` when unsharded).
    pub fn shard_count(&self) -> usize {
        if self.shard_ids.is_empty() {
            1
        } else {
            self.shard_ids.len()
        }
    }

    /// Returns true when the index distributes records across multiple shards.
    pub fn is_sharded(&self) -> bool {
        self.shard_ids.len() > 1
    }

    /// Returns true when requests must enter the virtual-partition / fenced routing plane
    /// (covering multi-shard indexes and single-shard indexes enabled for online virtual-partition splits).
    pub fn uses_sharded_routing(&self) -> bool {
        self.is_sharded() || self.virtual_partition_map.is_some()
    }

    /// Maps `key` to its authoritative physical shard ordinal, honoring any attached
    /// versioned [`VirtualPartitionMap`] and falling back to modulo routing otherwise.
    pub fn shard_for_key(&self, key: &str) -> usize {
        if let Some(map) = &self.virtual_partition_map {
            map.shard_for_key(key)
        } else {
            s3v_format::shard_for_key_with_routing(key, self.shard_count(), self.shard_routing)
        }
    }

    /// Validates any attached [`VirtualPartitionMap`] against this record's shard topology
    /// and routing mode.
    pub fn validate_virtual_partition_map(&self) -> CatalogResult<()> {
        let Some(map) = &self.virtual_partition_map else {
            return Ok(());
        };
        map.validate().map_err(CatalogError::Invalid)?;
        if map.shard_count() != self.shard_count() || map.routing() != self.shard_routing {
            return Err(CatalogError::Invalid(
                "virtual_partition_map disagrees with IndexRecord shard_count or shard_routing"
                    .into(),
            ));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Page<T> {
    pub items: Vec<T>,
    pub next_token: Option<String>,
}
#[derive(Clone, Copy)]
pub struct ListRequest<'a> {
    pub prefix: &'a str,
    pub max_results: usize,
    pub next_token: Option<&'a str>,
}
impl Default for ListRequest<'_> {
    fn default() -> Self {
        Self {
            prefix: "",
            max_results: 100,
            next_token: None,
        }
    }
}
/// Scope filter constraining bucket/namespace listing to exact names and/or prefixes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BucketScopeFilter<'a> {
    pub exact: &'a [String],
    pub prefixes: &'a [String],
}
impl BucketScopeFilter<'_> {
    pub fn is_unrestricted(&self) -> bool {
        self.exact.is_empty() && self.prefixes.is_empty()
    }

    pub fn matches(&self, name: &str) -> bool {
        self.is_unrestricted()
            || self.exact.iter().any(|allowed| allowed == name)
            || self.prefixes.iter().any(|prefix| name.starts_with(prefix))
    }
}

/// Only the index-head operations required by catalog lifecycle orchestration.
/// The composition root retains service-specific history, quota and recovery APIs.
#[async_trait]
pub trait CatalogMetadata: Send + Sync {
    async fn create_index(
        &self,
        id: &s3v_proto::IndexId,
        schema: &IndexSchema,
    ) -> Result<(), MetadataError>;
    async fn retire_resource(
        &self,
        id: &s3v_proto::IndexId,
    ) -> Result<s3v_proto::ResourceRetirement, MetadataError>;
    async fn retired_lifecycle_view(
        &self,
        id: &s3v_proto::IndexId,
    ) -> Result<s3v_proto::LifecycleView, MetadataError>;
    async fn fence_rebalance_epoch(
        &self,
        id: &s3v_proto::IndexId,
        base_owner: &str,
        rebalance_epoch: u64,
    ) -> Result<(), MetadataError>;
}

#[async_trait]
impl CatalogMetadata for s3v_commit::ObjectMetadata {
    async fn create_index(
        &self,
        id: &s3v_proto::IndexId,
        schema: &IndexSchema,
    ) -> Result<(), MetadataError> {
        self.create_index(id, schema)
            .await
            .map_err(|error| Box::new(error) as MetadataError)
    }

    async fn retire_resource(
        &self,
        id: &s3v_proto::IndexId,
    ) -> Result<s3v_proto::ResourceRetirement, MetadataError> {
        self.retire_resource(id)
            .await
            .map_err(|error| Box::new(error) as MetadataError)
    }

    async fn retired_lifecycle_view(
        &self,
        id: &s3v_proto::IndexId,
    ) -> Result<s3v_proto::LifecycleView, MetadataError> {
        self.retired_lifecycle_view(id)
            .await
            .map_err(|error| Box::new(error) as MetadataError)
    }

    async fn fence_rebalance_epoch(
        &self,
        id: &s3v_proto::IndexId,
        base_owner: &str,
        rebalance_epoch: u64,
    ) -> Result<(), MetadataError> {
        self.fence_rebalance_epoch(id, base_owner, rebalance_epoch)
            .await
            .map(|_| ())
            .map_err(|error| Box::new(error) as MetadataError)
    }
}

/// Convert only errors whose consumer semantics are defined by the original
/// catalog. Everything else remains its concrete source under Dependency.
#[doc(hidden)]
pub fn metadata_error(error: MetadataError) -> CatalogError {
    let error = match error.downcast::<CatalogError>() {
        Ok(error) => return *error,
        Err(error) => error,
    };
    if let Some(error) = error
        .downcast_ref::<CommitError>()
        .and_then(commit_semantics)
    {
        return error;
    }
    if let Some(error) = error
        .downcast_ref::<s3v_objstore::Error>()
        .and_then(object_semantics)
    {
        return error;
    }
    CatalogError::Dependency(error)
}

fn commit_semantics(error: &CommitError) -> Option<CatalogError> {
    match error {
        CommitError::Invalid(message) => Some(CatalogError::Invalid(message.clone())),
        CommitError::NotFound => Some(CatalogError::NotFound),
        CommitError::AlreadyExists => Some(CatalogError::Conflict),
        CommitError::QuotaExceeded(kind) => Some(CatalogError::QuotaExceeded(kind)),
        CommitError::Corrupt(_) => Some(CatalogError::Corrupt),
        CommitError::UnknownOutcome => Some(CatalogError::UnknownOutcome),
        CommitError::RecoveryProtected => Some(CatalogError::Conflict),
        CommitError::Object(error) => object_semantics(error),
        _ => None,
    }
}

fn object_semantics(error: &s3v_objstore::Error) -> Option<CatalogError> {
    match error {
        s3v_objstore::Error::Invalid(message) => Some(CatalogError::Invalid(message.clone())),
        s3v_objstore::Error::Corrupt(_) => Some(CatalogError::Corrupt),
        s3v_objstore::Error::UnknownOutcome => Some(CatalogError::UnknownOutcome),
        _ => None,
    }
}

#[async_trait]
pub trait Catalog: Send + Sync {
    async fn list_retired_indexes(
        &self,
        _tenant: &str,
        _request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        Err(CatalogError::Unsupported)
    }
    async fn complete_index_retirement(
        &self,
        _tenant: &str,
        _expected: &s3v_proto::IndexId,
    ) -> CatalogResult<()> {
        Err(CatalogError::Unsupported)
    }

    async fn guarded_delete_index(
        &self,
        _tenant: &str,
        _bucket: &str,
        _name: &str,
        _expected: &s3v_proto::IndexId,
    ) -> CatalogResult<()> {
        Err(CatalogError::Unsupported)
    }
    async fn guarded_delete_bucket(
        &self,
        _tenant: &str,
        _name: &str,
        _expected_bucket_id: &str,
    ) -> CatalogResult<()> {
        Err(CatalogError::Unsupported)
    }

    async fn create_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord>;
    async fn get_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord>;
    async fn list_buckets(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<BucketRecord>>;
    async fn list_buckets_scoped(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
        filter: BucketScopeFilter<'_>,
    ) -> CatalogResult<Page<BucketRecord>> {
        if filter.is_unrestricted() {
            self.list_buckets(tenant, request).await
        } else {
            Err(CatalogError::Unsupported)
        }
    }
    /// Production initializes engine metadata and visible catalog entry atomically.
    async fn create_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
    ) -> CatalogResult<IndexRecord>;
    async fn create_index_with_metadata_config(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
    ) -> CatalogResult<IndexRecord> {
        if non_filterable_metadata_keys.is_empty() {
            self.create_index(tenant, bucket, name, schema).await
        } else {
            Err(CatalogError::Unsupported)
        }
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
        if shard_count <= 1 {
            self.create_index_with_metadata_config(
                tenant,
                bucket,
                name,
                schema,
                non_filterable_metadata_keys,
            )
            .await
        } else {
            Err(CatalogError::Unsupported)
        }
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
        if shard_routing != ShardRouting::KeyHash {
            return Err(CatalogError::Unsupported);
        }
        self.create_sharded_index(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
            shard_count,
        )
        .await
    }
    #[allow(clippy::too_many_arguments)]
    async fn create_sharded_index_with_virtual_partitions(
        &self,
        _tenant: &str,
        _bucket: &str,
        _name: &str,
        _schema: &IndexSchema,
        _non_filterable_metadata_keys: Vec<String>,
        _shard_count: usize,
        _virtual_partitions: usize,
        _shard_routing: ShardRouting,
    ) -> CatalogResult<IndexRecord> {
        Err(CatalogError::Unsupported)
    }
    async fn prepare_index_rebalance(
        &self,
        _tenant: &str,
        _bucket: &str,
        _name: &str,
        _expected_map_version: u64,
        _fencing_token: &str,
        _plan: &RebalancePlan,
    ) -> CatalogResult<RebalanceStaging> {
        Err(CatalogError::Unsupported)
    }
    async fn begin_index_rebalance_cutover(
        &self,
        _tenant: &str,
        _bucket: &str,
        _name: &str,
        _expected_map_version: u64,
        _fencing_token: &str,
        _expected_executor_epoch: u64,
    ) -> CatalogResult<PendingRebalance> {
        Err(CatalogError::Unsupported)
    }
    async fn commit_index_rebalance(
        &self,
        _tenant: &str,
        _bucket: &str,
        _name: &str,
        _expected_map_version: u64,
        _fencing_token: &str,
        _expected_executor_epoch: u64,
    ) -> CatalogResult<IndexRecord> {
        Err(CatalogError::Unsupported)
    }
    async fn abort_index_rebalance(
        &self,
        _tenant: &str,
        _bucket: &str,
        _name: &str,
        _expected_map_version: u64,
        _fencing_token: &str,
        _expected_executor_epoch: Option<u64>,
    ) -> CatalogResult<Vec<s3v_proto::IndexId>> {
        Err(CatalogError::Unsupported)
    }
    async fn get_pending_rebalance(
        &self,
        _tenant: &str,
        _bucket: &str,
        _name: &str,
    ) -> CatalogResult<Option<PendingRebalance>> {
        Err(CatalogError::Unsupported)
    }
    async fn put_bucket_policy(
        &self,
        _tenant: &str,
        _bucket: &str,
        _policy: String,
    ) -> CatalogResult<()> {
        Err(CatalogError::Unsupported)
    }
    async fn get_bucket_policy(
        &self,
        _tenant: &str,
        _bucket: &str,
    ) -> CatalogResult<Option<String>> {
        Err(CatalogError::Unsupported)
    }
    async fn delete_bucket_policy(&self, _tenant: &str, _bucket: &str) -> CatalogResult<()> {
        Err(CatalogError::Unsupported)
    }
    async fn tag_resource(
        &self,
        _tenant: &str,
        _target: TagTarget<'_>,
        _tags: BTreeMap<String, String>,
    ) -> CatalogResult<()> {
        Err(CatalogError::Unsupported)
    }
    async fn untag_resource(
        &self,
        _tenant: &str,
        _target: TagTarget<'_>,
        _tag_keys: &[String],
    ) -> CatalogResult<()> {
        Err(CatalogError::Unsupported)
    }
    async fn list_tags_for_resource(
        &self,
        _tenant: &str,
        _target: TagTarget<'_>,
    ) -> CatalogResult<BTreeMap<String, String>> {
        Err(CatalogError::Unsupported)
    }
    async fn get_index(&self, tenant: &str, bucket: &str, name: &str)
    -> CatalogResult<IndexRecord>;
    /// A backend may resolve a hidden name reservation to resume retirement.
    async fn get_index_for_delete(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<IndexRecord> {
        self.get_index(tenant, bucket, name).await
    }
    async fn list_indexes(
        &self,
        tenant: &str,
        bucket: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>>;
    /// Resource retirement needs a commit/worker fence beyond catalog resolution.
    async fn delete_bucket(&self, tenant: &str, name: &str) -> CatalogResult<()> {
        let record = self.get_bucket(tenant, name).await?;
        self.guarded_delete_bucket(tenant, name, &record.id).await
    }
    async fn delete_index(&self, tenant: &str, bucket: &str, name: &str) -> CatalogResult<()> {
        let record = self.get_index_for_delete(tenant, bucket, name).await?;
        self.guarded_delete_index(tenant, bucket, name, &record.id)
            .await
    }
}
pub fn validate_tenant(tenant: &str) -> CatalogResult<()> {
    if tenant.is_empty()
        || tenant.len() > 128
        || !tenant
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err(CatalogError::Invalid("invalid authenticated tenant".into()));
    }
    Ok(())
}
pub fn validate_bucket_name(name: &str) -> CatalogResult<()> {
    name_valid(name, false)
}
pub fn validate_index_name(name: &str) -> CatalogResult<()> {
    name_valid(name, true)
}
fn name_valid(name: &str, index: bool) -> CatalogResult<()> {
    let alnum = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    if !(3..=63).contains(&name.len())
        || !name
            .bytes()
            .all(|b| alnum(b) || b == b'-' || (index && b == b'.'))
        || !name.as_bytes().first().copied().is_some_and(alnum)
        || !name.as_bytes().last().copied().is_some_and(alnum)
    {
        return Err(CatalogError::Invalid(
            "resource name violates S3 Vectors naming rules".into(),
        ));
    }
    Ok(())
}
#[doc(hidden)]
pub fn check_drained(view: &s3v_proto::LifecycleView) -> CatalogResult<()> {
    if !view.current.wal.is_empty()
        || !view.retained_manifests.is_empty()
        || !view.pins.is_empty()
        || !view.pending_tickets.is_empty()
    {
        Err(CatalogError::Conflict)
    } else {
        Ok(())
    }
}
#[doc(hidden)]
pub fn uuid_valid(value: &str) -> CatalogResult<()> {
    if uuid::Uuid::parse_str(value)
        .ok()
        .is_none_or(|u| u.simple().to_string() != value)
    {
        Err(CatalogError::Invalid("invalid resource identity".into()))
    } else {
        Ok(())
    }
}
#[doc(hidden)]
pub fn expected_id(tenant: &str, id: &s3v_proto::IndexId) -> CatalogResult<()> {
    if id.tenant != tenant {
        return Err(CatalogError::Invalid(
            "resource identity tenant mismatch".into(),
        ));
    }
    uuid_valid(&id.index)
}
#[doc(hidden)]
pub fn schema_valid(schema: &IndexSchema) -> CatalogResult<()> {
    if schema.version != FORMAT_VERSION || !(1..=4096).contains(&schema.dimension) {
        return Err(CatalogError::Invalid("unsupported vector schema".into()));
    }
    Ok(())
}
#[doc(hidden)]
pub fn list_valid(request: ListRequest<'_>, indexes: bool) -> CatalogResult<()> {
    if !(1..=MAX_PAGE_SIZE).contains(&request.max_results)
        || request.prefix.len() > 63
        || !request.prefix.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || (indexes && b == b'.')
        })
        || request
            .next_token
            .is_some_and(|t| t.is_empty() || t.len() > 512)
    {
        return Err(CatalogError::Invalid("invalid list options".into()));
    }
    Ok(())
}
#[derive(Debug, thiserror::Error)]
#[error("OS entropy source unavailable: {0}")]
struct EntropyError(getrandom::Error);

#[doc(hidden)]
pub fn generate_token_key_with(
    fill: impl FnOnce(&mut [u8]) -> Result<(), getrandom::Error>,
) -> CatalogResult<Zeroizing<[u8; 32]>> {
    let mut key = Zeroizing::new([0u8; 32]);
    fill(&mut *key).map_err(|error| CatalogError::Dependency(Box::new(EntropyError(error))))?;
    Ok(key)
}

#[doc(hidden)]
pub fn generate_token_key() -> CatalogResult<Zeroizing<[u8; 32]>> {
    generate_token_key_with(getrandom::fill)
}

#[doc(hidden)]
pub fn secret() -> [u8; 32] {
    *generate_token_key().expect("OS CSPRNG unavailable")
}
#[doc(hidden)]
pub fn scope(namespace: &str, tenant: &str, bucket: Option<&str>, prefix: &str) -> [u8; 32] {
    Sha256::digest(
        serde_json::to_vec(&(namespace, tenant, bucket, prefix)).expect("strings serialize"),
    )
    .into()
}
// A distinct typed layout prevents collision with a user bucket named "retired".
// Old retired-list tokens deliberately invalidate; ordinary list tokens retain scope.
#[doc(hidden)]
pub fn retired_scope(namespace: &str, tenant: &str, prefix: &str) -> [u8; 32] {
    Sha256::digest(
        serde_json::to_vec(&(namespace, tenant, "retired_pending", 1u8, prefix))
            .expect("scope serializes"),
    )
    .into()
}
#[doc(hidden)]
pub fn scoped_bucket_list_scope(
    namespace: &str,
    tenant: &str,
    prefix: &str,
    filter: BucketScopeFilter<'_>,
) -> [u8; 32] {
    if filter.is_unrestricted() {
        return scope(namespace, tenant, None, prefix);
    }
    let exact_sorted: BTreeSet<&str> = filter.exact.iter().map(String::as_str).collect();
    let prefixes_sorted: BTreeSet<&str> = filter.prefixes.iter().map(String::as_str).collect();
    Sha256::digest(
        serde_json::to_vec(&(
            namespace,
            tenant,
            "scoped_buckets",
            1u8,
            prefix,
            exact_sorted,
            prefixes_sorted,
        ))
        .expect("scope serializes"),
    )
    .into()
}
#[doc(hidden)]
pub fn token(key: &[u8; 32], revision: u64, scope: &[u8; 32], after: &str) -> String {
    let mut bytes = Vec::with_capacity(137);
    bytes.push(1);
    bytes.extend_from_slice(&revision.to_be_bytes());
    bytes.extend_from_slice(scope);
    bytes.push(after.len() as u8);
    bytes.extend_from_slice(after.as_bytes());
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("fixed HMAC key");
    mac.update(&bytes);
    bytes.extend_from_slice(&mac.finalize().into_bytes());
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn authenticated_token_payload(key: &[u8; 32], next: &str) -> CatalogResult<Vec<u8>> {
    if next.len() > 512 || !next.len().is_multiple_of(2) {
        return Err(CatalogError::Invalid("invalid pagination token".into()));
    }
    let bytes: Vec<u8> = next
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let nibble = |b| match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                _ => None,
            };
            Some(nibble(pair[0])? * 16 + nibble(pair[1])?)
        })
        .collect::<Option<_>>()
        .ok_or_else(|| CatalogError::Invalid("invalid pagination token".into()))?;
    if bytes.len() < 74 {
        return Err(CatalogError::Invalid("invalid pagination token".into()));
    }
    let payload_len = bytes.len() - 32;
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("fixed HMAC key");
    mac.update(&bytes[..payload_len]);
    mac.verify_slice(&bytes[payload_len..])
        .map_err(|_| CatalogError::Invalid("invalid pagination token".into()))?;
    Ok(bytes)
}

#[doc(hidden)]
pub fn token_at(
    key: &[u8; 32],
    revision: u64,
    scope: &[u8; 32],
    after: &str,
    expires_at_ms: u64,
) -> CatalogResult<String> {
    let name_len = u8::try_from(after.len())
        .map_err(|_| CatalogError::Invalid("pagination name is too long".into()))?;
    // v2: version + revision + scope + absolute deadline + name length + name;
    // followed by a 32-byte HMAC. The complete token is lowercase hex.
    let mut bytes = Vec::with_capacity(50 + after.len());
    bytes.push(2);
    bytes.extend_from_slice(&revision.to_be_bytes());
    bytes.extend_from_slice(scope);
    bytes.extend_from_slice(&expires_at_ms.to_be_bytes());
    bytes.push(name_len);
    bytes.extend_from_slice(after.as_bytes());
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("fixed HMAC key");
    mac.update(&bytes);
    bytes.extend_from_slice(&mac.finalize().into_bytes());
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

#[doc(hidden)]
pub fn resume(
    key: &[u8; 32],
    revision: u64,
    scope: &[u8; 32],
    next: Option<&str>,
) -> CatalogResult<Option<String>> {
    let Some(next) = next else { return Ok(None) };
    let bytes = authenticated_token_payload(key, next)?;
    let payload_len = bytes.len() - 32;
    let payload = &bytes[..payload_len];
    if payload[0] != 1
        || payload.len() != 42 + usize::from(payload[41])
        || payload[9..41] != scope[..]
    {
        return Err(CatalogError::Invalid(
            "pagination token scope mismatch".into(),
        ));
    }
    let token_revision = u64::from_be_bytes(payload[1..9].try_into().expect("bounded header"));
    if token_revision != revision {
        return Err(CatalogError::StalePage);
    }
    let after = std::str::from_utf8(&payload[42..])
        .map_err(|_| CatalogError::Invalid("invalid pagination token".into()))?;
    validate_index_name(after)?;
    Ok(Some(after.into()))
}
#[derive(Debug, PartialEq, Eq)]
struct ListingContinuation {
    after: String,
    expires_at_ms: u64,
}

fn resume_expiring(
    key: &[u8; 32],
    revision: u64,
    scope: &[u8; 32],
    next: Option<&str>,
    now_ms: u64,
) -> CatalogResult<Option<ListingContinuation>> {
    let Some(next) = next else { return Ok(None) };
    let bytes = authenticated_token_payload(key, next)?;
    let payload = &bytes[..bytes.len() - 32];
    if payload[0] == 1 {
        // A legacy token has no authenticated issue time or deadline. Treat it
        // as stale instead of granting it a new lifetime after an upgrade.
        return Err(CatalogError::StalePage);
    }
    if payload[0] != 2 || payload.len() < 50 || payload[9..41] != scope[..] {
        return Err(CatalogError::Invalid(
            "pagination token scope mismatch".into(),
        ));
    }
    if payload.len() != 50 + usize::from(payload[49]) {
        return Err(CatalogError::Invalid("invalid pagination token".into()));
    }
    let token_revision = u64::from_be_bytes(payload[1..9].try_into().expect("bounded header"));
    if token_revision != revision {
        return Err(CatalogError::StalePage);
    }
    let expires_at_ms = u64::from_be_bytes(payload[41..49].try_into().expect("bounded header"));
    if now_ms >= expires_at_ms {
        return Err(CatalogError::StalePage);
    }
    let after = std::str::from_utf8(&payload[50..])
        .map_err(|_| CatalogError::Invalid("invalid pagination token".into()))?;
    validate_index_name(after)?;
    Ok(Some(ListingContinuation {
        after: after.into(),
        expires_at_ms,
    }))
}

#[doc(hidden)]
pub fn next_revision(revision: u64) -> CatalogResult<u64> {
    revision.checked_add(1).ok_or(CatalogError::Capacity)
}

#[doc(hidden)]
pub fn validate_non_filterable_metadata_keys(keys: &[String]) -> CatalogResult<()> {
    if keys.len() > MAX_NON_FILTERABLE_METADATA_KEYS {
        return Err(CatalogError::Invalid(
            "nonFilterableMetadataKeys exceeds maximum of 10".into(),
        ));
    }
    let mut seen = BTreeSet::new();
    for key in keys {
        if key.is_empty()
            || key.len() > 63
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(CatalogError::Invalid(
                "nonFilterableMetadataKeys entry violates metadata key rules".into(),
            ));
        }
        if !seen.insert(key.as_str()) {
            return Err(CatalogError::Invalid(
                "duplicate key in nonFilterableMetadataKeys".into(),
            ));
        }
    }
    Ok(())
}

#[doc(hidden)]
pub fn validate_bucket_policy(policy: &str) -> CatalogResult<()> {
    if policy.is_empty() || policy.len() > MAX_BUCKET_POLICY_BYTES {
        return Err(CatalogError::Invalid(
            "bucket policy must be 1..=20480 bytes".into(),
        ));
    }
    let value: serde_json::Value = serde_json::from_str(policy)
        .map_err(|_| CatalogError::Invalid("bucket policy must be valid JSON".into()))?;
    if !value.is_object() {
        return Err(CatalogError::Invalid(
            "bucket policy must be a JSON object".into(),
        ));
    }
    Ok(())
}

#[doc(hidden)]
pub fn validate_tag_target(target: TagTarget<'_>) -> CatalogResult<()> {
    match target {
        TagTarget::Bucket(bucket) => validate_bucket_name(bucket),
        TagTarget::Index { bucket, index } => {
            validate_bucket_name(bucket)?;
            validate_index_name(index)
        }
    }
}

fn validate_tag_key(key: &str) -> CatalogResult<()> {
    let chars = key.chars().count();
    if !(1..=MAX_TAG_KEY_CHARS).contains(&chars) {
        return Err(CatalogError::Invalid(
            "tag key must contain 1..=128 characters".into(),
        ));
    }
    Ok(())
}

#[doc(hidden)]
pub fn validate_tags(tags: &BTreeMap<String, String>) -> CatalogResult<()> {
    if tags.is_empty() || tags.len() > MAX_RESOURCE_TAGS {
        return Err(CatalogError::Invalid(
            "tags must contain 1..=50 entries".into(),
        ));
    }
    for (key, value) in tags {
        validate_tag_key(key)?;
        if value.chars().count() > MAX_TAG_VALUE_CHARS {
            return Err(CatalogError::Invalid(
                "tag value exceeds 256 characters".into(),
            ));
        }
    }
    Ok(())
}

#[doc(hidden)]
pub fn validate_tag_keys(tag_keys: &[String]) -> CatalogResult<()> {
    if tag_keys.is_empty() || tag_keys.len() > MAX_RESOURCE_TAGS {
        return Err(CatalogError::Invalid(
            "tagKeys must contain 1..=50 entries".into(),
        ));
    }
    for key in tag_keys {
        validate_tag_key(key)?;
    }
    Ok(())
}

#[doc(hidden)]
pub fn apply_tags(
    existing: &mut BTreeMap<String, String>,
    tags: &BTreeMap<String, String>,
) -> CatalogResult<bool> {
    let mut merged = existing.clone();
    for (key, value) in tags {
        merged.insert(key.clone(), value.clone());
    }
    if merged.len() > MAX_RESOURCE_TAGS {
        return Err(CatalogError::Invalid(
            "resource exceeds maximum of 50 tags".into(),
        ));
    }
    if merged == *existing {
        return Ok(false);
    }
    *existing = merged;
    Ok(true)
}

#[doc(hidden)]
pub fn remove_tags(existing: &mut BTreeMap<String, String>, tag_keys: &[String]) -> bool {
    let mut changed = false;
    for key in tag_keys {
        if existing.remove(key).is_some() {
            changed = true;
        }
    }
    changed
}

#[doc(hidden)]
pub fn validate_shard_count(shard_count: usize) -> CatalogResult<()> {
    if shard_count > s3v_format::MAX_LOGICAL_SHARDS {
        return Err(CatalogError::Invalid(format!(
            "shard_count must be 1..={}",
            s3v_format::MAX_LOGICAL_SHARDS
        )));
    }
    Ok(())
}

#[doc(hidden)]
pub fn inventory_record(record: &IndexRecord, tenant: &str) -> CatalogResult<()> {
    validate_bucket_name(&record.bucket).map_err(|_| CatalogError::Corrupt)?;
    validate_index_name(&record.name).map_err(|_| CatalogError::Corrupt)?;
    expected_id(tenant, &record.id).map_err(|_| CatalogError::Corrupt)?;
    if !record.shard_ids.is_empty() {
        if !(2..=s3v_format::MAX_LOGICAL_SHARDS).contains(&record.shard_ids.len())
            || record.shard_ids[0] != record.id
        {
            return Err(CatalogError::Corrupt);
        }
        let mut seen = BTreeSet::new();
        for shard in &record.shard_ids {
            expected_id(tenant, shard).map_err(|_| CatalogError::Corrupt)?;
            if !seen.insert(&shard.index) {
                return Err(CatalogError::Corrupt);
            }
        }
    }
    schema_valid(&record.schema).map_err(|_| CatalogError::Corrupt)?;
    validate_non_filterable_metadata_keys(&record.non_filterable_metadata_keys)
        .map_err(|_| CatalogError::Corrupt)?;
    if !record.tags.is_empty() {
        validate_tags(&record.tags).map_err(|_| CatalogError::Corrupt)?;
    }
    record
        .validate_virtual_partition_map()
        .map_err(|_| CatalogError::Corrupt)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_signed_token_payload_never_panics() {
        let key = [7u8; 32];
        let hash = scope("test", "tenant", None, "");
        for version in [0, 1, 2, 3, u8::MAX] {
            for len in 0..260 {
                let mut payload = vec![0xa5; len];
                if let Some(first) = payload.first_mut() {
                    *first = version;
                }
                let mut bytes = payload;
                let mut mac = Hmac::<Sha256>::new_from_slice(&key).unwrap();
                mac.update(&bytes);
                bytes.extend_from_slice(&mac.finalize().into_bytes());
                let token: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
                let _ = resume(&key, 1, &hash, Some(&token));
                let _ = resume_expiring(&key, 1, &hash, Some(&token), 1_000);
            }
        }

        // A v2 header is 50 bytes. Cover both the version-tagged token leaving
        // no name and a name fitting while header plus name does not.
        for (claimed_name_len, actual_name_len) in
            [(0, 0), (3, 0), (3, 2), (3, 3), (3, 4), (255, 1), (255, 255)]
        {
            let mut payload = vec![2];
            payload.extend_from_slice(&1u64.to_be_bytes());
            payload.extend_from_slice(&hash);
            payload.extend_from_slice(&10_000u64.to_be_bytes());
            payload.push(claimed_name_len);
            payload.extend(std::iter::repeat_n(b'a', actual_name_len));
            let mut mac = Hmac::<Sha256>::new_from_slice(&key).unwrap();
            mac.update(&payload);
            payload.extend_from_slice(&mac.finalize().into_bytes());
            let token: String = payload.iter().map(|b| format!("{b:02x}")).collect();
            let result = resume_expiring(&key, 1, &hash, Some(&token), 1_000);
            if claimed_name_len == 3 && actual_name_len == 3 {
                assert_eq!(
                    result.unwrap(),
                    Some(ListingContinuation {
                        after: "aaa".into(),
                        expires_at_ms: 10_000,
                    })
                );
            } else {
                assert!(
                    result.is_err(),
                    "name length {claimed_name_len}/{actual_name_len}"
                );
            }
        }
    }

    #[test]
    fn expiring_tokens_retain_one_deadline_and_enforce_wire_bounds() {
        let key = [7u8; 32];
        let hash = scope("test", "tenant", Some("bucket"), "prefix");
        let token = token_at(&key, 9, &hash, "index.name", 10_000).unwrap();
        assert_eq!(
            resume_expiring(&key, 9, &hash, Some(&token), 9_999).unwrap(),
            Some(ListingContinuation {
                after: "index.name".into(),
                expires_at_ms: 10_000,
            })
        );
        assert_eq!(
            token_at(&key, 9, &hash, "index.name", 10_000).unwrap(),
            token
        );
        for now in [10_000, 10_001, u64::MAX] {
            assert!(matches!(
                resume_expiring(&key, 9, &hash, Some(&token), now),
                Err(CatalogError::StalePage)
            ));
        }
        let legacy = crate::token(&key, 9, &hash, "index.name");
        assert!(matches!(
            resume_expiring(&key, 9, &hash, Some(&legacy), 1),
            Err(CatalogError::StalePage)
        ));
        assert!(matches!(
            resume(&key, 9, &hash, Some(&token)),
            Err(CatalogError::Invalid(_))
        ));
        assert!(matches!(
            resume_expiring(
                &key,
                9,
                &scope("test", "other", Some("bucket"), "prefix"),
                Some(&token),
                1
            ),
            Err(CatalogError::Invalid(_))
        ));
        assert!(matches!(
            token_at(&key, 9, &hash, &"a".repeat(256), 10_000),
            Err(CatalogError::Invalid(_))
        ));
        assert!(matches!(
            token_at(&key, 9, &hash, &"a".repeat(255), 10_000).and_then(|token| resume_expiring(
                &key,
                9,
                &hash,
                Some(&token),
                1
            )),
            Err(CatalogError::Invalid(_))
        ));
        let longest_name = "a".repeat(63);
        let encoded = token_at(&key, 9, &hash, &longest_name, 10_000).unwrap();
        assert!(encoded.len() <= 512);
        assert_eq!(
            resume_expiring(&key, 9, &hash, Some(&encoded), 1)
                .unwrap()
                .unwrap()
                .after,
            longest_name
        );
    }

    #[test]
    fn signed_tokens_bind_revision_scope_and_resume_name() {
        let key = [7u8; 32];
        let hash = scope("test", "tenant", Some("bucket"), "prefix");
        let token = token(&key, 9, &hash, "index.name");
        assert_eq!(
            resume(&key, 9, &hash, Some(&token)).unwrap(),
            Some("index.name".into())
        );
        assert!(matches!(
            resume(&key, 10, &hash, Some(&token)),
            Err(CatalogError::StalePage)
        ));
        assert!(matches!(
            resume(
                &key,
                9,
                &scope("test", "other", Some("bucket"), "prefix"),
                Some(&token)
            ),
            Err(CatalogError::Invalid(_))
        ));
    }

    #[test]
    fn secret_produces_distinct_non_zero_256_bit_keys_without_fixed_uuid_nibbles() {
        let samples: Vec<[u8; 32]> = (0..16).map(|_| secret()).collect();
        for (i, sample) in samples.iter().enumerate() {
            assert_ne!(sample, &[0u8; 32], "secret sample {i} must be non-zero");
            for (j, other) in samples.iter().enumerate().skip(i + 1) {
                assert_ne!(sample, other, "secret samples {i} and {j} collided");
            }
        }
        // OS CSPRNG (getrandom) avoids fixed UUIDv4 version/variant nibbles.
        let all_fixed_uuid_v4 = samples.iter().all(|s| {
            [&s[..16], &s[16..]]
                .into_iter()
                .all(|half| (half[6] >> 4) == 4 && (half[8] >> 6) == 2)
        });
        assert!(!all_fixed_uuid_v4);
    }

    #[test]
    fn generate_token_key_uses_os_rng_and_fails_closed_on_entropy_error() {
        let samples: Vec<Zeroizing<[u8; 32]>> =
            (0..16).map(|_| generate_token_key().unwrap()).collect();
        for (i, sample) in samples.iter().enumerate() {
            assert_ne!(&**sample, &[0u8; 32], "token key {i} must be non-zero");
            for (j, other) in samples.iter().enumerate().skip(i + 1) {
                assert_ne!(&**sample, &**other, "token keys {i} and {j} collided");
            }
        }

        let err = generate_token_key_with(|_| Err(getrandom::Error::UNEXPECTED)).unwrap_err();
        match err {
            CatalogError::Dependency(source) => {
                assert!(
                    source.to_string().contains("OS entropy source unavailable"),
                    "unexpected dependency source: {source}"
                );
            }
            other => panic!("expected Dependency on OS CSPRNG failure, got {other:?}"),
        }
    }

    #[test]
    fn dependency_errors_preserve_unknown_outcomes_and_nested_sources() {
        assert!(matches!(
            metadata_error(Box::new(CommitError::UnknownOutcome)),
            CatalogError::UnknownOutcome
        ));
        assert!(matches!(
            metadata_error(Box::new(s3v_objstore::Error::UnknownOutcome)),
            CatalogError::UnknownOutcome
        ));

        let error = metadata_error(Box::new(CommitError::Dependency(
            "provider acknowledgment missing".into(),
        )));
        match error {
            CatalogError::Dependency(source) => {
                assert!(matches!(
                    source.downcast_ref::<CommitError>(),
                    Some(CommitError::Dependency(message))
                        if message == "provider acknowledgment missing"
                ));
            }
            _ => panic!("failed dependency became a definite business outcome"),
        }

        #[derive(Debug, thiserror::Error)]
        #[error("synthetic cipher failure")]
        struct CipherFailure;
        let error = metadata_error(Box::new(s3v_objstore::Error::Cipher(Box::new(
            CipherFailure,
        ))));
        let CatalogError::Dependency(source) = error else {
            panic!("failed cipher became a definite business outcome");
        };
        let Some(s3v_objstore::Error::Cipher(source)) =
            source.downcast_ref::<s3v_objstore::Error>()
        else {
            panic!("object-store source was flattened");
        };
        assert!(source.is::<CipherFailure>());
    }

    #[test]
    fn runtime_capacity_errors_map_to_dependency_preserving_source() {
        let obj_err = metadata_error(Box::new(s3v_objstore::Error::Capacity(
            "decryption operations".into(),
        )));
        match obj_err {
            CatalogError::Dependency(source) => {
                assert!(matches!(
                    source.downcast_ref::<s3v_objstore::Error>(),
                    Some(s3v_objstore::Error::Capacity(message))
                        if message == "decryption operations"
                ));
            }
            _ => panic!("transient object capacity error must map to Dependency"),
        }

        let commit_err = metadata_error(Box::new(CommitError::Capacity(
            "storage pending operation limit".into(),
        )));
        assert!(matches!(
            commit_err,
            CatalogError::Dependency(source) if matches!(
                source.downcast_ref::<CommitError>(),
                Some(CommitError::Capacity(message)) if message == "storage pending operation limit"
            )
        ));
    }

    #[test]
    fn legacy_bucket_and_index_json_deserialize_with_default_policy_tags_and_keys() {
        let legacy_bucket = r#"{"name":"bucket","id":"abc","created_at_ms":42}"#;
        let bucket: BucketRecord = serde_json::from_str(legacy_bucket).unwrap();
        assert_eq!(bucket.policy, None);
        assert!(bucket.tags.is_empty());

        let legacy_index = r#"{
            "bucket":"bucket",
            "name":"index",
            "id":{"tenant":"t","index":"i"},
            "schema":{"version":1,"dimension":4,"metric":"cosine"},
            "created_at_ms":42
        }"#;
        let index: IndexRecord = serde_json::from_str(legacy_index).unwrap();
        assert!(index.non_filterable_metadata_keys.is_empty());
        assert!(index.tags.is_empty());
    }
}
