//! Root compatibility adapter for the native conditional object catalog.
use super::*;
use crate::{
    crypto::EnvelopeCodec,
    model::{LifecycleView, ResourceRetirement},
};
use object_store::ObjectStore;
#[cfg(test)]
use s3v_catalog::metadata_error;
use s3v_objstore::ObjectCipher;

struct RootMetadata(Arc<dyn Metadata>);

/// Preserve root errors as typed sources. Semantic catalog errors are carried
/// through the native boundary without string conversion or source erasure.
fn metadata_transport(error: crate::Error) -> s3v_catalog::MetadataError {
    match engine_error(error) {
        CatalogError::Dependency(source) => source,
        error => Box::new(error),
    }
}

#[async_trait]
impl s3v_catalog::CatalogMetadata for RootMetadata {
    async fn create_index(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
    ) -> std::result::Result<(), s3v_catalog::MetadataError> {
        self.0
            .create_index(id, schema)
            .await
            .map_err(metadata_transport)
    }

    async fn retire_resource(
        &self,
        id: &IndexId,
    ) -> std::result::Result<ResourceRetirement, s3v_catalog::MetadataError> {
        self.0.retire_resource(id).await.map_err(metadata_transport)
    }

    async fn retired_lifecycle_view(
        &self,
        id: &IndexId,
    ) -> std::result::Result<LifecycleView, s3v_catalog::MetadataError> {
        self.0
            .retired_lifecycle_view(id)
            .await
            .map_err(metadata_transport)
    }

    async fn fence_rebalance_epoch(
        &self,
        id: &IndexId,
        base_owner: &str,
        rebalance_epoch: u64,
    ) -> std::result::Result<(), s3v_catalog::MetadataError> {
        self.0
            .fence_rebalance_epoch(id, base_owner, rebalance_epoch)
            .await
            .map(|_| ())
            .map_err(metadata_transport)
    }
}

/// Restore the root error contract at the compatibility boundary. Native
/// commit and object errors use their existing source-preserving conversions.
fn root_error(error: CatalogError) -> CatalogError {
    let CatalogError::Dependency(source) = error else {
        return error;
    };
    let source = match source.downcast::<crate::Error>() {
        Ok(error) => return engine_error(*error),
        Err(source) => source,
    };
    let source = match source.downcast::<s3v_commit::CommitError>() {
        Ok(error) => return engine_error((*error).into()),
        Err(source) => source,
    };
    match source.downcast::<s3v_objstore::Error>() {
        Ok(error) => engine_error((*error).into()),
        Err(source) => CatalogError::Dependency(source),
    }
}

async fn adapt<T>(
    operation: impl std::future::Future<Output = CatalogResult<T>>,
) -> CatalogResult<T> {
    operation.await.map_err(root_error)
}

pub struct ObjectCatalog {
    inner: s3v_catalog::ObjectCatalog,
}

impl ObjectCatalog {
    pub fn new(
        backend: Arc<dyn ObjectStore>,
        namespace: &str,
        codec: Option<Arc<EnvelopeCodec>>,
        metadata: Arc<dyn Metadata>,
    ) -> crate::Result<Self> {
        Self::with_clock(
            backend,
            namespace,
            codec,
            metadata,
            Arc::new(s3v_commit::SystemClock),
        )
    }

    pub fn with_clock(
        backend: Arc<dyn ObjectStore>,
        namespace: &str,
        codec: Option<Arc<EnvelopeCodec>>,
        metadata: Arc<dyn Metadata>,
        clock: Arc<dyn s3v_commit::Clock>,
    ) -> crate::Result<Self> {
        let codec: Option<Arc<dyn ObjectCipher>> = match codec {
            Some(codec) => Some(codec),
            None => None,
        };
        let metadata: Arc<dyn s3v_catalog::CatalogMetadata> = Arc::new(RootMetadata(metadata));
        Ok(Self {
            inner: s3v_catalog::ObjectCatalog::new(backend, namespace, codec, metadata)?
                .with_clock(clock),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_shared_coordination_operations(
        mut self,
        operations: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        self.inner = self.inner.with_shared_coordination_operations(operations);
        self
    }

    /// Attach the conditional-operation owner shared with metadata coordination.
    pub fn with_shared_conditional_budget(
        mut self,
        budget: &s3v_objstore::ConditionalOperationBudget,
    ) -> Self {
        self.inner = self.inner.with_shared_conditional_budget(budget);
        self
    }

    /// Attach a static physical bucket pool used to pin shard placements on index creation.
    pub fn with_bucket_pool(mut self, buckets: Vec<String>) -> Self {
        self.inner = self.inner.with_bucket_pool(buckets);
        self
    }

    /// Attach a per-tenant bucket-pool resolver overriding the static pool when non-empty.
    pub fn with_tenant_bucket_pools(
        mut self,
        resolver: s3v_catalog::TenantBucketPoolResolver,
    ) -> Self {
        self.inner = self.inner.with_tenant_bucket_pools(resolver);
        self
    }

    /// Register an observer notified whenever pinned `IndexRecord` placements are loaded or stored.
    pub fn with_placement_observer(mut self, observer: s3v_catalog::PlacementObserver) -> Self {
        self.inner = self.inner.with_placement_observer(observer);
        self
    }

    #[cfg(test)]
    pub(crate) fn coordination_operation_budget(&self) -> Arc<tokio::sync::Semaphore> {
        self.inner.coordination_operation_budget()
    }

    #[cfg(test)]
    pub(crate) fn conditional_budget(&self) -> s3v_objstore::ConditionalOperationBudget {
        self.inner.conditional_budget()
    }

    async fn recovery_inventory(
        &self,
        tenant: &str,
    ) -> CatalogResult<(crate::recovery::inventory::CatalogInventory, String)> {
        let snapshot = adapt(self.inner.recovery_snapshot(tenant)).await?;
        let mut builder = CatalogInventoryBuilder::new();
        for resource in snapshot.resources {
            builder.insert(
                tenant,
                resource.record,
                resource.retired,
                resource.cleanup_pending,
            )?;
        }
        Ok((builder.finish(tenant), snapshot.sha256))
    }

    /// Apply Spaces' conditional-write ETag representation.
    pub fn with_spaces_etags(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_spaces_etags(enabled);
        self
    }

    /// Route unconditional coordination GETs through a retry-enabled read backend.
    pub fn with_read_backend(mut self, read_backend: Arc<dyn ObjectStore>) -> Self {
        self.inner = self.inner.with_read_backend(read_backend);
        self
    }

    pub async fn resume_retirements(&self, tenant: &str, limit: usize) -> CatalogResult<usize> {
        adapt(self.inner.resume_retirements(tenant, limit)).await
    }

    pub async fn resume_initializations(&self, tenant: &str, limit: usize) -> CatalogResult<usize> {
        adapt(self.inner.resume_initializations(tenant, limit)).await
    }

    pub async fn resume_initializations_with_grace(
        &self,
        tenant: &str,
        limit: usize,
        min_age: std::time::Duration,
    ) -> CatalogResult<usize> {
        adapt(
            self.inner
                .resume_initializations_with_grace(tenant, limit, min_age),
        )
        .await
    }
}

#[async_trait]
impl Catalog for ObjectCatalog {
    async fn create_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
        adapt(self.inner.create_bucket(tenant, name)).await
    }

    async fn get_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
        adapt(self.inner.get_bucket(tenant, name)).await
    }

    async fn list_buckets(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<BucketRecord>> {
        adapt(self.inner.list_buckets(tenant, request)).await
    }

    async fn list_buckets_scoped(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
        filter: crate::catalog::BucketScopeFilter<'_>,
    ) -> CatalogResult<Page<BucketRecord>> {
        adapt(self.inner.list_buckets_scoped(tenant, request, filter)).await
    }

    async fn create_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
    ) -> CatalogResult<IndexRecord> {
        adapt(self.inner.create_index(tenant, bucket, name, schema)).await
    }

    async fn create_index_with_metadata_config(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
    ) -> CatalogResult<IndexRecord> {
        adapt(self.inner.create_index_with_metadata_config(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
        ))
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
        adapt(self.inner.create_sharded_index(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
            shard_count,
        ))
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
        adapt(self.inner.create_sharded_index_with_routing(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
            shard_count,
            shard_routing,
        ))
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
        adapt(self.inner.create_sharded_index_with_virtual_partitions(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
            shard_count,
            virtual_partitions,
            shard_routing,
        ))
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
        adapt(self.inner.prepare_index_rebalance(
            tenant,
            bucket,
            name,
            expected_map_version,
            fencing_token,
            plan,
        ))
        .await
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
        adapt(self.inner.begin_index_rebalance_cutover(
            tenant,
            bucket,
            name,
            expected_map_version,
            fencing_token,
            expected_executor_epoch,
        ))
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
        adapt(self.inner.commit_index_rebalance(
            tenant,
            bucket,
            name,
            expected_map_version,
            fencing_token,
            expected_executor_epoch,
        ))
        .await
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
        adapt(self.inner.abort_index_rebalance(
            tenant,
            bucket,
            name,
            expected_map_version,
            fencing_token,
            expected_executor_epoch,
        ))
        .await
    }

    async fn get_pending_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<Option<PendingRebalance>> {
        adapt(self.inner.get_pending_rebalance(tenant, bucket, name)).await
    }

    async fn put_bucket_policy(
        &self,
        tenant: &str,
        bucket: &str,
        policy: String,
    ) -> CatalogResult<()> {
        adapt(self.inner.put_bucket_policy(tenant, bucket, policy)).await
    }

    async fn get_bucket_policy(&self, tenant: &str, bucket: &str) -> CatalogResult<Option<String>> {
        adapt(self.inner.get_bucket_policy(tenant, bucket)).await
    }

    async fn delete_bucket_policy(&self, tenant: &str, bucket: &str) -> CatalogResult<()> {
        adapt(self.inner.delete_bucket_policy(tenant, bucket)).await
    }

    async fn tag_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
        tags: BTreeMap<String, String>,
    ) -> CatalogResult<()> {
        adapt(self.inner.tag_resource(tenant, target, tags)).await
    }

    async fn untag_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
        tag_keys: &[String],
    ) -> CatalogResult<()> {
        adapt(self.inner.untag_resource(tenant, target, tag_keys)).await
    }

    async fn list_tags_for_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
    ) -> CatalogResult<BTreeMap<String, String>> {
        adapt(self.inner.list_tags_for_resource(tenant, target)).await
    }

    async fn get_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<IndexRecord> {
        adapt(self.inner.get_index(tenant, bucket, name)).await
    }

    async fn get_index_for_delete(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<IndexRecord> {
        adapt(self.inner.get_index_for_delete(tenant, bucket, name)).await
    }

    async fn list_indexes(
        &self,
        tenant: &str,
        bucket: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        adapt(self.inner.list_indexes(tenant, bucket, request)).await
    }

    async fn guarded_delete_bucket(
        &self,
        tenant: &str,
        name: &str,
        expected: &str,
    ) -> CatalogResult<()> {
        adapt(self.inner.guarded_delete_bucket(tenant, name, expected)).await
    }

    async fn guarded_delete_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected: &IndexId,
    ) -> CatalogResult<()> {
        adapt(
            self.inner
                .guarded_delete_index(tenant, bucket, name, expected),
        )
        .await
    }

    async fn delete_bucket(&self, tenant: &str, name: &str) -> CatalogResult<()> {
        adapt(self.inner.delete_bucket(tenant, name)).await
    }

    async fn delete_index(&self, tenant: &str, bucket: &str, name: &str) -> CatalogResult<()> {
        adapt(self.inner.delete_index(tenant, bucket, name)).await
    }

    async fn list_retired_indexes(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        adapt(self.inner.list_retired_indexes(tenant, request)).await
    }

    async fn complete_index_retirement(
        &self,
        tenant: &str,
        expected: &IndexId,
    ) -> CatalogResult<()> {
        adapt(self.inner.complete_index_retirement(tenant, expected)).await
    }
}

#[async_trait]
impl crate::recovery::inventory::RecoveryCatalogInventory for ObjectCatalog {
    async fn inventory_catalog(
        &self,
        tenant: &str,
    ) -> CatalogResult<crate::recovery::inventory::CatalogInventory> {
        Ok(self.recovery_inventory(tenant).await?.0)
    }

    async fn inventory_catalog_sha256(&self, tenant: &str) -> CatalogResult<String> {
        Ok(self.recovery_inventory(tenant).await?.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        metadata::memory::MemoryMetadata,
        model::{FORMAT_VERSION, Metric},
    };
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn compatibility_adapter_preserves_pagination_and_typed_root_sources() {
        let backend = Arc::new(InMemory::new());
        let metadata = Arc::new(MemoryMetadata::new());
        let operations = Arc::new(tokio::sync::Semaphore::new(64));
        let first = ObjectCatalog::new(backend.clone(), "test", None, metadata.clone())
            .unwrap()
            .with_shared_coordination_operations(operations.clone());
        assert!(Arc::ptr_eq(
            &first.coordination_operation_budget(),
            &operations
        ));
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
        let reopened = ObjectCatalog::new(backend, "test", None, metadata.clone()).unwrap();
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

        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let index = first
            .create_index("tenant", "first", "index", &schema)
            .await
            .unwrap();
        first
            .guarded_delete_index("tenant", "first", "index", &index.id)
            .await
            .unwrap();
        first
            .complete_index_retirement("tenant", &index.id)
            .await
            .unwrap();
    }

    #[test]
    fn native_dependency_sources_convert_through_root_errors() {
        let commit = |message: &str| {
            s3v_commit::CommitError::Object(s3v_objstore::Error::Dependency(message.into()))
        };
        let error = root_error(CatalogError::Dependency(Box::new(commit("commit source"))));
        match error {
            CatalogError::Dependency(source) => match source.downcast::<crate::Error>() {
                Ok(source) => assert!(
                    matches!(*source, crate::Error::Dependency(message) if message == "commit source")
                ),
                Err(_) => panic!("commit source was replaced"),
            },
            _ => panic!("commit failure became a definite business outcome"),
        }

        #[derive(Debug, thiserror::Error)]
        #[error("synthetic cipher failure")]
        struct CipherFailure;
        let error = root_error(CatalogError::Dependency(Box::new(
            s3v_objstore::Error::Cipher(Box::new(CipherFailure)),
        )));
        match error {
            CatalogError::Dependency(source) => match source.downcast::<crate::Error>() {
                Ok(source) => assert!(
                    matches!(*source, crate::Error::Dependency(message) if message == "object cipher operation failed")
                ),
                Err(_) => panic!("cipher source was replaced"),
            },
            _ => panic!("cipher failure became a definite business outcome"),
        }
        assert!(matches!(
            metadata_error(Box::new(s3v_commit::CommitError::UnknownOutcome)),
            CatalogError::UnknownOutcome
        ));
    }

    #[test]
    fn metadata_transport_retains_original_root_error() {
        let catalog = metadata_error(metadata_transport(crate::Error::Dependency(
            "root source".into(),
        )));
        match catalog {
            CatalogError::Dependency(source) => match source.downcast::<crate::Error>() {
                Ok(source) => assert!(
                    matches!(*source, crate::Error::Dependency(message) if message == "root source")
                ),
                Err(_) => panic!("root source was replaced"),
            },
            _ => panic!("dependency category was replaced"),
        }
    }
}
