//! Bounded-scale recovery inventory round-trips for real 512-shard and
//! 1,024-shard logical indexes, fail-closed overflow boundary enforcement, and
//! secondary-shard validation fault injection.
use async_trait::async_trait;
use s3search::{
    Error,
    catalog::{
        BucketRecord, Catalog, CatalogResult, IndexRecord, ListRequest, MemoryCatalog, Page,
    },
    metadata::{Metadata, memory::MemoryMetadata},
    model::{FORMAT_VERSION, IndexId, IndexSchema, Metric, ResourceRetirement},
    recovery::inventory::{
        CatalogInventory, CatalogResourceInventory, MAX_INVENTORY_BYTES, MAX_INVENTORY_RESOURCES,
        MAX_INVENTORY_ROWS, MAX_INVENTORY_UPLOADS, MetadataInventory, RecoveryCatalogInventory,
        RecoveryMetadataInventory, capture_offline_inventory, plan_offline_inventory,
        release_offline_inventory, release_offline_point, verify_capture_inventory,
    },
};
use std::sync::Arc;

const TENANT: &str = "tenant-scale";
const BUCKET: &str = "logical-index";
const LINEAGE: &str = "371a97f6-4349-4b0f-a9dd-9eb42c965b47";
const NAMESPACE: &str = "synthetic-scale-ns";
const PROFILE_SHA256: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    }
}

async fn setup_sharded_catalog(
    shard_count: usize,
) -> (Arc<MemoryMetadata>, MemoryCatalog, IndexRecord) {
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = MemoryCatalog::new(metadata.clone());
    catalog.create_bucket(TENANT, BUCKET).await.unwrap();
    let record = catalog
        .create_sharded_index(
            TENANT,
            BUCKET,
            &format!("logical-{shard_count}"),
            &schema(),
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    assert_eq!(record.effective_shards().len(), shard_count);
    (metadata, catalog, record)
}

#[derive(Clone)]
enum MetadataFault {
    None,
    DropSecondary(IndexId),
    MismatchSchema(IndexId, usize),
    RetireSecondary(IndexId),
    ClearRetirement(IndexId),
}

struct FaultyMetadata {
    inner: Arc<MemoryMetadata>,
    fault: MetadataFault,
}

#[async_trait]
impl Metadata for FaultyMetadata {
    async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> s3search::Result<()> {
        self.inner.create_index(id, schema).await
    }
    async fn schema(&self, id: &IndexId) -> s3search::Result<IndexSchema> {
        self.inner.schema(id).await
    }
    async fn claim_writer(
        &self,
        id: &IndexId,
        owner: &str,
    ) -> s3search::Result<s3search::model::WriterToken> {
        self.inner.claim_writer(id, owner).await
    }
    async fn snapshot(&self, id: &IndexId) -> s3search::Result<s3search::model::Snapshot> {
        self.inner.snapshot(id).await
    }
    async fn commit(
        &self,
        req: s3search::metadata::CommitRequest<'_>,
    ) -> s3search::Result<s3search::model::CommitToken> {
        self.inner.commit(req).await
    }
    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> s3search::Result<Option<s3search::model::CommitToken>> {
        self.inner.lookup_request(id, request_id, digest).await
    }
    async fn publish_manifest(
        &self,
        req: s3search::metadata::PublishManifestRequest<'_>,
    ) -> s3search::Result<s3search::model::ManifestRef> {
        self.inner.publish_manifest(req).await
    }
    async fn validate_recovery_hold(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> s3search::Result<s3search::recovery::RecoveryHold> {
        self.inner.validate_recovery_hold(id, point_id).await
    }
    async fn capture_recovery_hold(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> s3search::Result<s3search::recovery::RecoveryCapture> {
        self.inner.capture_recovery_hold(id, point_id).await
    }
    async fn release_recovery_hold(&self, id: &IndexId, point_id: &str) -> s3search::Result<()> {
        self.inner.release_recovery_hold(id, point_id).await
    }
}

#[async_trait]
impl RecoveryMetadataInventory for FaultyMetadata {
    async fn inventory_metadata(&self, tenant: &str) -> s3search::Result<MetadataInventory> {
        let mut inventory = self.inner.inventory_metadata(tenant).await?;
        match &self.fault {
            MetadataFault::None => {}
            MetadataFault::DropSecondary(target) => {
                inventory.resources.retain(|r| &r.index != target);
            }
            MetadataFault::MismatchSchema(target, dimension) => {
                let row = inventory
                    .resources
                    .iter_mut()
                    .find(|r| &r.index == target)
                    .expect("target shard must exist");
                row.schema.dimension = *dimension;
            }
            MetadataFault::RetireSecondary(target) => {
                let row = inventory
                    .resources
                    .iter_mut()
                    .find(|r| &r.index == target)
                    .expect("target shard must exist");
                row.retirement = Some(ResourceRetirement {
                    index: target.clone(),
                    retired_at_ms: 1_700_000_000_000,
                });
            }
            MetadataFault::ClearRetirement(target) => {
                let row = inventory
                    .resources
                    .iter_mut()
                    .find(|r| &r.index == target)
                    .expect("target shard must exist");
                row.retirement = None;
            }
        }
        Ok(inventory)
    }
}

struct OverrideCatalog {
    inner: MemoryCatalog,
    override_resources: Option<Vec<CatalogResourceInventory>>,
}

#[async_trait]
impl Catalog for OverrideCatalog {
    async fn create_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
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
        self.inner.create_index(tenant, bucket, name, schema).await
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

#[async_trait]
impl RecoveryCatalogInventory for OverrideCatalog {
    async fn inventory_catalog(&self, tenant: &str) -> CatalogResult<CatalogInventory> {
        if let Some(resources) = &self.override_resources {
            return Ok(CatalogInventory {
                tenant: tenant.into(),
                resources: resources.clone(),
            });
        }
        self.inner.inventory_catalog(tenant).await
    }
}

#[test]
fn proto_and_runtime_inventory_bounds_stay_aligned_for_1024_shards() {
    assert_eq!(
        MAX_INVENTORY_RESOURCES,
        s3v_proto::SLOT_INVENTORY_MAX_RESOURCES
    );
    assert_eq!(
        MAX_INVENTORY_ROWS as u64,
        s3v_proto::SLOT_INVENTORY_MAX_ROWS
    );
    assert_eq!(
        MAX_INVENTORY_BYTES as u64,
        s3v_proto::SLOT_INVENTORY_MAX_BYTES
    );
    const {
        assert!(MAX_INVENTORY_RESOURCES >= 1_024);
        assert!(MAX_INVENTORY_UPLOADS >= 16_384);
    }
}

#[tokio::test]
async fn sharded_inventory_round_trips_512_and_1024_shards_end_to_end() {
    for shard_count in [512usize, 1_024usize] {
        let (metadata, catalog, record) = setup_sharded_catalog(shard_count).await;
        let point_id = uuid::Uuid::new_v4().to_string();
        let tenants = vec![TENANT.to_owned()];

        let plan = plan_offline_inventory(
            metadata.as_ref(),
            &catalog,
            LINEAGE,
            NAMESPACE,
            &point_id,
            PROFILE_SHA256,
            &tenants,
        )
        .await
        .unwrap_or_else(|err| panic!("plan failed for {shard_count} shards: {err:?}"));
        assert_eq!(plan.resource_count(), shard_count);
        assert_eq!(plan.tenants()[0].catalog.resources.len(), 1);
        assert_eq!(plan.tenants()[0].catalog.resources[0].record.id, record.id);
        assert_eq!(
            plan.tenants()[0].catalog.resources[0]
                .record
                .effective_shards()
                .len(),
            shard_count
        );

        let bundle = capture_offline_inventory(metadata.as_ref(), &catalog, &plan)
            .await
            .unwrap_or_else(|err| panic!("capture failed for {shard_count} shards: {err:?}"));
        assert_eq!(bundle.captures().len(), shard_count);

        verify_capture_inventory(metadata.as_ref(), &catalog, &plan, bundle.captures())
            .await
            .unwrap_or_else(|err| panic!("verify failed for {shard_count} shards: {err:?}"));

        let release = release_offline_inventory(metadata.as_ref(), &plan)
            .await
            .unwrap_or_else(|err| panic!("release failed for {shard_count} shards: {err:?}"));
        assert_eq!(release.resources, shard_count);
        assert_eq!(release.released, shard_count);
        assert_eq!(release.absent, 0);

        // Releasing again by point ID is idempotent on already-released holds.
        let repeat = release_offline_point(metadata.as_ref(), &catalog, &point_id, &tenants)
            .await
            .unwrap();
        assert_eq!(repeat.resources, shard_count);
        assert_eq!(repeat.released, shard_count);
        assert_eq!(repeat.absent, 0);

        // Releasing an uncaptured point ID reports every resource as absent.
        let missing_point = uuid::Uuid::new_v4().to_string();
        let absent = release_offline_point(metadata.as_ref(), &catalog, &missing_point, &tenants)
            .await
            .unwrap();
        assert_eq!(absent.resources, shard_count);
        assert_eq!(absent.released, 0);
        assert_eq!(absent.absent, shard_count);
    }
}

#[tokio::test]
async fn sharded_inventory_rejects_one_shard_above_limit_without_partial_output() {
    let overflow_count = MAX_INVENTORY_RESOURCES + 1;
    let (metadata, catalog, record) = setup_sharded_catalog(overflow_count).await;
    let overflow_id = record.effective_shards().last().unwrap().clone();
    let point_id = uuid::Uuid::new_v4().to_string();
    let tenants = vec![TENANT.to_owned()];

    assert!(matches!(
        metadata.inventory_metadata(TENANT).await,
        Err(Error::Capacity(_))
    ));
    assert!(matches!(
        plan_offline_inventory(
            metadata.as_ref(),
            &catalog,
            LINEAGE,
            NAMESPACE,
            &point_id,
            PROFILE_SHA256,
            &tenants,
        )
        .await,
        Err(Error::Capacity(_))
    ));

    // Overflow rejection must leave existing resources intact and unheld.
    let snap = metadata.snapshot(&overflow_id).await.unwrap();
    assert_eq!(snap.cursor, 0);
    assert!(matches!(
        metadata
            .validate_recovery_hold(&overflow_id, &point_id)
            .await,
        Err(Error::NotFound)
    ));
}

#[tokio::test]
async fn sharded_inventory_validates_every_secondary_shard_fail_closed() {
    enum FaultCase {
        Healthy,
        MissingSecondary,
        MismatchedSecondarySchema,
        RetiredSecondaryOnActiveIndex,
        ActiveSecondaryOnRetiredIndex,
        ReorderedPrimaryShard,
        SingletonShardList,
        DuplicateSecondaryShard,
        OverlappingShardAcrossRecords,
        CrossTenantSecondaryShard,
        OversizedShardList,
    }

    let cases = [
        ("healthy_control", FaultCase::Healthy, true),
        (
            "missing_secondary_shard",
            FaultCase::MissingSecondary,
            false,
        ),
        (
            "mismatched_secondary_schema",
            FaultCase::MismatchedSecondarySchema,
            false,
        ),
        (
            "retired_secondary_on_active_index",
            FaultCase::RetiredSecondaryOnActiveIndex,
            false,
        ),
        (
            "active_secondary_on_retired_index",
            FaultCase::ActiveSecondaryOnRetiredIndex,
            false,
        ),
        (
            "reordered_primary_shard",
            FaultCase::ReorderedPrimaryShard,
            false,
        ),
        ("singleton_shard_list", FaultCase::SingletonShardList, false),
        (
            "duplicate_secondary_shard",
            FaultCase::DuplicateSecondaryShard,
            false,
        ),
        (
            "overlapping_shard_across_records",
            FaultCase::OverlappingShardAcrossRecords,
            false,
        ),
        (
            "cross_tenant_secondary_shard",
            FaultCase::CrossTenantSecondaryShard,
            false,
        ),
        ("oversized_shard_list", FaultCase::OversizedShardList, false),
    ];

    for (name, case, expect_ok) in cases {
        let (metadata, catalog, record) = setup_sharded_catalog(4).await;
        let shards = record.effective_shards().to_vec();
        let secondary = shards[2].clone();
        let mut metadata_fault = MetadataFault::None;
        let mut override_resources = None;

        match case {
            FaultCase::Healthy => {}
            FaultCase::MissingSecondary => {
                metadata_fault = MetadataFault::DropSecondary(secondary.clone());
            }
            FaultCase::MismatchedSecondarySchema => {
                metadata_fault = MetadataFault::MismatchSchema(secondary.clone(), 8);
            }
            FaultCase::RetiredSecondaryOnActiveIndex => {
                metadata_fault = MetadataFault::RetireSecondary(secondary.clone());
            }
            FaultCase::ActiveSecondaryOnRetiredIndex => {
                for shard in &shards {
                    metadata.retire_resource(shard).await.unwrap();
                }
                metadata_fault = MetadataFault::ClearRetirement(secondary.clone());
                override_resources = Some(vec![CatalogResourceInventory {
                    record: record.clone(),
                    retired: true,
                    cleanup_pending: false,
                }]);
            }
            FaultCase::ReorderedPrimaryShard => {
                let mut bad = record.clone();
                bad.shard_ids.swap(0, 2);
                override_resources = Some(vec![CatalogResourceInventory {
                    record: bad,
                    retired: false,
                    cleanup_pending: false,
                }]);
            }
            FaultCase::SingletonShardList => {
                let mut bad = record.clone();
                bad.shard_ids = vec![record.id.clone()];
                override_resources = Some(vec![CatalogResourceInventory {
                    record: bad,
                    retired: false,
                    cleanup_pending: false,
                }]);
            }
            FaultCase::DuplicateSecondaryShard => {
                let mut bad = record.clone();
                bad.shard_ids[3] = secondary.clone();
                override_resources = Some(vec![CatalogResourceInventory {
                    record: bad,
                    retired: false,
                    cleanup_pending: false,
                }]);
            }
            FaultCase::OverlappingShardAcrossRecords => {
                let mut other = record.clone();
                other.name = "overlapping-alias".into();
                other.id = secondary.clone();
                other.shard_ids.clear();
                override_resources = Some(vec![
                    CatalogResourceInventory {
                        record: record.clone(),
                        retired: false,
                        cleanup_pending: false,
                    },
                    CatalogResourceInventory {
                        record: other,
                        retired: false,
                        cleanup_pending: false,
                    },
                ]);
            }
            FaultCase::CrossTenantSecondaryShard => {
                let mut bad = record.clone();
                bad.shard_ids[2] = IndexId {
                    tenant: "other-tenant".into(),
                    index: secondary.index.clone(),
                };
                override_resources = Some(vec![CatalogResourceInventory {
                    record: bad,
                    retired: false,
                    cleanup_pending: false,
                }]);
            }
            FaultCase::OversizedShardList => {
                let mut bad = record.clone();
                bad.shard_ids = (0..=MAX_INVENTORY_RESOURCES)
                    .map(|idx| {
                        if idx == 0 {
                            record.id.clone()
                        } else {
                            IndexId {
                                tenant: TENANT.into(),
                                index: format!("shard-{idx:04}"),
                            }
                        }
                    })
                    .collect();
                override_resources = Some(vec![CatalogResourceInventory {
                    record: bad,
                    retired: false,
                    cleanup_pending: false,
                }]);
            }
        }

        let faulty_metadata = FaultyMetadata {
            inner: metadata.clone(),
            fault: metadata_fault,
        };
        let faulty_catalog = OverrideCatalog {
            inner: catalog,
            override_resources,
        };
        let point_id = uuid::Uuid::new_v4().to_string();
        let result = plan_offline_inventory(
            &faulty_metadata,
            &faulty_catalog,
            LINEAGE,
            NAMESPACE,
            &point_id,
            PROFILE_SHA256,
            &[TENANT.to_owned()],
        )
        .await;

        if expect_ok {
            let plan = result.unwrap_or_else(|err| panic!("{name}: expected Ok, got {err:?}"));
            assert_eq!(plan.resource_count(), 4, "{name}");
        } else {
            assert!(
                matches!(result, Err(Error::Corrupt(_))),
                "{name}: expected Error::Corrupt, got {result:?}"
            );
            for shard in &shards {
                assert!(
                    matches!(
                        metadata.validate_recovery_hold(shard, &point_id).await,
                        Err(Error::NotFound)
                    ),
                    "{name}: failed inventory must not create holds on {shard:?}"
                );
            }
        }
    }
}
