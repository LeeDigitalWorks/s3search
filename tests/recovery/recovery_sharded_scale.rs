//! Bounded-scale recovery inventory round-trips for 512-shard and 1,024-shard
//! logical indexes, plus explicit fail-closed overflow boundary enforcement.
use s3search::{
    Error,
    catalog::{Catalog, CatalogError, MemoryCatalog},
    metadata::{Metadata, memory::MemoryMetadata},
    model::{FORMAT_VERSION, IndexId, IndexSchema, Metric},
    recovery::inventory::{
        MAX_INVENTORY_BYTES, MAX_INVENTORY_RESOURCES, MAX_INVENTORY_ROWS, MAX_INVENTORY_UPLOADS,
        RecoveryCatalogInventory, RecoveryMetadataInventory, capture_offline_inventory,
        plan_offline_inventory, release_offline_inventory, release_offline_point,
        verify_capture_inventory,
    },
};
use std::sync::Arc;

const TENANT: &str = "tenant-scale";
const BUCKET: &str = "logical-index";
const OVERFLOW_BUCKET: &str = "logical-index-overflow";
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
) -> (Arc<MemoryMetadata>, MemoryCatalog, IndexId) {
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = MemoryCatalog::new(metadata.clone());
    catalog.create_bucket(TENANT, BUCKET).await.unwrap();
    if shard_count > s3v_catalog::MAX_CATALOG_ITEMS {
        catalog
            .create_bucket(TENANT, OVERFLOW_BUCKET)
            .await
            .unwrap();
    }
    let mut last_id = None;
    for shard in 0..shard_count {
        let bucket = if shard < s3v_catalog::MAX_CATALOG_ITEMS {
            BUCKET
        } else {
            OVERFLOW_BUCKET
        };
        let record = catalog
            .create_index(TENANT, bucket, &format!("shard-{shard:04}"), &schema())
            .await
            .unwrap();
        last_id = Some(record.id);
    }
    (metadata, catalog, last_id.expect("at least one shard"))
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
        let (metadata, catalog, _) = setup_sharded_catalog(shard_count).await;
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
    let (metadata, catalog, overflow_id) = setup_sharded_catalog(overflow_count).await;
    let point_id = uuid::Uuid::new_v4().to_string();
    let tenants = vec![TENANT.to_owned()];

    assert!(matches!(
        metadata.inventory_metadata(TENANT).await,
        Err(Error::Capacity(_))
    ));
    assert!(matches!(
        catalog.inventory_catalog(TENANT).await,
        Err(CatalogError::Capacity)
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
