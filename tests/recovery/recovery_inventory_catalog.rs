use s3search::{
    catalog::{Catalog, CatalogError, MemoryCatalog},
    metadata::memory::MemoryMetadata,
    model::{IndexSchema, Metric},
    recovery::inventory::RecoveryCatalogInventory,
};
use std::sync::Arc;
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Cosine,
    }
}
#[tokio::test]
async fn memory_includes_complete_retirement_receipts_and_safe_name_reuse() {
    let catalog = MemoryCatalog::new(Arc::new(MemoryMetadata::new()));
    assert!(
        catalog
            .inventory_catalog("synthetic")
            .await
            .unwrap()
            .resources
            .is_empty()
    );
    let empty_digest = catalog.inventory_catalog_sha256("synthetic").await.unwrap();
    catalog
        .create_bucket("synthetic", "history-only")
        .await
        .unwrap();
    let bucket_digest = catalog.inventory_catalog_sha256("synthetic").await.unwrap();
    assert_ne!(empty_digest, bucket_digest);
    catalog
        .delete_bucket("synthetic", "history-only")
        .await
        .unwrap();
    let deleted_digest = catalog.inventory_catalog_sha256("synthetic").await.unwrap();
    assert_ne!(bucket_digest, deleted_digest);
    assert_ne!(empty_digest, deleted_digest);
    assert!(
        catalog
            .inventory_catalog("synthetic")
            .await
            .unwrap()
            .resources
            .is_empty()
    );
    assert_eq!(
        catalog.inventory_catalog_sha256("synthetic").await.unwrap(),
        deleted_digest
    );
    catalog.create_bucket("synthetic", "bucket").await.unwrap();
    let first = catalog
        .create_index("synthetic", "bucket", "index", &schema())
        .await
        .unwrap();
    let active = catalog.inventory_catalog("synthetic").await.unwrap();
    assert_eq!(active.resources.len(), 1);
    assert_eq!(active.resources[0].record, first);
    assert!(!active.resources[0].retired && !active.resources[0].cleanup_pending);
    catalog
        .guarded_delete_index("synthetic", "bucket", "index", &first.id)
        .await
        .unwrap();
    let pending = catalog.inventory_catalog("synthetic").await.unwrap();
    assert!(pending.resources[0].retired && pending.resources[0].cleanup_pending);
    catalog
        .complete_index_retirement("synthetic", &first.id)
        .await
        .unwrap();
    let completed = catalog.inventory_catalog("synthetic").await.unwrap();
    assert!(completed.resources[0].retired && !completed.resources[0].cleanup_pending);
    let replacement = catalog
        .create_index("synthetic", "bucket", "index", &schema())
        .await
        .unwrap();
    assert_ne!(first.id, replacement.id);
    let inventory = catalog.inventory_catalog("synthetic").await.unwrap();
    assert_eq!(inventory.resources.len(), 2);
    assert!(
        inventory
            .resources
            .windows(2)
            .all(|r| r[0].record.id.index < r[1].record.id.index)
    );
    assert!(
        inventory
            .resources
            .iter()
            .any(|r| r.record == first && r.retired && !r.cleanup_pending)
    );
    assert!(
        inventory
            .resources
            .iter()
            .any(|r| r.record == replacement && !r.retired && !r.cleanup_pending)
    );
    assert!(
        catalog
            .inventory_catalog("another")
            .await
            .unwrap()
            .resources
            .is_empty()
    );
    assert!(matches!(
        catalog.inventory_catalog("invalid/tenant").await,
        Err(CatalogError::Invalid(_))
    ));
}
#[tokio::test]
async fn memory_resource_bound_never_returns_partial_inventory() {
    use s3search::recovery::inventory::MAX_INVENTORY_RESOURCES;
    let catalog = MemoryCatalog::new(Arc::new(MemoryMetadata::new()));
    catalog.create_bucket("synthetic", "bucket").await.unwrap();
    let just_below = MAX_INVENTORY_RESOURCES - 1;
    for i in 0..just_below {
        catalog
            .create_index("synthetic", "bucket", &format!("index-{i}"), &schema())
            .await
            .unwrap();
    }
    assert_eq!(
        catalog
            .inventory_catalog("synthetic")
            .await
            .unwrap()
            .resources
            .len(),
        just_below
    );
    catalog
        .create_index("synthetic", "bucket", "at-limit", &schema())
        .await
        .unwrap();
    assert_eq!(
        catalog
            .inventory_catalog("synthetic")
            .await
            .unwrap()
            .resources
            .len(),
        MAX_INVENTORY_RESOURCES
    );
    catalog
        .create_bucket("synthetic", "bucket-overflow")
        .await
        .unwrap();
    catalog
        .create_index("synthetic", "bucket-overflow", "over-limit", &schema())
        .await
        .unwrap();
    assert!(matches!(
        catalog.inventory_catalog("synthetic").await,
        Err(CatalogError::Capacity)
    ));
}
