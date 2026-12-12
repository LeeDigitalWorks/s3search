//! End-to-end native recovery inventories over actual Root and catalog objects.
use object_store::memory::InMemory;
use s3search::{
    catalog::{Catalog, ObjectCatalog},
    metadata::{Metadata, object::ObjectMetadata},
    model::*,
    recovery::inventory::{
        RecoveryCatalogInventory, RecoveryMetadataInventory, capture_offline_inventory,
        plan_offline_inventory, verify_capture_inventory,
    },
};
use sha2::{Digest, Sha256};
use std::sync::Arc;

fn schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}

/// Both inventory types participate in the real serving workflow. This proves
/// the composite contract, not physical deletion or live-provider qualification.
#[tokio::test]
async fn native_full_inventory_and_holds_survive_reopen_and_retirement_receipts() {
    const NAMESPACE: &str = "native_recovery_inventory";
    let backend = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), NAMESPACE, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(
            backend.clone(),
            NAMESPACE,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let tenant = "tenant";
    assert!(
        metadata
            .inventory_metadata(tenant)
            .await
            .unwrap()
            .resources
            .is_empty()
    );
    assert!(
        catalog
            .inventory_catalog(tenant)
            .await
            .unwrap()
            .resources
            .is_empty()
    );
    let empty_digest = catalog.inventory_catalog_sha256(tenant).await.unwrap();
    let reopened_empty = ObjectCatalog::new(
        backend.clone(),
        NAMESPACE,
        None,
        metadata.clone() as Arc<dyn Metadata>,
    )
    .unwrap();
    assert_eq!(
        empty_digest,
        reopened_empty
            .inventory_catalog_sha256(tenant)
            .await
            .unwrap()
    );
    catalog.create_bucket(tenant, "history").await.unwrap();
    let populated_bucket_digest = catalog.inventory_catalog_sha256(tenant).await.unwrap();
    assert_ne!(empty_digest, populated_bucket_digest);
    catalog.delete_bucket(tenant, "history").await.unwrap();
    let deleted_bucket_digest = catalog.inventory_catalog_sha256(tenant).await.unwrap();
    assert_ne!(empty_digest, deleted_bucket_digest);
    assert_ne!(populated_bucket_digest, deleted_bucket_digest);
    catalog.create_bucket(tenant, "bucket").await.unwrap();

    let active = catalog
        .create_index(tenant, "bucket", "active", &schema())
        .await
        .unwrap();
    let retired = catalog
        .create_index(tenant, "bucket", "retired", &schema())
        .await
        .unwrap();
    for target in [&retired.id, &active.id] {
        let writer = metadata
            .claim_writer(target, "recovery_inventory")
            .await
            .unwrap();
        for request in ["z_original", "a_original"] {
            let batch = WalBatch {
                format_version: FORMAT_VERSION,
                index: target.clone(),
                schema_version: 1,
                request_id: request.into(),
                mutations: vec![Mutation::Upsert {
                    document: Document {
                        key: request.into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            };
            let digest =
                s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
            metadata
                .commit_slot(target, &writer, &batch, &digest, &[])
                .await
                .unwrap();
        }
    }
    catalog
        .guarded_delete_index(tenant, "bucket", "retired", &retired.id)
        .await
        .unwrap();
    let pending = catalog.inventory_catalog(tenant).await.unwrap();
    let pending = pending
        .resources
        .iter()
        .find(|resource| resource.record.id == retired.id)
        .unwrap();
    assert!(pending.retired && pending.cleanup_pending);
    assert!(matches!(
        catalog.complete_index_retirement(tenant, &retired.id).await,
        Err(s3search::catalog::CatalogError::Conflict)
    ));
    let pending = catalog.inventory_catalog(tenant).await.unwrap();
    let pending = pending
        .resources
        .iter()
        .find(|resource| resource.record.id == retired.id)
        .unwrap();
    assert!(pending.retired && pending.cleanup_pending);

    // An independently created, genuinely empty retired Root is drained without
    // manufacturing checkpoint membership or deleting the data-bearing Root.
    let drained = catalog
        .create_index(tenant, "bucket", "drained", &schema())
        .await
        .unwrap();
    catalog
        .guarded_delete_index(tenant, "bucket", "drained", &drained.id)
        .await
        .unwrap();
    catalog
        .complete_index_retirement(tenant, &drained.id)
        .await
        .unwrap();
    let replacement = catalog
        .create_index(tenant, "bucket", "drained", &schema())
        .await
        .unwrap();
    assert_ne!(drained.id, replacement.id);
    let complete = catalog.inventory_catalog(tenant).await.unwrap();
    assert_eq!(complete.resources.len(), 4);
    assert!(complete.resources.iter().any(|resource| {
        resource.record.id == retired.id && resource.retired && resource.cleanup_pending
    }));
    assert!(complete.resources.iter().any(|resource| {
        resource.record.id == drained.id && resource.retired && !resource.cleanup_pending
    }));
    assert!(complete.resources.iter().any(|resource| {
        resource.record.id == replacement.id && !resource.retired && !resource.cleanup_pending
    }));
    let requests = metadata.inventory_requests(&retired.id).await.unwrap();
    assert_eq!(
        requests
            .iter()
            .map(|request| request.request_id.as_str())
            .collect::<Vec<_>>(),
        vec!["a_original", "z_original"]
    );
    assert_eq!(requests[0].token.first_sequence, 2);
    // Reconstruct both the metadata facade and catalog over the same durable
    // objects before starting the read-only planning and hold-acquisition work.
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), NAMESPACE, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(
            backend.clone(),
            NAMESPACE,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let point = uuid::Uuid::new_v4().to_string();
    let plan = plan_offline_inventory(
        metadata.as_ref(),
        catalog.as_ref(),
        &uuid::Uuid::new_v4().to_string(),
        NAMESPACE,
        &point,
        &"d".repeat(64),
        &[tenant.into()],
    )
    .await
    .unwrap();
    assert_eq!(plan.resource_count(), 4);
    let bundle = capture_offline_inventory(metadata.as_ref(), catalog.as_ref(), &plan)
        .await
        .unwrap();
    assert_eq!(bundle.captures().len(), 4);
    verify_capture_inventory(
        metadata.as_ref(),
        catalog.as_ref(),
        &plan,
        bundle.captures(),
    )
    .await
    .unwrap();
    for resource in &plan.tenants()[0].metadata.resources {
        let capture = metadata
            .inventory_capture(&resource.index, &point)
            .await
            .unwrap();
        assert!(!capture.hold.released);
        assert_eq!(capture.hold.resource_retired, resource.retirement.is_some());
    }
    // Acquisition and inspection do not authorize removal of existing pins,
    // immutable Roots, request records, retirement receipts, or hold archives.
    assert!(metadata.supports_recovery());
}
