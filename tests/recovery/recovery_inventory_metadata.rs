use s3search::{
    Error,
    metadata::{Metadata, memory::MemoryMetadata},
    model::*,
    recovery::inventory::RecoveryMetadataInventory,
};
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Cosine,
    }
}
fn id(tenant: &str, index: &str) -> IndexId {
    IndexId {
        tenant: tenant.into(),
        index: index.into(),
    }
}
async fn contract(m: &(impl RecoveryMetadataInventory + ?Sized)) {
    assert!(
        m.inventory_metadata("empty")
            .await
            .unwrap()
            .resources
            .is_empty()
    );
    let a = id("tenant", "active_native");
    let b = id("tenant", "retired_native");
    m.create_index(&a, &schema()).await.unwrap();
    m.create_index(&b, &schema()).await.unwrap();
    for target in [&a, &b] {
        let writer = m.claim_writer(target, "receipt_writer").await.unwrap();
        for request in ["z_original", "a_original"] {
            let object = ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/wal/{}",
                    target.tenant,
                    target.index,
                    uuid::Uuid::new_v4()
                ),
                sha256: "a".repeat(64),
                bytes: 256,
            };
            m.commit(s3search::metadata::CommitRequest {
                id: target,
                writer: &writer,
                schema_version: 1,
                request_id: request,
                digest: &"b".repeat(64),
                object: &object,
                mutation_count: 1,
            })
            .await
            .unwrap();
        }
    }
    let receipts = m.inventory_requests(&b).await.unwrap();
    assert_eq!(
        receipts
            .iter()
            .map(|r| r.request_id.as_str())
            .collect::<Vec<_>>(),
        vec!["a_original", "z_original"]
    );
    assert_eq!(receipts[0].token.first_sequence, 2);
    assert_eq!(receipts[1].token.first_sequence, 1);
    m.retire_resource(&b).await.unwrap();
    assert_eq!(m.inventory_requests(&b).await.unwrap(), receipts);
    assert!(matches!(
        m.inventory_requests(&id("tenant", "absent")).await,
        Err(Error::NotFound)
    ));
    let inv = m.inventory_metadata("tenant").await.unwrap();
    assert_eq!(inv.resources.len(), 2);
    assert_eq!(inv.resources[0].index, a);
    assert!(inv.resources[0].retirement.is_none());
    assert_eq!(inv.resources[1].retirement.as_ref().unwrap().index, b);
    assert!(inv.quota.is_none());
    let before = inv.clone();
    assert!(matches!(
        m.inventory_metadata("bad tenant").await,
        Err(Error::Invalid(_))
    ));
    assert_eq!(m.inventory_metadata("tenant").await.unwrap(), before);
}
#[tokio::test]
async fn memory_inventory_includes_closed_and_native_identities() {
    contract(&MemoryMetadata::new()).await;
}
#[tokio::test]
async fn memory_complete_inventory_rejects_resource_overflow_without_mutation() {
    use s3search::recovery::inventory::MAX_INVENTORY_RESOURCES;
    let m = MemoryMetadata::new();
    for n in 0..MAX_INVENTORY_RESOURCES {
        m.create_index(&id("limit", &format!("i{n:04}")), &schema())
            .await
            .unwrap();
    }
    assert_eq!(
        m.inventory_metadata("limit").await.unwrap().resources.len(),
        MAX_INVENTORY_RESOURCES
    );
    m.create_index(&id("limit", "overflow"), &schema())
        .await
        .unwrap();
    assert!(matches!(
        m.inventory_metadata("limit").await,
        Err(Error::Capacity(_))
    ));
    assert_eq!(
        m.snapshot(&id("limit", "overflow")).await.unwrap().cursor,
        0
    );
    assert!(
        m.inventory_metadata("other")
            .await
            .unwrap()
            .resources
            .is_empty()
    );
}

#[tokio::test]
async fn completed_catalog_retirement_and_name_reuse_preserve_old_metadata_identity() {
    use s3search::catalog::{Catalog, MemoryCatalog};
    let metadata = std::sync::Arc::new(MemoryMetadata::new());
    let catalog = MemoryCatalog::new(metadata.clone());
    catalog.create_bucket("tenant", "bucket").await.unwrap();
    let old = catalog
        .create_index("tenant", "bucket", "same-name", &schema())
        .await
        .unwrap();
    catalog
        .guarded_delete_index("tenant", "bucket", "same-name", &old.id)
        .await
        .unwrap();
    catalog
        .complete_index_retirement("tenant", &old.id)
        .await
        .unwrap();
    let new = catalog
        .create_index("tenant", "bucket", "same-name", &schema())
        .await
        .unwrap();
    assert_ne!(old.id, new.id);
    let inventory = metadata.inventory_metadata("tenant").await.unwrap();
    assert_eq!(inventory.resources.len(), 2);
    assert!(
        inventory
            .resources
            .iter()
            .find(|r| r.index == old.id)
            .unwrap()
            .retirement
            .is_some()
    );
    assert!(
        inventory
            .resources
            .iter()
            .find(|r| r.index == new.id)
            .unwrap()
            .retirement
            .is_none()
    );
}

#[tokio::test]
async fn quota_inventory_keeps_closed_accounts_and_uncommitted_uploads() {
    use s3search::policy::{
        AdminActor, AdminChange, Limits, PolicyAuthority, TenantPolicy, TenantStatus,
        TierDefinition, TierRef, memory::MemoryPolicy,
    };
    use s3search::quota::UploadClass;
    use std::sync::Arc;
    let policy = Arc::new(MemoryPolicy::new());
    let change = |operation: &str| AdminChange {
        operation_id: operation.into(),
        actor: AdminActor {
            id: "synthetic_admin".into(),
            tenant: None,
        },
        reason: "inventory fixture".into(),
    };
    let tier = TierRef {
        tenant: None,
        id: "inventory".into(),
        version: 1,
    };
    policy
        .publish_tier(
            &change("tier"),
            &TierDefinition {
                tier: tier.clone(),
                limits: Limits::development(),
            },
        )
        .await
        .unwrap();
    policy
        .set_policy(
            &change("policy"),
            "tenant",
            0,
            &TenantPolicy {
                tier,
                status: TenantStatus::Active,
                override_limits: None,
                revoked_access_keys: vec![],
            },
        )
        .await
        .unwrap();
    let m = MemoryMetadata::new().with_quota_policy(policy);
    let active = id("tenant", "active");
    let closed = id("tenant", "closed");
    m.create_index(&active, &schema()).await.unwrap();
    m.create_index(&closed, &schema()).await.unwrap();
    let object = ObjectRef {
        key: format!(
            "v1/tenants/tenant/indexes/closed/wal/{}",
            uuid::Uuid::new_v4()
        ),
        sha256: "a".repeat(64),
        bytes: 32,
    };
    m.reserve_upload(&closed, &object, UploadClass::Write)
        .await
        .unwrap();
    m.retire_resource(&closed).await.unwrap();
    let inventory = m.inventory_metadata("tenant").await.unwrap();
    assert_eq!(inventory.resources.len(), 2);
    assert!(inventory.resources.iter().all(|r| r.quota_enrolled));
    let quota = inventory.quota.unwrap();
    assert_eq!(quota.usage.indexes, 1);
    assert_eq!(quota.usage.reserved_physical_bytes, 32);
    assert_eq!(quota.indexes.len(), 2);
    assert!(
        quota
            .indexes
            .iter()
            .find(|q| q.index == closed)
            .unwrap()
            .closed
    );
    assert_eq!(quota.uploads.len(), 1);
    assert_eq!(quota.uploads[0].object, object);
    assert!(
        !quota.uploads[0].released,
        "uncommitted upload remains a protected physical charge"
    );
}
