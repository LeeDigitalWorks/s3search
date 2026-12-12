use async_trait::async_trait;
use s3search::{
    Error, Result,
    catalog::{Catalog, MemoryCatalog},
    metadata::{CommitRequest, Metadata, memory::MemoryMetadata},
    model::*,
    recovery::{RecoveryCapture, RecoveryHold, inventory::*},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::Notify;

const TENANT: &str = "synthetic_inventory";
const PROFILE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn id(index: &str) -> IndexId {
    IndexId {
        tenant: TENANT.into(),
        index: index.into(),
    }
}
struct Controlled {
    inner: Arc<MemoryMetadata>,
    reads: AtomicUsize,
    captures: AtomicUsize,
    block: AtomicBool,
    entered: Notify,
    changed: AtomicBool,
    change_at: AtomicUsize,
    unknown_after: AtomicBool,
    redirect: AtomicBool,
    wrong_schema: AtomicBool,
}
impl Controlled {
    fn new(inner: Arc<MemoryMetadata>) -> Self {
        Self {
            inner,
            reads: AtomicUsize::new(0),
            captures: AtomicUsize::new(0),
            block: AtomicBool::new(false),
            entered: Notify::new(),
            changed: AtomicBool::new(false),
            change_at: AtomicUsize::new(1),
            unknown_after: AtomicBool::new(false),
            redirect: AtomicBool::new(false),
            wrong_schema: AtomicBool::new(false),
        }
    }
}
#[async_trait]
impl Metadata for Controlled {
    async fn create_index(&self, id: &IndexId, s: &IndexSchema) -> Result<()> {
        self.inner.create_index(id, s).await
    }
    async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
        self.inner.schema(id).await
    }
    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        self.inner.claim_writer(id, owner).await
    }
    async fn lookup_request(
        &self,
        id: &IndexId,
        request: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.inner.lookup_request(id, request, digest).await
    }
    async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
        self.inner.commit(request).await
    }
    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        self.inner.snapshot(id).await
    }
    async fn capture_recovery_hold(&self, id: &IndexId, point: &str) -> Result<RecoveryCapture> {
        if self.captures.fetch_add(1, Ordering::SeqCst) == 1 && self.block.load(Ordering::SeqCst) {
            self.entered.notify_one();
            std::future::pending::<()>().await;
        }
        let mut capture = self.inner.capture_recovery_hold(id, point).await?;
        if self.wrong_schema.load(Ordering::SeqCst) {
            capture.snapshot.current.schema.dimension = 3;
        }
        if self.unknown_after.swap(false, Ordering::SeqCst) {
            return Err(Error::UnknownOutcome);
        }
        Ok(capture)
    }
    async fn validate_recovery_hold(&self, id: &IndexId, point: &str) -> Result<RecoveryHold> {
        self.inner.validate_recovery_hold(id, point).await
    }
}
#[async_trait]
impl RecoveryMetadataInventory for Controlled {
    async fn inventory_metadata(&self, tenant: &str) -> Result<MetadataInventory> {
        let count = self.reads.fetch_add(1, Ordering::SeqCst);
        if count == self.change_at.load(Ordering::SeqCst)
            && self.changed.swap(false, Ordering::SeqCst)
        {
            self.inner.create_index(&id("inserted"), &schema()).await?;
        }
        self.inner
            .inventory_metadata(if self.redirect.load(Ordering::SeqCst) {
                "neighbor"
            } else {
                tenant
            })
            .await
    }
}
async fn plan(
    m: &dyn RecoveryMetadataInventory,
    c: &MemoryCatalog,
    point: &str,
) -> Result<InventoryPlan> {
    plan_offline_inventory(
        m,
        c,
        "371a97f6-4349-4b0f-a9dd-9eb42c965b47",
        "synthetic_namespace",
        point,
        PROFILE,
        &[TENANT.into()],
    )
    .await
}

#[tokio::test]
async fn complete_capture_keeps_active_completed_retired_name_reuse_and_native_ids() {
    let m = Arc::new(MemoryMetadata::new());
    let c = MemoryCatalog::new(m.clone());
    c.create_bucket(TENANT, "synthetic-bucket").await.unwrap();
    let old = c
        .create_index(TENANT, "synthetic-bucket", "old-index", &schema())
        .await
        .unwrap();
    c.delete_index(TENANT, "synthetic-bucket", "old-index")
        .await
        .unwrap();
    c.complete_index_retirement(TENANT, &old.id).await.unwrap();
    let new = c
        .create_index(TENANT, "synthetic-bucket", "old-index", &schema())
        .await
        .unwrap();
    m.create_index(&id("native_only"), &schema()).await.unwrap();
    let point = uuid::Uuid::new_v4().to_string();
    let p = plan(m.as_ref(), &c, &point).await.unwrap();
    assert_eq!(p.resource_count(), 3);
    assert_ne!(old.id, new.id);
    let saved = serde_json::to_vec(&p).unwrap();
    let cold = InventoryPlan::from_json(&saved).unwrap();
    let bundle = capture_offline_inventory(m.as_ref(), &c, &cold)
        .await
        .unwrap();
    assert_eq!(bundle.captures().len(), 3);
    let retired: Vec<_> = bundle
        .captures()
        .iter()
        .filter(|x| x.hold.resource_retired)
        .collect();
    assert_eq!(retired.len(), 1);
    assert_eq!(retired[0].hold.index, old.id);
    let retry = capture_offline_inventory(m.as_ref(), &c, &cold)
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(&bundle).unwrap(),
        serde_json::to_value(&retry).unwrap()
    );
    assert!(matches!(
        plan(m.as_ref(), &c, &point).await,
        Err(Error::IdempotencyConflict)
    ));
}
#[tokio::test]
async fn interrupted_capture_cold_plan_resumes_same_holds_without_release() {
    let m = Arc::new(MemoryMetadata::new());
    for name in ["a", "b"] {
        m.create_index(&id(name), &schema()).await.unwrap();
    }
    let c = Arc::new(MemoryCatalog::new(m.clone()));
    let controlled = Arc::new(Controlled::new(m.clone()));
    let point = uuid::Uuid::new_v4().to_string();
    let p = plan(controlled.as_ref(), &c, &point).await.unwrap();
    let saved = serde_json::to_vec(&p).unwrap();
    controlled.block.store(true, Ordering::SeqCst);
    let mc = controlled.clone();
    let cc = c.clone();
    let task =
        tokio::spawn(async move { capture_offline_inventory(mc.as_ref(), cc.as_ref(), &p).await });
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        controlled.entered.notified(),
    )
    .await
    .expect("second capture reached barrier");
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    let first = m.validate_recovery_hold(&id("a"), &point).await.unwrap();
    assert!(!first.released);
    assert!(matches!(
        m.validate_recovery_hold(&id("b"), &point).await,
        Err(Error::NotFound)
    ));
    controlled.block.store(false, Ordering::SeqCst);
    let cold = InventoryPlan::from_json(&saved).unwrap();
    let bundle = capture_offline_inventory(controlled.as_ref(), c.as_ref(), &cold)
        .await
        .unwrap();
    assert_eq!(bundle.captures().len(), 2);
    assert_eq!(bundle.captures()[0].hold, first);
}
#[tokio::test]
async fn observed_inventory_drift_and_invalid_configuration_never_capture() {
    let m = Arc::new(MemoryMetadata::new());
    m.create_index(&id("original"), &schema()).await.unwrap();
    let c = MemoryCatalog::new(m.clone());
    let controlled = Controlled::new(m.clone());
    controlled.changed.store(true, Ordering::SeqCst);
    let point = uuid::Uuid::new_v4().to_string();
    assert!(matches!(
        plan(&controlled, &c, &point).await,
        Err(Error::GenerationConflict)
    ));
    assert_eq!(controlled.captures.load(Ordering::SeqCst), 0);
    for (name, tenants, lineage, fingerprint) in [
        ("empty", vec![], "bad", PROFILE),
        (
            "duplicate",
            vec![TENANT.into(), TENANT.into()],
            "371a97f6-4349-4b0f-a9dd-9eb42c965b47",
            PROFILE,
        ),
        (
            "profile",
            vec![TENANT.into()],
            "371a97f6-4349-4b0f-a9dd-9eb42c965b47",
            "bad",
        ),
    ] {
        let before = controlled.reads.load(Ordering::SeqCst);
        assert!(
            matches!(
                plan_offline_inventory(
                    &controlled,
                    &c,
                    lineage,
                    "synthetic_namespace",
                    &point,
                    fingerprint,
                    &tenants
                )
                .await,
                Err(Error::Invalid(_))
            ),
            "{name}"
        );
        assert_eq!(controlled.reads.load(Ordering::SeqCst), before, "{name}");
    }
}
#[tokio::test]
async fn changed_or_released_capture_dependencies_cannot_complete_saved_plan() {
    for released in [false, true] {
        let m = Arc::new(MemoryMetadata::new());
        m.create_index(&id("a"), &schema()).await.unwrap();
        let c = MemoryCatalog::new(m.clone());
        let point = uuid::Uuid::new_v4().to_string();
        let p = plan(m.as_ref(), &c, &point).await.unwrap();
        capture_offline_inventory(m.as_ref(), &c, &p).await.unwrap();
        if released {
            m.release_recovery_hold(&id("a"), &point).await.unwrap();
        } else {
            m.create_index(&id("b"), &schema()).await.unwrap();
        }
        let result = capture_offline_inventory(m.as_ref(), &c, &p).await;
        assert!(
            if released {
                matches!(result, Err(Error::LeaseExpired))
            } else {
                matches!(result, Err(Error::GenerationConflict))
            },
            "released={released}: {result:?}"
        );
    }
}
#[tokio::test]
async fn empty_inventory_is_complete_zero_and_plan_parser_rejects_tampering() {
    let m = MemoryMetadata::new();
    let c = MemoryCatalog::new(Arc::new(MemoryMetadata::new()));
    let p = plan(&m, &c, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert_eq!(p.resource_count(), 0);
    assert!(
        capture_offline_inventory(&m, &c, &p)
            .await
            .unwrap()
            .captures()
            .is_empty()
    );
    let mut value = serde_json::to_value(&p).unwrap();
    value["inventory_sha256"] = serde_json::json!("b".repeat(64));
    assert!(matches!(
        InventoryPlan::from_json(&serde_json::to_vec(&value).unwrap()),
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        InventoryPlan::from_json(&vec![b' '; MAX_INVENTORY_BYTES + 1]),
        Err(Error::Capacity(_))
    ));
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(64))]
    #[test]
    fn arbitrary_inventory_plan_parser_never_panics(bytes in proptest::collection::vec(proptest::prelude::any::<u8>(),0..16384)) {
        let _=InventoryPlan::from_json(&bytes);
    }
}

#[tokio::test]
async fn concurrent_insertion_after_hold_acquisition_rejects_completion_and_retains_holds() {
    let m = Arc::new(MemoryMetadata::new());
    m.create_index(&id("original"), &schema()).await.unwrap();
    let c = MemoryCatalog::new(m.clone());
    let controlled = Controlled::new(m.clone());
    let point = uuid::Uuid::new_v4().to_string();
    let p = plan(&controlled, &c, &point).await.unwrap();
    controlled.change_at.store(3, Ordering::SeqCst);
    controlled.changed.store(true, Ordering::SeqCst);
    assert!(matches!(
        capture_offline_inventory(&controlled, &c, &p).await,
        Err(Error::GenerationConflict)
    ));
    assert_eq!(controlled.captures.load(Ordering::SeqCst), 1);
    assert!(
        !m.validate_recovery_hold(&id("original"), &point)
            .await
            .unwrap()
            .released
    );
    assert!(matches!(
        m.validate_recovery_hold(&id("inserted"), &point).await,
        Err(Error::NotFound)
    ));
}

#[tokio::test]
async fn lost_capture_acknowledgment_reconciles_same_plan_without_new_revision() {
    let m = Arc::new(MemoryMetadata::new());
    m.create_index(&id("a"), &schema()).await.unwrap();
    let c = MemoryCatalog::new(m.clone());
    let controlled = Controlled::new(m.clone());
    let point = uuid::Uuid::new_v4().to_string();
    let p = plan(&controlled, &c, &point).await.unwrap();
    controlled.unknown_after.store(true, Ordering::SeqCst);
    assert!(matches!(
        capture_offline_inventory(&controlled, &c, &p).await,
        Err(Error::UnknownOutcome)
    ));
    let first = m.validate_recovery_hold(&id("a"), &point).await.unwrap();
    let retry = capture_offline_inventory(&controlled, &c, &p)
        .await
        .unwrap();
    assert_eq!(retry.captures()[0].hold, first);
    assert_eq!(
        m.inventory_metadata(TENANT).await.unwrap().resources[0].revision,
        first.captured_revision
    );
}

struct RedirectCatalog {
    inner: MemoryCatalog,
}
#[async_trait]
impl Catalog for RedirectCatalog {
    async fn create_bucket(
        &self,
        t: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::BucketRecord> {
        self.inner.create_bucket(t, n).await
    }
    async fn get_bucket(
        &self,
        t: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::BucketRecord> {
        self.inner.get_bucket(t, n).await
    }
    async fn list_buckets(
        &self,
        t: &str,
        r: s3search::catalog::ListRequest<'_>,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::Page<s3search::catalog::BucketRecord>>
    {
        self.inner.list_buckets(t, r).await
    }
    async fn create_index(
        &self,
        t: &str,
        b: &str,
        n: &str,
        s: &IndexSchema,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::IndexRecord> {
        self.inner.create_index(t, b, n, s).await
    }
    async fn get_index(
        &self,
        t: &str,
        b: &str,
        n: &str,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::IndexRecord> {
        self.inner.get_index(t, b, n).await
    }
    async fn list_indexes(
        &self,
        t: &str,
        b: &str,
        r: s3search::catalog::ListRequest<'_>,
    ) -> s3search::catalog::CatalogResult<s3search::catalog::Page<s3search::catalog::IndexRecord>>
    {
        self.inner.list_indexes(t, b, r).await
    }
}
#[async_trait]
impl RecoveryCatalogInventory for RedirectCatalog {
    async fn inventory_catalog(
        &self,
        _: &str,
    ) -> s3search::catalog::CatalogResult<CatalogInventory> {
        self.inner.inventory_catalog("neighbor").await
    }
}
#[tokio::test]
async fn matching_neighbor_inventories_cannot_redirect_requested_scope() {
    let m = Arc::new(MemoryMetadata::new());
    let controlled = Controlled::new(m.clone());
    controlled.redirect.store(true, Ordering::SeqCst);
    let c = RedirectCatalog {
        inner: MemoryCatalog::new(m),
    };
    let result = plan_offline_inventory(
        &controlled,
        &c,
        "371a97f6-4349-4b0f-a9dd-9eb42c965b47",
        "synthetic_namespace",
        &uuid::Uuid::new_v4().to_string(),
        PROFILE,
        &[TENANT.into()],
    )
    .await;
    assert!(matches!(result, Err(Error::Corrupt(_))), "{result:?}");
    assert_eq!(controlled.captures.load(Ordering::SeqCst), 0);
}
#[tokio::test]
async fn valid_capture_with_changed_schema_cannot_complete_bundle() {
    let m = Arc::new(MemoryMetadata::new());
    m.create_index(&id("a"), &schema()).await.unwrap();
    let c = MemoryCatalog::new(m.clone());
    let controlled = Controlled::new(m);
    let p = plan(&controlled, &c, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    controlled.wrong_schema.store(true, Ordering::SeqCst);
    let result = capture_offline_inventory(&controlled, &c, &p).await;
    assert!(matches!(result, Err(Error::Corrupt(_))), "{result:?}");
    assert_eq!(controlled.captures.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn explicit_tenant_count_bound_and_multiple_tenant_capture_are_complete() {
    for count in [1, MAX_INVENTORY_TENANTS, MAX_INVENTORY_TENANTS + 1] {
        let m = Arc::new(MemoryMetadata::new());
        let c = MemoryCatalog::new(m.clone());
        let tenants: Vec<String> = (0..count).map(|i| format!("tenant_{i:02}")).collect();
        let result = plan_offline_inventory(
            m.as_ref(),
            &c,
            "371a97f6-4349-4b0f-a9dd-9eb42c965b47",
            "synthetic_namespace",
            &uuid::Uuid::new_v4().to_string(),
            PROFILE,
            &tenants,
        )
        .await;
        if count > MAX_INVENTORY_TENANTS {
            assert!(matches!(result, Err(Error::Invalid(_))), "count={count}");
        } else {
            let plan = result.unwrap();
            assert_eq!(plan.resource_count(), 0, "count={count}");
            assert!(
                capture_offline_inventory(m.as_ref(), &c, &plan)
                    .await
                    .unwrap()
                    .captures()
                    .is_empty(),
                "count={count}"
            );
        }
    }
    let m = Arc::new(MemoryMetadata::new());
    let c = MemoryCatalog::new(m.clone());
    let tenants: Vec<String> = vec!["tenant_b".into(), "tenant_a".into()];
    for tenant in &tenants {
        m.create_index(
            &IndexId {
                tenant: tenant.clone(),
                index: "native".into(),
            },
            &schema(),
        )
        .await
        .unwrap();
    }
    let plan = plan_offline_inventory(
        m.as_ref(),
        &c,
        "371a97f6-4349-4b0f-a9dd-9eb42c965b47",
        "synthetic_namespace",
        &uuid::Uuid::new_v4().to_string(),
        PROFILE,
        &tenants,
    )
    .await
    .unwrap();
    let bundle = capture_offline_inventory(m.as_ref(), &c, &plan)
        .await
        .unwrap();
    assert_eq!(
        bundle
            .captures()
            .iter()
            .map(|capture| capture.hold.index.tenant.as_str())
            .collect::<Vec<_>>(),
        vec!["tenant_a", "tenant_b"]
    );
}

#[tokio::test]
async fn capture_artifact_requires_exact_coverage_and_cold_checks_never_create_holds() {
    let m = Arc::new(MemoryMetadata::new());
    for name in ["a", "b"] {
        m.create_index(&id(name), &schema()).await.unwrap();
    }
    let c = MemoryCatalog::new(m.clone());
    let point = uuid::Uuid::new_v4().to_string();
    let p = plan(m.as_ref(), &c, &point).await.unwrap();
    assert!(matches!(
        verify_capture_inventory(m.as_ref(), &c, &p, &[]).await,
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        m.validate_recovery_hold(&id("a"), &point).await,
        Err(Error::NotFound)
    ));
    let bundle = capture_offline_inventory(m.as_ref(), &c, &p).await.unwrap();
    let encoded = serde_json::to_vec(&bundle).unwrap();
    let parsed = UnverifiedCaptureBundle::from_json(&encoded).unwrap();
    let before = m.inventory_metadata(TENANT).await.unwrap();
    verify_capture_inventory(m.as_ref(), &c, parsed.plan(), parsed.captures())
        .await
        .unwrap();
    assert_eq!(m.inventory_metadata(TENANT).await.unwrap(), before);
    let valid = serde_json::to_value(&bundle).unwrap();
    for name in [
        "missing",
        "duplicate",
        "reordered",
        "released",
        "schema",
        "unknown",
    ] {
        let mut value = valid.clone();
        match name {
            "missing" => {
                value["captures"].as_array_mut().unwrap().pop();
            }
            "duplicate" => {
                value["captures"][1] = value["captures"][0].clone();
            }
            "reordered" => {
                value["captures"].as_array_mut().unwrap().swap(0, 1);
            }
            "released" => {
                value["captures"][0]["hold"]["released"] = true.into();
            }
            "schema" => {
                value["captures"][0]["snapshot"]["current"]["schema"]["dimension"] = 3.into();
            }
            "unknown" => {
                value["drained"] = true.into();
            }
            _ => unreachable!(),
        }
        assert!(
            matches!(
                UnverifiedCaptureBundle::from_json(&serde_json::to_vec(&value).unwrap()),
                Err(Error::Corrupt(_))
            ),
            "{name}"
        );
    }
    m.release_recovery_hold(&id("a"), &point).await.unwrap();
    assert!(matches!(
        verify_capture_inventory(m.as_ref(), &c, parsed.plan(), parsed.captures()).await,
        Err(Error::LeaseExpired)
    ));
}

#[tokio::test]
async fn cold_verification_compares_durable_capture_contents_not_only_hold_identity() {
    let m = Arc::new(MemoryMetadata::new());
    m.create_index(&id("a"), &schema()).await.unwrap();
    let c = MemoryCatalog::new(m.clone());
    let p = plan(m.as_ref(), &c, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let bundle = capture_offline_inventory(m.as_ref(), &c, &p).await.unwrap();
    let mut captures = bundle.captures().to_vec();
    captures[0].snapshot.retained_manifests.push(ManifestRef {
        format_version: 1,
        generation: 99,
        indexed_through: 0,
        object: ObjectRef {
            key: format!("v1/tenants/{TENANT}/indexes/a/checkpoints/unrestored"),
            sha256: "a".repeat(64),
            bytes: 256,
        },
    });
    assert!(
        matches!(
            verify_capture_inventory(m.as_ref(), &c, &p, &captures).await,
            Err(Error::Corrupt(_))
        ),
        "altered durable snapshot contents must reject"
    );
}
