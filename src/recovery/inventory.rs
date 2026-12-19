//! Complete bounded inventories. An inventory or capture bundle is not a restore proof.
use crate::{
    Error, Result,
    catalog::{Catalog, CatalogResult, IndexRecord},
    metadata::Metadata,
    model::{IndexId, IndexSchema, ObjectRef, ResourceRetirement},
    quota::{IndexUsage, QuotaUsage, UploadClass},
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

pub const MAX_INVENTORY_TENANTS: usize = 64;
/// Bounded recovery inventory resource cap supporting up to 1,024 shards.
pub const MAX_INVENTORY_RESOURCES: usize = 1_024;
/// Bounded recovery inventory upload cap (16 uploads per resource at full shard capacity).
pub const MAX_INVENTORY_UPLOADS: usize = 16_384;
/// Bounded recovery inventory row cap (256 rows per resource at full shard capacity).
pub const MAX_INVENTORY_ROWS: usize = 262_144;
/// Bounded recovery inventory byte cap (64 KiB per resource at full shard capacity).
pub const MAX_INVENTORY_BYTES: usize = 64 * 1024 * 1024;

const _: () = {
    assert!(MAX_INVENTORY_RESOURCES == s3v_proto::SLOT_INVENTORY_MAX_RESOURCES);
    assert!(MAX_INVENTORY_ROWS as u64 == s3v_proto::SLOT_INVENTORY_MAX_ROWS);
    assert!(MAX_INVENTORY_BYTES as u64 == s3v_proto::SLOT_INVENTORY_MAX_BYTES);
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResourceInventory {
    pub index: IndexId,
    pub schema: IndexSchema,
    pub cursor: u64,
    pub revision: u64,
    pub retirement: Option<ResourceRetirement>,
    pub quota_enrolled: bool,
    pub encryption_required: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct QuotaIndexInventory {
    pub index: IndexId,
    pub usage: IndexUsage,
    pub closed: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UploadInventory {
    pub index: IndexId,
    pub object: ObjectRef,
    pub class: UploadClass,
    pub released: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct QuotaInventory {
    pub usage: QuotaUsage,
    pub indexes: Vec<QuotaIndexInventory>,
    pub uploads: Vec<UploadInventory>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct MetadataInventory {
    pub tenant: String,
    pub resources: Vec<ResourceInventory>,
    pub quota: Option<QuotaInventory>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CatalogResourceInventory {
    pub record: IndexRecord,
    pub retired: bool,
    pub cleanup_pending: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CatalogInventory {
    pub tenant: String,
    pub resources: Vec<CatalogResourceInventory>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RequestInventory {
    pub request_id: String,
    pub digest: String,
    pub token: crate::model::CommitToken,
}
#[async_trait]
pub trait RecoveryMetadataInventory: Metadata {
    async fn inventory_metadata(&self, tenant: &str) -> Result<MetadataInventory>;
    async fn inventory_capture(
        &self,
        _index: &IndexId,
        _point: &str,
    ) -> Result<super::RecoveryCapture> {
        Err(Error::Invalid(
            "adapter does not support read-only recovery capture inspection".into(),
        ))
    }
    async fn inventory_requests(&self, _index: &IndexId) -> Result<Vec<RequestInventory>> {
        Err(Error::Invalid(
            "adapter does not support recovery request inventory".into(),
        ))
    }
    /// Exact authoritative revision after committing this capture. Some adapters
    /// advance again when publishing the captured snapshot's state row.
    fn recovery_capture_committed_revision(&self, hold: &super::RecoveryHold) -> Result<u64> {
        Ok(hold.captured_revision)
    }
}
#[async_trait]
pub trait RecoveryCatalogInventory: Catalog {
    async fn inventory_catalog(&self, tenant: &str) -> CatalogResult<CatalogInventory>;
    async fn inventory_catalog_sha256(&self, _tenant: &str) -> CatalogResult<String> {
        Err(crate::catalog::CatalogError::Unsupported)
    }
}

/// Shared budget charges all scanned rows, including rows not retained in the result.
#[derive(Default)]
pub(crate) struct InventoryBudget {
    rows: usize,
    bytes: usize,
}
impl InventoryBudget {
    pub(crate) fn charge(&mut self, key: &[u8], value: &[u8]) -> Result<()> {
        self.charge_bytes(
            key.len()
                .checked_add(value.len())
                .ok_or_else(|| Error::Capacity("recovery inventory bytes".into()))?,
        )
    }
    pub(crate) fn charge_bytes(&mut self, row_bytes: usize) -> Result<()> {
        let bytes = self
            .bytes
            .checked_add(row_bytes)
            .ok_or_else(|| Error::Capacity("recovery inventory bytes".into()))?;
        if self.rows >= MAX_INVENTORY_ROWS || bytes > MAX_INVENTORY_BYTES {
            return Err(Error::Capacity("recovery inventory scan".into()));
        }
        self.rows += 1;
        self.bytes = bytes;
        Ok(())
    }
    pub(crate) fn charge_serialized<T: Serialize>(&mut self, value: &T) -> Result<()> {
        self.charge(&[], &serde_json::to_vec(value)?)
    }
}

use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TenantInventory {
    pub metadata: MetadataInventory,
    pub catalog: CatalogInventory,
}

/// Persist this plan before capture. Parsing it never certifies drain or restore.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InventoryPlan {
    format_version: u32,
    source_lineage: String,
    source_namespace: String,
    point_id: String,
    metadata_dependencies_sha256: String,
    tenants: Vec<TenantInventory>,
    inventory_sha256: String,
}
impl InventoryPlan {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_INVENTORY_BYTES {
            return Err(Error::Capacity("recovery inventory plan bytes".into()));
        }
        let plan: Self = serde_json::from_slice(bytes)
            .map_err(|_| Error::Invalid("recovery inventory plan schema".into()))?;
        plan.validate()?;
        Ok(plan)
    }
    pub fn tenants(&self) -> &[TenantInventory] {
        &self.tenants
    }
    pub fn source_lineage(&self) -> &str {
        &self.source_lineage
    }
    pub fn source_namespace(&self) -> &str {
        &self.source_namespace
    }
    pub fn metadata_dependencies_sha256(&self) -> &str {
        &self.metadata_dependencies_sha256
    }
    pub fn point_id(&self) -> &str {
        &self.point_id
    }
    pub fn inventory_sha256(&self) -> &str {
        &self.inventory_sha256
    }
    pub fn resource_count(&self) -> usize {
        self.tenants
            .iter()
            .map(|t| t.metadata.resources.len())
            .sum()
    }
    fn validate(&self) -> Result<()> {
        super::point_id(&self.source_lineage)?;
        super::point_id(&self.point_id)?;
        crate::query::validate_id(&IndexId {
            tenant: self.source_namespace.clone(),
            index: "inventory".into(),
        })?;
        if self.format_version != 1
            || self.tenants.is_empty()
            || self.tenants.len() > MAX_INVENTORY_TENANTS
            || self.resource_count() > MAX_INVENTORY_RESOURCES
            || !hex_digest(&self.metadata_dependencies_sha256)
        {
            return Err(Error::Invalid("recovery inventory plan bounds".into()));
        }
        let mut prior: Option<&str> = None;
        for t in &self.tenants {
            if prior.is_some_and(|p| p >= t.metadata.tenant.as_str()) {
                return Err(Error::Corrupt("inventory tenant ordering".into()));
            }
            validate_tenant_inventory(t)?;
            prior = Some(&t.metadata.tenant);
        }
        if self.inventory_sha256 != inventory_digest(&self.tenants)? {
            return Err(Error::Corrupt("inventory digest".into()));
        }
        Ok(())
    }
}
fn hex_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn inventory_digest(tenants: &[TenantInventory]) -> Result<String> {
    Ok(s3v_format::encode_hex_lower(&Sha256::digest(
        serde_json::to_vec(tenants)?,
    )))
}
fn corrupt(message: &str) -> Error {
    Error::Corrupt(message.into())
}
fn catalog_error(error: crate::catalog::CatalogError) -> Error {
    use crate::catalog::CatalogError as C;
    match error {
        C::Invalid(s) => Error::Invalid(s),
        C::Capacity => Error::Capacity("catalog recovery inventory".into()),
        C::Dependency(e) => Error::Dependency(format!("catalog inventory: {e}")),
        C::UnknownOutcome => Error::UnknownOutcome,
        C::PolicyDenied => Error::PolicyDenied,
        C::QuotaExceeded(s) => Error::QuotaExceeded(s),
        C::NotFound => Error::NotFound,
        C::Conflict | C::StalePage => Error::GenerationConflict,
        C::Unsupported => Error::Invalid("catalog recovery inventory unsupported".into()),
        C::Corrupt => corrupt("catalog inventory"),
    }
}
fn add(total: &mut u64, value: u64) -> Result<()> {
    *total = total
        .checked_add(value)
        .ok_or_else(|| corrupt("inventory accounting overflow"))?;
    Ok(())
}
fn validate_metadata_inventory(
    m: &MetadataInventory,
) -> Result<BTreeMap<&IndexId, &ResourceInventory>> {
    crate::query::validate_id(&IndexId {
        tenant: m.tenant.clone(),
        index: "inventory".into(),
    })?;
    if m.resources.len() > MAX_INVENTORY_RESOURCES {
        return Err(corrupt("inventory tenant or cardinality"));
    }
    let mut resources = BTreeMap::new();
    let mut last: Option<&IndexId> = None;
    for r in &m.resources {
        crate::query::validate_id(&r.index)?;
        crate::query::validate_schema(&r.schema)?;
        if r.index.tenant != m.tenant
            || last.is_some_and(|p| p >= &r.index)
            || r.retirement
                .as_ref()
                .is_some_and(|closed| closed.index != r.index)
        {
            return Err(corrupt("inventory resource identity or order"));
        }
        resources.insert(&r.index, r);
        last = Some(&r.index);
    }
    if let Some(q) = &m.quota {
        if q.indexes.len() > MAX_INVENTORY_RESOURCES || q.uploads.len() > MAX_INVENTORY_UPLOADS {
            return Err(Error::Capacity("inventory quota entries".into()));
        }
        let enrolled: BTreeSet<_> = m
            .resources
            .iter()
            .filter(|r| r.quota_enrolled)
            .map(|r| &r.index)
            .collect();
        let mut actual = BTreeSet::new();
        let mut sum = QuotaUsage::default();
        for account in &q.indexes {
            let r = resources
                .get(&account.index)
                .ok_or_else(|| corrupt("quota account missing metadata"))?;
            if !r.quota_enrolled
                || (account.closed
                    && (account.usage.live_records != 0 || account.usage.logical_bytes != 0))
                || account.closed != r.retirement.is_some()
                || !actual.insert(&account.index)
                || account.usage.initialized_cursor != r.cursor
            {
                return Err(corrupt("quota resource disagreement"));
            }
            if !account.closed {
                add(&mut sum.indexes, 1)?;
            }
            add(&mut sum.live_records, account.usage.live_records)?;
            add(&mut sum.logical_bytes, account.usage.logical_bytes)?;
        }
        if enrolled != actual {
            return Err(corrupt("quota account coverage"));
        }
        let mut objects = BTreeSet::new();
        for u in &q.uploads {
            if !enrolled.contains(&u.index) || !objects.insert((&u.index, &u.object.key)) {
                return Err(corrupt("upload inventory identity"));
            }
            crate::storage::deletion_path(&u.index, &u.object)?;
            if !hex_digest(&u.object.sha256) {
                return Err(corrupt("upload inventory digest"));
            }
            if !u.released {
                add(&mut sum.reserved_physical_bytes, u.object.bytes)?;
                if u.class == UploadClass::Maintenance {
                    add(&mut sum.maintenance_reserved_physical_bytes, u.object.bytes)?;
                }
            }
        }
        if sum != q.usage {
            return Err(corrupt("aggregate inventory quota disagreement"));
        }
    } else if m.resources.iter().any(|r| r.quota_enrolled) {
        return Err(corrupt("enrolled inventory without quota"));
    }
    Ok(resources)
}

fn validate_tenant_inventory(t: &TenantInventory) -> Result<()> {
    let m = &t.metadata;
    if t.catalog.tenant != m.tenant || t.catalog.resources.len() > MAX_INVENTORY_RESOURCES {
        return Err(corrupt("inventory tenant or cardinality"));
    }
    let resources = validate_metadata_inventory(m)?;
    let mut ids = BTreeSet::new();
    let mut active_names = BTreeSet::new();
    let mut last: Option<&IndexId> = None;
    for c in &t.catalog.resources {
        crate::catalog::validate_bucket_name(&c.record.bucket).map_err(catalog_error)?;
        crate::catalog::validate_index_name(&c.record.name).map_err(catalog_error)?;
        if (!c.retired && c.cleanup_pending) || last.is_some_and(|p| p >= &c.record.id) {
            return Err(corrupt("catalog metadata disagreement"));
        }
        if !c.record.shard_ids.is_empty()
            && (c.record.shard_ids.len() < 2
                || c.record.shard_ids.len() > MAX_INVENTORY_RESOURCES
                || c.record.shard_ids[0] != c.record.id)
        {
            return Err(corrupt("catalog shard identity layout"));
        }
        for shard in c.record.effective_shards() {
            crate::query::validate_id(shard)?;
            if shard.tenant != m.tenant {
                return Err(corrupt("catalog shard tenant mismatch"));
            }
            let r = resources
                .get(shard)
                .ok_or_else(|| corrupt("catalog identity missing metadata"))?;
            if c.record.schema != r.schema
                || c.retired != r.retirement.is_some()
                || !ids.insert(shard)
            {
                return Err(corrupt("catalog metadata disagreement"));
            }
        }
        if !c.retired && !active_names.insert((&c.record.bucket, &c.record.name)) {
            return Err(corrupt("catalog aliases"));
        }
        last = Some(&c.record.id);
    }
    // IDs outside the catalog are explicit native resources, not omissions.
    Ok(())
}

fn normalize_scanned_metadata(m: &mut MetadataInventory, tenant: &str) -> Result<()> {
    if m.tenant != tenant {
        return Err(corrupt("inventory returned another tenant"));
    }
    m.resources.sort_by(|a, b| a.index.cmp(&b.index));
    if let Some(q) = &mut m.quota {
        q.indexes.sort_by(|a, b| a.index.cmp(&b.index));
        q.uploads
            .sort_by(|a, b| (&a.index, &a.object.key).cmp(&(&b.index, &b.object.key)));
    }
    Ok(())
}

async fn scan_metadata(
    metadata: &dyn RecoveryMetadataInventory,
    tenants: &[String],
) -> Result<Vec<MetadataInventory>> {
    let mut result = Vec::with_capacity(tenants.len());
    let mut bytes = 0usize;
    let mut count = 0usize;
    for tenant in tenants {
        let mut m = metadata.inventory_metadata(tenant).await?;
        normalize_scanned_metadata(&mut m, tenant)?;
        validate_metadata_inventory(&m)?;
        count = count
            .checked_add(m.resources.len())
            .ok_or_else(|| Error::Capacity("inventory resources".into()))?;
        bytes = bytes
            .checked_add(serde_json::to_vec(&m)?.len())
            .ok_or_else(|| Error::Capacity("inventory bytes".into()))?;
        if count > MAX_INVENTORY_RESOURCES || bytes > MAX_INVENTORY_BYTES {
            return Err(Error::Capacity("complete recovery inventory".into()));
        }
        result.push(m);
    }
    Ok(result)
}

async fn scan(
    metadata: &dyn RecoveryMetadataInventory,
    catalog: &dyn RecoveryCatalogInventory,
    tenants: &[String],
) -> Result<Vec<TenantInventory>> {
    let mut result = Vec::with_capacity(tenants.len());
    let mut bytes = 0usize;
    let mut count = 0usize;
    for tenant in tenants {
        let mut m = metadata.inventory_metadata(tenant).await?;
        let mut c = catalog
            .inventory_catalog(tenant)
            .await
            .map_err(catalog_error)?;
        if c.tenant != *tenant {
            return Err(corrupt("inventory returned another tenant"));
        }
        normalize_scanned_metadata(&mut m, tenant)?;
        c.resources.sort_by(|a, b| a.record.id.cmp(&b.record.id));
        let t = TenantInventory {
            metadata: m,
            catalog: c,
        };
        validate_tenant_inventory(&t)?;
        count = count
            .checked_add(t.metadata.resources.len())
            .ok_or_else(|| Error::Capacity("inventory resources".into()))?;
        bytes = bytes
            .checked_add(serde_json::to_vec(&t)?.len())
            .ok_or_else(|| Error::Capacity("inventory bytes".into()))?;
        if count > MAX_INVENTORY_RESOURCES || bytes > MAX_INVENTORY_BYTES {
            return Err(Error::Capacity("complete recovery inventory".into()));
        }
        result.push(t);
    }
    Ok(result)
}

fn normalize_tenants(tenants: &[String]) -> Result<Vec<String>> {
    if tenants.is_empty() || tenants.len() > MAX_INVENTORY_TENANTS {
        return Err(Error::Invalid("inventory configuration".into()));
    }
    let mut normalized = tenants.to_vec();
    normalized.sort();
    if normalized.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(Error::Invalid("duplicate inventory tenant".into()));
    }
    for tenant in &normalized {
        crate::query::validate_id(&IndexId {
            tenant: tenant.clone(),
            index: "inventory".into(),
        })?;
    }
    Ok(normalized)
}

/// Enumerate only after excluding every writer/deleter. No boolean can prove that prerequisite.
/// Repeated complete scans detect observed drift; they are not a fleet-wide freeze.
pub async fn plan_offline_inventory(
    metadata: &dyn RecoveryMetadataInventory,
    catalog: &dyn RecoveryCatalogInventory,
    source_lineage: &str,
    source_namespace: &str,
    point_id: &str,
    metadata_dependencies_sha256: &str,
    tenants: &[String],
) -> Result<InventoryPlan> {
    super::point_id(source_lineage)?;
    super::point_id(point_id)?;
    crate::query::validate_id(&IndexId {
        tenant: source_namespace.into(),
        index: "inventory".into(),
    })?;
    if !hex_digest(metadata_dependencies_sha256) {
        return Err(Error::Invalid("inventory configuration".into()));
    }
    let tenants = normalize_tenants(tenants)?;
    tokio::time::timeout(Duration::from_secs(180), async {
        let first = scan(metadata, catalog, &tenants).await?;
        if first != scan(metadata, catalog, &tenants).await? {
            return Err(Error::GenerationConflict);
        }
        for r in first.iter().flat_map(|t| &t.metadata.resources) {
            match metadata.validate_recovery_hold(&r.index, point_id).await {
                Err(Error::NotFound) => {}
                Ok(_) => return Err(Error::IdempotencyConflict),
                Err(error) => return Err(error),
            }
        }
        let plan = InventoryPlan {
            format_version: 1,
            source_lineage: source_lineage.into(),
            source_namespace: source_namespace.into(),
            point_id: point_id.into(),
            metadata_dependencies_sha256: metadata_dependencies_sha256.into(),
            inventory_sha256: inventory_digest(&first)?,
            tenants: first,
        };
        plan.validate()?;
        if serde_json::to_vec(&plan)?.len() > MAX_INVENTORY_BYTES {
            return Err(Error::Capacity("inventory plan bytes".into()));
        }
        Ok(plan)
    })
    .await
    .map_err(|_| Error::Dependency("inventory planning deadline".into()))?
}

/// Completed hold acquisition only. Neither drain evidence nor a verified recovery point.
///
/// ```compile_fail
/// use s3search::recovery::{inventory::UnverifiedCaptureBundle, publication::RecoveryRegistry};
/// async fn publish(registry: &dyn RecoveryRegistry, bundle: &UnverifiedCaptureBundle) {
///     registry.publish(bundle).await.unwrap();
/// }
/// ```
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnverifiedCaptureBundle {
    plan: InventoryPlan,
    captures: Vec<super::RecoveryCapture>,
}
impl UnverifiedCaptureBundle {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_INVENTORY_BYTES {
            return Err(Error::Capacity("capture bundle bytes".into()));
        }
        let bundle: Self =
            serde_json::from_slice(bytes).map_err(|_| corrupt("capture bundle schema"))?;
        validate_capture_bundle(&bundle.plan, &bundle.captures)?;
        Ok(bundle)
    }
    pub fn plan(&self) -> &InventoryPlan {
        &self.plan
    }
    pub fn captures(&self) -> &[super::RecoveryCapture] {
        &self.captures
    }
}
fn validate_capture_bundle(
    plan: &InventoryPlan,
    captures: &[super::RecoveryCapture],
) -> Result<()> {
    plan.validate()?;
    if captures.len() != plan.resource_count() {
        return Err(corrupt("capture inventory coverage"));
    }
    for (resource, capture) in plan
        .tenants
        .iter()
        .flat_map(|t| &t.metadata.resources)
        .zip(captures)
    {
        capture.validate(&resource.index, &plan.point_id)?;
        if capture.hold.released
            || capture.snapshot.current.schema != resource.schema
            || capture.hold.captured_cursor != resource.cursor
            || Some(capture.hold.captured_revision) != resource.revision.checked_add(1)
            || capture.hold.resource_retired != resource.retirement.is_some()
        {
            return Err(corrupt("capture inventory binding"));
        }
    }
    Ok(())
}
/// Check the complete cold inventory and existing capture holds without mutation.
pub async fn verify_capture_inventory(
    metadata: &dyn RecoveryMetadataInventory,
    catalog: &dyn RecoveryCatalogInventory,
    plan: &InventoryPlan,
    captures: &[super::RecoveryCapture],
) -> Result<()> {
    validate_capture_bundle(plan, captures)?;
    tokio::time::timeout(Duration::from_secs(180), async {
        let names: Vec<_> = plan
            .tenants
            .iter()
            .map(|t| t.metadata.tenant.clone())
            .collect();
        check_capture_progress(metadata, catalog, plan, &names).await?;
        for capture in captures {
            let hold = metadata
                .validate_recovery_hold(&capture.hold.index, &plan.point_id)
                .await?;
            if hold != capture.hold {
                return Err(Error::GenerationConflict);
            }
            let durable = metadata
                .inventory_capture(&capture.hold.index, &plan.point_id)
                .await?;
            if serde_json::to_vec(&durable)? != serde_json::to_vec(capture)? {
                return Err(corrupt("restored durable capture contents"));
            }
        }
        Ok(())
    })
    .await
    .map_err(|_| Error::UnknownOutcome)?
}
/// Save the plan first. On cancellation/unknown outcome retry the same saved plan;
/// durable per-resource hold identities are the progress journal. Never auto-release.
pub async fn capture_offline_inventory(
    metadata: &dyn RecoveryMetadataInventory,
    catalog: &dyn RecoveryCatalogInventory,
    plan: &InventoryPlan,
) -> Result<UnverifiedCaptureBundle> {
    plan.validate()?;
    tokio::time::timeout(Duration::from_secs(180), async {
        let names: Vec<_> = plan
            .tenants
            .iter()
            .map(|t| t.metadata.tenant.clone())
            .collect();
        check_capture_progress(metadata, catalog, plan, &names).await?;
        if metadata.supports_lifecycle() {
            for resource in plan.tenants.iter().flat_map(|t| &t.metadata.resources) {
                let view = if resource.retirement.is_some() {
                    metadata.retired_lifecycle_view(&resource.index).await?
                } else {
                    metadata.lifecycle_view(&resource.index).await?
                };
                if !view.pending_tickets.is_empty() {
                    return Err(Error::RecoveryProtected);
                }
            }
        }
        let mut captures = Vec::with_capacity(plan.resource_count());
        let mut bytes = serde_json::to_vec(plan)?.len();
        for resource in plan.tenants.iter().flat_map(|t| &t.metadata.resources) {
            let capture = metadata
                .capture_recovery_hold(&resource.index, &plan.point_id)
                .await?;
            capture.validate(&resource.index, &plan.point_id)?;
            if capture.snapshot.current.schema != resource.schema {
                return Err(corrupt("capture schema does not match inventory"));
            }
            let hold = metadata
                .validate_recovery_hold(&resource.index, &plan.point_id)
                .await?;
            if hold != capture.hold
                || hold.released
                || hold.captured_cursor != resource.cursor
                || Some(hold.captured_revision) != resource.revision.checked_add(1)
                || hold.resource_retired != resource.retirement.is_some()
            {
                return Err(corrupt("capture does not match inventory"));
            }
            bytes = bytes
                .checked_add(serde_json::to_vec(&capture)?.len())
                .ok_or_else(|| Error::Capacity("capture bundle bytes".into()))?;
            if bytes > MAX_INVENTORY_BYTES {
                return Err(Error::Capacity("capture bundle bytes".into()));
            }
            captures.push(capture);
        }
        check_capture_progress(metadata, catalog, plan, &names).await?;
        let bundle = UnverifiedCaptureBundle {
            plan: plan.clone(),
            captures,
        };
        if serde_json::to_vec(&bundle)?.len() > MAX_INVENTORY_BYTES {
            return Err(Error::Capacity("capture bundle bytes".into()));
        }
        Ok(bundle)
    })
    .await
    .map_err(|_| Error::UnknownOutcome)?
}

// Hold capture is itself a lifecycle mutation. Only its exact acknowledged or
// reconciled single revision advance is normalized; other progress rejects.
async fn check_capture_progress(
    metadata: &dyn RecoveryMetadataInventory,
    catalog: &dyn RecoveryCatalogInventory,
    plan: &InventoryPlan,
    names: &[String],
) -> Result<()> {
    let mut observed = scan(metadata, catalog, names).await?;
    for (actual, expected) in observed.iter_mut().zip(&plan.tenants) {
        if actual.metadata.tenant != expected.metadata.tenant
            || actual.metadata.resources.len() != expected.metadata.resources.len()
        {
            return Err(Error::GenerationConflict);
        }
        for (a, e) in actual
            .metadata
            .resources
            .iter_mut()
            .zip(&expected.metadata.resources)
        {
            if a.index != e.index {
                return Err(Error::GenerationConflict);
            }
            match metadata
                .validate_recovery_hold(&a.index, &plan.point_id)
                .await
            {
                Ok(hold) => {
                    if hold.released
                        || hold.index != e.index
                        || hold.point_id != plan.point_id
                        || hold.captured_cursor != e.cursor
                        || hold.resource_retired != e.retirement.is_some()
                        || Some(hold.captured_revision) != e.revision.checked_add(1)
                        || a.revision != metadata.recovery_capture_committed_revision(&hold)?
                    {
                        return Err(Error::GenerationConflict);
                    }
                    a.revision = e.revision;
                }
                Err(Error::NotFound) => {}
                Err(error) => return Err(error),
            }
        }
    }
    if observed != plan.tenants {
        return Err(Error::GenerationConflict);
    }
    Ok(())
}

/// Summary of idempotent recovery hold releases across one recovery point's resources.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RecoveryReleaseSummary {
    pub point_id: String,
    pub resources: usize,
    pub released: usize,
    pub absent: usize,
}

async fn release_resources<'a>(
    metadata: &dyn RecoveryMetadataInventory,
    point_id: &str,
    resources: impl Iterator<Item = &'a ResourceInventory>,
) -> Result<RecoveryReleaseSummary> {
    let mut total = 0usize;
    let mut released = 0usize;
    let mut absent = 0usize;
    for resource in resources {
        total += 1;
        match metadata
            .release_recovery_hold(&resource.index, point_id)
            .await
        {
            Ok(()) => released += 1,
            Err(Error::NotFound) => absent += 1,
            Err(error) => return Err(error),
        }
    }
    Ok(RecoveryReleaseSummary {
        point_id: point_id.into(),
        resources: total,
        released,
        absent,
    })
}

/// Idempotently release every hold created for a planned recovery point.
/// Missing holds are counted as `absent`; other errors abort immediately.
pub async fn release_offline_inventory(
    metadata: &dyn RecoveryMetadataInventory,
    plan: &InventoryPlan,
) -> Result<RecoveryReleaseSummary> {
    plan.validate()?;
    let resources = plan.tenants.iter().flat_map(|t| &t.metadata.resources);
    tokio::time::timeout(
        Duration::from_secs(180),
        release_resources(metadata, &plan.point_id, resources),
    )
    .await
    .map_err(|_| Error::UnknownOutcome)?
}

/// Idempotently release holds for `point_id` across discovered tenant resources
/// when the original `InventoryPlan` file is unavailable.
/// Uses metadata-only resource discovery without scanning catalog/policy snapshots.
pub async fn release_offline_point(
    metadata: &dyn RecoveryMetadataInventory,
    _catalog: &dyn RecoveryCatalogInventory,
    point_id: &str,
    tenants: &[String],
) -> Result<RecoveryReleaseSummary> {
    super::point_id(point_id)?;
    let tenants = normalize_tenants(tenants)?;
    tokio::time::timeout(Duration::from_secs(180), async {
        let discovered = scan_metadata(metadata, &tenants).await?;
        let resources = discovered.iter().flat_map(|t| &t.resources);
        release_resources(metadata, point_id, resources).await
    })
    .await
    .map_err(|_| Error::UnknownOutcome)?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::{Catalog, MemoryCatalog},
        metadata::{Metadata, PublishManifestRequest, RetirementRequest, memory::MemoryMetadata},
        model::{FORMAT_VERSION, IndexSchema, ManifestRef, Metric, ObjectRef},
    };
    use std::sync::Arc;

    const TENANT: &str = "recovery-hardening";
    const PROFILE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn test_schema() -> IndexSchema {
        IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        }
    }

    fn manifest_ref(index: &IndexId, generation: u64) -> ManifestRef {
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation,
            indexed_through: 0,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                    index.tenant,
                    index.index,
                    uuid::Uuid::new_v4()
                ),
                sha256: "b".repeat(64),
                bytes: 1024,
            },
        }
    }

    #[tokio::test]
    async fn capture_offline_inventory_rejects_pending_tickets_before_mutating_prior_resources() {
        let metadata = Arc::new(MemoryMetadata::new());
        let catalog = MemoryCatalog::new(metadata.clone());
        catalog.create_bucket(TENANT, "bucket-a").await.unwrap();
        let mut created = [
            catalog
                .create_index(TENANT, "bucket-a", "idx-1", &test_schema())
                .await
                .unwrap(),
            catalog
                .create_index(TENANT, "bucket-a", "idx-2", &test_schema())
                .await
                .unwrap(),
        ];
        created.sort_by(|a, b| a.id.cmp(&b.id));
        let [first, second] = created;

        let writer = metadata.claim_writer(&second.id, "writer-2").await.unwrap();
        let first_manifest = manifest_ref(&second.id, 1);
        for manifest in [&first_manifest, &manifest_ref(&second.id, 2)] {
            metadata
                .publish_manifest(PublishManifestRequest {
                    id: &second.id,
                    writer: &writer,
                    expected_generation: manifest.generation - 1,
                    manifest,
                })
                .await
                .unwrap();
        }
        let rev = metadata.lifecycle_view(&second.id).await.unwrap().revision;
        metadata
            .retire_manifests(RetirementRequest {
                id: &second.id,
                ticket_id: &uuid::Uuid::new_v4().to_string(),
                expected_revision: rev,
                generations: &[1],
                objects: &[first_manifest.object],
            })
            .await
            .unwrap();

        let lineage = uuid::Uuid::new_v4().to_string();
        let point_id = uuid::Uuid::new_v4().to_string();
        let plan = plan_offline_inventory(
            metadata.as_ref(),
            &catalog,
            &lineage,
            "ns-hardening",
            &point_id,
            PROFILE,
            &[TENANT.into()],
        )
        .await
        .unwrap();
        assert_eq!(plan.resource_count(), 2);

        let result = capture_offline_inventory(metadata.as_ref(), &catalog, &plan).await;
        assert!(matches!(result, Err(Error::RecoveryProtected)));
        assert!(matches!(
            metadata.validate_recovery_hold(&first.id, &point_id).await,
            Err(Error::NotFound)
        ));
        metadata.ensure_deletion_allowed(&first.id).await.unwrap();
    }

    #[tokio::test]
    async fn release_offline_inventory_and_point_are_idempotent_across_active_and_absent_holds() {
        let metadata = Arc::new(MemoryMetadata::new());
        let catalog = MemoryCatalog::new(metadata.clone());
        catalog.create_bucket(TENANT, "bucket-a").await.unwrap();
        let first = catalog
            .create_index(TENANT, "bucket-a", "idx-1", &test_schema())
            .await
            .unwrap();
        let second = catalog
            .create_index(TENANT, "bucket-a", "idx-2", &test_schema())
            .await
            .unwrap();

        let lineage = uuid::Uuid::new_v4().to_string();
        let point_id = uuid::Uuid::new_v4().to_string();
        let plan = plan_offline_inventory(
            metadata.as_ref(),
            &catalog,
            &lineage,
            "ns-hardening",
            &point_id,
            PROFILE,
            &[TENANT.into()],
        )
        .await
        .unwrap();

        // Capture a hold on only the first resource, leaving the second absent.
        metadata
            .capture_recovery_hold(&first.id, &point_id)
            .await
            .unwrap();

        let partial = release_offline_inventory(metadata.as_ref(), &plan)
            .await
            .unwrap();
        assert_eq!(
            partial,
            RecoveryReleaseSummary {
                point_id: point_id.clone(),
                resources: 2,
                released: 1,
                absent: 1,
            }
        );

        // Retrying the release via plan or point_id + tenant scan stays idempotent.
        let retry_plan = release_offline_inventory(metadata.as_ref(), &plan)
            .await
            .unwrap();
        assert_eq!(retry_plan, partial);

        let retry_point =
            release_offline_point(metadata.as_ref(), &catalog, &point_id, &[TENANT.into()])
                .await
                .unwrap();
        assert_eq!(retry_point, partial);

        // Capture both, release via point_id without a plan file, and confirm deletion is unblocked.
        let second_point = uuid::Uuid::new_v4().to_string();
        metadata
            .capture_recovery_hold(&first.id, &second_point)
            .await
            .unwrap();
        metadata
            .capture_recovery_hold(&second.id, &second_point)
            .await
            .unwrap();

        let full =
            release_offline_point(metadata.as_ref(), &catalog, &second_point, &[TENANT.into()])
                .await
                .unwrap();
        assert_eq!(
            full,
            RecoveryReleaseSummary {
                point_id: second_point.clone(),
                resources: 2,
                released: 2,
                absent: 0,
            }
        );
        metadata.ensure_deletion_allowed(&first.id).await.unwrap();
        metadata.ensure_deletion_allowed(&second.id).await.unwrap();

        // Releasing a never-captured point reports all resources as absent.
        let unused_point = uuid::Uuid::new_v4().to_string();
        let none =
            release_offline_point(metadata.as_ref(), &catalog, &unused_point, &[TENANT.into()])
                .await
                .unwrap();
        assert_eq!(
            none,
            RecoveryReleaseSummary {
                point_id: unused_point,
                resources: 2,
                released: 0,
                absent: 2,
            }
        );
    }

    #[tokio::test]
    async fn release_offline_point_releases_holds_without_invoking_catalog_inventory() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct FailCatalogInventory {
            calls: AtomicUsize,
        }

        #[async_trait]
        impl Catalog for FailCatalogInventory {
            async fn create_bucket(
                &self,
                _: &str,
                _: &str,
            ) -> CatalogResult<crate::catalog::BucketRecord> {
                unreachable!("create_bucket must not run")
            }
            async fn get_bucket(
                &self,
                _: &str,
                _: &str,
            ) -> CatalogResult<crate::catalog::BucketRecord> {
                unreachable!("get_bucket must not run")
            }
            async fn list_buckets(
                &self,
                _: &str,
                _: crate::catalog::ListRequest<'_>,
            ) -> CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>> {
                unreachable!("list_buckets must not run")
            }
            async fn create_index(
                &self,
                _: &str,
                _: &str,
                _: &str,
                _: &IndexSchema,
            ) -> CatalogResult<IndexRecord> {
                unreachable!("create_index must not run")
            }
            async fn get_index(&self, _: &str, _: &str, _: &str) -> CatalogResult<IndexRecord> {
                unreachable!("get_index must not run")
            }
            async fn list_indexes(
                &self,
                _: &str,
                _: &str,
                _: crate::catalog::ListRequest<'_>,
            ) -> CatalogResult<crate::catalog::Page<IndexRecord>> {
                unreachable!("list_indexes must not run")
            }
        }

        #[async_trait]
        impl RecoveryCatalogInventory for FailCatalogInventory {
            async fn inventory_catalog(&self, _: &str) -> CatalogResult<CatalogInventory> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Err(crate::catalog::CatalogError::Unsupported)
            }
            async fn inventory_catalog_sha256(&self, _: &str) -> CatalogResult<String> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Err(crate::catalog::CatalogError::Unsupported)
            }
        }

        let metadata = Arc::new(MemoryMetadata::new());
        let catalog = MemoryCatalog::new(metadata.clone());
        catalog.create_bucket(TENANT, "bucket-a").await.unwrap();
        let sharded = catalog
            .create_sharded_index(TENANT, "bucket-a", "idx-4", &test_schema(), Vec::new(), 4)
            .await
            .unwrap();
        let point_id = uuid::Uuid::new_v4().to_string();
        for shard in sharded.effective_shards() {
            metadata
                .capture_recovery_hold(shard, &point_id)
                .await
                .unwrap();
        }

        let failing_catalog = FailCatalogInventory {
            calls: AtomicUsize::new(0),
        };
        let summary = release_offline_point(
            metadata.as_ref(),
            &failing_catalog,
            &point_id,
            &[TENANT.into()],
        )
        .await
        .unwrap();
        assert_eq!(failing_catalog.calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            summary,
            RecoveryReleaseSummary {
                point_id,
                resources: 4,
                released: 4,
                absent: 0,
            }
        );
        for shard in sharded.effective_shards() {
            metadata.ensure_deletion_allowed(shard).await.unwrap();
        }
    }
}
