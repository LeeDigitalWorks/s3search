//! Durable accounting units. Physical bytes are conservative reservations, not provider usage.
use crate::{
    Error, Result,
    model::{Document, Mutation},
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuotaLimits {
    pub max_indexes: u64,
    pub max_live_records: u64,
    pub max_logical_bytes: u64,
    pub max_reserved_physical_bytes: u64,
    pub max_index_records: u64,
    pub max_index_logical_bytes: u64,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuotaUsage {
    pub indexes: u64,
    pub live_records: u64,
    pub logical_bytes: u64,
    pub reserved_physical_bytes: u64,
    pub maintenance_reserved_physical_bytes: u64,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexUsage {
    pub initialized_cursor: u64,
    pub live_records: u64,
    pub logical_bytes: u64,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordChange {
    pub key: String,
    pub bytes: Option<u64>,
}

pub fn document_bytes(document: &Document) -> Result<u64> {
    Ok(s3v_ingest::document_bytes(document)?)
}
pub fn mutation_changes(mutations: &[Mutation]) -> Result<Vec<RecordChange>> {
    Ok(s3v_ingest::mutation_changes(mutations)?
        .into_iter()
        .map(|change| RecordChange {
            key: change.key,
            bytes: change.bytes,
        })
        .collect())
}
pub(crate) fn checked_add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| Error::Corrupt("quota counter overflow".into()))
}
pub(crate) fn checked_sub(a: u64, b: u64) -> Result<u64> {
    a.checked_sub(b)
        .ok_or_else(|| Error::Corrupt("quota counter underflow".into()))
}

pub const MAINTENANCE_PHYSICAL_HEADROOM: u64 = 64 * 1024 * 1024;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UploadClass {
    Write,
    Maintenance,
}
impl From<s3v_ingest::UploadClass> for UploadClass {
    fn from(class: s3v_ingest::UploadClass) -> Self {
        match class {
            s3v_ingest::UploadClass::Write => Self::Write,
            s3v_ingest::UploadClass::Maintenance => Self::Maintenance,
        }
    }
}
impl UploadClass {
    pub(crate) fn budget(self) -> crate::policy::BudgetClass {
        match self {
            Self::Write => crate::policy::BudgetClass::Write,
            Self::Maintenance => crate::policy::BudgetClass::Maintenance,
        }
    }
}
impl RecordChange {
    pub(crate) fn validate(&self) -> Result<()> {
        crate::query::validate_key(&self.key)?;
        if self
            .bytes
            .is_some_and(|bytes| bytes == 0 || bytes > crate::model::MAX_BATCH_BYTES as u64)
        {
            return Err(Error::Invalid("invalid logical record size".into()));
        }
        Ok(())
    }
}
pub(crate) fn class(changes: &[RecordChange]) -> UploadClass {
    s3v_ingest::class_bytes(changes.iter().map(|change| change.bytes)).into()
}
pub(crate) fn limit(old: u64, next: u64, max: u64, category: &'static str) -> Result<()> {
    if next > max && next > old {
        return Err(Error::QuotaExceeded(category));
    }
    Ok(())
}
pub(crate) fn apply_changes(
    changes: &[RecordChange],
    records: &mut std::collections::BTreeMap<String, u64>,
    index: &mut IndexUsage,
    tenant: &mut QuotaUsage,
    limits: &QuotaLimits,
) -> Result<()> {
    if changes.is_empty() || changes.len() > crate::model::MAX_MUTATIONS {
        return Err(Error::Invalid("invalid quota change count".into()));
    }
    let old_index = index.clone();
    let old_tenant = tenant.clone();
    for change in changes {
        change.validate()?;
        if let Some(old) = records.remove(&change.key) {
            index.live_records = checked_sub(index.live_records, 1)?;
            tenant.live_records = checked_sub(tenant.live_records, 1)?;
            index.logical_bytes = checked_sub(index.logical_bytes, old)?;
            tenant.logical_bytes = checked_sub(tenant.logical_bytes, old)?;
        }
        if let Some(bytes) = change.bytes {
            records.insert(change.key.clone(), bytes);
            index.live_records = checked_add(index.live_records, 1)?;
            tenant.live_records = checked_add(tenant.live_records, 1)?;
            index.logical_bytes = checked_add(index.logical_bytes, bytes)?;
            tenant.logical_bytes = checked_add(tenant.logical_bytes, bytes)?;
        }
    }
    limit(
        old_index.live_records,
        index.live_records,
        limits.max_index_records,
        "index_records",
    )?;
    limit(
        old_index.logical_bytes,
        index.logical_bytes,
        limits.max_index_logical_bytes,
        "index_logical_bytes",
    )?;
    limit(
        old_tenant.live_records,
        tenant.live_records,
        limits.max_live_records,
        "tenant_records",
    )?;
    limit(
        old_tenant.logical_bytes,
        tenant.logical_bytes,
        limits.max_logical_bytes,
        "tenant_logical_bytes",
    )?;
    Ok(())
}

/// Each immutable object's exact envelope intent is charged before provider I/O.
/// Cancellation/unknown PUT never releases this conservative reservation.
pub struct ReservedBlobStore {
    inner: std::sync::Arc<dyn crate::storage::BlobStore>,
    metadata: std::sync::Arc<dyn crate::metadata::Metadata>,
    id: crate::model::IndexId,
    class: UploadClass,
    pub(crate) checkpoint_outputs: Option<crate::read_trace::checkpoint_output::Accounting>,
    uploaded_bytes: std::sync::atomic::AtomicU64,
    uploaded_objects: std::sync::atomic::AtomicU64,
    maintenance_io: Option<std::sync::Arc<crate::maintenance_io::MaintenanceIoLimiter>>,
}
impl ReservedBlobStore {
    pub fn new(
        inner: std::sync::Arc<dyn crate::storage::BlobStore>,
        metadata: std::sync::Arc<dyn crate::metadata::Metadata>,
        id: crate::model::IndexId,
        class: UploadClass,
    ) -> Self {
        Self {
            inner,
            metadata,
            id,
            class,
            checkpoint_outputs: None,
            uploaded_bytes: std::sync::atomic::AtomicU64::new(0),
            uploaded_objects: std::sync::atomic::AtomicU64::new(0),
            maintenance_io: None,
        }
    }

    /// Attaches the background maintenance I/O limiter only for `UploadClass::Maintenance`.
    /// Foreground `UploadClass::Write` paths are never maintenance-throttled.
    pub(crate) fn with_maintenance_io_limiter(
        mut self,
        limiter: std::sync::Arc<crate::maintenance_io::MaintenanceIoLimiter>,
    ) -> Self {
        if self.class == UploadClass::Maintenance {
            self.maintenance_io = Some(limiter);
        }
        self
    }

    pub(crate) fn uploaded_bytes(&self) -> u64 {
        self.uploaded_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn uploaded_objects(&self) -> u64 {
        self.uploaded_objects
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) async fn prepare_upload(
        &self,
        key: &str,
        bytes: bytes::Bytes,
    ) -> Result<crate::storage::PreparedBlob> {
        self.inner.prepare_put(key, bytes).await
    }

    pub(crate) async fn reserve_prepared(&self, intent: &crate::model::ObjectRef) -> Result<()> {
        crate::storage::deletion_path(&self.id, intent)?;
        self.metadata
            .reserve_upload(&self.id, intent, self.class)
            .await
    }

    pub(crate) async fn publish_prepared(
        &self,
        prepared: crate::storage::PreparedBlob,
        intent: &crate::model::ObjectRef,
    ) -> Result<crate::model::ObjectRef> {
        let actual = self.inner.put_prepared(prepared).await?;
        if actual != *intent {
            return Err(Error::Corrupt(
                "upload disagrees with reserved envelope identity".into(),
            ));
        }
        Ok(actual)
    }

    pub(crate) async fn publish_prepared_with_range_descriptor(
        &self,
        prepared: crate::storage::PreparedBlob,
        intent: &crate::model::ObjectRef,
    ) -> Result<crate::storage::UploadedObject> {
        let uploaded = self
            .inner
            .put_prepared_with_range_descriptor(prepared)
            .await?;
        if uploaded.reference != *intent {
            return Err(Error::Corrupt(
                "upload disagrees with reserved envelope identity".into(),
            ));
        }
        Ok(uploaded)
    }

    async fn put_reserved(
        &self,
        key: &str,
        bytes: bytes::Bytes,
        with_descriptor: bool,
    ) -> Result<crate::storage::UploadedObject> {
        let mut trace = self
            .checkpoint_outputs
            .as_ref()
            .map(|accounting| accounting.begin(key, bytes.len()));
        let prepared = self.prepare_upload(key, bytes).await?;
        let intent = prepared.reference().clone();
        if let Some(trace) = &mut trace {
            trace.prepared(intent.bytes);
        }
        let reservation = self.reserve_prepared(&intent);
        #[cfg(test)]
        let reservation = crate::read_trace::posting_uploads::reservation(reservation);
        reservation.await?;
        if let Some(limiter) = &self.maintenance_io {
            limiter
                .acquire(
                    crate::maintenance_io::MaintenanceIoKind::Upload,
                    1,
                    intent.bytes,
                )
                .await;
        }
        if let Some(trace) = &mut trace {
            trace.transferring();
        }
        let uploaded = if with_descriptor {
            self.publish_prepared_with_range_descriptor(prepared, &intent)
                .await?
        } else {
            let reference = self.publish_prepared(prepared, &intent).await?;
            crate::storage::UploadedObject {
                reference,
                range_descriptor: None,
            }
        };
        self.uploaded_bytes.fetch_add(
            uploaded.reference.bytes,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.uploaded_objects
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(trace) = &mut trace {
            trace.confirmed();
        }
        Ok(uploaded)
    }
}
#[async_trait::async_trait]
impl crate::storage::BlobStore for ReservedBlobStore {
    async fn put(&self, key: &str, bytes: bytes::Bytes) -> Result<crate::model::ObjectRef> {
        Ok(self.put_reserved(key, bytes, false).await?.reference)
    }
    async fn put_with_range_descriptor(
        &self,
        key: &str,
        bytes: bytes::Bytes,
    ) -> Result<crate::storage::UploadedObject> {
        self.put_reserved(key, bytes, true).await
    }
    async fn get(&self, reference: &crate::model::ObjectRef) -> Result<bytes::Bytes> {
        if let Some(limiter) = &self.maintenance_io {
            limiter
                .acquire(crate::maintenance_io::MaintenanceIoKind::Read, 1, 0)
                .await;
        }
        self.inner.get(reference).await
    }
    async fn get_plaintext_ranges(
        &self,
        reference: &crate::model::ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<bytes::Bytes>> {
        if let Some(limiter) = &self.maintenance_io {
            limiter
                .acquire(crate::maintenance_io::MaintenanceIoKind::Read, 1, 0)
                .await;
        }
        self.inner.get_plaintext_ranges(reference, ranges).await
    }
    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: crate::storage::PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<bytes::Bytes>> {
        if let Some(limiter) = &self.maintenance_io {
            limiter
                .acquire(crate::maintenance_io::MaintenanceIoKind::Read, 1, 0)
                .await;
        }
        self.inner
            .get_plaintext_ranges_with_descriptor(target, ranges)
            .await
    }
    fn max_concurrent_range_batches(&self) -> usize {
        self.inner.max_concurrent_range_batches()
    }
    async fn delete(
        &self,
        id: &crate::model::IndexId,
        reference: &crate::model::ObjectRef,
    ) -> Result<()> {
        if let Some(limiter) = &self.maintenance_io {
            limiter
                .acquire(crate::maintenance_io::MaintenanceIoKind::Delete, 1, 0)
                .await;
        }
        self.inner.delete(id, reference).await
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct UploadReservation {
    pub index: crate::model::IndexId,
    pub object: crate::model::ObjectRef,
    pub class: UploadClass,
    pub released: bool,
}
pub(crate) fn validate_existing_upload(
    prior: &UploadReservation,
    id: &crate::model::IndexId,
    object: &crate::model::ObjectRef,
    class: UploadClass,
) -> Result<()> {
    if prior.index != *id || prior.object != *object || prior.class != class || prior.released {
        return Err(Error::Corrupt("upload reservation identity".into()));
    }
    Ok(())
}
pub(crate) fn reserve_bytes(
    usage: &mut QuotaUsage,
    bytes: u64,
    class: UploadClass,
    limits: &QuotaLimits,
) -> Result<()> {
    let main = checked_sub(
        usage.reserved_physical_bytes,
        usage.maintenance_reserved_physical_bytes,
    )?;
    match class {
        UploadClass::Write => limit(
            main,
            checked_add(main, bytes)?,
            limits.max_reserved_physical_bytes,
            "physical_bytes",
        )?,
        UploadClass::Maintenance => limit(
            usage.maintenance_reserved_physical_bytes,
            checked_add(usage.maintenance_reserved_physical_bytes, bytes)?,
            MAINTENANCE_PHYSICAL_HEADROOM,
            "maintenance_physical_bytes",
        )?,
    }
    usage.reserved_physical_bytes = checked_add(usage.reserved_physical_bytes, bytes)?;
    if class == UploadClass::Maintenance {
        usage.maintenance_reserved_physical_bytes =
            checked_add(usage.maintenance_reserved_physical_bytes, bytes)?;
    }
    Ok(())
}
pub(crate) fn release_bytes(usage: &mut QuotaUsage, reservation: &UploadReservation) -> Result<()> {
    usage.reserved_physical_bytes =
        checked_sub(usage.reserved_physical_bytes, reservation.object.bytes)?;
    if reservation.class == UploadClass::Maintenance {
        usage.maintenance_reserved_physical_bytes = checked_sub(
            usage.maintenance_reserved_physical_bytes,
            reservation.object.bytes,
        )?;
    }
    Ok(())
}
pub(crate) fn policy_error(error: crate::policy::PolicyError) -> Error {
    match error {
        crate::policy::PolicyError::NotFound
        | crate::policy::PolicyError::Blocked
        | crate::policy::PolicyError::Unauthorized => Error::PolicyDenied,
        crate::policy::PolicyError::UnknownOutcome => Error::UnknownOutcome,
        crate::policy::PolicyError::Corrupt => Error::Corrupt("quota policy corrupt".into()),
        _ => Error::Dependency("quota policy unavailable".into()),
    }
}
pub(crate) fn require_policy(
    policy: &crate::policy::EffectivePolicy,
    class: UploadClass,
) -> Result<()> {
    if !policy.permits(class.budget()) {
        return Err(Error::PolicyDenied);
    }
    Ok(())
}

pub(crate) mod memory;

/// Validate complete quota/account identities against their authoritative counters.
/// Closed record rows are historical in FDB; only active accounts contribute live sums.
pub(crate) fn validate_inventory(
    tenant: &str,
    inventory: &crate::recovery::inventory::QuotaInventory,
    records: &std::collections::BTreeMap<crate::model::IndexId, (u64, u64)>,
) -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut accounts = BTreeMap::new();
    let mut expected = QuotaUsage::default();
    for account in &inventory.indexes {
        crate::query::validate_id(&account.index)
            .map_err(|_| Error::Corrupt("quota inventory index identity".into()))?;
        if account.index.tenant != tenant || accounts.insert(&account.index, account).is_some() {
            return Err(Error::Corrupt(
                "quota inventory duplicate/scoped index".into(),
            ));
        }
        let &(count, bytes) = records.get(&account.index).unwrap_or(&(0, 0));
        if account.closed {
            if account.usage.live_records != 0 || account.usage.logical_bytes != 0 {
                return Err(Error::Corrupt(
                    "closed quota account retains live usage".into(),
                ));
            }
        } else {
            if account.usage.live_records != count || account.usage.logical_bytes != bytes {
                return Err(Error::Corrupt("quota inventory record totals".into()));
            }
            expected.indexes = checked_add(expected.indexes, 1)?;
            expected.live_records = checked_add(expected.live_records, count)?;
            expected.logical_bytes = checked_add(expected.logical_bytes, bytes)?;
        }
    }
    if records.keys().any(|id| !accounts.contains_key(id)) {
        return Err(Error::Corrupt("quota records lack account".into()));
    }
    let mut keys = BTreeSet::new();
    for upload in &inventory.uploads {
        if upload.index.tenant != tenant
            || !accounts.contains_key(&upload.index)
            || !keys.insert(&upload.object.key)
        {
            return Err(Error::Corrupt("quota upload inventory identity".into()));
        }
        crate::storage::deletion_path(&upload.index, &upload.object)
            .map_err(|_| Error::Corrupt("quota upload inventory object".into()))?;
        if !upload.released {
            expected.reserved_physical_bytes =
                checked_add(expected.reserved_physical_bytes, upload.object.bytes)?;
            if upload.class == UploadClass::Maintenance {
                expected.maintenance_reserved_physical_bytes = checked_add(
                    expected.maintenance_reserved_physical_bytes,
                    upload.object.bytes,
                )?;
            }
        }
    }
    if inventory.usage != expected {
        return Err(Error::Corrupt("quota inventory tenant totals".into()));
    }
    Ok(())
}
