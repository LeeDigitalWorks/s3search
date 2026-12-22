use crate::{Error, Result, model::*};
use async_trait::async_trait;
use s3v_proto::SlotClosureObservation;
use std::collections::HashMap;
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

type FreshnessFenceInner = HashMap<(String, String, String), Weak<tokio::sync::RwLock<()>>>;

/// Weak-referenced per-logical-index async RwLock map synchronizing writers (read lock)
/// with `publish_freshness_authority` (write lock) at the metadata runtime boundary.
#[derive(Default)]
pub(crate) struct FreshnessWriteFenceMap {
    fences: StdMutex<FreshnessFenceInner>,
}

impl FreshnessWriteFenceMap {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn get_or_insert(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> Arc<tokio::sync::RwLock<()>> {
        let mut guard = self.fences.lock().unwrap_or_else(|e| e.into_inner());
        let key = (tenant.to_owned(), bucket.to_owned(), name.to_owned());
        if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
            return existing;
        }
        if guard.len() > 128 {
            guard.retain(|_, weak| weak.strong_count() > 0);
        }
        let lock = Arc::new(tokio::sync::RwLock::new(()));
        guard.insert(key, Arc::downgrade(&lock));
        lock
    }
}

pub use s3v_commit::{
    CommitRequest, OpenWorkerAction, PublishManifestRequest, RetirementRequest,
    SeedBulkManifestRequest,
};

impl From<s3v_commit::CommitError> for Error {
    fn from(error: s3v_commit::CommitError) -> Self {
        use s3v_commit::CommitError as E;
        match error {
            E::Invalid(message) => Self::Invalid(message),
            E::NotFound => Self::NotFound,
            E::AlreadyExists => Self::AlreadyExists,
            E::Unauthorized => Self::Unauthorized,
            E::Fenced => Self::Fenced,
            E::GenerationConflict => Self::GenerationConflict,
            E::LeaseExpired => Self::LeaseExpired,
            E::RecoveryProtected => Self::RecoveryProtected,
            E::QuotaExceeded(category) => Self::QuotaExceeded(category),
            E::Capacity(message) => Self::Capacity(message),
            E::Corrupt(message) => Self::Corrupt(message),
            E::Dependency(message) => Self::Dependency(message),
            E::IdempotencyConflict => Self::IdempotencyConflict,
            E::UnknownOutcome => Self::UnknownOutcome,
            E::Inspection(source) => match source.downcast::<Self>() {
                Ok(error) => *error,
                Err(_) => Self::Dependency("closed retirement inspection failed".into()),
            },
            E::Json(error) => Self::Json(error),
            E::Object(error) => error.into(),
        }
    }
}

pub(crate) const WAL_BATCH_CAPACITY: &str = "committed WAL batch limit";
pub(crate) const WAL_BYTE_CAPACITY: &str = "committed WAL byte limit";

/// Project the incoming private plan as observation data for the memory adapter.
/// Native object coordination instead requires its explicitly attached BlobStore
/// inspector. Core compares this projection with the current locked candidate.
pub(super) struct RootClosedRetirementPlan<'proof, 'index> {
    closure: &'proof crate::resource_lifecycle::VerifiedClosedRetirement<'index>,
    ticket_id: &'proof str,
}

impl<'proof, 'index> RootClosedRetirementPlan<'proof, 'index> {
    pub(super) fn new(
        closure: &'proof crate::resource_lifecycle::VerifiedClosedRetirement<'index>,
        ticket_id: &'proof str,
    ) -> Self {
        Self { closure, ticket_id }
    }
}

#[async_trait]
impl s3v_commit::ClosedRetirementInspector for RootClosedRetirementPlan<'_, '_> {
    async fn inspect_closed_candidate(
        &self,
        _id: &IndexId,
        candidate: &LifecycleView,
        ticket_id: &str,
    ) -> s3v_commit::Result<s3v_commit::ClosedRetirementObservation> {
        let request = self.closure.request(self.ticket_id);
        if ticket_id != self.ticket_id || candidate.revision != request.expected_revision {
            return Err(s3v_commit::CommitError::GenerationConflict);
        }
        Ok((
            request.id.clone(),
            request.expected_revision,
            request.generations.to_vec(),
            request.objects.to_vec(),
        ))
    }
}

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> Result<u64>;
}
pub struct SystemClock;
pub(crate) async fn await_reclaim_deadline(clock: &dyn Clock, deadline: u64) -> Result<u64> {
    if deadline == 0 {
        return Ok(0);
    }
    let now = clock.now_ms()?;
    if now >= deadline {
        return Ok(deadline);
    }
    tokio::time::sleep(std::time::Duration::from_millis(deadline - now)).await;
    if clock.now_ms()? >= deadline {
        Ok(deadline)
    } else {
        Err(Error::GenerationConflict)
    }
}
impl Clock for SystemClock {
    fn now_ms(&self) -> Result<u64> {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
            .ok_or_else(|| Error::Dependency("coordinator clock unavailable".into()))
    }
}

pub mod memory;
pub mod object;

/// Only compact coordination data enters these calls. No object I/O in retries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotCommitAccounting {
    /// The adapter has no durable quota ledger on either commit path.
    NotRequired,
    /// The adapter commits quota changes and sealed membership atomically.
    DurablyAccounted,
    /// Retain the UUID-WAL upload/reservation and commit_accounted path.
    Unavailable,
}

#[async_trait]
pub trait Metadata: Send + Sync {
    /// The adapter durably owns hold reconciliation and its release history.
    /// This does not certify a copied restore, provider retention, or deletion
    /// authority. Every physical deletion must still pass its live Root checks.
    fn supports_recovery(&self) -> bool {
        false
    }
    /// Read an existing authenticated capture without creating holds or advancing state.
    async fn read_recovery_capture(
        &self,
        _id: &IndexId,
        _point: &str,
    ) -> Result<crate::recovery::RecoveryCapture> {
        Err(Error::Invalid(
            "metadata adapter does not support read-only recovery capture".into(),
        ))
    }
    async fn capture_recovery_hold(
        &self,
        _id: &IndexId,
        _point_id: &str,
    ) -> Result<crate::recovery::RecoveryCapture> {
        unsupported()
    }
    async fn release_recovery_hold(&self, _id: &IndexId, _point_id: &str) -> Result<()> {
        unsupported()
    }
    async fn validate_recovery_hold(
        &self,
        _id: &IndexId,
        _point_id: &str,
    ) -> Result<crate::recovery::RecoveryHold> {
        unsupported()
    }
    async fn ensure_deletion_allowed(&self, _id: &IndexId) -> Result<()> {
        unsupported()
    }

    /// Inspect an existing unreleased exact reservation without admitting a
    /// new upload, changing quota, consulting current policy, or provider I/O.
    async fn validate_upload_reservation(
        &self,
        _id: &IndexId,
        _object: &ObjectRef,
        _class: crate::quota::UploadClass,
    ) -> Result<()> {
        unsupported()
    }
    async fn reserve_upload(
        &self,
        _id: &IndexId,
        _object: &ObjectRef,
        _class: crate::quota::UploadClass,
    ) -> Result<()> {
        Ok(())
    }
    async fn preflight_write_quota(
        &self,
        _id: &IndexId,
        _changes: &[crate::quota::RecordChange],
    ) -> Result<()> {
        Ok(())
    }
    async fn commit_accounted(
        &self,
        request: CommitRequest<'_>,
        _changes: &[crate::quota::RecordChange],
    ) -> Result<CommitToken> {
        self.commit(request).await
    }
    async fn quota_usage(&self, _tenant: &str) -> Result<crate::quota::QuotaUsage> {
        unsupported()
    }

    async fn retire_resource(&self, _id: &IndexId) -> Result<ResourceRetirement> {
        unsupported()
    }
    async fn resource_retirement(&self, _id: &IndexId) -> Result<Option<ResourceRetirement>> {
        Ok(None)
    }
    async fn open_worker_action(&self, id: &IndexId) -> Result<OpenWorkerAction> {
        Ok(if self.resource_retirement(id).await?.is_some() {
            OpenWorkerAction::SkipClosed
        } else {
            OpenWorkerAction::ReapThenRun
        })
    }
    async fn retired_lifecycle_view(&self, _id: &IndexId) -> Result<LifecycleView> {
        unsupported()
    }
    async fn retire_closed_wal(
        &self,
        _id: &IndexId,
        _ticket_id: &str,
        _expected_revision: u64,
    ) -> Result<RetirementTicket> {
        unsupported()
    }
    async fn retire_closed_manifests(
        &self,
        _request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        unsupported()
    }
    async fn retire_verified_closed_manifest(
        &self,
        closure: &crate::resource_lifecycle::VerifiedClosedRetirement<'_>,
        ticket_id: &str,
    ) -> Result<RetirementTicket> {
        self.retire_closed_manifests(closure.request(ticket_id))
            .await
    }

    async fn reap_expired_readers(&self, _id: &IndexId) -> Result<usize> {
        unsupported()
    }
    async fn advance_retirement_ticket(
        &self,
        _id: &IndexId,
        _ticket_id: &str,
        _expected_next: usize,
    ) -> Result<()> {
        unsupported()
    }
    async fn advance_retirement_ticket_to(
        &self,
        _id: &IndexId,
        _ticket_id: &str,
        _expected_next: usize,
        _next_object: usize,
    ) -> Result<()> {
        unsupported()
    }
    async fn job(&self, _id: &IndexId, _job_id: &str) -> Result<JobRecord> {
        unsupported()
    }
    async fn compact_index(
        &self,
        _id: &IndexId,
        _ticket_id: &str,
        _expected_revision: u64,
    ) -> Result<RetirementTicket> {
        unsupported()
    }
    /// Claim work discovered at this revision. A busy or superseded job yields None.
    async fn compact_scheduled(
        &self,
        _id: &IndexId,
        _expected_revision: u64,
    ) -> Result<Option<RetirementTicket>> {
        unsupported()
    }

    /// Select the compaction floor within the metadata transaction when supported.
    async fn compact_current(&self, id: &IndexId, ticket_id: &str) -> Result<RetirementTicket> {
        let view = self.lifecycle_view(id).await?;
        self.compact_index(id, ticket_id, view.revision).await
    }
    async fn retire_manifests(&self, _request: RetirementRequest<'_>) -> Result<RetirementTicket> {
        unsupported()
    }
    /// Like retire_manifests, with a revision-checked ticket reservation for covered WAL.
    async fn retire_manifests_with_wal_priority(
        &self,
        _request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        unsupported()
    }
    async fn retirement_ticket(&self, _id: &IndexId, _ticket_id: &str) -> Result<RetirementTicket> {
        unsupported()
    }
    /// Wait until the ticket's persisted absolute grace deadline. The returned
    /// timestamp can be cached for this drain attempt, not renewed per object.
    async fn await_retirement_grace(&self, _id: &IndexId, _ticket_id: &str) -> Result<u64> {
        unsupported()
    }
    /// Initialize/read the ticket's persisted grace deadline without waiting,
    /// returning remaining milliseconds relative to the metadata clock (`0` = ready).
    async fn retirement_grace_remaining_ms(
        &self,
        _id: &IndexId,
        _ticket_id: &str,
    ) -> Result<Option<u64>> {
        Ok(None)
    }
    async fn complete_retirement_ticket(&self, _id: &IndexId, _ticket_id: &str) -> Result<()> {
        unsupported()
    }
    fn supports_lifecycle(&self) -> bool {
        false
    }
    async fn enqueue_job(&self, _id: &IndexId, _job_id: &str) -> Result<JobRecord> {
        unsupported()
    }
    async fn enqueue_scheduled_job(
        &self,
        _id: &IndexId,
        _job_id: &str,
        _expected_generation: u64,
    ) -> Result<JobRecord> {
        unsupported()
    }
    async fn claim_job(
        &self,
        _id: &IndexId,
        _job_id: &str,
        _owner: &str,
        _ttl: Duration,
    ) -> Result<ClaimedJob> {
        unsupported()
    }
    async fn publish_job_manifest(
        &self,
        _token: &JobToken,
        _manifest: &ManifestRef,
    ) -> Result<ManifestRef> {
        unsupported()
    }
    async fn fail_job(&self, _token: &JobToken, _failure: JobFailure) -> Result<JobRecord> {
        unsupported()
    }
    async fn acquire_pin(
        &self,
        _id: &IndexId,
        _pin_id: &str,
        _kind: PinKind,
        _ttl: Duration,
    ) -> Result<SnapshotPin> {
        unsupported()
    }
    async fn renew_pin(&self, _token: &PinToken, _ttl: Duration) -> Result<PinToken> {
        unsupported()
    }
    async fn validate_pin(&self, _token: &PinToken) -> Result<()> {
        unsupported()
    }
    async fn release_pin(&self, _token: &PinToken) -> Result<()> {
        unsupported()
    }
    /// Maintenance-only observation, optionally starting grace for selected tickets.
    async fn compaction_planning_view(&self, id: &IndexId) -> Result<LifecycleView> {
        self.lifecycle_view(id).await
    }
    async fn lifecycle_view(&self, _id: &IndexId) -> Result<LifecycleView> {
        unsupported()
    }
    /// Observe one authenticated slot Root without creating pins, jobs, tickets,
    /// receipts, or any other write. This is evidence for a later dry-run planner,
    /// not a retirement lease or permission to delete its referenced objects.
    async fn slot_closure(&self, _id: &IndexId) -> Result<SlotClosureObservation> {
        unsupported()
    }
    fn freshness_write_fence(
        &self,
        _tenant: &str,
        _bucket: &str,
        _name: &str,
    ) -> Option<Arc<tokio::sync::RwLock<()>>> {
        None
    }
    async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()>;
    async fn schema(&self, id: &IndexId) -> Result<IndexSchema>;
    async fn publication_writer_schema(
        &self,
        _id: &IndexId,
        _owner: &str,
        _predecessor: Option<&WriterToken>,
    ) -> Result<Option<(WriterToken, IndexSchema)>> {
        Ok(None)
    }
    async fn assigned_api_writer(
        &self,
        _id: &IndexId,
        _expected: &WriterToken,
        _successor: &str,
    ) -> Result<WriterToken> {
        unsupported()
    }

    async fn ensure_api_writer(&self, _id: &IndexId, _owner: &str) -> Result<WriterToken> {
        unsupported()
    }
    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken>;
    async fn claim_writer_for_fence_epochs(
        &self,
        _id: &IndexId,
        _owner: &str,
        _required: s3v_commit::WriterFenceEpochs,
    ) -> Result<WriterToken> {
        unsupported()
    }
    async fn claim_writer_for_fence_epoch(
        &self,
        _id: &IndexId,
        _owner: &str,
        _fence_epoch: u64,
    ) -> Result<WriterToken> {
        unsupported()
    }
    async fn fence_rebalance_epoch(
        &self,
        _id: &IndexId,
        _base_owner: &str,
        _rebalance_epoch: u64,
    ) -> Result<WriterToken> {
        unsupported()
    }
    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>>;
    /// Precheck after schema validation and before a fenced append. A miss is
    /// advisory. The commit must independently reconcile the request identity.
    async fn lookup_before_append(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.lookup_request(id, request_id, digest).await
    }
    async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken>;
    /// Opt-in capability for prepared slot commits. Existing metadata
    /// implementations retain their UUID-WAL path; only a native slot adapter
    /// consumes this batch form. Implementors must not
    /// acknowledge a slot mutation while returning `Unavailable`, or claim
    /// `DurablyAccounted` without applying `changes` atomically with its
    /// sealed membership. The ingest boundary falls back unless accounting is
    /// explicitly unnecessary or integrated, rather than inferring it from a
    /// successful preflight or token.
    fn slot_commit_accounting(&self) -> SlotCommitAccounting {
        SlotCommitAccounting::Unavailable
    }
    async fn commit_slot(
        &self,
        _id: &IndexId,
        _writer: &WriterToken,
        _batch: &WalBatch,
        _digest: &str,
        _changes: &[crate::quota::RecordChange],
    ) -> Result<Option<CommitToken>> {
        Ok(None)
    }
    async fn commit_slot_fresh(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        changes: &[crate::quota::RecordChange],
    ) -> Result<Option<CommitToken>> {
        self.commit_slot(id, writer, batch, digest, changes).await
    }
    async fn commit_grouped_manifest_slot(
        &self,
        _id: &IndexId,
        _writer: &WriterToken,
        _batch: &WalBatch,
        _digest: &str,
        _changes: &[crate::quota::RecordChange],
        _members: &[(&str, usize)],
    ) -> Result<Option<CommitToken>> {
        Ok(None)
    }
    async fn commit_grouped_manifest_slot_fresh_members(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        changes: &[crate::quota::RecordChange],
        members: &[(&str, usize)],
    ) -> Result<Option<CommitToken>> {
        self.commit_grouped_manifest_slot(id, writer, batch, digest, changes, members)
            .await
    }
    /// Single transaction captures cursor, floor, manifest and the complete bounded
    /// retained WAL chain. Compaction retires covered membership atomically.
    /// Select the current committed cut without mutating metadata. Adapters that
    /// reclaim payloads must observe the persisted retirement grace after the
    /// cut is superseded. Callers must finish all dependent I/O within that grace.
    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot>;
    /// Uploaded objects precede this fenced generation CAS. Exact retained publication
    /// retries reconcile before fencing, without replacing the current pointer.
    async fn publish_manifest(&self, _request: PublishManifestRequest<'_>) -> Result<ManifestRef> {
        Err(Error::Invalid(
            "manifest publication unsupported by this metadata adapter".into(),
        ))
    }
    /// Seed a generation-1 manifest on an empty shard, advancing cursor and wal_floor atomically.
    async fn seed_bulk_manifest(
        &self,
        _request: SeedBulkManifestRequest<'_>,
    ) -> Result<ManifestRef> {
        Err(Error::Invalid("bulk seed unsupported".into()))
    }
}

fn unsupported<T>() -> Result<T> {
    Err(Error::Invalid(
        "lifecycle unsupported by this metadata adapter".into(),
    ))
}

pub(crate) fn validate_inventory_quota(
    inventory: &crate::recovery::inventory::MetadataInventory,
) -> Result<()> {
    let bad = || Error::Corrupt("inventory metadata/quota identity disagreement".into());
    let enrolled: std::collections::BTreeMap<_, _> = inventory
        .resources
        .iter()
        .filter(|r| r.quota_enrolled)
        .map(|r| (&r.index, r))
        .collect();
    let Some(quota) = &inventory.quota else {
        return if enrolled.is_empty() {
            Ok(())
        } else {
            Err(bad())
        };
    };
    if enrolled.len() != quota.indexes.len() {
        return Err(bad());
    }
    for index in &quota.indexes {
        let resource = enrolled.get(&index.index).ok_or_else(bad)?;
        if index.closed != resource.retirement.is_some()
            || index.usage.initialized_cursor != resource.cursor
        {
            return Err(bad());
        }
    }
    if quota
        .uploads
        .iter()
        .any(|u| !enrolled.contains_key(&u.index))
    {
        return Err(bad());
    }
    Ok(())
}

#[cfg(test)]
mod verified_retirement_tests {
    use super::*;
    use crate::{
        checkpoint::save_checkpoint,
        metadata::{memory::MemoryMetadata, object::ObjectMetadata},
        resource_lifecycle::plan_verified_closed_retirement,
        storage::ObjectStoreBlob,
        text::{TextArchive, TextFile},
    };
    use std::{collections::BTreeMap, sync::Arc};

    #[test]
    fn inspection_errors_preserve_root_identity() {
        let error: Error = s3v_commit::CommitError::Inspection(Box::new(Error::Corrupt(
            "authenticated checkpoint closure failed".into(),
        )))
        .into();
        assert!(matches!(
            error,
            Error::Corrupt(message) if message == "authenticated checkpoint closure failed"
        ));
    }

    #[tokio::test]
    async fn root_inspection_fences_stale_closures_and_preserves_shared_descriptors() {
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "verified".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        for adapter in ["memory", "object"] {
            let backend = Arc::new(object_store::memory::InMemory::new());
            let store = Arc::new(ObjectStoreBlob::new(backend.clone()));
            let metadata: Arc<dyn Metadata> = match adapter {
                "memory" => Arc::new(MemoryMetadata::new()),
                "object" => Arc::new(
                    ObjectMetadata::new(backend, "verified_closure_tests", None)
                        .unwrap()
                        .with_checkpoint_retention_store(store.clone()),
                ),
                _ => unreachable!(),
            };
            metadata.create_index(&id, &schema).await.unwrap();
            let writer = metadata.claim_writer(&id, "writer").await.unwrap();
            let archive = TextArchive {
                format_version: 1,
                files: vec![TextFile {
                    name: "shared.segment".into(),
                    bytes: b"actual authenticated checkpoint bytes".to_vec(),
                }],
            };
            let object =
                save_checkpoint(store.as_ref(), &id, &schema, 0, &BTreeMap::new(), &archive)
                    .await
                    .unwrap();
            for generation in 1..=2 {
                let manifest = ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation,
                    indexed_through: 0,
                    object: object.clone(),
                };
                metadata
                    .publish_manifest(PublishManifestRequest {
                        id: &id,
                        writer: &writer,
                        expected_generation: generation - 1,
                        manifest: &manifest,
                    })
                    .await
                    .unwrap();
            }
            metadata.retire_resource(&id).await.unwrap();
            let view = metadata.retired_lifecycle_view(&id).await.unwrap();
            let (_, stale) = plan_verified_closed_retirement(store.as_ref(), &id, &view)
                .await
                .unwrap();
            let stale = stale.expect("both retained generations share an authorized closure");
            metadata
                .retire_closed_wal(&id, &uuid::Uuid::new_v4().to_string(), view.revision)
                .await
                .unwrap();
            let stale_ticket = uuid::Uuid::new_v4().to_string();
            assert!(
                matches!(
                    metadata
                        .retire_verified_closed_manifest(&stale, &stale_ticket)
                        .await,
                    Err(Error::GenerationConflict)
                ),
                "{adapter}: stale inspected proof must not authorize a changed candidate"
            );
            let after_rejection = metadata.retired_lifecycle_view(&id).await.unwrap();
            assert_eq!(after_rejection.retained_manifests.len(), 2, "{adapter}");
            assert!(
                after_rejection
                    .pending_tickets
                    .iter()
                    .all(|ticket| ticket.ticket_id != stale_ticket),
                "{adapter}: rejected proof must not mint a ticket"
            );

            if adapter == "object" {
                let point = uuid::Uuid::new_v4().to_string();
                metadata.capture_recovery_hold(&id, &point).await.unwrap();
                let held = metadata.retired_lifecycle_view(&id).await.unwrap();
                let (_, plan) = plan_verified_closed_retirement(store.as_ref(), &id, &held)
                    .await
                    .unwrap();
                let ticket = uuid::Uuid::new_v4().to_string();
                assert!(matches!(
                    metadata
                        .retire_verified_closed_manifest(&plan.unwrap(), &ticket)
                        .await,
                    Err(Error::RecoveryProtected)
                ));
                let protected = metadata.retired_lifecycle_view(&id).await.unwrap();
                assert_eq!(protected.revision, held.revision);
                assert!(protected.pending_tickets.is_empty());
                assert!(metadata.validate_recovery_hold(&id, &point).await.is_ok());
                metadata.release_recovery_hold(&id, &point).await.unwrap();
            }
            let after_rejection = metadata.retired_lifecycle_view(&id).await.unwrap();
            let (_, current) =
                plan_verified_closed_retirement(store.as_ref(), &id, &after_rejection)
                    .await
                    .unwrap();
            let current = current.expect("replanned actual inspected closure");
            let ticket_id = uuid::Uuid::new_v4().to_string();
            let inspected = current.request(&ticket_id);
            assert_eq!(inspected.generations, [1, 2], "{adapter}");
            assert!(!inspected.objects.is_empty(), "{adapter}");
            let ticket = metadata
                .retire_verified_closed_manifest(&current, &ticket_id)
                .await
                .unwrap();
            assert_eq!(ticket.generations, [1, 2], "{adapter}");
            assert!(ticket.objects.contains(&object), "{adapter}");
            let finished = metadata.retired_lifecycle_view(&id).await.unwrap();
            assert!(finished.retained_manifests.is_empty(), "{adapter}");
            assert!(finished.current.manifest.is_none(), "{adapter}");
        }
    }

    #[tokio::test]
    async fn metadata_adapters_seed_bulk_manifest_and_fail_closed_on_conflicts() {
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "bulk-adapter".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        for adapter in ["memory", "object"] {
            let backend = Arc::new(object_store::memory::InMemory::new());
            let store = Arc::new(ObjectStoreBlob::new(backend.clone()));
            let metadata: Arc<dyn Metadata> = match adapter {
                "memory" => Arc::new(MemoryMetadata::new()),
                "object" => Arc::new(
                    ObjectMetadata::new(backend, "metadata_bulk_seed", None)
                        .unwrap()
                        .with_checkpoint_retention_store(store),
                ),
                _ => unreachable!(),
            };
            metadata.create_index(&id, &schema).await.unwrap();
            let writer = metadata.claim_writer(&id, "loader").await.unwrap();
            let manifest = ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 250,
                object: ObjectRef {
                    key: "v1/tenants/synthetic/indexes/bulk-adapter/checkpoints/00000000-0000-4000-8000-000000000001/manifest".into(),
                    sha256: "a".repeat(64),
                    bytes: 128,
                },
            };
            let seeded = metadata
                .seed_bulk_manifest(SeedBulkManifestRequest {
                    id: &id,
                    writer: &writer,
                    manifest: &manifest,
                })
                .await
                .unwrap();
            assert_eq!(seeded, manifest, "{adapter}");
            let snap = metadata.snapshot(&id).await.unwrap();
            assert_eq!(snap.cursor, 250, "{adapter}");
            assert_eq!(snap.wal_floor, 250, "{adapter}");
            assert_eq!(snap.manifest.as_ref(), Some(&manifest), "{adapter}");

            // Idempotent replay succeeds.
            assert_eq!(
                metadata
                    .seed_bulk_manifest(SeedBulkManifestRequest {
                        id: &id,
                        writer: &writer,
                        manifest: &manifest,
                    })
                    .await
                    .unwrap(),
                manifest,
                "{adapter}"
            );

            // Mismatched gen-1 replay fails closed.
            assert!(matches!(
                metadata
                    .seed_bulk_manifest(SeedBulkManifestRequest {
                        id: &id,
                        writer: &writer,
                        manifest: &ManifestRef {
                            indexed_through: 251,
                            ..manifest.clone()
                        },
                    })
                    .await,
                Err(Error::GenerationConflict)
            ));
        }
    }
}
