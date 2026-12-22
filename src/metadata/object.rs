//! Root facade for the native slot-and-fence coordinator.
use super::{
    CommitRequest, Metadata, PublishManifestRequest, RetirementRequest, SeedBulkManifestRequest,
    SlotCommitAccounting,
};
use crate::{Error, Result, crypto::EnvelopeCodec, model::*};
use async_trait::async_trait;
use object_store::ObjectStore;
use s3v_objstore::{ConditionalOperationBudget, ImmutableIoBudget, ObjectCipher};
use s3v_proto::SlotClosureObservation;
use std::{sync::Arc, time::Duration};

#[cfg(test)]
tokio::task_local! {
    pub(crate) static REFUSE_MANIFEST_ONCE: (ImmutableIoBudget, std::sync::OnceLock<ManifestRef>);
}

pub struct ObjectMetadata {
    #[cfg(test)]
    compaction_owner: Option<std::sync::Weak<Self>>,
    precheck_reader_reap: bool,
    freshness_write_fences: super::FreshnessWriteFenceMap,
    inner: s3v_commit::ObjectMetadata,
}

/// Production graph inspection is rooted in Root's authenticated checkpoint
/// reader. An input proposal cannot supply this observation or its authority.
struct RootBlobInspector {
    store: Arc<dyn crate::storage::BlobStore>,
}

#[async_trait]
impl s3v_commit::ClosedRetirementInspector for RootBlobInspector {
    async fn inspect_closed_candidate(
        &self,
        id: &IndexId,
        candidate: &LifecycleView,
        ticket_id: &str,
    ) -> s3v_commit::Result<s3v_commit::ClosedRetirementObservation> {
        let (_, closure) = crate::resource_lifecycle::plan_verified_closed_retirement(
            self.store.as_ref(),
            id,
            candidate,
        )
        .await
        .map_err(|error| s3v_commit::CommitError::Inspection(Box::new(error)))?;
        let closure = closure.ok_or(s3v_commit::CommitError::GenerationConflict)?;
        let request = closure.request(ticket_id);
        Ok((
            request.id.clone(),
            request.expected_revision,
            request.generations.to_vec(),
            request.objects.to_vec(),
        ))
    }
}

#[async_trait]
impl s3v_commit::CheckpointRetentionInspector for RootBlobInspector {
    async fn checkpoint_references(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> s3v_commit::Result<Vec<ObjectRef>> {
        crate::checkpoint::checkpoint_references(
            self.store.as_ref(),
            id,
            schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .map_err(|error| s3v_commit::CommitError::Inspection(Box::new(error)))
    }

    async fn open_retirement_objects(
        &self,
        id: &IndexId,
        candidate: &LifecycleView,
        generations: &[u64],
    ) -> s3v_commit::Result<Vec<ObjectRef>> {
        crate::lifecycle::prepare_retirement(self.store.as_ref(), id, candidate, generations)
            .await
            .map_err(|error| s3v_commit::CommitError::Inspection(Box::new(error)))
    }
}

impl ObjectMetadata {
    /// Construct the low-level coordinator facade. A native serving runtime
    /// must attach its authenticated checkpoint store before serving.
    pub fn new(
        backend: Arc<dyn ObjectStore>,
        namespace: &str,
        codec: Option<Arc<EnvelopeCodec>>,
    ) -> Result<Self> {
        let codec: Option<Arc<dyn ObjectCipher>> = match codec {
            Some(codec) => Some(codec),
            None => None,
        };
        Ok(Self {
            #[cfg(test)]
            compaction_owner: None,
            precheck_reader_reap: false,
            freshness_write_fences: super::FreshnessWriteFenceMap::new(),
            inner: s3v_commit::ObjectMetadata::new(backend, namespace, codec)?,
        })
    }

    #[cfg(test)]
    pub(crate) fn with_compaction_owner(
        mut self,
        owner: &Arc<Self>,
        preverify: bool,
        append_links: u8,
        retry_turn: bool,
    ) -> Self {
        self.compaction_owner = Some(Arc::downgrade(owner));
        self.inner = self
            .inner
            .with_preverified_owner_receipts(preverify)
            .with_compaction_append_links(append_links)
            .with_compaction_retry_turn(retry_turn);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_retry_predecessor_cas(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_retry_predecessor_cas(enabled);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_append_refresh_identity_precheck(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_append_refresh_identity_precheck(enabled);
        self
    }

    #[cfg(test)]
    pub(crate) async fn audit_request_receipt(
        &self,
        id: &IndexId,
        request_id: &str,
    ) -> Result<Option<CommitToken>> {
        Ok(self.inner.lookup_request_receipt(id, request_id).await?)
    }

    /// Inspect reader occupancy during the existing open-resource check on indexing visits.
    pub fn with_reader_reap_precheck(mut self, enabled: bool) -> Self {
        self.precheck_reader_reap = enabled;
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn s3v_commit::Clock>) -> Self {
        self.inner = self.inner.with_clock(clock);
        self
    }

    pub(crate) fn with_reader_pin_observer(
        mut self,
        observer: Arc<dyn s3v_commit::ReaderPinObserver>,
    ) -> Self {
        self.inner = self.inner.with_reader_pin_observer(observer);
        self
    }

    pub fn with_verified_closed_inspector(
        mut self,
        inspector: Arc<dyn s3v_commit::ClosedRetirementInspector>,
    ) -> Self {
        self.inner = self.inner.with_verified_closed_inspector(inspector);
        self
    }

    /// Bind graph inspection to the same immutable store used for checkpoint reads.
    pub fn with_checkpoint_retention_store(
        mut self,
        store: Arc<dyn crate::storage::BlobStore>,
    ) -> Self {
        let inspector = Arc::new(RootBlobInspector { store });
        self.inner = self
            .inner
            .with_verified_closed_inspector(inspector.clone())
            .with_checkpoint_retention_inspector(inspector);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_shared_coordination_operations(
        mut self,
        operations: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        self.inner = self.inner.with_shared_coordination_operations(operations);
        self
    }

    /// Attach the conditional-operation owner shared with the catalog.
    pub fn with_shared_conditional_budget(mut self, budget: &ConditionalOperationBudget) -> Self {
        self.inner = self.inner.with_shared_conditional_budget(budget);
        self
    }
    /// Bound concurrent member checks during compaction within the shared store budgets.
    pub fn with_compaction_receipt_reads(mut self, reads: std::num::NonZeroUsize) -> Self {
        self.inner = self.inner.with_compaction_receipt_reads(reads);
        self
    }

    /// Bound historical proof fetches independently of mutable receipt checks.
    pub fn with_historical_membership_reads(mut self, width: std::num::NonZeroUsize) -> Self {
        self.inner = self.inner.with_historical_membership_reads(width);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_compaction_membership_wait(mut self, wait: Duration) -> Self {
        self.inner = self.inner.with_compaction_membership_wait(wait);
        self
    }

    /// Store retirement authority in authenticated immutable pages.
    pub fn with_retirement_pages(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_retirement_pages(enabled);
        self
    }

    pub fn with_compaction_membership_reuse(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_compaction_membership_reuse(enabled);
        self
    }

    /// Keep at most one cut's worth of exact, authenticated membership facts across compactions.
    pub fn with_cross_visit_compaction_proofs(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_cross_visit_compaction_proofs(enabled);
        self
    }

    /// Start grace for already-selected tickets on regular compaction visits.
    pub fn with_prompt_retirement_grace(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_prompt_retirement_grace(enabled);
        self
    }

    /// Prepare the immutable compaction base before acquiring the fallback publication lock.
    pub fn with_compaction_preload(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_compaction_preload(enabled);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_overlapping_compaction_resume_reads(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_overlapping_compaction_resume_reads(enabled);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_compaction_writer_turn(mut self, duration: Duration) -> Self {
        self.inner = self.inner.with_compaction_writer_turn(duration);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_compaction_append_yield(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_compaction_append_yield(enabled);
        self
    }

    /// Let an already finalized local append invalidate speculative compaction work early.
    pub fn with_stale_compaction_hint(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_stale_compaction_hint(enabled);
        self
    }

    /// Allow this many optimistic compaction attempts before locking the index across preparation.
    pub fn with_optimistic_compaction_attempts(mut self, attempts: usize) -> Self {
        self.inner = self.inner.with_optimistic_compaction_attempts(attempts);
        self
    }

    /// Probe standalone and grouped-member identities concurrently when checking an HTTP request.
    pub fn with_overlapping_receipt_precheck(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_overlapping_receipt_precheck(enabled);
        self
    }

    /// Overlap control reads when revalidating a saved publication base under the append guard.
    pub fn with_overlapping_append_reads(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_overlapping_append_reads(enabled);
        self
    }

    /// Read the legacy head and current control concurrently during writer discovery.
    pub fn with_overlapping_control_reads(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_overlapping_control_reads(enabled);
        self
    }

    /// Use create-only upload and authenticated winner readback for cuts and roots.
    pub fn with_fresh_projections(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_fresh_projections(enabled);
        self
    }

    /// Fetch the selected cut and lifecycle root concurrently for writer discovery.
    pub fn with_overlapping_writer_reads(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_overlapping_writer_reads(enabled);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_committing_cpu_retry(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_committing_cpu_retry(enabled);
        self
    }

    /// Use the confirmed conditional update version when advancing to committing.
    pub fn with_committing_request_version(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_committing_request_version(enabled);
        self
    }

    /// Reuse the provider version returned when creating a fresh planned request.
    pub fn with_planned_request_version(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_planned_request_version(enabled);
        self
    }

    /// Retain a verified immutable data slot across one failed append selection.
    pub fn with_verified_retry_slot(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_verified_retry_slot(enabled);
        self
    }

    /// Use conditional creation before checking the winner of a slot, cut or root transfer.
    pub fn with_create_first_publication(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_create_first_publication(enabled);
        self
    }

    /// Cache the latest published immutable cut and lifecycle root on the active writer runtime.
    pub fn with_published_writer_base_cache(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_published_writer_base_cache(enabled);
        self
    }

    /// Bound concurrent `MemberLocator` conditional writes for grouped slots (`1..=128`, default `64`).
    pub fn with_member_locator_concurrency(mut self, concurrency: usize) -> Self {
        self.inner = self.inner.with_member_locator_concurrency(concurrency);
        self
    }

    /// Enable 1-RTT direct-WAL appends with amortized `Control`/`Root` rollups (`Direct-WAL Pure Object Store`).
    pub fn with_collapsed_direct_wal(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_collapsed_direct_wal(enabled);
        self
    }

    /// Bound how many unsealed direct-WAL slots accumulate before an amortized rollup (`1..=64`, default `16`).
    pub fn with_collapsed_rollup_interval(mut self, interval: usize) -> Self {
        self.inner = self.inner.with_collapsed_rollup_interval(interval);
        self
    }

    /// Decouple amortized `Control`/`Root` rollups from the foreground direct-WAL write path.
    pub fn with_async_collapsed_rollup(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_async_collapsed_rollup(enabled);
        self
    }

    /// Apply production defaults for collapsed direct-WAL and slot publication optimizations.
    pub fn with_production_defaults(mut self) -> Self {
        self.inner = self.inner.with_production_defaults();
        self
    }

    /// Attach the immutable-I/O owner shared with the checkpoint store.
    pub fn with_checkpoint_load_wait(mut self, wait: Duration) -> Self {
        self.inner = self.inner.with_checkpoint_load_wait(wait);
        self
    }

    pub fn with_shared_immutable_io_budget(mut self, budget: &ImmutableIoBudget) -> Self {
        self.inner = self.inner.with_shared_immutable_io_budget(budget);
        self
    }

    #[cfg(test)]
    pub(crate) fn shares_slot_io_budget_with_store(
        &self,
        store: &crate::storage::ObjectStoreBlob,
    ) -> bool {
        self.inner.shares_slot_io_budget(&store.io_budget())
    }

    #[cfg(test)]
    pub(crate) fn shares_cleanup_io_budget(&self, budget: &ImmutableIoBudget) -> bool {
        self.inner.shares_cleanup_io_budget(budget)
    }

    #[cfg(test)]
    pub(crate) fn coordination_operation_budget(&self) -> Arc<tokio::sync::Semaphore> {
        self.inner.coordination_operation_budget()
    }

    #[cfg(test)]
    pub(crate) fn conditional_budget(&self) -> ConditionalOperationBudget {
        self.inner.conditional_budget()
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

    pub async fn verify_provider(&self, tenant: &str) -> Result<()> {
        self.inner.verify_provider(tenant).await.map_err(Into::into)
    }

    pub(crate) async fn verify_slot_namespace(&self, tenant: &str) -> Result<()> {
        self.inner
            .verify_slot_namespace(tenant)
            .await
            .map_err(|error| match error {
                s3v_commit::CommitError::AlreadyExists => Error::Invalid(
                    "namespace contains unsupported conditional heads; use a slot namespace".into(),
                ),
                other => other.into(),
            })
    }

    fn native_recovery_capture(
        id: &IndexId,
        point_id: &str,
        capture: s3v_proto::SlotRecoveryCapture,
    ) -> Result<crate::recovery::RecoveryCapture> {
        let hold = capture.hold;
        let capture = crate::recovery::RecoveryCapture {
            hold: crate::recovery::RecoveryHold {
                point_id: hold.point_id,
                index: hold.index,
                captured_cursor: hold.captured_cursor,
                captured_revision: hold.captured_revision,
                released: hold.released,
                resource_retired: hold.resource_retired,
            },
            snapshot: capture.snapshot,
        };
        capture.validate(id, point_id)?;
        Ok(capture)
    }

    pub async fn read_writer_lease(&self, id: &IndexId) -> Result<Option<s3v_commit::WriterLease>> {
        self.inner.read_writer_lease(id).await.map_err(Into::into)
    }

    pub async fn read_active_writer_lease(
        &self,
        id: &IndexId,
    ) -> Result<Option<s3v_commit::WriterLease>> {
        self.inner
            .read_active_writer_lease(id)
            .await
            .map_err(Into::into)
    }

    pub async fn acquire_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        endpoint: &str,
        ttl: Duration,
    ) -> Result<s3v_commit::WriterLease> {
        self.inner
            .acquire_writer_lease(id, owner, endpoint, ttl)
            .await
            .map_err(Into::into)
    }

    pub async fn renew_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        epoch: u64,
        endpoint: &str,
        ttl: Duration,
    ) -> Result<s3v_commit::WriterLease> {
        self.inner
            .renew_writer_lease(id, owner, epoch, endpoint, ttl)
            .await
            .map_err(Into::into)
    }

    pub async fn release_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        epoch: u64,
    ) -> Result<s3v_commit::WriterLease> {
        self.inner
            .release_writer_lease(id, owner, epoch)
            .await
            .map_err(Into::into)
    }

    pub async fn takeover_expired_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        endpoint: &str,
        ttl: Duration,
    ) -> Result<s3v_commit::WriterLease> {
        self.inner
            .takeover_expired_writer_lease(id, owner, endpoint, ttl)
            .await
            .map_err(Into::into)
    }

    pub async fn claim_writer_for_lease_fence(
        &self,
        id: &IndexId,
        fence_epoch: u64,
        lease_owner: &str,
        lease_epoch: u64,
    ) -> Result<WriterToken> {
        self.inner
            .claim_writer_for_lease_fence(id, fence_epoch, lease_owner, lease_epoch)
            .await
            .map_err(Into::into)
    }

    pub async fn claim_writer_for_lease_preserve_fences(
        &self,
        id: &IndexId,
        cell_epoch: Option<u64>,
        lease_owner: &str,
        lease_epoch: u64,
    ) -> Result<WriterToken> {
        self.inner
            .claim_writer_for_lease_preserve_fences(id, cell_epoch, lease_owner, lease_epoch)
            .await
            .map_err(Into::into)
    }
}

#[async_trait]
impl Metadata for ObjectMetadata {
    fn supports_lifecycle(&self) -> bool {
        true
    }

    fn supports_recovery(&self) -> bool {
        true
    }

    async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
        self.inner
            .create_index(id, schema)
            .await
            .map_err(Into::into)
    }

    async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
        self.inner.schema(id).await.map_err(Into::into)
    }

    async fn publication_writer_schema(
        &self,
        id: &IndexId,
        owner: &str,
        predecessor: Option<&WriterToken>,
    ) -> Result<Option<(WriterToken, IndexSchema)>> {
        Ok(self
            .inner
            .publication_writer_schema(id, owner, predecessor)
            .await?)
    }

    fn freshness_write_fence(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> Option<Arc<tokio::sync::RwLock<()>>> {
        Some(
            self.freshness_write_fences
                .get_or_insert(tenant, bucket, name),
        )
    }

    async fn assigned_api_writer(
        &self,
        id: &IndexId,
        expected: &WriterToken,
        successor: &str,
    ) -> Result<WriterToken> {
        Ok(self
            .inner
            .assigned_api_writer(id, expected, successor)
            .await?)
    }

    async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        self.inner
            .ensure_api_writer(id, owner)
            .await
            .map_err(Into::into)
    }

    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        self.inner.claim_writer(id, owner).await.map_err(Into::into)
    }

    async fn claim_writer_for_fence_epochs(
        &self,
        id: &IndexId,
        owner: &str,
        required: s3v_commit::WriterFenceEpochs,
    ) -> Result<WriterToken> {
        self.inner
            .claim_writer_for_fence_epochs(id, owner, required)
            .await
            .map_err(Into::into)
    }

    async fn claim_writer_for_fence_epoch(
        &self,
        id: &IndexId,
        owner: &str,
        fence_epoch: u64,
    ) -> Result<WriterToken> {
        self.inner
            .claim_writer_for_fence_epoch(id, owner, fence_epoch)
            .await
            .map_err(Into::into)
    }

    async fn fence_rebalance_epoch(
        &self,
        id: &IndexId,
        base_owner: &str,
        rebalance_epoch: u64,
    ) -> Result<WriterToken> {
        self.inner
            .fence_rebalance_epoch(id, base_owner, rebalance_epoch)
            .await
            .map_err(Into::into)
    }

    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.inner
            .lookup_request(id, request_id, digest)
            .await
            .map_err(Into::into)
    }

    async fn lookup_before_append(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.inner
            .lookup_before_append(id, request_id, digest)
            .await
            .map_err(Into::into)
    }

    async fn commit(&self, _request: CommitRequest<'_>) -> Result<CommitToken> {
        Err(Error::Invalid(
            "slot commits require a validated embedded WAL batch".into(),
        ))
    }

    fn slot_commit_accounting(&self) -> SlotCommitAccounting {
        // This adapter has no quota policy or ledger.
        SlotCommitAccounting::NotRequired
    }

    async fn commit_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        _changes: &[crate::quota::RecordChange],
    ) -> Result<Option<CommitToken>> {
        self.inner
            .commit_slot(id, writer, batch, digest)
            .await
            .map(Some)
            .map_err(Into::into)
    }

    async fn commit_slot_fresh(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        _changes: &[crate::quota::RecordChange],
    ) -> Result<Option<CommitToken>> {
        self.inner
            .commit_slot_fresh(id, writer, batch, digest)
            .await
            .map(Some)
            .map_err(Into::into)
    }

    async fn commit_grouped_manifest_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        _changes: &[crate::quota::RecordChange],
        members: &[(&str, usize)],
    ) -> Result<Option<CommitToken>> {
        self.inner
            .commit_grouped_manifest_slot(id, writer, batch, digest, members)
            .await
            .map(Some)
            .map_err(Into::into)
    }

    async fn commit_grouped_manifest_slot_fresh_members(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        _changes: &[crate::quota::RecordChange],
        members: &[(&str, usize)],
    ) -> Result<Option<CommitToken>> {
        self.inner
            .commit_grouped_manifest_slot_fresh_members(id, writer, batch, digest, members)
            .await
            .map(Some)
            .map_err(Into::into)
    }

    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        self.inner.snapshot(id).await.map_err(Into::into)
    }

    async fn publish_manifest(&self, request: PublishManifestRequest<'_>) -> Result<ManifestRef> {
        self.inner
            .publish_manifest(request)
            .await
            .map_err(Into::into)
    }

    async fn seed_bulk_manifest(
        &self,
        request: SeedBulkManifestRequest<'_>,
    ) -> Result<ManifestRef> {
        self.inner
            .seed_bulk_manifest(request)
            .await
            .map_err(Into::into)
    }

    async fn retire_resource(&self, id: &IndexId) -> Result<ResourceRetirement> {
        self.inner.retire_resource(id).await.map_err(Into::into)
    }

    async fn resource_retirement(&self, id: &IndexId) -> Result<Option<ResourceRetirement>> {
        self.inner.resource_retirement(id).await.map_err(Into::into)
    }

    async fn open_worker_action(&self, id: &IndexId) -> Result<super::OpenWorkerAction> {
        self.inner
            .open_worker_action(id, self.precheck_reader_reap)
            .await
            .map_err(Into::into)
    }

    async fn retired_lifecycle_view(&self, id: &IndexId) -> Result<LifecycleView> {
        self.inner
            .retired_lifecycle_view(id)
            .await
            .map_err(Into::into)
    }

    async fn retire_closed_wal(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        self.inner
            .retire_closed_wal(id, ticket_id, expected_revision)
            .await
            .map_err(Into::into)
    }

    async fn retire_closed_manifests(
        &self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        self.inner
            .retire_closed_manifests(request)
            .await
            .map_err(Into::into)
    }

    async fn retire_verified_closed_manifest(
        &self,
        closure: &crate::resource_lifecycle::VerifiedClosedRetirement<'_>,
        ticket_id: &str,
    ) -> Result<RetirementTicket> {
        let request = closure.request(ticket_id);
        self.inner
            .retire_verified_closed(request)
            .await
            .map_err(Into::into)
    }

    async fn reap_expired_readers(&self, id: &IndexId) -> Result<usize> {
        self.inner
            .reap_expired_readers(id)
            .await
            .map_err(Into::into)
    }

    async fn advance_retirement_ticket(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_next: usize,
    ) -> Result<()> {
        self.inner
            .advance_retirement_ticket(id, ticket_id, expected_next)
            .await
            .map_err(Into::into)
    }

    async fn advance_retirement_ticket_to(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_next: usize,
        next_object: usize,
    ) -> Result<()> {
        self.inner
            .advance_retirement_ticket_to(id, ticket_id, expected_next, next_object)
            .await
            .map_err(Into::into)
    }

    async fn job(&self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        self.inner.job(id, job_id).await.map_err(Into::into)
    }

    async fn compact_index(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        self.inner
            .compact_index(id, ticket_id, expected_revision)
            .await
            .map_err(Into::into)
    }

    async fn compact_scheduled(
        &self,
        id: &IndexId,
        expected_revision: u64,
    ) -> Result<Option<RetirementTicket>> {
        #[cfg(test)]
        if let Some(owner) = &self.compaction_owner {
            let owner = owner.upgrade().ok_or(Error::Fenced)?;
            return Ok(self
                .inner
                .compact_scheduled_on_owner(id, expected_revision, &owner.inner)
                .await?);
        }
        self.inner
            .compact_scheduled(id, expected_revision)
            .await
            .map_err(Into::into)
    }

    async fn compact_current(&self, id: &IndexId, ticket_id: &str) -> Result<RetirementTicket> {
        self.inner
            .compact_current(id, ticket_id)
            .await
            .map_err(Into::into)
    }

    async fn retire_manifests(&self, request: RetirementRequest<'_>) -> Result<RetirementTicket> {
        self.inner
            .retire_manifests(request)
            .await
            .map_err(Into::into)
    }

    async fn retire_manifests_with_wal_priority(
        &self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        self.inner
            .retire_manifests_with_wal_priority(request)
            .await
            .map_err(Into::into)
    }

    async fn retirement_ticket(&self, id: &IndexId, ticket_id: &str) -> Result<RetirementTicket> {
        self.inner
            .retirement_ticket(id, ticket_id)
            .await
            .map_err(Into::into)
    }

    async fn await_retirement_grace(&self, id: &IndexId, ticket_id: &str) -> Result<u64> {
        self.inner
            .await_retirement_grace(id, ticket_id)
            .await
            .map_err(Into::into)
    }

    async fn retirement_grace_remaining_ms(
        &self,
        id: &IndexId,
        ticket_id: &str,
    ) -> Result<Option<u64>> {
        let deadline = self.inner.retirement_grace(id, ticket_id).await?;
        if deadline == 0 {
            return Ok(Some(0));
        }
        let now = self.inner.clock_now_ms()?;
        Ok(Some(deadline.saturating_sub(now)))
    }

    async fn complete_retirement_ticket(&self, id: &IndexId, ticket_id: &str) -> Result<()> {
        self.inner
            .complete_retirement_ticket(id, ticket_id)
            .await
            .map_err(Into::into)
    }

    async fn enqueue_job(&self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        self.inner.enqueue_job(id, job_id).await.map_err(Into::into)
    }

    async fn enqueue_scheduled_job(
        &self,
        id: &IndexId,
        job_id: &str,
        expected_generation: u64,
    ) -> Result<JobRecord> {
        self.inner
            .enqueue_scheduled_job(id, job_id, expected_generation)
            .await
            .map_err(Into::into)
    }

    async fn claim_job(
        &self,
        id: &IndexId,
        job_id: &str,
        owner: &str,
        ttl: Duration,
    ) -> Result<ClaimedJob> {
        self.inner
            .claim_job(id, job_id, owner, ttl)
            .await
            .map_err(Into::into)
    }

    async fn publish_job_manifest(
        &self,
        token: &JobToken,
        manifest: &ManifestRef,
    ) -> Result<ManifestRef> {
        #[cfg(test)]
        let held = if token.index.tenant == "hot" {
            let budget = REFUSE_MANIFEST_ONCE
                .try_with(|(budget, used)| {
                    used.set(manifest.clone()).is_ok().then(|| budget.clone())
                })
                .ok()
                .flatten();
            if let Some(budget) = budget {
                assert!(self.inner.shares_slot_io_budget(&budget));
                let all = budget.capacity().1 as u32;
                Some(
                    tokio::time::timeout(
                        Duration::from_secs(5),
                        budget.pending_owner().acquire_many_owned(all),
                    )
                    .await
                    .expect("fixture must acquire the pending pool")
                    .unwrap(),
                )
            } else {
                None
            }
        } else {
            None
        };
        let result = self
            .inner
            .publish_job_manifest(token, manifest)
            .await
            .map_err(Error::from);
        #[cfg(test)]
        if held.is_some() {
            assert!(
                matches!(&result, Err(Error::Capacity(reason)) if reason == "storage pending operation limit")
            );
            eprintln!(
                "{}",
                serde_json::json!({
                    "event":"injected_publish_refusal", "index":token.index,
                    "attempted_watermark":manifest.indexed_through,
                    "unix_time_ms":crate::read_trace::unix_time_ms(),
                })
            );
        }
        result
    }

    async fn fail_job(&self, token: &JobToken, failure: JobFailure) -> Result<JobRecord> {
        self.inner
            .fail_job(token, failure)
            .await
            .map_err(Into::into)
    }

    async fn acquire_pin(
        &self,
        id: &IndexId,
        pin_id: &str,
        kind: PinKind,
        ttl: Duration,
    ) -> Result<SnapshotPin> {
        self.inner
            .acquire_pin(id, pin_id, kind, ttl)
            .await
            .map_err(Into::into)
    }

    async fn renew_pin(&self, token: &PinToken, ttl: Duration) -> Result<PinToken> {
        self.inner.renew_pin(token, ttl).await.map_err(Into::into)
    }

    async fn validate_pin(&self, token: &PinToken) -> Result<()> {
        self.inner.validate_pin(token).await.map_err(Into::into)
    }

    async fn release_pin(&self, token: &PinToken) -> Result<()> {
        self.inner.release_pin(token).await.map_err(Into::into)
    }

    async fn compaction_planning_view(&self, id: &IndexId) -> Result<LifecycleView> {
        self.inner
            .compaction_planning_view(id)
            .await
            .map_err(Into::into)
    }

    async fn lifecycle_view(&self, id: &IndexId) -> Result<LifecycleView> {
        self.inner.lifecycle_view(id).await.map_err(Into::into)
    }

    async fn read_recovery_capture(
        &self,
        id: &IndexId,
        point: &str,
    ) -> Result<crate::recovery::RecoveryCapture> {
        let capture = self.inner.read_slot_recovery(id, point).await?;
        Self::native_recovery_capture(id, point, capture)
    }

    async fn capture_recovery_hold(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> Result<crate::recovery::RecoveryCapture> {
        let capture = self.inner.capture_slot_recovery(id, point_id).await?;
        Self::native_recovery_capture(id, point_id, capture)
    }

    async fn release_recovery_hold(&self, id: &IndexId, point_id: &str) -> Result<()> {
        self.inner.release_slot_recovery(id, point_id).await?;
        Ok(())
    }

    async fn validate_recovery_hold(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> Result<crate::recovery::RecoveryHold> {
        let capture = self.inner.read_slot_recovery(id, point_id).await?;
        Ok(Self::native_recovery_capture(id, point_id, capture)?.hold)
    }

    async fn ensure_deletion_allowed(&self, id: &IndexId) -> Result<()> {
        self.inner
            .ensure_deletion_allowed(id)
            .await
            .map_err(Into::into)
    }

    async fn slot_closure(&self, id: &IndexId) -> Result<SlotClosureObservation> {
        self.inner.slot_closure(id).await.map_err(Into::into)
    }
}

#[async_trait]
impl crate::recovery::inventory::RecoveryMetadataInventory for ObjectMetadata {
    async fn inventory_metadata(
        &self,
        tenant: &str,
    ) -> Result<crate::recovery::inventory::MetadataInventory> {
        let resources = self
            .inner
            .inventory_slot_resources(tenant)
            .await?
            .into_iter()
            .map(|resource| crate::recovery::inventory::ResourceInventory {
                index: resource.index,
                schema: resource.schema,
                cursor: resource.cursor,
                revision: resource.revision,
                retirement: resource.retirement,
                quota_enrolled: resource.quota_enrolled,
                encryption_required: resource.encryption_required,
            })
            .collect();
        // The native adapter rejects enrolled Roots until complete durable quota
        // accounting is enumerated; it must not masquerade as quota-free here.
        Ok(crate::recovery::inventory::MetadataInventory {
            tenant: tenant.into(),
            resources,
            quota: None,
        })
    }

    async fn inventory_capture(
        &self,
        index: &IndexId,
        point: &str,
    ) -> Result<crate::recovery::RecoveryCapture> {
        self.read_recovery_capture(index, point).await
    }

    async fn inventory_requests(
        &self,
        index: &IndexId,
    ) -> Result<Vec<crate::recovery::inventory::RequestInventory>> {
        Ok(self
            .inner
            .inventory_slot_requests(index)
            .await?
            .into_iter()
            .map(|request| crate::recovery::inventory::RequestInventory {
                request_id: request.request_id,
                digest: request.digest,
                token: request.token,
            })
            .collect())
    }
}

impl ObjectMetadata {
    pub async fn inventory_slot_physical(
        &self,
        id: &IndexId,
    ) -> Result<s3v_commit::SlotPhysicalInventory> {
        self.inner
            .inventory_slot_physical(id)
            .await
            .map_err(Into::into)
    }

    pub async fn inventory_slot_physical_with_usage(
        &self,
        id: &IndexId,
        deadline: u64,
        usage: s3v_proto::SlotInventoryUsage,
    ) -> Result<s3v_commit::SlotPhysicalInventory> {
        self.inner
            .inventory_slot_physical_with_usage(id, deadline, usage)
            .await
            .map_err(Into::into)
    }
    #[cfg(test)]
    pub(crate) async fn lifecycle_retirement_inventory(
        &self,
        id: &IndexId,
    ) -> Result<(LifecycleView, s3v_commit::RetirementInventory)> {
        self.inner
            .lifecycle_retirement_inventory(id)
            .await
            .map_err(Into::into)
    }

    pub fn inventory_slot_deadline(&self) -> Result<u64> {
        self.inner.inventory_slot_deadline().map_err(Into::into)
    }

    /// Initialize a selected ticket's absolute grace deadline if needed. Existing
    /// deadlines are preserved and a completed ticket returns zero.
    pub async fn retirement_grace(&self, id: &IndexId, ticket_id: &str) -> Result<u64> {
        self.inner
            .retirement_grace(id, ticket_id)
            .await
            .map_err(Into::into)
    }

    pub fn inventory_slot_clock(&self) -> Result<u64> {
        self.inner.inventory_clock().map_err(Into::into)
    }
}
