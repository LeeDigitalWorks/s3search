//! Native conditional coordination over sealed slots and their lifecycle Root.
use crate::{
    CommitError, PublishManifestRequest, Result, RetirementRequest, SeedBulkManifestRequest,
    SharedClosedRetirementInspector,
};
use bytes::Bytes;
use object_store::ObjectStore;
use s3v_objstore::{ImmutableIoBudget, ObjectCipher};
use s3v_proto::{
    SlotClosureObservation, SlotInventoryPage, SlotInventoryRequest, SlotInventoryResource,
    SlotInventoryUsage, SlotRecoveryCapture, model::*,
};
use std::{sync::Arc, time::Duration};

pub(crate) mod inventory;
#[cfg(test)]
mod inventory_budget_tests;
mod root_trace;
mod slots;
pub use slots::with_publication_base_reuse;

pub fn publication_trace_enabled() -> bool {
    root_trace::enabled() || s3v_objstore::provider_timing::metered_transport_enabled()
}

pub async fn trace_publication<T>(
    enabled: bool,
    request_id: &str,
    future: impl Future<Output = T>,
) -> T {
    root_trace::trace_publication(enabled, request_id, future).await
}
use inventory::{SlotPhysicalInventory, sanitize_inventory_error};

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> Result<u64>;
}

pub struct SystemClock;
impl Clock for SystemClock {
    fn now_ms(&self) -> Result<u64> {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .and_then(|duration| u64::try_from(duration.as_millis()).ok())
            .ok_or_else(|| CommitError::Dependency("coordinator clock unavailable".into()))
    }
}

/// A sized adapter lets the existing conditional primitive accept a trait-object cipher.
pub(crate) struct CipherAdapter(pub(crate) Arc<dyn ObjectCipher>);

#[async_trait::async_trait]
impl ObjectCipher for CipherAdapter {
    async fn encrypt(
        &self,
        context: &s3v_format::layout::ScopedContext,
        plaintext: &[u8],
    ) -> s3v_objstore::Result<Bytes> {
        self.0.encrypt(context, plaintext).await
    }

    async fn decrypt(
        &self,
        context: &s3v_format::layout::ScopedContext,
        encoded: Bytes,
    ) -> s3v_objstore::Result<Bytes> {
        self.0.decrypt(context, encoded).await
    }

    async fn decrypt_with_deadline(
        &self,
        context: &s3v_format::layout::ScopedContext,
        encoded: Bytes,
        deadline: tokio::time::Instant,
    ) -> s3v_objstore::Result<Bytes> {
        self.0
            .decrypt_with_deadline(context, encoded, deadline)
            .await
    }

    async fn decrypt_ranges(
        &self,
        context: &s3v_format::layout::ScopedContext,
        store: &dyn object_store::ObjectStore,
        path: &object_store::path::Path,
        expected_bytes: u64,
        expected_header_sha256: Option<[u8; 32]>,
        ranges: &[std::ops::Range<u64>],
    ) -> std::result::Result<Option<Vec<Bytes>>, s3v_objstore::RangeDecryptError> {
        self.0
            .decrypt_ranges(
                context,
                store,
                path,
                expected_bytes,
                expected_header_sha256,
                ranges,
            )
            .await
    }

    async fn decrypt_ranges_with_deadline(
        &self,
        context: &s3v_format::layout::ScopedContext,
        store: &dyn object_store::ObjectStore,
        path: &object_store::path::Path,
        expected_bytes: u64,
        expected_header_sha256: Option<[u8; 32]>,
        ranges: &[std::ops::Range<u64>],
        deadline: tokio::time::Instant,
    ) -> std::result::Result<Option<Vec<Bytes>>, s3v_objstore::RangeDecryptError> {
        self.0
            .decrypt_ranges_with_deadline(
                context,
                store,
                path,
                expected_bytes,
                expected_header_sha256,
                ranges,
                deadline,
            )
            .await
    }

    fn inspect(_encoded: &[u8]) -> s3v_objstore::Result<s3v_objstore::CipherIdentity> {
        Err(s3v_objstore::Error::Invalid(
            "dynamic cipher inspection unavailable".into(),
        ))
    }
}

/// Work permitted by the resource and reader state observed at the start of an indexing visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenWorkerAction {
    SkipClosed,
    Run,
    ReapThenRun,
}

pub struct ObjectMetadata {
    slots: Arc<slots::SlotRuntime>,
    checkpoint_load_wait: Duration,
}

/// One conditional transfer on one successor runtime. Retain this handle until
/// the outcome is known; a new handle is a different private writer attempt.
pub struct WriterTransfer<'a> {
    runtime: &'a slots::SlotRuntime,
    id: IndexId,
    expected: WriterToken,
    successor: String,
    attempt_id: String,
}

impl WriterTransfer<'_> {
    /// Resume after cancellation, an uncertain response or a bounded discovery
    /// pass. Another process cannot attach to the private writer incarnation.
    pub async fn execute(&self) -> Result<WriterToken> {
        self.runtime.transfer_writer(self).await
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderPinOperation {
    Acquire,
    Renew,
    Release,
}

/// Observes completed reader-pin operations after the publication lock is released.
pub trait ReaderPinObserver: Send + Sync {
    fn observe_reader_pin(
        &self,
        operation: ReaderPinOperation,
        publication_lock_wait: Duration,
        root_update: Duration,
    );
}

impl ObjectMetadata {
    pub fn new(
        backend: Arc<dyn ObjectStore>,
        namespace: &str,
        codec: Option<Arc<dyn ObjectCipher>>,
    ) -> Result<Self> {
        let encryption_required = codec.is_some();
        Ok(Self {
            checkpoint_load_wait: Duration::ZERO,
            slots: Arc::new(slots::SlotRuntime::new(
                backend,
                namespace,
                codec,
                encryption_required,
            )?),
        })
    }

    fn slots_mut(&mut self) -> &mut slots::SlotRuntime {
        Arc::get_mut(&mut self.slots).expect("unique builder")
    }

    fn map_slots(mut self, f: impl FnOnce(slots::SlotRuntime) -> slots::SlotRuntime) -> Self {
        let slots = Arc::try_unwrap(self.slots).unwrap_or_else(|_| panic!("unique builder"));
        self.slots = Arc::new(f(slots));
        self
    }

    pub fn with_shared_coordination_operations(
        self,
        operations: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        self.map_slots(|slots| slots.with_shared_operations(operations))
    }

    pub fn with_shared_conditional_budget(
        self,
        budget: &s3v_objstore::ConditionalOperationBudget,
    ) -> Self {
        self.map_slots(|slots| slots.with_shared_conditional_budget(budget))
    }

    pub fn with_shared_immutable_io_budget(self, budget: &ImmutableIoBudget) -> Self {
        self.map_slots(|slots| slots.with_shared_io_budget(budget))
    }
    /// Bound concurrent member checks during compaction within the shared store budgets.
    pub fn with_compaction_receipt_reads(mut self, reads: std::num::NonZeroUsize) -> Self {
        self.slots_mut().compaction_receipt_reads = reads.get();
        self
    }

    /// Limit simultaneous historical receipt proofs across compactions on this runtime.
    /// Mutable receipt reads and the shared immutable store budget retain their own limits.
    pub fn with_historical_membership_reads(mut self, reads: std::num::NonZeroUsize) -> Self {
        self.slots_mut().historical_membership_reads = Some(tokio::sync::Semaphore::new(
            reads.get().min(tokio::sync::Semaphore::MAX_PERMITS),
        ));
        self
    }

    /// Bound the admission wait for historical membership reads during compaction.
    pub fn with_compaction_membership_wait(mut self, wait: Duration) -> Self {
        self.slots_mut().compaction_membership_wait = wait;
        self
    }

    /// Write retirement evidence to authenticated pages selected by the lifecycle root.
    pub fn with_retirement_pages(mut self, enabled: bool) -> Self {
        self.slots_mut().retirement_pages = enabled;
        self
    }

    /// Retain exact immutable receipt membership proofs within a single compaction call.
    pub fn with_compaction_membership_reuse(mut self, enabled: bool) -> Self {
        self.slots_mut().reuse_compaction_membership = enabled;
        self
    }

    /// Keep at most one cut's worth of exact, authenticated membership facts across compactions.
    pub fn with_cross_visit_compaction_proofs(mut self, enabled: bool) -> Self {
        self.slots_mut().cross_visit_proofs = enabled.then(Default::default);
        self
    }

    /// Start grace for already-selected tickets on regular compaction visits.
    pub fn with_prompt_retirement_grace(mut self, enabled: bool) -> Self {
        self.slots_mut().prompt_retirement_grace = enabled;
        self
    }

    /// Experimentally hand the fallback publication mutex to an already waiting append once.
    pub fn with_compaction_append_yield(mut self, enabled: bool) -> Self {
        self.slots_mut().waiting_appends = enabled.then(Default::default);
        self
    }

    /// Overlap the two control checks, then authenticate cut and Root together after yielding.
    pub fn with_overlapping_compaction_resume_reads(mut self, enabled: bool) -> Self {
        self.slots_mut().overlap_compaction_resume_reads = enabled;
        self
    }

    /// Experimental writer delay in the first 200 ms of a matching compaction claim.
    pub fn with_compaction_writer_turn(mut self, duration: Duration) -> Self {
        self.slots_mut().compaction_writer_turn = duration.min(Duration::from_millis(200));
        self
    }

    /// Experimental worker verification for a single local owner publication and one append rebase.
    pub fn with_preverified_owner_receipts(mut self, enabled: bool) -> Self {
        self.slots_mut().preverify_owner_receipts = enabled;
        self
    }

    /// Limit the immutable append chain a preverified worker may follow on its one retry.
    pub fn with_compaction_append_links(mut self, links: u8) -> Self {
        self.slots_mut().compaction_append_links = links.min(5);
        self
    }

    /// Hold the fenced writer's publication turn during a preverified worker's one retry.
    pub fn with_compaction_retry_turn(mut self, enabled: bool) -> Self {
        self.slots_mut().compaction_retry_turn = enabled;
        self
    }

    /// Let the final conditional write validate the predecessor on protected retries.
    pub fn with_retry_predecessor_cas(mut self, enabled: bool) -> Self {
        self.slots_mut().retry_predecessor_cas = enabled;
        self
    }

    /// Discard an obsolete append proposal from its validated control identity.
    pub fn with_append_refresh_identity_precheck(mut self, enabled: bool) -> Self {
        self.slots_mut().append_refresh_identity_precheck = enabled;
        self
    }

    /// Prepare the immutable compaction base before acquiring the fallback publication lock.
    pub fn with_compaction_preload(mut self, enabled: bool) -> Self {
        self.slots_mut().preload_compaction = enabled;
        self
    }

    /// Let an already finalized local append invalidate speculative compaction work early.
    pub fn with_stale_compaction_hint(mut self, enabled: bool) -> Self {
        self.slots_mut().stale_compaction_hint = enabled;
        self
    }

    /// Allow this many optimistic compaction attempts before locking the index across preparation.
    pub fn with_optimistic_compaction_attempts(mut self, attempts: usize) -> Self {
        self.slots_mut().optimistic_compaction_attempts = attempts;
        self
    }

    /// Probe standalone and grouped-member identities concurrently when checking an HTTP request.
    pub fn with_overlapping_receipt_precheck(mut self, enabled: bool) -> Self {
        self.slots_mut().overlap_receipt_precheck = enabled;
        self
    }

    /// Overlap control reads when revalidating a saved publication base under the append guard.
    pub fn with_overlapping_append_reads(mut self, enabled: bool) -> Self {
        self.slots_mut().overlap_append_reads = enabled;
        self
    }

    /// Read the legacy head and current control concurrently during writer discovery.
    pub fn with_overlapping_control_reads(mut self, enabled: bool) -> Self {
        self.slots_mut().overlap_control_reads = enabled;
        self
    }

    /// Use create-only upload and authenticated winner readback for cuts and roots.
    pub fn with_fresh_projections(mut self, enabled: bool) -> Self {
        self.slots_mut().fresh_projections = enabled;
        self
    }

    /// Fetch the selected cut and lifecycle root concurrently for writer discovery.
    pub fn with_overlapping_writer_reads(mut self, enabled: bool) -> Self {
        self.slots_mut().overlap_writer_reads = enabled;
        self
    }

    /// Use the confirmed conditional update version when advancing to committing.
    pub fn with_committing_request_version(mut self, enabled: bool) -> Self {
        self.slots_mut().use_committing_version = enabled;
        self
    }

    /// Retry one pre-transmission encryption CPU refusal on a version-returning committing update.
    pub fn with_committing_cpu_retry(mut self, enabled: bool) -> Self {
        self.slots_mut().retry_committing_cpu = enabled;
        self
    }

    /// Reuse the provider version returned when creating a fresh planned request.
    pub fn with_planned_request_version(mut self, enabled: bool) -> Self {
        self.slots_mut().use_planned_version = enabled;
        self
    }

    /// Retain a verified immutable data slot across one failed append selection.
    pub fn with_verified_retry_slot(mut self, enabled: bool) -> Self {
        self.slots_mut().reuse_retry_slot = enabled;
        self
    }

    /// Use conditional creation before checking the winner of a slot, cut or root transfer.
    pub fn with_create_first_publication(mut self, enabled: bool) -> Self {
        self.slots_mut().create_first = enabled;
        self
    }

    /// Cache the latest published immutable cut and lifecycle root on the active writer runtime.
    pub fn with_published_writer_base_cache(mut self, enabled: bool) -> Self {
        self.slots_mut().published_writer_base_cache = enabled;
        self
    }

    /// Bound concurrent `MemberLocator` conditional writes for grouped slots (`1..=128`, default `64`).
    pub fn with_member_locator_concurrency(mut self, concurrency: usize) -> Self {
        self.slots_mut().member_locator_concurrency = concurrency.clamp(1, 128);
        self
    }

    /// Enable 1-RTT direct-WAL appends with amortized `Control`/`Root` rollups (`Arm A-Collapsed`).
    pub fn with_collapsed_direct_wal(mut self, enabled: bool) -> Self {
        self.slots_mut().collapsed_direct_wal = enabled;
        self
    }

    /// Bound how many unsealed direct-WAL slots accumulate before an amortized rollup (`1..=64`, default `16`).
    pub fn with_collapsed_rollup_interval(mut self, interval: usize) -> Self {
        self.slots_mut().collapsed_rollup_interval = interval.clamp(1, 64);
        self
    }

    /// Decouple amortized `Control`/`Root` rollups from the foreground direct-WAL write path.
    pub fn with_async_collapsed_rollup(mut self, enabled: bool) -> Self {
        self.slots_mut().async_collapsed_rollup = enabled;
        self
    }

    /// Apply production defaults for collapsed direct-WAL and slot publication optimizations.
    pub fn with_production_defaults(self) -> Self {
        self.with_compaction_membership_reuse(true)
            .with_create_first_publication(true)
            .with_planned_request_version(true)
            .with_committing_request_version(true)
            .with_verified_retry_slot(true)
            .with_overlapping_append_reads(true)
            .with_overlapping_writer_reads(true)
            .with_overlapping_control_reads(true)
            .with_overlapping_receipt_precheck(true)
            .with_published_writer_base_cache(true)
            .with_collapsed_direct_wal(true)
            .with_collapsed_rollup_interval(16)
            .with_async_collapsed_rollup(true)
            .with_member_locator_concurrency(64)
    }

    /// Allow checkpoint selection to wait briefly for shared immutable read admission.
    pub fn with_checkpoint_load_wait(mut self, wait: Duration) -> Self {
        self.checkpoint_load_wait = wait;
        self
    }

    pub fn shares_cleanup_io_budget(&self, budget: &ImmutableIoBudget) -> bool {
        self.slots.state.shares_cleanup_io_budget(budget)
    }

    pub fn shares_slot_io_budget(&self, budget: &ImmutableIoBudget) -> bool {
        self.slots.shares_io_budget_with(budget)
    }

    pub fn coordination_operation_budget(&self) -> Arc<tokio::sync::Semaphore> {
        self.slots.state.shared_operation_budget()
    }

    pub fn conditional_budget(&self) -> s3v_objstore::ConditionalOperationBudget {
        self.slots.state.conditional_budget()
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.slots_mut().clock = clock;
        self
    }

    pub fn with_reader_pin_observer(mut self, observer: Arc<dyn ReaderPinObserver>) -> Self {
        self.slots_mut().reader_pin_observer = Some(observer);
        self
    }

    pub fn with_verified_closed_inspector(
        mut self,
        inspector: SharedClosedRetirementInspector,
    ) -> Self {
        self.slots_mut().closed_inspector = Some(inspector);
        self
    }

    pub fn with_checkpoint_retention_inspector(
        mut self,
        inspector: Arc<dyn crate::CheckpointRetentionInspector>,
    ) -> Self {
        self.slots_mut().checkpoint_retention_inspector = Some(inspector);
        self
    }

    pub fn with_spaces_etags(self, enabled: bool) -> Self {
        self.map_slots(|slots| slots.with_spaces_etags(enabled))
    }

    pub fn with_read_backend(self, read_backend: Arc<dyn ObjectStore>) -> Self {
        self.map_slots(|slots| slots.with_read_backend(read_backend))
    }

    pub async fn verify_provider(&self, tenant: &str) -> Result<()> {
        self.slots.state.verify_provider(tenant).await?;
        Ok(())
    }

    /// Check a served tenant for unsupported head objects before accepting traffic.
    pub async fn verify_slot_namespace(&self, tenant: &str) -> Result<()> {
        self.slots.verify_slot_namespace(tenant).await
    }

    pub async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
        self.slots.create_index(id, schema).await
    }

    pub async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
        self.slots.schema(id).await
    }

    /// Read the established runtime-owned attempt and schema from one verified cut.
    /// Claiming or transferring a writer remains a separate operation on a miss.
    pub async fn publication_writer_schema(
        &self,
        id: &IndexId,
        owner: &str,
        predecessor: Option<&WriterToken>,
    ) -> Result<Option<(WriterToken, IndexSchema)>> {
        crate::index(id)?;
        crate::identifier(owner)?;
        let expected_epoch = if let Some(p) = predecessor {
            crate::identifier(&p.owner)?;
            if p.epoch == 0 || p.owner == owner {
                return Err(CommitError::Invalid(
                    "invalid assigned writer transition".into(),
                ));
            }
            Some(p.epoch.checked_add(1).ok_or(CommitError::Fenced)?)
        } else {
            None
        };
        self.slots
            .publication_writer_schema(id, owner, expected_epoch)
            .await
    }

    pub async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        self.slots.ensure_api_writer(id, owner).await
    }

    /// Activate the assigned epoch or reuse this process's own selected fence.
    pub async fn assigned_api_writer(
        &self,
        id: &IndexId,
        expected: &WriterToken,
        successor: &str,
    ) -> Result<WriterToken> {
        crate::index(id)?;
        crate::identifier(&expected.owner)?;
        crate::identifier(successor)?;
        if expected.epoch == 0 || expected.owner == successor {
            return Err(CommitError::Invalid(
                "invalid assigned writer transition".into(),
            ));
        }
        tokio::time::timeout(
            Duration::from_secs(30),
            self.slots.assigned_api_writer(id, expected, successor),
        )
        .await
        .map_err(|_| CommitError::UnknownOutcome)?
    }

    pub async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        self.slots.claim_writer(id, owner).await
    }

    pub async fn claim_writer_for_fence_epoch(
        &self,
        id: &IndexId,
        owner: &str,
        fence_epoch: u64,
    ) -> Result<WriterToken> {
        self.slots
            .claim_writer_for_fence_epoch(id, owner, fence_epoch)
            .await
    }

    pub async fn claim_writer_for_lease_fence(
        &self,
        id: &IndexId,
        fence_epoch: u64,
        lease_owner: &str,
        lease_epoch: u64,
    ) -> Result<WriterToken> {
        self.slots
            .claim_writer_for_lease_fence(id, fence_epoch, lease_owner, lease_epoch)
            .await
    }

    /// Prepare a transfer on its successor process. Construction performs no I/O.
    /// After loss of that process, the ownership authority must reconcile the
    /// allocation and authorize a fresh fenced claim on the replacement.
    pub fn writer_transfer(
        &self,
        id: &IndexId,
        expected: &WriterToken,
        successor: &str,
    ) -> Result<WriterTransfer<'_>> {
        crate::index(id)?;
        crate::identifier(&expected.owner)?;
        crate::identifier(successor)?;
        if expected.epoch == 0 || successor == expected.owner {
            return Err(CommitError::Invalid(
                "transfer requires a positive epoch and different successor owner".into(),
            ));
        }
        Ok(WriterTransfer {
            runtime: &self.slots,
            id: id.clone(),
            expected: expected.clone(),
            successor: successor.into(),
            attempt_id: uuid::Uuid::new_v4().to_string(),
        })
    }

    pub async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.slots.lookup_request(id, request_id, digest).await
    }

    /// A cheap negative check for a previously validated append. A positive
    /// result always authenticates the receipt against selected membership.
    pub async fn lookup_before_append(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.slots
            .lookup_before_append(id, request_id, digest)
            .await
    }

    /// Read the selected outcome of a singleton or grouped HTTP request.
    /// A selected Committing request is verified without writing a receipt.
    pub async fn lookup_request_receipt(
        &self,
        id: &IndexId,
        request_id: &str,
    ) -> Result<Option<CommitToken>> {
        self.slots
            .lookup_request_receipt(id, request_id, None)
            .await
    }

    pub async fn commit_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
    ) -> Result<CommitToken> {
        self.slots.commit_slot_arc(id, writer, batch, digest).await
    }

    /// Commit a solo slot write whose `request_id` was freshly minted by the server.
    pub async fn commit_slot_fresh(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
    ) -> Result<CommitToken> {
        self.slots
            .commit_slot_fresh_arc(id, writer, batch, digest)
            .await
    }

    /// Commit a fixed-width (`g4_<uuid>`) grouped batch backed by external MemberLocators.
    pub async fn commit_grouped_manifest_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        members: &[(&str, usize)],
    ) -> Result<CommitToken> {
        self.slots
            .commit_grouped_manifest_slot(id, writer, batch, digest, members)
            .await
    }

    /// Commit a `g4_<uuid>` grouped batch whose member request IDs are freshly minted server UUIDs.
    pub async fn commit_grouped_manifest_slot_fresh_members(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        members: &[(&str, usize)],
    ) -> Result<CommitToken> {
        self.slots
            .commit_grouped_manifest_slot_fresh_members(id, writer, batch, digest, members)
            .await
    }

    pub async fn read_writer_lease(&self, id: &IndexId) -> Result<Option<crate::WriterLease>> {
        self.slots.claims.read_writer_lease(id).await
    }

    pub async fn read_active_writer_lease(
        &self,
        id: &IndexId,
    ) -> Result<Option<crate::WriterLease>> {
        let lease = self.slots.claims.read_writer_lease(id).await?;
        let now_ms = self.slots.clock.now_ms()?;
        Ok(lease.filter(|l| l.expires_at_ms > now_ms))
    }

    pub async fn acquire_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        endpoint: &str,
        ttl: Duration,
    ) -> Result<crate::WriterLease> {
        let now_ms = self.slots.clock.now_ms()?;
        let ttl_ms = u64::try_from(ttl.as_millis())
            .map_err(|_| CommitError::Invalid("writer lease TTL overflow".into()))?;
        self.slots
            .claims
            .acquire_writer_lease(id, owner, endpoint, now_ms, ttl_ms)
            .await
    }

    pub async fn renew_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        epoch: u64,
        endpoint: &str,
        ttl: Duration,
    ) -> Result<crate::WriterLease> {
        let now_ms = self.slots.clock.now_ms()?;
        let ttl_ms = u64::try_from(ttl.as_millis())
            .map_err(|_| CommitError::Invalid("writer lease TTL overflow".into()))?;
        self.slots
            .claims
            .renew_writer_lease(id, owner, epoch, endpoint, now_ms, ttl_ms)
            .await
    }

    pub async fn release_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        epoch: u64,
    ) -> Result<crate::WriterLease> {
        self.slots
            .claims
            .release_writer_lease(id, owner, epoch)
            .await
    }

    pub async fn takeover_expired_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        endpoint: &str,
        ttl: Duration,
    ) -> Result<crate::WriterLease> {
        let now_ms = self.slots.clock.now_ms()?;
        let ttl_ms = u64::try_from(ttl.as_millis())
            .map_err(|_| CommitError::Invalid("writer lease TTL overflow".into()))?;
        self.slots
            .claims
            .takeover_expired_writer_lease(id, owner, endpoint, now_ms, ttl_ms)
            .await
    }

    pub async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        self.slots.snapshot(id).await
    }

    pub async fn publish_manifest(
        &self,
        request: PublishManifestRequest<'_>,
    ) -> Result<ManifestRef> {
        self.slots.publish_manifest(request).await
    }

    pub async fn seed_bulk_manifest(
        &self,
        request: SeedBulkManifestRequest<'_>,
    ) -> Result<ManifestRef> {
        self.slots.seed_bulk_manifest(request).await
    }

    pub async fn retire_resource(&self, id: &IndexId) -> Result<ResourceRetirement> {
        self.slots.retire_resource(id).await
    }

    pub async fn resource_retirement(&self, id: &IndexId) -> Result<Option<ResourceRetirement>> {
        self.slots.resource_retirement(id).await
    }

    pub async fn open_worker_action(
        &self,
        id: &IndexId,
        precheck_readers: bool,
    ) -> Result<OpenWorkerAction> {
        self.slots
            .read(id, |state| {
                if state.resource_retirement.is_some() {
                    return Ok(OpenWorkerAction::SkipClosed);
                }
                let has_reader = !precheck_readers
                    || state.lifecycle.pins.values().any(|slot| {
                        slot.live
                            .as_ref()
                            .is_some_and(|pin| pin.kind == PinKind::Reader)
                    });
                Ok(if has_reader {
                    OpenWorkerAction::ReapThenRun
                } else {
                    OpenWorkerAction::Run
                })
            })
            .await
    }

    pub async fn retired_lifecycle_view(&self, id: &IndexId) -> Result<LifecycleView> {
        self.slots.retired_lifecycle_view(id).await
    }

    pub async fn retire_closed_wal(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        self.slots
            .retire_closed_wal(id, ticket_id, expected_revision)
            .await
    }

    pub async fn retire_closed_manifests(
        &self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        self.slots.retire_closed_manifests(request).await
    }

    /// A proposal is compared with a fresh plan from the explicitly attached graph
    /// inspector. It is never accepted as an assertion of verified authority itself.
    pub async fn retire_verified_closed(
        &self,
        proposal: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        self.slots.retire_verified_closed(proposal).await
    }

    pub async fn reap_expired_readers(&self, id: &IndexId) -> Result<usize> {
        self.slots.reap_expired_readers(id).await
    }

    pub async fn advance_retirement_ticket(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_next: usize,
    ) -> Result<()> {
        self.slots
            .advance_retirement_ticket(id, ticket_id, expected_next)
            .await
    }

    pub async fn advance_retirement_ticket_to(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_next: usize,
        next_object: usize,
    ) -> Result<()> {
        self.slots
            .advance_retirement_ticket_to(id, ticket_id, expected_next, next_object)
            .await
    }

    pub async fn compact_index(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        self.slots
            .compact_index(id, ticket_id, expected_revision)
            .await
    }

    pub async fn compact_scheduled(
        &self,
        id: &IndexId,
        expected_revision: u64,
    ) -> Result<Option<RetirementTicket>> {
        self.slots
            .compact_scheduled(id, expected_revision, None)
            .await
    }

    /// Rehearse final selection on a local, independently fenced writer sharing the backend.
    pub async fn compact_scheduled_on_owner(
        &self,
        id: &IndexId,
        expected_revision: u64,
        writer: &Self,
    ) -> Result<Option<RetirementTicket>> {
        if !self.slots.state.shares_local_backend(&writer.slots.state) {
            return Err(CommitError::Invalid(
                "compaction owner backing store mismatch".into(),
            ));
        }
        Box::pin(
            self.slots
                .compact_scheduled(id, expected_revision, Some(&writer.slots)),
        )
        .await
    }

    pub async fn compact_current(&self, id: &IndexId, ticket_id: &str) -> Result<RetirementTicket> {
        self.slots.compact_current(id, ticket_id).await
    }

    pub async fn retire_manifests(
        &self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        self.slots.retire_manifests(request, false).await
    }

    pub async fn retire_manifests_with_wal_priority(
        &self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        self.slots.retire_manifests(request, true).await
    }

    pub async fn retirement_ticket(
        &self,
        id: &IndexId,
        ticket_id: &str,
    ) -> Result<RetirementTicket> {
        self.slots.retirement_ticket(id, ticket_id).await
    }

    pub async fn complete_retirement_ticket(&self, id: &IndexId, ticket_id: &str) -> Result<()> {
        self.slots.complete_retirement_ticket(id, ticket_id).await
    }

    pub async fn job(&self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        self.slots.job(id, job_id).await
    }

    pub async fn enqueue_job(&self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        self.slots.enqueue_job(id, job_id).await
    }

    pub async fn enqueue_scheduled_job(
        &self,
        id: &IndexId,
        job_id: &str,
        expected_generation: u64,
    ) -> Result<JobRecord> {
        self.slots
            .enqueue_scheduled_job(id, job_id, expected_generation)
            .await
    }

    pub async fn claim_job(
        &self,
        id: &IndexId,
        job_id: &str,
        owner: &str,
        ttl: Duration,
    ) -> Result<ClaimedJob> {
        self.slots.claim_job(id, job_id, owner, ttl).await
    }

    pub async fn publish_job_manifest(
        &self,
        token: &JobToken,
        manifest: &ManifestRef,
    ) -> Result<ManifestRef> {
        self.slots
            .publish_job_manifest(token, manifest, self.checkpoint_load_wait)
            .await
    }

    pub async fn fail_job(&self, token: &JobToken, failure: JobFailure) -> Result<JobRecord> {
        self.slots.fail_job(token, failure).await
    }

    pub async fn acquire_pin(
        &self,
        id: &IndexId,
        pin_id: &str,
        kind: PinKind,
        ttl: Duration,
    ) -> Result<SnapshotPin> {
        self.slots.acquire_pin(id, pin_id, kind, ttl).await
    }

    pub async fn renew_pin(&self, token: &PinToken, ttl: Duration) -> Result<PinToken> {
        self.slots.renew_pin(token, ttl).await
    }

    pub async fn validate_pin(&self, token: &PinToken) -> Result<()> {
        self.slots.validate_pin(token).await
    }

    pub async fn release_pin(&self, token: &PinToken) -> Result<()> {
        self.slots.release_pin(token).await
    }

    /// Observe ticket eligibility and remaining work on the same selected lifecycle state.
    pub async fn lifecycle_retirement_inventory(
        &self,
        id: &IndexId,
    ) -> Result<(LifecycleView, crate::RetirementInventory)> {
        self.slots.lifecycle_retirement_inventory(id).await
    }

    pub async fn compaction_planning_view(&self, id: &IndexId) -> Result<LifecycleView> {
        self.slots.compaction_planning_view(id).await
    }

    pub async fn lifecycle_view(&self, id: &IndexId) -> Result<LifecycleView> {
        self.slots.lifecycle_view(id).await
    }

    /// Return one exact Root and its complete selected membership for read-only
    /// closure planning. The retired-view semantics also permit observing an
    /// already closed resource, but never create or advance retirement state.
    pub async fn slot_closure(&self, id: &IndexId) -> Result<SlotClosureObservation> {
        self.slots.slot_closure(id).await
    }

    /// Read a durable native-slot capture through its immutable archive. This
    /// is not a restore authorization or proof of provider retention policy.
    pub async fn read_slot_recovery(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> Result<SlotRecoveryCapture> {
        self.slots.read_recovery(id, point_id).await
    }

    /// Capture an authenticated slot observation and advertise its immutable
    /// archive in the same Root transition that establishes the hold.
    /// Immutable upload loss remains a staged/orphan object, never authority.
    pub async fn capture_slot_recovery(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> Result<SlotRecoveryCapture> {
        Box::pin(self.slots.capture_recovery(id, point_id)).await
    }

    /// Release a Root-owned hold. Released archives and cumulative accounting
    /// remain durable for history replay; this does not delete provider objects.
    pub async fn release_slot_recovery(&self, id: &IndexId, point_id: &str) -> Result<()> {
        self.slots.release_recovery(id, point_id).await
    }

    /// Read a verified complete set of native-slot resources and request history.
    pub async fn inventory_slot_resources(
        &self,
        tenant: &str,
    ) -> Result<Vec<SlotInventoryResource>> {
        let slots = &self.slots;
        let deadline = slots.inventory_deadline()?;
        let mut budget = SlotInventoryUsage::default();
        slots
            .verify_metadata(tenant, deadline, &mut budget)
            .await
            .map_err(sanitize_inventory_error)
    }

    /// One explicitly continued page. Raw after names carry no authorization;
    /// composition-layer token verification must precede this call.
    pub async fn inventory_slot_resource_page(
        &self,
        tenant: &str,
        after: Option<&str>,
        deadline: u64,
        usage: SlotInventoryUsage,
    ) -> Result<SlotInventoryPage<SlotInventoryResource>> {
        let slots = &self.slots;
        let mut usage = usage;
        slots
            .inventory_resource_page(tenant, after, deadline, &mut usage)
            .await
            .map_err(sanitize_inventory_error)
    }

    /// Complete physical evidence for one native index. Orphan uploads are
    /// observations only; this neither creates holds nor authorizes deletion.
    pub async fn inventory_slot_physical(&self, id: &IndexId) -> Result<SlotPhysicalInventory> {
        let slots = &self.slots;
        let deadline = slots.inventory_deadline()?;
        self.inventory_slot_physical_with_usage(id, deadline, SlotInventoryUsage::default())
            .await
    }

    /// Continue a bounded physical read with the same absolute deadline and
    /// cumulative usage. Expired or exhausted input cannot start a fresh walk.
    pub async fn inventory_slot_physical_with_usage(
        &self,
        id: &IndexId,
        deadline: u64,
        mut usage: SlotInventoryUsage,
    ) -> Result<SlotPhysicalInventory> {
        let slots = &self.slots;
        slots
            .inventory_physical(id, deadline, &mut usage)
            .await
            .map_err(sanitize_inventory_error)
    }

    pub fn inventory_slot_deadline(&self) -> Result<u64> {
        self.slots.inventory_deadline()
    }

    pub fn inventory_clock(&self) -> Result<u64> {
        self.slots.inventory_clock()
    }

    pub async fn inventory_slot_requests(&self, id: &IndexId) -> Result<Vec<SlotInventoryRequest>> {
        let slots = &self.slots;
        let deadline = slots.inventory_deadline()?;
        let mut budget = SlotInventoryUsage::default();
        let first = slots
            .inventory_requests(id, deadline, &mut budget)
            .await
            .map_err(sanitize_inventory_error)?;
        let second = slots
            .inventory_requests(id, deadline, &mut budget)
            .await
            .map_err(sanitize_inventory_error)?;
        if first != second {
            return Err(CommitError::GenerationConflict);
        }
        Ok(first)
    }

    pub fn clock_now_ms(&self) -> Result<u64> {
        self.slots.clock.now_ms()
    }

    /// Stamp a selected ticket on first observation and preserve its durable deadline.
    /// A zero result is reserved for an already completed ticket.
    pub async fn retirement_grace(&self, id: &IndexId, ticket_id: &str) -> Result<u64> {
        self.slots.initialize_retirement_grace(id, ticket_id).await
    }

    pub async fn await_retirement_grace(&self, id: &IndexId, ticket_id: &str) -> Result<u64> {
        let deadline = self.retirement_grace(id, ticket_id).await?;
        if deadline == 0 {
            return Ok(0);
        }
        let now = self.clock_now_ms()?;
        if now >= deadline {
            return Ok(deadline);
        }
        tokio::time::sleep(Duration::from_millis(deadline - now)).await;
        if self.clock_now_ms()? >= deadline {
            Ok(deadline)
        } else {
            Err(CommitError::GenerationConflict)
        }
    }

    pub async fn ensure_deletion_allowed(&self, id: &IndexId) -> Result<()> {
        self.slots.ensure_deletion_allowed(id).await
    }
}
