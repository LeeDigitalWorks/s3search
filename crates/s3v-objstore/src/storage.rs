//! Bounded immutable object access. See docs/reference/storage.md for ownership assumptions.
use crate::{Error, ObjectCipher, Result};
use async_trait::async_trait;
use bytes::Bytes;
#[cfg(test)]
use object_store::{ObjectMeta, PutOptions};
use object_store::{ObjectStore, ObjectStoreExt, local::LocalFileSystem, path::Path};
use s3v_proto::{IndexId, IndexSchema, ObjectRef};
use std::{cell::RefCell, sync::Arc, time::Duration};
use tokio::sync::Semaphore;

mod admission_trace;
use admission_trace::{AdmissionTrace, Tracked};
pub use admission_trace::{
    CheckpointAdmissionSample, IoOwner, Refusal as AdmissionRefusal, cpu_owner_label,
    current_io_owner, with_io_owner, with_read_io_scope,
};
mod budget;
use budget::{
    ActiveAcquireError, ActiveIoWait, ActivePermit, AdmittedRawReadList, CheckpointWalReserve,
    ImmutableIoWaitObservation, KeyLocks, OwnedActivePermit, PendingPermit, TenantIoFairness,
};
pub use budget::{
    ImmutableIoBudget, ImmutableIoWaitOutcome, current_io_contention_tracker,
    with_io_contention_tracker, with_optional_io_contention_tracker,
};
mod ciphertext_cache;
pub use ciphertext_cache::CheckpointDiskCacheLimits;
mod hedge;
pub use hedge::HedgeOutcome;
use hedge::{ImmutableHedgePolicy, MIN_IMMUTABLE_HEDGE_DELAY};
mod ops;
#[allow(unused_imports)]
pub use ops::PrefixListingPage;
pub(crate) mod physical_io;
pub use physical_io::{
    PhysicalIoObserver, is_physical_io_observer_active, with_physical_io_observer,
};
mod s3;
pub use s3::S3Config;
#[cfg(test)]
use s3::s3_endpoint;

#[derive(Default)]
struct IoContextTls {
    current: IoContext,
    /// LIFO stack of `(swapped_mask, previous_values)` pushed by `DropEnterGuard` right before
    /// an inner future drops and popped by `DropRestoreGuard` right after it drops.
    drop_saved: Vec<(u8, IoContext)>,
}

thread_local! {
    static ACTIVE_IO_CONTEXT: RefCell<IoContextTls> = RefCell::new(IoContextTls::default());
}

pub(super) fn with_active_io_context<R>(f: impl FnOnce(&IoContext) -> R) -> Option<R> {
    ACTIVE_IO_CONTEXT
        .try_with(|tls| f(&tls.borrow().current))
        .ok()
}

struct PollScopeGuard<'a> {
    overrides: &'a mut IoContext,
    mask: u8,
}

impl<'a> PollScopeGuard<'a> {
    fn enter(overrides: &'a mut IoContext) -> Self {
        let mask = ACTIVE_IO_CONTEXT
            .try_with(|tls| overrides.swap_overrides_into(&mut tls.borrow_mut().current))
            .unwrap_or(0);
        Self { overrides, mask }
    }
}

impl Drop for PollScopeGuard<'_> {
    fn drop(&mut self) {
        if self.mask != 0 {
            let _ = ACTIVE_IO_CONTEXT.try_with(|tls| {
                IoContext::restore_swapped_fields(
                    &mut tls.borrow_mut().current,
                    self.overrides,
                    self.mask,
                );
            });
        }
    }
}

struct DropEnterGuard {
    overrides: IoContext,
    active: bool,
}

impl Drop for DropEnterGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = ACTIVE_IO_CONTEXT.try_with(|tls| {
                let mut tls = tls.borrow_mut();
                let mask = self.overrides.swap_overrides_into(&mut tls.current);
                let saved = std::mem::take(&mut self.overrides);
                tls.drop_saved.push((mask, saved));
            });
        }
    }
}

struct DropRestoreGuard {
    active: bool,
}

impl Drop for DropRestoreGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = ACTIVE_IO_CONTEXT.try_with(|tls| {
                let mut tls = tls.borrow_mut();
                if let Some((mask, mut saved)) = tls.drop_saved.pop()
                    && mask != 0
                {
                    IoContext::restore_swapped_fields(&mut tls.current, &mut saved, mask);
                }
            });
        }
    }
}

pub(super) async fn scope_io_context<T, F: Future<Output = T>>(
    overrides: IoContext,
    future: F,
) -> T {
    if overrides.is_empty() {
        return future.await;
    }
    let needs_drop = std::mem::needs_drop::<F>();
    let _restore_guard = DropRestoreGuard { active: needs_drop };
    let mut future = std::pin::pin!(future);
    let mut enter_guard = DropEnterGuard {
        overrides,
        active: needs_drop,
    };
    std::future::poll_fn(|cx| {
        let _poll_guard = PollScopeGuard::enter(&mut enter_guard.overrides);
        future.as_mut().poll(cx)
    })
    .await
}

fn current_snapshot_pending_wait() -> Option<Duration> {
    with_active_io_context(|ctx| ctx.snapshot_pending_wait).flatten()
}

/// Allow snapshot selection to wait briefly per immutable GET for shared pending
/// capacity. Foreground and checkpoint callers share the same bounded waiters.
pub fn with_snapshot_pending_wait<T>(
    wait: Duration,
    future: impl Future<Output = T>,
) -> impl Future<Output = T> {
    let overrides = if wait.is_zero() {
        IoContext::default()
    } else {
        IoContext {
            snapshot_pending_wait: Some(wait),
            ..Default::default()
        }
    };
    scope_io_context(overrides, future)
}

/// Limit reserved admission to canonical WAL slots read by this checkpoint job.
pub async fn with_checkpoint_build_index<T>(id: &IndexId, build: impl Future<Output = T>) -> T {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_SCOPE: AtomicU64 = AtomicU64::new(1);
    let scope = NEXT_SCOPE.fetch_add(1, Ordering::Relaxed);
    scope_io_context(
        IoContext {
            checkpoint_build: Some((id.clone(), scope)),
            ..Default::default()
        },
        build,
    )
    .await
}

/// True only inside the currently executing build of this exact index.
pub fn building_checkpoint_for(id: &IndexId) -> bool {
    with_active_io_context(|ctx| {
        ctx.checkpoint_build
            .as_ref()
            .is_some_and(|(builder, _)| builder == id)
    })
    .unwrap_or(false)
}

/// Correlate scheduled retirement reads and optionally share the checkpoint admission waiter.
pub async fn with_wal_retirement_index<T>(
    id: &IndexId,
    bounded: bool,
    run: impl Future<Output = T>,
) -> T {
    scope_io_context(
        IoContext {
            wal_retirement: Some((id.clone(), bounded)),
            ..Default::default()
        },
        run,
    )
    .await
}

/// One process-local identity for all Root operations polled by a traced retirement visit.
pub async fn trace_retirement_visit<T>(run: impl Future<Output = T>) -> T {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_VISIT: AtomicU64 = AtomicU64::new(1);
    let visit = NEXT_VISIT.fetch_add(1, Ordering::Relaxed);
    scope_io_context(
        IoContext {
            retirement_visit_id: Some(visit),
            ..Default::default()
        },
        run,
    )
    .await
}

pub fn retirement_visit_id() -> Option<u64> {
    with_active_io_context(|ctx| ctx.retirement_visit_id).flatten()
}

pub fn bounded_wal_retirement(id: &IndexId) -> bool {
    with_active_io_context(|ctx| {
        ctx.wal_retirement
            .as_ref()
            .is_some_and(|(index, bounded)| index == id && *bounded)
    })
    .unwrap_or(false)
}

/// Try fresh conditional updates after a lost scheduled-retirement release race.
pub async fn with_fenced_retirement_release<T>(run: impl Future<Output = T>) -> T {
    scope_io_context(
        IoContext {
            fenced_retirement_release: true,
            ..Default::default()
        },
        run,
    )
    .await
}

pub fn fenced_retirement_release() -> bool {
    with_active_io_context(|ctx| ctx.fenced_retirement_release).unwrap_or(false)
}

/// Explicit captured storage I/O context for safe propagation across spawned tasks.
///
/// Prevents silent drops of ambient storage deadlines, owner tags, or checkpoint and
/// retirement admission hints when work crosses `tokio::spawn` boundaries.
/// Returns the explicit ambient tenant key set via [`with_io_tenant`], if any.
pub fn current_io_tenant() -> Option<Arc<str>> {
    with_active_io_context(|ctx| ctx.tenant_io_key.clone()).flatten()
}

/// Scopes foreground immutable I/O operations to `tenant` for per-tenant fairness.
pub fn with_io_tenant<T>(
    tenant: Arc<str>,
    future: impl Future<Output = T>,
) -> impl Future<Output = T> {
    scope_io_context(
        IoContext {
            tenant_io_key: Some(tenant),
            ..Default::default()
        },
        future,
    )
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IoContext {
    pub owner: Option<IoOwner>,
    pub read_scope: Option<u64>,
    pub snapshot_pending_wait: Option<Duration>,
    pub checkpoint_build: Option<(IndexId, u64)>,
    pub wal_retirement: Option<(IndexId, bool)>,
    pub retirement_visit_id: Option<u64>,
    pub fenced_retirement_release: bool,
    pub tenant_io_key: Option<Arc<str>>,
}

impl IoContext {
    fn is_empty(&self) -> bool {
        self.owner.is_none()
            && self.read_scope.is_none()
            && self.snapshot_pending_wait.is_none()
            && self.checkpoint_build.is_none()
            && self.wal_retirement.is_none()
            && self.retirement_visit_id.is_none()
            && !self.fenced_retirement_release
            && self.tenant_io_key.is_none()
    }

    fn swap_overrides_into(&mut self, target: &mut IoContext) -> u8 {
        let mut mask = 0u8;
        if self.owner.is_some() {
            std::mem::swap(&mut target.owner, &mut self.owner);
            mask |= 1 << 0;
        }
        if self.read_scope.is_some() {
            std::mem::swap(&mut target.read_scope, &mut self.read_scope);
            mask |= 1 << 1;
        }
        if self.snapshot_pending_wait.is_some() {
            std::mem::swap(
                &mut target.snapshot_pending_wait,
                &mut self.snapshot_pending_wait,
            );
            mask |= 1 << 2;
        }
        if self.checkpoint_build.is_some() {
            std::mem::swap(&mut target.checkpoint_build, &mut self.checkpoint_build);
            mask |= 1 << 3;
        }
        if self.wal_retirement.is_some() {
            std::mem::swap(&mut target.wal_retirement, &mut self.wal_retirement);
            mask |= 1 << 4;
        }
        if self.retirement_visit_id.is_some() {
            std::mem::swap(
                &mut target.retirement_visit_id,
                &mut self.retirement_visit_id,
            );
            mask |= 1 << 5;
        }
        if self.fenced_retirement_release {
            std::mem::swap(
                &mut target.fenced_retirement_release,
                &mut self.fenced_retirement_release,
            );
            mask |= 1 << 6;
        }
        if self.tenant_io_key.is_some() {
            std::mem::swap(&mut target.tenant_io_key, &mut self.tenant_io_key);
            mask |= 1 << 7;
        }
        mask
    }

    fn restore_swapped_fields(target: &mut IoContext, saved: &mut IoContext, mask: u8) {
        if mask & (1 << 0) != 0 {
            std::mem::swap(&mut target.owner, &mut saved.owner);
        }
        if mask & (1 << 1) != 0 {
            std::mem::swap(&mut target.read_scope, &mut saved.read_scope);
        }
        if mask & (1 << 2) != 0 {
            std::mem::swap(
                &mut target.snapshot_pending_wait,
                &mut saved.snapshot_pending_wait,
            );
        }
        if mask & (1 << 3) != 0 {
            std::mem::swap(&mut target.checkpoint_build, &mut saved.checkpoint_build);
        }
        if mask & (1 << 4) != 0 {
            std::mem::swap(&mut target.wal_retirement, &mut saved.wal_retirement);
        }
        if mask & (1 << 5) != 0 {
            std::mem::swap(
                &mut target.retirement_visit_id,
                &mut saved.retirement_visit_id,
            );
        }
        if mask & (1 << 6) != 0 {
            std::mem::swap(
                &mut target.fenced_retirement_release,
                &mut saved.fenced_retirement_release,
            );
        }
        if mask & (1 << 7) != 0 {
            std::mem::swap(&mut target.tenant_io_key, &mut saved.tenant_io_key);
        }
    }

    /// Captures the active storage I/O context from the current polling thread.
    pub fn capture() -> Self {
        with_active_io_context(Clone::clone).unwrap_or_default()
    }

    /// Executes `future` with all populated fields of this [`IoContext`] explicitly scoped.
    ///
    /// Unspecified fields are never frozen on first poll: they continue to inherit the current
    /// polling task's ambient context across subsequent polls and cancellation destructors.
    pub fn scope<T>(
        self,
        future: impl Future<Output = T> + Send,
    ) -> impl Future<Output = T> + Send {
        scope_io_context(self, future)
    }
}

type HeaderInspector = fn(&[u8]) -> Result<crate::CipherIdentity>;

pub use s3v_format::layout::{ENVELOPE_HEADER_BYTES, MAX_OBJECT_BYTES, checksum};

/// Minimum object age before an unreferenced object may be reclaimed as an orphan.
/// Strictly exceeds `RECLAIM_GRACE_MS` (360,001 ms) + max lease + clock skew.
pub const ORPHAN_GRACE_MS: u64 = 1_800_000;
pub const ORPHAN_GRACE: Duration = Duration::from_millis(ORPHAN_GRACE_MS);

const _: () = assert!(ORPHAN_GRACE_MS > s3v_proto::RECLAIM_GRACE_MS);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrphanKind {
    Immutable,
    RequestRecord,
    RequestMember,
}

/// Authoritative proof required by `ObjectStoreBlob::delete_orphan`.
#[derive(Clone, Debug)]
pub struct VerifiedOrphanProof {
    index: IndexId,
    schema: IndexSchema,
    namespace: String,
    slot_control_revision: u64,
    key: String,
    last_modified_ms: u64,
    now_ms: u64,
    group_request_key: Option<String>,
}

impl VerifiedOrphanProof {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        index: IndexId,
        schema: IndexSchema,
        namespace: impl Into<String>,
        slot_control_revision: u64,
        key: impl Into<String>,
        last_modified_ms: u64,
        now_ms: u64,
        group_request_key: Option<String>,
    ) -> Result<Self> {
        let namespace = namespace.into();
        let key = key.into();
        s3v_format::layout::validate_index_id(&index)?;
        s3v_format::layout::validate_coordination_namespace(&namespace)?;
        let (_, kind) = validate_orphan_key(&index, &namespace, &key)?;
        if now_ms < last_modified_ms || now_ms - last_modified_ms < ORPHAN_GRACE_MS {
            return Err(Error::Invalid(
                "orphan object age is below ORPHAN_GRACE".into(),
            ));
        }
        if kind == OrphanKind::RequestMember {
            let group_key = group_request_key.as_deref().ok_or_else(|| {
                Error::Invalid("member locator orphan proof requires group request key".into())
            })?;
            let (_, group_kind) = validate_orphan_key(&index, &namespace, group_key)?;
            if group_kind != OrphanKind::RequestRecord {
                return Err(Error::Invalid("invalid orphan group request scope".into()));
            }
        }
        Ok(Self {
            index,
            schema,
            namespace,
            slot_control_revision,
            key,
            last_modified_ms,
            now_ms,
            group_request_key,
        })
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn slot_control_revision(&self) -> u64 {
        self.slot_control_revision
    }
}

fn validate_orphan_key(id: &IndexId, namespace: &str, key: &str) -> Result<(Path, OrphanKind)> {
    s3v_format::layout::validate_index_id(id)?;
    s3v_format::layout::validate_coordination_namespace(namespace)?;
    let path = checked_path(key)?;
    let immutable_prefix = format!("v1/tenants/{}/indexes/{}/", id.tenant, id.index);
    if let Some(rel) = key.strip_prefix(&immutable_prefix) {
        if rel.starts_with("wal/") || rel.starts_with("checkpoints/") {
            return Ok((path, OrphanKind::Immutable));
        }
        return Err(Error::Invalid(
            "orphan deletion key outside reclaimable prefix".into(),
        ));
    }
    if s3v_format::layout::valid_coordination_context(id, key) {
        let req_prefix = format!(
            "s3search-coordination/v1/{namespace}/{}/requests/{}/",
            id.tenant, id.index
        );
        let member_prefix = format!(
            "s3search-coordination/v1/{namespace}/{}/request-members/{}/",
            id.tenant, id.index
        );
        if key.starts_with(&req_prefix) {
            return Ok((path, OrphanKind::RequestRecord));
        }
        if key.starts_with(&member_prefix) {
            return Ok((path, OrphanKind::RequestMember));
        }
    }
    Err(Error::Invalid(
        "orphan deletion key outside index scope".into(),
    ))
}

/// Result of uploading an immutable object, optionally carrying a detached `S3SE`
/// range descriptor for zero-RTT cold encrypted range reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UploadedObject {
    pub reference: ObjectRef,
    pub range_descriptor: Option<s3v_format::EnvelopeRangeDescriptor>,
}

/// Target object reference plus an optional persisted `S3SE` range descriptor and
/// its provenance.
#[derive(Clone, Copy, Debug)]
pub struct PlaintextRangeTarget<'a> {
    pub reference: &'a ObjectRef,
    pub descriptor: Option<&'a s3v_format::EnvelopeRangeDescriptor>,
    pub descriptor_provenance: crate::RangeDescriptorProvenance,
}

impl<'a> PlaintextRangeTarget<'a> {
    /// Target an object without a detached range descriptor.
    pub const fn new(reference: &'a ObjectRef) -> Self {
        Self {
            reference,
            descriptor: None,
            descriptor_provenance: crate::RangeDescriptorProvenance::UnverifiedCaller,
        }
    }

    /// Target a protected checkpoint object with an optional descriptor read from
    /// authenticated checkpoint metadata (such as an encrypted `L1PartitionDir`).
    pub const fn with_checkpoint_descriptor(
        reference: &'a ObjectRef,
        descriptor: Option<&'a s3v_format::EnvelopeRangeDescriptor>,
    ) -> Self {
        let descriptor_provenance = if descriptor.is_some() {
            crate::RangeDescriptorProvenance::AuthenticatedCheckpoint
        } else {
            crate::RangeDescriptorProvenance::UnverifiedCaller
        };
        Self {
            reference,
            descriptor,
            descriptor_provenance,
        }
    }

    /// Target an object with a caller-supplied descriptor that was not authenticated
    /// via checkpoint metadata; requires an independently verified header digest.
    pub const fn with_unverified_descriptor(
        reference: &'a ObjectRef,
        descriptor: &'a s3v_format::EnvelopeRangeDescriptor,
    ) -> Self {
        Self {
            reference,
            descriptor: Some(descriptor),
            descriptor_provenance: crate::RangeDescriptorProvenance::UnverifiedCaller,
        }
    }
}

#[async_trait]
pub trait BlobStore: Send + Sync {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef>;
    /// Upload an immutable object and capture its detached `S3SE` range descriptor when
    /// encrypted storage is active.
    async fn put_with_range_descriptor(&self, key: &str, bytes: Bytes) -> Result<UploadedObject> {
        let reference = self.put(key, bytes).await?;
        Ok(UploadedObject {
            reference,
            range_descriptor: None,
        })
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes>;
    /// Read validated plaintext slices for the requested byte `ranges` within `reference`.
    ///
    /// Whole-object [`BlobStore::get`] verifies full ciphertext `reference.sha256`.
    /// `get_plaintext_ranges` verifies local NVMe residents against their recorded
    /// `stored_bytes` and `header_sha256` (or full-blob checksum on legacy fallback); on
    /// cold remote sparse reads, it authenticates `(tenant, index, reference.key,
    /// reference.bytes)` via `S3SE` wrapped-key AAD, encoded size validation, and
    /// per-chunk AES-256-GCM MACs without downloading the full object to recompute
    /// `reference.sha256`.
    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        s3v_format::layout::validate_plaintext_ranges(ranges)?;
        let plaintext = self.get(reference).await?;
        Ok(s3v_format::layout::slice_plaintext_ranges(
            &plaintext, ranges,
        )?)
    }
    /// Read validated plaintext slices using an optional persisted `S3SE` range descriptor.
    ///
    /// Fails closed when a descriptor is supplied for a store that does not support
    /// descriptor verification; delegates to [`Self::get_plaintext_ranges`] when
    /// `target.descriptor` is `None`.
    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        if target.descriptor.is_some() {
            return Err(Error::Corrupt(
                "range descriptor supplied for unsupported blob store".into(),
            ));
        }
        self.get_plaintext_ranges(target.reference, ranges).await
    }
    /// Maximum concurrent `get_plaintext_ranges` batches safe for a single caller to
    /// run in parallel without self-exhausting configured I/O or cipher admission limits.
    fn max_concurrent_range_batches(&self) -> usize {
        4
    }
    /// Prepare one exact immutable representation before reserving physical bytes.
    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        checked_path(key)?;
        let encoded = encode_envelope(&payload)?;
        Ok(PreparedBlob::new(key, payload, encoded))
    }
    /// Legacy adapters retain their put contract; encrypted adapters override this.
    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        let expected = encode_envelope(&prepared.payload)?;
        if expected != prepared.encoded
            || prepared.reference.sha256 != checksum(&expected)
            || prepared.reference.bytes != expected.len() as u64
        {
            return Err(Error::Invalid(
                "prepared object is incompatible with this adapter".into(),
            ));
        }
        let actual = self.put(&prepared.reference.key, prepared.payload).await?;
        if actual != prepared.reference {
            return Err(Error::Corrupt("prepared upload identity changed".into()));
        }
        Ok(actual)
    }
    /// Publish a prepared object and capture its detached `S3SE` range descriptor when
    /// encrypted storage is active.
    async fn put_prepared_with_range_descriptor(
        &self,
        prepared: PreparedBlob,
    ) -> Result<UploadedObject> {
        let reference = self.put_prepared(prepared).await?;
        Ok(UploadedObject {
            reference,
            range_descriptor: None,
        })
    }
    /// Only an authoritative retirement ticket may authorize this operation.
    /// Missing objects reconcile a prior successful deletion.
    async fn delete(&self, _id: &IndexId, _reference: &ObjectRef) -> Result<()> {
        Err(Error::Invalid(
            "deletion unsupported by this storage adapter".into(),
        ))
    }
    /// Evict any cached unwrapped cipher keys scoped to `tenant`.
    fn evict_tenant_cipher_cache(&self, _tenant: &str) {}
}

/// Holds the exact ciphertext, cancellation-safe pending admission, and
/// original preparation deadline. It does not retain the adapter's writer lock.
/// Callers must drop this with their request if reservation or publication fails.
pub struct PreparedBlob {
    reference: ObjectRef,
    payload: Bytes,
    encoded: Bytes,
    owner: Option<uuid::Uuid>,
    deadline: Option<tokio::time::Instant>,
    _admission: Option<Tracked<PendingPermit>>,
}
impl PreparedBlob {
    /// Construct an unattached legacy prepared value. Live adapter values carry private ownership.
    #[doc(hidden)]
    pub fn new(key: &str, payload: Bytes, encoded: Bytes) -> Self {
        Self {
            reference: ObjectRef {
                key: key.into(),
                sha256: checksum(&encoded),
                bytes: encoded.len() as u64,
            },
            payload,
            encoded,
            owner: None,
            deadline: None,
            _admission: None,
        }
    }
    #[doc(hidden)]
    pub fn payload(&self) -> &Bytes {
        &self.payload
    }
    pub fn reference(&self) -> &ObjectRef {
        &self.reference
    }
    pub fn encoded(&self) -> &Bytes {
        &self.encoded
    }
}

/// Narrow observation boundary; fixed-cardinality retention belongs to the caller.
pub trait StorageObserver: Send + Sync {
    fn observe_checkpoint_upload(&self, bytes: u64);
    fn observe_checkpoint_storage_read(&self, source: &'static str, bytes: u64);

    fn observe_checkpoint_disk_cache(&self, _operation: &'static str, _outcome: &'static str) {}
    fn set_checkpoint_disk_cache_gauge(&self, _kind: &'static str, _value: u64) {}
    fn observe_disk_cache_write(
        &self,
        _mode: &'static str,
        _bytes: u64,
        _writeback: std::time::Duration,
    ) {
    }
    fn set_disk_cache_dirty_bytes(&self, _bytes: u64) {}
    fn observe_disk_cache_fadvise(&self, _operation: &'static str, _bytes: u64, _ok: bool) {}
    fn observe_disk_cache_insert_bypass(&self, _reason: &'static str) {}
    fn observe_immutable_hedge(&self, _outcome: HedgeOutcome) {}

    /// Observe only local active-permit acquisition, not provider execution or
    /// nonblocking pending-admission rejection. Implementations keep the labels
    /// bounded and must not make this callback part of authorization or fencing.
    fn observe_immutable_io_active_wait(
        &self,
        _outcome: ImmutableIoWaitOutcome,
        _elapsed: Duration,
    ) {
    }
}

/// Accounting for actual encoded object-read bytes. It is deliberately separate
/// from provider-size listings and grants no read, publication, or delete scope.
pub trait StorageReadObserver: Send + Sync {
    fn observe_storage_read(&self, key: &str, bytes: u64) -> Result<()>;
}

pub struct ObjectStoreBlob {
    backend: Arc<dyn ObjectStore>,
    foreground_backend: Option<Arc<dyn ObjectStore>>,
    conditional_backend: Arc<dyn ObjectStore>,
    conditional_blobs: bool,
    spaces_etags: bool,
    permits: Arc<Semaphore>,
    admission: Arc<Semaphore>,
    background_pending: Option<Arc<Semaphore>>,
    query_pending: Option<Arc<Semaphore>>,
    tenant_fairness: Option<Arc<TenantIoFairness>>,
    checkpoint_pending: Option<Arc<CheckpointWalReserve>>,
    snapshot_waiters: Arc<Semaphore>,
    checkpoint_waiter: Option<Arc<Semaphore>>,
    io_capacity: (usize, usize),
    raw_read_sharing: bool,
    admission_trace: AdmissionTrace,
    wait_observation: Arc<ImmutableIoWaitObservation>,
    // Serializes preparation and final same-key preflight/put per object key within
    // this adapter. Returned prepared values retain neither this lock nor an active
    // permit. Direct puts serialize both phases; publication and deletion acquire
    // the active permit first. Cross-process identity ownership is the caller's
    // responsibility, because Spaces conditional PUT is not assumed.
    writes: Arc<KeyLocks>,
    timeout: Duration,
    immutable_get_hedge: Option<Duration>,
    hedge_policy: Arc<ImmutableHedgePolicy>,
    owner: uuid::Uuid,
    codec: Option<Arc<dyn ObjectCipher>>,
    inspect: Option<HeaderInspector>,
    metrics: Option<Arc<dyn StorageObserver>>,
    read_observer: Option<Arc<dyn StorageReadObserver>>,
    checkpoint_disk: Option<Arc<ciphertext_cache::CiphertextCache>>,
    disk_concurrency: usize,
    disk_persistent: bool,
}

impl ObjectStoreBlob {
    /// Time budget for a single object operation, including admission.
    pub fn operation_timeout(&self) -> Duration {
        self.timeout
    }

    /// Configured pending immutable-I/O admission capacity across active and queued calls.
    pub fn pending_capacity(&self) -> usize {
        self.io_capacity.1
    }

    fn used_io(&self) -> (usize, usize) {
        let available = self.admission.available_permits()
            + self
                .checkpoint_pending
                .as_ref()
                .map_or(0, |reserve| reserve.permit.available_permits());
        (
            self.io_capacity.1 - available,
            self.io_capacity.0 - self.permits.available_permits(),
        )
    }

    fn record_admission_refusal(&self) {
        self.admission_trace.refused(|| self.used_io());
    }

    fn pending_capacity_error(&self) -> Error {
        self.record_admission_refusal();
        Error::Capacity("storage pending operation limit".into())
    }

    /// A nonblocking cache-index hint, not a verified disk or checksum read.
    /// It may be false while the index is contended or its mutex is poisoned.
    pub fn checkpoint_cached_on_disk(&self, reference: &ObjectRef) -> bool {
        self.checkpoint_disk
            .as_ref()
            .is_some_and(|cache| cache.contains(reference))
    }

    /// Wait for currently occupied cache-disk permits. Concurrent new work is
    /// not quiesced; callers with concurrent producers need their own fencing.
    pub async fn checkpoint_disk_cache_idle(&self) {
        if let Some(cache) = &self.checkpoint_disk {
            cache.idle().await;
        }
    }

    pub async fn probe(&self, key: &Path) -> Result<()> {
        if !self.raw_read_sharing {
            return self
                .backend
                .head(key)
                .await
                .map(|_| ())
                .map_err(|_| Error::Dependency("object readiness check failed".into()));
        }
        let _pending = self
            .try_pending_admission()
            .map_err(|_| Error::Dependency("object readiness check failed".into()))?;
        // Readiness already has a one-second outer deadline. Bound acquisition
        // by that same duration; its caller still bounds the complete probe.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        let _active = self
            .acquire_raw_active_at(Some(deadline))
            .await
            .map_err(|error| {
                error.into_error(|| Error::Dependency("object readiness check failed".into()))
            })?;
        self.backend
            .head(key)
            .await
            .map(|_| ())
            .map_err(|_| Error::Dependency("object readiness check failed".into()))
    }

    /// Native mutation backends disable application-layer replay and redirects.
    /// Fresh HTTP/1 connections avoid replay on a reused idle connection at the
    /// cost of connection reuse; this does not attest remote quiescence after a
    /// timeout.
    /// Install tenant-aware provider adapters while retaining this provider's ETag policy.
    pub fn with_routed_backends(
        mut self,
        reads: Arc<dyn ObjectStore>,
        conditional: Arc<dyn ObjectStore>,
    ) -> Self {
        self.backend = reads;
        self.foreground_backend = None;
        self.conditional_backend = conditional;
        self
    }

    pub fn read_backend(&self) -> Arc<dyn ObjectStore> {
        self.backend.clone()
    }

    pub fn conditional_backend(&self) -> Arc<dyn ObjectStore> {
        self.conditional_backend.clone()
    }

    /// Return raw native-inventory metadata with the same lazy stream contract.
    /// Opted-in ownership takes active and pending admission once and transfers
    /// owned guards to that stream. The caller's existing inventory deadline
    /// bounds acquisition and stream consumption. Its cancellation of a pending
    /// acquisition is cancelled waiting, not a separate local deadline result.
    /// This does not wrap conditional GET/CAS/decryption or any delete path.
    pub async fn inventory_list_with_offset(
        &self,
        prefix: Option<&Path>,
        after: &Path,
    ) -> Result<futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>>
    {
        if !self.raw_read_sharing {
            return Ok(self.conditional_backend().list_with_offset(prefix, after));
        }
        let pending = self.try_pending_admission()?;
        let active = self.acquire_raw_active_at(None).await.map_err(|error| {
            error.into_error(|| Error::Dependency("native inventory acquisition deadline".into()))
        })?;
        let stream = self.conditional_backend().list_with_offset(prefix, after);
        Ok(Box::pin(AdmittedRawReadList {
            stream,
            _active: active,
            _pending: pending,
        }))
    }

    pub fn uses_spaces_etags(&self) -> bool {
        self.spaces_etags
    }

    /// Observe one top-level acquisition through the operation's original absolute
    /// deadline. Cancellation records only local waiting; nested provider helpers
    /// reuse the returned permit and do not create another wait observation.
    async fn acquire_active_at(
        &self,
        deadline: tokio::time::Instant,
    ) -> std::result::Result<ActivePermit<'_>, ActiveAcquireError> {
        let acquiring = self.admission_trace.acquiring_active();
        let wait = ActiveIoWait::new(&self.wait_observation);
        let tenant_guard = match &self.tenant_fairness {
            Some(fairness) => match fairness.acquire_active_at(Some(deadline)).await {
                Ok(guard) => guard,
                Err(error) => {
                    wait.finish(match error {
                        ActiveAcquireError::Deadline | ActiveAcquireError::TenantCapacity => {
                            ImmutableIoWaitOutcome::Deadline
                        }
                        ActiveAcquireError::Closed => ImmutableIoWaitOutcome::Closed,
                    });
                    return Err(error);
                }
            },
            None => None,
        };
        match tokio::time::timeout_at(deadline, self.permits.acquire()).await {
            Ok(Ok(permit)) => {
                wait.finish(ImmutableIoWaitOutcome::Acquired);
                Ok(ActivePermit {
                    _global: AdmissionTrace::acquired(permit, acquiring),
                    _tenant: tenant_guard,
                })
            }
            Ok(Err(_)) => {
                wait.finish(ImmutableIoWaitOutcome::Closed);
                Err(ActiveAcquireError::Closed)
            }
            Err(_) => {
                wait.finish(ImmutableIoWaitOutcome::Deadline);
                Err(ActiveAcquireError::Deadline)
            }
        }
    }

    /// Raw-read acquisition uses the configured owner's shared owned-permit
    /// helper; this adapter adds neither another pool nor another observation.
    async fn acquire_raw_active_at(
        &self,
        deadline: Option<tokio::time::Instant>,
    ) -> std::result::Result<OwnedActivePermit, ActiveAcquireError> {
        self.io_budget().acquire_owned_active_at(deadline).await
    }

    pub fn new(backend: Arc<dyn ObjectStore>) -> Self {
        let io_budget = ImmutableIoBudget::default();
        Self {
            conditional_backend: Arc::clone(&backend),
            foreground_backend: None,
            conditional_blobs: false,
            spaces_etags: false,
            backend,
            permits: io_budget.active_owner(),
            admission: io_budget.pending_owner(),
            background_pending: io_budget.background_pending.clone(),
            query_pending: io_budget.query_pending.clone(),
            tenant_fairness: io_budget.tenant_fairness.clone(),
            checkpoint_pending: io_budget.checkpoint_pending.clone(),
            snapshot_waiters: io_budget.snapshot_waiters.clone(),
            checkpoint_waiter: io_budget.checkpoint_waiter.clone(),
            io_capacity: io_budget.capacity(),
            raw_read_sharing: io_budget.includes_raw_reads(),
            admission_trace: io_budget.admission_trace.clone(),
            wait_observation: io_budget.wait_observation.clone(),
            writes: Arc::new(KeyLocks::default()),
            timeout: Duration::from_secs(10),
            immutable_get_hedge: None,
            hedge_policy: Arc::new(ImmutableHedgePolicy::default()),
            owner: uuid::Uuid::new_v4(),
            codec: None,
            inspect: None,
            metrics: None,
            read_observer: None,
            checkpoint_disk: None,
            disk_concurrency: ciphertext_cache::DEFAULT_DISK_CONCURRENCY,
            disk_persistent: false,
        }
    }

    pub fn with_limits(
        backend: Arc<dyn ObjectStore>,
        concurrency: usize,
        timeout: Duration,
    ) -> Result<Self> {
        if concurrency == 0
            || concurrency > 256
            || timeout.is_zero()
            || timeout > Duration::from_secs(60)
        {
            return Err(Error::Invalid(
                "storage concurrency must be 1..=256 and deadline 0..=60 seconds".into(),
            ));
        }
        let io_budget = ImmutableIoBudget::with_concurrency(concurrency)?;
        Ok(Self {
            conditional_backend: Arc::clone(&backend),
            foreground_backend: None,
            conditional_blobs: false,
            spaces_etags: false,
            backend,
            permits: io_budget.active_owner(),
            admission: io_budget.pending_owner(),
            background_pending: io_budget.background_pending.clone(),
            query_pending: io_budget.query_pending.clone(),
            tenant_fairness: io_budget.tenant_fairness.clone(),
            checkpoint_pending: io_budget.checkpoint_pending.clone(),
            snapshot_waiters: io_budget.snapshot_waiters.clone(),
            checkpoint_waiter: io_budget.checkpoint_waiter.clone(),
            io_capacity: io_budget.capacity(),
            raw_read_sharing: io_budget.includes_raw_reads(),
            admission_trace: io_budget.admission_trace.clone(),
            wait_observation: io_budget.wait_observation.clone(),
            writes: Arc::new(KeyLocks::default()),
            timeout,
            immutable_get_hedge: None,
            hedge_policy: Arc::new(ImmutableHedgePolicy::default()),
            owner: uuid::Uuid::new_v4(),
            codec: None,
            inspect: None,
            metrics: None,
            read_observer: None,
            checkpoint_disk: None,
            disk_concurrency: ciphertext_cache::DEFAULT_DISK_CONCURRENCY,
            disk_persistent: false,
        })
    }

    pub fn io_budget(&self) -> ImmutableIoBudget {
        ImmutableIoBudget {
            active: self.permits.clone(),
            pending: self.admission.clone(),
            background_pending: self.background_pending.clone(),
            query_pending: self.query_pending.clone(),
            tenant_fairness: self.tenant_fairness.clone(),
            checkpoint_pending: self.checkpoint_pending.clone(),
            snapshot_waiters: self.snapshot_waiters.clone(),
            checkpoint_waiter: self.checkpoint_waiter.clone(),
            capacity: self.io_capacity,
            raw_read_sharing: self.raw_read_sharing,
            admission_trace: self.admission_trace.clone(),
            wait_observation: self.wait_observation.clone(),
        }
    }

    /// Share immutable-I/O permits, configured capacity, raw-read policy and
    /// weak acquisition observation, retaining each adapter's identity, writer
    /// serialization, deadline and cryptographic configuration.
    pub fn with_shared_io_budget(mut self, budget: &ImmutableIoBudget) -> Self {
        self.permits = budget.active_owner();
        self.admission = budget.pending_owner();
        self.background_pending = budget.background_pending.clone();
        self.query_pending = budget.query_pending.clone();
        self.tenant_fairness = budget.tenant_fairness.clone();
        self.checkpoint_pending = budget.checkpoint_pending.clone();
        self.snapshot_waiters = budget.snapshot_waiters.clone();
        self.checkpoint_waiter = budget.checkpoint_waiter.clone();
        self.io_capacity = budget.capacity();
        self.raw_read_sharing = budget.includes_raw_reads();
        self.admission_trace = budget.admission_trace.clone();
        self.wait_observation = budget.wait_observation.clone();
        self
    }

    /// Evict cached unwrapped cipher keys scoped to `tenant`.
    pub fn evict_tenant_cipher_cache(&self, tenant: &str) {
        if let Some(codec) = &self.codec {
            codec.evict_tenant(tenant);
        }
    }

    pub fn shares_io_budget(&self, budget: &ImmutableIoBudget) -> bool {
        Arc::ptr_eq(&self.permits, &budget.active) && Arc::ptr_eq(&self.admission, &budget.pending)
    }

    pub fn with_conditional_blobs(mut self) -> Self {
        self.conditional_blobs = true;
        self
    }

    /// Issue a bounded speculative second GET after `delay` (clamped >= 20 ms) when a
    /// foreground immutable object GET exceeds tail latency, capped strictly by a token
    /// bucket, slowdown cooldown, and spare `max_immutable_io` active permits.
    pub fn with_immutable_get_hedge(mut self, delay: Option<Duration>) -> Self {
        self.immutable_get_hedge = delay
            .filter(|d| !d.is_zero())
            .map(|d| d.max(MIN_IMMUTABLE_HEDGE_DELAY));
        self
    }

    pub fn with_checkpoint_disk_cache_concurrency(mut self, concurrency: usize) -> Self {
        self.disk_concurrency = concurrency.clamp(1, ciphertext_cache::MAX_DISK_CONCURRENCY);
        self
    }

    pub fn with_checkpoint_disk_cache_persistent(mut self, persistent: bool) -> Self {
        self.disk_persistent = persistent;
        self
    }

    pub fn with_encryption<C>(mut self, codec: Arc<C>) -> Self
    where
        C: ObjectCipher + 'static,
    {
        self.inspect = Some(C::inspect);
        self.codec = Some(codec);
        self
    }

    /// Retain header inspection for read-only recovery even without an encryption profile.
    /// This neither enables encrypted reads/writes nor supplies any key material.
    pub fn with_ciphertext_inspection<C>(mut self) -> Self
    where
        C: ObjectCipher,
    {
        self.inspect = Some(C::inspect);
        self
    }

    pub fn with_metrics<M>(mut self, metrics: Arc<M>) -> Self
    where
        M: StorageObserver + 'static,
    {
        let metrics: Arc<dyn StorageObserver> = metrics;
        if let Some(cache) = &self.checkpoint_disk {
            cache.attach_observer(metrics.clone());
        }
        self.metrics = Some(metrics);
        self
    }

    pub fn with_storage_read_observer<O>(mut self, observer: Arc<O>) -> Self
    where
        O: StorageReadObserver + 'static,
    {
        self.read_observer = Some(observer);
        self
    }

    /// Fork read configuration for a bounded observation passthrough. Active and
    /// pending permits stay shared with the parent; no additional observation pool
    /// is created. No durable writer, conditional predecessor, or deletion guard
    /// is copied as authority.
    pub fn for_inventory(&self) -> Self {
        Self {
            backend: self.backend.clone(),
            foreground_backend: self.foreground_backend.clone(),
            conditional_backend: self.conditional_backend.clone(),
            conditional_blobs: self.conditional_blobs,
            spaces_etags: self.spaces_etags,
            permits: self.permits.clone(),
            admission: self.admission.clone(),
            background_pending: self.background_pending.clone(),
            query_pending: self.query_pending.clone(),
            tenant_fairness: self.tenant_fairness.clone(),
            checkpoint_pending: self.checkpoint_pending.clone(),
            snapshot_waiters: self.snapshot_waiters.clone(),
            checkpoint_waiter: self.checkpoint_waiter.clone(),
            io_capacity: self.io_capacity,
            raw_read_sharing: self.raw_read_sharing,
            admission_trace: self.admission_trace.clone(),
            wait_observation: self.wait_observation.clone(),
            writes: self.writes.clone(),
            timeout: self.timeout,
            immutable_get_hedge: self.immutable_get_hedge,
            hedge_policy: self.hedge_policy.clone(),
            owner: uuid::Uuid::new_v4(),
            codec: self.codec.clone(),
            inspect: self.inspect,
            metrics: self.metrics.clone(),
            read_observer: None,
            checkpoint_disk: self.checkpoint_disk.clone(),
            disk_concurrency: self.disk_concurrency,
            disk_persistent: self.disk_persistent,
        }
    }

    pub fn inventory_cipher(&self) -> Option<Arc<dyn ObjectCipher>> {
        self.codec.clone()
    }

    pub fn with_checkpoint_disk_cache(self, root: &std::path::Path) -> Result<Self> {
        self.with_checkpoint_disk_cache_limits(
            root,
            ciphertext_cache::CheckpointDiskCacheLimits::default(),
        )
    }

    /// Use one Pod-wide ciphertext cache and disk operation budget across bucket adapters.
    /// Each adapter still authenticates reads with its own codec and object context.
    pub fn with_shared_checkpoint_disk_cache(mut self, owner: &Self) -> Result<Self> {
        if self.codec.is_none() {
            return Err(Error::Invalid(
                "checkpoint disk cache requires encrypted storage".into(),
            ));
        }
        self.checkpoint_disk = Some(owner.checkpoint_disk.clone().ok_or_else(|| {
            Error::Invalid("shared checkpoint disk cache is not configured".into())
        })?);
        Ok(self)
    }

    pub fn with_checkpoint_disk_cache_limits(
        mut self,
        root: &std::path::Path,
        limits: CheckpointDiskCacheLimits,
    ) -> Result<Self> {
        if self.codec.is_none() {
            return Err(Error::Invalid(
                "checkpoint disk cache requires encrypted storage".into(),
            ));
        }
        if limits.capacity_bytes == 0 {
            return Err(Error::Invalid(
                "checkpoint disk cache capacity must be positive".into(),
            ));
        }
        self.checkpoint_disk = Some(
            ciphertext_cache::CiphertextCache::new_with_options(
                root,
                limits,
                self.metrics.clone(),
                self.disk_concurrency,
                self.disk_persistent,
            )
            .map_err(|_| {
                Error::Invalid("unable to create checkpoint disk cache directory".into())
            })?,
        );
        Ok(self)
    }

    fn observe_upload(&self, reference: &ObjectRef) {
        if let Some(metrics) = &self.metrics
            && reference.key.split('/').nth(5) == Some("checkpoints")
        {
            metrics.observe_checkpoint_upload(reference.bytes);
        }
    }

    pub fn local(root: impl AsRef<std::path::Path>) -> Result<Self> {
        let root = std::fs::canonicalize(root)
            .map_err(|_| Error::Invalid("local object root unavailable".into()))?;
        let backend = LocalFileSystem::new_with_prefix(&root).map_err(dependency)?;
        Ok(Self::new(Arc::new(backend)))
    }
}

pub(crate) fn deletion_path(id: &IndexId, reference: &ObjectRef) -> Result<Path> {
    s3v_format::layout::scoped_retirement_path(id, reference).map_err(Error::from)
}

pub(crate) fn checked_path(key: &str) -> Result<Path> {
    s3v_format::layout::checked_path(key).map_err(Error::from)
}

fn dependency(error: object_store::Error) -> Error {
    // SDK error text can contain URL/credentials. Preserve category without logging it.
    let category = match &error {
        object_store::Error::NotFound { .. } => "not_found",
        object_store::Error::PermissionDenied { .. } => "permission_denied",
        object_store::Error::Unauthenticated { .. } => "unauthenticated",
        object_store::Error::NotSupported { .. } => "not_supported",
        _ => "backend_error",
    };
    Error::ObjectStorage {
        category,
        source: error,
    }
}

fn encryption_context(key: &str) -> Result<s3v_format::layout::ScopedContext> {
    s3v_format::layout::encryption_context(key).map_err(Error::from)
}

pub fn encode_envelope(payload: &[u8]) -> Result<Bytes> {
    s3v_format::layout::encode_envelope(payload).map_err(Error::from)
}

pub fn decode_envelope(encoded: Bytes) -> Result<Bytes> {
    s3v_format::layout::decode_envelope(encoded).map_err(Error::from)
}

#[cfg(test)]
mod tests;
