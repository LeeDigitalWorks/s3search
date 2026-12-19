//! Bounded single-object coordination. Conditional writes have no SDK retries.
use crate::provider_timing::{ProviderCall, ProviderTimer};
use crate::{Error, ImmutableIoBudget, ObjectCipher, Result};
use bytes::{Bytes, BytesMut};
use futures::TryStreamExt;
use object_store::{
    ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutResult, UpdateVersion, path::Path,
};
use s3v_format::layout::{CoordinationKind, ScopedContext};
use s3v_proto::{IndexId, MAX_BATCH_BYTES};
use std::{sync::Arc, time::Duration};

const DEADLINE: Duration = Duration::from_secs(5);
const MAX_READ_BYTES: usize = s3v_format::layout::MAX_OBJECT_BYTES;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConditionalOperation {
    Read,
    Write,
}

impl ConditionalOperation {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConditionalAdmissionRejection {
    Capacity,
    Closed,
}

impl ConditionalAdmissionRejection {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Capacity => "capacity",
            Self::Closed => "closed",
        }
    }
}

/// Conditional-only rejection observation, composed independently of blob
/// storage observers. Implementations must keep its labels cardinality-bounded.
pub trait ConditionalOperationObserver: Send + Sync {
    fn observe_conditional_admission_rejection(
        &self,
        operation: ConditionalOperation,
        reason: ConditionalAdmissionRejection,
    );
}

#[derive(Default)]
struct ConditionalOperationObservation {
    // Weak observation avoids a Budget -> Metrics -> Collector -> Budget cycle.
    observer: std::sync::RwLock<Option<std::sync::Weak<dyn ConditionalOperationObserver>>>,
}

impl std::fmt::Debug for ConditionalOperationObservation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ConditionalOperationObservation")
    }
}

impl ConditionalOperationObservation {
    fn attach<O>(&self, observer: &Arc<O>)
    where
        O: ConditionalOperationObserver + 'static,
    {
        let observer: Arc<dyn ConditionalOperationObserver> = observer.clone();
        if let Ok(mut attached) = self.observer.write() {
            *attached = Some(Arc::downgrade(&observer));
        }
    }

    fn observer(&self) -> Option<Arc<dyn ConditionalOperationObserver>> {
        self.observer.read().ok()?.as_ref()?.upgrade()
    }
}

/// One conditional admission owner and its shared rejection observation.
/// Cloning shares both; it neither adds capacity nor merges immutable-I/O
/// ownership. The semaphore grants no CAS predecessor or lifecycle authority.
#[derive(Clone, Debug)]
pub struct ConditionalOperationBudget {
    operations: Arc<tokio::sync::Semaphore>,
    observation: Arc<ConditionalOperationObservation>,
}

impl Default for ConditionalOperationBudget {
    fn default() -> Self {
        Self {
            operations: Arc::new(tokio::sync::Semaphore::new(64)),
            observation: Arc::new(ConditionalOperationObservation::default()),
        }
    }
}

impl ConditionalOperationBudget {
    /// Wrap an existing owner with fresh, unattributed observation. Use full
    /// budget propagation to preserve observation established by registration.
    pub fn from_shared_operations(operations: Arc<tokio::sync::Semaphore>) -> Self {
        Self {
            operations,
            observation: Arc::new(ConditionalOperationObservation::default()),
        }
    }

    pub fn operations(&self) -> &Arc<tokio::sync::Semaphore> {
        &self.operations
    }

    /// Both capability ownership and the observation allocation must be shared.
    /// Raw semaphore-only compatibility does not share rejection observation.
    pub fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.operations, &other.operations)
            && Arc::ptr_eq(&self.observation, &other.observation)
    }

    /// Attach only at explicit composition; standalone owners stay unobserved.
    pub fn attach_observer<O>(&self, observer: &Arc<O>)
    where
        O: ConditionalOperationObserver + 'static,
    {
        self.observation.attach(observer);
    }

    fn try_acquire(
        &self,
        operation: ConditionalOperation,
    ) -> Result<tokio::sync::SemaphorePermit<'_>> {
        match self.operations.try_acquire() {
            Ok(permit) => Ok(permit),
            Err(error) => {
                let reason = match error {
                    tokio::sync::TryAcquireError::NoPermits => {
                        ConditionalAdmissionRejection::Capacity
                    }
                    tokio::sync::TryAcquireError::Closed => ConditionalAdmissionRejection::Closed,
                };
                if let Some(observer) = self.observation.observer() {
                    observer.observe_conditional_admission_rejection(operation, reason);
                }
                // Preserve the established consumer-visible capacity error.
                Err(Error::Capacity("object coordination operations".into()))
            }
        }
    }
}

pub struct ConditionalState {
    backend: Arc<dyn ObjectStore>,
    read_backend: Arc<dyn ObjectStore>,
    namespace: String,
    codec: Option<Arc<dyn ObjectCipher>>,
    operations: ConditionalOperationBudget,
    // Only the attached startup-probe DELETE uses this owner. An unattached
    // standalone probe retains its legacy raw cleanup admission. Conditional
    // GET/CAS/decryption and the raw-read sharing policy remain separate.
    cleanup_io: Option<ImmutableIoBudget>,
    spaces_etags: bool,
}

pub struct Versioned {
    pub bytes: Bytes,
    version: UpdateVersion,
    nonce: [u8; 16],
}

enum WriteEvidence {
    Reply {
        result: PutResult,
        bytes: Bytes,
        nonce: [u8; 16],
    },
    Reconciled(Versioned),
}

#[derive(Clone, Debug)]
pub struct PreparedConditionalWrite {
    context: ScopedContext,
    nonce: [u8; 16],
    bytes: Bytes,
    encoded: Bytes,
}

impl Versioned {
    /// Require the same provider version, authenticated publication nonce and body.
    pub fn same_revision(&self, other: &Self) -> bool {
        self.version.e_tag == other.version.e_tag
            && self.version.version == other.version.version
            && self.nonce == other.nonce
            && self.bytes == other.bytes
    }
}

fn conditional_etag(etag: Option<&str>, spaces: bool) -> Result<String> {
    let etag = etag
        .filter(|tag| !tag.is_empty() && *tag != "*")
        .ok_or_else(|| Error::Corrupt("missing coordination ETag".into()))?;
    if !spaces {
        return Ok(etag.into());
    }
    // Spaces returns a quoted ETag but requires the unquoted token for PUT If-Match.
    let token = etag
        .strip_prefix('"')
        .and_then(|tag| tag.strip_suffix('"'))
        .unwrap_or(etag);
    if token.is_empty()
        || !token
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() || byte == b'-')
    {
        return Err(Error::Corrupt("invalid Spaces coordination ETag".into()));
    }
    Ok(token.into())
}

impl ConditionalState {
    /// Local coordinators may share a prepared update only within the same backing store and namespace.
    pub fn shares_local_backend(&self, other: &Self) -> bool {
        self.namespace == other.namespace && Arc::ptr_eq(&self.backend, &other.backend)
    }

    pub fn new<C>(
        backend: Arc<dyn ObjectStore>,
        namespace: &str,
        codec: Option<Arc<C>>,
    ) -> Result<Self>
    where
        C: ObjectCipher + 'static,
    {
        s3v_format::layout::validate_coordination_namespace(namespace).map_err(Error::from)?;
        Ok(Self {
            read_backend: Arc::clone(&backend),
            backend,
            namespace: namespace.into(),
            codec: codec.map(|codec| codec as Arc<dyn ObjectCipher>),
            operations: ConditionalOperationBudget::default(),
            cleanup_io: None,
            spaces_etags: false,
        })
    }

    /// Replace this component's owner without changing admission or deadlines.
    /// Composition is responsible for the owner's scope and capacity.
    pub fn with_shared_operations(mut self, operations: Arc<tokio::sync::Semaphore>) -> Self {
        // This raw compatibility path shares permits, not the previous owner's
        // observation. Full propagation requires sharing the complete budget.
        self.operations = ConditionalOperationBudget::from_shared_operations(operations);
        self
    }

    /// Share the existing owner and its rejection observation without changing
    /// admission or permit lifetimes. Immutable-I/O ownership remains separate.
    pub fn with_shared_conditional_budget(mut self, budget: &ConditionalOperationBudget) -> Self {
        self.operations = budget.clone();
        self
    }

    /// Clone the operation owner only. This grants no CAS predecessor, object
    /// publication, cryptographic key, lifecycle, or deletion authority.
    pub fn shared_operation_budget(&self) -> Arc<tokio::sync::Semaphore> {
        self.operations.operations().clone()
    }

    pub fn conditional_budget(&self) -> ConditionalOperationBudget {
        self.operations.clone()
    }

    /// Share immutable-I/O ownership only for the internal startup-probe DELETE.
    /// Raw-read selection elsewhere in this budget does not govern cleanup.
    pub fn with_cleanup_io_budget(mut self, budget: &ImmutableIoBudget) -> Self {
        self.cleanup_io = Some(budget.clone());
        self
    }

    pub fn shares_cleanup_io_budget(&self, budget: &ImmutableIoBudget) -> bool {
        self.cleanup_io
            .as_ref()
            .is_some_and(|current| current.shares_with(budget))
    }

    /// Route unconditional coordination GETs through a separate backend (for
    /// example, a read client with SDK retries) while keeping conditional
    /// writes, deletes, and backend identity on the non-retrying `backend`.
    pub fn with_read_backend(mut self, read_backend: Arc<dyn ObjectStore>) -> Self {
        self.read_backend = read_backend;
        self
    }

    pub fn read_backend(&self) -> Arc<dyn ObjectStore> {
        Arc::clone(&self.read_backend)
    }

    pub fn with_spaces_etags(mut self, enabled: bool) -> Self {
        self.spaces_etags = enabled;
        self
    }

    fn location(&self, id: &IndexId, kind: &'static str) -> Result<(Path, ScopedContext)> {
        let kind = CoordinationKind::parse(kind)
            .ok_or_else(|| Error::Invalid("invalid object coordination identity".into()))?;
        let context = s3v_format::layout::coordination_context(&self.namespace, id, kind)
            .map_err(Error::from)?;
        Ok((Path::from(context.object_key.as_str()), context))
    }

    pub async fn read(&self, id: &IndexId, kind: &'static str) -> Result<Option<Versioned>> {
        let (_, context) = self.location(id, kind)?;
        self.read_context(&context).await
    }

    /// Request IDs use the same canonical, encrypted conditional primitive at
    /// their dynamic digest-derived paths, never arbitrary caller-supplied keys.
    pub async fn read_request(&self, id: &IndexId, request_id: &str) -> Result<Option<Versioned>> {
        let context =
            s3v_format::layout::request_coordination_context(&self.namespace, id, request_id)?;
        self.read_context(&context).await
    }

    pub async fn read_archive(
        &self,
        id: &IndexId,
        kind: s3v_format::layout::SlotArchiveKind,
        identity: &str,
    ) -> Result<Option<Versioned>> {
        let context = s3v_format::layout::slot_archive_path(id, kind, identity)?;
        self.read_context(&context).await
    }

    /// Read and decrypt one already canonicalized coordination context.
    /// The caller remains responsible for binding this context to its Root.
    pub async fn read_context(&self, context: &ScopedContext) -> Result<Option<Versioned>> {
        let path = Path::from(context.object_key.as_str());
        let _permit = self.operations.try_acquire(ConditionalOperation::Read)?;
        let mut io_guard = crate::storage::physical_io::begin_get(path.as_ref());
        let result = tokio::time::timeout(DEADLINE, async {
            let mut timer = ProviderTimer::at(ProviderCall::ConditionalRead, path.as_ref());
            let response = match self.read_backend.get(&path).await {
                Ok(response) => response,
                Err(object_store::Error::NotFound { .. }) => {
                    io_guard.finish(true);
                    return Ok(None);
                }
                Err(source) => {
                    io_guard.finish(false);
                    return Err(Error::ObjectStorage {
                        category: "coordination read",
                        source,
                    });
                }
            };
            let size = usize::try_from(response.meta.size)
                .ok()
                .filter(|size| *size <= MAX_READ_BYTES)
                .ok_or_else(|| {
                    io_guard.finish(false);
                    Error::Corrupt("coordination object size".into())
                })?;
            let version = UpdateVersion {
                e_tag: Some(conditional_etag(
                    response.meta.e_tag.as_deref(),
                    self.spaces_etags,
                )?),
                version: response.meta.version.clone(),
            };
            let mut data = BytesMut::with_capacity(size);
            let mut stream = response.into_stream();
            while let Some(chunk) = stream.try_next().await.map_err(|source| {
                io_guard.finish(false);
                Error::ObjectStorage {
                    category: "coordination body",
                    source,
                }
            })? {
                let chunk_len = chunk.len();
                ProviderTimer::add_bytes(&mut timer, chunk_len);
                io_guard.add_bytes(chunk_len as u64);
                if chunk_len > size.saturating_sub(data.len()) {
                    io_guard.finish(false);
                    return Err(Error::Corrupt(
                        "coordination body exceeds declared size".into(),
                    ));
                }
                data.extend_from_slice(&chunk);
            }
            if data.len() != size {
                io_guard.finish(false);
                return Err(Error::Corrupt("truncated coordination body".into()));
            }
            io_guard.finish(true);
            Ok(Some((data.freeze(), version)))
        })
        .await
        .map_err(|_| Error::Dependency("coordination read deadline".into()))??;
        let Some((encoded, version)) = result else {
            return Ok(None);
        };
        let bytes = match &self.codec {
            Some(codec) => codec.decrypt(context, encoded).await?,
            None => crate::storage::decode_envelope(encoded)?,
        };
        if bytes.len() < 16 {
            return Err(Error::Corrupt("truncated coordination nonce".into()));
        }
        Ok(Some(Versioned {
            bytes: bytes.slice(16..),
            version,
            nonce: bytes[..16].try_into().expect("length checked"),
        }))
    }

    /// Return false only when the provider definitively rejected the condition.
    pub async fn write(
        &self,
        id: &IndexId,
        kind: &'static str,
        prior: Option<&Versioned>,
        bytes: Bytes,
    ) -> Result<bool> {
        let (_, context) = self.location(id, kind)?;
        self.write_context(context, prior, bytes).await
    }

    pub async fn write_request(
        &self,
        id: &IndexId,
        request_id: &str,
        prior: Option<&Versioned>,
        bytes: Bytes,
    ) -> Result<bool> {
        let context =
            s3v_format::layout::request_coordination_context(&self.namespace, id, request_id)?;
        self.write_context(context, prior, bytes).await
    }

    /// Return the version of this exact create. A rejected create has no version.
    pub async fn create_request_version(
        &self,
        id: &IndexId,
        request_id: &str,
        bytes: Bytes,
    ) -> Result<Option<Versioned>> {
        self.write_request_version(id, request_id, None, bytes)
            .await
    }

    /// Carry forward the version of a confirmed request transition. A later
    /// update still has to satisfy the provider's version precondition.
    pub async fn write_request_version(
        &self,
        id: &IndexId,
        request_id: &str,
        prior: Option<&Versioned>,
        bytes: Bytes,
    ) -> Result<Option<Versioned>> {
        let context =
            s3v_format::layout::request_coordination_context(&self.namespace, id, request_id)?;
        match self.write_evidence(&context, prior, bytes).await? {
            None => Ok(None),
            Some(WriteEvidence::Reconciled(observed)) => Ok(Some(observed)),
            Some(WriteEvidence::Reply {
                result,
                bytes,
                nonce,
            }) => {
                if let Ok(etag) = conditional_etag(result.e_tag.as_deref(), self.spaces_etags) {
                    return Ok(Some(Versioned {
                        bytes,
                        nonce,
                        version: UpdateVersion {
                            e_tag: Some(etag),
                            version: result.version,
                        },
                    }));
                }
                self.read_own_write(&context, nonce, &bytes).await.map(Some)
            }
        }
    }

    async fn read_own_write(
        &self,
        context: &ScopedContext,
        nonce: [u8; 16],
        bytes: &Bytes,
    ) -> Result<Versioned> {
        match self.read_context(context).await {
            Ok(Some(observed)) if observed.nonce == nonce && observed.bytes == *bytes => {
                Ok(observed)
            }
            _ => Err(Error::UnknownOutcome),
        }
    }

    pub async fn write_archive(
        &self,
        id: &IndexId,
        kind: s3v_format::layout::SlotArchiveKind,
        identity: &str,
        prior: Option<&Versioned>,
        bytes: Bytes,
    ) -> Result<bool> {
        let context = s3v_format::layout::slot_archive_path(id, kind, identity)?;
        self.write_context(context, prior, bytes).await
    }

    async fn prepare_context(
        &self,
        context: ScopedContext,
        bytes: Bytes,
    ) -> Result<PreparedConditionalWrite> {
        if bytes.len() > MAX_BATCH_BYTES - 16 {
            return Err(Error::Capacity("object coordination size".into()));
        }
        // Prevent ETag ABA even if a state transition restores the same logical contents.
        let mut payload = BytesMut::with_capacity(16 + bytes.len());
        let nonce = *uuid::Uuid::new_v4().as_bytes();
        payload.extend_from_slice(&nonce);
        payload.extend_from_slice(&bytes);
        let encoded = match &self.codec {
            Some(codec) => codec.encrypt(&context, &payload).await?,
            None => crate::storage::encode_envelope(&payload)?,
        };
        Ok(PreparedConditionalWrite {
            context,
            nonce,
            bytes,
            encoded,
        })
    }

    /// Encrypt and package a request-member locator outside any conditional operation permit.
    pub async fn prepare_request_member(
        &self,
        id: &IndexId,
        request_id: &str,
        bytes: Bytes,
    ) -> Result<PreparedConditionalWrite> {
        let context = s3v_format::layout::request_member_context(&self.namespace, id, request_id)?;
        self.prepare_context(context, bytes).await
    }

    /// Execute the conditional PUT (and ambiguous-outcome readback) for a pre-encrypted locator.
    pub async fn write_prepared_request_member(
        &self,
        prepared: PreparedConditionalWrite,
        prior: Option<&Versioned>,
    ) -> Result<bool> {
        let permit = self.operations.try_acquire(ConditionalOperation::Write)?;
        Ok(self
            .put_prepared_with_permit(prepared, prior, permit)
            .await?
            .is_some())
    }

    pub async fn write_request_member(
        &self,
        id: &IndexId,
        request_id: &str,
        prior: Option<&Versioned>,
        bytes: Bytes,
    ) -> Result<bool> {
        let context = s3v_format::layout::request_member_context(&self.namespace, id, request_id)?;
        self.write_context(context, prior, bytes).await
    }

    async fn write_context(
        &self,
        context: ScopedContext,
        prior: Option<&Versioned>,
        bytes: Bytes,
    ) -> Result<bool> {
        Ok(self.write_evidence(&context, prior, bytes).await?.is_some())
    }

    async fn write_evidence(
        &self,
        context: &ScopedContext,
        prior: Option<&Versioned>,
        bytes: Bytes,
    ) -> Result<Option<WriteEvidence>> {
        if bytes.len() > MAX_BATCH_BYTES - 16 {
            return Err(Error::Capacity("object coordination size".into()));
        }
        let permit = self.operations.try_acquire(ConditionalOperation::Write)?;
        let prepared = self.prepare_context(context.clone(), bytes).await?;
        self.put_prepared_with_permit(prepared, prior, permit).await
    }

    async fn put_prepared_with_permit<'a>(
        &'a self,
        prepared: PreparedConditionalWrite,
        prior: Option<&Versioned>,
        permit: tokio::sync::SemaphorePermit<'a>,
    ) -> Result<Option<WriteEvidence>> {
        let PreparedConditionalWrite {
            context,
            nonce,
            bytes,
            encoded,
        } = prepared;
        let path = Path::from(context.object_key.as_str());
        let mode = prior.map_or(PutMode::Create, |prior| {
            PutMode::Update(prior.version.clone())
        });
        let options = PutOptions {
            mode,
            ..Default::default()
        };
        let result = {
            let mut timer = ProviderTimer::at(ProviderCall::ConditionalWrite, path.as_ref());
            ProviderTimer::add_bytes(&mut timer, encoded.len());
            tokio::time::timeout(
                DEADLINE,
                self.backend.put_opts(&path, encoded.into(), options),
            )
            .await
        };
        match result {
            Ok(Ok(result)) => Ok(Some(WriteEvidence::Reply {
                result,
                bytes,
                nonce,
            })),
            Ok(Err(
                object_store::Error::Precondition { .. }
                | object_store::Error::AlreadyExists { .. },
            )) => Ok(None),
            Ok(Err(
                source @ (object_store::Error::NotSupported { .. }
                | object_store::Error::NotImplemented { .. }
                | object_store::Error::PermissionDenied { .. }
                | object_store::Error::Unauthenticated { .. }),
            )) => Err(Error::ObjectStorage {
                category: "conditional write unavailable",
                source,
            }),
            _ => {
                drop(permit);
                self.read_own_write(&context, nonce, &bytes)
                    .await
                    .map(|observed| Some(WriteEvidence::Reconciled(observed)))
            }
        }
    }

    fn cleanup_error() -> Error {
        Error::Dependency("could not remove conditional write probe".into())
    }

    /// Admit only the already canonical startup-probe DELETE. This is not
    /// retirement deletion and must never wrap the probe's conditional work.
    async fn cleanup_provider_probe(&self, path: &Path) -> Result<()> {
        let Some(cleanup_io) = &self.cleanup_io else {
            // An unattached standalone adapter retains the original primitive.
            // Once an owner is selected, no acquisition/error route falls back
            // to this unadmitted behavior.
            return match tokio::time::timeout(DEADLINE, self.backend.delete(path)).await {
                Ok(Ok(()) | Err(object_store::Error::NotFound { .. })) => Ok(()),
                _ => Err(Self::cleanup_error()),
            };
        };
        let deadline = tokio::time::Instant::now() + DEADLINE;
        let _pending = cleanup_io.try_owned_pending()?;
        let _active = cleanup_io
            .acquire_owned_active_at(Some(deadline))
            .await
            .map_err(|error| error.into_error(Self::cleanup_error))?;
        match tokio::time::timeout_at(deadline, self.backend.delete(path)).await {
            Ok(Ok(()) | Err(object_store::Error::NotFound { .. })) => Ok(()),
            _ => Err(Self::cleanup_error()),
        }
    }

    pub async fn verify_provider(&self, tenant: &str) -> Result<()> {
        let id = IndexId {
            tenant: tenant.into(),
            index: uuid::Uuid::new_v4().simple().to_string(),
        };
        let (path, _) = self.location(&id, "probe")?;
        let result = async {
            let failure =
                || Error::Dependency("object store did not enforce conditional writes".into());
            let first = Bytes::from_static(b"first");
            let second = Bytes::from_static(b"second");
            let (a, b) = tokio::join!(
                self.write(&id, "probe", None, first.clone()),
                self.write(&id, "probe", None, second.clone()),
            );
            let created = match (a?, b?) {
                (true, false) => first,
                (false, true) => second,
                _ => return Err(failure()),
            };
            let old = self
                .read(&id, "probe")
                .await?
                .filter(|value| value.bytes == created)
                .ok_or_else(failure)?;
            let first_update = Bytes::from_static(b"first update");
            let second_update = Bytes::from_static(b"second update");
            let (a, b) = tokio::join!(
                self.write(&id, "probe", Some(&old), first_update.clone()),
                self.write(&id, "probe", Some(&old), second_update.clone()),
            );
            let updated = match (a?, b?) {
                (true, false) => first_update,
                (false, true) => second_update,
                _ => return Err(failure()),
            };
            if self.write(&id, "probe", Some(&old), created).await?
                || !self
                    .read(&id, "probe")
                    .await?
                    .is_some_and(|value| value.bytes == updated)
            {
                return Err(failure());
            }
            Ok(())
        }
        .await;
        let deleted = self.cleanup_provider_probe(&path).await;
        // Cleanup is still attempted after a probe failure, but cannot replace
        // the original capability, dependency, capacity or unknown outcome.
        result?;
        deleted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The budget fixture never supplies this codec; only a sized generic type
    // is needed for the real no-codec ConditionalState::new constructor call.
    struct UnusedCipher;

    #[async_trait::async_trait]
    impl ObjectCipher for UnusedCipher {
        async fn encrypt(&self, _context: &ScopedContext, _plaintext: &[u8]) -> Result<Bytes> {
            unreachable!("the no-codec fixture never invokes encryption")
        }

        async fn decrypt(&self, _context: &ScopedContext, _encoded: Bytes) -> Result<Bytes> {
            unreachable!("the no-codec fixture never invokes decryption")
        }

        fn inspect(_encoded: &[u8]) -> Result<crate::CipherIdentity> {
            unreachable!("the no-codec fixture never inspects ciphertext")
        }
    }

    #[tokio::test]
    async fn shared_operation_budget_rejects_and_recovers_before_provider_access() {
        let operations = Arc::new(tokio::sync::Semaphore::new(1));
        let state = ConditionalState::new(
            Arc::new(object_store::memory::InMemory::new()),
            "test",
            None::<Arc<UnusedCipher>>,
        )
        .unwrap()
        .with_shared_operations(operations.clone());
        let held = operations.acquire().await.unwrap();
        assert!(matches!(
            state.read(&IndexId {
                tenant: "synthetic".into(),
                index: "index".into(),
            }, "head").await,
            Err(Error::Capacity(message)) if message == "object coordination operations"
        ));
        drop(held);
        assert!(
            state
                .read(
                    &IndexId {
                        tenant: "synthetic".into(),
                        index: "index".into(),
                    },
                    "head"
                )
                .await
                .unwrap()
                .is_none()
        );
    }

    use super::conditional_etag;

    #[test]
    fn only_spaces_unquotes_conditional_write_etags() {
        assert_eq!(conditional_etag(Some("\"abcd\""), true).unwrap(), "abcd");
        assert_eq!(conditional_etag(Some("abcd"), true).unwrap(), "abcd");
        assert_eq!(
            conditional_etag(Some("\"abcd\""), false).unwrap(),
            "\"abcd\""
        );
        for invalid in [
            None,
            Some("*"),
            Some("\"*\""),
            Some("\"\""),
            Some("W/\"abcd\""),
            Some("\"abcd"),
        ] {
            assert!(conditional_etag(invalid, true).is_err());
        }
    }

    struct CountingStore {
        inner: Arc<object_store::memory::InMemory>,
        gets: std::sync::atomic::AtomicUsize,
        puts: std::sync::atomic::AtomicUsize,
        deletes: std::sync::atomic::AtomicUsize,
    }

    impl CountingStore {
        fn new(inner: Arc<object_store::memory::InMemory>) -> Self {
            Self {
                inner,
                gets: std::sync::atomic::AtomicUsize::new(0),
                puts: std::sync::atomic::AtomicUsize::new(0),
                deletes: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn counts(&self) -> (usize, usize, usize) {
            use std::sync::atomic::Ordering;
            (
                self.gets.load(Ordering::SeqCst),
                self.puts.load(Ordering::SeqCst),
                self.deletes.load(Ordering::SeqCst),
            )
        }
    }

    impl std::fmt::Debug for CountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CountingStore")
        }
    }

    impl std::fmt::Display for CountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CountingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.puts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.deletes
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[tokio::test]
    async fn with_read_backend_routes_reads_to_read_backend_and_mutations_to_backend() {
        let shared = Arc::new(object_store::memory::InMemory::new());
        let conditional_spy = Arc::new(CountingStore::new(Arc::clone(&shared)));
        let read_spy = Arc::new(CountingStore::new(Arc::clone(&shared)));
        let conditional_store: Arc<dyn ObjectStore> = conditional_spy.clone();
        let read_store: Arc<dyn ObjectStore> = read_spy.clone();

        let default_state = ConditionalState::new(
            Arc::clone(&conditional_store),
            "test",
            None::<Arc<UnusedCipher>>,
        )
        .unwrap();
        assert!(Arc::ptr_eq(
            &default_state.read_backend(),
            &conditional_store
        ));

        let state = ConditionalState::new(
            Arc::clone(&conditional_store),
            "test",
            None::<Arc<UnusedCipher>>,
        )
        .unwrap()
        .with_read_backend(Arc::clone(&read_store));
        assert!(Arc::ptr_eq(&state.read_backend(), &read_store));
        assert!(state.shares_local_backend(&default_state));

        let id = IndexId {
            tenant: "synthetic".into(),
            index: "index".into(),
        };
        assert!(state.read(&id, "head").await.unwrap().is_none());
        assert_eq!(read_spy.counts(), (1, 0, 0));
        assert_eq!(conditional_spy.counts(), (0, 0, 0));

        assert!(
            state
                .write(&id, "head", None, Bytes::from_static(b"v1"))
                .await
                .unwrap()
        );
        assert_eq!(read_spy.counts(), (1, 0, 0));
        assert_eq!(conditional_spy.counts(), (0, 1, 0));

        let v1 = state.read(&id, "head").await.unwrap().unwrap();
        assert_eq!(v1.bytes, Bytes::from_static(b"v1"));
        let (_, context) = state.location(&id, "head").unwrap();
        let v1_ctx = state.read_context(&context).await.unwrap().unwrap();
        assert_eq!(v1_ctx.bytes, Bytes::from_static(b"v1"));
        assert_eq!(read_spy.counts(), (3, 0, 0));
        assert_eq!(conditional_spy.counts(), (0, 1, 0));

        assert!(
            state
                .write(&id, "head", Some(&v1), Bytes::from_static(b"v2"))
                .await
                .unwrap()
        );
        assert_eq!(read_spy.counts(), (3, 0, 0));
        assert_eq!(conditional_spy.counts(), (0, 2, 0));

        state.verify_provider("synthetic").await.unwrap();
        let (read_gets, read_puts, read_deletes) = read_spy.counts();
        let (cond_gets, cond_puts, cond_deletes) = conditional_spy.counts();
        assert!(read_gets > 3);
        assert_eq!((read_puts, read_deletes), (0, 0));
        assert_eq!(cond_gets, 0);
        assert!(cond_puts > 2);
        assert_eq!(cond_deletes, 1);
    }
}
