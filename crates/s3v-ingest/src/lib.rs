#![forbid(unsafe_code)]
//! Validated immutable mutation workflow.
//!
//! Authentication, admission and operation deadlines remain with the engine.
//! Durable coordination and guarded object I/O cross consumer-specific ports.

use s3v_commit::{AccountedCommitProof, CommitRequest, RecordChange};
use s3v_proto::{
    CommitToken, Document, FORMAT_VERSION, IndexId, IndexSchema, MAX_BATCH_BYTES, MAX_MUTATIONS,
    Mutation, ObjectRef, WalBatch,
};
use sha2::{Digest, Sha256};

/// Typed transport for dependency, provider, cipher and coordination failures.
pub type BackendResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Raw validation or JSON failure, before the root API applies its own prefixes.
#[derive(Debug, thiserror::Error)]
pub enum IngestError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Backend(Box<dyn std::error::Error + Send + Sync>),
}

impl From<s3v_format::ValidationError> for IngestError {
    fn from(error: s3v_format::ValidationError) -> Self {
        match error {
            s3v_format::ValidationError::Invalid(message) => Self::Invalid(message),
            s3v_format::ValidationError::Json(error) => Self::Json(error),
        }
    }
}

impl From<s3v_format::layout::LayoutError> for IngestError {
    fn from(error: s3v_format::layout::LayoutError) -> Self {
        Self::Backend(Box::new(error))
    }
}

impl From<s3v_commit::CommitError> for IngestError {
    fn from(error: s3v_commit::CommitError) -> Self {
        Self::Backend(Box::new(error))
    }
}

fn invalid(message: &str) -> IngestError {
    IngestError::Invalid(message.into())
}

/// Validate the schema and every mutation in its original order, then the
/// encoded mutation-list size, exactly as the engine did before extraction.
pub fn validate_mutations(schema: &IndexSchema, mutations: &[Mutation]) -> Result<(), IngestError> {
    validated_mutation_bytes(schema, mutations).map(|_| ())
}

/// Return the encoded length used to enforce the batch limit so callers can
/// charge the same bytes against write admission without encoding them again.
pub fn validated_mutation_bytes(
    schema: &IndexSchema,
    mutations: &[Mutation],
) -> Result<usize, IngestError> {
    validate_contents(schema, mutations)?;
    check_encoded_mutations(mutations)
}

fn check_encoded_mutations(mutations: &[Mutation]) -> Result<usize, IngestError> {
    let bytes = s3v_format::json_encoded_len(mutations)?;
    if bytes > MAX_BATCH_BYTES {
        return Err(invalid("mutations exceed 1 MiB encoded"));
    }
    Ok(bytes)
}

fn validate_contents(schema: &IndexSchema, mutations: &[Mutation]) -> Result<(), IngestError> {
    s3v_format::validate_schema(schema)?;
    if mutations.is_empty() || mutations.len() > MAX_MUTATIONS {
        return Err(invalid("batch must have 1..=256 mutations"));
    }
    for mutation in mutations {
        match mutation {
            Mutation::Upsert { document } => s3v_format::validate_document(schema, document)?,
            Mutation::Delete { key } => {
                s3v_filter::validate_key(key).map_err(|error| invalid(error.as_str()))?
            }
        }
    }
    Ok(())
}

/// Fully validated, serialized immutable WAL content and its plaintext digest.
#[derive(Debug)]
pub struct PreparedWalBatch {
    batch: WalBatch,
    payload: Vec<u8>,
    digest: String,
}

impl PreparedWalBatch {
    /// Consume the preparation without exposing fields for independent mutation.
    pub fn into_parts(self) -> (WalBatch, Vec<u8>, String) {
        (self.batch, self.payload, self.digest)
    }
}

/// Prepare the pure stage of one write. Callers retain the existing guarded
/// engine sequence before and after this synchronous operation.
pub fn prepare_batch(
    id: &IndexId,
    schema: &IndexSchema,
    request_id: &str,
    mutations: Vec<Mutation>,
) -> Result<PreparedWalBatch, IngestError> {
    validate_contents(schema, &mutations)?;
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: request_id.into(),
        mutations,
    };
    let payload = serde_json::to_vec(&batch)?;
    if payload.len() > MAX_BATCH_BYTES {
        // A fitting WAL necessarily contains a fitting mutation list. Only
        // oversized WALs need a separate count to distinguish the two errors.
        drop(payload);
        check_encoded_mutations(&batch.mutations)?;
        return Err(invalid("serialized WAL exceeds batch limit"));
    }
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(&payload));
    Ok(PreparedWalBatch {
        batch,
        payload,
        digest,
    })
}

/// Ordered logical quota effects. Root validation and ledger semantics remain
/// with the consumer's distinct quota change type.
pub fn document_bytes(document: &Document) -> Result<u64, IngestError> {
    Ok(s3v_format::json_encoded_len(document)? as u64)
}

pub fn mutation_changes(mutations: &[Mutation]) -> Result<Vec<RecordChange>, IngestError> {
    mutations
        .iter()
        .map(|mutation| match mutation {
            Mutation::Upsert { document } => Ok(RecordChange {
                key: document.key.clone(),
                bytes: Some(document_bytes(document)?),
            }),
            Mutation::Delete { key } => Ok(RecordChange {
                key: key.clone(),
                bytes: None,
            }),
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadClass {
    Write,
    Maintenance,
}

pub fn class(changes: &[RecordChange]) -> UploadClass {
    class_bytes(changes.iter().map(|change| change.bytes))
}

/// Share the all-delete boundary without sharing the consumer's quota change type.
pub fn class_bytes(bytes: impl IntoIterator<Item = Option<u64>>) -> UploadClass {
    if bytes.into_iter().all(|bytes| bytes.is_none()) {
        UploadClass::Maintenance
    } else {
        UploadClass::Write
    }
}

/// One exact immutable prepared upload and its conservative physical reservation.
/// Unknown preparation, reservation or PUT outcomes never authorize a release.
#[async_trait::async_trait]
pub trait ReservedUpload: Send + Sync {
    type Prepared: Send;

    async fn prepare_put(&self, key: &str, payload: bytes::Bytes) -> BackendResult<Self::Prepared>;

    fn prepared_reference(prepared: &Self::Prepared) -> &ObjectRef;

    async fn reserve_upload(&self, object: &ObjectRef) -> BackendResult<()>;

    /// Publish the exact prepared representation and return its actual identity.
    async fn put_prepared(
        &self,
        prepared: Self::Prepared,
        expected: &ObjectRef,
    ) -> BackendResult<ObjectRef>;
}

/// Consumer-owned durable coordination used by the immutable write workflow.
#[async_trait::async_trait]
pub trait DurableBackend: Send + Sync {
    type Upload: ReservedUpload;

    async fn schema(&self, id: &IndexId) -> BackendResult<IndexSchema>;

    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> BackendResult<Option<CommitToken>>;

    async fn preflight_write_quota(
        &self,
        id: &IndexId,
        changes: &[RecordChange],
    ) -> BackendResult<()>;

    fn checks_idempotency_in_commit_slot(&self) -> bool {
        false
    }

    fn is_quota_exceeded_error(
        &self,
        _error: &(dyn std::error::Error + Send + Sync + 'static),
    ) -> bool {
        false
    }

    /// Exclusive slot backends validate and embed the already prepared batch,
    /// rather than preparing an unrelated UUID-WAL object for the old head.
    /// A `Some` result must either require no durable quota accounting or have
    /// applied `changes` atomically with sealed membership. Otherwise return
    /// `None`, preserving reserved-upload reservation and `commit_accounted`.
    async fn commit_slot(
        &self,
        _id: &IndexId,
        _writer: &s3v_proto::WriterToken,
        _batch: &WalBatch,
        _digest: &str,
        _changes: &[RecordChange],
    ) -> BackendResult<Option<CommitToken>> {
        Ok(None)
    }

    async fn commit_slot_fresh(
        &self,
        id: &IndexId,
        writer: &s3v_proto::WriterToken,
        batch: &WalBatch,
        digest: &str,
        changes: &[RecordChange],
    ) -> BackendResult<Option<CommitToken>> {
        self.commit_slot(id, writer, batch, digest, changes).await
    }

    async fn commit_grouped_manifest_slot(
        &self,
        _id: &IndexId,
        _writer: &s3v_proto::WriterToken,
        _batch: &WalBatch,
        _digest: &str,
        _changes: &[RecordChange],
        _members: &[(&str, usize)],
    ) -> BackendResult<Option<CommitToken>> {
        Ok(None)
    }

    async fn commit_grouped_manifest_slot_fresh_members(
        &self,
        id: &IndexId,
        writer: &s3v_proto::WriterToken,
        batch: &WalBatch,
        digest: &str,
        changes: &[RecordChange],
        members: &[(&str, usize)],
    ) -> BackendResult<Option<CommitToken>> {
        self.commit_grouped_manifest_slot(id, writer, batch, digest, changes, members)
            .await
    }

    fn reserved_upload(&self, id: &IndexId, class: UploadClass) -> Self::Upload;

    /// Atomically publish the committed state and the consumer's exact quota proof.
    async fn commit_accounted(
        &self,
        request: CommitRequest<'_>,
        proof: &AccountedCommitProof<'_>,
    ) -> BackendResult<CommitToken>;
}

enum ApplySlotMode<'a> {
    Solo {
        fresh: bool,
    },
    Grouped {
        members: &'a [(&'a str, usize)],
        fresh_members: bool,
    },
}

/// Complete one durable write in the original engine order. The caller retains
/// admission, cancellation and the single outer operation deadline.
pub async fn apply<B>(
    backend: &B,
    id: &IndexId,
    writer: &s3v_proto::WriterToken,
    request_id: &str,
    mutations: Vec<Mutation>,
) -> Result<CommitToken, IngestError>
where
    B: DurableBackend,
{
    apply_inner(
        backend,
        id,
        writer,
        request_id,
        mutations,
        ApplySlotMode::Solo { fresh: false },
    )
    .await
}

/// Complete one solo durable write carrying whether `request_id` was freshly
/// minted by the server (`fresh_request == true`) or caller-supplied.
pub async fn apply_fresh<B>(
    backend: &B,
    id: &IndexId,
    writer: &s3v_proto::WriterToken,
    request_id: &str,
    mutations: Vec<Mutation>,
    fresh_request: bool,
) -> Result<CommitToken, IngestError>
where
    B: DurableBackend,
{
    apply_inner(
        backend,
        id,
        writer,
        request_id,
        mutations,
        ApplySlotMode::Solo {
            fresh: fresh_request,
        },
    )
    .await
}

/// Complete one manifest-backed wide grouped write (`g4_<uuid>`, 9..=256 members).
pub async fn apply_grouped<B>(
    backend: &B,
    id: &IndexId,
    writer: &s3v_proto::WriterToken,
    request_id: &str,
    mutations: Vec<Mutation>,
    members: &[(&str, usize)],
) -> Result<CommitToken, IngestError>
where
    B: DurableBackend,
{
    apply_inner(
        backend,
        id,
        writer,
        request_id,
        mutations,
        ApplySlotMode::Grouped {
            members,
            fresh_members: false,
        },
    )
    .await
}

/// Complete one manifest-backed wide grouped write whose member IDs were freshly
/// minted by the server, allowing the backend to skip initial precheck reads.
pub async fn apply_grouped_fresh_members<B>(
    backend: &B,
    id: &IndexId,
    writer: &s3v_proto::WriterToken,
    request_id: &str,
    mutations: Vec<Mutation>,
    members: &[(&str, usize)],
) -> Result<CommitToken, IngestError>
where
    B: DurableBackend,
{
    apply_inner(
        backend,
        id,
        writer,
        request_id,
        mutations,
        ApplySlotMode::Grouped {
            members,
            fresh_members: true,
        },
    )
    .await
}

async fn apply_inner<B>(
    backend: &B,
    id: &IndexId,
    writer: &s3v_proto::WriterToken,
    request_id: &str,
    mutations: Vec<Mutation>,
    mode: ApplySlotMode<'_>,
) -> Result<CommitToken, IngestError>
where
    B: DurableBackend,
{
    let schema = backend.schema(id).await.map_err(IngestError::Backend)?;
    let (batch, payload, digest) = prepare_batch(id, &schema, request_id, mutations)?.into_parts();
    let changes = if backend.checks_idempotency_in_commit_slot() {
        let changes = mutation_changes(&batch.mutations)?;
        if let Err(error) = backend.preflight_write_quota(id, &changes).await {
            if backend.is_quota_exceeded_error(error.as_ref())
                && let Some(token) = backend
                    .lookup_request(id, request_id, &digest)
                    .await
                    .map_err(IngestError::Backend)?
            {
                return Ok(token);
            }
            return Err(IngestError::Backend(error));
        }
        changes
    } else {
        if let Some(token) = backend
            .lookup_request(id, request_id, &digest)
            .await
            .map_err(IngestError::Backend)?
        {
            return Ok(token);
        }
        let changes = mutation_changes(&batch.mutations)?;
        backend
            .preflight_write_quota(id, &changes)
            .await
            .map_err(IngestError::Backend)?;
        changes
    };
    let slot_result = match mode {
        ApplySlotMode::Grouped {
            members,
            fresh_members: true,
        } => backend
            .commit_grouped_manifest_slot_fresh_members(
                id, writer, &batch, &digest, &changes, members,
            )
            .await
            .map_err(IngestError::Backend)?,
        ApplySlotMode::Grouped {
            members,
            fresh_members: false,
        } => backend
            .commit_grouped_manifest_slot(id, writer, &batch, &digest, &changes, members)
            .await
            .map_err(IngestError::Backend)?,
        ApplySlotMode::Solo { fresh: true } => backend
            .commit_slot_fresh(id, writer, &batch, &digest, &changes)
            .await
            .map_err(IngestError::Backend)?,
        ApplySlotMode::Solo { fresh: false } => backend
            .commit_slot(id, writer, &batch, &digest, &changes)
            .await
            .map_err(IngestError::Backend)?,
    };
    if let Some(token) = slot_result {
        return Ok(token);
    }
    let reservation = backend.reserved_upload(id, class(&changes));
    let key = s3v_format::layout::wal_key(id, uuid::Uuid::new_v4())?;
    let prepared = reservation
        .prepare_put(&key, bytes::Bytes::from(payload))
        .await
        .map_err(IngestError::Backend)?;
    let intent = B::Upload::prepared_reference(&prepared).clone();
    s3v_format::layout::scoped_retirement_path(id, &intent)?;
    reservation
        .reserve_upload(&intent)
        .await
        .map_err(IngestError::Backend)?;
    let actual = reservation
        .put_prepared(prepared, &intent)
        .await
        .map_err(IngestError::Backend)?;
    if actual != intent {
        return Err(s3v_commit::CommitError::Corrupt(
            "upload disagrees with reserved envelope identity".into(),
        )
        .into());
    }
    let request = CommitRequest {
        id,
        writer,
        schema_version: schema.version,
        request_id,
        digest: &digest,
        object: &actual,
        mutation_count: batch.mutations.len(),
    };
    let proof = AccountedCommitProof::new(&request, &changes)?;
    backend
        .commit_accounted(request, &proof)
        .await
        .map_err(IngestError::Backend)
}
