//! Write admission, immutable WAL publication, and exact-object reconciliation.
use super::{Engine, Principal};
use crate::{
    Error, Result,
    metadata::CommitRequest,
    model::{CommitToken, IndexId, IndexSchema, Mutation, ObjectRef, WriterToken},
    query,
    storage::BlobStore,
};
use bytes::Bytes;
use s3v_objstore::provider_timing::{PublicationStage, publication_phase};
use std::{sync::Arc, time::Duration};

struct RootBackend<'a> {
    schema: Option<&'a IndexSchema>,
    metadata: &'a Arc<dyn crate::metadata::Metadata>,
    blobs: &'a Arc<dyn BlobStore>,
    cell_placement: Option<&'a crate::cell_placement::CellPlacementFence>,
}

impl RootBackend<'_> {
    fn verify_write_fence(
        &self,
        tenant: &str,
        writer: &WriterToken,
    ) -> s3v_ingest::BackendResult<()> {
        if let Some(fence) = self.cell_placement {
            fence
                .verify_write_token(tenant, Some(writer))
                .map_err(backend_error)?;
        }
        Ok(())
    }
}

fn backend_error(error: Error) -> Box<dyn std::error::Error + Send + Sync> {
    Box::new(error)
}

fn root_changes(changes: &[s3v_commit::RecordChange]) -> Vec<crate::quota::RecordChange> {
    changes
        .iter()
        .map(|change| crate::quota::RecordChange {
            key: change.key.clone(),
            bytes: change.bytes,
        })
        .collect()
}

#[async_trait::async_trait]
impl s3v_ingest::DurableBackend for RootBackend<'_> {
    type Upload = crate::quota::ReservedBlobStore;

    async fn schema(&self, id: &IndexId) -> s3v_ingest::BackendResult<IndexSchema> {
        if let Some(schema) = self.schema {
            return Ok(schema.clone());
        }
        publication_phase(PublicationStage::SchemaRead, self.metadata.schema(id))
            .await
            .map_err(backend_error)
    }

    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> s3v_ingest::BackendResult<Option<CommitToken>> {
        publication_phase(
            PublicationStage::ReceiptLookup,
            self.metadata.lookup_before_append(id, request_id, digest),
        )
        .await
        .map_err(backend_error)
    }

    async fn preflight_write_quota(
        &self,
        id: &IndexId,
        changes: &[s3v_commit::RecordChange],
    ) -> s3v_ingest::BackendResult<()> {
        publication_phase(
            PublicationStage::QuotaPreflight,
            self.metadata
                .preflight_write_quota(id, &root_changes(changes)),
        )
        .await
        .map_err(backend_error)
    }

    fn checks_idempotency_in_commit_slot(&self) -> bool {
        self.metadata.slot_commit_accounting() != crate::metadata::SlotCommitAccounting::Unavailable
    }

    fn is_quota_exceeded_error(
        &self,
        error: &(dyn std::error::Error + Send + Sync + 'static),
    ) -> bool {
        error
            .downcast_ref::<Error>()
            .is_some_and(|error| matches!(error, Error::QuotaExceeded(_)))
    }

    async fn commit_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &crate::model::WalBatch,
        digest: &str,
        changes: &[s3v_commit::RecordChange],
    ) -> s3v_ingest::BackendResult<Option<CommitToken>> {
        if self.metadata.slot_commit_accounting()
            == crate::metadata::SlotCommitAccounting::Unavailable
        {
            return Ok(None);
        }
        self.verify_write_fence(&id.tenant, writer)?;
        self.metadata
            .commit_slot(id, writer, batch, digest, &root_changes(changes))
            .await
            .map_err(backend_error)
    }

    async fn commit_slot_fresh(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &crate::model::WalBatch,
        digest: &str,
        changes: &[s3v_commit::RecordChange],
    ) -> s3v_ingest::BackendResult<Option<CommitToken>> {
        if self.metadata.slot_commit_accounting()
            == crate::metadata::SlotCommitAccounting::Unavailable
        {
            return Ok(None);
        }
        self.verify_write_fence(&id.tenant, writer)?;
        self.metadata
            .commit_slot_fresh(id, writer, batch, digest, &root_changes(changes))
            .await
            .map_err(backend_error)
    }

    async fn commit_grouped_manifest_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &crate::model::WalBatch,
        digest: &str,
        changes: &[s3v_commit::RecordChange],
        members: &[(&str, usize)],
    ) -> s3v_ingest::BackendResult<Option<CommitToken>> {
        if self.metadata.slot_commit_accounting()
            == crate::metadata::SlotCommitAccounting::Unavailable
        {
            return Err(backend_error(Error::Invalid(
                "grouped manifest slot commits require object metadata".into(),
            )));
        }
        self.verify_write_fence(&id.tenant, writer)?;
        self.metadata
            .commit_grouped_manifest_slot(
                id,
                writer,
                batch,
                digest,
                &root_changes(changes),
                members,
            )
            .await
            .map_err(backend_error)
    }

    async fn commit_grouped_manifest_slot_fresh_members(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &crate::model::WalBatch,
        digest: &str,
        changes: &[s3v_commit::RecordChange],
        members: &[(&str, usize)],
    ) -> s3v_ingest::BackendResult<Option<CommitToken>> {
        if self.metadata.slot_commit_accounting()
            == crate::metadata::SlotCommitAccounting::Unavailable
        {
            return Err(backend_error(Error::Invalid(
                "grouped manifest slot commits require object metadata".into(),
            )));
        }
        self.verify_write_fence(&id.tenant, writer)?;
        self.metadata
            .commit_grouped_manifest_slot_fresh_members(
                id,
                writer,
                batch,
                digest,
                &root_changes(changes),
                members,
            )
            .await
            .map_err(backend_error)
    }

    fn reserved_upload(&self, id: &IndexId, class: s3v_ingest::UploadClass) -> Self::Upload {
        let class = class.into();
        crate::quota::ReservedBlobStore::new(
            self.blobs.clone(),
            self.metadata.clone(),
            id.clone(),
            class,
        )
    }

    async fn commit_accounted(
        &self,
        request: CommitRequest<'_>,
        proof: &s3v_commit::AccountedCommitProof<'_>,
    ) -> s3v_ingest::BackendResult<CommitToken> {
        self.verify_write_fence(&request.id.tenant, request.writer)?;
        self.metadata
            .commit_accounted(request, &root_changes(proof.changes))
            .await
            .map_err(backend_error)
    }
}

#[async_trait::async_trait]
impl s3v_ingest::ReservedUpload for crate::quota::ReservedBlobStore {
    type Prepared = crate::storage::PreparedBlob;

    async fn prepare_put(
        &self,
        key: &str,
        payload: Bytes,
    ) -> s3v_ingest::BackendResult<Self::Prepared> {
        self.prepare_upload(key, payload)
            .await
            .map_err(backend_error)
    }

    fn prepared_reference(prepared: &Self::Prepared) -> &ObjectRef {
        prepared.reference()
    }

    async fn reserve_upload(&self, object: &ObjectRef) -> s3v_ingest::BackendResult<()> {
        self.reserve_prepared(object).await.map_err(backend_error)
    }

    async fn put_prepared(
        &self,
        prepared: Self::Prepared,
        expected: &ObjectRef,
    ) -> s3v_ingest::BackendResult<ObjectRef> {
        self.publish_prepared(prepared, expected)
            .await
            .map_err(backend_error)
    }
}

/// The schema belongs to this engine, index and resolved writer for one publication.
pub(crate) struct PublicationWriter<'a> {
    engine: &'a Engine,
    id: &'a IndexId,
    writer: WriterToken,
    schema: Option<IndexSchema>,
}

impl PublicationWriter<'_> {
    pub(crate) async fn apply(
        self,
        principal: &Principal,
        request_id: &str,
        mutations: Vec<Mutation>,
    ) -> Result<CommitToken> {
        self.engine
            .apply_with_writer_schema(
                principal,
                self.id,
                &self.writer,
                request_id,
                mutations,
                self.schema.as_ref(),
            )
            .await
    }

    pub(crate) async fn apply_fresh(
        &self,
        principal: &Principal,
        request_id: &str,
        mutations: Vec<Mutation>,
        fresh_request: bool,
    ) -> Result<CommitToken> {
        self.engine
            .apply_with_writer_schema_fresh(
                principal,
                self.id,
                &self.writer,
                request_id,
                mutations,
                self.schema.as_ref(),
                fresh_request,
            )
            .await
    }

    pub(crate) async fn apply_grouped(
        self,
        principal: &Principal,
        request_id: &str,
        mutations: Vec<Mutation>,
        members: &[(&str, usize)],
    ) -> Result<CommitToken> {
        self.engine
            .apply_grouped_with_writer_schema(
                principal,
                self.id,
                &self.writer,
                request_id,
                mutations,
                self.schema.as_ref(),
                members,
                false,
            )
            .await
    }

    pub(crate) async fn apply_grouped_fresh(
        &self,
        principal: &Principal,
        request_id: &str,
        mutations: Vec<Mutation>,
        members: &[(&str, usize)],
        fresh_members: bool,
    ) -> Result<CommitToken> {
        self.engine
            .apply_grouped_with_writer_schema(
                principal,
                self.id,
                &self.writer,
                request_id,
                mutations,
                self.schema.as_ref(),
                members,
                fresh_members,
            )
            .await
    }
}

impl Engine {
    pub(crate) fn supports_grouped_manifest_slots(&self) -> bool {
        self.metadata.slot_commit_accounting() != crate::metadata::SlotCommitAccounting::Unavailable
    }

    #[cfg(test)]
    pub(crate) async fn resolve_publication_writer<'a>(
        &'a self,
        principal: &Principal,
        id: &'a IndexId,
        owner: &str,
        predecessor: Option<&WriterToken>,
    ) -> Result<PublicationWriter<'a>> {
        self.resolve_publication_writer_with_fence(principal, id, owner, predecessor, None)
            .await
    }

    pub(crate) async fn resolve_publication_writer_with_fence<'a>(
        &'a self,
        principal: &Principal,
        id: &'a IndexId,
        owner: &str,
        predecessor: Option<&WriterToken>,
        min_fence_epoch: Option<u64>,
    ) -> Result<PublicationWriter<'a>> {
        self.resolve_publication_writer_with_fence_inner(
            principal,
            id,
            owner,
            predecessor,
            min_fence_epoch,
            false,
        )
        .await
    }

    pub(crate) async fn resolve_publication_writer_with_fence_admitted<'a>(
        &'a self,
        principal: &Principal,
        id: &'a IndexId,
        owner: &str,
        predecessor: Option<&WriterToken>,
        min_fence_epoch: Option<u64>,
    ) -> Result<PublicationWriter<'a>> {
        self.resolve_publication_writer_with_fence_inner(
            principal,
            id,
            owner,
            predecessor,
            min_fence_epoch,
            true,
        )
        .await
    }

    async fn resolve_publication_writer_with_fence_inner<'a>(
        &'a self,
        principal: &Principal,
        id: &'a IndexId,
        owner: &str,
        predecessor: Option<&WriterToken>,
        min_fence_epoch: Option<u64>,
        pre_admitted: bool,
    ) -> Result<PublicationWriter<'a>> {
        principal.authorize(id)?;
        let cell_epoch = self.resolve_cell_write_fence(&id.tenant)?;
        let rebalance_epoch = min_fence_epoch.filter(|&epoch| epoch > 0);
        let required = s3v_commit::WriterFenceEpochs {
            cell: cell_epoch.unwrap_or(0),
            rebalance: rebalance_epoch.unwrap_or(0),
        };
        query::validate_request_id(owner)?;
        let observation = self.metrics.start(crate::metrics::Operation::ClaimWriter);
        let result = async {
            let _permit = if pre_admitted {
                None
            } else {
                Some(self.admit()?)
            };
            tokio::time::timeout(Duration::from_secs(30), async {
                let effective_owner: std::borrow::Cow<'_, str> = if required.is_fenced() {
                    std::borrow::Cow::Owned(s3v_commit::format_scoped_writer_owner(
                        owner,
                        cell_epoch,
                        rebalance_epoch,
                    )?)
                } else {
                    std::borrow::Cow::Borrowed(owner)
                };
                if let Some(prior) = predecessor {
                    let prior_epochs = s3v_commit::parse_writer_fence_epochs(&prior.owner);
                    if prior_epochs.cell > required.cell
                        || prior_epochs.rebalance > required.rebalance
                    {
                        return Err(Error::Fenced);
                    }
                }
                let (writer, schema) = if self.reuse_writer_schema
                    && let Some((writer, schema)) = self
                        .metadata
                        .publication_writer_schema(id, &effective_owner, predecessor)
                        .await?
                {
                    (writer, Some(schema))
                } else {
                    let writer = match predecessor {
                        Some(prior) => {
                            self.metadata
                                .assigned_api_writer(id, prior, &effective_owner)
                                .await?
                        }
                        None => {
                            if required.is_fenced() {
                                self.metadata
                                    .claim_writer_for_fence_epochs(id, &effective_owner, required)
                                    .await?
                            } else {
                                self.metadata
                                    .ensure_api_writer(id, &effective_owner)
                                    .await?
                            }
                        }
                    };
                    (writer, None)
                };
                let actual_epochs = s3v_commit::parse_writer_fence_epochs(&writer.owner);
                if actual_epochs.regresses_below(required) {
                    return Err(Error::Fenced);
                }
                if self
                    .resolve_cell_write_fence(&id.tenant)?
                    .is_some_and(|latest_cell| latest_cell > actual_epochs.cell)
                {
                    return Err(Error::Fenced);
                }
                Ok(PublicationWriter {
                    engine: self,
                    id,
                    writer,
                    schema,
                })
            })
            .await
            .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }

    pub(crate) async fn fence_publication_writer_with_fence_admitted(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
        predecessor: Option<&WriterToken>,
        min_fence_epoch: Option<u64>,
    ) -> Result<WriterToken> {
        let resolved = self
            .resolve_publication_writer_with_fence_admitted(
                principal,
                id,
                owner,
                predecessor,
                min_fence_epoch,
            )
            .await?;
        let bumped = tokio::time::timeout(
            Duration::from_secs(30),
            self.metadata.fence_same_owner_writer(id, &resolved.writer),
        )
        .await
        .map_err(|_| Error::UnknownOutcome)??;
        let actual_epochs = s3v_commit::parse_writer_fence_epochs(&bumped.owner);
        if self
            .resolve_cell_write_fence(&id.tenant)?
            .is_some_and(|latest_cell| latest_cell > actual_epochs.cell)
        {
            return Err(Error::Fenced);
        }
        Ok(bumped)
    }

    pub(crate) async fn claim_rebalance_fence_epoch(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
        fence_epoch: u64,
    ) -> Result<()> {
        if fence_epoch == 0 {
            return Err(Error::Invalid(
                "rebalance fence epoch must be positive".into(),
            ));
        }
        self.resolve_publication_writer_with_fence(principal, id, owner, None, Some(fence_epoch))
            .await
            .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn apply_with_writer_schema_fresh(
        &self,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        request_id: &str,
        mutations: Vec<Mutation>,
        schema: Option<&IndexSchema>,
        fresh_request: bool,
    ) -> Result<CommitToken> {
        let observation = self.metrics.start(crate::metrics::Operation::Apply);
        let result = self
            .apply_inner(
                principal,
                id,
                writer,
                request_id,
                mutations,
                schema,
                ApplyMode::Solo { fresh_request },
            )
            .await;
        observation.finish(&result);
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn apply_grouped_with_writer_schema(
        &self,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        request_id: &str,
        mutations: Vec<Mutation>,
        schema: Option<&IndexSchema>,
        members: &[(&str, usize)],
        fresh_members: bool,
    ) -> Result<CommitToken> {
        let observation = self.metrics.start(crate::metrics::Operation::Apply);
        let result = self
            .apply_inner(
                principal,
                id,
                writer,
                request_id,
                mutations,
                schema,
                ApplyMode::Grouped {
                    members,
                    fresh_members,
                },
            )
            .await;
        observation.finish(&result);
        result
    }

    pub(super) async fn apply_observed_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        request_id: &str,
        mutations: Vec<Mutation>,
        schema: Option<&IndexSchema>,
    ) -> Result<CommitToken> {
        self.apply_inner(
            principal,
            id,
            writer,
            request_id,
            mutations,
            schema,
            ApplyMode::Solo {
                fresh_request: false,
            },
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn apply_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        request_id: &str,
        mutations: Vec<Mutation>,
        schema: Option<&IndexSchema>,
        mode: ApplyMode<'_>,
    ) -> Result<CommitToken> {
        principal.authorize(id)?;
        s3v_format::layout::validate_write_id(request_id)?;
        query::validate_request_id(&writer.owner)?;
        if writer.epoch == 0 {
            return Err(Error::Invalid("writer epoch must be positive".into()));
        }
        self.verify_cell_write_token(&id.tenant, Some(writer))?;
        let _permit = self.admit()?;
        let backend = RootBackend {
            schema,
            metadata: &self.metadata,
            blobs: &self.blobs,
            cell_placement: self.cell_placement.as_deref(),
        };
        // Timeout/cancellation cannot establish whether a metadata commit happened.
        tokio::time::timeout(
            Duration::from_secs(30),
            Box::pin(async {
                match mode {
                    ApplyMode::Grouped {
                        members,
                        fresh_members: true,
                    } => {
                        s3v_ingest::apply_grouped_fresh_members(
                            &backend, id, writer, request_id, mutations, members,
                        )
                        .await
                    }
                    ApplyMode::Grouped {
                        members,
                        fresh_members: false,
                    } => {
                        s3v_ingest::apply_grouped(
                            &backend, id, writer, request_id, mutations, members,
                        )
                        .await
                    }
                    ApplyMode::Solo { fresh_request } => {
                        s3v_ingest::apply_fresh(
                            &backend,
                            id,
                            writer,
                            request_id,
                            mutations,
                            fresh_request,
                        )
                        .await
                    }
                }
            }),
        )
        .await
        .map_err(|_| Error::UnknownOutcome)?
        .map_err(Into::into)
    }
}

enum ApplyMode<'a> {
    Solo {
        fresh_request: bool,
    },
    Grouped {
        members: &'a [(&'a str, usize)],
        fresh_members: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::RootBackend;
    use crate::{
        Result,
        metadata::{CommitRequest, Metadata, object::ObjectMetadata},
        model::{CommitToken, IndexId, IndexSchema, Snapshot, WalBatch, WriterToken},
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct UnaccountedSlotMetadata {
        inner: Arc<ObjectMetadata>,
        calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Metadata for UnaccountedSlotMetadata {
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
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
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }

        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            self.inner.commit(request).await
        }

        async fn commit_slot(
            &self,
            _: &IndexId,
            _: &WriterToken,
            _: &WalBatch,
            _: &str,
            _: &[crate::quota::RecordChange],
        ) -> Result<Option<CommitToken>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            // The method deliberately omits its slot-accounting capability.
            // Root must retain UUID-WAL accounting rather than trust this token.
            Ok(Some(CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            }))
        }

        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    #[tokio::test]
    async fn verified_publication_base_rechecks_control_before_append() {
        use crate::{
            engine::{Engine, Principal},
            model::{Document, Mutation},
            object_coordinator::{Fixture, schema},
        };
        let mut get_counts = Vec::new();
        for (reuse, overlap) in [(false, false), (true, false), (true, true)] {
            let f = Fixture::new("append_base").await;
            let metadata = Arc::new(
                crate::metadata::object::ObjectMetadata::new(f.store.clone(), &f.namespace, None)
                    .unwrap()
                    .with_overlapping_append_reads(overlap),
            );
            let id = &f.id;
            metadata.create_index(id, &schema()).await.unwrap();
            let principal = Principal::local(id.tenant.clone()).unwrap();
            let writer = metadata.claim_writer(id, "original").await.unwrap();
            let engine = Engine::new(
                metadata.clone(),
                Arc::new(crate::storage::ObjectStoreBlob::new(f.store.clone())),
            )
            .with_publication_writer_schema(true)
            .with_vector_only_checkpoints(true);
            let resolve = || engine.resolve_publication_writer(&principal, id, "original", None);
            let row = |key: &str| {
                vec![Mutation::Upsert {
                    document: Document {
                        key: key.into(),
                        vector: vec![0., 1.],
                        metadata: Default::default(),
                        text: None,
                    },
                }]
            };
            f.store.reset_stats();
            let put = async {
                resolve()
                    .await
                    .unwrap()
                    .apply(&principal, "first", row("first"))
                    .await
                    .unwrap()
            };
            let first = if reuse {
                s3v_commit::with_publication_base_reuse(put).await
            } else {
                put.await
            };
            get_counts.push(f.store.stats().get_calls);
            // A second physical publication changes control while the first caller holds its base.
            let last = s3v_commit::with_publication_base_reuse(async {
                let captured = resolve().await.unwrap();
                let other = s3v_commit::with_publication_base_reuse(async {
                    resolve()
                        .await
                        .unwrap()
                        .apply(&principal, "second", row("second"))
                        .await
                        .unwrap()
                })
                .await;
                assert_eq!(other.first_sequence, first.last_sequence + 1);
                let third = captured
                    .apply(&principal, "third", row("third"))
                    .await
                    .unwrap();
                assert_eq!(third.first_sequence, other.last_sequence + 1);
                third
            })
            .await;
            // The original runtime still knows its old private attempt after a different pod takes over.
            s3v_commit::with_publication_base_reuse(async {
                let captured = resolve().await.unwrap();
                f.slots()
                    .assigned_api_writer(id, &writer, "replacement")
                    .await
                    .unwrap();
                assert!(matches!(
                    captured.apply(&principal, "stale", row("stale")).await,
                    Err(crate::Error::Fenced)
                ));
            })
            .await;
            let state = engine.read(&principal, id).await.unwrap();
            assert_eq!(state.cursor, last.last_sequence);
            assert_eq!(state.records.len(), 3);
            assert_eq!(
                metadata.audit_request_receipt(id, "first").await.unwrap(),
                Some(first)
            );
            assert_eq!(
                metadata.audit_request_receipt(id, "third").await.unwrap(),
                Some(last)
            );
            assert!(
                metadata
                    .audit_request_receipt(id, "stale")
                    .await
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(
            get_counts[0],
            get_counts[1] + 2,
            "stable publication GET counts {get_counts:?}"
        );
        assert_eq!(get_counts[1], get_counts[2]);
    }

    #[tokio::test]
    async fn publication_writer_schema_reuses_one_load_and_preserves_fencing() {
        check_publication_writer_fencing(false).await;
        for overlap in [false, true] {
            s3v_commit::with_publication_base_reuse(check_publication_writer_fencing(overlap))
                .await;
        }
    }

    async fn check_publication_writer_fencing(overlap: bool) {
        use crate::{
            engine::{Engine, Principal},
            model::{Document, Mutation},
            object_coordinator::{Fixture, schema},
        };
        let f = Fixture::new("writer_schema").await;
        let id = &f.id;
        let metadata = Arc::new(
            crate::metadata::object::ObjectMetadata::new(f.store.clone(), &f.namespace, None)
                .unwrap()
                .with_overlapping_writer_reads(overlap),
        );
        metadata.create_index(id, &schema()).await.unwrap();
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let writer = metadata.claim_writer(id, "original").await.unwrap();
        let engine = Engine::new(
            metadata.clone(),
            Arc::new(crate::storage::ObjectStoreBlob::new(f.store.clone())),
        )
        .with_publication_writer_schema(true)
        .with_vector_only_checkpoints(true);
        let mutations = |values: &[f32]| {
            vec![Mutation::Upsert {
                document: Document {
                    key: "row".into(),
                    vector: values.into(),
                    metadata: Default::default(),
                    text: None,
                },
            }]
        };
        f.store.reset_stats();
        assert_eq!(
            metadata.ensure_api_writer(id, "original").await.unwrap(),
            writer
        );
        let first = f.store.stats().get_calls;
        assert_eq!(metadata.schema(id).await.unwrap(), schema());
        let separate = f.store.stats().get_calls;
        f.store.reset_stats();
        let resolve = || engine.resolve_publication_writer(&principal, id, "original", None);
        let captured = resolve().await.unwrap();
        assert_eq!(captured.schema.as_ref(), Some(&schema()));
        let combined = f.store.stats().get_calls;
        assert!(combined > 0);
        assert_eq!(combined, first);
        assert_eq!(separate, 2 * combined);
        eprintln!("writer/schema physical GETs separate={separate} combined={combined}");
        let ack = captured
            .apply(&principal, "first", mutations(&[1., 0.]))
            .await
            .unwrap();
        let invalid = resolve()
            .await
            .unwrap()
            .apply(&principal, "invalid", mutations(&[1.]))
            .await;
        assert!(matches!(invalid, Err(crate::Error::Invalid(_))));
        let through_checkpoint = resolve().await.unwrap();
        let control = s3v_format::layout::coordination_context(
            &f.namespace,
            id,
            s3v_format::layout::CoordinationKind::SlotControl,
        )
        .unwrap();
        let held = f.store.hold_next_update(control.object_key.into());
        let mut writing =
            Box::pin(through_checkpoint.apply(&principal, "second", mutations(&[0., 1.])));
        let next = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::select! {
                _ = held.entered.notified() => (),
                result = &mut writing => panic!("append bypassed held CAS: {result:?}"),
            }
            let before = f.store.stats().conditional_rejections;
            let maint = Engine::new(
                f.slots(),
                Arc::new(crate::storage::ObjectStoreBlob::new(f.store.clone())),
            )
            .with_vector_only_checkpoints(true);
            let manifest = maint.checkpoint(&principal, id, &writer, 0).await.unwrap();
            assert_eq!(manifest.indexed_through, ack.last_sequence);
            held.release();
            let token = writing.await.unwrap();
            assert!(f.store.stats().conditional_rejections > before);
            token
        })
        .await
        .expect("checkpoint/append overlap must finish");
        assert_eq!(next.first_sequence, ack.last_sequence + 1);
        let stale = resolve().await.unwrap();
        let replay = resolve().await.unwrap();
        let replacement = f.slots();
        let successor = replacement
            .assigned_api_writer(id, &writer, "replacement")
            .await
            .unwrap();
        assert_eq!(successor.epoch, writer.epoch + 1);
        assert!(
            metadata
                .publication_writer_schema(id, "original", None)
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            metadata
                .publication_writer_schema(id, "replacement", Some(&writer))
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(
            replacement
                .publication_writer_schema(id, "replacement", Some(&writer))
                .await
                .unwrap(),
            Some((successor, schema()))
        );
        assert!(matches!(
            stale.apply(&principal, "stale", mutations(&[1., 0.])).await,
            Err(crate::Error::Fenced)
        ));
        assert_eq!(
            replay
                .apply(&principal, "first", mutations(&[1., 0.]))
                .await
                .unwrap(),
            ack
        );
        let read = engine.read(&principal, id).await.unwrap();
        assert_eq!(read.cursor, next.last_sequence);
        assert_eq!(read.records["row"].document.vector, [0., 1.]);
    }

    #[tokio::test]
    async fn unaccounted_slot_backend_is_not_allowed_to_bypass_uuid_accounting() {
        let backend = Arc::new(object_store::memory::InMemory::new());
        let unaccounted = Arc::new(UnaccountedSlotMetadata {
            inner: Arc::new(
                ObjectMetadata::new(backend.clone(), "slot_root_capability", None).unwrap(),
            ),
            calls: AtomicUsize::new(0),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(backend));
        let metadata: Arc<dyn Metadata> = unaccounted.clone();
        let blobs: Arc<dyn crate::storage::BlobStore> = blobs;
        let backend = RootBackend {
            schema: None,
            metadata: &metadata,
            blobs: &blobs,
            cell_placement: None,
        };
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        let (batch, _, digest) = s3v_ingest::prepare_batch(
            &id,
            &schema,
            "quota-capability",
            vec![crate::model::Mutation::Upsert {
                document: crate::model::Document {
                    key: "near".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .unwrap()
        .into_parts();
        let writer = WriterToken {
            owner: "writer".into(),
            epoch: 1,
        };
        let result =
            s3v_ingest::DurableBackend::commit_slot(&backend, &id, &writer, &batch, &digest, &[])
                .await
                .unwrap();
        assert!(result.is_none());
        assert_eq!(unaccounted.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn in_quota_slot_commit_skips_pre_lookup_while_quota_exceeded_replays() {
        use crate::{
            Error,
            engine::{Engine, Principal},
            model::{Document, Mutation},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;
        use std::sync::atomic::AtomicBool;

        struct QuotaSpyMetadata {
            inner: Arc<ObjectMetadata>,
            reject_quota: AtomicBool,
            lookup_before_append_calls: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl Metadata for QuotaSpyMetadata {
            async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
                self.inner.create_index(id, schema).await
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
                request_id: &str,
                digest: &str,
            ) -> Result<Option<CommitToken>> {
                self.inner.lookup_request(id, request_id, digest).await
            }

            async fn lookup_before_append(
                &self,
                id: &IndexId,
                request_id: &str,
                digest: &str,
            ) -> Result<Option<CommitToken>> {
                self.lookup_before_append_calls
                    .fetch_add(1, Ordering::SeqCst);
                self.inner
                    .lookup_before_append(id, request_id, digest)
                    .await
            }

            async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
                self.inner.commit(request).await
            }

            fn slot_commit_accounting(&self) -> crate::metadata::SlotCommitAccounting {
                self.inner.slot_commit_accounting()
            }

            async fn preflight_write_quota(
                &self,
                id: &IndexId,
                changes: &[crate::quota::RecordChange],
            ) -> Result<()> {
                if self.reject_quota.load(Ordering::SeqCst) {
                    return Err(Error::QuotaExceeded("index_records"));
                }
                self.inner.preflight_write_quota(id, changes).await
            }

            async fn commit_slot(
                &self,
                id: &IndexId,
                writer: &WriterToken,
                batch: &WalBatch,
                digest: &str,
                changes: &[crate::quota::RecordChange],
            ) -> Result<Option<CommitToken>> {
                self.inner
                    .commit_slot(id, writer, batch, digest, changes)
                    .await
            }

            async fn commit_grouped_manifest_slot(
                &self,
                id: &IndexId,
                writer: &WriterToken,
                batch: &WalBatch,
                digest: &str,
                changes: &[crate::quota::RecordChange],
                members: &[(&str, usize)],
            ) -> Result<Option<CommitToken>> {
                self.inner
                    .commit_grouped_manifest_slot(id, writer, batch, digest, changes, members)
                    .await
            }

            async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
                self.inner.snapshot(id).await
            }
        }

        let store = Arc::new(InMemory::new());
        let inner = Arc::new(ObjectMetadata::new(store.clone(), "spy", None).unwrap());
        let spy = Arc::new(QuotaSpyMetadata {
            inner,
            reject_quota: AtomicBool::new(false),
            lookup_before_append_calls: AtomicUsize::new(0),
        });
        let engine = Engine::new(spy.clone(), Arc::new(ObjectStoreBlob::new(store)));
        let principal = Principal::local("tenant".into()).unwrap();
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "writer")
            .await
            .unwrap();
        let mutations = vec![Mutation::Upsert {
            document: Document {
                key: "k1".into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }];

        // In-quota slot commit skips pre-commit_slot lookup_before_append.
        let first = engine
            .apply(&principal, &id, &writer, "req-1", mutations.clone())
            .await
            .unwrap();
        assert_eq!(spy.lookup_before_append_calls.load(Ordering::SeqCst), 0);

        // When preflight rejects with QuotaExceeded, an already-committed request still replays.
        spy.reject_quota.store(true, Ordering::SeqCst);
        let replayed = engine
            .apply(&principal, &id, &writer, "req-1", mutations.clone())
            .await
            .unwrap();
        assert_eq!(replayed, first);
        assert_eq!(spy.lookup_before_append_calls.load(Ordering::SeqCst), 1);

        // A brand-new request under QuotaExceeded surfaces QuotaExceeded after lookup miss.
        let fresh_err = engine
            .apply(&principal, &id, &writer, "req-2", mutations)
            .await
            .unwrap_err();
        assert!(matches!(fresh_err, Error::QuotaExceeded("index_records")));
        assert_eq!(spy.lookup_before_append_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn cell_placement_cutover_ratchets_durable_epoch_and_fences_partitioned_source_writer() {
        use crate::{
            Error,
            engine::{Engine, Principal},
        };
        let store = Arc::new(object_store::memory::InMemory::new());
        let shared_meta = Arc::new(ObjectMetadata::new(store.clone(), "cellfence", None).unwrap());
        let shared_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(store));

        let v1_json = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-src",
                "placement_version": 1,
                "writer_fence_epoch": 1
            }
        }"#;
        let src_fence =
            Arc::new(crate::CellPlacementFence::from_json("cell-src".into(), v1_json).unwrap());
        let dst_fence =
            Arc::new(crate::CellPlacementFence::from_json("cell-dst".into(), v1_json).unwrap());

        let engine_src = Engine::new(shared_meta.clone(), shared_blobs.clone())
            .with_cell_placement_fence(src_fence.clone());
        let engine_dst = Engine::new(shared_meta.clone(), shared_blobs)
            .with_cell_placement_fence(dst_fence.clone());

        let principal = Principal::local("acme".into()).unwrap();
        let id = IndexId {
            tenant: "acme".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        engine_src
            .create_index(&principal, &id, &schema)
            .await
            .unwrap();
        let src_writer = engine_src
            .resolve_publication_writer(&principal, &id, "writer-src", None)
            .await
            .unwrap();
        let stale_src_token = src_writer.writer.clone();
        assert_eq!(stale_src_token.epoch, 2);

        let doc = |key: &str, v: [f32; 2]| {
            vec![crate::model::Mutation::Upsert {
                document: crate::model::Document {
                    key: key.into(),
                    vector: v.into(),
                    metadata: Default::default(),
                    text: None,
                },
            }]
        };
        src_writer
            .apply(&principal, "req-src-1", doc("k1", [1.0, 0.0]))
            .await
            .unwrap();

        // While cell-src has NOT yet seen the reload (partitioned), cell-dst receives v2/epoch=3.
        let v2_json = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-dst",
                "placement_version": 2,
                "writer_fence_epoch": 3
            }
        }"#;
        dst_fence.reload_from_json(v2_json).unwrap();

        let dst_writer = engine_dst
            .resolve_publication_writer(&principal, &id, "writer-dst", None)
            .await
            .unwrap();
        assert_eq!(
            crate::cell_placement::parse_cell_fence_epoch(&dst_writer.writer.owner),
            Some(3)
        );
        dst_writer
            .apply(&principal, "req-dst-1", doc("k2", [0.0, 1.0]))
            .await
            .unwrap();

        // Partitioned cell-src still has stale local fence (cell-src, epoch 1), yet its
        // held WriterToken is fenced at the local and durable metadata boundaries!
        let err_durable = engine_src
            .apply(
                &principal,
                &id,
                &stale_src_token,
                "req-src-stale",
                doc("k3", [1.0, 1.0]),
            )
            .await
            .unwrap_err();
        assert!(matches!(err_durable, Error::Fenced), "got {err_durable:?}");

        // Once cell-src reloads v2 placements, it rejects writes immediately without S3 roundtrips.
        src_fence.reload_from_json(v2_json).unwrap();
        let err_local = engine_src
            .resolve_publication_writer(&principal, &id, "writer-src", None)
            .await
            .err()
            .expect("must fail closed after reload");
        assert!(matches!(err_local, Error::Fenced), "got {err_local:?}");
    }

    #[tokio::test]
    async fn partitioned_source_writer_cannot_reclaim_after_destination_cutover() {
        use crate::{
            Error,
            engine::{Engine, Principal},
        };
        let store = Arc::new(object_store::memory::InMemory::new());
        let shared_meta = Arc::new(ObjectMetadata::new(store.clone(), "partfence", None).unwrap());
        let shared_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(store));

        // Tenant is already at cell-a, placement_version 2, writer_fence_epoch 3.
        let v2_src = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 2,
                "writer_fence_epoch": 3
            }
        }"#;
        let fence_a =
            Arc::new(crate::CellPlacementFence::from_json("cell-a".into(), v2_src).unwrap());
        let fence_b =
            Arc::new(crate::CellPlacementFence::from_json("cell-b".into(), v2_src).unwrap());

        let engine_a = Engine::new(shared_meta.clone(), shared_blobs.clone())
            .with_cell_placement_fence(fence_a);
        let engine_b =
            Engine::new(shared_meta, shared_blobs).with_cell_placement_fence(fence_b.clone());

        let principal = Principal::local("acme".into()).unwrap();
        let id = IndexId {
            tenant: "acme".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        let doc = |key: &str, v: [f32; 2]| {
            vec![crate::model::Mutation::Upsert {
                document: crate::model::Document {
                    key: key.into(),
                    vector: v.into(),
                    metadata: Default::default(),
                    text: None,
                },
            }]
        };

        engine_a
            .create_index(&principal, &id, &schema)
            .await
            .unwrap();
        let writer_a = engine_a
            .resolve_publication_writer(&principal, &id, "writer-a", None)
            .await
            .unwrap();
        assert_eq!(
            crate::cell_placement::parse_cell_fence_epoch(&writer_a.writer.owner),
            Some(3)
        );
        writer_a
            .apply(&principal, "req-a-1", doc("k1", [1.0, 0.0]))
            .await
            .unwrap();

        // Cutover moves tenant to cell-b at writer_fence_epoch = 4; fence_a misses reload (partition).
        let v3_dst = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-b",
                "placement_version": 3,
                "writer_fence_epoch": 4
            }
        }"#;
        fence_b.reload_from_json(v3_dst).unwrap();

        let writer_b = engine_b
            .resolve_publication_writer(&principal, &id, "writer-b", None)
            .await
            .unwrap();
        assert_eq!(
            crate::cell_placement::parse_cell_fence_epoch(&writer_b.writer.owner),
            Some(4)
        );
        writer_b
            .apply(&principal, "req-b-1", doc("k2", [0.0, 1.0]))
            .await
            .unwrap();

        // Partitioned pod in cell-a (still holding stale fence_epoch = 3) tries to acquire a new
        // writer via resolve_publication_writer. It must fail closed (Error::Fenced) and must NOT
        // reclaim ownership away from writer-b at fence_epoch 4!
        let err_reclaim = engine_a
            .resolve_publication_writer(&principal, &id, "writer-a-rejoin", None)
            .await
            .err()
            .expect(
                "partitioned source at stale fence_epoch 3 must not reclaim from fence_epoch 4",
            );
        assert!(matches!(err_reclaim, Error::Fenced), "got {err_reclaim:?}");

        // cell-b retains ownership and continues writing at fence_epoch 4.
        let writer_b_again = engine_b
            .resolve_publication_writer(&principal, &id, "writer-b", None)
            .await
            .unwrap();
        assert_eq!(
            crate::cell_placement::parse_cell_fence_epoch(&writer_b_again.writer.owner),
            Some(4)
        );
        writer_b_again
            .apply(&principal, "req-b-2", doc("k3", [1.0, 1.0]))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn cutover_from_initial_fence_epoch_1_to_2_and_same_owner_partitioned_restart_fencing() {
        use crate::{
            Error,
            engine::{Engine, Principal},
        };
        // Use independent ObjectMetadata instances over shared object storage so in-memory
        // attempt maps never mask cross-pod/restart fencing, and share identical base owner "api".
        let store = Arc::new(object_store::memory::InMemory::new());
        let shared_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()));
        let mk_engine = |cell_id: &str, json: &[u8]| {
            let meta = Arc::new(ObjectMetadata::new(store.clone(), "sameowner", None).unwrap());
            let fence =
                Arc::new(crate::CellPlacementFence::from_json(cell_id.into(), json).unwrap());
            (
                Engine::new(meta, shared_blobs.clone()).with_cell_placement_fence(fence.clone()),
                fence,
            )
        };

        let v1_cell_a = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 1,
                "writer_fence_epoch": 1
            }
        }"#;
        let v2_cell_b = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-b",
                "placement_version": 2,
                "writer_fence_epoch": 2
            }
        }"#;
        let v3_cell_a = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-b",
                "placement_version": 3,
                "writer_fence_epoch": 3
            }
        }"#;
        let v4_cell_b = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-c",
                "placement_version": 4,
                "writer_fence_epoch": 4
            }
        }"#;

        let (engine_a1, _fence_a1) = mk_engine("cell-a", v1_cell_a);
        let principal = Principal::local("acme".into()).unwrap();
        let id = IndexId {
            tenant: "acme".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        let doc = |key: &str, v: [f32; 2]| {
            vec![crate::model::Mutation::Upsert {
                document: crate::model::Document {
                    key: key.into(),
                    vector: v.into(),
                    metadata: Default::default(),
                    text: None,
                },
            }]
        };

        engine_a1
            .create_index(&principal, &id, &schema)
            .await
            .unwrap();
        let w_a1 = engine_a1
            .resolve_publication_writer(&principal, &id, "api", None)
            .await
            .unwrap();
        assert_eq!(w_a1.writer.owner, "cf1__api");
        assert_eq!(w_a1.writer.epoch, 2);
        w_a1.apply(&principal, "req-1", doc("k1", [1.0, 0.0]))
            .await
            .unwrap();

        // Control-plane cutover 1 -> 2 lands cleanly on cell-b even though durable slot epoch is 2.
        let (engine_b2, _fence_b2) = mk_engine("cell-b", v2_cell_b);
        let w_b2 = engine_b2
            .resolve_publication_writer(&principal, &id, "api", None)
            .await
            .unwrap();
        assert_eq!(w_b2.writer.owner, "cf2__api");
        assert_eq!(w_b2.writer.epoch, 3);
        w_b2.apply(&principal, "req-2", doc("k2", [0.0, 1.0]))
            .await
            .unwrap();

        // Fresh/restarted pod in partitioned cell-a (same base owner "api", stale fence_epoch 1)
        // must fail closed on resolve_publication_writer, ensure_api_writer, and claim_writer.
        let (engine_a_restarted, _) = mk_engine("cell-a", v1_cell_a);
        for err in [
            engine_a_restarted
                .resolve_publication_writer(&principal, &id, "api", None)
                .await
                .err()
                .unwrap(),
            engine_a_restarted
                .ensure_api_writer(&principal, &id, "api")
                .await
                .err()
                .unwrap(),
            engine_a_restarted
                .claim_writer(&principal, &id, "api")
                .await
                .err()
                .unwrap(),
        ] {
            assert!(matches!(err, Error::Fenced), "got {err:?}");
        }

        // Advance to fence_epoch 3 -> 4 and verify restarted cell-b (stale epoch 3, same "api")
        // also fails closed once cell-c establishes fence_epoch 4.
        let (engine_b3, _) = mk_engine("cell-b", v3_cell_a);
        let w_b3 = engine_b3
            .resolve_publication_writer(&principal, &id, "api", None)
            .await
            .unwrap();
        assert_eq!(w_b3.writer.owner, "cf3__api");
        w_b3.apply(&principal, "req-3", doc("k3", [1.0, 1.0]))
            .await
            .unwrap();

        let (engine_c4, _) = mk_engine("cell-c", v4_cell_b);
        let w_c4 = engine_c4
            .resolve_publication_writer(&principal, &id, "api", None)
            .await
            .unwrap();
        assert_eq!(w_c4.writer.owner, "cf4__api");
        w_c4.apply(&principal, "req-4", doc("k4", [0.5, 0.5]))
            .await
            .unwrap();

        let (engine_b3_restarted, _) = mk_engine("cell-b", v3_cell_a);
        assert!(matches!(
            engine_b3_restarted
                .resolve_publication_writer(&principal, &id, "api", None)
                .await,
            Err(Error::Fenced)
        ));

        // Destination continues writing cleanly with zero fencing errors.
        let w_c4_again = engine_c4
            .resolve_publication_writer(&principal, &id, "api", None)
            .await
            .unwrap();
        w_c4_again
            .apply(&principal, "req-5", doc("k5", [0.25, 0.75]))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn assigned_writer_route_respects_cell_fence_without_ratcheting_past_predecessor_plus_one()
     {
        use crate::{
            Error,
            engine::{Engine, Principal},
        };
        let store = Arc::new(object_store::memory::InMemory::new());
        let shared_meta =
            Arc::new(ObjectMetadata::new(store.clone(), "assignedfence", None).unwrap());
        let shared_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(store));

        let v1_json = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 1,
                "writer_fence_epoch": 2
            }
        }"#;
        let fence_a =
            Arc::new(crate::CellPlacementFence::from_json("cell-a".into(), v1_json).unwrap());
        let engine =
            Engine::new(shared_meta, shared_blobs).with_cell_placement_fence(fence_a.clone());

        let principal = Principal::local("acme".into()).unwrap();
        let id = IndexId {
            tenant: "acme".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        let doc = |key: &str, v: [f32; 2]| {
            vec![crate::model::Mutation::Upsert {
                document: crate::model::Document {
                    key: key.into(),
                    vector: v.into(),
                    metadata: Default::default(),
                    text: None,
                },
            }]
        };

        engine.create_index(&principal, &id, &schema).await.unwrap();
        let first_writer = engine
            .resolve_publication_writer(&principal, &id, "writer-1", None)
            .await
            .unwrap();
        let predecessor = first_writer.writer.clone();
        assert_eq!(predecessor.owner, "cf2__writer-1");
        assert_eq!(predecessor.epoch, 2);
        first_writer
            .apply(&principal, "req-1", doc("k1", [1.0, 0.0]))
            .await
            .unwrap();

        // Stale lower fence epoch (1 < predecessor's 2) fails closed without modifying durable state.
        let v_stale = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 1,
                "writer_fence_epoch": 1
            }
        }"#;
        fence_a.reload_from_json(v_stale).unwrap();
        let err_stale = engine
            .resolve_publication_writer(&principal, &id, "writer-2", Some(&predecessor))
            .await
            .err()
            .expect("stale placement fence must reject higher predecessor fence epoch");
        assert!(matches!(err_stale, Error::Fenced), "got {err_stale:?}");

        // Higher fence epoch (3 >= 2) transfers via assigned route at exact predecessor.epoch + 1
        // (= 3) without ratcheting, and keeps subsequent assigned writes working.
        let v2_json = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 2,
                "writer_fence_epoch": 3
            }
        }"#;
        fence_a.reload_from_json(v2_json).unwrap();
        let assigned_1 = engine
            .resolve_publication_writer(&principal, &id, "writer-2", Some(&predecessor))
            .await
            .unwrap();
        assert_eq!(assigned_1.writer.owner, "cf3__writer-2");
        assert_eq!(assigned_1.writer.epoch, 3);
        assigned_1
            .apply(&principal, "req-2", doc("k2", [0.0, 1.0]))
            .await
            .unwrap();

        let assigned_2 = engine
            .resolve_publication_writer(&principal, &id, "writer-2", Some(&predecessor))
            .await
            .unwrap();
        assert_eq!(assigned_2.writer.owner, "cf3__writer-2");
        assert_eq!(assigned_2.writer.epoch, 3);
        assigned_2
            .apply(&principal, "req-3", doc("k3", [1.0, 1.0]))
            .await
            .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_placement_reload_never_falls_through_to_unrestricted_claim() {
        use crate::{
            Error,
            engine::{Engine, Principal},
        };
        let store = Arc::new(object_store::memory::InMemory::new());
        let meta_a = Arc::new(ObjectMetadata::new(store.clone(), "reloadatomic", None).unwrap());
        let meta_b = Arc::new(ObjectMetadata::new(store.clone(), "reloadatomic", None).unwrap());
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(store));

        let v1_cell_a = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 1,
                "writer_fence_epoch": 1
            }
        }"#;
        let v2_cell_b = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-b",
                "placement_version": 2,
                "writer_fence_epoch": 2
            }
        }"#;
        let fence_a =
            Arc::new(crate::CellPlacementFence::from_json("cell-a".into(), v1_cell_a).unwrap());
        let fence_b =
            Arc::new(crate::CellPlacementFence::from_json("cell-b".into(), v2_cell_b).unwrap());
        let engine_a =
            Arc::new(Engine::new(meta_a, blobs.clone()).with_cell_placement_fence(fence_a.clone()));
        let engine_b = Engine::new(meta_b.clone(), blobs).with_cell_placement_fence(fence_b);

        let principal = Principal::local("acme".into()).unwrap();
        let id = IndexId {
            tenant: "acme".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        engine_a
            .create_index(&principal, &id, &schema)
            .await
            .unwrap();

        let b_writer = engine_b
            .resolve_publication_writer(&principal, &id, "api", None)
            .await
            .unwrap();
        assert_eq!(b_writer.writer.owner, "cf2__api");
        let b_epoch = b_writer.writer.epoch;

        // Part 1: Deterministic single-lock & single-acquisition proof across all 3 entrypoints.
        // Attempting an unplaced reload `{}` directly between owner check and epoch lookup must
        // be blocked because the read guard is held atomically across resolve_write_fence.
        {
            use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

            let interleaved_reload = Arc::new(AtomicBool::new(false));
            let hook_calls = Arc::new(AtomicUsize::new(0));
            fence_a.set_after_owner_check_hook(Some(Arc::new({
                let interleaved_reload = interleaved_reload.clone();
                let hook_calls = hook_calls.clone();
                move |f| {
                    hook_calls.fetch_add(1, Ordering::SeqCst);
                    if f.try_reload_from_json(b"{}").unwrap() {
                        interleaved_reload.store(true, Ordering::SeqCst);
                    }
                }
            })));

            for step in 0..3 {
                fence_a.reset_read_lock_acquisitions();
                hook_calls.store(0, Ordering::SeqCst);
                interleaved_reload.store(false, Ordering::SeqCst);
                let res = match step {
                    0 => engine_a
                        .resolve_publication_writer(&principal, &id, "api", None)
                        .await
                        .map(|_| ()),
                    1 => engine_a
                        .claim_writer(&principal, &id, "api")
                        .await
                        .map(|_| ()),
                    _ => engine_a
                        .ensure_api_writer(&principal, &id, "api")
                        .await
                        .map(|_| ()),
                };
                assert!(
                    matches!(res, Err(Error::Fenced)),
                    "entrypoint {step} must fail closed with Error::Fenced, got {res:?}"
                );
                assert!(
                    !interleaved_reload.load(Ordering::SeqCst),
                    "entrypoint {step} must block interleaved reload while resolving write fence"
                );
                assert_eq!(
                    hook_calls.load(Ordering::SeqCst),
                    1,
                    "entrypoint {step} must run after-owner hook once"
                );
                assert_eq!(
                    fence_a.read_lock_acquisitions(),
                    1,
                    "entrypoint {step} must acquire placement read lock exactly once"
                );
            }
            fence_a.set_after_owner_check_hook(None);
        }

        // Part 2: Multi-thread concurrent placement reloads with bounded synchronization waits.
        let sync_timeout = std::time::Duration::from_secs(5);
        for round in 0..32 {
            fence_a.reload_from_json(v1_cell_a).unwrap();
            let barrier = Arc::new(tokio::sync::Barrier::new(4));
            let reload_task = tokio::spawn({
                let fence_a = fence_a.clone();
                let barrier = barrier.clone();
                async move {
                    tokio::time::timeout(sync_timeout, barrier.wait())
                        .await
                        .expect("reload_task barrier timed out");
                    fence_a.reload_from_json(v2_cell_b).unwrap();
                }
            });
            let acquire_1 = tokio::spawn({
                let engine_a = engine_a.clone();
                let principal = principal.clone();
                let id = id.clone();
                let barrier = barrier.clone();
                async move {
                    tokio::time::timeout(sync_timeout, barrier.wait())
                        .await
                        .expect("acquire_1 barrier timed out");
                    engine_a
                        .resolve_publication_writer(&principal, &id, "api", None)
                        .await
                        .map(|_| ())
                }
            });
            let acquire_2 = tokio::spawn({
                let engine_a = engine_a.clone();
                let principal = principal.clone();
                let id = id.clone();
                let barrier = barrier.clone();
                async move {
                    tokio::time::timeout(sync_timeout, barrier.wait())
                        .await
                        .expect("acquire_2 barrier timed out");
                    engine_a.claim_writer(&principal, &id, "api").await
                }
            });
            let acquire_3 = tokio::spawn({
                let engine_a = engine_a.clone();
                let principal = principal.clone();
                let id = id.clone();
                let barrier = barrier.clone();
                async move {
                    tokio::time::timeout(sync_timeout, barrier.wait())
                        .await
                        .expect("acquire_3 barrier timed out");
                    engine_a.ensure_api_writer(&principal, &id, "api").await
                }
            });
            tokio::time::timeout(sync_timeout, reload_task)
                .await
                .expect("reload_task join timed out")
                .unwrap();
            for res in [
                tokio::time::timeout(sync_timeout, acquire_1)
                    .await
                    .expect("acquire_1 join timed out")
                    .unwrap(),
                tokio::time::timeout(sync_timeout, acquire_2)
                    .await
                    .expect("acquire_2 join timed out")
                    .unwrap()
                    .map(|_| ()),
                tokio::time::timeout(sync_timeout, acquire_3)
                    .await
                    .expect("acquire_3 join timed out")
                    .unwrap()
                    .map(|_| ()),
            ] {
                assert!(
                    matches!(res, Err(Error::Fenced)),
                    "round {round} must fail closed with Error::Fenced, got {res:?}"
                );
            }
        }

        // After reload settles, every acquisition entrypoint fails closed and cell-b's cf2__api
        // allocation remains intact at its exact original slot epoch.
        for err in [
            engine_a
                .resolve_publication_writer(&principal, &id, "api", None)
                .await
                .err()
                .unwrap(),
            engine_a
                .claim_writer(&principal, &id, "api")
                .await
                .err()
                .unwrap(),
            engine_a
                .ensure_api_writer(&principal, &id, "api")
                .await
                .err()
                .unwrap(),
        ] {
            assert!(matches!(err, Error::Fenced), "got {err:?}");
        }

        let b_reused = engine_b
            .resolve_publication_writer(&principal, &id, "api", None)
            .await
            .unwrap();
        assert_eq!(b_reused.writer.owner, "cf2__api");
        assert_eq!(b_reused.writer.epoch, b_epoch);
    }
}
