//! Serial ownership acquisition for a fresh, exclusively slot-managed incarnation.
use crate::{CommitError, Result, identifier, object::CipherAdapter};
use bytes::Bytes;
use object_store::ObjectStore;
use s3v_format::{FormatError, control, layout, slot};
use s3v_objstore::provider_timing::{PublicationStage, publication_phase};
use s3v_objstore::{
    BlobStore, ConditionalState, Error, ImmutableIoBudget, ObjectCipher, ObjectStoreBlob, Versioned,
};
use s3v_proto::*;
use serde::{Deserialize, Serialize};
use std::{sync::Arc, time::Duration};

const CONTROL: &str = "slot-control";
const WRITER_LEASE: &str = "writer-lease";
pub const WRITER_LEASE_FORMAT: u32 = 1;
const ORIGIN_ID: &str = "00000000-0000-0000-0000-000000000000";
const CAS_ATTEMPTS: usize = 8;
const DEADLINE: Duration = Duration::from_secs(30);

/// Object-backed conditional writer lease allowing standby failover once TTL expires.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WriterLease {
    pub format: u32,
    pub index: IndexId,
    pub owner: String,
    pub epoch: u64,
    pub endpoint: String,
    pub acquired_at_ms: u64,
    pub expires_at_ms: u64,
}

#[derive(Debug)]
pub struct SlotClaim {
    pub writer: WriterAttempt,
    pub base: SlotCutIdentity,
    pub frontier: SlotFrontier,
    pub fence: ObjectRef,
    pub next_slot: u64,
}

#[derive(Debug)]
pub(crate) struct SlotAdmission {
    pub writer: WriterAttempt,
    pub base: SlotCutIdentity,
    pub frontier: SlotFrontier,
}

pub(crate) struct FenceObservation {
    pub object: ObjectRef,
    pub record: SlotRecord,
}

#[derive(Clone, Copy)]
pub(crate) struct ClaimBudget<'a> {
    pub root: Option<&'a SlotRootIdentity>,
    pub claims: usize,
}

pub(crate) struct SelectedSlot {
    /// `None` is an immutable-source reconstruction with no mutable
    /// predecessor; Root publication must reject it before any write.
    pub raw: Option<Versioned>,
    pub control: SlotControl,
    pub cut: SealedCut,
    pub frontier: SlotFrontier,
    pub next_slot: u64,
}

impl SelectedSlot {
    pub fn bytes(&self) -> Result<&Bytes> {
        self.raw
            .as_ref()
            .map(|raw| &raw.bytes)
            .ok_or_else(|| CommitError::Corrupt("slot control has no current predecessor".into()))
    }
}

enum ClaimSelection {
    Selected(SelectedSlot),
    Origin {
        control: SlotControl,
        cut: SealedCut,
    },
}

struct FenceProbe {
    next_slot: u64,
    remaining: usize,
}

struct ProbedClaim {
    prior: Option<Versioned>,
    control: SlotControl,
    frontier: SlotFrontier,
    probe: FenceProbe,
}

/// The caller must dedicate the physical index incarnation to this protocol.
/// The old head check detects existing state, but cannot exclude concurrent
/// legacy creation across two distinct control keys.
pub struct SlotClaims {
    pub(crate) state: ConditionalState,
    pub(crate) blobs: ObjectStoreBlob,
    pub(crate) namespace: String,
}

impl SlotClaims {
    /// Supply a backend with conditional mutations enabled and SDK retries disabled.
    pub fn new(
        backend: Arc<dyn ObjectStore>,
        namespace: &str,
        cipher: Option<Arc<dyn ObjectCipher>>,
    ) -> Result<Self> {
        let cipher = cipher.map(|cipher| Arc::new(CipherAdapter(cipher)));
        let mut blobs = ObjectStoreBlob::new(backend.clone()).with_conditional_blobs();
        if let Some(cipher) = &cipher {
            blobs = blobs.with_encryption(cipher.clone());
        }
        Ok(Self {
            state: ConditionalState::new(backend, namespace, cipher)?,
            blobs,
            namespace: namespace.into(),
        })
    }

    pub fn with_shared_io_budget(mut self, budget: &ImmutableIoBudget) -> Self {
        self.blobs = self.blobs.with_shared_io_budget(budget);
        self
    }

    pub(crate) fn with_shared_operations(
        mut self,
        operations: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        self.state = self.state.with_shared_operations(operations);
        self
    }

    pub(crate) fn with_shared_conditional_budget(
        mut self,
        budget: &s3v_objstore::ConditionalOperationBudget,
    ) -> Self {
        self.state = self.state.with_shared_conditional_budget(budget);
        self
    }

    pub fn with_spaces_etags(mut self, enabled: bool) -> Self {
        self.state = self.state.with_spaces_etags(enabled);
        self
    }

    pub fn with_read_backend(mut self, read_backend: Arc<dyn ObjectStore>) -> Self {
        let conditional = self.blobs.conditional_backend();
        self.blobs = self
            .blobs
            .with_routed_backends(read_backend.clone(), conditional);
        self.state = self.state.with_read_backend(read_backend);
        self
    }

    pub async fn release_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        epoch: u64,
    ) -> Result<WriterLease> {
        layout::validate_index_id(id)?;
        layout::validate_resource_id(owner)?;
        let Some(raw) = self.state.read(id, WRITER_LEASE).await? else {
            return Err(CommitError::NotFound);
        };
        let existing = parse_writer_lease(id, &raw.bytes)?;
        if existing.owner != owner || existing.epoch != epoch {
            return Err(CommitError::GenerationConflict);
        }
        let released = WriterLease {
            expires_at_ms: 0,
            ..existing
        };
        let bytes = Bytes::from(serde_json::to_vec(&released)?);
        if !self
            .state
            .write(id, WRITER_LEASE, Some(&raw), bytes)
            .await?
        {
            return Err(CommitError::GenerationConflict);
        }
        Ok(released)
    }

    pub async fn read_writer_lease(&self, id: &IndexId) -> Result<Option<WriterLease>> {
        layout::validate_index_id(id)?;
        let Some(raw) = self.state.read(id, WRITER_LEASE).await? else {
            return Ok(None);
        };
        parse_writer_lease(id, &raw.bytes).map(Some)
    }

    pub async fn acquire_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        endpoint: &str,
        now_ms: u64,
        ttl_ms: u64,
    ) -> Result<WriterLease> {
        validate_lease_inputs(id, owner, endpoint, now_ms, ttl_ms)?;
        let expires_at_ms = lease_expiry(now_ms, ttl_ms)?;
        let prior = self.state.read(id, WRITER_LEASE).await?;
        let (prior_ref, epoch) = match prior.as_ref() {
            None => (None, 1),
            Some(raw) => {
                let existing = parse_writer_lease(id, &raw.bytes)?;
                if now_ms < existing.expires_at_ms {
                    return Err(CommitError::GenerationConflict);
                }
                (Some(raw), increment(existing.epoch)?)
            }
        };
        let lease = WriterLease {
            format: WRITER_LEASE_FORMAT,
            index: id.clone(),
            owner: owner.into(),
            epoch,
            endpoint: endpoint.into(),
            acquired_at_ms: now_ms,
            expires_at_ms,
        };
        let bytes = Bytes::from(serde_json::to_vec(&lease)?);
        if !self.state.write(id, WRITER_LEASE, prior_ref, bytes).await? {
            return Err(CommitError::GenerationConflict);
        }
        Ok(lease)
    }

    pub async fn renew_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        epoch: u64,
        endpoint: &str,
        now_ms: u64,
        ttl_ms: u64,
    ) -> Result<WriterLease> {
        validate_lease_inputs(id, owner, endpoint, now_ms, ttl_ms)?;
        let expires_at_ms = lease_expiry(now_ms, ttl_ms)?;
        let Some(raw) = self.state.read(id, WRITER_LEASE).await? else {
            return Err(CommitError::NotFound);
        };
        let existing = parse_writer_lease(id, &raw.bytes)?;
        if existing.owner != owner || existing.epoch != epoch || now_ms >= existing.expires_at_ms {
            return Err(CommitError::GenerationConflict);
        }
        let renewed = WriterLease {
            endpoint: endpoint.into(),
            expires_at_ms,
            ..existing
        };
        let bytes = Bytes::from(serde_json::to_vec(&renewed)?);
        if !self
            .state
            .write(id, WRITER_LEASE, Some(&raw), bytes)
            .await?
        {
            return Err(CommitError::GenerationConflict);
        }
        Ok(renewed)
    }

    pub async fn takeover_expired_writer_lease(
        &self,
        id: &IndexId,
        owner: &str,
        endpoint: &str,
        now_ms: u64,
        ttl_ms: u64,
    ) -> Result<WriterLease> {
        validate_lease_inputs(id, owner, endpoint, now_ms, ttl_ms)?;
        let expires_at_ms = lease_expiry(now_ms, ttl_ms)?;
        let Some(raw) = self.state.read(id, WRITER_LEASE).await? else {
            return Err(CommitError::NotFound);
        };
        let existing = parse_writer_lease(id, &raw.bytes)?;
        if now_ms < existing.expires_at_ms {
            return Err(CommitError::GenerationConflict);
        }
        let lease = WriterLease {
            format: WRITER_LEASE_FORMAT,
            index: id.clone(),
            owner: owner.into(),
            epoch: increment(existing.epoch)?,
            endpoint: endpoint.into(),
            acquired_at_ms: now_ms,
            expires_at_ms,
        };
        let bytes = Bytes::from(serde_json::to_vec(&lease)?);
        if !self
            .state
            .write(id, WRITER_LEASE, Some(&raw), bytes)
            .await?
        {
            return Err(CommitError::GenerationConflict);
        }
        Ok(lease)
    }

    pub(crate) async fn reject_legacy_head(&self, id: &IndexId) -> Result<()> {
        if self.state.read(id, "head").await?.is_some() {
            Err(CommitError::AlreadyExists)
        } else {
            Ok(())
        }
    }

    pub(crate) async fn selected(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
    ) -> Result<SelectedSlot> {
        let raw = self.current_control(id).await?;
        self.selected_control(id, schema, raw).await
    }

    pub(crate) async fn current_control(&self, id: &IndexId) -> Result<Versioned> {
        self.read_current_control(id, false).await
    }

    pub(crate) async fn read_current_control(
        &self,
        id: &IndexId,
        overlap: bool,
    ) -> Result<Versioned> {
        self.read_current_control_with_legacy_head(id, overlap, true)
            .await
    }

    pub(crate) async fn read_current_control_with_legacy_head(
        &self,
        id: &IndexId,
        overlap: bool,
        check_legacy_head: bool,
    ) -> Result<Versioned> {
        let control = || {
            publication_phase(
                PublicationStage::CurrentControlRead,
                self.state.read(id, CONTROL),
            )
        };
        let observed = if check_legacy_head {
            let head = publication_phase(
                PublicationStage::LegacyHeadCheck,
                self.reject_legacy_head(id),
            );
            if overlap {
                // A failed compatibility check takes precedence and cancels the speculative read.
                let ((), result) = tokio::try_join!(biased; head, async { Ok(control().await) })?;
                match result {
                    Err(s3v_objstore::Error::Capacity(reason))
                        if reason == "object coordination operations" =>
                    {
                        control().await
                    }
                    other => other,
                }
            } else {
                head.await?;
                control().await
            }
        } else {
            control().await
        };
        observed?.ok_or(CommitError::NotFound)
    }

    /// The raw value must be the exact slot-control read used for the later CAS.
    pub(crate) async fn selected_control(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        raw: Versioned,
    ) -> Result<SelectedSlot> {
        let control = self.parse_control(id, schema, &raw.bytes)?;
        publication_phase(
            PublicationStage::SelectedCutAuthentication,
            self.authenticate_control(id, schema, control, Some(raw)),
        )
        .await
    }

    pub(crate) fn parse_control(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        bytes: &Bytes,
    ) -> Result<SlotControl> {
        let key = layout::coordination_context(
            &self.namespace,
            id,
            layout::CoordinationKind::SlotControl,
        )?
        .object_key;
        control::decode_control(bytes, &self.namespace, id, schema, &key).map_err(codec)
    }

    /// Authenticate immutable archived control without inventing a current CAS
    /// predecessor. This is read-only input; the SelectedSlot has raw = None.
    pub(crate) async fn decoded_control(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        control: SlotControl,
    ) -> Result<SelectedSlot> {
        self.authenticate_control(id, schema, control, None).await
    }

    pub(crate) async fn authenticate_control(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        control: SlotControl,
        raw: Option<Versioned>,
    ) -> Result<SelectedSlot> {
        let object = &control.sealed_cut.object;
        let body = self.blobs.get(object).await?;
        let (cut, frontier) =
            control::decode_control_cut(&body, &control, id, schema).map_err(codec)?;
        let next_slot = frontier
            .last_sealed_slot
            .checked_add(1)
            .ok_or_else(|| CommitError::Capacity("physical slot space exhausted".into()))?;
        Ok(SelectedSlot {
            raw,
            control,
            cut,
            frontier,
            next_slot,
        })
    }

    /// Each call allocates a new private attempt. The result describes the last
    /// observed control and fence; a later mutation must fence on control again.
    pub async fn claim(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        owner: &str,
    ) -> Result<SlotClaim> {
        self.claim_inner(id, schema, owner, None).await
    }

    /// Initial origin creation retains the legacy one-fence path. Rooted
    /// takeovers instead allocate first, then make durable observation pages.
    pub(crate) async fn claim_initializing(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        owner: &str,
        budget: ClaimBudget<'_>,
    ) -> Result<SlotClaim> {
        self.claim_inner(id, schema, owner, Some(budget)).await
    }

    async fn claim_inner(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        owner: &str,
        budget: Option<ClaimBudget<'_>>,
    ) -> Result<SlotClaim> {
        identifier(owner)?;
        crate::validate_schema(schema)?;
        tokio::time::timeout(DEADLINE, self.claim_bounded(id, schema, owner, budget))
            .await
            .map_err(|_| CommitError::UnknownOutcome)?
    }

    async fn claim_bounded(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        owner: &str,
        budget: Option<ClaimBudget<'_>>,
    ) -> Result<SlotClaim> {
        self.reject_legacy_head(id).await?;
        for _ in 0..CAS_ATTEMPTS {
            let selection = match self.state.read(id, CONTROL).await? {
                Some(prior) => {
                    ClaimSelection::Selected(self.selected_control(id, schema, prior).await?)
                }
                None => {
                    if self.blobs.observe_slot(id, 1).await?.is_some() {
                        if self.state.read(id, CONTROL).await?.is_some() {
                            continue;
                        }
                        return Err(CommitError::Corrupt("occupied slot without control".into()));
                    }
                    let (control, cut) = self.origin(id, schema).await?;
                    ClaimSelection::Origin { control, cut }
                }
            };
            let (prior, control, cut, frontier, next_slot, epoch) = match selection {
                ClaimSelection::Selected(selected) => {
                    let epoch = match &selected.control.allocation {
                        SlotAllocation::Allocated { writer } => writer.epoch,
                        SlotAllocation::Vacant {} => {
                            return Err(CommitError::Corrupt(
                                "occupied slot control has no allocated writer".into(),
                            ));
                        }
                    };
                    (
                        selected.raw,
                        selected.control,
                        selected.cut,
                        selected.frontier,
                        selected.next_slot,
                        epoch,
                    )
                }
                ClaimSelection::Origin { control, cut } => {
                    let frontier =
                        control::validate_control_cut(&control, &cut, id, schema).map_err(codec)?;
                    (None, control, cut, frontier, 1, 0)
                }
            };
            Self::check_budget(&control, budget)?;
            let remaining = Self::observation_capacity(&cut)?;
            let probe = self.probe(id, schema, next_slot, epoch, remaining).await?;
            let candidate = ProbedClaim {
                prior,
                control,
                frontier,
                probe,
            };
            return match self
                .allocate_and_fence(id, schema, owner, budget, candidate)
                .await?
            {
                Some(claim) => Ok(claim),
                None => continue,
            };
        }
        Err(CommitError::Capacity("slot control contention".into()))
    }

    pub(crate) async fn admit(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        predecessor: &SlotAllocation,
        attempt: (&str, &str),
        budget: ClaimBudget<'_>,
    ) -> Result<SlotAdmission> {
        let (owner, attempt_id) = attempt;
        identifier(owner)?;
        crate::validate_schema(schema)?;
        tokio::time::timeout(DEADLINE, async {
            self.reject_legacy_head(id).await?;
            for _ in 0..CAS_ATTEMPTS {
                let selection = match self.state.read(id, CONTROL).await? {
                    Some(prior) => {
                        ClaimSelection::Selected(self.selected_control(id, schema, prior).await?)
                    }
                    None => {
                        if self.blobs.observe_slot(id, 1).await?.is_some() {
                            if self.state.read(id, CONTROL).await?.is_some() {
                                continue;
                            }
                            return Err(CommitError::Corrupt(
                                "occupied slot without control".into(),
                            ));
                        }
                        let (control, cut) = self.origin(id, schema).await?;
                        ClaimSelection::Origin { control, cut }
                    }
                };
                let (prior, mut control, _cut, frontier) = match selection {
                    ClaimSelection::Selected(selected) => (
                        selected.raw,
                        selected.control,
                        selected.cut,
                        selected.frontier,
                    ),
                    ClaimSelection::Origin { control, cut } => {
                        let frontier = control::validate_control_cut(&control, &cut, id, schema)
                            .map_err(codec)?;
                        (None, control, cut, frontier)
                    }
                };
                if &control.allocation != predecessor {
                    return Err(CommitError::Fenced);
                }
                let base = control.sealed_cut.clone();
                let writer =
                    allocate_control_with_id(&mut control, owner, attempt_id, Some(budget))?;
                let published = control::encode_control(&control, id, schema).map_err(codec)?;
                match self
                    .state
                    .write(id, CONTROL, prior.as_ref(), published.clone())
                    .await
                {
                    Ok(true) => {}
                    Err(Error::UnknownOutcome) => self.confirm(id, &published, true).await?,
                    Err(error) => return Err(error.into()),
                    Ok(false) => continue,
                }
                // The selected cut and Root did not change at allocation. The
                // caller must still revalidate control before each later page.
                return Ok(SlotAdmission {
                    writer,
                    base,
                    frontier,
                });
            }
            Err(CommitError::Capacity("slot control contention".into()))
        })
        .await
        .map_err(|_| CommitError::UnknownOutcome)?
    }

    async fn origin(&self, id: &IndexId, schema: &IndexSchema) -> Result<(SlotControl, SealedCut)> {
        let origin = SealedCut {
            cut_version: SEALED_CUT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            cut_id: ORIGIN_ID.into(),
            compaction_generation: 0,
            body: CutBody::Origin {},
        };
        let key = control::cut_object_key(&origin, id, schema).map_err(codec)?;
        let payload = control::encode_cut(&origin, id, schema).map_err(codec)?;
        let observed = match self.blobs.observe_origin(id, ORIGIN_ID).await? {
            Some(observed) => observed,
            None => {
                let write = self.create(&key, payload.clone()).await?;
                let read = self.blobs.observe_origin(id, ORIGIN_ID).await;
                resolve_create(write, read)?
            }
        };
        if observed.1 != payload {
            return Err(CommitError::Corrupt(
                "origin does not match the expected record".into(),
            ));
        }
        Ok((
            SlotControl {
                control_version: SLOT_CONTROL_VERSION,
                index: id.clone(),
                schema_version: schema.version,
                revision: 0,
                allocation: SlotAllocation::Vacant {},
                sealed_cut: SlotCutIdentity {
                    cut_id: origin.cut_id.clone(),
                    terminal_slot: 0,
                    compaction_generation: 0,
                    object: observed.0,
                },
                root: None,
            },
            origin,
        ))
    }

    fn check_budget(control: &SlotControl, budget: Option<ClaimBudget<'_>>) -> Result<()> {
        let Some(budget) = budget else {
            if control.root.is_some() {
                return Err(CommitError::Invalid(
                    "slot Root ownership requires its exact claim budget".into(),
                ));
            }
            return Ok(());
        };
        if control.root.as_ref() != budget.root {
            return Err(CommitError::GenerationConflict);
        }
        if budget.claims >= crate::state::MAX_CLAIMS {
            return Err(CommitError::Capacity("writer claims".into()));
        }
        Ok(())
    }

    fn observation_capacity(cut: &SealedCut) -> Result<usize> {
        MAX_CUT_MEMBERS
            .checked_sub(control::cut_members(cut).len() + 1)
            .ok_or_else(|| {
                CommitError::Capacity("sealed cut membership limit; compaction required".into())
            })
    }

    /// Find the end of the existing dense physical prefix, within the actual
    /// remaining cut membership budget. No attempt has fenced the old owner yet.
    async fn probe(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        mut next_slot: u64,
        current_epoch: u64,
        mut remaining: usize,
    ) -> Result<FenceProbe> {
        loop {
            if next_slot == u64::MAX {
                return Err(CommitError::Capacity(
                    "physical slot space exhausted".into(),
                ));
            }
            let Some((_, body)) = self.blobs.observe_slot(id, next_slot).await? else {
                return Ok(FenceProbe {
                    next_slot,
                    remaining,
                });
            };
            let key = layout::slot_key(id, next_slot)?;
            let observed = slot::decode_slot(&body, id, schema, &key).map_err(codec)?;
            let epoch = match &observed {
                SlotRecord::Fence(fence) => fence.header.epoch,
                SlotRecord::Data(data) => data.plan.header.epoch,
            };
            if epoch > current_epoch {
                return Err(CommitError::Fenced);
            }
            if remaining == 0 {
                return Err(CommitError::Capacity(
                    "sealed cut membership limit; compaction required".into(),
                ));
            }
            remaining -= 1;
            next_slot = next_slot
                .checked_add(1)
                .ok_or_else(|| CommitError::Capacity("physical slot space exhausted".into()))?;
        }
    }

    async fn allocate_and_fence(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        owner: &str,
        budget: Option<ClaimBudget<'_>>,
        mut candidate: ProbedClaim,
    ) -> Result<Option<SlotClaim>> {
        let writer = allocate_control(&mut candidate.control, owner, budget)?;
        let published = control::encode_control(&candidate.control, id, schema).map_err(codec)?;
        match self
            .state
            .write(id, CONTROL, candidate.prior.as_ref(), published.clone())
            .await
        {
            Ok(true) => {}
            Err(Error::UnknownOutcome) => self.confirm(id, &published, true).await?,
            Err(error) => return Err(error.into()),
            Ok(false) => return Ok(None),
        }
        let (fence, ordinal) = self
            .fence(
                id,
                schema,
                &candidate.frontier,
                &writer,
                &published,
                &mut candidate.probe,
            )
            .await?;
        Ok(Some(SlotClaim {
            writer,
            base: candidate.control.sealed_cut,
            frontier: candidate.frontier,
            fence,
            next_slot: ordinal
                .checked_add(1)
                .ok_or_else(|| CommitError::Capacity("physical slot space exhausted".into()))?,
        }))
    }

    async fn fence(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        frontier: &SlotFrontier,
        writer: &WriterAttempt,
        published: &Bytes,
        probe: &mut FenceProbe,
    ) -> Result<(ObjectRef, u64)> {
        loop {
            let ordinal = probe.next_slot;
            if ordinal == u64::MAX {
                return Err(CommitError::Capacity(
                    "physical slot space exhausted".into(),
                ));
            }
            let key = layout::slot_key(id, ordinal)?;
            let candidate = SlotRecord::Fence(SlotFence {
                header: SlotHeader {
                    slot_format_version: SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: ordinal,
                    kind: SlotKind::Fence,
                    epoch: writer.epoch,
                    owner: writer.owner.clone(),
                    attempt_id: writer.attempt_id.clone(),
                },
                predecessor_frontier: frontier.clone(),
            });
            let (reference, bytes) = match self.blobs.observe_slot(id, ordinal).await? {
                Some(observed) => observed,
                None => {
                    self.confirm(id, published, false).await?;
                    let payload = slot::encode_slot(&candidate, id, schema).map_err(codec)?;
                    let write = self.create(&key, payload).await?;
                    resolve_create(write, self.blobs.observe_slot(id, ordinal).await)?
                }
            };
            let observed = slot::decode_slot(&bytes, id, schema, &key).map_err(codec)?;
            if observed == candidate {
                self.confirm(id, published, false).await?;
                return Ok((reference, ordinal));
            }
            match observed {
                SlotRecord::Fence(fence) if fence.header.epoch < writer.epoch => {}
                SlotRecord::Fence(fence) if fence.header.epoch > writer.epoch => {
                    return Err(CommitError::Fenced);
                }
                SlotRecord::Data(data) if data.plan.header.epoch < writer.epoch => {}
                _ => {
                    return Err(CommitError::Corrupt(
                        "unexpected slot winner during serial claim".into(),
                    ));
                }
            }
            if probe.remaining == 0 {
                return Err(CommitError::Capacity(
                    "sealed cut membership limit; compaction required".into(),
                ));
            }
            probe.remaining -= 1;
            probe.next_slot = ordinal
                .checked_add(1)
                .ok_or_else(|| CommitError::Capacity("physical slot space exhausted".into()))?;
        }
    }

    pub(crate) async fn observe_fence(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        admission: &SlotFrontier,
        writer: &WriterAttempt,
        ordinal: u64,
        selected: &SelectedSlot,
    ) -> Result<FenceObservation> {
        if ordinal == u64::MAX {
            return Err(CommitError::Capacity(
                "physical slot space exhausted".into(),
            ));
        }
        let key = layout::slot_key(id, ordinal)?;
        let candidate = SlotRecord::Fence(SlotFence {
            header: SlotHeader {
                slot_format_version: SLOT_FORMAT_VERSION,
                index: id.clone(),
                slot: ordinal,
                kind: SlotKind::Fence,
                epoch: writer.epoch,
                owner: writer.owner.clone(),
                attempt_id: writer.attempt_id.clone(),
            },
            predecessor_frontier: admission.clone(),
        });
        self.confirm_fence_control(id, schema, selected).await?;
        let (object, bytes) = match self.blobs.observe_slot(id, ordinal).await? {
            Some(observed) => observed,
            None => {
                let payload = slot::encode_slot(&candidate, id, schema).map_err(codec)?;
                let write = self.create(&key, payload).await?;
                resolve_create(write, self.blobs.observe_slot(id, ordinal).await)?
            }
        };
        let record = slot::decode_slot(&bytes, id, schema, &key).map_err(codec)?;
        if record == candidate {
            self.confirm_fence_control(id, schema, selected).await?;
            return Ok(FenceObservation { object, record });
        }
        let epoch = match &record {
            SlotRecord::Fence(fence) => fence.header.epoch,
            SlotRecord::Data(data) => data.plan.header.epoch,
        };
        if epoch > writer.epoch {
            return Err(CommitError::Fenced);
        }
        if epoch == writer.epoch {
            return Err(CommitError::Corrupt(
                "unexpected same-epoch slot winner".into(),
            ));
        }
        Ok(FenceObservation { object, record })
    }

    /// Reader pins can replace only the Root during fence discovery. Restart
    /// from that exact control revision before writing or selecting a fence.
    async fn confirm_fence_control(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        selected: &SelectedSlot,
    ) -> Result<()> {
        let raw = self
            .state
            .read(id, CONTROL)
            .await?
            .ok_or_else(|| CommitError::Corrupt("allocated control disappeared".into()))?;
        if raw.bytes == *selected.bytes()? {
            return Ok(());
        }
        let current = self.parse_control(id, schema, &raw.bytes)?;
        if current.allocation == selected.control.allocation
            && current.sealed_cut == selected.control.sealed_cut
            && current.root != selected.control.root
        {
            return Err(CommitError::GenerationConflict);
        }
        Err(CommitError::Fenced)
    }

    async fn confirm(&self, id: &IndexId, expected: &Bytes, uncertain: bool) -> Result<()> {
        match self.state.read(id, CONTROL).await {
            Ok(Some(current)) if current.bytes == *expected => Ok(()),
            _ if uncertain => Err(CommitError::UnknownOutcome),
            Ok(None) => Err(CommitError::Corrupt("allocated control disappeared".into())),
            Err(error) => Err(error.into()),
            Ok(Some(_)) => Err(CommitError::Fenced),
        }
    }

    async fn create(&self, key: &str, body: Bytes) -> Result<Create> {
        match self.blobs.put(key, body).await {
            Ok(reference) => Ok(Create::Accepted(reference)),
            Err(Error::IdempotencyConflict) => Ok(Create::Occupied),
            Err(Error::UnknownOutcome) => Ok(Create::Unknown),
            Err(error) => Err(error.into()),
        }
    }
}

enum Create {
    Accepted(ObjectRef),
    Occupied,
    Unknown,
}

fn resolve_create(
    write: Create,
    observation: s3v_objstore::Result<Option<(ObjectRef, Bytes)>>,
) -> Result<(ObjectRef, Bytes)> {
    match (write, observation) {
        (Create::Accepted(expected), Ok(Some(observed))) if expected == observed.0 => Ok(observed),
        (Create::Accepted(_), Ok(_)) => Err(CommitError::Corrupt(
            "accepted immutable object changed or disappeared".into(),
        )),
        (Create::Occupied, Ok(Some(observed))) => Ok(observed),
        (Create::Occupied, Ok(None)) => Err(CommitError::Corrupt(
            "occupied immutable object disappeared".into(),
        )),
        (Create::Unknown, Ok(Some(observed))) => Ok(observed),
        (Create::Unknown, _) => Err(CommitError::UnknownOutcome),
        (_, Err(error)) => Err(error.into()),
    }
}

fn allocate_control(
    control: &mut SlotControl,
    owner: &str,
    budget: Option<ClaimBudget<'_>>,
) -> Result<WriterAttempt> {
    allocate_control_with_id(control, owner, &uuid::Uuid::new_v4().to_string(), budget)
}

fn allocate_control_with_id(
    control: &mut SlotControl,
    owner: &str,
    attempt_id: &str,
    budget: Option<ClaimBudget<'_>>,
) -> Result<WriterAttempt> {
    // The logical claim budget belongs to the exact immutable Root supplied by
    // the execution owner. The public epoch is fencing identity, not that
    // budget. A subsequent Root publication changes its identity and prevents
    // a stale admission from allocating before its failed conditional write.
    SlotClaims::check_budget(control, budget)?;
    let epoch = match &control.allocation {
        SlotAllocation::Vacant {} => 1,
        SlotAllocation::Allocated { writer } => increment(writer.epoch)?,
    };
    let revision = increment(control.revision)?;
    let writer = WriterAttempt {
        epoch,
        owner: owner.into(),
        attempt_id: attempt_id.into(),
    };
    control.revision = revision;
    control.allocation = SlotAllocation::Allocated {
        writer: writer.clone(),
    };
    Ok(writer)
}

fn lease_expiry(now_ms: u64, ttl_ms: u64) -> Result<u64> {
    now_ms
        .checked_add(ttl_ms)
        .ok_or_else(|| CommitError::Invalid("writer lease expiry overflow".into()))
}

fn validate_lease_inputs(
    id: &IndexId,
    owner: &str,
    endpoint: &str,
    now_ms: u64,
    ttl_ms: u64,
) -> Result<()> {
    layout::validate_index_id(id)?;
    layout::validate_resource_id(owner)?;
    if now_ms == 0
        || ttl_ms == 0
        || endpoint.is_empty()
        || endpoint.len() > 256
        || !endpoint.bytes().all(|b| (33..=126).contains(&b))
    {
        return Err(CommitError::Invalid(
            "invalid writer lease parameters".into(),
        ));
    }
    Ok(())
}

fn parse_writer_lease(id: &IndexId, bytes: &[u8]) -> Result<WriterLease> {
    let lease: WriterLease = serde_json::from_slice(bytes)
        .map_err(|_| CommitError::Corrupt("writer lease encoding".into()))?;
    if lease.format != WRITER_LEASE_FORMAT
        || lease.index != *id
        || lease.epoch == 0
        || layout::validate_resource_id(&lease.owner).is_err()
        || lease.endpoint.is_empty()
        || lease.endpoint.len() > 256
    {
        return Err(CommitError::Corrupt("writer lease identity".into()));
    }
    Ok(lease)
}

fn increment(value: u64) -> Result<u64> {
    value
        .checked_add(1)
        .ok_or_else(|| CommitError::Capacity("slot epoch or revision exhausted".into()))
}

pub(crate) fn codec(error: slot::SlotError) -> CommitError {
    match error {
        slot::SlotError::Unauthorized => CommitError::Unauthorized,
        slot::SlotError::Codec(error) => match error {
            FormatError::Invalid(message) => CommitError::Invalid(message),
            FormatError::Corrupt(message) => CommitError::Corrupt(message),
            FormatError::Capacity(message) => CommitError::Capacity(message),
            FormatError::Json(error) => CommitError::Json(error),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_compacted_cuts_reject_another_observation() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let origin_frontier = SlotFrontier {
            cut_id: ORIGIN_ID.into(),
            last_sealed_slot: 0,
            next_sequence: 1,
            nearest_fence_epoch: 0,
            nearest_attempt_id: None,
            compaction_generation: 0,
        };
        let mut members = Vec::new();
        for ordinal in 1..=MAX_CUT_MEMBERS as u64 {
            let header = SlotHeader {
                slot_format_version: SLOT_FORMAT_VERSION,
                index: id.clone(),
                slot: ordinal,
                kind: SlotKind::Fence,
                epoch: ordinal,
                owner: "historical".into(),
                attempt_id: uuid::Uuid::new_v4().to_string(),
            };
            members.push(CutMember::Fence {
                object: ObjectRef {
                    key: layout::slot_key(&id, ordinal).unwrap(),
                    sha256: "a".repeat(64),
                    bytes: 32,
                },
                fence: SlotFence {
                    header,
                    predecessor_frontier: origin_frontier.clone(),
                },
            });
        }
        let nearest: WriterAttempt = match members.last().unwrap() {
            CutMember::Fence { fence, .. } => WriterAttempt {
                epoch: fence.header.epoch,
                owner: fence.header.owner.clone(),
                attempt_id: fence.header.attempt_id.clone(),
            },
            _ => unreachable!(),
        };
        let cut_id = uuid::Uuid::new_v4().to_string();
        let predecessor_id = uuid::Uuid::new_v4().to_string();
        let predecessor_frontier = SlotFrontier {
            cut_id: predecessor_id.clone(),
            last_sealed_slot: MAX_CUT_MEMBERS as u64,
            next_sequence: 1,
            nearest_fence_epoch: nearest.epoch,
            nearest_attempt_id: Some(nearest.attempt_id.clone()),
            compaction_generation: 0,
        };
        let cut = SealedCut {
            cut_version: SEALED_CUT_VERSION,
            index: id.clone(),
            schema_version: 1,
            cut_id: cut_id.clone(),
            compaction_generation: 1,
            body: CutBody::Compacted {
                publisher: nearest.clone(),
                base: Box::new(CutBase {
                    identity: SlotCutIdentity {
                        cut_id: predecessor_id.clone(),
                        terminal_slot: MAX_CUT_MEMBERS as u64,
                        compaction_generation: 0,
                        object: ObjectRef {
                            key: layout::slot_cut_object_key(
                                &id,
                                MAX_CUT_MEMBERS as u64,
                                &predecessor_id,
                            )
                            .unwrap(),
                            sha256: "a".repeat(64),
                            bytes: 64,
                        },
                    },
                    frontier: predecessor_frontier,
                }),
                checkpoint: ManifestRef {
                    format_version: 1,
                    generation: 1,
                    indexed_through: 0,
                    object: ObjectRef {
                        key: layout::checkpoint_prefix(&id, uuid::Uuid::nil()).unwrap()
                            + "/manifest",
                        sha256: "b".repeat(64),
                        bytes: 128,
                    },
                },
                wal_floor: 0,
                frontier: SlotFrontier {
                    cut_id,
                    last_sealed_slot: MAX_CUT_MEMBERS as u64,
                    next_sequence: 1,
                    nearest_fence_epoch: nearest.epoch,
                    nearest_attempt_id: Some(nearest.attempt_id),
                    compaction_generation: 1,
                },
                members,
            },
        };
        control::validate_cut(&cut, &id, &schema).unwrap();
        assert!(matches!(
            SlotClaims::observation_capacity(&cut),
            Err(CommitError::Capacity(message))
                if message == "sealed cut membership limit; compaction required"
        ));
    }

    #[test]
    fn allocation_budget_rejection_preserves_active_control() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let active = WriterAttempt {
            epoch: crate::state::MAX_CLAIMS as u64 - 1,
            owner: "incumbent".into(),
            attempt_id: uuid::Uuid::new_v4().to_string(),
        };
        let mut control = SlotControl {
            control_version: SLOT_CONTROL_VERSION,
            index: id.clone(),
            schema_version: 1,
            revision: 41,
            allocation: SlotAllocation::Allocated {
                writer: active.clone(),
            },
            sealed_cut: SlotCutIdentity {
                cut_id: ORIGIN_ID.into(),
                terminal_slot: 0,
                compaction_generation: 0,
                object: ObjectRef {
                    key: layout::origin_cut_key(&id, ORIGIN_ID).unwrap(),
                    sha256: "a".repeat(64),
                    bytes: 64,
                },
            },
            root: None,
        };

        let last = allocate_control(
            &mut control,
            "last",
            Some(ClaimBudget {
                root: None,
                claims: crate::state::MAX_CLAIMS - 1,
            }),
        )
        .unwrap();
        assert_eq!(last.epoch, crate::state::MAX_CLAIMS as u64);
        assert_eq!(last.owner, "last");
        assert_eq!(control.revision, 42);
        assert_ne!(last.attempt_id, active.attempt_id);
        let before = control.clone();
        assert!(matches!(
            allocate_control(
                &mut control,
                "over-limit",
                Some(ClaimBudget {
                    root: None,
                    claims: crate::state::MAX_CLAIMS,
                }),
            ),
            Err(CommitError::Capacity(message)) if message == "writer claims"
        ));
        assert_eq!(control, before);

        let mut replacement_root = SlotRootIdentity {
            root_id: uuid::Uuid::new_v4().to_string(),
            revision: 42,
            object: ObjectRef {
                key: String::new(),
                sha256: "b".repeat(64),
                bytes: 128,
            },
        };
        replacement_root.object.key = layout::slot_root_key(&id, &replacement_root).unwrap();
        assert!(matches!(
            allocate_control(
                &mut control,
                "stale-budget",
                Some(ClaimBudget {
                    root: Some(&replacement_root),
                    claims: 0,
                }),
            ),
            Err(CommitError::GenerationConflict)
        ));
        assert_eq!(control, before);

        let mut vacant = SlotControl {
            revision: 0,
            allocation: SlotAllocation::Vacant {},
            ..before
        };
        let first = allocate_control(
            &mut vacant,
            "first",
            Some(ClaimBudget {
                root: None,
                claims: 0,
            }),
        )
        .unwrap();
        assert_eq!(first.epoch, 1);
        assert_eq!(vacant.revision, 1);
    }
}
