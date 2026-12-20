//! Writer claims, fencing, attempt activation, immutable writes, and control CAS publication.
use super::super::root_trace::Operation as RootOperation;
use super::super::{ReaderPinOperation, WriterTransfer};
use super::*;
use crate::identifier;
use crate::slot_claim::{ClaimBudget, SlotAdmission};
use s3v_objstore::Error as StoreError;
use tokio::sync::OwnedMutexGuard;
use tokio::time::Instant;

fn retry_backoff_cap(attempt: usize, max_shift: usize) -> Duration {
    let shift = u32::try_from(attempt.min(max_shift)).unwrap_or(0);
    Duration::from_millis(16_u64 << shift)
}

fn retry_full_jitter_backoff(attempt: usize, max_shift: usize) -> Duration {
    s3v_proto::jitter::full_jitter_duration(retry_backoff_cap(attempt, max_shift))
}

enum FenceClaimTarget<'a> {
    Explicit {
        owner: &'a str,
        required: crate::WriterFenceEpochs,
        lease_auth: Option<(&'a str, u64)>,
    },
    LeasePreserveRebalance {
        lease_owner: &'a str,
        cell_epoch: Option<u64>,
        lease_epoch: u64,
    },
    RebalancePreserveCell {
        base_owner: &'a str,
        rebalance_epoch: u64,
    },
}

impl SlotRuntime {
    pub(super) async fn prepare_slot_data(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        plan: &SlotPlan,
        batch: &WalBatch,
        remaining: u64,
    ) -> Result<s3v_objstore::PreparedBlob> {
        let data = SlotRecord::Data(SlotData {
            plan: plan.clone(),
            batch: batch.clone(),
        });
        let payload = slot::encode_slot(&data, id, schema).map_err(crate::slot_claim::codec)?;
        let prepared = self
            .blobs
            .prepare_put(&layout::slot_key(id, plan.header.slot)?, payload)
            .await?;
        if prepared.reference().bytes > remaining {
            return Err(CommitError::Capacity("committed WAL byte limit".into()));
        }
        Ok(prepared)
    }

    pub(super) async fn immutable(&self, key: String, payload: Bytes) -> Result<ObjectRef> {
        let prepared = self.blobs.prepare_put(&key, payload.clone()).await?;
        self.immutable_prepared(prepared).await
    }

    pub(super) async fn publication_object(
        &self,
        key: String,
        payload: Bytes,
    ) -> Result<ObjectRef> {
        if self.fresh_projections {
            return Ok(self.blobs.create_verified_projection(key, payload).await?);
        }
        let prepared = self.blobs.prepare_put(&key, payload).await?;
        self.write_immutable(prepared, None, self.create_first)
            .await
    }

    pub(super) async fn immutable_prepared(
        &self,
        prepared: s3v_objstore::PreparedBlob,
    ) -> Result<ObjectRef> {
        self.write_immutable(prepared, None, false).await
    }

    pub(super) async fn write_immutable(
        &self,
        prepared: s3v_objstore::PreparedBlob,
        recoverable_slot: Option<&mut bool>,
        create_first: bool,
    ) -> Result<ObjectRef> {
        let payload = prepared.payload().clone();
        let expected = prepared.reference().clone();
        let result = if create_first {
            self.blobs.create_prepared(prepared).await
        } else {
            self.blobs.put_prepared(prepared).await
        };
        let confirmed_create = match result {
            Ok(reference) if reference != expected => {
                return Err(CommitError::Corrupt(
                    "accepted immutable identity changed".into(),
                ));
            }
            Ok(_) => create_first,
            Err(StoreError::IdempotencyConflict | StoreError::UnknownOutcome) => false,
            Err(error) => return Err(error.into()),
        };
        if let Some(recoverable_slot) = recoverable_slot {
            *recoverable_slot = true;
        }
        if confirmed_create {
            return Ok(expected);
        }
        match self.blobs.get(&expected).await {
            Ok(actual) if actual == payload => Ok(expected),
            Ok(_) => Err(CommitError::Corrupt(
                "unexpected immutable winner at canonical key".into(),
            )),
            Err(StoreError::Corrupt(_)) => Err(CommitError::UnknownOutcome),
            Err(error) => Err(error.into()),
        }
    }

    pub(super) async fn publish<T>(
        &self,
        loaded: &Loaded,
        state: IndexState,
        next: Option<&(SealedCut, SlotCutIdentity)>,
        result: T,
    ) -> Result<Option<T>> {
        self.publish_with_selection(loaded, state, next, result, Selection::Ordinary, None)
            .await
    }

    pub(super) async fn publish_with_selection<T>(
        &self,
        loaded: &Loaded,
        mut state: IndexState,
        next: Option<&(SealedCut, SlotCutIdentity)>,
        result: T,
        selection: Selection<'_>,
        verification: Option<&mut CompactionVerification>,
    ) -> Result<Option<T>> {
        Box::pin(async move {
            let id = &loaded.id;
            if loaded
                .recovery
                .as_ref()
                .is_some_and(|projection| !projection.active.is_empty())
                && creates_pending_tickets(&loaded.state.tickets, &state.tickets)
            {
                // Capture rejects unresolved tickets. Ticket creation checks the
                // same exact Root before its CAS, irrespective of the planner used.
                return Err(CommitError::RecoveryProtected);
            }
            // Each checkpoint key named in selected retirement authority stays
            // fenced even after ticket completion. If retirement wins the CAS
            // first, a competing publisher must repeat this check on its retry.
            if let Some(manifest) = state.manifest.as_ref()
                && Some(manifest) != loaded.state.manifest.as_ref()
                && !state.retired_objects.is_empty()
                && let Some(inspector) = &self.checkpoint_retention_inspector
                && inspector
                    .checkpoint_references(id, &state.schema, manifest)
                    .await?
                    .iter()
                    .any(|object| state.retired_objects.contains_key(&object.key))
            {
                return Err(CommitError::GenerationConflict);
            }
            let predecessor = loaded.selected.raw.as_ref().ok_or_else(|| {
                CommitError::Corrupt("read-only slot control cannot be published".into())
            })?;
            let published_base = if let Some((cut, identity)) = next {
                let frontier = control::validate_extension_frontier(
                    &loaded.selected.control,
                    &loaded.selected.cut,
                    cut,
                    id,
                    &state.schema,
                )
                .map_err(crate::slot_claim::codec)?;
                // An observed extension preserves every Included predecessor slot.
                // Reclamation and compaction always recheck durable receipt evidence.
                let already_finalized = matches!(cut.body, CutBody::Observed { .. })
                    && state.wal_floor == loaded.state.wal_floor
                    && self
                        .finalized_cut
                        .lock()
                        .await
                        .as_ref()
                        .is_some_and(|(index, proof)| {
                            index == id && proof == &loaded.selected.control.sealed_cut
                        });
                if !already_finalized
                    && !matches!(
                        selection,
                        Selection::OnOwner {
                            verified_prefix: None,
                            ..
                        }
                    )
                {
                    let first = match selection {
                        Selection::OnOwner {
                            verified_prefix: Some(count),
                            ..
                        }
                        | Selection::PreparedCompaction {
                            verified_prefix: Some(count),
                            ..
                        }
                        | Selection::LockedCompaction {
                            verified_prefix: Some(count),
                            ..
                        } => count,
                        _ => 0,
                    };
                    let (reads, checks) = match selection {
                        Selection::Ordinary => (CLOSURE_REQUEST_READS, MembershipChecks::default()),
                        _ => (
                            self.compaction_receipt_reads,
                            self.compaction_membership_checks(verification.as_deref()),
                        ),
                    };
                    self.reconcile_selected_requests(
                        loaded,
                        first,
                        state.wal_floor,
                        reads,
                        checks,
                    )
                    .await.inspect_err(|error| {
                        root_trace::append_selection_failed("selected_request_receipts");
                        if let Some(verification) = verification
                            && (matches!(error, CommitError::Object(StoreError::Capacity(reason)) if reason == "storage pending operation limit")
                                || matches!(error, CommitError::Capacity(reason) if reason == HISTORICAL_MEMBERSHIP_DEADLINE))
                        {
                            // Membership verification precedes this attempt's control CAS.
                            verification.admission_refused = true;
                        }
                    })?;
                }
                self.project_membership(&mut state, cut, identity, &frontier)?;
                self.published_writer_base_cache
                    .then(|| (cut.clone(), frontier))
            } else {
                self.published_writer_base_cache.then(|| {
                    (
                        loaded.selected.cut.clone(),
                        loaded.selected.frontier.clone(),
                    )
                })
            };
            state.slot_cut = Some(
                next.map(|(_, identity)| identity.clone())
                    .unwrap_or_else(|| loaded.selected.control.sealed_cut.clone()),
            );
            if let Some(manifest) = &state.manifest {
                crate::validate_manifest(manifest)?;
                if manifest.indexed_through > state.cursor {
                    return Err(CommitError::GenerationConflict);
                }
            }
            // Archiving can remove a just-completed ticket from this projection.
            // Capture the transition before eviction, then emit only after selection.
            let ticket_transitions =
                (root_trace::enabled() && state.revision != loaded.state.revision)
                    .then(|| root_trace::TicketTransitions::between(&loaded.state, &state.tickets));
            self.externalize_terminal(loaded, &mut state)
                .await
                .inspect_err(|_| root_trace::append_selection_failed("terminal_archives"))?;
            let mut control = loaded.selected.control.clone();
            control.sealed_cut = state
                .slot_cut
                .clone()
                .ok_or_else(|| CommitError::Corrupt("slot lifecycle root lost its cut".into()))?;
            let mut root = SlotRoot::from_state(id, state);
            root.with_recovery(id, loaded.recovery.clone())?;
            let body = self.encode_retirement_root(&mut root, loaded).await?;
            if body.len() > MAX_BATCH_BYTES {
                if root_trace::enabled() {
                    root_trace::oversized_root(|| root.size_breakdown(&body));
                }
                return Err(CommitError::Capacity(ROOT_WRITE_BYTES.into()));
            }
            if next.is_none() && loaded.root_bytes.as_ref() == Some(&body) {
                let selected = self
                    .select_prepared_control(loaded, predecessor, None, selection, None)
                    .await?;
                return Ok(selected.then_some(result));
            }
            let cached_root_bytes = self.published_writer_base_cache.then(|| body.clone());
            let revision = root.revision;
            let provisional = SlotRootIdentity {
                root_id: identity_uuid(&body),
                revision,
                object: ObjectRef {
                    key: String::new(),
                    sha256: String::new(),
                    bytes: 0,
                },
            };
            let key = layout::slot_root_key(id, &provisional)?;
            let reference = self
                .publication_object(key, body)
                .await
                .inspect_err(|_| root_trace::append_selection_failed("immutable_lifecycle_root"))?;
            control.revision = control
                .revision
                .checked_add(1)
                .ok_or_else(|| CommitError::Capacity("slot control revision overflow".into()))?;
            control.root = Some(SlotRootIdentity {
                object: reference,
                ..provisional
            });
            let encoded = control::encode_control(&control, id, &root.core.schema)
                .map_err(crate::slot_claim::codec)?;
            let cached_encoded = self.published_writer_base_cache.then(|| encoded.clone());
            if !self
                .select_prepared_control(
                    loaded,
                    predecessor,
                    Some(encoded),
                    selection,
                    next.map(|_| root.core.wal_floor),
                )
                .await
                .inspect_err(|_| root_trace::append_selection_failed("select_control"))?
            {
                if !matches!(selection, Selection::Ordinary) && root_trace::enabled() {
                    root_trace::compaction_base_rejected(id, loaded.selected.control.revision);
                }
                return Ok(None);
            }
            let (mut root_state, recovery, retirement_pages) = root.into_cached_state();
            if let (Some(control_bytes), Some(root_bytes), Some((cut, frontier))) =
                (cached_encoded, cached_root_bytes, published_base)
                && let Some(root_identity) = control.root.clone()
            {
                let next_slot = frontier
                    .last_sealed_slot
                    .checked_add(1)
                    .ok_or_else(|| CommitError::Capacity("physical slot space exhausted".into()))?;
                self.project_membership(&mut root_state, &cut, &control.sealed_cut, &frontier)?;
                let base = Self::build_published_base_from_root(
                    control_bytes,
                    control.sealed_cut.clone(),
                    cut,
                    frontier,
                    next_slot,
                    root_identity,
                    root_bytes,
                    retirement_pages,
                    recovery,
                    root_state.clone(),
                );
                self.insert_published_base(id, base).await;
            }
            if let Some(transitions) = ticket_transitions {
                transitions.emit(id, revision);
            }
            if root_trace::enabled()
                && (next.is_some() || root_state.manifest != loaded.state.manifest)
            {
                root_trace::cut_selected(
                    &loaded.id,
                    control.revision,
                    root_state.cursor,
                    root_state.wal_floor,
                    root_state
                        .manifest
                        .as_ref()
                        .map_or(0, |m| m.indexed_through),
                    control::cut_members(&loaded.selected.cut).len(),
                    control::cut_members(next.map_or(&loaded.selected.cut, |(cut, _)| cut)).len(),
                );
            }
            // Keep a newly terminal ticket in the winning Root until a subsequent
            // publication evicts it. Physical inventory can observe its archive as
            // soon as this call returns, even if there is no subsequent mutation.
            for (ticket_id, stored) in &root_state.tickets {
                if stored.ticket.completed && !loaded.state.tickets.contains_key(ticket_id) {
                    self.write_ticket_archive(id, ticket_id, stored)
                        .await
                        .inspect_err(|_| {
                            root_trace::append_selection_failed("selected_ticket_archive")
                        })?;
                }
            }
            Ok(Some(result))
        })
        .await
    }

    pub(super) async fn update<T>(
        &self,
        id: &IndexId,
        operation: impl FnMut(&mut IndexState) -> Result<T>,
    ) -> Result<T> {
        self.update_restoring(id, None, operation).await
    }

    pub(super) async fn update_restoring<T>(
        &self,
        id: &IndexId,
        restore: Option<Restore<'_>>,
        operation: impl FnMut(&mut IndexState) -> Result<T>,
    ) -> Result<T> {
        self.update_with_root_retries(id, restore, false, Duration::ZERO, operation)
            .await
    }

    pub(super) async fn update_pin<T>(
        &self,
        id: &IndexId,
        kind: PinKind,
        pin_operation: ReaderPinOperation,
        operation: impl FnMut(&mut IndexState) -> Result<T>,
    ) -> Result<T> {
        let trace_operation = match pin_operation {
            ReaderPinOperation::Acquire => RootOperation::PinAcquire,
            ReaderPinOperation::Renew => RootOperation::PinRefresh,
            ReaderPinOperation::Release => RootOperation::PinRelease,
        };
        root_trace::run(
            trace_operation,
            self.update_pin_inner(id, kind, pin_operation, operation),
        )
        .await
    }

    async fn update_pin_inner<T>(
        &self,
        id: &IndexId,
        kind: PinKind,
        pin_operation: ReaderPinOperation,
        operation: impl FnMut(&mut IndexState) -> Result<T>,
    ) -> Result<T> {
        if kind != PinKind::Reader {
            return self
                .update_with_root_retries(id, None, false, Duration::ZERO, operation)
                .await;
        }

        // Explicit reader holds serialize with final publication on this index.
        let lock_started = Instant::now();
        let guard = self.publication_guard(id, "reader_hold").await;
        let update_started = Instant::now();
        let result = self
            .update_with_root_retries(id, None, true, Duration::ZERO, operation)
            .await;
        let root_update = update_started.elapsed();
        drop(guard);
        if let Some(observer) = &self.reader_pin_observer {
            observer.observe_reader_pin(pin_operation, update_started - lock_started, root_update);
        }
        result
    }

    pub(super) async fn update_with_root_retries<T>(
        &self,
        id: &IndexId,
        restore: Option<Restore<'_>>,
        backoff: bool,
        load_wait: Duration,
        mut operation: impl FnMut(&mut IndexState) -> Result<T>,
    ) -> Result<T> {
        for attempt in 0..CONTEND_ATTEMPTS {
            let loaded = s3v_objstore::with_snapshot_pending_wait(load_wait, self.load(id))
                .await
                .inspect_err(|_| root_trace::update_failed("load"))?;
            let mut state = loaded.state.clone();
            match restore {
                Some(Restore::Job(job_id)) => self
                    .restore_job(id, &mut state, job_id)
                    .await
                    .inspect_err(|_| root_trace::update_failed("restore_job"))?,
                Some(Restore::Ticket(ticket_id)) => {
                    self.restore_ticket(id, &mut state, ticket_id).await?;
                }
                None => {}
            }
            let result =
                operation(&mut state).inspect_err(|_| root_trace::update_failed("transition"))?;
            if let Some(result) = self
                .publish(&loaded, state, None, result)
                .await
                .inspect_err(|_| root_trace::update_failed("publish_root"))?
            {
                return Ok(result);
            }
            if attempt + 1 < CONTEND_ATTEMPTS {
                root_trace::retry();
            }
            if backoff && attempt + 1 < CONTEND_ATTEMPTS {
                // Readers on independent Pods otherwise retry the same Root in
                // lockstep. Keep the CAS budget and reload the Root after the wait.
                root_trace::backoff(retry_full_jitter_backoff(attempt, 4)).await;
            }
        }
        Err(CommitError::Capacity(crate::SLOT_CONTROL_CONTENTION.into()))
    }

    pub(super) fn current_attempt(loaded: &Loaded) -> Result<WriterAttempt> {
        match &loaded.selected.control.allocation {
            SlotAllocation::Allocated { writer } => Ok(writer.clone()),
            SlotAllocation::Vacant {} => Err(CommitError::Fenced),
        }
    }

    pub(in super::super) async fn create_index(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
    ) -> Result<()> {
        let check_open = |loaded: Loaded| {
            if loaded.state.schema == *schema {
                loaded.state.ensure_open()
            } else {
                Err(CommitError::AlreadyExists)
            }
        };
        for attempt in 0..CONTEND_ATTEMPTS {
            match self.load(id).await {
                Ok(loaded) => return check_open(loaded),
                Err(CommitError::NotFound) => {}
                Err(error) => return Err(error),
            }
            match self.initialize_index(id, schema).await {
                Err(
                    CommitError::AlreadyExists
                    | CommitError::GenerationConflict
                    | CommitError::Fenced,
                ) => {
                    // Another initializer can win allocation while its first Root is
                    // still pending. Re-read the Root and resume a rootless index.
                    if attempt + 1 < CONTEND_ATTEMPTS {
                        root_trace::backoff(retry_full_jitter_backoff(attempt, 3)).await;
                    }
                }
                result => return result,
            }
        }
        match self.load(id).await {
            Ok(loaded) => check_open(loaded),
            Err(CommitError::NotFound) => {
                Err(CommitError::Capacity(crate::SLOT_CONTROL_CONTENTION.into()))
            }
            Err(error) => Err(error),
        }
    }

    async fn initialize_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
        let claim = self
            .claims
            .claim_initializing(
                id,
                schema,
                "index_initializer",
                ClaimBudget {
                    root: None,
                    claims: 0,
                },
            )
            .await?;
        let loaded = self.load_without_root(id, schema).await?;
        if Self::current_attempt(&loaded)? != claim.writer
            || loaded.selected.control.sealed_cut != claim.base
        {
            return Err(CommitError::Fenced);
        }
        self.publish(
            &loaded,
            IndexState::new(schema.clone(), self.encryption_required),
            None,
            (),
        )
        .await?
        .ok_or(CommitError::GenerationConflict)
    }

    async fn load_without_root(&self, id: &IndexId, schema: &IndexSchema) -> Result<Loaded> {
        validate_schema(schema)?;
        let selected = self.claims.selected(id, schema).await?;
        if selected.control.root.is_some() {
            return Err(CommitError::AlreadyExists);
        }
        let mut state = IndexState::new(schema.clone(), self.encryption_required);
        self.project_membership(
            &mut state,
            &selected.cut,
            &selected.control.sealed_cut,
            &selected.frontier,
        )?;
        Ok(Loaded {
            id: id.clone(),
            selected,
            root_bytes: None,
            retirement_pages: Vec::new(),
            recovery: None,
            state,
        })
    }

    pub(in super::super) async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
        self.read(id, |state| {
            state.ensure_open()?;
            Ok(state.schema.clone())
        })
        .await
    }

    async fn reusable_writer(
        &self,
        id: &IndexId,
        owner: &str,
    ) -> Result<Option<(WriterToken, Loaded)>> {
        let loaded = self.load_writer(id).await?;
        if let Some(writer) = loaded.state.writer.clone()
            && writer.owner == owner
            && let SlotAllocation::Allocated { writer: attempt } =
                &loaded.selected.control.allocation
            && attempt.epoch == writer.epoch
            && self.active_attempts.lock().await.get(id) == Some(attempt)
        {
            return Ok(Some((writer, loaded)));
        }
        Ok(None)
    }

    pub(in super::super) async fn publication_writer_schema(
        &self,
        id: &IndexId,
        owner: &str,
        epoch: Option<u64>,
    ) -> Result<Option<(WriterToken, IndexSchema)>> {
        let local = self
            .active_attempts
            .lock()
            .await
            .get(id)
            .is_some_and(|a| a.owner == owner && epoch.is_none_or(|e| e == a.epoch));
        if !local {
            return Ok(None);
        }
        let Some((writer, loaded)) = self.reusable_writer(id, owner).await? else {
            return Ok(None);
        };
        if epoch.is_some_and(|e| e != writer.epoch) {
            return Ok(None);
        }
        if loaded.state.resource_retirement.is_some() {
            self.clear_idle_closed_runtime(id).await;
        }
        loaded.state.ensure_open()?;
        let schema = loaded.state.schema.clone();
        let _ = PUBLICATION_BASE.try_with(|cell| {
            let identity = *self.runtime_id.get_or_init(uuid::Uuid::new_v4);
            cell.replace(Some((identity, Box::new(loaded))))
        });
        Ok(Some((writer, schema)))
    }

    pub(in super::super) async fn ensure_api_writer(
        &self,
        id: &IndexId,
        owner: &str,
    ) -> Result<WriterToken> {
        identifier(owner)?;
        if let Some((writer, _)) = self.reusable_writer(id, owner).await? {
            return Ok(writer);
        }
        let guard = self.tenure(id).await;
        if let Some((writer, _)) = self.reusable_writer(id, owner).await? {
            return Ok(writer);
        }
        tokio::time::timeout(
            Duration::from_secs(30),
            self.claim_writer_bounded(id, owner, &guard, true),
        )
        .await
        .map_err(|_| CommitError::UnknownOutcome)?
    }

    pub(super) fn selected_own_fence(loaded: &Loaded, writer: &WriterAttempt) -> bool {
        loaded.selected.frontier.nearest_fence_epoch == writer.epoch
            && loaded.selected.frontier.nearest_attempt_id.as_deref()
                == Some(writer.attempt_id.as_str())
            && control::cut_members(&loaded.selected.cut)
                .iter()
                .any(|member| {
                    matches!(member, CutMember::Fence { fence, .. }
                        if same_writer(&fence.header, writer))
                })
    }

    fn claim_lineage(loaded: &Loaded, admission: &SlotAdmission) -> bool {
        if !matches!(
            &loaded.selected.control.allocation,
            SlotAllocation::Allocated { writer } if writer == &admission.writer
        ) {
            return false;
        }
        let token = WriterToken {
            owner: admission.writer.owner.clone(),
            epoch: admission.writer.epoch,
        };
        if loaded.state.writer.as_ref() == Some(&token)
            && Self::selected_own_fence(loaded, &admission.writer)
        {
            return true;
        }
        match &loaded.selected.cut.body {
            CutBody::Observed {
                publisher,
                admission: recorded,
                ..
            } if publisher == &admission.writer => {
                recorded.identity == admission.base && recorded.frontier == admission.frontier
            }
            _ => {
                loaded.selected.control.sealed_cut == admission.base
                    && loaded.selected.frontier == admission.frontier
            }
        }
    }

    pub(in super::super) async fn claim_writer(
        &self,
        id: &IndexId,
        owner: &str,
    ) -> Result<WriterToken> {
        let guard = self.tenure(id).await;
        tokio::time::timeout(
            Duration::from_secs(30),
            self.claim_writer_bounded(id, owner, &guard, false),
        )
        .await
        .map_err(|_| CommitError::UnknownOutcome)?
    }

    /// Claim ownership for authoritative independent `(cell, rebalance)` fence epochs, failing
    /// closed if durable metadata already records a strictly newer generation in either dimension,
    /// and preserving attempt identity across partial admission so interrupted claims resume safely.
    pub(in super::super) async fn claim_writer_for_fence_epochs(
        &self,
        id: &IndexId,
        owner: &str,
        required: crate::WriterFenceEpochs,
    ) -> Result<WriterToken> {
        crate::index(id)?;
        crate::identifier(owner)?;
        if !required.is_fenced() || crate::parse_writer_fence_epochs(owner) != required {
            return Err(CommitError::Invalid(
                "fenced writer owner must encode matching fence epochs".into(),
            ));
        }
        if let Some((writer, _)) = self.reusable_writer(id, owner).await?
            && !required.regresses_below(crate::parse_writer_fence_epochs(&writer.owner))
        {
            return Ok(writer);
        }
        self.claim_writer_for_fence_inner(
            id,
            FenceClaimTarget::Explicit {
                owner,
                required,
                lease_auth: None,
            },
        )
        .await
    }

    pub(in super::super) async fn claim_writer_for_fence_epoch(
        &self,
        id: &IndexId,
        owner: &str,
        fence_epoch: u64,
    ) -> Result<WriterToken> {
        if fence_epoch == 0 {
            return Err(CommitError::Invalid(
                "fenced writer owner must encode positive fence_epoch".into(),
            ));
        }
        self.claim_writer_for_fence_epochs(
            id,
            owner,
            crate::WriterFenceEpochs {
                cell: fence_epoch,
                rebalance: 0,
            },
        )
        .await
    }

    /// Advance the durable writer fence epoch for virtual-partition rebalance coordination while
    /// preserving any active cell-placement fence generation under tenure.
    pub(in super::super) async fn fence_rebalance_epoch(
        &self,
        id: &IndexId,
        base_owner: &str,
        rebalance_epoch: u64,
    ) -> Result<WriterToken> {
        crate::index(id)?;
        crate::validate_base_writer_owner(base_owner)?;
        if rebalance_epoch == 0 {
            return Err(CommitError::Invalid(
                "rebalance fence epoch must be positive".into(),
            ));
        }
        self.claim_writer_for_fence_inner(
            id,
            FenceClaimTarget::RebalancePreserveCell {
                base_owner,
                rebalance_epoch,
            },
        )
        .await
    }

    /// Claim ownership for an active non-expired [`WriterLease`], enforcing optional
    /// placement `cell_epoch` while preserving all durable `(cell, rebalance)` fence epochs.
    pub(in super::super) async fn claim_writer_for_lease_preserve_fences(
        &self,
        id: &IndexId,
        cell_epoch: Option<u64>,
        lease_owner: &str,
        lease_epoch: u64,
    ) -> Result<WriterToken> {
        crate::index(id)?;
        crate::validate_base_writer_owner(lease_owner)?;
        if let Some(0) = cell_epoch {
            return Err(CommitError::Invalid(
                "cell placement fence epoch must be positive".into(),
            ));
        }
        if lease_epoch == 0 {
            return Err(CommitError::Fenced);
        }
        self.claim_writer_for_fence_inner(
            id,
            FenceClaimTarget::LeasePreserveRebalance {
                lease_owner,
                cell_epoch,
                lease_epoch,
            },
        )
        .await
    }

    /// Claim ownership within the active placement `fence_epoch` on behalf of the holder of an
    /// active non-expired [`WriterLease`], preserving any active durable rebalance fence generation.
    pub(in super::super) async fn claim_writer_for_lease_fence(
        &self,
        id: &IndexId,
        fence_epoch: u64,
        lease_owner: &str,
        lease_epoch: u64,
    ) -> Result<WriterToken> {
        if fence_epoch == 0 {
            return Err(CommitError::Invalid(
                "cell placement fence epoch must be positive".into(),
            ));
        }
        self.claim_writer_for_lease_preserve_fences(id, Some(fence_epoch), lease_owner, lease_epoch)
            .await
    }

    async fn verify_active_lease(
        &self,
        id: &IndexId,
        lease_owner: &str,
        lease_epoch: u64,
    ) -> Result<()> {
        let Some(active) = self.claims.read_writer_lease(id).await? else {
            return Err(CommitError::Fenced);
        };
        // Sample wall-clock time AFTER the async read so a delayed read can never admit
        // an already-expired lease.
        let now_ms = self.clock.now_ms()?;
        if active.owner != lease_owner
            || active.epoch != lease_epoch
            || active.expires_at_ms <= now_ms
        {
            return Err(CommitError::Fenced);
        }
        Ok(())
    }

    pub(super) fn ensure_fenced_claim_capacity(
        claims: &mut BTreeMap<(IndexId, String, crate::WriterFenceEpochs, u64), ApiClaim>,
        id: &IndexId,
        durable: crate::WriterFenceEpochs,
        durable_attempt_id: Option<&str>,
    ) -> Result<()> {
        let obsolete: Vec<(IndexId, String, crate::WriterFenceEpochs, u64)> = claims
            .iter()
            .filter(|((idx, _, epochs, _), claim)| {
                idx == id
                    && epochs.regresses_below(durable)
                    && durable_attempt_id != Some(claim.attempt_id.as_str())
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in obsolete {
            claims.remove(&key);
        }
        if claims.keys().filter(|(idx, _, _, _)| idx == id).count() >= MAX_FENCED_CLAIMS_PER_INDEX {
            return Err(CommitError::Capacity(
                "fenced writer claim capacity exceeded".into(),
            ));
        }
        Ok(())
    }

    fn durable_fence_epochs_and_attempt(
        before: &Loaded,
    ) -> (crate::WriterFenceEpochs, Option<&str>) {
        match &before.selected.control.allocation {
            SlotAllocation::Vacant {} => (crate::WriterFenceEpochs::default(), None),
            SlotAllocation::Allocated { writer }
                if before.state.writer.is_none()
                    && before.state.claims == 0
                    && writer.epoch >= 1
                    && writer.owner == "index_initializer" =>
            {
                (
                    crate::WriterFenceEpochs::default(),
                    Some(writer.attempt_id.as_str()),
                )
            }
            SlotAllocation::Allocated { writer } => (
                crate::parse_writer_fence_epochs(&writer.owner),
                Some(writer.attempt_id.as_str()),
            ),
        }
    }

    async fn claim_writer_for_fence_inner(
        &self,
        id: &IndexId,
        target: FenceClaimTarget<'_>,
    ) -> Result<WriterToken> {
        let guard = self.tenure(id).await;
        tokio::time::timeout(Duration::from_secs(30), async {
            if self.collapsed_direct_wal {
                self.flush_collapsed_tail_guarded(id, &guard).await?;
            }
            // Load durable slot control FIRST so `claim.predecessor` and durable epochs are fixed
            // before checking lease tenure, preventing paused checks from binding to a successor.
            let before = self.load(id).await?;
            if before.state.resource_retirement.is_some() {
                self.clear_closed_runtime(id, &guard).await;
            }
            before.state.ensure_open()?;

            let allocation = &before.selected.control.allocation;
            let (durable, durable_attempt_id) = Self::durable_fence_epochs_and_attempt(&before);

            let (owner, required, lease_auth): (std::borrow::Cow<'_, str>, _, _) = match target {
                FenceClaimTarget::Explicit {
                    owner,
                    required,
                    lease_auth,
                } => (std::borrow::Cow::Borrowed(owner), required, lease_auth),
                FenceClaimTarget::RebalancePreserveCell {
                    base_owner,
                    rebalance_epoch,
                } => {
                    let required = crate::WriterFenceEpochs {
                        cell: durable.cell,
                        rebalance: rebalance_epoch,
                    };
                    let scoped = crate::format_scoped_writer_owner(
                        base_owner,
                        (durable.cell > 0).then_some(durable.cell),
                        Some(rebalance_epoch),
                    )?;
                    (std::borrow::Cow::Owned(scoped), required, None)
                }
                FenceClaimTarget::LeasePreserveRebalance {
                    lease_owner,
                    cell_epoch,
                    lease_epoch,
                } => match cell_epoch {
                    Some(cell_epoch) => {
                        let required = crate::WriterFenceEpochs {
                            cell: cell_epoch,
                            rebalance: durable.rebalance,
                        };
                        let scoped = crate::format_scoped_writer_owner(
                            lease_owner,
                            Some(cell_epoch),
                            (durable.rebalance > 0).then_some(durable.rebalance),
                        )?;
                        (
                            std::borrow::Cow::Owned(scoped),
                            required,
                            Some((lease_owner, lease_epoch)),
                        )
                    }
                    None => {
                        let required = durable;
                        let scoped = if durable.is_fenced() {
                            std::borrow::Cow::Owned(crate::format_scoped_writer_owner(
                                lease_owner,
                                (durable.cell > 0).then_some(durable.cell),
                                (durable.rebalance > 0).then_some(durable.rebalance),
                            )?)
                        } else {
                            std::borrow::Cow::Borrowed(lease_owner)
                        };
                        (scoped, required, Some((lease_owner, lease_epoch)))
                    }
                },
            };

            if let Some((lease_owner, lease_epoch)) = lease_auth {
                self.verify_active_lease(id, lease_owner, lease_epoch)
                    .await?;
            }
            if lease_auth.is_none()
                && let Some((writer, _)) = self.reusable_writer(id, &owner).await?
                && !required.regresses_below(crate::parse_writer_fence_epochs(&writer.owner))
            {
                return Ok(writer);
            }

            let lease_epoch_key = lease_auth.map_or(0, |(_, epoch)| epoch);
            let claim_key = (
                id.clone(),
                owner.as_ref().to_owned(),
                required,
                lease_epoch_key,
            );

            // Recover an in-flight admission from this runtime that succeeded durably before
            // `finish_claim` could publish the active attempt locally.
            let saved = self.fenced_claims.lock().await.get(&claim_key).cloned();
            if let Some(saved) = &saved
                && let SlotAllocation::Allocated { writer } = allocation
                && writer.attempt_id == saved.attempt_id
                && writer.owner == owner.as_ref()
            {
                let claimed = Self::resume_admission(&before, writer);
                let token = self.finish_claim(id, &claimed).await?;
                self.fenced_claims
                    .lock()
                    .await
                    .retain(|(idx, _, epochs, le), _| {
                        !(idx == id && !required.regresses_below(*epochs) && *le <= lease_epoch_key)
                    });
                return Ok(token);
            }

            if required.regresses_below(durable) {
                self.fenced_claims.lock().await.remove(&claim_key);
                return Err(CommitError::Fenced);
            }
            if required == durable && lease_auth.is_none() {
                let lost_same_owner_attempt = self
                    .active_attempts
                    .lock()
                    .await
                    .get(id)
                    .is_some_and(|local| local.owner == owner.as_ref());
                let different_owner_holds_slot = matches!(
                    allocation,
                    SlotAllocation::Allocated { writer } if writer.owner != owner.as_ref()
                );
                if lost_same_owner_attempt || different_owner_holds_slot {
                    self.fenced_claims.lock().await.remove(&claim_key);
                    return Err(CommitError::Fenced);
                }
            }

            let claim = {
                let mut claims = self.fenced_claims.lock().await;
                if let Some(existing) = claims.get(&claim_key).cloned() {
                    if &existing.predecessor == allocation {
                        existing
                    } else if durable != required || lease_auth.is_some() {
                        // Prior predecessor advanced within an older generation or superseded by
                        // an authorized lease takeover: rebind the claim to the current control state.
                        let refreshed = ApiClaim::new(allocation.clone());
                        claims.insert(claim_key.clone(), refreshed.clone());
                        refreshed
                    } else {
                        // Competing same-generation claim changed the durable predecessor: preserve
                        // the rejected predecessor binding so repeated retries continue failing closed.
                        return Err(CommitError::Fenced);
                    }
                } else {
                    Self::ensure_fenced_claim_capacity(
                        &mut claims,
                        id,
                        durable,
                        durable_attempt_id,
                    )?;
                    let fresh = ApiClaim::new(allocation.clone());
                    claims.insert(claim_key.clone(), fresh.clone());
                    fresh
                }
            };
            let admitted = self
                .admit_writer_checked(before, owner.as_ref(), &claim, lease_auth)
                .await?;
            let token = self.finish_claim(id, &admitted).await?;
            self.fenced_claims
                .lock()
                .await
                .retain(|(idx, _, epochs, le), _| {
                    !(idx == id && !required.regresses_below(*epochs) && *le <= lease_epoch_key)
                });
            Ok(token)
        })
        .await
        .map_err(|_| CommitError::UnknownOutcome)?
    }

    pub(in super::super) async fn assigned_api_writer(
        &self,
        id: &IndexId,
        expected: &WriterToken,
        successor: &str,
    ) -> Result<WriterToken> {
        let next_epoch = expected.epoch.checked_add(1).ok_or(CommitError::Fenced)?;
        // An established owner already holds its private fence. Only a new
        // transfer needs to serialize admission I/O with other local claims.
        let active = self
            .active_attempts
            .lock()
            .await
            .get(id)
            .is_some_and(|attempt| attempt.owner == successor && attempt.epoch == next_epoch);
        if active
            && let Some((token, _)) = self.reusable_writer(id, successor).await?
            && token.epoch == next_epoch
        {
            return Ok(token);
        }
        let _guard = self.tenure(id).await;
        if self.collapsed_direct_wal {
            self.flush_collapsed_tail_guarded(id, &_guard).await?;
        }
        let loaded = self.load(id).await?;
        loaded.state.ensure_open()?;
        let SlotAllocation::Allocated { writer } = &loaded.selected.control.allocation else {
            return Err(CommitError::Fenced);
        };
        let selected = writer.owner == successor && writer.epoch == next_epoch;
        // Remember the private attempt before admission I/O. Only the same
        // runtime can resume it if a conditional write's response is lost.
        let predecessor = writer.owner == expected.owner && writer.epoch == expected.epoch;
        let attempt_id = {
            let mut claims = self.api_claims.lock().await;
            if predecessor {
                let allocation = &loaded.selected.control.allocation;
                let claim = claims
                    .entry(id.clone())
                    .or_insert_with(|| ApiClaim::new(allocation.clone()));
                if &claim.predecessor != allocation {
                    *claim = ApiClaim::new(allocation.clone());
                }
                claim.attempt_id.clone()
            } else if selected
                && claims
                    .get(id)
                    .is_some_and(|claim| claim.attempt_id == writer.attempt_id)
            {
                writer.attempt_id.clone()
            } else {
                return Err(CommitError::Fenced);
            }
        };
        self.execute_transfer(loaded, expected, successor, &attempt_id)
            .await
    }

    pub(in super::super) async fn fence_same_owner_writer(
        &self,
        id: &IndexId,
        expected: &WriterToken,
    ) -> Result<WriterToken> {
        expected.epoch.checked_add(1).ok_or(CommitError::Fenced)?;
        let _guard = self.tenure(id).await;
        if self.collapsed_direct_wal {
            self.flush_collapsed_tail_guarded(id, &_guard).await?;
        }
        let loaded = self.load(id).await?;
        loaded.state.ensure_open()?;
        let SlotAllocation::Allocated { writer } = &loaded.selected.control.allocation else {
            return Err(CommitError::Fenced);
        };
        if writer.owner != expected.owner || writer.epoch != expected.epoch {
            return Err(CommitError::Fenced);
        }
        let attempt_id = uuid::Uuid::new_v4().to_string();
        self.execute_transfer(loaded, expected, &expected.owner, &attempt_id)
            .await
    }

    pub(in super::super) async fn transfer_writer(
        &self,
        transfer: &WriterTransfer<'_>,
    ) -> Result<WriterToken> {
        let id = &transfer.id;
        let _guard = self.tenure(id).await;
        tokio::time::timeout(Duration::from_secs(30), async {
            if self.collapsed_direct_wal {
                self.flush_collapsed_tail_guarded(id, &_guard).await?;
            }
            let loaded = self.load(id).await?;
            self.execute_transfer(
                loaded,
                &transfer.expected,
                &transfer.successor,
                &transfer.attempt_id,
            )
            .await
        })
        .await
        .map_err(|_| CommitError::UnknownOutcome)?
    }

    async fn execute_transfer(
        &self,
        loaded: Loaded,
        expected: &WriterToken,
        successor: &str,
        attempt_id: &str,
    ) -> Result<WriterToken> {
        let id = loaded.id.clone();
        let result = async {
            loaded.state.ensure_open()?;
            let allocation = &loaded.selected.control.allocation;
            let SlotAllocation::Allocated { writer } = allocation else {
                return Err(CommitError::Fenced);
            };
            if writer.attempt_id == attempt_id
                && writer.owner == successor
                && Some(writer.epoch) == expected.epoch.checked_add(1)
            {
                let token = WriterToken {
                    owner: writer.owner.clone(),
                    epoch: writer.epoch,
                };
                if loaded.state.writer.as_ref() == Some(&token)
                    && loaded.selected.frontier.nearest_fence_epoch == writer.epoch
                    && loaded.selected.frontier.nearest_attempt_id.as_deref()
                        == Some(writer.attempt_id.as_str())
                {
                    // The fence already won, including if compaction has since
                    // folded its original slot into the authenticated frontier.
                    self.active_attempts
                        .lock()
                        .await
                        .insert(id.clone(), writer.clone());
                    return Ok(token);
                }
                return self
                    .finish_claim(&id, &Self::resume_admission(&loaded, writer))
                    .await;
            }
            let initializing = loaded.state.writer.is_none()
                && loaded.state.claims == 0
                && expected.epoch >= 1
                && expected.owner == "index_initializer";
            if (!initializing && loaded.state.writer.as_ref() != Some(expected))
                || writer.owner != expected.owner
                || writer.epoch != expected.epoch
            {
                return Err(CommitError::Fenced);
            }
            if !initializing {
                let durable = crate::parse_writer_fence_epochs(&writer.owner);
                if crate::parse_writer_fence_epochs(successor).regresses_below(durable) {
                    return Err(CommitError::Fenced);
                }
            }
            let claim = ApiClaim {
                predecessor: allocation.clone(),
                attempt_id: attempt_id.to_string(),
            };
            let admitted = self.admit_writer(loaded, successor, &claim).await?;
            self.finish_claim(&id, &admitted).await
        }
        .await;
        result.map_err(|err| match err {
            CommitError::Object(StoreError::UnknownOutcome) => CommitError::UnknownOutcome,
            other => other,
        })
    }

    fn resume_admission(loaded: &Loaded, writer: &WriterAttempt) -> SlotAdmission {
        let base = match &loaded.selected.cut.body {
            CutBody::Observed {
                publisher,
                admission,
                ..
            } if publisher == writer => (**admission).clone(),
            _ => CutBase {
                identity: loaded.selected.control.sealed_cut.clone(),
                frontier: loaded.selected.frontier.clone(),
            },
        };
        SlotAdmission {
            writer: writer.clone(),
            base: base.identity,
            frontier: base.frontier,
        }
    }

    async fn claim_writer_bounded(
        &self,
        id: &IndexId,
        owner: &str,
        guard: &OwnedMutexGuard<()>,
        api: bool,
    ) -> Result<WriterToken> {
        if self.collapsed_direct_wal {
            self.flush_collapsed_tail_guarded(id, guard).await?;
        }
        let before = self.load(id).await?;
        if before.state.resource_retirement.is_some() {
            self.clear_closed_runtime(id, guard).await;
        }
        before.state.ensure_open()?;
        let (durable, _) = Self::durable_fence_epochs_and_attempt(&before);
        if crate::parse_writer_fence_epochs(owner).regresses_below(durable) {
            return Err(CommitError::Fenced);
        }
        let allocation = &before.selected.control.allocation;
        let claim = if api {
            if self.active_attempts.lock().await.contains_key(id)
                || matches!(allocation, SlotAllocation::Allocated { writer }
                    if writer.owner != owner
                        && !(before.state.writer.is_none()
                            && before.state.claims == 0
                            && writer.epoch >= 1
                            && writer.owner == "index_initializer"))
            {
                return Err(CommitError::Fenced);
            }
            // Bind a process to its first observed predecessor before doing I/O.
            // A competing successor can't acquire over the winner on a later
            // API retry. Keeping the candidate ID also covers an unknown CAS.
            self.api_claims
                .lock()
                .await
                .entry(id.clone())
                .or_insert_with(|| ApiClaim::new(allocation.clone()))
                .clone()
        } else {
            ApiClaim::new(allocation.clone())
        };
        let claimed = match allocation {
            SlotAllocation::Allocated { writer } if writer.attempt_id == claim.attempt_id => {
                Self::resume_admission(&before, writer)
            }
            _ => self.admit_writer(before, owner, &claim).await?,
        };
        self.finish_claim(id, &claimed).await
    }

    async fn seal_unsealed_tail_for_predecessor(
        &self,
        mut before: Loaded,
        predecessor: &SlotAllocation,
    ) -> Result<Loaded> {
        Box::pin(async move {
            let SlotAllocation::Allocated { writer: attempt } = predecessor else {
                return Ok(before);
            };
            let has_own_fence = control::cut_members(&before.selected.cut).iter().any(|member| {
                matches!(member, CutMember::Fence { fence, .. } if same_writer(&fence.header, attempt))
            });
            if before.state.writer.is_none() || !has_own_fence {
                return Ok(before);
            }
            let id = before.id.clone();
            for _ in 0..CONTEND_ATTEMPTS {
                before.state.ensure_open()?;
                if &before.selected.control.allocation != predecessor {
                    return Err(CommitError::Fenced);
                }
                if self
                    .claims
                    .blobs
                    .observe_slot(&id, before.selected.next_slot)
                    .await?
                    .is_none()
                {
                    return Ok(before);
                }
                let Some(candidate) = self
                    .seal_new_observations(&before, ObservationPurpose::Append, None)
                    .await?
                else {
                    return Ok(before);
                };
                let _ = self
                    .publish(
                        &before,
                        before.state.clone(),
                        Some(&(candidate.cut, candidate.identity)),
                        (),
                    )
                    .await?;
                before = self.load(&id).await?;
                if &before.selected.control.allocation != predecessor {
                    return Err(CommitError::Fenced);
                }
                if !candidate.continuing {
                    return Ok(before);
                }
            }
            Err(CommitError::Capacity(
                "predecessor collapsed tail recovery exceeded contend attempts".into(),
            ))
        })
        .await
    }

    pub(super) async fn admit_writer(
        &self,
        before: Loaded,
        owner: &str,
        claim: &ApiClaim,
    ) -> Result<SlotAdmission> {
        self.admit_writer_checked(before, owner, claim, None).await
    }

    async fn admit_writer_checked(
        &self,
        mut before: Loaded,
        owner: &str,
        claim: &ApiClaim,
        lease_auth: Option<(&str, u64)>,
    ) -> Result<SlotAdmission> {
        let id = before.id.clone();
        for _ in 0..CONTEND_ATTEMPTS {
            before.state.ensure_open()?;
            if before.selected.control.allocation != claim.predecessor {
                return Err(CommitError::Fenced);
            }
            if let Some((lease_owner, lease_epoch)) = lease_auth {
                self.verify_active_lease(&id, lease_owner, lease_epoch)
                    .await?;
            }
            if self.collapsed_direct_wal {
                before = self
                    .seal_unsealed_tail_for_predecessor(before, &claim.predecessor)
                    .await?;
            }
            Self::ensure_claim_capacity(&before.state)?;
            before = self
                .prepare_tail_for_claim(before, &claim.predecessor)
                .await?;
            if let Some((lease_owner, lease_epoch)) = lease_auth {
                self.verify_active_lease(&id, lease_owner, lease_epoch)
                    .await?;
            }
            match self
                .claims
                .admit(
                    &id,
                    &before.state.schema,
                    &claim.predecessor,
                    (owner, &claim.attempt_id),
                    ClaimBudget {
                        root: before.selected.control.root.as_ref(),
                        claims: before.state.claims,
                    },
                )
                .await
            {
                // Pins and maintenance publish Roots without changing the
                // writer allocation. Refresh the exact budget in that case.
                Err(CommitError::GenerationConflict) => before = self.load(&id).await?,
                result => return result,
            }
        }
        Err(CommitError::Capacity("slot claim Root contention".into()))
    }

    pub(super) async fn finish_claim(
        &self,
        id: &IndexId,
        claimed: &SlotAdmission,
    ) -> Result<WriterToken> {
        for _ in 0..CONTEND_ATTEMPTS {
            let loaded = self.load(id).await?;
            loaded.state.ensure_open()?;
            if !Self::claim_lineage(&loaded, claimed) {
                return Err(CommitError::Fenced);
            }
            let writer = WriterToken {
                owner: claimed.writer.owner.clone(),
                epoch: claimed.writer.epoch,
            };
            if loaded.state.writer.as_ref() == Some(&writer)
                && Self::selected_own_fence(&loaded, &claimed.writer)
            {
                self.active_attempts
                    .lock()
                    .await
                    .insert(id.clone(), claimed.writer.clone());
                return Ok(writer);
            }
            let candidate = match self
                .seal_new_observations(&loaded, ObservationPurpose::Claim, None)
                .await
            {
                Ok(Some(candidate)) => candidate,
                Ok(None) => {
                    return Err(CommitError::Corrupt(
                        "slot admission made no durable discovery progress".into(),
                    ));
                }
                Err(CommitError::GenerationConflict) => continue,
                Err(error) => return Err(error),
            };
            let mut state = loaded.state.clone();
            if candidate.selects_incoming_fence {
                // Neutral pages retain the previous public writer. Only an
                // admitted fence activates execution and consumes one claim.
                state.writer = Some(writer.clone());
                Self::ensure_claim_capacity(&state)?;
                state.claims = state
                    .claims
                    .checked_add(1)
                    .ok_or_else(|| CommitError::Capacity("writer claims".into()))?;
            }
            let incoming = candidate.selects_incoming_fence;
            if self
                .publish(
                    &loaded,
                    state,
                    Some(&(candidate.cut, candidate.identity)),
                    (),
                )
                .await?
                .is_some()
                && incoming
            {
                self.active_attempts
                    .lock()
                    .await
                    .insert(id.clone(), claimed.writer.clone());
                return Ok(writer);
            }
        }
        Err(CommitError::Capacity(
            "slot discovery progress reached its per-call budget; retry to continue".into(),
        ))
    }

    async fn prepare_tail_for_claim(
        &self,
        mut loaded: Loaded,
        predecessor: &SlotAllocation,
    ) -> Result<Loaded> {
        if control::cut_members(&loaded.selected.cut).len() + 2 <= MAX_CUT_MEMBERS
            || (loaded.state.manifest.is_none()
                && control::cut_members(&loaded.selected.cut).len() < MAX_CUT_MEMBERS - 1)
        {
            return Ok(loaded);
        }
        let id = loaded.id.clone();
        for _ in 0..CONTEND_ATTEMPTS {
            loaded.state.ensure_open()?;
            if &loaded.selected.control.allocation != predecessor {
                return Err(CommitError::Fenced);
            }
            let state = loaded.state.clone();
            if state.manifest.is_none() {
                return Err(CommitError::Capacity(
                    "full slot cut requires a checkpoint before another claim".into(),
                ));
            }
            if matches!(
                &loaded.selected.cut.body,
                CutBody::Compacted { checkpoint, wal_floor, .. }
                | CutBody::BulkSeeded { checkpoint, wal_floor, .. }
                    if Some(checkpoint) == state.manifest.as_ref()
                        && *wal_floor == state.wal_floor
            ) {
                return Err(CommitError::Capacity(
                    "retained slot live tail requires a newer checkpoint".into(),
                ));
            }
            let (cut, key, body) = self.compacted_cut(&loaded, &state)?;
            if control::cut_members(&cut).len() + 2 > MAX_CUT_MEMBERS {
                return Err(CommitError::Capacity(
                    "compaction cannot release enough slot membership".into(),
                ));
            }
            let identity = SlotCutIdentity {
                cut_id: cut.cut_id.clone(),
                terminal_slot: loaded.selected.frontier.last_sealed_slot,
                compaction_generation: cut.compaction_generation,
                object: self.publication_object(key, body).await?,
            };
            if self
                .publish(&loaded, state, Some(&(cut, identity)), ())
                .await?
                .is_some()
            {
                return self.load(&id).await;
            }
            loaded = self.load(&id).await?;
            if control::cut_members(&loaded.selected.cut).len() + 2 <= MAX_CUT_MEMBERS {
                return Ok(loaded);
            }
        }
        Err(CommitError::Capacity(
            "slot claim compaction contention".into(),
        ))
    }

    pub(super) fn ensure_claim_capacity(state: &IndexState) -> Result<()> {
        if state.claims >= crate::state::MAX_CLAIMS {
            Err(CommitError::Capacity("writer claims".into()))
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::ObjectMetadata;
    use object_store::memory::InMemory;
    use s3v_proto::{FORMAT_VERSION, Metric};
    use std::sync::Arc;

    #[tokio::test]
    async fn initializer_recovery_at_epoch_above_one_allows_first_api_claim_and_fences_competitor()
    {
        let store = Arc::new(InMemory::new());
        let first = ObjectMetadata::new(store.clone(), "test", None).unwrap();
        let second = ObjectMetadata::new(store.clone(), "test", None).unwrap();
        let competitor = ObjectMetadata::new(store, "test", None).unwrap();

        let id = IndexId {
            tenant: "tenant".into(),
            index: uuid::Uuid::new_v4().simple().to_string(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };

        // Two overlapping initializers bump the initializer epoch past 1 before Root publication.
        let _first_claim = first
            .slots
            .claims
            .claim_initializing(
                &id,
                &schema,
                "index_initializer",
                ClaimBudget {
                    root: None,
                    claims: 0,
                },
            )
            .await
            .unwrap();
        second.slots.initialize_index(&id, &schema).await.unwrap();

        let loaded = second.slots.load(&id).await.unwrap();
        let writer = SlotRuntime::current_attempt(&loaded).unwrap();
        assert_eq!(writer.owner, "index_initializer");
        assert!(writer.epoch >= 2);
        assert!(loaded.state.writer.is_none());
        assert_eq!(loaded.state.claims, 0);

        // First API writer claim succeeds even though initializer epoch > 1.
        let token = first
            .slots
            .ensure_api_writer(&id, "api-writer-a")
            .await
            .unwrap();
        assert_eq!(token.owner, "api-writer-a");

        // Subsequent competing API writer stays fenced.
        assert!(matches!(
            competitor
                .slots
                .ensure_api_writer(&id, "api-writer-b")
                .await,
            Err(CommitError::Fenced)
        ));

        // Explicit transfer_writer also permits taking over an epoch > 1 initializer root.
        let transfer_id = IndexId {
            tenant: "tenant".into(),
            index: uuid::Uuid::new_v4().simple().to_string(),
        };
        let _c1 = first
            .slots
            .claims
            .claim_initializing(
                &transfer_id,
                &schema,
                "index_initializer",
                ClaimBudget {
                    root: None,
                    claims: 0,
                },
            )
            .await
            .unwrap();
        second
            .slots
            .initialize_index(&transfer_id, &schema)
            .await
            .unwrap();
        let init_loaded = second.slots.load(&transfer_id).await.unwrap();
        let init_writer = SlotRuntime::current_attempt(&init_loaded).unwrap();
        assert!(init_writer.epoch >= 2);
        let init_token = WriterToken {
            owner: init_writer.owner,
            epoch: init_writer.epoch,
        };
        let wrong_epoch = WriterToken {
            owner: init_token.owner.clone(),
            epoch: init_token.epoch + 1,
        };
        assert!(matches!(
            competitor
                .writer_transfer(&transfer_id, &wrong_epoch, "api-writer-c")
                .unwrap()
                .execute()
                .await,
            Err(CommitError::Fenced)
        ));
        let transferred = competitor
            .writer_transfer(&transfer_id, &init_token, "api-writer-c")
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(transferred.owner, "api-writer-c");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_create_index_recovers_cleanly_across_competing_initializers() {
        let store = Arc::new(InMemory::new());
        let id = IndexId {
            tenant: "tenant".into(),
            index: uuid::Uuid::new_v4().simple().to_string(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Euclidean,
        };

        let mut tasks = tokio::task::JoinSet::new();
        for _ in 0..4 {
            let metadata = ObjectMetadata::new(store.clone(), "test", None).unwrap();
            let id = id.clone();
            let schema = schema.clone();
            tasks.spawn(async move { metadata.create_index(&id, &schema).await });
        }
        while let Some(res) = tasks.join_next().await {
            res.unwrap().unwrap();
        }

        let api_writer = ObjectMetadata::new(store, "test", None).unwrap();
        let token = api_writer
            .slots
            .ensure_api_writer(&id, "api-writer")
            .await
            .unwrap();
        assert_eq!(token.owner, "api-writer");
    }

    #[test]
    fn slot_retry_backoff_uses_full_jitter_within_cap() {
        assert_eq!(
            s3v_proto::jitter::full_jitter_duration(Duration::ZERO),
            Duration::ZERO
        );
        let _ = s3v_proto::jitter::next_jitter_u64();
        for max_shift in [3, 4] {
            for attempt in 0..CONTEND_ATTEMPTS {
                let cap = retry_backoff_cap(attempt, max_shift);
                let mut seen = std::collections::BTreeSet::new();
                for _ in 0..64 {
                    let delay = retry_full_jitter_backoff(attempt, max_shift);
                    assert!(
                        delay < cap,
                        "max_shift={max_shift} attempt={attempt}: delay {delay:?} must be strictly below cap {cap:?}"
                    );
                    seen.insert(delay);
                }
                assert!(
                    seen.len() > 1,
                    "max_shift={max_shift} attempt={attempt}: backoff should jitter across samples"
                );
            }
        }
    }
}
