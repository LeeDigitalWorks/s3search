//! Direct-WAL and grouped-locator slot appends, guarded commits, and collapsed writes.
use super::super::root_trace::Operation as RootOperation;
use super::*;
use crate::grouped::{MemberLocator, prepare_manifest_members, prepare_members};
use futures::{StreamExt, TryStreamExt};
use s3v_objstore::{Error as StoreError, Versioned, provider_timing::PublicationStage};
use tokio::sync::OwnedMutexGuard;
use tokio::time::Instant;

impl SlotRuntime {
    #[cfg(test)]
    pub(in super::super) async fn commit_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
    ) -> Result<CommitToken> {
        let members = prepare_members(batch, digest)?;
        self.commit_slot_with_members(id, writer, batch, digest, &members, false, None)
            .await
    }

    pub(in super::super) async fn commit_slot_arc(
        self: &Arc<Self>,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
    ) -> Result<CommitToken> {
        let members = prepare_members(batch, digest)?;
        self.commit_slot_with_members(id, writer, batch, digest, &members, false, Some(self))
            .await
    }

    #[cfg(test)]
    pub(in super::super) async fn commit_slot_fresh(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
    ) -> Result<CommitToken> {
        let members = prepare_members(batch, digest)?;
        self.commit_slot_with_members(id, writer, batch, digest, &members, true, None)
            .await
    }

    pub(in super::super) async fn commit_slot_fresh_arc(
        self: &Arc<Self>,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
    ) -> Result<CommitToken> {
        let members = prepare_members(batch, digest)?;
        self.commit_slot_with_members(id, writer, batch, digest, &members, true, Some(self))
            .await
    }

    pub(in super::super) async fn commit_grouped_manifest_slot(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        members: &[(&str, usize)],
    ) -> Result<CommitToken> {
        let locators = prepare_manifest_members(batch, digest, members)?;
        self.commit_slot_with_members(id, writer, batch, digest, &locators, false, None)
            .await
    }

    pub(in super::super) async fn commit_grouped_manifest_slot_fresh_members(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        members: &[(&str, usize)],
    ) -> Result<CommitToken> {
        let locators = prepare_manifest_members(batch, digest, members)?;
        self.commit_slot_with_members(id, writer, batch, digest, &locators, true, None)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_slot_with_members(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        members: &[MemberLocator],
        fresh_members: bool,
        owner: Option<&Arc<Self>>,
    ) -> Result<CommitToken> {
        let guard = self.tenure(id).await;
        if self.collapsed_direct_wal {
            if fresh_members {
                match Box::pin(
                    self.commit_collapsed_direct_wal(id, writer, batch, digest, &guard, owner),
                )
                .await
                {
                    Ok(Some(token)) => return Ok(token),
                    Ok(None) => {}
                    Err(error) => return Err(error),
                }
            } else {
                self.flush_collapsed_tail_guarded(id, &guard).await?;
            }
        }
        let mut recoverable_slot = false;
        let result = Box::pin(self.commit_slot_guarded(
            id,
            writer,
            batch,
            digest,
            members,
            fresh_members,
            &guard,
            &mut recoverable_slot,
        ))
        .await;
        match result {
            Err(error) if recoverable_slot && Self::retryable_append_failure(&error) => {
                // The same tenure can finish a recoverable slot later. Check
                // the selected cut once before reporting an unresolved write.
                match self.lookup_request(id, &batch.request_id, digest).await {
                    Ok(Some(token)) => Ok(token),
                    Err(error @ (CommitError::Corrupt(_) | CommitError::IdempotencyConflict)) => {
                        Err(error)
                    }
                    _ => Err(CommitError::UnknownOutcome),
                }
            }
            result => result,
        }
    }

    fn next_collapsed_token(state: &CollapsedWriterState, count: usize) -> Result<CommitToken> {
        if count == 0 {
            return Err(CommitError::Invalid(
                "wal batch requires at least one mutation".into(),
            ));
        }
        let cursor = state
            .next_sequence
            .checked_sub(1)
            .ok_or_else(|| CommitError::Capacity("sequence overflow".into()))?;
        if state.base_loaded.state.batches + state.unsealed.len() >= MAX_WAL_BATCHES {
            return Err(CommitError::Capacity(crate::WAL_BATCH_CAPACITY.into()));
        }
        if cursor > i64::MAX as u64 - count as u64 {
            return Err(CommitError::Capacity("sequence overflow".into()));
        }
        Ok(CommitToken {
            first_sequence: state.next_sequence,
            last_sequence: cursor + count as u64,
        })
    }

    pub(super) fn build_collapsed_plan(
        id: &IndexId,
        schema: &IndexSchema,
        attempt: &WriterAttempt,
        slot: u64,
        request_id: &str,
        digest: &str,
        token: CommitToken,
    ) -> SlotPlan {
        SlotPlan {
            header: SlotHeader {
                slot_format_version: SLOT_FORMAT_VERSION,
                index: id.clone(),
                slot,
                kind: SlotKind::Data,
                epoch: attempt.epoch,
                owner: attempt.owner.clone(),
                attempt_id: attempt.attempt_id.clone(),
            },
            schema_version: schema.version,
            request_id: request_id.into(),
            batch_digest: digest.into(),
            token,
        }
    }

    async fn commit_collapsed_direct_wal(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        _guard: &OwnedMutexGuard<()>,
        owner: Option<&Arc<Self>>,
    ) -> Result<Option<CommitToken>> {
        Box::pin(async move {
            if batch.index != *id {
                return Err(CommitError::Fenced);
            }
            let cached = self.collapsed_writers.lock().await.remove(id);
            let active = self.active_attempts.lock().await.get(id).cloned();
            let mut state = match cached {
                Some(state)
                    if active.as_ref() == Some(&state.attempt)
                        && state.attempt.owner == writer.owner
                        && state.attempt.epoch == writer.epoch =>
                {
                    state
                }
                _ => {
                    let mut loaded = self.append_load(id).await?;
                    loaded.state.ensure_open()?;
                    let attempt = Self::current_attempt(&loaded)?;
                    if active.as_ref() != Some(&attempt)
                        || loaded.state.writer.as_ref() != Some(writer)
                        || attempt.owner != writer.owner
                        || attempt.epoch != writer.epoch
                    {
                        return Err(CommitError::Fenced);
                    }
                    loaded = self.seal_existing_collapsed_tail(loaded).await?;
                    loaded.state.ensure_open()?;
                    let attempt = Self::current_attempt(&loaded)?;
                    if self.active_attempts.lock().await.get(id) != Some(&attempt)
                        || loaded.state.writer.as_ref() != Some(writer)
                    {
                        return Err(CommitError::Fenced);
                    }
                    Box::new(CollapsedWriterState {
                        attempt,
                        next_slot: loaded.selected.next_slot,
                        next_sequence: loaded.selected.frontier.next_sequence,
                        base_loaded: Box::new(loaded),
                        unsealed: Vec::new(),
                        unsealed_bytes: 0,
                        last_rollup: Instant::now(),
                    })
                }
            };

            let effective_rollup_interval = self
                .collapsed_rollup_interval
                .clamp(1, MAX_COLLAPSED_TAIL_PROBE / 2);
            let base_cut_len = control::cut_members(&state.base_loaded.selected.cut).len();
            if (base_cut_len + state.unsealed.len() >= MAX_CUT_MEMBERS
                || state.base_loaded.state.batches + state.unsealed.len() >= MAX_WAL_BATCHES
                || state.unsealed.len() >= MAX_COLLAPSED_TAIL_PROBE)
                && !state.unsealed.is_empty()
                && let Err(error) = self.rollup_collapsed_state(&mut state).await
            {
                if !matches!(error, CommitError::Fenced | CommitError::Corrupt(_)) {
                    self.insert_collapsed_writer(id, state).await;
                }
                return Err(error);
            }
            if state.unsealed.is_empty()
                && (control::cut_members(&state.base_loaded.selected.cut).len() >= MAX_CUT_MEMBERS
                    || state.base_loaded.state.batches >= MAX_WAL_BATCHES)
            {
                self.reload_collapsed_base(id, writer, &mut state).await?;
            }
            if control::cut_members(&state.base_loaded.selected.cut).len() + state.unsealed.len()
                >= MAX_CUT_MEMBERS
            {
                if state.unsealed.is_empty() {
                    self.insert_collapsed_writer(id, state).await;
                }
                return Err(CommitError::Capacity(CUT_MEMBER_CAPACITY.into()));
            }
            if state.base_loaded.state.batches + state.unsealed.len() >= MAX_WAL_BATCHES {
                if state.unsealed.is_empty() {
                    self.insert_collapsed_writer(id, state).await;
                }
                return Err(CommitError::Capacity(crate::WAL_BATCH_CAPACITY.into()));
            }
            if state.unsealed.len() >= MAX_COLLAPSED_TAIL_PROBE {
                self.insert_collapsed_writer(id, state).await;
                return Err(CommitError::Capacity(
                    "collapsed tail exceeds discovery horizon".into(),
                ));
            }
            let mut token = Self::next_collapsed_token(&state, batch.mutations.len())?;
            let mut plan = Self::build_collapsed_plan(
                id,
                &state.base_loaded.state.schema,
                &state.attempt,
                state.next_slot,
                &batch.request_id,
                digest,
                token.clone(),
            );
            let remaining_bytes = MAX_TAIL_BYTES.saturating_sub(
                state
                    .base_loaded
                    .state
                    .bytes
                    .saturating_add(state.unsealed_bytes as u64),
            );
            let prepared = match self
                .prepare_slot_data(
                    id,
                    &state.base_loaded.state.schema,
                    &plan,
                    batch,
                    remaining_bytes,
                )
                .await
            {
                Ok(prepared) => prepared,
                Err(CommitError::Capacity(ref reason)) if reason == crate::WAL_BYTE_CAPACITY => {
                    if !state.unsealed.is_empty() {
                        self.rollup_collapsed_state(&mut state).await?;
                    } else {
                        self.reload_collapsed_base(id, writer, &mut state).await?;
                    }
                    token = Self::next_collapsed_token(&state, batch.mutations.len())?;
                    plan = Self::build_collapsed_plan(
                        id,
                        &state.base_loaded.state.schema,
                        &state.attempt,
                        state.next_slot,
                        &batch.request_id,
                        digest,
                        token.clone(),
                    );
                    let remaining_bytes =
                        MAX_TAIL_BYTES.saturating_sub(state.base_loaded.state.bytes);
                    match self
                        .prepare_slot_data(
                            id,
                            &state.base_loaded.state.schema,
                            &plan,
                            batch,
                            remaining_bytes,
                        )
                        .await
                    {
                        Ok(prepared) => prepared,
                        Err(error) => {
                            if state.unsealed.is_empty() {
                                self.insert_collapsed_writer(id, state).await;
                            }
                            return Err(error);
                        }
                    }
                }
                Err(error) => {
                    if state.unsealed.is_empty() {
                        self.insert_collapsed_writer(id, state).await;
                    }
                    return Err(error);
                }
            };

            let attempted_slot = state.next_slot;
            match self.blobs.create_prepared(prepared).await {
                Ok(object) => {
                    state.next_slot = attempted_slot.checked_add(1).ok_or_else(|| {
                        CommitError::Capacity("physical slot space exhausted".into())
                    })?;
                    state.next_sequence = token
                        .last_sequence
                        .checked_add(1)
                        .ok_or_else(|| CommitError::Capacity("sequence overflow".into()))?;
                    state.unsealed_bytes = state
                        .unsealed_bytes
                        .saturating_add(usize::try_from(object.bytes).unwrap_or(usize::MAX));
                    self.cache_slot_header(id, attempted_slot, object.clone(), plan.clone())
                        .await;
                    state.unsealed.push(UnsealedDirectSlot { plan, object });

                    let cut_len = control::cut_members(&state.base_loaded.selected.cut).len()
                        + state.unsealed.len();
                    let batch_len = state.base_loaded.state.batches + state.unsealed.len();
                    let sync_threshold = effective_rollup_interval
                        .saturating_mul(2)
                        .min(MAX_COLLAPSED_TAIL_PROBE);
                    let must_rollup_sync = cut_len >= MAX_CUT_MEMBERS
                        || batch_len >= MAX_WAL_BATCHES
                        || state.unsealed.len() >= sync_threshold;
                    let want_rollup = state.unsealed.len() >= effective_rollup_interval
                        || state.last_rollup.elapsed() >= Duration::from_secs(5);
                    if must_rollup_sync
                        || (!(self.async_collapsed_rollup && owner.is_some()) && want_rollup)
                    {
                        match self.rollup_collapsed_state(&mut state).await {
                            Ok(()) => {}
                            Err(CommitError::Fenced) => return Err(CommitError::Fenced),
                            Err(error @ CommitError::Corrupt(_)) => return Err(error),
                            Err(error) => {
                                // Never acknowledge if unsealed slots would exceed the reader
                                // MAX_COLLAPSED_TAIL_PROBE discovery horizon.
                                if state.unsealed.len() > MAX_COLLAPSED_TAIL_PROBE {
                                    self.insert_collapsed_writer(id, state).await;
                                    return Err(error);
                                }
                                // The direct-WAL slot is durable in S3 within the 64-slot horizon;
                                // keep unsealed intact so the next write seals before slot 65.
                                self.insert_collapsed_writer(id, state).await;
                                return Ok(Some(token));
                            }
                        }
                    } else if self.async_collapsed_rollup
                        && want_rollup
                        && let Some(owner) = owner
                    {
                        let expected_attempt = state.attempt.clone();
                        self.insert_collapsed_writer(id, state).await;
                        Self::spawn_async_collapsed_rollup(
                            Arc::clone(owner),
                            id.clone(),
                            expected_attempt,
                        );
                        return Ok(Some(token));
                    }
                    self.insert_collapsed_writer(id, state).await;
                    Ok(Some(token))
                }
                Err(StoreError::IdempotencyConflict) => {
                    self.evict_slot_headers_from(id, attempted_slot).await;
                    let loaded = self.load(id).await?;
                    if loaded.state.writer.as_ref() != Some(writer)
                        || Self::current_attempt(&loaded).ok() != Some(state.attempt)
                    {
                        return Err(CommitError::Fenced);
                    }
                    Ok(None)
                }
                Err(_) => {
                    self.evict_slot_headers_from(id, attempted_slot).await;
                    Err(CommitError::UnknownOutcome)
                }
            }
        })
        .await
    }

    pub(super) fn retryable_append_failure(error: &CommitError) -> bool {
        matches!(
            error,
            CommitError::Capacity(_)
                | CommitError::Dependency(_)
                | CommitError::GenerationConflict
                | CommitError::Object(
                    StoreError::Capacity(_)
                        | StoreError::Dependency(_)
                        | StoreError::ObjectStorage { .. }
                )
        )
    }

    pub(super) fn unresolved_append(error: CommitError) -> CommitError {
        if Self::retryable_append_failure(&error) {
            CommitError::UnknownOutcome
        } else {
            error
        }
    }

    fn remaining_compaction_turn(&self, loaded: &Loaded) -> Option<Duration> {
        let claim = loaded.state.compaction_claim.as_ref()?;
        let manifest = loaded.state.manifest.as_ref()?;
        if claim.generation != Some(manifest.generation)
            || manifest.indexed_through <= loaded.state.wal_floor
        {
            return None;
        }
        let issued = claim.expires_at_ms.checked_sub(COMPACTION_CLAIM_MS)?;
        let age = self.clock.now_ms().ok()?.checked_sub(issued)?;
        self.compaction_writer_turn
            .checked_sub(Duration::from_millis(age))
            .filter(|d| !d.is_zero())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn commit_slot_guarded(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        batch: &WalBatch,
        digest: &str,
        members: &[MemberLocator],
        fresh_members: bool,
        guard: &OwnedMutexGuard<()>,
        recoverable_slot: &mut bool,
    ) -> Result<CommitToken> {
        let mut remaining = CONTEND_ATTEMPTS;
        let mut attempt_index = 0usize;
        let mut repaired_predecessor = false;
        let mut granted_turn = false;
        let mut verified_retry: Option<(SlotPlan, ObjectRef)> = None;
        'submit: while remaining != 0 {
            remaining -= 1;
            let first_attempt = attempt_index == 0;
            attempt_index += 1;
            let loaded =
                root_trace::phase(PublicationStage::AppendLoad, Box::pin(self.append_load(id)))
                    .await?;
            if loaded.state.resource_retirement.is_some() {
                self.clear_closed_runtime(id, guard).await;
            }
            loaded.state.ensure_open()?;
            let schema = loaded.state.schema.clone();
            let attempt = Self::current_attempt(&loaded)?;
            let private = self.active_attempts.lock().await.get(id).cloned();
            if private.as_ref() != Some(&attempt)
                || loaded.state.writer.as_ref() != Some(writer)
                || attempt.owner != writer.owner
                || attempt.epoch != writer.epoch
                || batch.index != *id
            {
                // The selected cut observed above authorizes its exact receipt
                // even after a restart or later progress. No new membership can
                // be allocated without the matching private attempt.
                s3v_format::layout::validate_write_id(&batch.request_id)?;
                if let Some(token) = self
                    .reconcile_request_receipt(&loaded, &batch.request_id, Some(digest))
                    .await?
                {
                    return Ok(token);
                }
                if let Some(token) = self
                    .reconcile_member_receipt(&loaded, &batch.request_id, Some(digest))
                    .await?
                {
                    return Ok(token);
                }
                return Err(CommitError::Fenced);
            }
            let (mut prior_with_record, occupied) = tokio::try_join!(
                root_trace::phase(
                    PublicationStage::RequestRecordLookup,
                    self.request(id, &schema, &batch.request_id),
                ),
                async {
                    s3v_objstore::provider_timing::publication_phase(
                        PublicationStage::OccupiedSlotRead,
                        self.claims
                            .blobs
                            .observe_slot(id, loaded.selected.next_slot),
                    )
                    .await
                    .map_err(CommitError::from)
                },
            )?;
            if let Some((prior, record)) = &prior_with_record {
                if record.batch_digest != digest {
                    return Err(CommitError::IdempotencyConflict);
                }
                if !matches!(record.decision, RequestDecision::Planned { .. }) {
                    *recoverable_slot = true;
                }
                if let RequestDecision::Committed {
                    plan,
                    slot,
                    sealed_cut,
                } = &record.decision
                {
                    return self.receipt(&loaded, plan, slot, sealed_cut).await;
                }
                if let Some(token) = self.selected_receipt(&loaded, prior, record, true).await? {
                    return Ok(token);
                }
            }
            if verified_retry.as_ref().is_some_and(|(_, proof)| {
                occupied
                    .as_ref()
                    .is_none_or(|(observed, _)| observed != proof)
            }) {
                verified_retry = None;
            }
            if let Some((object, body)) = occupied {
                let winner = slot::decode_slot(&body, id, &schema, &object.key)
                    .map_err(crate::slot_claim::codec)?;
                let SlotRecord::Data(data) = winner else {
                    return Err(CommitError::Fenced);
                };
                if !same_writer(&data.plan.header, &attempt) {
                    return Err(CommitError::Fenced);
                }
                if data.plan.request_id != batch.request_id {
                    let Some((prior, record)) =
                        self.request(id, &schema, &data.plan.request_id).await?
                    else {
                        return Err(CommitError::UnknownOutcome);
                    };
                    if record.plan() != &data.plan
                        || !match &record.decision {
                            RequestDecision::Planned { .. } => true,
                            RequestDecision::Committing { slot, .. } => slot == &object,
                            RequestDecision::Committed { .. } => false,
                        }
                    {
                        return Err(CommitError::UnknownOutcome);
                    }
                    if self
                        .finish_append(
                            loaded,
                            prior,
                            record,
                            VerifiedDataSlot {
                                object,
                                plan: &data.plan,
                            },
                            &mut remaining,
                        )
                        .await?
                        && !repaired_predecessor
                    {
                        // Publication and the exact predecessor receipt are durable.
                        // Give the new request its normal budget once after repair.
                        repaired_predecessor = true;
                        remaining = CONTEND_ATTEMPTS;
                    }
                    continue;
                }
                *recoverable_slot = true;
            }
            if let Some(token) = self
                .standalone_member_replay(&loaded, &attempt, &batch.request_id, digest)
                .await?
            {
                return Ok(token);
            }
            // Only a fresh allocation can yield. Reconcile a previously occupied
            // slot or existing receipt without delaying recovery.
            if !granted_turn
                && !self.compaction_writer_turn.is_zero()
                && prior_with_record.is_none()
                && !*recoverable_slot
                && let Some(delay) = self.remaining_compaction_turn(&loaded)
            {
                granted_turn = true;
                drop(loaded);
                root_trace::phase(PublicationStage::CompactionWriterTurn, async {
                    tokio::time::sleep(delay).await;
                    Ok(())
                })
                .await?;
                // Reload the authoritative fence, claim and cut. The advisory
                // wait is bounded once per call and spends no conflict retry.
                remaining += 1;
                continue;
            }
            let token =
                loaded
                    .state
                    .next_token(writer, schema.version, 0, batch.mutations.len())?;
            let mut plan = SlotPlan {
                header: SlotHeader {
                    slot_format_version: SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: loaded.selected.next_slot,
                    kind: SlotKind::Data,
                    epoch: attempt.epoch,
                    owner: attempt.owner.clone(),
                    attempt_id: attempt.attempt_id.clone(),
                },
                schema_version: schema.version,
                request_id: batch.request_id.clone(),
                batch_digest: digest.into(),
                token: token.clone(),
            };
            let mut replan = None;
            if let Some((_, record)) = &prior_with_record {
                let held = record.plan().clone();
                let committing = matches!(record.decision, RequestDecision::Committing { .. });
                let same_attempt = same_writer(&held.header, &attempt);
                let superseded = Self::reusable_request(&loaded, record, &attempt);
                if superseded {
                    if let RequestDecision::Committing {
                        plan,
                        slot,
                        sealed_cut,
                    } = &record.decision
                    {
                        self.verify_candidate_membership(&loaded, plan, slot, sealed_cut)
                            .await?;
                    }
                    replan = Some(RequestRecord {
                        decision: RequestDecision::Planned { plan: plan.clone() },
                        ..record.clone()
                    });
                } else {
                    if !same_attempt
                        || (!committing
                            && (held.header.slot != loaded.selected.next_slot
                                || held.token.first_sequence
                                    != loaded.selected.frontier.next_sequence))
                    {
                        return Err(CommitError::UnknownOutcome);
                    }
                    plan = held;
                }
            }
            let reservations = if fresh_members
                && first_attempt
                && prior_with_record.is_none()
                && members.len() > 1
            {
                members
                    .iter()
                    .map(|locator| Ok(Some((None, Bytes::from(serde_json::to_vec(locator)?)))))
                    .collect::<Result<Vec<_>>>()?
            } else {
                let mut reservations = Vec::with_capacity(members.len());
                // Each member starts two conditional reads. Scale concurrency with
                // currently available conditional permits while leaving headroom
                // for concurrent queries.
                let parallel_members = if members.len() > 1 {
                    (self
                        .state
                        .shared_operation_budget()
                        .available_permits()
                        .saturating_sub(4)
                        / 2)
                    .clamp(1, 24)
                } else {
                    1
                };
                for chunk in members.chunks(parallel_members) {
                    let mut pending = Vec::with_capacity(chunk.len());
                    for locator in chunk {
                        pending.push(root_trace::phase(
                            PublicationStage::SlotReservation,
                            self.group_member_reservation(&loaded, &attempt, locator),
                        ));
                    }
                    reservations.extend(futures::future::try_join_all(pending).await?);
                }
                reservations
            };
            // An empty ordinal and a fresh request give a definite refusal before any
            // durable reservation. An occupied slot still follows normal recovery.
            let members_in_cut = control::cut_members(&loaded.selected.cut);
            if prior_with_record.is_none()
                && !*recoverable_slot
                && members_in_cut.len() >= MAX_CUT_MEMBERS
                && members_in_cut.iter().all(|member| {
                    Self::retain_for_observation(member, &attempt, &loaded.selected.frontier)
                })
            {
                return root_trace::phase(
                    PublicationStage::SlotPreparation,
                    std::future::ready(Err(CommitError::Capacity(CUT_MEMBER_CAPACITY.into()))),
                )
                .await;
            }
            // A lost selection can leave our verified immutable slot unselected. Reuse
            // only its bytes, within this submission, after current authority, replay,
            // the occupied ordinal and all member reservations have been checked.
            // Rebuild the cut and apply the current tail budget on either path.
            let remaining_bytes = MAX_TAIL_BYTES.saturating_sub(loaded.state.bytes);
            let reusable =
                verified_retry.take().filter(|(verified, object)| {
                    verified == &plan
                    && plan.header.slot == loaded.selected.next_slot
                    && plan.token.first_sequence == loaded.selected.frontier.next_sequence
                    && same_writer(&plan.header, &attempt)
                    && prior_with_record.as_ref().is_some_and(|(_, record)| matches!(
                        &record.decision, RequestDecision::Committing { plan: held, slot, .. }
                            if held == &plan && slot == object
                    ))
                });
            enum SlotTransfer {
                Verified(ObjectRef),
                Prepared(s3v_objstore::PreparedBlob),
            }
            let transfer = match reusable {
                Some((_, object)) if object.bytes <= remaining_bytes => {
                    SlotTransfer::Verified(object)
                }
                _ => SlotTransfer::Prepared(
                    root_trace::phase(
                        PublicationStage::SlotPreparation,
                        self.prepare_slot_data(id, &schema, &plan, batch, remaining_bytes),
                    )
                    .await?,
                ),
            };
            if let Some(replan) = replan {
                let Some((prior, _)) = prior_with_record.as_ref() else {
                    return Err(CommitError::Corrupt(
                        "request reservation disappeared".into(),
                    ));
                };
                let prior = root_trace::phase(
                    PublicationStage::PlannedRecord,
                    self.put_request(id, &schema, prior, replan.clone()),
                )
                .await?;
                prior_with_record = Some((prior, replan));
            }
            let contested = root_trace::phase(PublicationStage::PlannedRecord, async {
                if prior_with_record.is_none() {
                    let record = RequestRecord {
                        request_record_version: REQUEST_RECORD_VERSION,
                        index: id.clone(),
                        request_id: batch.request_id.clone(),
                        batch_digest: digest.into(),
                        decision: RequestDecision::Planned { plan: plan.clone() },
                    };
                    let bytes = slot::encode_request(&record, id, &schema)
                        .map_err(crate::slot_claim::codec)?;
                    if self.use_planned_version {
                        let Some(raw) = self
                            .state
                            .create_request_version(id, &batch.request_id, bytes)
                            .await?
                        else {
                            return Ok(true);
                        };
                        prior_with_record = Some((raw, record));
                    } else {
                        if !self
                            .state
                            .write_request(id, &batch.request_id, None, bytes)
                            .await?
                        {
                            return Ok(true);
                        }
                        prior_with_record = self.request(id, &schema, &batch.request_id).await?;
                    }
                }
                Ok::<bool, CommitError>(false)
            })
            .await?;
            if contested {
                continue;
            }
            // The physical request exists before its locators. All locators
            // are durable before the immutable slot can be selected.
            // Encrypt each locator sequentially so bounded envelope-encryption
            // CPU concurrency cannot fail with capacity before the parallel
            // conditional PUT wave runs.
            let concurrency = self
                .state
                .shared_operation_budget()
                .available_permits()
                .saturating_sub(2)
                .clamp(1, self.member_locator_concurrency);
            let mut prepared_writes = Vec::with_capacity(members.len());
            for (locator, reservation) in members.iter().zip(reservations) {
                if let Some((prior, bytes)) = reservation {
                    let prepared = root_trace::phase(PublicationStage::MemberLocatorWrite, async {
                        self.state
                            .prepare_request_member(id, &locator.request_id, bytes)
                            .await
                            .map_err(CommitError::from)
                    })
                    .await?;
                    prepared_writes.push((prior, prepared));
                }
            }
            let outcomes: Vec<bool> = futures::stream::iter(prepared_writes)
                .map(|(prior, prepared)| {
                    root_trace::phase(PublicationStage::MemberLocatorWrite, async move {
                        self.state
                            .write_prepared_request_member(prepared, prior.as_ref())
                            .await
                            .map_err(CommitError::from)
                    })
                })
                .buffer_unordered(concurrency)
                .try_collect()
                .await?;
            if outcomes.contains(&false) {
                continue 'submit;
            }
            let object = match transfer {
                SlotTransfer::Verified(verified) => verified,
                SlotTransfer::Prepared(prepared) => {
                    root_trace::phase(
                        PublicationStage::SlotSeal,
                        self.write_immutable(prepared, Some(recoverable_slot), self.create_first),
                    )
                    .await?
                }
            };
            let Some((prior, record)) = prior_with_record else {
                return Err(CommitError::Corrupt(
                    "request reservation disappeared".into(),
                ));
            };
            let proof = self.reuse_retry_slot.then(|| object.clone());
            if self
                .finish_append(
                    loaded,
                    prior,
                    record,
                    VerifiedDataSlot {
                        object,
                        plan: &plan,
                    },
                    &mut remaining,
                )
                .await?
            {
                return Ok(plan.token);
            }
            verified_retry = proof.map(|object| (plan, object));
        }
        Err(CommitError::Capacity("slot request contention".into()))
    }

    async fn finish_append(
        &self,
        loaded: Loaded,
        prior: Versioned,
        record: RequestRecord,
        slot: VerifiedDataSlot<'_>,
        remaining: &mut usize,
    ) -> Result<bool> {
        let id = loaded.id.clone();
        let schema = loaded.state.schema.clone();
        let plan = record.plan().clone();
        if slot.plan != &plan || slot.object.key != layout::slot_key(&id, plan.header.slot)? {
            return Err(CommitError::Corrupt(
                "verified slot does not match request plan".into(),
            ));
        }
        let next = match root_trace::phase(
            PublicationStage::SealedCut,
            self.seal_new_observations(&loaded, ObservationPurpose::Append, Some(&slot)),
        )
        .await
        {
            // The immutable slot is durable, but this attempt has not selected
            // it. Reload the fence and request under the outer submission budget.
            Err(CommitError::Object(StoreError::Capacity(reason)))
                if *remaining > 0 && reason == "storage pending operation limit" =>
            {
                return Ok(false);
            }
            result => result?,
        };
        let object = slot.object;
        let Some(candidate) = next else {
            return Err(CommitError::Corrupt(
                "accepted slot did not produce a complete sealed cut".into(),
            ));
        };
        let ObservationCandidate {
            cut,
            identity,
            continuing,
            ..
        } = candidate;
        if !Self::contains_plan(&cut, &plan, &object) {
            if continuing {
                let state = loaded.state.clone();
                return root_trace::run(RootOperation::AppendSelection, async {
                    loaded.observe_stage_depth();
                    self.publish(&loaded, state, Some(&(cut, identity)), ())
                        .await?;
                    root_trace::reselect();
                    Ok(false)
                })
                .await;
            }
            return Err(CommitError::Corrupt(
                "sealed cut omits the requested slot".into(),
            ));
        }
        if let RequestDecision::Committing {
            slot, sealed_cut, ..
        } = &record.decision
        {
            if slot != &object {
                return Err(CommitError::Corrupt(
                    "committing request differs from its immutable slot".into(),
                ));
            }
            if sealed_cut != &identity {
                self.verify_candidate_membership(&loaded, &plan, slot, sealed_cut)
                    .await?;
            }
        }
        let committing = RequestRecord {
            decision: RequestDecision::Committing {
                plan: plan.clone(),
                slot: object.clone(),
                sealed_cut: identity.clone(),
            },
            ..record
        };
        let prior = match root_trace::phase(
            PublicationStage::CommittingRecord,
            self.put_request(&id, &schema, &prior, committing.clone()),
        )
        .await
        {
            // A definite version conflict requires reloading the writer, selected
            // membership and original record under the existing submission budget.
            Err(CommitError::GenerationConflict) => return Ok(false),
            result => result?,
        };
        let single_append = plan.header.slot == loaded.selected.next_slot
            && identity.terminal_slot == plan.header.slot;
        let prepared = (cut, identity);
        let selected = root_trace::run(RootOperation::AppendSelection, async {
            loaded.observe_stage_depth();
            let mut base = loaded;
            for attempt in 0..2 {
                let _guard = self.publication_guard(&id, "append").await;
                let current = match self.refresh_append_base(base).await {
                    Ok(Some(current)) => current,
                    Ok(None) => break,
                    // No conditional write has started on this pass. Release the
                    // publication lock and reload the fence, cut and group receipt
                    // using the outer submission's remaining attempts.
                    Err(CommitError::Object(StoreError::Capacity(reason)))
                        if attempt == 0
                            && *remaining > 0
                            && reason == "storage pending operation limit" =>
                    {
                        root_trace::reselect_reason("refresh_immutable_pending");
                        break;
                    }
                    Err(error) => {
                        root_trace::append_selection_failed("refresh_predecessor");
                        return Err(error);
                    }
                };
                // Spend the outer submission budget only when actually retrying
                // selection. A changed fence or compacted cut needs rediscovery.
                if attempt == 1 {
                    *remaining -= 1;
                }
                if self
                    .publish(&current, current.state.clone(), Some(&prepared), ())
                    .await?
                    .is_some()
                {
                    return Ok(true);
                }
                if attempt == 0 && *remaining > 0 {
                    root_trace::retry();
                    base = current;
                } else {
                    break;
                }
            }
            root_trace::reselect();
            Ok(false)
        })
        .await?;
        if !selected {
            return Ok(false);
        }
        self.persist_receipt(
            &id,
            &schema,
            &prior,
            RequestRecord {
                decision: RequestDecision::Committed {
                    plan: plan.clone(),
                    slot: object,
                    sealed_cut: prepared.1.clone(),
                },
                ..committing
            },
        )
        .await?;
        if single_append {
            *self.finalized_cut.lock().await = Some((id, prepared.1));
        }
        Ok(true)
    }

    /// Reapply an authenticated, prepared cut only to its original allocation
    /// and predecessor. Preserve all lifecycle/receipt state from the latest Root.
    pub(super) async fn refresh_append_base(&self, prior: Loaded) -> Result<Option<Loaded>> {
        let raw = self
            .state
            .read(&prior.id, CONTROL)
            .await?
            .ok_or(CommitError::NotFound)?;
        if raw.bytes == *prior.selected.bytes()? {
            return Ok(Some(prior));
        }
        let schema = &prior.state.schema;
        let control = self.claims.parse_control(&prior.id, schema, &raw.bytes)?;
        let predecessor = &prior.selected.control;
        let changed = if control.allocation != predecessor.allocation {
            Some("allocation_changed")
        } else if control.sealed_cut.compaction_generation
            != predecessor.sealed_cut.compaction_generation
        {
            Some("compaction_changed_cut")
        } else if control.sealed_cut != predecessor.sealed_cut {
            Some("cut_changed")
        } else {
            None
        };
        // An incompatible identity can only discard this proposal. The next
        // submission attempt must read and authenticate the current cut afresh.
        if self.append_refresh_identity_precheck
            && let Some(reason) = changed
        {
            root_trace::append_refresh_identity_rejected(reason, control.sealed_cut.object.bytes);
            root_trace::reselect_reason(reason);
            return Ok(None);
        }
        let selected = s3v_objstore::provider_timing::publication_phase(
            PublicationStage::SelectedCutAuthentication,
            self.claims
                .authenticate_control(&prior.id, schema, control, Some(raw)),
        )
        .await?;
        if let Some(reason) = changed {
            root_trace::reselect_reason(reason);
            return Ok(None);
        }
        let current = self.load_selected(&prior.id, selected).await?;
        if current.state.schema != prior.state.schema
            || current.state.writer != prior.state.writer
            || current.state.wal_floor != prior.state.wal_floor
            || current.state.resource_retirement.is_some()
        {
            root_trace::reselect_reason("lifecycle_changed");
            return Ok(None);
        }
        Ok(Some(current))
    }
}
