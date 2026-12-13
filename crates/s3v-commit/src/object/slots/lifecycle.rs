//! Lifecycle state transitions: manifests, jobs, reader pins, retirement, and terminal archives.
use super::super::ReaderPinOperation;
use super::super::root_trace::Operation as RootOperation;
use super::*;
use crate::{PublishManifestRequest, RetirementRequest, SeedBulkManifestRequest};

impl SlotRuntime {
    async fn write_job_archive(
        &self,
        id: &IndexId,
        job_id: &str,
        record: &crate::StoredJob,
    ) -> Result<()> {
        let expected = Bytes::from(serde_json::to_vec(&SlotJobArchive {
            format: ROOT_FORMAT,
            index: id.clone(),
            job_id: job_id.into(),
            record: record.clone(),
        })?);
        let prior = self
            .state
            .read_archive(id, layout::SlotArchiveKind::Job, job_id)
            .await?;
        if !self
            .state
            .write_archive(
                id,
                layout::SlotArchiveKind::Job,
                job_id,
                prior.as_ref(),
                expected.clone(),
            )
            .await?
        {
            let actual = self
                .state
                .read_archive(id, layout::SlotArchiveKind::Job, job_id)
                .await?;
            if actual.as_ref().map(|actual| &actual.bytes) != Some(&expected) {
                return Err(CommitError::IdempotencyConflict);
            }
        }
        Ok(())
    }

    pub(super) async fn write_ticket_archive(
        &self,
        id: &IndexId,
        ticket_id: &str,
        record: &crate::StoredTicket,
    ) -> Result<()> {
        let expected = Bytes::from(serde_json::to_vec(&SlotTicketArchive {
            format: ROOT_FORMAT,
            index: id.clone(),
            ticket_id: ticket_id.into(),
            record: record.clone(),
        })?);
        let prior = self
            .state
            .read_archive(id, layout::SlotArchiveKind::Ticket, ticket_id)
            .await?;
        if !self
            .state
            .write_archive(
                id,
                layout::SlotArchiveKind::Ticket,
                ticket_id,
                prior.as_ref(),
                expected.clone(),
            )
            .await?
        {
            let actual = self
                .state
                .read_archive(id, layout::SlotArchiveKind::Ticket, ticket_id)
                .await?;
            if actual.as_ref().map(|actual| &actual.bytes) != Some(&expected) {
                return Err(CommitError::IdempotencyConflict);
            }
        }
        Ok(())
    }

    pub(super) async fn restore_job(
        &self,
        id: &IndexId,
        state: &mut IndexState,
        job_id: &str,
    ) -> Result<()> {
        if state.lifecycle.jobs.contains_key(job_id)
            || state.lifecycle.archived.contains_key(job_id)
        {
            return Ok(());
        }
        let Some(raw) = self
            .state
            .read_archive(id, layout::SlotArchiveKind::Job, job_id)
            .await?
        else {
            return Ok(());
        };
        if raw.bytes.len() > MAX_BATCH_BYTES {
            return Err(CommitError::Capacity("slot job archive bytes".into()));
        }
        let archive: SlotJobArchive = serde_json::from_slice(&raw.bytes)
            .map_err(|_| CommitError::Corrupt("invalid slot job archive".into()))?;
        if archive.format != ROOT_FORMAT
            || archive.index != *id
            || archive.job_id != job_id
            || archive.record.record.job_id != job_id
            || !matches!(
                archive.record.record.phase,
                JobPhase::Completed | JobPhase::Failed
            )
        {
            return Err(CommitError::Corrupt(
                "invalid slot job archive identity".into(),
            ));
        }
        state
            .lifecycle
            .archived
            .insert(job_id.into(), archive.record);
        Ok(())
    }

    pub(super) async fn restore_ticket(
        &self,
        id: &IndexId,
        state: &mut IndexState,
        ticket_id: &str,
    ) -> Result<()> {
        if state.tickets.contains_key(ticket_id) {
            return Ok(());
        }
        let Some(raw) = self
            .state
            .read_archive(id, layout::SlotArchiveKind::Ticket, ticket_id)
            .await?
        else {
            return Ok(());
        };
        if raw.bytes.len() > MAX_BATCH_BYTES {
            return Err(CommitError::Capacity("slot ticket archive bytes".into()));
        }
        let archive: SlotTicketArchive = serde_json::from_slice(&raw.bytes)
            .map_err(|_| CommitError::Corrupt("invalid slot ticket archive".into()))?;
        if archive.format != ROOT_FORMAT
            || archive.index != *id
            || archive.ticket_id != ticket_id
            || archive.record.ticket.ticket_id != ticket_id
            || archive.record.ticket.index != *id
            || !archive.record.ticket.completed
            || archive.record.ticket.next_object != archive.record.ticket.objects.len()
        {
            return Err(CommitError::Corrupt(
                "invalid slot ticket archive identity".into(),
            ));
        }
        state.tickets.insert(ticket_id.into(), archive.record);
        Ok(())
    }

    pub(super) async fn externalize_terminal(
        &self,
        loaded: &Loaded,
        state: &mut IndexState,
    ) -> Result<()> {
        let id = &loaded.id;
        const MAX_EVICTIONS: usize = 16;
        // Completed/failed jobs remain visible in the current lifecycle view
        // until the durable compaction/archive transition selects their receipts.
        let jobs = state
            .lifecycle
            .archived
            .iter()
            .take(MAX_EVICTIONS)
            .map(|(job_id, record)| (job_id.clone(), record.clone()))
            .collect::<Vec<_>>();
        for (job_id, record) in &jobs {
            self.write_job_archive(id, job_id, record).await?;
        }
        for (job_id, expected) in &jobs {
            if state.lifecycle.archived.get(job_id).is_some_and(|actual| {
                actual.record == expected.record && actual.claims == expected.claims
            }) {
                state.lifecycle.archived.remove(job_id);
            }
        }
        let tickets = state
            .tickets
            .values()
            // A newly computed empty ticket can change when this Root loses
            // its CAS to a reader. Select it in a Root before writing the
            // independently discoverable terminal receipt.
            .filter(|ticket| {
                ticket.ticket.completed
                    && loaded.state.tickets.contains_key(&ticket.ticket.ticket_id)
            })
            .take(MAX_EVICTIONS)
            .map(|ticket| (ticket.ticket.ticket_id.clone(), ticket.clone()))
            .collect::<Vec<_>>();
        for (ticket_id, record) in &tickets {
            self.write_ticket_archive(id, ticket_id, record).await?;
        }
        for (ticket_id, expected) in &tickets {
            if state.tickets.get(ticket_id).is_some_and(|actual| {
                actual.fingerprint == expected.fingerprint && actual.ticket == expected.ticket
            }) {
                state.tickets.remove(ticket_id);
            }
        }
        Ok(())
    }

    pub(in super::super) async fn publish_manifest(
        &self,
        request: PublishManifestRequest<'_>,
    ) -> Result<ManifestRef> {
        root_trace::run(RootOperation::ManifestSelection, async {
            reject_slot_as_manifest(request.id, request.manifest)?;
            if !self.collapsed_direct_wal {
                return self
                    .update(request.id, |state| state.publish_manifest(request))
                    .await;
            }
            {
                let guard = self.tenure(request.id).await;
                self.flush_collapsed_tail_guarded(request.id, &guard)
                    .await?;
            }
            Box::pin(async move {
                for _ in 0..CONTEND_ATTEMPTS {
                    let loaded = self.load(request.id).await?;
                    if request.manifest.indexed_through > loaded.state.cursor
                        && loaded.state.resource_retirement.is_none()
                        && let Some(candidate) = self
                            .seal_new_observations(&loaded, ObservationPurpose::Append, None)
                            .await?
                    {
                        if candidate.continuing {
                            let _ = self
                                .publish(
                                    &loaded,
                                    loaded.state.clone(),
                                    Some(&(candidate.cut, candidate.identity)),
                                    (),
                                )
                                .await?;
                            continue;
                        }
                        let mut state = loaded.state.clone();
                        let frontier = control::validate_extension_frontier(
                            &loaded.selected.control,
                            &loaded.selected.cut,
                            &candidate.cut,
                            request.id,
                            &state.schema,
                        )
                        .map_err(crate::slot_claim::codec)?;
                        self.project_membership(
                            &mut state,
                            &candidate.cut,
                            &candidate.identity,
                            &frontier,
                        )?;
                        let manifest = state.publish_manifest(request)?;
                        if let Some(published) = self
                            .publish(
                                &loaded,
                                state,
                                Some(&(candidate.cut, candidate.identity)),
                                manifest,
                            )
                            .await?
                        {
                            return Ok(published);
                        }
                        continue;
                    }
                    let mut state = loaded.state.clone();
                    let manifest = state.publish_manifest(request)?;
                    if let Some(published) = self.publish(&loaded, state, None, manifest).await? {
                        return Ok(published);
                    }
                }
                Err(CommitError::Capacity(crate::SLOT_CONTROL_CONTENTION.into()))
            })
            .await
        })
        .await
    }

    fn bulk_seeded_cut(
        &self,
        loaded: &Loaded,
        state: &IndexState,
        manifest: &ManifestRef,
    ) -> Result<(SealedCut, String, Bytes)> {
        let publisher = Self::current_attempt(loaded)?;
        let members = if loaded.selected.frontier.nearest_fence_epoch == 0 {
            Vec::new()
        } else {
            let anchor = control::cut_members(&loaded.selected.cut)
                .iter()
                .rev()
                .find(|member| {
                    matches!(
                        member,
                        CutMember::Fence { fence, .. }
                            if fence.header.epoch == loaded.selected.frontier.nearest_fence_epoch
                                && Some(&fence.header.attempt_id)
                                    == loaded.selected.frontier.nearest_attempt_id.as_ref()
                    )
                })
                .ok_or_else(|| CommitError::Corrupt("bulk seed has no fence anchor".into()))?;
            vec![anchor.clone()]
        };
        let cut_id = identity_uuid(&serde_json::to_vec(&(
            "s3search-bulk-seeded-cut-v1",
            &loaded.selected.control.sealed_cut,
            manifest,
            state.wal_floor,
            &publisher,
            &members,
        ))?);
        let next_sequence = state
            .wal_floor
            .checked_add(1)
            .ok_or_else(|| CommitError::Capacity("sequence overflow".into()))?;
        let frontier = SlotFrontier {
            cut_id: cut_id.clone(),
            last_sealed_slot: loaded.selected.frontier.last_sealed_slot,
            next_sequence,
            nearest_fence_epoch: loaded.selected.frontier.nearest_fence_epoch,
            nearest_attempt_id: loaded.selected.frontier.nearest_attempt_id.clone(),
            compaction_generation: 1,
        };
        let cut = SealedCut {
            cut_version: SEALED_CUT_VERSION,
            index: loaded.id.clone(),
            schema_version: state.schema.version,
            cut_id,
            compaction_generation: 1,
            body: CutBody::BulkSeeded {
                publisher,
                base: Box::new(CutBase {
                    identity: loaded.selected.control.sealed_cut.clone(),
                    frontier: loaded.selected.frontier.clone(),
                }),
                checkpoint: manifest.clone(),
                wal_floor: state.wal_floor,
                frontier,
                members,
            },
        };
        let encoded = control::encode_cut_extension(
            &loaded.selected.control,
            &loaded.selected.cut,
            &cut,
            &loaded.id,
            &state.schema,
        )
        .map_err(crate::slot_claim::codec)?;
        Ok((cut, encoded.key, encoded.body))
    }

    pub(in super::super) async fn seed_bulk_manifest(
        &self,
        request: SeedBulkManifestRequest<'_>,
    ) -> Result<ManifestRef> {
        root_trace::run(RootOperation::ManifestSelection, async {
            reject_slot_as_manifest(request.id, request.manifest)?;
            crate::validate_bulk_seed(request)?;
            let _tenure = if self.collapsed_direct_wal {
                let guard = self.tenure(request.id).await;
                self.flush_collapsed_tail_guarded(request.id, &guard)
                    .await?;
                Some(guard)
            } else {
                None
            };
            Box::pin(async move {
                for attempt in 0..CONTEND_ATTEMPTS {
                    let mut loaded = self.load(request.id).await?;
                    loaded.state.ensure_open()?;
                    if let Some(prior) = loaded.state.manifests.get(&1) {
                        return crate::replay_manifest(prior, request.manifest);
                    }
                    if self.collapsed_direct_wal
                        && self
                            .claims
                            .blobs
                            .observe_slot(request.id, loaded.selected.next_slot)
                            .await?
                            .is_some()
                    {
                        loaded = self.seal_existing_collapsed_tail(loaded).await?;
                        loaded.state.ensure_open()?;
                        if let Some(prior) = loaded.state.manifests.get(&1) {
                            return crate::replay_manifest(prior, request.manifest);
                        }
                    }
                    let mut state = loaded.state.clone();
                    let manifest = state.seed_bulk_manifest(request)?;
                    let (cut, key, body) = self.bulk_seeded_cut(&loaded, &state, &manifest)?;
                    let identity = SlotCutIdentity {
                        cut_id: cut.cut_id.clone(),
                        terminal_slot: loaded.selected.frontier.last_sealed_slot,
                        compaction_generation: cut.compaction_generation,
                        object: self.publication_object(key, body).await?,
                    };
                    if let Some(seeded) = self
                        .publish(&loaded, state, Some(&(cut, identity)), manifest)
                        .await?
                    {
                        if self.collapsed_direct_wal {
                            self.collapsed_writers.lock().await.remove(request.id);
                        }
                        return Ok(seeded);
                    }
                    if attempt + 1 < CONTEND_ATTEMPTS {
                        root_trace::retry();
                    }
                }
                Err(CommitError::Capacity(crate::SLOT_CONTROL_CONTENTION.into()))
            })
            .await
        })
        .await
    }

    pub(in super::super) async fn retire_resource(
        &self,
        id: &IndexId,
    ) -> Result<ResourceRetirement> {
        root_trace::run(RootOperation::Cleanup, async {
            if self.collapsed_direct_wal {
                let guard = self.tenure(id).await;
                self.flush_collapsed_tail_guarded(id, &guard).await?;
            }
            let result = self
                .update(id, |state| state.close(id, self.clock.now_ms()?))
                .await;
            if result.is_ok() {
                let guard = root_trace::wait_for_lock(self.tenure(id), true).await;
                // Existing guarded work completed before this tenure was acquired;
                // later commit/claim attempts see the durable closed tombstone.
                self.clear_closed_runtime(id, &guard).await;
            }
            result
        })
        .await
    }

    pub(in super::super) async fn resource_retirement(
        &self,
        id: &IndexId,
    ) -> Result<Option<ResourceRetirement>> {
        let has_live_base = self.has_live_published_base(id);
        let raw = match self
            .claims
            .read_current_control_with_legacy_head(id, self.overlap_control_reads, !has_live_base)
            .await
        {
            Ok(raw) => raw,
            Err(err) => {
                if has_live_base {
                    self.invalidate_published_base(id);
                }
                return Err(err);
            }
        };
        let matched = match self.match_cached_published_base(id, &raw) {
            Ok(matched) => matched,
            Err(err) => {
                if has_live_base {
                    self.invalidate_published_base(id);
                }
                return Err(err);
            }
        };
        if let Some((_, cached)) = matched
            && cached.state.resource_retirement.is_none()
        {
            return Ok(None);
        }
        let loaded = match self
            .load_from_current_control(id, raw, self.overlap_writer_reads)
            .await
        {
            Ok(loaded) => loaded,
            Err(err) => {
                if has_live_base {
                    self.invalidate_published_base(id);
                }
                return Err(err);
            }
        };
        if self.published_writer_base_cache
            && loaded.state.resource_retirement.is_none()
            && let Some(base) = Self::build_published_base_from_loaded(&loaded)
        {
            self.insert_published_base(&loaded.id, base).await;
        }
        let closed = loaded.state.resource_retirement.is_some();
        let retirement = loaded.state.resource_retirement.clone();
        if closed {
            // Remote retirement may leave this runtime's caches behind.
            // Never remove an Arc while its commit/claim guard is still active.
            self.invalidate_published_base(id);
            self.clear_idle_closed_runtime(id).await;
        }
        Ok(retirement)
    }

    pub(in super::super) async fn retired_lifecycle_view(
        &self,
        id: &IndexId,
    ) -> Result<LifecycleView> {
        self.read(id, |state| {
            state.retired_lifecycle_view(id, self.clock.now_ms()?)
        })
        .await
    }

    pub(in super::super) async fn retire_closed_wal(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        root_trace::run(RootOperation::Cleanup, async {
            self.update_restoring(id, Some(Restore::Ticket(ticket_id)), |state| {
                state.retire_closed_wal(id, ticket_id, expected_revision)
            })
            .await
        })
        .await
    }

    pub(in super::super) async fn retire_closed_manifests(
        &self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        if self.checkpoint_retention_inspector.is_some() {
            // A serving adapter must use the selected graph. Keep the
            // descriptor-only contract for raw coordinator adapters.
            return self.retire_verified_closed(request).await;
        }
        root_trace::run(RootOperation::Cleanup, async {
            self.update_restoring(
                request.id,
                Some(Restore::Ticket(request.ticket_id)),
                |state| state.retire_closed_manifests(request),
            )
            .await
        })
        .await
    }

    pub(in super::super) async fn retire_verified_closed(
        &self,
        proposal: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        root_trace::run(RootOperation::Cleanup, async {
            for attempt in 0..CONTEND_ATTEMPTS {
                let loaded = self.load(proposal.id).await?;
                let mut state = loaded.state.clone();
                self.restore_ticket(proposal.id, &mut state, proposal.ticket_id)
                    .await?;
                if let Some(receipt) = state.replay_verified_closed(proposal)? {
                    if let Some(receipt) = self.publish(&loaded, state, None, receipt).await? {
                        return Ok(receipt);
                    }
                    if attempt + 1 < CONTEND_ATTEMPTS {
                        root_trace::retry();
                    }
                    continue;
                }
                let inspector = self.closed_inspector.as_deref().ok_or_else(|| {
                    CommitError::Dependency(
                        "closed retirement requires an explicitly configured checkpoint inspector"
                            .into(),
                    )
                })?;
                let ticket = state
                    .retire_verified_closed(proposal, inspector, self.clock.now_ms()?)
                    .await?;
                if let Some(ticket) = self.publish(&loaded, state, None, ticket).await? {
                    return Ok(ticket);
                }
                if attempt + 1 < CONTEND_ATTEMPTS {
                    root_trace::retry();
                }
            }
            Err(CommitError::Capacity("slot control contention".into()))
        })
        .await
    }

    pub(in super::super) async fn reap_expired_readers(&self, id: &IndexId) -> Result<usize> {
        root_trace::run(RootOperation::Cleanup, async {
            self.update(id, |state| {
                state.reap_expired_readers(id, self.clock.now_ms()?)
            })
            .await
        })
        .await
    }

    pub(in super::super) async fn advance_retirement_ticket(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_next: usize,
    ) -> Result<()> {
        let next_object = expected_next
            .checked_add(1)
            .ok_or(CommitError::GenerationConflict)?;
        self.advance_retirement_ticket_to(id, ticket_id, expected_next, next_object)
            .await
    }

    pub(in super::super) async fn advance_retirement_ticket_to(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_next: usize,
        next_object: usize,
    ) -> Result<()> {
        root_trace::run(RootOperation::Cleanup, async {
            // Cleanup acquires tenure after batched physical deletes. Ordering this
            // Root publication against local appends avoids repeatedly invalidating
            // a physical slot's control CAS. Other processes still contend by CAS.
            let _guard = root_trace::wait_for_lock(self.tenure(id), true).await;
            self.update_restoring(id, Some(Restore::Ticket(ticket_id)), |state| {
                state.advance_retirement_ticket_to(id, ticket_id, expected_next, next_object)
            })
            .await
        })
        .await
    }

    pub(in super::super) async fn retire_manifests(
        &self,
        request: RetirementRequest<'_>,
        prioritize_wal: bool,
    ) -> Result<RetirementTicket> {
        root_trace::run(RootOperation::Cleanup, async {
            for attempt in 0..CONTEND_ATTEMPTS {
                let loaded = self.load(request.id).await?;
                let mut state = loaded.state.clone();
                self.restore_ticket(request.id, &mut state, request.ticket_id)
                    .await?;
                let ticket = if prioritize_wal {
                    state.retire_manifests_with_wal_priority(request)?
                } else {
                    state.retire_manifests(request)?
                };
                if state.revision != loaded.state.revision
                    && let Some(inspector) = &self.checkpoint_retention_inspector
                {
                    if matches!(
                        &loaded.selected.cut.body,
                        CutBody::Compacted { checkpoint, .. }
                        | CutBody::BulkSeeded { checkpoint, .. }
                            if request.generations.contains(&checkpoint.generation)
                    ) {
                        return Err(CommitError::GenerationConflict);
                    }
                    let view = loaded
                        .state
                        .lifecycle_view(request.id, self.clock.now_ms()?)?;
                    let objects = inspector
                        .open_retirement_objects(request.id, &view, request.generations)
                        .await?;
                    if objects != request.objects {
                        return Err(CommitError::GenerationConflict);
                    }
                }
                if let Some(ticket) = self.publish(&loaded, state, None, ticket).await? {
                    return Ok(ticket);
                }
                if attempt + 1 < CONTEND_ATTEMPTS {
                    root_trace::retry();
                }
            }
            Err(CommitError::Capacity(crate::SLOT_CONTROL_CONTENTION.into()))
        })
        .await
    }

    pub(in super::super) async fn retirement_ticket(
        &self,
        id: &IndexId,
        ticket_id: &str,
    ) -> Result<RetirementTicket> {
        let mut loaded = self.load(id).await?;
        self.restore_ticket(id, &mut loaded.state, ticket_id)
            .await?;
        loaded.state.retirement_ticket(id, ticket_id)
    }

    /// A regular maintenance visit observes durable ticket selection even when
    /// the deletion lane is asleep on an older ticket. One exact CAS covers the
    /// observed batch. A lost CAS leaves reconciliation to the next visit.
    pub(in super::super) async fn compaction_planning_view(
        &self,
        id: &IndexId,
    ) -> Result<LifecycleView> {
        if !self.prompt_retirement_grace {
            return self.lifecycle_view(id).await;
        }
        let loaded = self.load(id).await?;
        if loaded.state.resource_retirement.is_some() {
            self.clear_idle_closed_runtime(id).await;
        }
        let now = self.clock.now_ms()?;
        let view = loaded.state.lifecycle_view(id, now)?;
        match self.stamp_selected_retirement_grace_outcome(&loaded).await {
            Ok(true) => {}
            Ok(false) | Err(CommitError::GenerationConflict) => {
                // Retry once under the index tenure lock with a freshly loaded Root
                // (re-sampling the clock after reload) without failing maintenance on
                // a transient generation conflict.
                let _guard = root_trace::wait_for_lock(self.tenure(id), true).await;
                let fresh = self.load(id).await?;
                match self.stamp_selected_retirement_grace_inner(&fresh).await {
                    Ok(_) | Err(CommitError::GenerationConflict) => {}
                    Err(error) => return Err(error),
                }
            }
            Err(error) => return Err(error),
        }
        Ok(view)
    }

    #[cfg(test)]
    pub(super) async fn stamp_selected_retirement_grace(&self, loaded: &Loaded) -> Result<()> {
        self.stamp_selected_retirement_grace_outcome(loaded)
            .await
            .map(|_| ())
    }

    async fn stamp_selected_retirement_grace_outcome(&self, loaded: &Loaded) -> Result<bool> {
        let _guard = root_trace::wait_for_lock(self.tenure(&loaded.id), true).await;
        self.stamp_selected_retirement_grace_inner(loaded).await
    }

    async fn stamp_selected_retirement_grace_inner(&self, loaded: &Loaded) -> Result<bool> {
        let unstamped = loaded
            .state
            .tickets
            .values()
            .filter(|stored| {
                !stored.ticket.completed && matches!(stored.not_before_ms, 0 | u64::MAX)
            })
            .count();
        if unstamped == 0 {
            return Ok(true);
        }
        root_trace::run(RootOperation::RetirementGraceBatch, async {
            let mut state = loaded.state.clone();
            // Sample only after loading the selected Root. If a different
            // selector wins, its tickets and deadlines cannot inherit this time.
            state.initialize_retirement_grace(self.clock.now_ms()?)?;
            let result = self.publish(loaded, state, None, ()).await;
            root_trace::grace_batch(
                loaded.selected.control.revision,
                &loaded.id,
                unstamped,
                &result,
            );
            result.map(|selected| selected.is_some())
        })
        .await
    }

    pub(in super::super) async fn initialize_retirement_grace(
        &self,
        id: &IndexId,
        ticket_id: &str,
    ) -> Result<u64> {
        root_trace::run(RootOperation::Cleanup, async {
            let _guard = root_trace::wait_for_lock(self.tenure(id), true).await;
            self.update_restoring(id, Some(Restore::Ticket(ticket_id)), |state| {
                if state.retirement_ticket(id, ticket_id)?.completed {
                    return Ok(0);
                }
                // This Root already selected the retirement. A clock sample taken
                // while staging the retiring Root can precede its CAS by any interval.
                state.initialize_retirement_grace(self.clock.now_ms()?)?;
                state.retirement_grace(id, ticket_id)
            })
            .await
        })
        .await
    }

    pub(in super::super) async fn complete_retirement_ticket(
        &self,
        id: &IndexId,
        ticket_id: &str,
    ) -> Result<()> {
        root_trace::run(RootOperation::Cleanup, async {
            let _guard = root_trace::wait_for_lock(self.tenure(id), true).await;
            self.update_restoring(id, Some(Restore::Ticket(ticket_id)), |state| {
                state.complete_retirement_ticket(id, ticket_id)
            })
            .await
        })
        .await
    }

    pub(in super::super) async fn job(&self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        let mut loaded = self.load(id).await?;
        self.restore_job(id, &mut loaded.state, job_id).await?;
        loaded.state.job(id, job_id)
    }

    pub(in super::super) async fn enqueue_job(
        &self,
        id: &IndexId,
        job_id: &str,
    ) -> Result<JobRecord> {
        self.update_restoring(id, Some(Restore::Job(job_id)), |state| {
            state.enqueue_job(id, job_id)
        })
        .await
    }

    pub(in super::super) async fn enqueue_scheduled_job(
        &self,
        id: &IndexId,
        job_id: &str,
        expected_generation: u64,
    ) -> Result<JobRecord> {
        self.update_restoring(id, Some(Restore::Job(job_id)), |state| {
            state.enqueue_scheduled_job(id, job_id, expected_generation)
        })
        .await
    }

    pub(in super::super) async fn claim_job(
        &self,
        id: &IndexId,
        job_id: &str,
        owner: &str,
        ttl: Duration,
    ) -> Result<ClaimedJob> {
        self.update_restoring(id, Some(Restore::Job(job_id)), |state| {
            state.claim_job(crate::JobClaimArgs {
                id,
                job_id,
                owner,
                ttl,
                now: self.clock.now_ms()?,
                nonce: &uuid::Uuid::new_v4().to_string(),
                ambiguous: false,
            })
        })
        .await
    }

    pub(in super::super) async fn publish_job_manifest(
        &self,
        token: &JobToken,
        manifest: &ManifestRef,
        load_wait: Duration,
    ) -> Result<ManifestRef> {
        root_trace::run(RootOperation::ManifestSelection, async {
            reject_slot_as_manifest(&token.index, manifest)?;
            self.update_with_root_retries(
                &token.index,
                Some(Restore::Job(&token.job_id)),
                false,
                load_wait,
                |state| state.publish_job_manifest(token, manifest, self.clock.now_ms()?),
            )
            .await
        })
        .await
    }

    pub(in super::super) async fn fail_job(
        &self,
        token: &JobToken,
        failure: JobFailure,
    ) -> Result<JobRecord> {
        root_trace::run(RootOperation::CheckpointFailureRecord, async {
            root_trace::checkpoint_failure_claim(token);
            self.update_restoring(&token.index, Some(Restore::Job(&token.job_id)), |state| {
                state.fail_job(token, failure, self.clock.now_ms()?)
            })
            .await
        })
        .await
    }

    pub(in super::super) async fn acquire_pin(
        &self,
        id: &IndexId,
        pin_id: &str,
        kind: PinKind,
        ttl: Duration,
    ) -> Result<SnapshotPin> {
        self.update_pin(id, kind, ReaderPinOperation::Acquire, |state| {
            state.acquire_pin(crate::PinAcquireArgs {
                id,
                pin_id,
                kind,
                ttl,
                now: self.clock.now_ms()?,
                nonce: &uuid::Uuid::new_v4().to_string(),
                ambiguous: false,
            })
        })
        .await
    }

    pub(in super::super) async fn renew_pin(
        &self,
        token: &PinToken,
        ttl: Duration,
    ) -> Result<PinToken> {
        self.update_pin(
            &token.index,
            token.kind,
            ReaderPinOperation::Renew,
            |state| state.renew_pin(token, ttl, self.clock.now_ms()?),
        )
        .await
    }

    pub(in super::super) async fn validate_pin(&self, token: &PinToken) -> Result<()> {
        self.read(&token.index, |state| {
            state.validate_pin(token, self.clock.now_ms()?)
        })
        .await
    }

    pub(in super::super) async fn release_pin(&self, token: &PinToken) -> Result<()> {
        self.update_pin(
            &token.index,
            token.kind,
            ReaderPinOperation::Release,
            |state| state.release_pin(token),
        )
        .await
    }

    pub(in super::super) async fn lifecycle_retirement_inventory(
        &self,
        id: &IndexId,
    ) -> Result<(LifecycleView, crate::RetirementInventory)> {
        self.read(id, |state| {
            let now_ms = self.clock.now_ms()?;
            Ok((
                state.lifecycle_view(id, now_ms)?,
                crate::RetirementInventory::from_state(state, now_ms),
            ))
        })
        .await
    }

    pub(in super::super) async fn lifecycle_view(&self, id: &IndexId) -> Result<LifecycleView> {
        self.read(id, |state| state.lifecycle_view(id, self.clock.now_ms()?))
            .await
    }
}
