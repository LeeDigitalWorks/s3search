//! Collapsed Direct-WAL tail sealing, synchronous/async rollups, and flush helpers.
use super::*;
use tokio::time::Instant;

impl SlotRuntime {
    pub(super) async fn seal_existing_collapsed_tail(&self, mut loaded: Loaded) -> Result<Loaded> {
        Box::pin(async move {
            let id = loaded.id.clone();
            for _ in 0..CONTEND_ATTEMPTS {
                loaded.state.ensure_open()?;
                if self
                    .claims
                    .blobs
                    .observe_slot(&id, loaded.selected.next_slot)
                    .await?
                    .is_none()
                {
                    return Ok(loaded);
                }
                let Some(candidate) = self
                    .seal_new_observations(&loaded, ObservationPurpose::Append, None)
                    .await?
                else {
                    return Ok(loaded);
                };
                let _ = self
                    .publish(
                        &loaded,
                        loaded.state.clone(),
                        Some(&(candidate.cut, candidate.identity.clone())),
                        (),
                    )
                    .await?;
                loaded = self.load(&id).await?;
                if !candidate.continuing {
                    return Ok(loaded);
                }
            }
            Err(CommitError::Capacity(
                "collapsed tail recovery exceeded contend attempts".into(),
            ))
        })
        .await
    }

    pub(super) async fn rollup_collapsed_state(
        &self,
        state: &mut CollapsedWriterState,
    ) -> Result<()> {
        Box::pin(async move {
            if state.unsealed.is_empty() {
                return Ok(());
            }
            let id = state.base_loaded.id.clone();
            let writer = WriterToken {
                owner: state.attempt.owner.clone(),
                epoch: state.attempt.epoch,
            };
            for _ in 0..CONTEND_ATTEMPTS {
                state.base_loaded.state.ensure_open()?;
                if Self::current_attempt(&state.base_loaded)? != state.attempt
                    || state.base_loaded.state.writer.as_ref() != Some(&writer)
                {
                    return Err(CommitError::Fenced);
                }
                let base_frontier = &state.base_loaded.selected.frontier;
                let base_cut = CutBase {
                    identity: state.base_loaded.selected.control.sealed_cut.clone(),
                    frontier: base_frontier.clone(),
                };
                let admission = match &state.base_loaded.selected.cut.body {
                    CutBody::Observed {
                        publisher: previous,
                        admission,
                        ..
                    } if previous == &state.attempt => (**admission).clone(),
                    _ => base_cut.clone(),
                };
                let mut members = control::cut_members(&state.base_loaded.selected.cut)
                    .iter()
                    .filter(|member| {
                        Self::retain_for_observation(member, &state.attempt, base_frontier)
                    })
                    .cloned()
                    .collect::<Vec<_>>();
                let mut expected_slot = state.base_loaded.selected.next_slot;
                let mut next_sequence = base_frontier.next_sequence;
                let mut last_sealed_slot = base_frontier.last_sealed_slot;
                let mut added = 0usize;
                for slot in &state.unsealed {
                    if slot.plan.header.slot <= base_frontier.last_sealed_slot {
                        continue;
                    }
                    if slot.plan.header.slot != expected_slot
                        || slot.plan.token.first_sequence != next_sequence
                    {
                        return Err(CommitError::Corrupt(
                            "unsealed collapsed slots lost contiguous order".into(),
                        ));
                    }
                    last_sealed_slot = slot.plan.header.slot;
                    expected_slot = last_sealed_slot
                        .checked_add(1)
                        .ok_or_else(|| CommitError::Capacity("slot discovery overflow".into()))?;
                    next_sequence =
                        slot.plan
                            .token
                            .last_sequence
                            .checked_add(1)
                            .ok_or_else(|| {
                                CommitError::Capacity("slot logical sequence overflow".into())
                            })?;
                    members.push(CutMember::Data {
                        object: slot.object.clone(),
                        plan: slot.plan.clone(),
                        disposition: DataDisposition::Included,
                    });
                    added += 1;
                }
                if added == 0 {
                    state.unsealed.clear();
                    state.unsealed_bytes = 0;
                    state.last_rollup = Instant::now();
                    return Ok(());
                }
                let frontier = SlotFrontier {
                    cut_id: String::new(),
                    last_sealed_slot,
                    next_sequence,
                    nearest_fence_epoch: state.attempt.epoch,
                    nearest_attempt_id: Some(state.attempt.attempt_id.clone()),
                    compaction_generation: state.base_loaded.selected.cut.compaction_generation,
                };
                let fingerprint = serde_json::to_vec(&(
                    "s3search-observed-cut-v1",
                    &state.attempt,
                    &base_cut,
                    &admission,
                    &frontier,
                    &members,
                ))?;
                let cut_id = identity_uuid(&fingerprint);
                let cut = SealedCut {
                    cut_version: SEALED_CUT_VERSION,
                    index: id.clone(),
                    schema_version: state.base_loaded.state.schema.version,
                    cut_id: cut_id.clone(),
                    compaction_generation: state.base_loaded.selected.cut.compaction_generation,
                    body: CutBody::Observed {
                        publisher: state.attempt.clone(),
                        base: Box::new(base_cut),
                        admission: Box::new(admission),
                        frontier: SlotFrontier { cut_id, ..frontier },
                        members,
                    },
                };
                let encoded = control::encode_cut_extension(
                    &state.base_loaded.selected.control,
                    &state.base_loaded.selected.cut,
                    &cut,
                    &id,
                    &state.base_loaded.state.schema,
                )
                .map_err(crate::slot_claim::codec)?;
                let object = self.publication_object(encoded.key, encoded.body).await?;
                let identity = SlotCutIdentity {
                    cut_id: cut.cut_id.clone(),
                    terminal_slot: encoded.frontier.last_sealed_slot,
                    compaction_generation: cut.compaction_generation,
                    object,
                };
                let next_state = state.base_loaded.state.clone();
                if self
                    .publish(
                        &state.base_loaded,
                        next_state,
                        Some(&(cut, identity.clone())),
                        (),
                    )
                    .await?
                    .is_some()
                {
                    *self.finalized_cut.lock().await = Some((id.clone(), identity));
                    self.reload_collapsed_base(&id, &writer, state).await?;
                    state.unsealed.clear();
                    state.unsealed_bytes = 0;
                    state.last_rollup = Instant::now();
                    return Ok(());
                }
                let reloaded = self.load(&id).await?;
                reloaded.state.ensure_open()?;
                if Self::current_attempt(&reloaded)? != state.attempt
                    || reloaded.state.writer.as_ref() != Some(&writer)
                {
                    return Err(CommitError::Fenced);
                }
                *state.base_loaded = reloaded;
            }
            Err(CommitError::Capacity("collapsed rollup contention".into()))
        })
        .await
    }

    pub(super) async fn flush_collapsed_tail_guarded(
        &self,
        id: &IndexId,
        _guard: &OwnedMutexGuard<()>,
    ) -> Result<()> {
        Box::pin(async move {
            let Some(mut state) = self.collapsed_writers.lock().await.remove(id) else {
                return Ok(());
            };
            if state.unsealed.is_empty() {
                return Ok(());
            }
            match self.rollup_collapsed_state(&mut state).await {
                Ok(()) | Err(CommitError::Fenced) => Ok(()),
                Err(error) => Err(error),
            }
        })
        .await
    }

    pub(super) async fn reload_collapsed_base(
        &self,
        id: &IndexId,
        writer: &WriterToken,
        state: &mut CollapsedWriterState,
    ) -> Result<()> {
        let reloaded = self.load_writer(id).await?;
        reloaded.state.ensure_open()?;
        if Self::current_attempt(&reloaded)? != state.attempt
            || reloaded.state.writer.as_ref() != Some(writer)
        {
            return Err(CommitError::Fenced);
        }
        state.next_slot = state.next_slot.max(reloaded.selected.next_slot);
        state.next_sequence = state
            .next_sequence
            .max(reloaded.selected.frontier.next_sequence);
        *state.base_loaded = reloaded;
        Ok(())
    }

    pub(super) fn spawn_async_collapsed_rollup(
        owner: Arc<Self>,
        id: IndexId,
        expected_attempt: WriterAttempt,
    ) {
        struct AsyncRollupInflightGuard {
            owner: Arc<SlotRuntime>,
            id: IndexId,
        }

        impl Drop for AsyncRollupInflightGuard {
            fn drop(&mut self) {
                self.owner
                    .collapsed_rollup_inflight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&self.id);
            }
        }

        {
            let mut inflight = owner
                .collapsed_rollup_inflight
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !inflight.insert(id.clone()) {
                return;
            }
        }
        let guard = AsyncRollupInflightGuard {
            owner: Arc::clone(&owner),
            id: id.clone(),
        };
        tokio::spawn(async move {
            let _inflight_guard = guard;
            let _tenure_guard = owner.tenure(&id).await;
            let Some(mut state) = owner.collapsed_writers.lock().await.remove(&id) else {
                return;
            };
            if state.attempt != expected_attempt || state.unsealed.is_empty() {
                owner.insert_collapsed_writer(&id, state).await;
                return;
            }
            match owner.rollup_collapsed_state(&mut state).await {
                Ok(()) => {
                    owner.insert_collapsed_writer(&id, state).await;
                }
                Err(CommitError::Fenced | CommitError::Corrupt(_)) => {}
                Err(_) => {
                    // Retain unsealed slots cleanly for the next write or explicit flush.
                    owner.insert_collapsed_writer(&id, state).await;
                }
            }
        });
    }
}
