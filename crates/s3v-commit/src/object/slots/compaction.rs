//! Prepared compaction, sealed-cut rollups, control CAS selection, and owner retry turns.
use super::super::root_trace::Operation as RootOperation;
use super::*;
use crate::COMPACTION_OWNER_DEADLINE;
use s3v_objstore::{Error as StoreError, Versioned};
use std::sync::atomic::AtomicBool;
use tokio::time::Instant;

impl SlotRuntime {
    pub(super) async fn select_prepared_control(
        &self,
        loaded: &Loaded,
        predecessor: &Versioned,
        encoded: Option<Bytes>,
        selection: Selection<'_>,
        verify_floor: Option<u64>,
    ) -> Result<bool> {
        let id = &loaded.id;
        if let Selection::OnOwner {
            owner,
            claim,
            verified_prefix,
            retry_turn,
        } = selection
        {
            root_trace::compaction_window(|w, t| w.final_check_started_us = Some(t));
            let verify_floor = verify_floor.filter(|_| verified_prefix.is_none());
            return owner
                .select_claimed_compaction(
                    loaded,
                    predecessor,
                    encoded,
                    verify_floor,
                    claim,
                    retry_turn,
                )
                .await;
        }
        root_trace::compaction_window(|w, t| w.final_check_started_us = Some(t));
        let _guard = if let Selection::PreparedCompaction { .. } = selection {
            let guard = self.publication_guard(id, "compaction_cas").await;
            // This exact revision includes the claim, safe floor, protected readers,
            // recovery holds and ticket set used to prepare the immutable outputs.
            let current = self.state.read(id, CONTROL).await?;
            if !current
                .as_ref()
                .is_some_and(|v| v.same_revision(predecessor))
            {
                if let Some(raw) = current {
                    root_trace::observed_control(&raw.bytes);
                }
                root_trace::reselect_reason("compaction_predecessor_changed");
                return Ok(false);
            }
            Some(guard)
        } else {
            None
        };
        if let Selection::LockedCompaction {
            expires_at_ms: Some(expiry),
            ..
        }
        | Selection::PreparedCompaction {
            expires_at_ms: Some(expiry),
            ..
        } = selection
            && self.clock.now_ms()? >= expiry
        {
            return Err(CommitError::LeaseExpired);
        }
        let Some(encoded) = encoded else {
            return Ok(true);
        };
        root_trace::compaction_window(|w, t| w.cas_submitted_us = Some(t));
        root_trace::cas_attempt();
        let selected = self
            .state
            .write(id, CONTROL, Some(predecessor), encoded)
            .await?;
        root_trace::compaction_window(|w, t| {
            w.cas_finished_us = Some(t);
            w.selected = Some(selected);
        });
        if !selected {
            root_trace::conflict();
        }
        Ok(selected)
    }

    async fn select_claimed_compaction(
        &self,
        prepared: &Loaded,
        predecessor: &Versioned,
        encoded: Option<Bytes>,
        verify_floor: Option<u64>,
        claim: &crate::state::CompactionClaim,
        retry_turn: Option<&OwnerRetryTurn>,
    ) -> Result<bool> {
        let id = &prepared.id;
        let deadline =
            retry_turn.map_or_else(|| Instant::now() + OWNER_TURN_LIMIT, |turn| turn.deadline);
        // The protected reload captured this provider version under the same
        // owner guard. Its conditional PUT detects independent writers even
        // if they replace the control between this check and submission.
        let check_by_cas = encoded.is_some() && retry_turn.is_some_and(|t| t.predecessor_cas);
        // Before submission, timeout is a definite non-selection. During the CAS
        // it is ambiguous: the provider can still have applied the exact update.
        let check = async {
            let guard = if retry_turn.is_none() {
                Some(self.publication_guard(id, "owner_compaction").await)
            } else {
                None
            };
            if !check_by_cas {
                let current = self.state.read(id, CONTROL).await?;
                if !current
                    .as_ref()
                    .is_some_and(|raw| raw.same_revision(predecessor))
                {
                    if let Some(raw) = current {
                        root_trace::observed_control(&raw.bytes);
                    }
                    root_trace::reselect_reason("owner_compaction_predecessor_changed");
                    return Ok(None);
                }
            }
            let attempt = Self::current_attempt(prepared)?;
            if self.active_attempts.lock().await.get(id) != Some(&attempt)
                || !Self::selected_own_fence(prepared, &attempt)
                || !prepared
                    .state
                    .writer
                    .as_ref()
                    .is_some_and(|w| w.owner == attempt.owner && w.epoch == attempt.epoch)
                || prepared.state.compaction_claim.as_ref() != Some(claim)
            {
                return Err(CommitError::Fenced);
            }
            if self.clock.now_ms()? >= claim.expires_at_ms {
                return Err(CommitError::LeaseExpired);
            }
            if let Some(floor) = verify_floor {
                self.reconcile_selected_requests(
                    prepared,
                    0,
                    floor,
                    self.compaction_receipt_reads,
                    self.compaction_membership_checks(None),
                )
                .await
                .map_err(|error| match error {
                    CommitError::Object(StoreError::Capacity(reason))
                        if reason == "storage pending operation limit" =>
                    {
                        CommitError::Capacity(reason)
                    }
                    other => other,
                })?;
            }
            Ok(Some(guard))
        };
        let Ok(checked) = tokio::time::timeout_at(deadline, check).await else {
            return Err(CommitError::Capacity(COMPACTION_OWNER_DEADLINE.into()));
        };
        let Some(_guard) = checked? else {
            return Ok(false);
        };
        if self.clock.now_ms()? >= claim.expires_at_ms {
            return Err(CommitError::LeaseExpired);
        }
        if Instant::now() >= deadline {
            return Err(CommitError::Capacity(COMPACTION_OWNER_DEADLINE.into()));
        }
        let Some(bytes) = encoded else {
            return Ok(true);
        };
        if let Some(turn) = retry_turn {
            turn.submitted.store(true, Ordering::Relaxed);
        }
        if check_by_cas && root_trace::enabled() {
            root_trace::compaction_retry_predecessor_cas();
        }
        root_trace::compaction_window(|w, t| w.cas_submitted_us = Some(t));
        root_trace::cas_attempt();
        let selected = tokio::time::timeout_at(
            deadline,
            self.state.write(id, CONTROL, Some(predecessor), bytes),
        )
        .await
        .map_err(|_| CommitError::UnknownOutcome)??;
        root_trace::compaction_window(|w, t| {
            w.cas_finished_us = Some(t);
            w.selected = Some(selected);
        });
        if !selected {
            root_trace::conflict();
        }
        Ok(selected)
    }

    pub(super) fn compacted_cut(
        &self,
        loaded: &Loaded,
        state: &IndexState,
    ) -> Result<(SealedCut, String, Bytes)> {
        let manifest = state
            .manifest
            .clone()
            .ok_or_else(|| CommitError::Invalid("slot compaction requires a checkpoint".into()))?;
        crate::validate_manifest(&manifest)?;
        let publisher = Self::current_attempt(loaded)?;
        let anchor = control::cut_members(&loaded.selected.cut)
            .iter()
            .rev()
            .find_map(|member| match member {
                CutMember::Fence { fence, .. } => Some(fence),
                _ => None,
            })
            .ok_or_else(|| CommitError::Corrupt("slot compaction has no fence anchor".into()))?;
        if anchor.header.epoch != loaded.selected.frontier.nearest_fence_epoch
            || Some(&anchor.header.attempt_id)
                != loaded.selected.frontier.nearest_attempt_id.as_ref()
        {
            return Err(CommitError::Corrupt(
                "slot compaction has an invalid nearest fence".into(),
            ));
        }
        let members = control::cut_members(&loaded.selected.cut)
            .iter()
            .filter(|member| match member {
                CutMember::Data {
                    disposition: DataDisposition::Included,
                    plan,
                    ..
                } => plan.token.last_sequence > state.wal_floor,
                CutMember::Data {
                    disposition: DataDisposition::Excluded,
                    ..
                } => false,
                CutMember::Fence { fence, .. } => fence == anchor,
            })
            .cloned()
            .collect::<Vec<_>>();
        let cut_id = identity_uuid(&serde_json::to_vec(&(
            "s3search-compacted-cut-v2",
            &loaded.selected.control.sealed_cut,
            &manifest,
            state.wal_floor,
            &publisher,
            &members,
        ))?);
        let frontier = SlotFrontier {
            cut_id: cut_id.clone(),
            last_sealed_slot: loaded.selected.frontier.last_sealed_slot,
            next_sequence: loaded.selected.frontier.next_sequence,
            nearest_fence_epoch: loaded.selected.frontier.nearest_fence_epoch,
            nearest_attempt_id: loaded.selected.frontier.nearest_attempt_id.clone(),
            compaction_generation: manifest.generation,
        };
        let cut = SealedCut {
            cut_version: SEALED_CUT_VERSION,
            index: loaded.id.clone(),
            schema_version: state.schema.version,
            cut_id,
            compaction_generation: manifest.generation,
            body: CutBody::Compacted {
                publisher,
                base: Box::new(CutBase {
                    identity: loaded.selected.control.sealed_cut.clone(),
                    frontier: loaded.selected.frontier.clone(),
                }),
                checkpoint: manifest,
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

    pub(in super::super) async fn compact_index(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        if self.collapsed_direct_wal {
            let guard = self.tenure(id).await;
            self.flush_collapsed_tail_guarded(id, &guard).await?;
        }
        self.compact_at_revision(id, ticket_id, Some(expected_revision), None, None)
            .await
    }

    pub(in super::super) async fn compact_current(
        &self,
        id: &IndexId,
        ticket_id: &str,
    ) -> Result<RetirementTicket> {
        if self.collapsed_direct_wal {
            let guard = self.tenure(id).await;
            self.flush_collapsed_tail_guarded(id, &guard).await?;
        }
        self.compact_at_revision(id, ticket_id, None, None, None)
            .await
    }

    pub(in super::super) async fn compact_scheduled(
        &self,
        id: &IndexId,
        expected_revision: u64,
        owner: Option<&SlotRuntime>,
    ) -> Result<Option<RetirementTicket>> {
        if self.collapsed_direct_wal {
            let guard = self.tenure(id).await;
            self.flush_collapsed_tail_guarded(id, &guard).await?;
        }
        if let Some(owner) = owner
            && owner.collapsed_direct_wal
        {
            let guard = owner.tenure(id).await;
            owner.flush_collapsed_tail_guarded(id, &guard).await?;
        }
        let acquired = root_trace::run(
            RootOperation::CompactionClaimAcquire,
            self.acquire_compaction_claim(id, expected_revision),
        )
        .await?;
        let Some(claim) = acquired else {
            return Ok(None);
        };
        Box::pin(self.compact_at_revision(id, &claim.ticket_id, None, Some(&claim), owner))
            .await
            .map(Some)
    }

    async fn acquire_compaction_claim(
        &self,
        id: &IndexId,
        expected_revision: u64,
    ) -> Result<Option<crate::state::CompactionClaim>> {
        // The attempt is unique even when two workers start the same job at once.
        let attempt = uuid::Uuid::new_v4().to_string();
        let new_ticket = uuid::Uuid::new_v4().to_string();
        for _ in 0..CONTEND_ATTEMPTS {
            let loaded = self.load(id).await?;
            let mut state = loaded.state.clone();
            state.ensure_open()?;
            if state.revision != expected_revision {
                root_trace::retirement_claim(id, "revision_changed", state.revision);
                return Ok(None);
            }
            let now = self.clock.now_ms()?;
            let generation = state.manifest.as_ref().map(|m| m.generation);
            let prior = loaded.state.compaction_claim.as_ref();
            // A newer selected manifest already fences selection by the old claimant.
            if prior.is_some_and(|c| c.expires_at_ms > now && c.generation >= generation) {
                root_trace::retirement_claim(id, "held", state.revision);
                return Ok(None);
            }
            if loaded
                .recovery
                .as_ref()
                .is_some_and(|r| !r.active.is_empty())
            {
                return Err(CommitError::RecoveryProtected);
            }
            let claim = crate::state::CompactionClaim {
                ticket_id: prior
                    .filter(|c| c.generation == generation)
                    .map_or_else(|| new_ticket.clone(), |c| c.ticket_id.clone()),
                attempt: attempt.clone(),
                generation,
                expires_at_ms: now
                    .checked_add(COMPACTION_CLAIM_MS)
                    .ok_or_else(|| CommitError::Capacity("compaction claim deadline".into()))?,
            };
            state.compaction_claim = Some(claim.clone());
            if self.publish(&loaded, state, None, ()).await?.is_some() {
                root_trace::retirement_claim(id, "acquired", expected_revision);
                if root_trace::enabled()
                    && let Some(previous) = prior.filter(|c| c.expires_at_ms > now)
                {
                    root_trace::compaction_generation_takeover(
                        previous.generation,
                        generation,
                        previous.expires_at_ms - now,
                    );
                }
                return Ok(Some(claim));
            }
            root_trace::retirement_claim(id, "raced", expected_revision);
        }
        Err(CommitError::Capacity(crate::SLOT_CONTROL_CONTENTION.into()))
    }

    async fn revalidate_compaction_base(
        &self,
        id: &IndexId,
        base: Loaded,
        overlap: bool,
    ) -> Result<Loaded> {
        let current = root_trace::compaction_load(
            "control_recheck",
            self.claims.read_current_control(id, overlap),
        )
        .await?;
        if base
            .selected
            .raw
            .as_ref()
            .is_some_and(|old| old.same_revision(&current))
        {
            return Ok(base);
        }
        // Authenticate both projections from the control just read under the guard.
        // Claim, generation, retention and mutable receipt checks follow on that base.
        root_trace::compaction_load(
            "reload",
            self.load_from_current_control(id, current, overlap),
        )
        .await
    }

    /// A same-cut lifecycle successor (for example ticket progress, completion, or
    /// hold archival) leaves cut membership, schema, manifest, WAL floor, pins,
    /// running jobs, and active recovery holds unchanged, so already-verified
    /// receipts remain valid without re-reading historical cuts or requests.
    pub(super) fn same_cut_lifecycle_prefix(previous: &Loaded, current: &Loaded) -> Option<usize> {
        if current.selected.control.revision <= previous.selected.control.revision {
            return None;
        }
        if current.selected.control.sealed_cut != previous.selected.control.sealed_cut
            || current.selected.frontier != previous.selected.frontier
            || current.selected.control.allocation != previous.selected.control.allocation
            || current.selected.cut != previous.selected.cut
            || current.state.schema != previous.state.schema
            || current.state.manifest != previous.state.manifest
            || current.state.wal_floor != previous.state.wal_floor
            || current.state.lifecycle.pins != previous.state.lifecycle.pins
            || current.state.lifecycle.jobs != previous.state.lifecycle.jobs
            || current.state.resource_retirement != previous.state.resource_retirement
            || current.recovery != previous.recovery
        {
            return None;
        }
        Some(control::cut_members(&previous.selected.cut).len())
    }

    // One control revision per data append leaves no room for a lifecycle update.
    // Walk the immutable links backwards, then reproduce the final Root on the
    // verified lifecycle state. Missing or inconsistent evidence never grants reuse.
    pub(super) async fn appended_member_prefix(
        &self,
        previous: &Loaded,
        current: &Loaded,
    ) -> Result<Option<usize>> {
        if let Some(prefix) = Self::same_cut_lifecycle_prefix(previous, current) {
            return Ok(Some(prefix));
        }
        let Some(links @ 1..=5) = current
            .selected
            .control
            .revision
            .checked_sub(previous.selected.control.revision)
        else {
            return Ok(None);
        };
        if links > u64::from(self.compaction_append_links) {
            return Ok(None);
        }
        let before = control::cut_members(&previous.selected.cut);
        let after = control::cut_members(&current.selected.cut);
        if previous.selected.control.allocation != current.selected.control.allocation
            || !after.starts_with(before)
            || after.len() - before.len() != links as usize
            || !after[before.len()..].iter().all(|m| {
                matches!(
                    m,
                    CutMember::Data {
                        disposition: DataDisposition::Included,
                        ..
                    }
                )
            })
        {
            return Ok(None);
        }
        let CutBody::Observed {
            admission,
            publisher,
            ..
        } = &current.selected.cut.body
        else {
            return Ok(None);
        };
        match &previous.selected.cut.body {
            CutBody::Observed {
                admission: prior,
                publisher: writer,
                ..
            } if writer == publisher => {
                if admission != prior {
                    return Ok(None);
                }
            }
            _ if admission.identity != previous.selected.control.sealed_cut
                || admission.frontier != previous.selected.frontier =>
            {
                return Ok(None);
            }
            _ => {}
        }
        let mut cut = &current.selected.cut;
        let mut ancestor;
        let mut bytes = 0;
        for depth in (1..=links as usize).rev() {
            let CutBody::Observed {
                base,
                publisher,
                admission: link_admission,
                ..
            } = &cut.body
            else {
                return Ok(None);
            };
            if link_admission != admission
                || cut.compaction_generation != previous.selected.cut.compaction_generation
                || !matches!(&previous.selected.control.allocation, SlotAllocation::Allocated { writer } if writer == publisher)
                || control::cut_members(cut) != &after[..before.len() + depth]
            {
                return Ok(None);
            }
            if depth == 1 {
                if base.identity != previous.selected.control.sealed_cut
                    || base.frontier != previous.selected.frontier
                {
                    return Ok(None);
                }
            } else {
                let before_bytes = bytes;
                let result = self
                    .read_historical_cut_and_frontier(current, &base.identity, &mut bytes)
                    .await;
                root_trace::compaction_append_link(bytes - before_bytes, result.is_ok());
                let (parent, frontier) = result?;
                if frontier != base.frontier {
                    return Ok(None);
                }
                ancestor = parent;
                cut = &ancestor;
            }
        }
        let mut expected = previous.state.clone();
        self.project_membership(
            &mut expected,
            &current.selected.cut,
            &current.selected.control.sealed_cut,
            &current.selected.frontier,
        )?;
        let mut root = SlotRoot::from_state(&previous.id, expected);
        root.with_recovery(&previous.id, previous.recovery.clone())?;
        if root.retired_objects != previous.state.retired_objects
            || root.tickets != previous.state.tickets
        {
            return Ok(None);
        }
        let body = root.encode_reusing_pages(previous.retirement_pages.clone())?;
        Ok((current.root_bytes.as_deref() == Some(body.as_ref())).then_some(before.len()))
    }

    async fn compact_at_revision(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: Option<u64>,
        claim: Option<&crate::state::CompactionClaim>,
        owner: Option<&SlotRuntime>,
    ) -> Result<RetirementTicket> {
        let mut exhausted = false;
        let mut verification = CompactionVerification {
            proofs: self
                .cross_visit_proofs
                .clone()
                .or_else(|| self.reuse_compaction_membership.then(Arc::default)),
            visit: self.cross_visit_proofs.as_ref().map_or(0, |p| {
                p.next_visit.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
            }),
            admission_refused: false,
        };
        let selected = root_trace::run(RootOperation::CompactionSelection, async {
            let mut guard = None;
            let mut yielded = false;
            let mut verified_base: Option<Box<Loaded>> = None;
            let expires_at_ms = claim.map(|c| c.expires_at_ms);
            for attempt in 0..CONTEND_ATTEMPTS {
                root_trace::compaction_attempt(attempt);
                let retry_turn = if self.compaction_retry_turn
                    && verified_base.is_some()
                    && let Some(owner) = owner
                {
                    let deadline = Instant::now() + OWNER_TURN_LIMIT;
                    let guard = tokio::time::timeout_at(
                        deadline,
                        owner.publication_guard(id, "owner_compaction_retry"),
                    )
                    .await
                    .map_err(|_| CommitError::Capacity(COMPACTION_OWNER_DEADLINE.into()))?;
                    Some(OwnerRetryTurn {
                        _guard: guard,
                        predecessor_cas: self.retry_predecessor_cas,
                        deadline,
                        submitted: AtomicBool::new(false),
                    })
                } else {
                    None
                };
                let work = Box::pin(async {
                    let (selection, loaded) = if let (Some(owner), Some(claim)) = (owner, claim) {
                        let current = if retry_turn.is_some() {
                            let control = self
                                .claims
                                .read_current_control(id, self.overlap_control_reads)
                                .await?;
                            self.load_from_current_control(id, control, true).await?
                        } else {
                            self.load(id).await?
                        };
                        root_trace::compaction_window(|w, t| {
                            w.base_loaded_us = Some(t);
                            w.predecessor_revision = Some(current.selected.control.revision);
                        });
                        let verified_prefix = if let Some(previous) = verified_base.take() {
                            let checked = self.appended_member_prefix(&previous, &current).await?;
                            root_trace::compaction_prefix_check(
                                previous.selected.control.revision,
                                current.selected.control.revision,
                                checked,
                            );
                            let Some(count) = checked else {
                                return Ok(CompactionAttempt::Exhausted);
                            };
                            Some(count)
                        } else {
                            self.preverify_owner_receipts.then_some(0)
                        };
                        (
                            Selection::OnOwner {
                                owner,
                                claim,
                                verified_prefix,
                                retry_turn: retry_turn.as_ref(),
                            },
                            current,
                        )
                    } else if attempt < self.optimistic_compaction_attempts {
                        let loaded =
                            root_trace::compaction_load("optimistic", self.load(id)).await?;
                        let verified_prefix = verified_base.as_deref().and_then(|previous| {
                            Self::same_cut_lifecycle_prefix(previous, &loaded)
                        });
                        (
                            Selection::PreparedCompaction {
                                expires_at_ms,
                                verified_prefix,
                            },
                            loaded,
                        )
                    } else {
                        let preloaded = if guard.is_none() && self.preload_compaction {
                            Some(root_trace::compaction_load("preload", self.load(id)).await?)
                        } else {
                            None
                        };
                        if guard.is_none() {
                            guard = Some(self.publication_guard(id, "locked_compaction").await);
                        }
                        let loaded = match preloaded {
                            Some(base) => self.revalidate_compaction_base(id, base, false).await?,
                            None => root_trace::compaction_load("locked", self.load(id)).await?,
                        };
                        let loaded = if !yielded
                            && self
                                .waiting_appends
                                .as_ref()
                                .is_some_and(|w| w.has_waiter(id))
                        {
                            yielded = true;
                            drop(guard.take());
                            // Queue behind existing waiters once; authenticate the exact Root again
                            // before using any state prepared under the previous guard.
                            guard = Some(self.publication_guard(id, "resumed_compaction").await);
                            self.revalidate_compaction_base(
                                id,
                                loaded,
                                self.overlap_compaction_resume_reads,
                            )
                            .await?
                        } else {
                            loaded
                        };
                        let verified_prefix = verified_base.as_deref().and_then(|previous| {
                            Self::same_cut_lifecycle_prefix(previous, &loaded)
                        });
                        (
                            Selection::LockedCompaction {
                                expires_at_ms,
                                verified_prefix,
                            },
                            loaded,
                        )
                    };
                    root_trace::compaction_window(|w, t| {
                        w.base_loaded_us.get_or_insert(t);
                        w.predecessor_revision = Some(loaded.selected.control.revision);
                    });
                    let mut state = loaded.state.clone();
                    match claim {
                        Some(expected) => {
                            if state.compaction_claim.as_ref() != Some(expected) {
                                return Err(CommitError::Fenced);
                            }
                            if self.clock.now_ms()? >= expected.expires_at_ms {
                                return Err(CommitError::LeaseExpired);
                            }
                            if state.manifest.as_ref().map(|m| m.generation) != expected.generation
                            {
                                return Err(CommitError::GenerationConflict);
                            }
                        }
                        None => {
                            if let Some(active) = &state.compaction_claim
                                && self.clock.now_ms()? < active.expires_at_ms
                            {
                                return Err(CommitError::GenerationConflict);
                            }
                        }
                    }
                    // The ticket and cut become visible in the same CAS that consumes the claim.
                    state.compaction_claim = None;
                    self.restore_ticket(id, &mut state, ticket_id).await?;
                    let revision = expected_revision.unwrap_or(state.revision);
                    if root_trace::enabled()
                        && let Ok(now) = self.clock.now_ms()
                    {
                        root_trace::ticket_inventory(&loaded.state, now);
                    }
                    let ticket = state.compact_index(id, ticket_id, revision)?;
                    if loaded
                        .recovery
                        .as_ref()
                        .is_some_and(|projection| !projection.active.is_empty())
                        && creates_pending_tickets(&loaded.state.tickets, &state.tickets)
                    {
                        return Err(CommitError::RecoveryProtected);
                    }
                    // A newer finalized local slot can only reject speculative work.
                    // The retry reloads the authoritative Root and verifies receipts normally.
                    if self.stale_compaction_hint
                        && matches!(selection, Selection::PreparedCompaction { .. })
                        && attempt + 1 < CONTEND_ATTEMPTS
                        && self.finalized_cut.try_lock().is_ok_and(|hint| {
                            hint.as_ref().is_some_and(|(index, cut)| {
                                index == id
                                    && cut.terminal_slot > loaded.selected.frontier.last_sealed_slot
                            })
                        })
                    {
                        root_trace::reselect_reason("compaction_local_append_advanced");
                        return Ok(CompactionAttempt::Retry);
                    }
                    let already_compacted = matches!(
                        &loaded.selected.cut.body,
                        CutBody::Compacted { checkpoint, wal_floor, .. }
                        | CutBody::BulkSeeded { checkpoint, wal_floor, .. }
                            if Some(checkpoint.clone()) == state.manifest
                                && *wal_floor == state.wal_floor
                    );
                    // An origin has no sealed WAL or fence to compact. Archive terminal
                    // lifecycle records in the Root while keeping the original cut selected.
                    let origin = matches!(loaded.selected.cut.body, CutBody::Origin {});
                    // Appends inherit their selected base's compaction generation. Archiving
                    // terminal jobs at the same floor can keep that exact authenticated cut.
                    let archive_only = claim.is_some()
                        && s3v_objstore::bounded_wal_retirement(id)
                        && matches!(
                            loaded.selected.cut.body,
                            CutBody::Sealed { .. } | CutBody::Observed { .. }
                        )
                        && loaded.state.wal_floor == state.wal_floor
                        && state.manifest.as_ref().is_some_and(|manifest| {
                            manifest.generation > 0
                                && manifest.generation == loaded.selected.cut.compaction_generation
                        });
                    if archive_only {
                        root_trace::retirement_claim(
                            id,
                            "reuse_selected_cut",
                            loaded.state.revision,
                        );
                    }
                    let next = if origin || already_compacted || archive_only {
                        None
                    } else {
                        // A pending allocation may already have written a physical
                        // fence against this cut. Replacing the cut would prevent the
                        // same attempt from resuming against its admission frontier.
                        let allocated = Self::current_attempt(&loaded)?;
                        if !Self::selected_own_fence(&loaded, &allocated) {
                            return Err(CommitError::GenerationConflict);
                        }
                        let (cut, key, body) = self.compacted_cut(&loaded, &state)?;
                        let terminal_slot = loaded.selected.frontier.last_sealed_slot;
                        let identity = SlotCutIdentity {
                            cut_id: cut.cut_id.clone(),
                            terminal_slot,
                            compaction_generation: cut.compaction_generation,
                            object: self.publication_object(key, body).await?,
                        };
                        Some((cut, identity))
                    };
                    if let Some(ticket) = self
                        .publish_with_selection(
                            &loaded,
                            state,
                            next.as_ref(),
                            ticket,
                            selection,
                            Some(&mut verification),
                        )
                        .await?
                    {
                        return Ok(CompactionAttempt::Selected(ticket));
                    }
                    if owner.is_some() {
                        if self.preverify_owner_receipts && attempt == 0 && next.is_some() {
                            verified_base = Some(Box::new(loaded));
                            return Ok(CompactionAttempt::Retry);
                        }
                        return Ok(CompactionAttempt::Exhausted);
                    }
                    verified_base = next.is_some().then(|| Box::new(loaded));
                    Ok(CompactionAttempt::Retry)
                });
                let outcome = match &retry_turn {
                    Some(turn) => {
                        tokio::time::timeout_at(turn.deadline, work)
                            .await
                            .map_err(|_| {
                                if turn.submitted.load(Ordering::Relaxed) {
                                    CommitError::UnknownOutcome
                                } else {
                                    CommitError::Capacity(COMPACTION_OWNER_DEADLINE.into())
                                }
                            })?
                    }
                    None => work.await,
                }?;
                match outcome {
                    CompactionAttempt::Selected(ticket) => return Ok(ticket),
                    CompactionAttempt::Exhausted => break,
                    CompactionAttempt::Retry if attempt + 1 < CONTEND_ATTEMPTS => {
                        root_trace::retry()
                    }
                    CompactionAttempt::Retry => (),
                }
            }
            exhausted = true;
            Err(CommitError::Capacity(crate::SLOT_CONTROL_CONTENTION.into()))
        })
        .await;
        let owner_definite_refusal = owner.is_some()
            && matches!(&selected, Err(CommitError::Capacity(reason)) if matches!(reason.as_str(), COMPACTION_OWNER_DEADLINE | HISTORICAL_MEMBERSHIP_DEADLINE | "storage pending operation limit"));
        let immutable_admission_refused = s3v_objstore::fenced_retirement_release()
            && matches!(&selected, Err(CommitError::Object(StoreError::Capacity(reason)))
                if reason == "storage pending operation limit");
        if (exhausted
            || verification.admission_refused
            || owner_definite_refusal
            || immutable_admission_refused)
            && let Some(claim) = claim
        {
            self.release_unselected_claim(id, claim).await?;
        }
        selected
    }

    async fn release_unselected_claim(
        &self,
        id: &IndexId,
        claim: &crate::state::CompactionClaim,
    ) -> Result<()> {
        root_trace::run(RootOperation::CompactionClaimRelease, async {
            // A definite admission refusal may occur during the first metadata load.
            // Retain the ticket identity and fence each expiry against the exact
            // selected claim. A lost CAS can reflect an append or a different owner.
            let attempts = if s3v_objstore::fenced_retirement_release() {
                4
            } else {
                1
            };
            for attempt in 0..attempts {
                let loaded = self.load(id).await?;
                let mut state = loaded.state.clone();
                if state.compaction_claim.as_ref() != Some(claim) {
                    root_trace::retirement_claim(
                        id,
                        "release_claim_changed",
                        loaded.state.revision,
                    );
                    break;
                }
                let now = self.clock.now_ms()?;
                if now >= claim.expires_at_ms {
                    root_trace::retirement_claim(
                        id,
                        "release_already_expired",
                        loaded.state.revision,
                    );
                    break;
                }
                state
                    .compaction_claim
                    .as_mut()
                    .expect("matched selected claim")
                    .expires_at_ms = now;
                if self.publish(&loaded, state, None, ()).await?.is_some() {
                    root_trace::retirement_claim(id, "release_selected", loaded.state.revision);
                    break;
                }
                root_trace::retirement_claim(
                    id,
                    if attempt + 1 < attempts {
                        "release_retry_conflict"
                    } else {
                        "release_conflicts_exhausted"
                    },
                    loaded.state.revision,
                );
            }
            Ok(())
        })
        .await
    }
}
