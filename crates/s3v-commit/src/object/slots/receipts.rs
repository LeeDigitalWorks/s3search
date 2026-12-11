//! Request coordination records, grouped member locators, receipt reconciliation, and slot observation.
use super::*;
use crate::grouped::{MemberLocator, canonical_http_id};
use futures::{StreamExt, TryStreamExt};
use s3v_objstore::{Error as StoreError, Versioned, provider_timing::PublicationStage};

impl SlotRuntime {
    pub(super) async fn request(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        request_id: &str,
    ) -> Result<Option<(Versioned, RequestRecord)>> {
        let context = layout::request_coordination_context(&self.namespace, id, request_id)?;
        self.request_context(id, schema, context).await
    }

    pub(in super::super) async fn request_context(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        context: layout::ScopedContext,
    ) -> Result<Option<(Versioned, RequestRecord)>> {
        let Some(raw) = self.state.read_context(&context).await? else {
            return Ok(None);
        };
        let record =
            slot::decode_request(&raw.bytes, &self.namespace, id, schema, &context.object_key)
                .map_err(crate::slot_claim::codec)?;
        Ok(Some((raw, record)))
    }

    pub(super) async fn put_request(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        prior: &Versioned,
        record: RequestRecord,
    ) -> Result<Versioned> {
        let request_id = record.request_id.clone();
        let bytes = slot::encode_request(&record, id, schema).map_err(crate::slot_claim::codec)?;
        if self.use_committing_version
            && prior.bytes != bytes
            && matches!(record.decision, RequestDecision::Committing { .. })
        {
            let retry = self.retry_committing_cpu.then(|| bytes.clone());
            let write = |body| {
                self.state
                    .write_request_version(id, &request_id, Some(prior), body)
            };
            let selected = match (write(bytes).await, retry) {
                (Err(StoreError::Capacity(reason)), Some(body))
                    if reason == "encryption CPU tasks" =>
                {
                    // This typed refusal from write_request_version precedes the provider PUT.
                    // A missing or ambiguous response has its own reconciliation path.
                    root_trace::phase(PublicationStage::CommittingEncryptionRetry, async {
                        tokio::task::yield_now().await;
                        write(body).await.map_err(CommitError::from)
                    })
                    .await?
                }
                (result, _) => result?,
            };
            return selected.ok_or(CommitError::GenerationConflict);
        }
        if prior.bytes != bytes
            && !self
                .state
                .write_request(id, &request_id, Some(prior), bytes)
                .await?
        {
            return Err(CommitError::GenerationConflict);
        }
        match self.request(id, schema, &request_id).await? {
            Some((raw, observed)) if observed == record => Ok(raw),
            // Another process may advance this same request after our CAS.
            // Reopen the authoritative state before deciding its outcome.
            Some((_, observed)) if observed.batch_digest == record.batch_digest => {
                Err(CommitError::GenerationConflict)
            }
            _ => Err(CommitError::Corrupt(
                "request record disappeared or changed identity".into(),
            )),
        }
    }

    /// The selected cut has already authenticated this exact terminal receipt.
    /// A confirmed write needs no new version for a later transition.
    pub(super) async fn persist_receipt(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        prior: &Versioned,
        receipt: RequestRecord,
    ) -> Result<()> {
        root_trace::phase(PublicationStage::TerminalReceipt, async move {
            let request_id = &receipt.request_id;
            let bytes =
                slot::encode_request(&receipt, id, schema).map_err(crate::slot_claim::codec)?;
            let mut retry_version = None;
            for retry in [true, false] {
                let error = match self
                    .state
                    .write_request(
                        id,
                        request_id,
                        Some(retry_version.as_ref().unwrap_or(prior)),
                        bytes.clone(),
                    )
                    .await
                {
                    Ok(true) => return Ok(()),
                    Ok(false) => CommitError::GenerationConflict,
                    Err(error) => error.into(),
                };
                if !Self::retryable_append_failure(&error)
                    && !matches!(error, CommitError::Object(StoreError::UnknownOutcome))
                {
                    return Err(error);
                }
                match self.request(id, schema, request_id).await? {
                    Some((_, observed)) if observed == receipt => return Ok(()),
                    Some((observed, _)) if retry && observed.bytes == prior.bytes => {
                        retry_version = Some(observed)
                    }
                    _ => return Err(error),
                }
            }
            unreachable!("the second receipt attempt returns its outcome")
        })
        .await
    }

    pub(super) fn compaction_membership_checks<'a>(
        &'a self,
        verification: Option<&'a CompactionVerification>,
    ) -> MembershipChecks<'a> {
        MembershipChecks {
            store_wait: self.compaction_membership_wait,
            historical_reads: self.historical_membership_reads.as_ref(),
            proofs: verification.and_then(|v| v.proofs.as_deref()),
            visit: verification.map_or(0, |v| v.visit),
        }
    }

    pub(super) async fn reconcile_selected_requests(
        &self,
        loaded: &Loaded,
        first: usize,
        next_wal_floor: u64,
        reads: usize,
        checks: MembershipChecks<'_>,
    ) -> Result<()> {
        root_trace::compaction_window(|w, t| w.verification_started_us = Some(t));
        root_trace::compaction_floors(loaded.state.wal_floor, next_wal_floor);
        let members = control::cut_members(&loaded.selected.cut);
        if first > members.len() {
            return Err(CommitError::Corrupt(
                "verified prefix exceeds selected membership".into(),
            ));
        }
        futures::stream::iter(first..members.len())
            .map(|index| {
                self.reconcile_selected_member(loaded, &members[index], next_wal_floor, checks)
            })
            .buffered(reads)
            .try_collect::<Vec<()>>()
            .await?;
        root_trace::compaction_window(|w, t| w.verification_ended_us = Some(t));
        Ok(())
    }

    async fn reconcile_selected_member(
        &self,
        loaded: &Loaded,
        member: &CutMember,
        next_wal_floor: u64,
        checks: MembershipChecks<'_>,
    ) -> Result<()> {
        let CutMember::Data {
            plan,
            object,
            disposition: DataDisposition::Included,
        } = member
        else {
            return Ok(());
        };
        let Some((prior, record)) = root_trace::compaction_receipt_read(
            &plan.request_id,
            self.request(&loaded.id, &loaded.state.schema, &plan.request_id),
        )
        .await
        .inspect_err(|e| root_trace::verification_error("receipt_read", e))?
        else {
            if self.collapsed_direct_wal {
                // Direct-WAL collapsed slots omit per-request coordination records.
                return Ok(());
            }
            return Err(CommitError::Corrupt(
                "selected request record is missing".into(),
            ));
        };
        match &record.decision {
            RequestDecision::Committed {
                plan: recorded,
                slot,
                sealed_cut,
            } if recorded == plan && slot == object => {
                // Once the next cut prunes this member, its historical
                // receipt must independently prove the exact mutation.
                if plan.token.last_sequence <= next_wal_floor
                    && sealed_cut != &loaded.selected.control.sealed_cut
                {
                    if let Some(prior_visit) = checks.proofs.and_then(|p| {
                        p.verified_visit(&loaded.state.schema, plan, slot, sealed_cut)
                    }) {
                        root_trace::compaction_proof_hit(prior_visit != checks.visit);
                        return Ok(());
                    }
                    checks
                        .verify(self, loaded, plan, slot, sealed_cut)
                        .await
                        .inspect_err(|e| {
                            root_trace::verification_error("historical_membership", e)
                        })?;
                    if let Some(proofs) = checks.proofs {
                        proofs.verified(checks.visit, &loaded.state.schema, plan, slot, sealed_cut);
                    }
                }
            }
            RequestDecision::Committing { .. } => {
                self.promote_selected_receipt(
                    loaded,
                    &prior,
                    &record,
                    plan,
                    object,
                    checks.historical_reads.is_some().then_some(checks),
                )
                .await
                .inspect_err(|e| root_trace::verification_error("receipt_promotion", e))?;
            }
            _ => {
                return Err(CommitError::Corrupt(
                    "request record differs from selected membership".into(),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn contains_plan(cut: &SealedCut, plan: &SlotPlan, object: &ObjectRef) -> bool {
        Self::sealed_slot(cut, plan) == Some(object)
    }

    pub(in super::super) fn sealed_slot<'a>(
        cut: &'a SealedCut,
        plan: &SlotPlan,
    ) -> Option<&'a ObjectRef> {
        control::cut_members(cut)
            .iter()
            .find_map(|member| match member {
                CutMember::Data {
                    object,
                    plan: actual,
                    disposition: DataDisposition::Included,
                } if actual == plan => Some(object),
                _ => None,
            })
    }

    pub(super) async fn receipt(
        &self,
        loaded: &Loaded,
        plan: &SlotPlan,
        object: &ObjectRef,
        identity: &SlotCutIdentity,
    ) -> Result<CommitToken> {
        if plan.token.last_sequence > loaded.state.cursor
            || identity.compaction_generation
                > loaded.selected.control.sealed_cut.compaction_generation
        {
            return Err(CommitError::Corrupt(
                "request receipt references future membership".into(),
            ));
        }
        if let Some(sealed) = Self::sealed_slot(&loaded.selected.cut, plan) {
            if sealed != object {
                return Err(CommitError::Corrupt(
                    "request receipt object differs from sealed membership".into(),
                ));
            }
        } else {
            let body = self.blobs.get(&identity.object).await?;
            let (cut, frontier) = control::decode_cut_with_frontier(
                &body,
                &loaded.id,
                &loaded.state.schema,
                &identity.object.key,
            )
            .map_err(crate::slot_claim::codec)?;
            if identity.cut_id != cut.cut_id
                || identity.terminal_slot != frontier.last_sealed_slot
                || identity.compaction_generation != cut.compaction_generation
                || !Self::contains_plan(&cut, plan, object)
            {
                return Err(CommitError::Corrupt(
                    "request receipt is absent from its sealed cut".into(),
                ));
            }
        }
        Ok(plan.token.clone())
    }

    /// Verify a receipt against a cut body that the selected Root loader or
    /// evidence_cut has already authenticated. No object read is repeated here.
    pub(in super::super) fn verify_receipt_cut(
        &self,
        loaded: &Loaded,
        plan: &SlotPlan,
        object: &ObjectRef,
        identity: &SlotCutIdentity,
        cut: &SealedCut,
    ) -> Result<()> {
        let frontier = control::validate_cut(cut, &loaded.id, &loaded.state.schema)
            .map_err(crate::slot_claim::codec)?;
        if plan.token.last_sequence > loaded.state.cursor
            || identity.compaction_generation
                > loaded.selected.control.sealed_cut.compaction_generation
            || identity.cut_id != cut.cut_id
            || identity.terminal_slot != frontier.last_sealed_slot
            || identity.compaction_generation != cut.compaction_generation
            || !Self::contains_plan(cut, plan, object)
        {
            return Err(CommitError::Corrupt(
                "request receipt is absent from its sealed cut".into(),
            ));
        }
        Ok(())
    }

    pub(super) async fn selected_receipt(
        &self,
        loaded: &Loaded,
        prior: &Versioned,
        record: &RequestRecord,
        persist: bool,
    ) -> Result<Option<CommitToken>> {
        let selected = control::cut_members(&loaded.selected.cut)
            .iter()
            .find_map(|member| match member {
                CutMember::Data {
                    plan,
                    object,
                    disposition: DataDisposition::Included,
                } if plan.request_id == record.request_id => Some((plan, object)),
                _ => None,
            });
        match (&record.decision, selected) {
            (RequestDecision::Committing { .. }, Some((plan, object))) => {
                if persist {
                    self.promote_selected_receipt(loaded, prior, record, plan, object, None)
                        .await
                        .map(Some)
                } else {
                    self.verify_selected_receipt(loaded, record, plan, object, None)
                        .await?;
                    Ok(Some(plan.token.clone()))
                }
            }
            (RequestDecision::Planned { .. }, Some(_)) => Err(CommitError::Corrupt(
                "selected request is still planned".into(),
            )),
            (RequestDecision::Committing { sealed_cut, .. }, None)
                if sealed_cut == &loaded.selected.control.sealed_cut =>
            {
                Err(CommitError::Corrupt(
                    "committing request is missing from its selected cut".into(),
                ))
            }
            _ => Ok(None),
        }
    }

    pub(super) async fn verify_candidate_membership(
        &self,
        loaded: &Loaded,
        plan: &SlotPlan,
        object: &ObjectRef,
        identity: &SlotCutIdentity,
    ) -> Result<()> {
        let historical;
        let cut = if identity == &loaded.selected.control.sealed_cut {
            &loaded.selected.cut
        } else {
            historical = self.read_historical_cut(loaded, identity, &mut 0).await?;
            &historical
        };
        if !Self::contains_plan(cut, plan, object) {
            return Err(CommitError::Corrupt(
                "committing request differs from its candidate cut".into(),
            ));
        }
        Ok(())
    }

    async fn verify_selected_receipt(
        &self,
        loaded: &Loaded,
        record: &RequestRecord,
        selected_plan: &SlotPlan,
        selected_object: &ObjectRef,
        checks: Option<MembershipChecks<'_>>,
    ) -> Result<()> {
        let RequestDecision::Committing {
            plan,
            slot,
            sealed_cut,
        } = &record.decision
        else {
            return Err(CommitError::Corrupt(
                "selected request is not committing".into(),
            ));
        };
        if plan != selected_plan || slot != selected_object {
            return Err(CommitError::Corrupt(
                "committing request differs from selected membership".into(),
            ));
        }
        let selected = &loaded.selected.control.sealed_cut;
        if sealed_cut != selected {
            if let Some(checks) = checks {
                checks.verify(self, loaded, plan, slot, sealed_cut).await?;
            } else {
                self.verify_candidate_membership(loaded, plan, slot, sealed_cut)
                    .await?;
            }
        }
        Ok(())
    }

    async fn promote_selected_receipt(
        &self,
        loaded: &Loaded,
        prior: &Versioned,
        record: &RequestRecord,
        plan: &SlotPlan,
        object: &ObjectRef,
        checks: Option<MembershipChecks<'_>>,
    ) -> Result<CommitToken> {
        self.verify_selected_receipt(loaded, record, plan, object, checks)
            .await?;
        let promoted = RequestRecord {
            decision: RequestDecision::Committed {
                plan: plan.clone(),
                slot: object.clone(),
                sealed_cut: loaded.selected.control.sealed_cut.clone(),
            },
            ..record.clone()
        };
        self.persist_receipt(&loaded.id, &loaded.state.schema, prior, promoted)
            .await
            .map_err(Self::unresolved_append)?;
        Ok(plan.token.clone())
    }

    pub(super) async fn reconcile_request_receipt(
        &self,
        loaded: &Loaded,
        request_id: &str,
        digest: Option<&str>,
    ) -> Result<Option<CommitToken>> {
        let Some((prior, record)) = self
            .request(&loaded.id, &loaded.state.schema, request_id)
            .await?
        else {
            return Ok(None);
        };
        if digest.is_some_and(|digest| record.batch_digest != digest) {
            return Err(CommitError::IdempotencyConflict);
        }
        let refreshed;
        let loaded = if matches!(record.decision, RequestDecision::Committed { .. })
            && record.plan().token.last_sequence > loaded.state.cursor
        {
            // The durable receipt can have advanced after the reader loaded
            // its Root. Reload once, then authenticate the exact same receipt
            // against that Root instead of treating staleness as corruption.
            refreshed = self.load(&loaded.id).await?;
            refreshed.state.ensure_open()?;
            &refreshed
        } else {
            loaded
        };
        self.reconcile_record(loaded, &prior, &record, digest.is_some())
            .await
    }

    async fn reconcile_record(
        &self,
        loaded: &Loaded,
        prior: &Versioned,
        record: &RequestRecord,
        persist: bool,
    ) -> Result<Option<CommitToken>> {
        if let RequestDecision::Committed {
            plan,
            slot,
            sealed_cut,
        } = &record.decision
        {
            return self
                .receipt(loaded, plan, slot, sealed_cut)
                .await
                .map(Some)
                .map_err(Self::unresolved_append);
        }
        self.selected_receipt(loaded, prior, record, persist).await
    }

    pub(super) async fn member_locator(
        &self,
        id: &IndexId,
        request_id: &str,
    ) -> Result<Option<(Versioned, MemberLocator)>> {
        let context = layout::request_member_context(&self.namespace, id, request_id)?;
        let Some(raw) = self.state.read_context(&context).await? else {
            return Ok(None);
        };
        let locator: MemberLocator = serde_json::from_slice(&raw.bytes)
            .map_err(|_| CommitError::Corrupt("group member locator encoding".into()))?;
        locator.validate(id, request_id)?;
        Ok(Some((raw, locator)))
    }

    async fn locator_group_record(
        &self,
        loaded: &Loaded,
        locator: &MemberLocator,
    ) -> Result<(Versioned, RequestRecord)> {
        let Some((raw, record)) = self
            .request(&loaded.id, &loaded.state.schema, &locator.group_id)
            .await?
        else {
            return Err(CommitError::Corrupt(
                "group member locator has no physical request".into(),
            ));
        };
        if record.batch_digest != locator.group_digest {
            return Err(CommitError::Corrupt(
                "group member locator differs from its physical request".into(),
            ));
        }
        Ok((raw, record))
    }

    pub(super) async fn reconcile_member_receipt(
        &self,
        loaded: &Loaded,
        request_id: &str,
        digest: Option<&str>,
    ) -> Result<Option<CommitToken>> {
        if !canonical_http_id(request_id) {
            return Ok(None);
        }
        let Some((_, locator)) = self.member_locator(&loaded.id, request_id).await? else {
            return Ok(None);
        };
        if digest.is_some_and(|digest| digest != locator.batch_digest) {
            return Err(CommitError::IdempotencyConflict);
        }
        let (raw, record) = self.locator_group_record(loaded, &locator).await?;
        let refreshed;
        let loaded = if matches!(record.decision, RequestDecision::Committed { .. })
            && record.plan().token.last_sequence > loaded.state.cursor
        {
            refreshed = self.load(&loaded.id).await?;
            refreshed.state.ensure_open()?;
            &refreshed
        } else {
            loaded
        };
        self.reconcile_record(loaded, &raw, &record, digest.is_some())
            .await?
            .map(|token| locator.token(&token))
            .transpose()
    }

    pub(in super::super) async fn lookup_before_append(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        s3v_format::layout::validate_write_id(request_id)?;
        let context = layout::request_coordination_context(&self.namespace, id, request_id)?;
        let standalone = self.state.read_context(&context);
        let is_http = canonical_http_id(request_id);
        let absent = if is_http
            && self.overlap_receipt_precheck
            && self.state.shared_operation_budget().available_permits() >= 2
        {
            let mut standalone = std::pin::pin!(standalone);
            let mut member = std::pin::pin!(self.member_locator(id, request_id));
            // The standalone decision has precedence. Drop the speculative lookup on
            // a hit or error before reconciliation needs the shared permits again.
            let (record, speculative) = tokio::select! {
                biased;
                record = &mut standalone => (record?, None),
                locator = &mut member => (standalone.await?, Some(locator)),
            };
            if record.is_some() {
                false
            } else {
                let locator = match speculative {
                    Some(Err(CommitError::Object(StoreError::Capacity(reason))))
                        if reason == "object coordination operations" =>
                    {
                        self.member_locator(id, request_id).await?
                    }
                    Some(result) => result?,
                    None => member.await?,
                };
                locator.is_none()
            }
        } else {
            standalone.await?.is_none()
                && (!is_http || self.member_locator(id, request_id).await?.is_none())
        };
        if absent {
            // A later publisher may still select this ID. The guarded append
            // rereads both the request and grouped-member identities.
            return Ok(None);
        }
        self.lookup_request(id, request_id, digest).await
    }

    pub(in super::super) async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.lookup_request_receipt(id, request_id, Some(digest))
            .await
    }

    pub(in super::super) async fn lookup_request_receipt(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: Option<&str>,
    ) -> Result<Option<CommitToken>> {
        s3v_format::layout::validate_write_id(request_id)?;
        let loaded = self.load(id).await?;
        loaded.state.ensure_open()?;
        if let Some(token) = self
            .reconcile_request_receipt(&loaded, request_id, digest)
            .await?
        {
            return Ok(Some(token));
        }
        self.reconcile_member_receipt(&loaded, request_id, digest)
            .await
    }

    fn append_observation(
        cursor: &mut DiscoveryCursor,
        object: ObjectRef,
        record: ObservedRecord,
    ) -> Result<bool> {
        let header = match &record {
            ObservedRecord::Fence(fence) => &fence.header,
            ObservedRecord::Data(plan) => &plan.header,
        };
        if header.epoch > cursor.publisher.epoch {
            return Err(CommitError::Fenced);
        }
        if header.epoch == cursor.publisher.epoch && !same_writer(header, &cursor.publisher) {
            return Err(CommitError::Corrupt(
                "unexpected same-epoch observation".into(),
            ));
        }
        match record {
            ObservedRecord::Fence(fence) if same_writer(&fence.header, &cursor.publisher) => {
                if cursor.own_fence || fence.predecessor_frontier != cursor.admission.frontier {
                    return Err(CommitError::Corrupt(
                        "duplicate or stale publisher fence".into(),
                    ));
                }
                if cursor.members.len() >= MAX_CUT_MEMBERS {
                    let anchor = cursor
                        .members
                        .iter()
                        .position(|member| {
                            matches!(
                                member,
                                CutMember::Fence { fence, .. }
                                    if fence.header.epoch
                                        == cursor.base.frontier.nearest_fence_epoch
                                        && Some(&fence.header.attempt_id)
                                            == cursor.base.frontier.nearest_attempt_id.as_ref()
                                        && !same_writer(&fence.header, &cursor.publisher)
                            )
                        })
                        .ok_or_else(|| CommitError::Capacity(CUT_MEMBER_CAPACITY.into()))?;
                    // The certified incoming fence replaces the intermediate
                    // anchor without evicting any Included WAL.
                    cursor.members.remove(anchor);
                }
                cursor.members.push(CutMember::Fence { object, fence });
                cursor.own_fence = true;
                cursor.incoming = true;
                return Ok(true);
            }
            ObservedRecord::Fence(fence) => {
                // An explicit empty origin needs one authenticated initializer
                // fence as a provisional anchor. It does not activate a writer.
                if cursor.base.frontier.nearest_fence_epoch == 0
                    && cursor.base.frontier.nearest_attempt_id.is_none()
                    && cursor.base.frontier.next_sequence == 1
                    && cursor.admission.frontier.last_sealed_slot == 0
                    && cursor.admission.frontier.next_sequence == 1
                    && fence.header.epoch > 0
                    && fence.predecessor_frontier == cursor.admission.frontier
                    && !cursor
                        .members
                        .iter()
                        .any(|member| matches!(member, CutMember::Fence { .. }))
                {
                    cursor.members.push(CutMember::Fence { object, fence });
                }
                // Every other older fence is unselected under this allocation.
            }
            ObservedRecord::Data(plan) => {
                let qualified = same_writer(&plan.header, &cursor.publisher);
                if qualified {
                    if !cursor.own_fence || cursor.purpose == ObservationPurpose::Claim {
                        return Err(CommitError::Corrupt(
                            "publisher data precedes its qualifying fence or active tenure".into(),
                        ));
                    }
                    if plan.token.first_sequence != cursor.next_sequence {
                        return Err(CommitError::Corrupt(
                            "requested slot has a non-dense logical token".into(),
                        ));
                    }
                    if cursor.members.len() >= MAX_CUT_MEMBERS {
                        return Err(CommitError::Capacity(CUT_MEMBER_CAPACITY.into()));
                    }
                    cursor.next_sequence =
                        plan.token.last_sequence.checked_add(1).ok_or_else(|| {
                            CommitError::Capacity("slot logical sequence overflow".into())
                        })?;
                    cursor.members.push(CutMember::Data {
                        object,
                        plan,
                        disposition: DataDisposition::Included,
                    });
                }
                // Data from a reconciled older epoch is unselected evidence,
                // not a committed empty tail or an acknowledged request.
            }
        }
        Ok(false)
    }

    pub(super) fn retain_for_observation(
        member: &CutMember,
        publisher: &WriterAttempt,
        frontier: &SlotFrontier,
    ) -> bool {
        match member {
            CutMember::Data {
                disposition: DataDisposition::Included,
                ..
            } => true,
            CutMember::Data { .. } => false,
            CutMember::Fence { fence, .. } => {
                same_writer(&fence.header, publisher)
                    || (fence.header.epoch == frontier.nearest_fence_epoch
                        && Some(&fence.header.attempt_id) == frontier.nearest_attempt_id.as_ref())
            }
        }
    }

    pub(super) async fn seal_new_observations(
        &self,
        loaded: &Loaded,
        purpose: ObservationPurpose,
        verified: Option<&VerifiedDataSlot<'_>>,
    ) -> Result<Option<ObservationCandidate>> {
        loaded.observe_stage_depth();
        let id = &loaded.id;
        let publisher = Self::current_attempt(loaded)?;
        let base = CutBase {
            identity: loaded.selected.control.sealed_cut.clone(),
            frontier: loaded.selected.frontier.clone(),
        };
        let admission = match &loaded.selected.cut.body {
            CutBody::Observed {
                publisher: previous,
                admission,
                ..
            } if previous == &publisher => (**admission).clone(),
            _ => base.clone(),
        };
        let (mut cursor, resumed_cursor) = {
            let mut cached = self.discoveries.lock().await;
            match cached.remove(id) {
                Some(cursor)
                    if cursor.control_bytes.as_ref() == loaded.selected.bytes()?.as_ref()
                        && cursor.publisher == publisher
                        && cursor.base == base
                        && cursor.admission == admission
                        && cursor.purpose == purpose =>
                {
                    (cursor, true)
                }
                _ => {
                    let members = control::cut_members(&loaded.selected.cut)
                        .iter()
                        .filter(|member| {
                            Self::retain_for_observation(
                                member,
                                &publisher,
                                &loaded.selected.frontier,
                            )
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    let own_fence = members.iter().any(|member| {
                        matches!(member, CutMember::Fence { fence, .. }
                            if same_writer(&fence.header, &publisher))
                    });
                    (
                        DiscoveryCursor {
                            control_bytes: loaded.selected.bytes()?.clone(),
                            publisher: publisher.clone(),
                            base,
                            admission,
                            compaction_generation: loaded.selected.cut.compaction_generation,
                            purpose,
                            members,
                            next_slot: loaded.selected.next_slot,
                            next_sequence: loaded.selected.frontier.next_sequence,
                            own_fence,
                            incoming: false,
                        },
                        false,
                    )
                }
            }
        };
        let result = async {
            let mut observations = 0;
            while observations < DISCOVERY_PAGE_SLOTS {
                let ordinal = cursor.next_slot;
                let matched_verified =
                    verified.is_some_and(|slot| slot.plan.header.slot == ordinal);
                let (object, record) = if let Some(slot) =
                    verified.filter(|slot| slot.plan.header.slot == ordinal)
                {
                    (slot.object.clone(), ObservedRecord::Data(slot.plan.clone()))
                } else {
                    match self.claims.blobs.observe_slot(id, ordinal).await? {
                        Some((object, body)) => {
                            let key = layout::slot_key(id, ordinal)?;
                            let record = slot::decode_slot(&body, id, &loaded.state.schema, &key)
                                .map_err(crate::slot_claim::codec)?;
                            (object, record.into())
                        }
                        None if cursor.own_fence => break,
                        None => {
                            let observed = self
                                .claims
                                .observe_fence(
                                    id,
                                    &loaded.state.schema,
                                    &cursor.admission.frontier,
                                    &publisher,
                                    ordinal,
                                    &loaded.selected,
                                )
                                .await?;
                            (observed.object, observed.record.into())
                        }
                    }
                };
                let incoming = Self::append_observation(&mut cursor, object, record)?;
                cursor.next_slot = ordinal
                    .checked_add(1)
                    .ok_or_else(|| CommitError::Capacity("slot discovery overflow".into()))?;
                observations += 1;
                if incoming {
                    break;
                }
                if matched_verified
                    && !resumed_cursor
                    && matches!(purpose, ObservationPurpose::Append)
                    && cursor.own_fence
                    && observations == 1
                {
                    break;
                }
            }
            Ok(observations == DISCOVERY_PAGE_SLOTS)
        }
        .await;
        let continuing = match result {
            Ok(continuing) => continuing,
            Err(error) => {
                self.discoveries.lock().await.insert(id.clone(), cursor);
                return Err(error);
            }
        };
        self.discoveries.lock().await.remove(id);
        let endpoint = cursor
            .next_slot
            .checked_sub(1)
            .ok_or_else(|| CommitError::Corrupt("empty observation cursor".into()))?;
        let pruned = cursor.members.len() < control::cut_members(&loaded.selected.cut).len();
        if endpoint == cursor.base.frontier.last_sealed_slot
            && !pruned
            && !cursor.incoming
            && cursor.next_sequence == cursor.base.frontier.next_sequence
        {
            return Ok(None);
        }
        let (nearest_epoch, nearest_attempt) = if cursor.own_fence {
            (
                cursor.publisher.epoch,
                Some(cursor.publisher.attempt_id.clone()),
            )
        } else {
            cursor
                .members
                .iter()
                .rev()
                .find_map(|member| match member {
                    CutMember::Fence { fence, .. } => {
                        Some((fence.header.epoch, Some(fence.header.attempt_id.clone())))
                    }
                    _ => None,
                })
                .ok_or_else(|| {
                    CommitError::Corrupt("neutral observation page has no fence anchor".into())
                })?
        };
        let frontier = SlotFrontier {
            cut_id: String::new(),
            last_sealed_slot: endpoint,
            next_sequence: cursor.next_sequence,
            nearest_fence_epoch: nearest_epoch,
            nearest_attempt_id: nearest_attempt,
            compaction_generation: cursor.compaction_generation,
        };
        // A retry may construct the same frontier under a new allocation.
        // Its immutable body also carries the new publisher, so provenance
        // must change the object identity, not collide with the old body.
        let fingerprint = serde_json::to_vec(&(
            "s3search-observed-cut-v1",
            &publisher,
            &cursor.base,
            &cursor.admission,
            &frontier,
            &cursor.members,
        ))?;
        let cut_id = identity_uuid(&fingerprint);
        let selects_incoming = cursor.incoming;
        let cut = SealedCut {
            cut_version: SEALED_CUT_VERSION,
            index: id.clone(),
            schema_version: loaded.state.schema.version,
            cut_id: cut_id.clone(),
            compaction_generation: cursor.compaction_generation,
            body: CutBody::Observed {
                publisher,
                base: Box::new(cursor.base),
                admission: Box::new(cursor.admission),
                frontier: SlotFrontier { cut_id, ..frontier },
                members: cursor.members,
            },
        };
        let encoded = control::encode_cut_extension(
            &loaded.selected.control,
            &loaded.selected.cut,
            &cut,
            id,
            &loaded.state.schema,
        )
        .map_err(crate::slot_claim::codec)?;
        let object = self.publication_object(encoded.key, encoded.body).await?;
        let identity = SlotCutIdentity {
            cut_id: cut.cut_id.clone(),
            terminal_slot: encoded.frontier.last_sealed_slot,
            compaction_generation: cut.compaction_generation,
            object,
        };
        Ok(Some(ObservationCandidate {
            cut,
            identity,
            selects_incoming_fence: selects_incoming,
            continuing,
        }))
    }

    fn abandoned(loaded: &Loaded, plan: &SlotPlan) -> bool {
        // Sparse compaction may discard the Excluded evidence. Progress past
        // that slot under a later selected fence still proves the old attempt
        // cannot publish its plan; absence from current membership prevents a
        // sealed and committed plan from being replanned through this branch.
        if Self::sealed_slot(&loaded.selected.cut, plan).is_none()
            && plan.header.slot <= loaded.selected.frontier.last_sealed_slot
            && loaded.selected.frontier.nearest_fence_epoch > plan.header.epoch
        {
            return true;
        }
        control::cut_members(&loaded.selected.cut)
            .iter()
            .any(|member| match member {
                CutMember::Data {
                    plan: actual,
                    disposition: DataDisposition::Excluded,
                    ..
                } => actual == plan,
                CutMember::Fence { fence, .. } => {
                    fence.header.slot == plan.header.slot && fence.header.epoch > plan.header.epoch
                }
                _ => false,
            })
    }

    pub(super) fn reusable_request(
        loaded: &Loaded,
        record: &RequestRecord,
        attempt: &WriterAttempt,
    ) -> bool {
        let plan = record.plan();
        if same_writer(&plan.header, attempt) {
            matches!(record.decision, RequestDecision::Planned { .. })
                && plan.header.slot < loaded.selected.next_slot
                && plan.token.first_sequence < loaded.selected.frontier.next_sequence
        } else {
            !matches!(record.decision, RequestDecision::Committed { .. })
                && Self::abandoned(loaded, plan)
        }
    }

    pub(super) async fn group_member_reservation(
        &self,
        loaded: &Loaded,
        attempt: &WriterAttempt,
        locator: &MemberLocator,
    ) -> Result<Option<(Option<Versioned>, Bytes)>> {
        let (standalone, existing) = tokio::try_join!(
            self.request(&loaded.id, &loaded.state.schema, &locator.request_id),
            self.member_locator(&loaded.id, &locator.request_id),
        )?;
        if let Some((raw, record)) = standalone {
            if record.batch_digest != locator.batch_digest
                || self
                    .reconcile_record(loaded, &raw, &record, true)
                    .await?
                    .is_some()
            {
                return Err(CommitError::IdempotencyConflict);
            }
            if !Self::reusable_request(loaded, &record, attempt) {
                return Err(CommitError::UnknownOutcome);
            }
        }
        let prior = match existing {
            Some((_, old)) if old == *locator => return Ok(None),
            Some((raw, old)) if old.batch_digest == locator.batch_digest => {
                let (group_raw, group) = self.locator_group_record(loaded, &old).await?;
                if self
                    .reconcile_record(loaded, &group_raw, &group, true)
                    .await?
                    .is_some()
                {
                    return Err(CommitError::IdempotencyConflict);
                }
                if !Self::reusable_request(loaded, &group, attempt) {
                    return Err(CommitError::UnknownOutcome);
                }
                Some(raw)
            }
            Some(_) => return Err(CommitError::IdempotencyConflict),
            None => None,
        };
        Ok(Some((prior, Bytes::from(serde_json::to_vec(locator)?))))
    }

    pub(super) async fn standalone_member_replay(
        &self,
        loaded: &Loaded,
        attempt: &WriterAttempt,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        if !canonical_http_id(request_id) {
            return Ok(None);
        }
        let Some((_, locator)) = self.member_locator(&loaded.id, request_id).await? else {
            return Ok(None);
        };
        if locator.batch_digest != digest {
            return Err(CommitError::IdempotencyConflict);
        }
        let (raw, group) = self.locator_group_record(loaded, &locator).await?;
        if let Some(token) = self.reconcile_record(loaded, &raw, &group, true).await? {
            return locator.token(&token).map(Some);
        }
        if Self::reusable_request(loaded, &group, attempt) {
            Ok(None)
        } else {
            Err(CommitError::UnknownOutcome)
        }
    }
}
