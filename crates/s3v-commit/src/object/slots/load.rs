//! Snapshot loading, control reading, Direct-WAL tail discovery, and physical object readers.
use super::super::CipherAdapter;
use super::super::inventory::{InventoryBudget, SlotCutObservation, SlotRootObservation};
use super::retirement;
use super::*;
use crate::slot_claim::SelectedSlot;
use futures::{StreamExt, TryStreamExt};
use s3v_objstore::{
    Error as StoreError, ObjectCipher, Versioned, provider_timing::PublicationStage,
};

impl SlotRuntime {
    pub(in super::super) async fn selected(&self, id: &IndexId) -> Result<SelectedSlot> {
        // Only FORMAT_VERSION is supported. The authenticated Root supplies the
        // complete schema after the control and its referenced cut validate.
        self.claims.selected(id, &Self::control_schema()).await
    }

    pub(super) fn control_schema() -> IndexSchema {
        IndexSchema {
            version: FORMAT_VERSION,
            dimension: 1,
            metric: Metric::Euclidean,
        }
    }

    pub(in super::super) async fn load(&self, id: &IndexId) -> Result<Loaded> {
        let selected = self.selected(id).await?;
        self.load_selected(id, selected).await
    }

    pub(super) async fn append_load(&self, id: &IndexId) -> Result<Loaded> {
        let base = PUBLICATION_BASE.try_with(|cell| cell.take()).ok().flatten();
        let Some((runtime, mut base)) = base else {
            return self.load(id).await;
        };
        if self.runtime_id.get() != Some(&runtime) || base.id != *id {
            return self.load(id).await;
        }
        // Re-read mutable control under the ordinary append guard. Only immutable
        // cut/root reads can be skipped. All attempt, receipt and CAS checks follow.
        let current = self
            .claims
            .read_current_control(id, self.overlap_append_reads)
            .await?;
        if base
            .selected
            .raw
            .as_ref()
            .is_some_and(|old| old.same_revision(&current))
        {
            base.selected.raw = Some(current);
            return Ok(*base);
        }
        let schema = base.state.schema.clone();
        drop(base);
        let selected = self.claims.selected_control(id, &schema, current).await?;
        self.load_selected(id, selected).await
    }

    pub(super) async fn load_selected(
        &self,
        id: &IndexId,
        selected: SelectedSlot,
    ) -> Result<Loaded> {
        Box::pin(async move {
            let root = selected.control.root.clone().ok_or(CommitError::NotFound)?;
            let body = self.read_root_object(&root).await?;
            Box::pin(self.finish_load(id, selected, &root, body)).await
        })
        .await
    }

    async fn read_root_object(&self, root: &SlotRootIdentity) -> s3v_objstore::Result<Bytes> {
        s3v_objstore::provider_timing::publication_phase(
            PublicationStage::LifecycleRootRead,
            self.blobs.get(&root.object),
        )
        .await
    }

    pub(super) fn build_published_base_from_loaded(
        loaded: &Loaded,
    ) -> Option<Arc<CachedPublishedBase>> {
        let raw = loaded.selected.raw.as_ref()?;
        let root_identity = loaded.selected.control.root.clone()?;
        let root_bytes = loaded.root_bytes.clone()?;
        Some(Arc::new(CachedPublishedBase {
            control_bytes: raw.bytes.clone(),
            cut_identity: loaded.selected.control.sealed_cut.clone(),
            cut: loaded.selected.cut.clone(),
            frontier: loaded.selected.frontier.clone(),
            next_slot: loaded.selected.next_slot,
            root_identity,
            root_bytes,
            retirement_pages: loaded.retirement_pages.clone(),
            recovery: loaded.recovery.clone(),
            state: loaded.state.clone(),
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_published_base_from_root(
        control_bytes: Bytes,
        cut_identity: SlotCutIdentity,
        cut: SealedCut,
        frontier: SlotFrontier,
        next_slot: u64,
        root_identity: SlotRootIdentity,
        root_bytes: Bytes,
        retirement_pages: Vec<ObjectRef>,
        recovery: Option<SlotRecoveryProjection>,
        state: IndexState,
    ) -> Arc<CachedPublishedBase> {
        Arc::new(CachedPublishedBase {
            control_bytes,
            cut_identity,
            cut,
            frontier,
            next_slot,
            root_identity,
            root_bytes,
            retirement_pages,
            recovery,
            state,
        })
    }

    fn loaded_from_cached_base(
        id: &IndexId,
        raw: Versioned,
        control: SlotControl,
        cached: Arc<CachedPublishedBase>,
    ) -> Loaded {
        let cached = Arc::try_unwrap(cached).unwrap_or_else(|arc| (*arc).clone());
        Loaded {
            id: id.clone(),
            selected: SelectedSlot {
                raw: Some(raw),
                control,
                cut: cached.cut,
                frontier: cached.frontier,
                next_slot: cached.next_slot,
            },
            root_bytes: Some(cached.root_bytes),
            retirement_pages: cached.retirement_pages,
            recovery: cached.recovery,
            state: cached.state,
        }
    }

    pub(super) async fn insert_published_base(&self, id: &IndexId, base: Arc<CachedPublishedBase>) {
        let mut cache = self.published_bases.write().expect("published_bases write");
        if !cache.contains_key(id)
            && cache.len() >= MAX_PUBLISHED_WRITER_BASE_CACHE
            && let Some(evict) = cache.keys().next().cloned()
        {
            cache.remove(&evict);
        }
        cache.insert(id.clone(), base);
    }

    pub(super) fn match_cached_published_base(
        &self,
        id: &IndexId,
        raw: &Versioned,
    ) -> Result<Option<(SlotControl, Arc<CachedPublishedBase>)>> {
        if !self.published_writer_base_cache {
            return Ok(None);
        }
        let control = self
            .claims
            .parse_control(id, &Self::control_schema(), &raw.bytes)?;
        let cache = self.published_bases.read().expect("published_bases read");
        if let Some(cached) = cache.get(id)
            && cached.state.resource_retirement.is_none()
            && cached.control_bytes == raw.bytes
            && cached.cut_identity == control.sealed_cut
            && Some(&cached.root_identity) == control.root.as_ref()
            && cached.state.schema.version == control.schema_version
        {
            Ok(Some((control, Arc::clone(cached))))
        } else {
            Ok(None)
        }
    }

    pub(super) async fn load_writer(&self, id: &IndexId) -> Result<Loaded> {
        self.load_published_base(id).await
    }

    pub(super) async fn load_published_base(&self, id: &IndexId) -> Result<Loaded> {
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
        let result = self.load_published_base_from_raw(id, raw).await;
        if result.is_err() && has_live_base {
            self.invalidate_published_base(id);
        }
        result
    }

    pub(super) async fn load_published_base_from_raw(
        &self,
        id: &IndexId,
        raw: Versioned,
    ) -> Result<Loaded> {
        Box::pin(async move {
            if let Some((control, cached)) = self.match_cached_published_base(id, &raw)? {
                return Ok(Self::loaded_from_cached_base(id, raw, control, cached));
            }
            let loaded = self
                .load_from_current_control(id, raw, self.overlap_writer_reads)
                .await?;
            if self.published_writer_base_cache
                && loaded.state.resource_retirement.is_none()
                && let Some(base) = Self::build_published_base_from_loaded(&loaded)
            {
                self.insert_published_base(&loaded.id, base).await;
            }
            Ok(loaded)
        })
        .await
    }

    pub(super) async fn load_from_current_control(
        &self,
        id: &IndexId,
        raw: Versioned,
        overlap: bool,
    ) -> Result<Loaded> {
        Box::pin(async move {
            let schema = Self::control_schema();
            if !overlap {
                let selected = self.claims.selected_control(id, &schema, raw).await?;
                return self.load_selected(id, selected).await;
            }
            let control = self.claims.parse_control(id, &schema, &raw.bytes)?;
            let root = control.root.clone().ok_or(CommitError::NotFound)?;
            let cut = s3v_objstore::provider_timing::publication_phase(
                PublicationStage::SelectedCutAuthentication,
                self.claims
                    .authenticate_control(id, &schema, control, Some(raw)),
            );
            // Start cut admission first. Both immutable references come from this
            // exact control revision. Final publication still checks its predecessor.
            let (selected, body) = tokio::join!(biased; cut, self.read_root_object(&root));
            let selected = selected?;
            let body = match body {
                Err(StoreError::Capacity(reason))
                    if reason == "storage pending operation limit" =>
                {
                    self.read_root_object(&root).await?
                }
                other => other?,
            };
            Box::pin(self.finish_load(id, selected, &root, body)).await
        })
        .await
    }

    async fn finish_load(
        &self,
        id: &IndexId,
        selected: SelectedSlot,
        root: &SlotRootIdentity,
        body: Bytes,
    ) -> Result<Loaded> {
        if body.len() > MAX_BATCH_BYTES {
            return Err(CommitError::Capacity(ROOT_READ_BYTES.into()));
        }
        let mut decoded: Box<SlotRoot> = serde_json::from_slice(&body)
            .map_err(|_| CommitError::Corrupt("invalid slot lifecycle root".into()))?;
        let retirement_pages = self
            .hydrate_retirement_pages(id, &mut decoded, true)
            .await?;
        let (mut state, recovery) = decoded.decode(
            id,
            root,
            &selected.control.sealed_cut,
            self.encryption_required,
        )?;
        if state.schema.version != selected.control.schema_version {
            return Err(CommitError::Corrupt(
                "slot root schema version mismatch".into(),
            ));
        }
        self.project_membership(
            &mut state,
            &selected.cut,
            &selected.control.sealed_cut,
            &selected.frontier,
        )?;
        if state
            .manifest
            .as_ref()
            .is_some_and(|manifest| manifest.indexed_through > state.cursor)
            || state.wal_floor > state.cursor
        {
            return Err(CommitError::Corrupt(
                "slot root has an impossible checkpoint frontier".into(),
            ));
        }
        Ok(Loaded {
            id: id.clone(),
            selected,
            root_bytes: Some(body),
            retirement_pages,
            recovery,
            state,
        })
    }

    pub(super) fn project_membership(
        &self,
        state: &mut IndexState,
        cut: &SealedCut,
        identity: &SlotCutIdentity,
        frontier: &SlotFrontier,
    ) -> Result<()> {
        state.slot_cut = Some(identity.clone());
        state.cursor = frontier
            .next_sequence
            .checked_sub(1)
            .ok_or_else(|| CommitError::Corrupt("zero slot logical frontier".into()))?;
        state.wal.clear();
        state.requests.clear();
        let mut next = state
            .wal_floor
            .checked_add(1)
            .ok_or_else(|| CommitError::Corrupt("slot root frontier overflow".into()))?;
        for member in control::cut_members(cut) {
            if let CutMember::Data {
                object,
                plan,
                disposition: DataDisposition::Included,
            } = member
                && plan.token.last_sequence > state.wal_floor
            {
                if plan.token.first_sequence != next
                    || !state
                        .requests
                        .insert(
                            plan.request_id.clone(),
                            (plan.batch_digest.clone(), plan.token.clone()),
                        )
                        .is_none()
                {
                    return Err(CommitError::Corrupt(
                        "sealed cut has an incomplete or duplicate live tail".into(),
                    ));
                }
                next = plan
                    .token
                    .last_sequence
                    .checked_add(1)
                    .ok_or_else(|| CommitError::Corrupt("logical sequence overflow".into()))?;
                state.wal.push(WalRef {
                    object: object.clone(),
                    token: plan.token.clone(),
                    request_id: plan.request_id.clone(),
                    digest: plan.batch_digest.clone(),
                    slot: Some(plan.header.slot),
                });
            }
        }
        if next != frontier.next_sequence {
            return Err(CommitError::Corrupt(
                "sealed cut does not reach its logical frontier".into(),
            ));
        }
        if let Some(writer) = &state.writer {
            let owns_frontier =
                control::cut_members(cut)
                    .iter()
                    .rev()
                    .find_map(|member| match member {
                        CutMember::Fence { fence, .. }
                            if fence.header.epoch == frontier.nearest_fence_epoch
                                && Some(&fence.header.attempt_id)
                                    == frontier.nearest_attempt_id.as_ref() =>
                        {
                            Some(
                                fence.header.epoch == writer.epoch
                                    && fence.header.owner == writer.owner,
                            )
                        }
                        _ => None,
                    });
            if owns_frontier != Some(true) {
                return Err(CommitError::Corrupt(
                    "slot Root writer differs from its selected fence".into(),
                ));
            }
        }
        state.batches = state.wal.len();
        state.bytes = state.wal.iter().map(|wal| wal.object.bytes).sum();
        Ok(())
    }

    pub(in super::super) async fn read<T>(
        &self,
        id: &IndexId,
        operation: impl FnOnce(&IndexState) -> Result<T>,
    ) -> Result<T> {
        let loaded = self.load(id).await?;
        let closed = loaded.state.resource_retirement.is_some();
        let result = operation(&loaded.state);
        if closed {
            // Remote retirement may leave this runtime's attempt cache behind.
            // Never remove an Arc while its commit/claim guard is still active.
            self.clear_idle_closed_runtime(id).await;
        }
        result
    }

    pub(in super::super) fn namespace(&self) -> &str {
        &self.namespace
    }

    fn apply_collapsed_slot(
        loaded: &mut Loaded,
        ordinal: &mut u64,
        expected_seq: &mut u64,
        object: ObjectRef,
        plan: SlotPlan,
    ) -> Result<()> {
        loaded.state.requests.insert(
            plan.request_id.clone(),
            (plan.batch_digest.clone(), plan.token.clone()),
        );
        loaded.state.cursor = plan.token.last_sequence;
        loaded.state.bytes = loaded.state.bytes.saturating_add(object.bytes);
        loaded.state.batches = loaded.state.batches.saturating_add(1);
        loaded.state.wal.push(WalRef {
            object,
            token: plan.token.clone(),
            request_id: plan.request_id,
            digest: plan.batch_digest,
            slot: Some(plan.header.slot),
        });
        *ordinal = ordinal
            .checked_add(1)
            .ok_or_else(|| CommitError::Capacity("slot discovery overflow".into()))?;
        *expected_seq = plan
            .token
            .last_sequence
            .checked_add(1)
            .ok_or_else(|| CommitError::Capacity("slot logical sequence overflow".into()))?;
        Ok(())
    }

    pub(super) async fn load_snapshot_with_collapsed_tail(&self, id: &IndexId) -> Result<Loaded> {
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
        let result = self
            .load_snapshot_with_collapsed_tail_from_raw(id, raw)
            .await;
        if result.is_err() && has_live_base {
            self.invalidate_published_base(id);
        }
        result
    }

    pub(super) async fn load_snapshot_with_collapsed_tail_from_raw(
        &self,
        id: &IndexId,
        raw: Versioned,
    ) -> Result<Loaded> {
        self.load_snapshot_with_collapsed_tail_from_raw_with_prefetched(id, raw, None)
            .await
    }

    pub(super) async fn load_snapshot_with_collapsed_tail_from_raw_with_prefetched(
        &self,
        id: &IndexId,
        raw: Versioned,
        mut prefetched_first: Option<(u64, Option<(ObjectRef, Bytes)>)>,
    ) -> Result<Loaded> {
        Box::pin(async move {
            let mut loaded = self.load_published_base_from_raw(id, raw).await?;
            for reload in 0..2 {
                if loaded.state.resource_retirement.is_some() {
                    break;
                }
                let SlotAllocation::Allocated {
                    writer: active_attempt,
                } = loaded.selected.control.allocation.clone()
                else {
                    break;
                };
                let mut ordinal = loaded.selected.next_slot;
                let mut expected_seq = loaded.selected.frontier.next_sequence;
                let mut saw_fence_or_newer_epoch = false;
                let mut consumed = 0usize;

                while consumed < MAX_COLLAPSED_TAIL_PROBE {
                    let cached = self
                        .slot_header_cache
                        .read()
                        .expect("slot_header_cache read")
                        .get(&(id.clone(), ordinal))
                        .cloned();
                    if let Some((object, plan)) = cached
                        && same_writer(&plan.header, &active_attempt)
                        && plan.token.first_sequence == expected_seq
                        && plan.schema_version == loaded.state.schema.version
                    {
                        Self::apply_collapsed_slot(
                            &mut loaded,
                            &mut ordinal,
                            &mut expected_seq,
                            object,
                            plan,
                        )?;
                        consumed += 1;
                        continue;
                    }
                    break;
                }

                let mut hit_gap = false;
                let mut wave = 1;
                let min_speculative_headroom = (self.claims.blobs.pending_capacity() / 2).max(1);
                while consumed < MAX_COLLAPSED_TAIL_PROBE {
                    let budget = MAX_COLLAPSED_TAIL_PROBE - consumed;
                    let batch_len = wave.min(budget);
                    let mut targets = Vec::with_capacity(batch_len);
                    for offset in 0..batch_len {
                        let Some(target) = ordinal.checked_add(offset as u64) else {
                            break;
                        };
                        targets.push(target);
                    }
                    if targets.is_empty() {
                        return Err(CommitError::Capacity("slot discovery overflow".into()));
                    }
                    let mut prefetched_entry = if reload == 0
                        && consumed == 0
                        && !saw_fence_or_newer_epoch
                        && prefetched_first
                            .as_ref()
                            .is_some_and(|(pref_ord, _)| *pref_ord == ordinal)
                    {
                        prefetched_first.take().map(|(_, entry)| entry)
                    } else {
                        None
                    };
                    let blobs = &self.claims.blobs;
                    let mut observed: futures::stream::FuturesOrdered<_> = targets
                        .iter()
                        .enumerate()
                        .map(|(offset, &target)| {
                            let prefetched = if offset == 0 {
                                prefetched_entry.take()
                            } else {
                                None
                            };
                            async move {
                                let entry = if let Some(entry) = prefetched {
                                    Some(entry)
                                } else if offset == 0 {
                                    blobs.observe_slot(id, target).await.map(Some)?
                                } else {
                                    blobs
                                        .try_observe_slot_speculative(
                                            id,
                                            target,
                                            min_speculative_headroom,
                                        )
                                        .await?
                                };
                                Ok::<_, CommitError>((target, entry))
                            }
                        })
                        .collect();
                    hit_gap = false;
                    let mut speculative_skipped = false;
                    while let Some(step) = observed.next().await {
                        let (target_ordinal, entry) = step?;
                        let Some(entry) = entry else {
                            speculative_skipped = true;
                            break;
                        };
                        let Some((object, body)) = entry else {
                            hit_gap = true;
                            break;
                        };
                        let key = layout::slot_key(id, target_ordinal)?;
                        let record = slot::decode_slot(&body, id, &loaded.state.schema, &key)
                            .map_err(crate::slot_claim::codec)?;
                        match record {
                            SlotRecord::Data(data)
                                if same_writer(&data.plan.header, &active_attempt)
                                    && data.plan.token.first_sequence == expected_seq
                                    && data.plan.schema_version == loaded.state.schema.version =>
                            {
                                self.cache_slot_header(
                                    id,
                                    target_ordinal,
                                    object.clone(),
                                    data.plan.clone(),
                                )
                                .await;
                                Self::apply_collapsed_slot(
                                    &mut loaded,
                                    &mut ordinal,
                                    &mut expected_seq,
                                    object,
                                    data.plan,
                                )?;
                                consumed += 1;
                            }
                            SlotRecord::Fence(_) | SlotRecord::Data(_) => {
                                self.evict_slot_headers_from(id, target_ordinal).await;
                                saw_fence_or_newer_epoch = true;
                                break;
                            }
                        }
                    }
                    if hit_gap || saw_fence_or_newer_epoch {
                        break;
                    }
                    wave = if speculative_skipped {
                        1
                    } else if wave == 1 {
                        4
                    } else {
                        COLLAPSED_TAIL_PROBE_WIDTH
                    };
                }

                if saw_fence_or_newer_epoch && reload == 0 {
                    loaded = self.load_published_base(id).await?;
                    continue;
                }
                if consumed >= MAX_COLLAPSED_TAIL_PROBE
                    && !hit_gap
                    && !saw_fence_or_newer_epoch
                    && self.claims.blobs.observe_slot(id, ordinal).await?.is_some()
                {
                    self.evict_slot_headers_from(id, ordinal).await;
                    if reload == 0 {
                        loaded = self.load_published_base(id).await?;
                        continue;
                    }
                    return Err(CommitError::Capacity(
                        "collapsed tail exceeds discovery horizon".into(),
                    ));
                }
                break;
            }
            Ok(loaded)
        })
        .await
    }

    pub(in super::super) async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        let result = self.snapshot_inner(id).await;
        if result.is_err() && self.published_writer_base_cache {
            self.invalidate_published_base(id);
        }
        result
    }

    async fn snapshot_inner(&self, id: &IndexId) -> Result<Snapshot> {
        let loaded = if self.collapsed_direct_wal {
            if self.published_writer_base_cache {
                let cached_base = self
                    .peek_cached_published_base(id)
                    .filter(|b| b.state.resource_retirement.is_none());
                let check_legacy_head = cached_base.is_none();
                let hint = cached_base.filter(|b| !self.has_cached_slot_header(id, b.next_slot));
                let (raw, prefetched_spec) = if let Some(hint) = hint {
                    let spec_ordinal = hint.next_slot;
                    let min_headroom = (self.claims.blobs.pending_capacity() / 8).max(1);
                    let (raw_res, spec_res) = tokio::join!(
                        biased;
                        self.claims.read_current_control_with_legacy_head(
                            id,
                            self.overlap_control_reads,
                            check_legacy_head,
                        ),
                        self.claims.blobs.try_observe_slot_speculative(
                            id,
                            spec_ordinal,
                            min_headroom,
                        ),
                    );
                    (raw_res?, Some((spec_ordinal, spec_res)))
                } else {
                    let raw = self
                        .claims
                        .read_current_control_with_legacy_head(
                            id,
                            self.overlap_control_reads,
                            check_legacy_head,
                        )
                        .await?;
                    (raw, None)
                };
                if let Some((control, matched)) = self.match_cached_published_base(id, &raw)?
                    && matched.state.resource_retirement.is_none()
                {
                    if !matches!(control.allocation, SlotAllocation::Allocated { .. }) {
                        return matched.state.snapshot(id);
                    }
                    if !self.has_cached_slot_header(id, matched.next_slot) {
                        let slot_entry = match prefetched_spec {
                            Some((spec_ord, Ok(Some(entry)))) if spec_ord == matched.next_slot => {
                                entry
                            }
                            _ => {
                                self.claims
                                    .blobs
                                    .observe_slot(id, matched.next_slot)
                                    .await?
                            }
                        };
                        if slot_entry.is_none()
                            && !self.has_cached_slot_header(id, matched.next_slot)
                        {
                            // Linearizability: slot-control matched the cached base's
                            // `cut_identity` with `next_slot == matched.next_slot`, and slots are
                            // write-once. Any slot write completed before `snapshot()` began must
                            // be visible to the overlapped `try_observe_slot_speculative` (or
                            // fallback `observe_slot`); a concurrent append at `matched.next_slot`
                            // that does not advance `slot-control` linearizes after this snapshot.
                            return matched.state.snapshot(id);
                        }
                        self.load_snapshot_with_collapsed_tail_from_raw_with_prefetched(
                            id,
                            raw,
                            Some((matched.next_slot, slot_entry)),
                        )
                        .await?
                    } else {
                        self.load_snapshot_with_collapsed_tail_from_raw(id, raw)
                            .await?
                    }
                } else {
                    self.load_snapshot_with_collapsed_tail_from_raw(id, raw)
                        .await?
                }
            } else {
                self.load_snapshot_with_collapsed_tail(id).await?
            }
        } else {
            self.load(id).await?
        };
        let closed = loaded.state.resource_retirement.is_some();
        let result = loaded.state.snapshot(id);
        if closed {
            self.invalidate_published_base(id);
            self.clear_idle_closed_runtime(id).await;
        }
        result
    }

    /// Authenticate a physically listed Root without adopting it as current
    /// control. Unselected Roots remain immutable evidence, never a publisher.
    pub(in super::super) async fn load_root_object(
        &self,
        id: &IndexId,
        key: &str,
    ) -> Result<SlotRootObservation> {
        let bad = || CommitError::Corrupt("invalid physical slot Root".into());
        let prefix = layout::slot_object_prefix(id, layout::SlotObjectFamily::Roots)?;
        let suffix = key.strip_prefix(&prefix).ok_or(CommitError::Unauthorized)?;
        let (revision, root_id) = suffix.split_once('/').ok_or_else(bad)?;
        if root_id.contains('/') {
            return Err(bad());
        }
        let (object, body) = self
            .blobs
            .observe_object(key.into())
            .await?
            .ok_or_else(bad)?;
        if body.len() > MAX_BATCH_BYTES {
            return Err(CommitError::Capacity(ROOT_READ_BYTES.into()));
        }
        let identity = SlotRootIdentity {
            root_id: root_id.into(),
            revision: revision.parse::<u64>().map_err(|_| bad())?,
            object,
        };
        if layout::slot_root_key(id, &identity)? != key {
            return Err(bad());
        }
        let mut root: SlotRoot = serde_json::from_slice(&body).map_err(|_| bad())?;
        let retirement_pages = self.hydrate_retirement_pages(id, &mut root, false).await?;
        let cut_identity = root.cut.clone();
        let cut_body = self.blobs.get(&cut_identity.object).await?;
        let (cut, frontier) = control::decode_cut_with_frontier(
            &cut_body,
            id,
            &root.core.schema,
            &cut_identity.object.key,
        )
        .map_err(crate::slot_claim::codec)?;
        let revision = root.revision;
        let (mut state, recovery) =
            root.decode(id, &identity, &cut_identity, self.encryption_required)?;
        if frontier.last_sealed_slot != cut_identity.terminal_slot
            || frontier.compaction_generation != cut_identity.compaction_generation
        {
            return Err(bad());
        }
        self.project_membership(&mut state, &cut, &cut_identity, &frontier)?;
        if state
            .manifest
            .as_ref()
            .is_some_and(|manifest| manifest.indexed_through > state.cursor)
            || state.wal_floor > state.cursor
        {
            return Err(bad());
        }
        if identity.revision != revision || state.revision != revision {
            return Err(bad());
        }
        Ok(SlotRootObservation {
            retirement_pages,
            selected: false,
            root: identity,
            cut,
            state,
            recovery,
        })
    }

    pub(in super::super) async fn load_job_object(
        &self,
        id: &IndexId,
        key: &str,
    ) -> Result<(ObjectRef, crate::StoredJob)> {
        let (object, body) = self
            .blobs
            .observe_object(key.into())
            .await?
            .ok_or_else(|| CommitError::Corrupt("physical job archive disappeared".into()))?;
        if body.len() > MAX_BATCH_BYTES {
            return Err(CommitError::Capacity("slot job archive bytes".into()));
        }
        // Match ConditionalState::read_archive: 16-byte nonce + JSON payload.
        if body.len() < 16 {
            return Err(CommitError::Corrupt("truncated job archive nonce".into()));
        }
        let archive: SlotJobArchive = serde_json::from_slice(&body[16..])
            .map_err(|_| CommitError::Corrupt("invalid physical slot job archive".into()))?;
        if archive.format != ROOT_FORMAT
            || archive.index != *id
            || archive.job_id != archive.record.record.job_id
            || !matches!(
                archive.record.record.phase,
                JobPhase::Completed | JobPhase::Failed
            )
        {
            return Err(CommitError::Corrupt("invalid physical job identity".into()));
        }
        let expected =
            layout::slot_archive_path(id, layout::SlotArchiveKind::Job, &archive.job_id)?;
        slot::validate_immutable_reference(id, &object, &expected.object_key)
            .map_err(crate::slot_claim::codec)?;
        Ok((object, archive.record))
    }

    pub(in super::super) async fn load_ticket_object(
        &self,
        id: &IndexId,
        key: &str,
    ) -> Result<(ObjectRef, crate::StoredTicket)> {
        let (object, body) = self
            .blobs
            .observe_object(key.into())
            .await?
            .ok_or_else(|| CommitError::Corrupt("physical ticket archive disappeared".into()))?;
        if body.len() > MAX_BATCH_BYTES {
            return Err(CommitError::Capacity("slot ticket archive bytes".into()));
        }
        // Match ConditionalState::read_archive: 16-byte nonce + JSON payload.
        if body.len() < 16 {
            return Err(CommitError::Corrupt(
                "truncated ticket archive nonce".into(),
            ));
        }
        let archive: SlotTicketArchive = serde_json::from_slice(&body[16..])
            .map_err(|_| CommitError::Corrupt("invalid physical slot ticket archive".into()))?;
        if archive.format != ROOT_FORMAT
            || archive.index != *id
            || archive.ticket_id != archive.record.ticket.ticket_id
            || archive.record.ticket.index != *id
            || !archive.record.ticket.completed
            || archive.record.ticket.next_object != archive.record.ticket.objects.len()
        {
            return Err(CommitError::Corrupt(
                "invalid physical ticket identity".into(),
            ));
        }
        for object in &archive.record.ticket.objects {
            slot::validate_immutable_reference(id, object, &object.key)
                .map_err(crate::slot_claim::codec)?;
        }
        let expected =
            layout::slot_archive_path(id, layout::SlotArchiveKind::Ticket, &archive.ticket_id)?;
        slot::validate_immutable_reference(id, &object, &expected.object_key)
            .map_err(crate::slot_claim::codec)?;
        Ok((object, archive.record))
    }

    pub(in super::super) async fn load_cut_object(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        key: &str,
    ) -> Result<SlotCutObservation> {
        let bad = || CommitError::Corrupt("invalid physical sealed cut".into());
        let prefix = layout::slot_object_prefix(id, layout::SlotObjectFamily::Cuts)?;
        if key
            .strip_prefix(&prefix)
            .is_none_or(|suffix| suffix.split('/').count() != 2)
        {
            return Err(CommitError::Unauthorized);
        }
        let (object, body) = self
            .blobs
            .observe_object(key.into())
            .await?
            .ok_or_else(bad)?;
        let (cut, frontier) = control::decode_cut_with_frontier(&body, id, schema, key)
            .map_err(crate::slot_claim::codec)?;
        let identity = SlotCutIdentity {
            cut_id: cut.cut_id.clone(),
            terminal_slot: frontier.last_sealed_slot,
            compaction_generation: cut.compaction_generation,
            object,
        };
        Ok(SlotCutObservation {
            identity,
            cut,
            last_modified_ms: 0,
        })
    }

    pub(in super::super) fn inventory_reader(&self, budget: Arc<InventoryBudget>) -> Result<Self> {
        let cipher = self
            .blobs
            .inventory_cipher()
            .map(|cipher| Arc::new(CipherAdapter(cipher)) as Arc<dyn ObjectCipher>);
        let mut reader = Self::new(
            self.blobs.conditional_backend(),
            &self.namespace,
            cipher,
            self.encryption_required,
        )?;
        reader.inventory_retirement_pages = Some(retirement::InventoryPages::new(budget.clone()));
        // SlotClaims owns a separate immutable adapter. Selected-cut
        // authentication and immutable recovery reconstruction both use it,
        // so observing only reader.blobs would miss actual object reads.
        // Fork the parent claims owner, not the fresh runtime's independent
        // adapter: authentication and reconstruction consume this same budget.
        reader.claims.blobs = self
            .claims
            .blobs
            .for_inventory()
            .with_storage_read_observer(budget.clone());
        reader.blobs = self
            .blobs
            .for_inventory()
            .with_storage_read_observer(budget);
        // Inventory reconstruction must inherit the same full conditional
        // budgets. Claim and control owners may remain distinct when configured
        // independently; raw semaphore-only sharing would lose their observer.
        reader.state = reader
            .state
            .with_shared_conditional_budget(&self.state.conditional_budget())
            .with_read_backend(self.state.read_backend());
        reader.claims.state = reader
            .claims
            .state
            .with_shared_conditional_budget(&self.claims.state.conditional_budget())
            .with_read_backend(self.claims.state.read_backend());
        reader.clock = self.clock.clone();
        Ok(reader)
    }

    pub(in super::super) async fn slot_closure(
        &self,
        id: &IndexId,
    ) -> Result<SlotClosureObservation> {
        // This deliberately shares production Root authentication and replay.
        // It must not use reconcile_selected_requests: observation never writes.
        let loaded = self.load(id).await?;
        self.observe_loaded(&loaded).await
    }

    pub(in super::super) async fn observe_loaded(
        &self,
        loaded: &Loaded,
    ) -> Result<SlotClosureObservation> {
        let id = &loaded.id;
        let closed = loaded.state.resource_retirement.is_some();
        if closed {
            // Direct closed observations must share the ordinary read cleanup,
            // including when a later evidence read or lifecycle check fails.
            self.clear_idle_closed_runtime(id).await;
        }
        let lifecycle = if closed {
            loaded
                .state
                .retired_lifecycle_view(id, self.clock.now_ms()?)?
        } else {
            loaded.state.lifecycle_view(id, self.clock.now_ms()?)?
        };
        let schema = loaded.state.schema.clone();
        let mut members = Vec::new();
        for member in control::cut_members(&loaded.selected.cut) {
            if matches!(member, CutMember::Data { .. }) {
                members.push(member.clone());
            }
        }
        // Members must be owned before constructing the boxed request futures.
        let records = futures::stream::iter(members.into_iter().map(|member| {
            let schema = schema.clone();
            async move {
                let CutMember::Data { plan, .. } = &member else {
                    unreachable!("data membership was filtered");
                };
                let record = self
                    .request(id, &schema, &plan.request_id)
                    .await?
                    .map(|(_, record)| record);
                Ok::<_, CommitError>((member, record))
            }
        }))
        .buffered(CLOSURE_REQUEST_READS)
        .try_collect::<Vec<_>>()
        .await?;
        let mut requests = Vec::with_capacity(records.len());
        let mut historical_cuts = Vec::new();
        let mut historical_bytes = 0usize;
        for (member, record) in records {
            let CutMember::Data {
                object,
                plan,
                disposition,
            } = &member
            else {
                unreachable!("data membership was filtered");
            };
            let selected = match &record {
                Some(record) => {
                    if record.plan() != plan {
                        return Err(CommitError::Corrupt(
                            "request record differs from sealed membership".into(),
                        ));
                    }
                    match (&record.decision, disposition) {
                        (
                            RequestDecision::Committing {
                                plan: receipt_plan,
                                slot,
                                sealed_cut,
                            }
                            | RequestDecision::Committed {
                                plan: receipt_plan,
                                slot,
                                sealed_cut,
                            },
                            _,
                        ) => {
                            if slot != object {
                                return Err(CommitError::Corrupt(
                                    "request receipt object differs from sealed membership".into(),
                                ));
                            }
                            let cut = self
                                .evidence_cut(
                                    loaded,
                                    sealed_cut,
                                    &mut historical_cuts,
                                    &mut historical_bytes,
                                )
                                .await?;
                            self.verify_receipt_cut(loaded, receipt_plan, slot, sealed_cut, &cut)?;
                            Some(cut)
                        }
                        (RequestDecision::Planned { .. }, DataDisposition::Included) => {
                            return Err(CommitError::Corrupt(
                                "included request is still planned".into(),
                            ));
                        }
                        (RequestDecision::Planned { .. }, DataDisposition::Excluded) => None,
                    }
                }
                // Collapsed direct-WAL commits intentionally omit per-request coordination
                // objects; present records are still validated above, while non-collapsed
                // runtimes strictly reject missing Included request records.
                None if *disposition == DataDisposition::Included && !self.collapsed_direct_wal => {
                    return Err(CommitError::Corrupt(
                        "included request record is missing".into(),
                    ));
                }
                None => None,
            };
            requests.push(SlotRequestEvidence {
                member: member.clone(),
                record,
                cut: selected,
            });
        }

        // Root bytes, selected membership and request coordination are several
        // immutable or separately conditional objects. Prevent a planner from
        // treating their combination as a single snapshot if control advanced
        // while they were being collected; request rows may independently show
        // a newly finalized receipt, but may never widen Root membership.
        let current = self
            .state
            .read(id, CONTROL)
            .await?
            .ok_or(CommitError::GenerationConflict)?;
        let expected = control::encode_control(&loaded.selected.control, id, &loaded.state.schema)
            .map_err(crate::slot_claim::codec)?;
        if current.bytes != expected {
            return Err(CommitError::GenerationConflict);
        }
        Ok(SlotClosureObservation {
            observation_version: SLOT_CLOSURE_OBSERVATION_VERSION,
            control: loaded.selected.control.clone(),
            cut: loaded.selected.cut.clone(),
            lifecycle,
            resource_closed: loaded.state.resource_retirement.is_some(),
            requests,
        })
    }
}
