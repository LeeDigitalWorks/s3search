//! Recovery archive serialization, historical cut verification, and hold capture/release.
use super::*;

/// Compact durable recovery payload. Selected and receipt cuts are not copied
/// here: reconstruction authenticates their exact immutable references again.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SlotRecoveryArchive {
    archive_version: u32,
    observation_version: u32,
    hold: SlotRecoveryHold,
    control: SlotControl,
    lifecycle: LifecycleView,
    historical_cuts: Vec<SlotRecoveryHistoricalCut>,
    requests: Vec<SlotRecoveryArchiveRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SlotRecoveryHistoricalCut {
    identity: SlotCutIdentity,
    cut: SealedCut,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SlotRecoveryArchiveRequest {
    member: CutMember,
    record: Option<RequestRecord>,
}

fn recovery_request_cut(record: &RequestRecord) -> Option<&SlotCutIdentity> {
    match &record.decision {
        RequestDecision::Planned { .. } => None,
        RequestDecision::Committing {
            sealed_cut: cut, ..
        }
        | RequestDecision::Committed {
            sealed_cut: cut, ..
        } => Some(cut),
    }
}

impl SlotRecoveryArchive {
    pub(super) fn new(capture: &SlotRecoveryCapture) -> Result<Self> {
        let source = &capture.source;
        if capture.capture_version != SLOT_RECOVERY_CAPTURE_VERSION
            || source.observation_version != SLOT_CLOSURE_OBSERVATION_VERSION
        {
            return Err(CommitError::Corrupt("unsupported recovery capture".into()));
        }
        let mut snapshot = source.lifecycle.clone();
        snapshot.revision = capture.snapshot.revision;
        if serde_json::to_vec(&snapshot)? != serde_json::to_vec(&capture.snapshot)? {
            return Err(CommitError::Corrupt(
                "recovery capture snapshot differs from its source".into(),
            ));
        }
        let mut historical_cuts: Vec<SlotRecoveryHistoricalCut> = Vec::new();
        for evidence in &source.requests {
            let expected = evidence.record.as_ref().and_then(recovery_request_cut);
            if expected.is_some() != evidence.cut.is_some() {
                return Err(CommitError::Corrupt(
                    "recovery capture receipt provenance".into(),
                ));
            }
            let (Some(identity), Some(proof)) = (expected, evidence.cut.as_ref()) else {
                continue;
            };
            let frontier =
                control::validate_cut(proof, &capture.hold.index, &source.lifecycle.current.schema)
                    .map_err(crate::slot_claim::codec)?;
            if proof.cut_id != identity.cut_id
                || proof.compaction_generation != identity.compaction_generation
                || frontier.last_sealed_slot != identity.terminal_slot
            {
                return Err(CommitError::Corrupt("recovery receipt cut mismatch".into()));
            }
            if identity == &source.control.sealed_cut {
                continue;
            }
            if let Some(prior) = historical_cuts
                .iter()
                .find(|known| known.identity == *identity)
            {
                if prior.cut != *proof {
                    return Err(CommitError::Corrupt(
                        "conflicting recovery receipt cut".into(),
                    ));
                }
            } else {
                historical_cuts.push(SlotRecoveryHistoricalCut {
                    identity: identity.clone(),
                    cut: proof.clone(),
                });
            }
        }
        Ok(Self {
            archive_version: SLOT_RECOVERY_ARCHIVE_VERSION,
            observation_version: source.observation_version,
            hold: capture.hold.clone(),
            control: source.control.clone(),
            lifecycle: source.lifecycle.clone(),
            historical_cuts,
            requests: source
                .requests
                .iter()
                .map(|evidence| SlotRecoveryArchiveRequest {
                    member: evidence.member.clone(),
                    record: evidence.record.clone(),
                })
                .collect(),
        })
    }
}

pub(super) fn validate_recovery_record(
    id: &IndexId,
    record: &SlotRecoveryRecord,
    expected_released: bool,
) -> Result<()> {
    let corrupt = || CommitError::Corrupt("invalid slot recovery record".into());
    let hold = &record.hold;
    if hold.released != expected_released {
        return Err(CommitError::Corrupt("recovery hold release flag".into()));
    }
    if hold.index != *id {
        return Err(CommitError::Corrupt("recovery hold index".into()));
    }
    if record.serialized_capture_bytes == 0
        || record.serialized_capture_bytes > SLOT_RECOVERY_CAPTURE_BYTES
    {
        return Err(CommitError::Corrupt("recovery record byte limit".into()));
    }
    if record.source_root.revision.checked_add(1) != Some(hold.captured_revision) {
        return Err(CommitError::Corrupt("recovery source revision".into()));
    }
    layout::validate_recovery_point_id(&hold.point_id).map_err(|_| corrupt())?;
    let identity = layout::recovery_capture_identity(&hold.point_id, &record.source_root.root_id)
        .map_err(|_| corrupt())?;
    let context =
        layout::slot_archive_path(id, layout::SlotArchiveKind::RecoveryCapture, &identity)
            .map_err(|_| corrupt())?;
    slot::validate_immutable_reference(id, &record.archive, &context.object_key)
        .map_err(crate::slot_claim::codec)?;
    let root_key = layout::slot_root_key(id, &record.source_root).map_err(|_| corrupt())?;
    slot::validate_immutable_reference(id, &record.source_root.object, &root_key)
        .map_err(crate::slot_claim::codec)
}

impl SlotRuntime {
    pub(super) async fn write_recovery_archive(
        &self,
        capture: &SlotRecoveryCapture,
        payload: Vec<u8>,
    ) -> Result<SlotRecoveryRecord> {
        let id = &capture.hold.index;
        let source_root = capture
            .source
            .control
            .root
            .clone()
            .ok_or_else(|| CommitError::Corrupt("recovery capture has no Root".into()))?;
        let serialized = u64::try_from(payload.len())
            .map_err(|_| CommitError::Capacity("recovery point bytes".into()))?;
        if serialized == 0 || serialized > SLOT_RECOVERY_CAPTURE_BYTES {
            return Err(CommitError::Capacity("recovery point bytes".into()));
        }
        let index = id.clone();
        let root_id = source_root.root_id.clone();
        let point_id = capture.hold.point_id.clone();
        let fragments = payload
            .chunks(SLOT_RECOVERY_CAPTURE_PAGE_BYTES)
            .map(Bytes::copy_from_slice)
            .enumerate()
            .collect::<Vec<_>>();
        let pages = futures::stream::iter(fragments.into_iter().map(|(offset, fragment)| {
            let id = index.clone();
            let root_id = root_id.clone();
            let point_id = point_id.clone();
            async move {
                let ordinal = offset + 1;
                let identity =
                    layout::recovery_capture_page_identity(&point_id, &root_id, ordinal)?;
                let context = layout::slot_archive_path(
                    &id,
                    layout::SlotArchiveKind::RecoveryPage,
                    &identity,
                )?;
                let length = u32::try_from(fragment.len())
                    .map_err(|_| CommitError::Capacity("recovery capture page bytes".into()))?;
                let ordinal = u32::try_from(ordinal)
                    .map_err(|_| CommitError::Capacity("recovery capture page ordinal".into()))?;
                // 8-byte magic + 4-byte BE payload length + 4-byte BE
                // ordinal, followed by exactly that many payload bytes.
                let mut frame = Vec::with_capacity(16 + fragment.len());
                frame.extend_from_slice(b"S3SRCP01");
                frame.extend_from_slice(&length.to_be_bytes());
                frame.extend_from_slice(&ordinal.to_be_bytes());
                frame.extend_from_slice(&fragment);
                let reference = self.immutable(context.object_key, frame.into()).await?;
                Ok::<_, CommitError>(SlotRecoveryPage {
                    object: reference,
                    serialized_bytes: fragment.len() as u64,
                })
            }
        }))
        .buffered(CLOSURE_REQUEST_READS)
        .try_collect::<Vec<_>>()
        .await?;
        let manifest = SlotRecoveryCaptureManifest {
            manifest_version: SLOT_RECOVERY_ARCHIVE_VERSION,
            index: id.clone(),
            point_id: point_id.clone(),
            source_root: source_root.clone(),
            serialized_capture_bytes: serialized,
            pages,
        };
        let bytes = Bytes::from(serde_json::to_vec(&manifest)?);
        if bytes.len() > MAX_CONTROL_BYTES {
            return Err(CommitError::Capacity(
                "recovery capture manifest bytes".into(),
            ));
        }
        let identity = layout::recovery_capture_identity(&point_id, &root_id)?;
        let context =
            layout::slot_archive_path(id, layout::SlotArchiveKind::RecoveryCapture, &identity)?;
        let archive = self.immutable(context.object_key, bytes).await?;
        Ok(SlotRecoveryRecord {
            hold: capture.hold.clone(),
            source_root,
            archive,
            serialized_capture_bytes: serialized,
        })
    }

    pub(super) fn decode_recovery_page(
        body: &[u8],
        ordinal: usize,
        expected_bytes: u64,
    ) -> Result<&[u8]> {
        if body.len() < 16 || body[..8] != *b"S3SRCP01" {
            return Err(CommitError::Corrupt("invalid recovery page header".into()));
        }
        let payload_len = u32::from_be_bytes(body[8..12].try_into().expect("fixed page header"));
        let actual_ordinal =
            u32::from_be_bytes(body[12..16].try_into().expect("fixed page header"));
        let end = 16usize
            .checked_add(payload_len as usize)
            .ok_or_else(|| CommitError::Corrupt("recovery page length overflow".into()))?;
        if end != body.len()
            || u32::try_from(ordinal) != Ok(actual_ordinal)
            || expected_bytes != payload_len as u64
        {
            return Err(CommitError::Corrupt("invalid recovery page payload".into()));
        }
        Ok(&body[16..])
    }

    async fn read_recovery_record(
        &self,
        record: &SlotRecoveryRecord,
    ) -> Result<SlotRecoveryCapture> {
        let id = &record.hold.index;
        let point = &record.hold.point_id;
        let bytes = self.blobs.get(&record.archive).await?;
        if bytes.len() > MAX_CONTROL_BYTES {
            return Err(CommitError::Capacity(
                "recovery capture manifest bytes".into(),
            ));
        }
        let manifest: SlotRecoveryCaptureManifest = serde_json::from_slice(&bytes)
            .map_err(|_| CommitError::Corrupt("invalid recovery capture manifest".into()))?;
        let total = usize::try_from(manifest.serialized_capture_bytes)
            .map_err(|_| CommitError::Capacity("recovery point bytes".into()))?;
        if manifest.manifest_version != SLOT_RECOVERY_ARCHIVE_VERSION
            || manifest.index != *id
            || manifest.point_id != *point
            || manifest.source_root != record.source_root
            || manifest.serialized_capture_bytes != record.serialized_capture_bytes
            || manifest.serialized_capture_bytes == 0
            || manifest.serialized_capture_bytes > SLOT_RECOVERY_CAPTURE_BYTES
            || manifest.pages.len() != total.div_ceil(SLOT_RECOVERY_CAPTURE_PAGE_BYTES)
            || manifest.pages.len() > SLOT_RECOVERY_CAPTURE_PAGES
        {
            return Err(CommitError::Corrupt(
                "invalid recovery capture manifest".into(),
            ));
        }
        let mut declared = 0u64;
        for (index, page) in manifest.pages.iter().enumerate() {
            if page.serialized_bytes == 0
                || page.serialized_bytes > SLOT_RECOVERY_CAPTURE_PAGE_BYTES as u64
                || (index + 1 < manifest.pages.len()
                    && page.serialized_bytes != SLOT_RECOVERY_CAPTURE_PAGE_BYTES as u64)
            {
                return Err(CommitError::Corrupt("invalid recovery page bounds".into()));
            }
            let ordinal = index + 1;
            let identity = layout::recovery_capture_page_identity(
                point,
                &record.source_root.root_id,
                ordinal,
            )?;
            let context =
                layout::slot_archive_path(id, layout::SlotArchiveKind::RecoveryPage, &identity)?;
            slot::validate_immutable_reference(id, &page.object, &context.object_key)
                .map_err(crate::slot_claim::codec)?;
            declared = declared
                .checked_add(page.serialized_bytes)
                .ok_or_else(|| CommitError::Corrupt("recovery capture byte overflow".into()))?;
        }
        if declared != manifest.serialized_capture_bytes {
            return Err(CommitError::Corrupt(
                "recovery capture byte mismatch".into(),
            ));
        }
        let fragments = futures::stream::iter(manifest.pages.clone().into_iter().enumerate().map(
            |(index, page)| async move {
                let bytes = self.blobs.get(&page.object).await?;
                let fragment =
                    Self::decode_recovery_page(&bytes, index + 1, page.serialized_bytes)?;
                Ok::<_, CommitError>(Bytes::copy_from_slice(fragment))
            },
        ))
        .buffered(CLOSURE_REQUEST_READS)
        .try_collect::<Vec<_>>()
        .await?;
        let mut serialized = Vec::with_capacity(total);
        for fragment in fragments {
            serialized.extend_from_slice(&fragment);
        }
        let archive: SlotRecoveryArchive = serde_json::from_slice(&serialized)
            .map_err(|_| CommitError::Corrupt("invalid recovery capture archive".into()))?;
        if serialized.len() as u64 != record.serialized_capture_bytes {
            return Err(CommitError::Corrupt(
                "recovery archive byte accounting".into(),
            ));
        }
        self.reconstruct_recovery_capture(record, archive).await
    }

    fn validate_recovery_capture(
        &self,
        record: &SlotRecoveryRecord,
        capture: &SlotRecoveryCapture,
    ) -> Result<()> {
        let source = &capture.source;
        let schema = &source.lifecycle.current.schema;
        let root =
            source.control.root.as_ref().ok_or_else(|| {
                CommitError::Corrupt("recovery capture lost its source Root".into())
            })?;
        if capture.capture_version != SLOT_RECOVERY_CAPTURE_VERSION
            || capture.hold != record.hold
            || capture.hold.released
            || source.observation_version != SLOT_CLOSURE_OBSERVATION_VERSION
            || source.control.index != record.hold.index
            || source.cut.index != record.hold.index
            || source.control.schema_version != schema.version
            || source.cut.schema_version != schema.version
            || capture.snapshot.current.schema != *schema
            || record.source_root != *root
            || source.lifecycle.revision != root.revision
            || root.revision.checked_add(1) != Some(capture.snapshot.revision)
            || capture.hold.captured_revision != capture.snapshot.revision
            || capture.hold.captured_cursor != capture.snapshot.current.cursor
            || capture.snapshot.current.cursor != source.lifecycle.current.cursor
            || source.resource_closed != capture.hold.resource_retired
            || !source.lifecycle.pending_tickets.is_empty()
        {
            return Err(CommitError::Corrupt(
                "invalid recovery capture identity".into(),
            ));
        }
        self.validate_schema_for_capture(schema)?;
        control::validate_control(&source.control, &record.hold.index, schema)
            .map_err(crate::slot_claim::codec)?;
        let frontier = control::validate_cut(&source.cut, &record.hold.index, schema)
            .map_err(crate::slot_claim::codec)?;
        if source.cut.cut_id != source.control.sealed_cut.cut_id
            || source.cut.compaction_generation != source.control.sealed_cut.compaction_generation
            || frontier.last_sealed_slot != source.control.sealed_cut.terminal_slot
        {
            return Err(CommitError::Corrupt("recovery capture cut mismatch".into()));
        }
        Ok(())
    }

    async fn load_recovery_source(
        &self,
        record: &SlotRecoveryRecord,
        archive: &SlotRecoveryArchive,
    ) -> Result<Loaded> {
        if archive.archive_version != SLOT_RECOVERY_ARCHIVE_VERSION
            || archive.observation_version != SLOT_CLOSURE_OBSERVATION_VERSION
            || archive.hold != record.hold
            || archive.hold.index != record.hold.index
            || archive.control.index != record.hold.index
            || archive.historical_cuts.len() > MAX_CUT_MEMBERS
            || archive.lifecycle.revision != record.source_root.revision
            || archive.lifecycle.current.cursor != archive.hold.captured_cursor
            || archive.control.schema_version != archive.lifecycle.current.schema.version
            || archive.control.root.as_ref() != Some(&record.source_root)
            || record.source_root.revision.checked_add(1) != Some(archive.hold.captured_revision)
        {
            return Err(CommitError::Corrupt("recovery archive identity".into()));
        }
        let id = &record.hold.index;
        self.validate_schema_for_capture(&archive.lifecycle.current.schema)?;
        let encoded =
            control::encode_control(&archive.control, id, &archive.lifecycle.current.schema)
                .map_err(crate::slot_claim::codec)?;
        let key = layout::coordination_context(
            &self.namespace,
            id,
            layout::CoordinationKind::SlotControl,
        )?
        .object_key;
        let control = control::decode_control(
            &encoded,
            &self.namespace,
            id,
            &archive.lifecycle.current.schema,
            &key,
        )
        .map_err(crate::slot_claim::codec)?;
        self.claims.reject_legacy_head(id).await?;
        let selected = self
            .claims
            .decoded_control(id, &archive.lifecycle.current.schema, control)
            .await?;
        self.load_selected(id, selected).await
    }

    async fn reconstruct_recovery_capture(
        &self,
        record: &SlotRecoveryRecord,
        archive: SlotRecoveryArchive,
    ) -> Result<SlotRecoveryCapture> {
        let loaded = self.load_recovery_source(record, &archive).await?;
        let id = &record.hold.index;
        if loaded.state.resource_retirement.is_some() != archive.hold.resource_retired {
            return Err(CommitError::Corrupt("recovery closure state".into()));
        }
        let at_zero = if loaded.state.resource_retirement.is_some() {
            loaded.state.retired_lifecycle_view(id, 0)?
        } else {
            loaded.state.lifecycle_view(id, 0)?
        };
        let witness_ms = archive
            .lifecycle
            .pins
            .iter()
            .map(|pin| pin.token.expires_at_ms)
            .max()
            .map_or_else(
                || {
                    at_zero
                        .pins
                        .iter()
                        .map(|pin| pin.token.expires_at_ms)
                        .max()
                        .unwrap_or(0)
                },
                |expires| expires.saturating_sub(1),
            );
        let expected = if loaded.state.resource_retirement.is_some() {
            loaded.state.retired_lifecycle_view(id, witness_ms)?
        } else {
            loaded.state.lifecycle_view(id, witness_ms)?
        };
        if serde_json::to_vec(&expected)? != serde_json::to_vec(&archive.lifecycle)? {
            return Err(CommitError::Corrupt("recovery lifecycle mismatch".into()));
        }
        let members = control::cut_members(&loaded.selected.cut)
            .iter()
            .filter(|member| matches!(member, CutMember::Data { .. }))
            .collect::<Vec<_>>();
        if archive.requests.len() != members.len() {
            return Err(CommitError::Corrupt("incomplete recovery requests".into()));
        }
        let mut requests = Vec::with_capacity(archive.requests.len());
        let mut historical_cuts = Vec::new();
        let mut historical_bytes = 0usize;
        for (wire, member) in archive.requests.into_iter().zip(members) {
            if wire.member != *member {
                return Err(CommitError::Corrupt("recovery request membership".into()));
            }
            let CutMember::Data {
                object,
                plan,
                disposition,
            } = wire.member
            else {
                unreachable!("members were filtered to data");
            };
            let cut = match &wire.record {
                Some(record) => {
                    if record.plan() != &plan {
                        return Err(CommitError::Corrupt("recovery request plan".into()));
                    }
                    let body = slot::encode_request(record, id, &loaded.state.schema)
                        .map_err(crate::slot_claim::codec)?;
                    let key = layout::request_coordination_context(
                        &self.namespace,
                        id,
                        &record.request_id,
                    )?
                    .object_key;
                    if slot::decode_request(&body, &self.namespace, id, &loaded.state.schema, &key)
                        .map_err(crate::slot_claim::codec)?
                        != *record
                    {
                        return Err(CommitError::Corrupt("recovery request record".into()));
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
                            if slot != &object {
                                return Err(CommitError::Corrupt(
                                    "recovery request slot identity".into(),
                                ));
                            }
                            let expected_proof =
                                if sealed_cut == &loaded.selected.control.sealed_cut {
                                    None
                                } else {
                                    Some(
                                        archive
                                            .historical_cuts
                                            .iter()
                                            .find(|proof| proof.identity == *sealed_cut)
                                            .ok_or_else(|| {
                                                CommitError::Corrupt(
                                                    "missing recovery receipt cut".into(),
                                                )
                                            })?,
                                    )
                                };
                            let cut = self
                                .evidence_cut(
                                    &loaded,
                                    sealed_cut,
                                    &mut historical_cuts,
                                    &mut historical_bytes,
                                )
                                .await?;
                            if expected_proof.is_some_and(|proof| proof.cut != cut) {
                                return Err(CommitError::Corrupt(
                                    "recovery receipt cut differs from its immutable object".into(),
                                ));
                            }
                            self.verify_receipt_cut(&loaded, receipt_plan, slot, sealed_cut, &cut)?;
                            Some(cut)
                        }
                        (RequestDecision::Planned { .. }, DataDisposition::Included) => {
                            return Err(CommitError::Corrupt(
                                "included recovery request is still planned".into(),
                            ));
                        }
                        (RequestDecision::Planned { .. }, DataDisposition::Excluded) => None,
                    }
                }
                None if disposition == DataDisposition::Included => {
                    return Err(CommitError::Corrupt(
                        "included recovery request is missing".into(),
                    ));
                }
                None => None,
            };
            requests.push(SlotRequestEvidence {
                member: CutMember::Data {
                    object,
                    plan,
                    disposition,
                },
                record: wire.record,
                cut,
            });
        }
        if archive.historical_cuts.len() != historical_cuts.len()
            || historical_cuts.iter().zip(&archive.historical_cuts).any(
                |((identity, cut), archived)| {
                    identity != &archived.identity || cut != &archived.cut
                },
            )
        {
            return Err(CommitError::Corrupt(
                "recovery historical cut inventory".into(),
            ));
        }
        let source = SlotClosureObservation {
            observation_version: archive.observation_version,
            control: loaded.selected.control.clone(),
            cut: loaded.selected.cut.clone(),
            lifecycle: archive.lifecycle,
            resource_closed: loaded.state.resource_retirement.is_some(),
            requests,
        };
        let mut snapshot = source.lifecycle.clone();
        snapshot.revision = record.hold.captured_revision;
        let capture = SlotRecoveryCapture {
            capture_version: SLOT_RECOVERY_CAPTURE_VERSION,
            hold: record.hold.clone(),
            source,
            snapshot,
        };
        self.validate_recovery_capture(record, &capture)?;
        Ok(capture)
    }

    fn validate_schema_for_capture(&self, schema: &IndexSchema) -> Result<()> {
        crate::validate_schema(schema)
            .map_err(|_| CommitError::Corrupt("recovery capture schema".into()))
    }

    pub(in super::super) async fn replay_recovery_history(
        &self,
        id: &IndexId,
        projection: &SlotRecoveryProjection,
    ) -> Result<ReplayedRecoveryHistory> {
        let corrupt = || CommitError::Corrupt("invalid recovery release history".into());
        let active_bytes = projection.active.values().try_fold(0u64, |total, record| {
            total
                .checked_add(record.serialized_capture_bytes)
                .ok_or_else(corrupt)
        })?;
        let released_records = projection
            .history_entries
            .checked_sub(projection.active.len() as u64)
            .ok_or_else(corrupt)?;
        let mut expected_entries = released_records;
        let mut expected_bytes = projection
            .history_bytes
            .checked_sub(active_bytes)
            .ok_or_else(corrupt)?;
        let mut cursor = projection.released_history.clone();
        let mut replayed = ReplayedRecoveryHistory::default();
        let max_pages = SLOT_RECOVERY_HISTORY_ENTRIES;
        let mut pages = 0u64;
        while let Some(reference) = cursor {
            if expected_entries == 0 || expected_bytes == 0 || pages >= max_pages {
                return Err(corrupt());
            }
            let context = layout::slot_archive_path(
                id,
                layout::SlotArchiveKind::RecoveryHistory,
                &expected_entries.to_string(),
            )
            .map_err(|_| corrupt())?;
            slot::validate_immutable_reference(id, &reference, &context.object_key)
                .map_err(crate::slot_claim::codec)?;
            let body = self.blobs.get(&reference).await?;
            if body.len() > MAX_CONTROL_BYTES {
                return Err(CommitError::Capacity("recovery history page bytes".into()));
            }
            let page: SlotRecoveryHistoryPage = serde_json::from_slice(&body)
                .map_err(|_| CommitError::Corrupt("invalid recovery history page".into()))?;
            if page.history_version != SLOT_RECOVERY_HISTORY_VERSION
                || page.index != *id
                || page.released_entries != expected_entries
                || page.released_bytes != expected_bytes
                || page.records.is_empty()
                || page.records.len() > SLOT_RECOVERY_HISTORY_PAGE_RECORDS
            {
                return Err(corrupt());
            }
            let mut page_bytes = 0u64;
            for record in &page.records {
                validate_recovery_record(id, record, true)?;
                page_bytes = page_bytes
                    .checked_add(record.serialized_capture_bytes)
                    .ok_or_else(corrupt)?;
                if replayed
                    .released
                    .insert(record.hold.point_id.clone(), record.clone())
                    .is_some()
                {
                    return Err(corrupt());
                }
            }
            let page_entries = u64::try_from(page.records.len()).map_err(|_| corrupt())?;
            let remaining_entries = expected_entries
                .checked_sub(page_entries)
                .ok_or_else(corrupt)?;
            let remaining_bytes = expected_bytes.checked_sub(page_bytes).ok_or_else(corrupt)?;
            if (remaining_entries == 0 && (remaining_bytes != 0 || page.previous.is_some()))
                || (remaining_entries > 0 && (remaining_bytes == 0 || page.previous.is_none()))
            {
                return Err(corrupt());
            }
            if pages == 0 {
                replayed.latest = Some((reference.clone(), page.clone()));
            }
            replayed.pages.push((reference, page.clone()));
            cursor = page.previous;
            expected_entries = remaining_entries;
            expected_bytes = remaining_bytes;
            pages += 1;
        }
        if expected_entries != 0
            || expected_bytes != 0
            || replayed.released.len() as u64 != released_records
            || projection
                .active
                .keys()
                .any(|point| replayed.released.contains_key(point))
        {
            return Err(corrupt());
        }
        Ok(replayed)
    }

    pub(in super::super) async fn read_recovery_record_checked(
        &self,
        record: &SlotRecoveryRecord,
        expected_released: bool,
    ) -> Result<SlotRecoveryCapture> {
        if record.hold.released != expected_released {
            return Err(CommitError::Corrupt(
                "recovery hold release identity".into(),
            ));
        }
        let mut source_record = record.clone();
        source_record.hold.released = false;
        self.read_recovery_record(&source_record).await
    }

    pub(in super::super) async fn read_recovery(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> Result<SlotRecoveryCapture> {
        layout::validate_recovery_point_id(point_id)?;
        let loaded = self.load(id).await?;
        let projection = loaded.recovery.as_ref().ok_or(CommitError::NotFound)?;
        let history = self.replay_recovery_history(id, projection).await?;
        if let Some(record) = projection.active.get(point_id) {
            if history.released.contains_key(point_id) {
                return Err(CommitError::Corrupt(
                    "recovery point is both active and released".into(),
                ));
            }
            return self.read_recovery_record_checked(record, false).await;
        }
        if history.released.contains_key(point_id) {
            Err(CommitError::LeaseExpired)
        } else {
            Err(CommitError::NotFound)
        }
    }

    pub(in super::super) async fn capture_recovery(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> Result<SlotRecoveryCapture> {
        layout::validate_recovery_point_id(point_id)?;
        let guard = self.tenure(id).await;
        tokio::time::timeout(
            Duration::from_secs(30),
            self.capture_recovery_bounded(id, point_id, &guard),
        )
        .await
        .map_err(|_| CommitError::UnknownOutcome)?
    }

    async fn capture_recovery_bounded(
        &self,
        id: &IndexId,
        point_id: &str,
        _guard: &OwnedMutexGuard<()>,
    ) -> Result<SlotRecoveryCapture> {
        if self.collapsed_direct_wal {
            self.flush_collapsed_tail_guarded(id, _guard).await?;
        }
        for _ in 0..CONTEND_ATTEMPTS {
            let mut loaded = self.load(id).await?;
            let history = match loaded.recovery.as_ref() {
                Some(projection) => self.replay_recovery_history(id, projection).await?,
                None => ReplayedRecoveryHistory::default(),
            };
            if let Some(record) = loaded
                .recovery
                .as_ref()
                .and_then(|projection| projection.active.get(point_id))
            {
                if history.released.contains_key(point_id) {
                    return Err(CommitError::Corrupt(
                        "recovery point is both active and released".into(),
                    ));
                }
                return self.read_recovery_record(record).await;
            }
            if history.released.contains_key(point_id) {
                return Err(CommitError::LeaseExpired);
            }
            let source = self.observe_loaded(&loaded).await?;
            if !source.lifecycle.pending_tickets.is_empty() {
                return Err(CommitError::RecoveryProtected);
            }
            let source_root = source.control.root.clone().ok_or(CommitError::NotFound)?;
            let captured_revision = source_root
                .revision
                .checked_add(1)
                .ok_or_else(|| CommitError::Capacity("recovery capture revision".into()))?;
            let mut snapshot = source.lifecycle.clone();
            snapshot.revision = captured_revision;
            let capture = SlotRecoveryCapture {
                capture_version: SLOT_RECOVERY_CAPTURE_VERSION,
                hold: SlotRecoveryHold {
                    point_id: point_id.into(),
                    index: id.clone(),
                    captured_cursor: snapshot.current.cursor,
                    captured_revision,
                    released: false,
                    resource_retired: source.resource_closed,
                },
                source,
                snapshot,
            };
            let payload = serde_json::to_vec(&SlotRecoveryArchive::new(&capture)?)?;
            let payload_bytes = payload.len() as u64;
            let mut projection = loaded.recovery.clone().unwrap_or(SlotRecoveryProjection {
                projection_version: SLOT_RECOVERY_PROJECTION_VERSION,
                active: BTreeMap::new(),
                released_history: None,
                history_entries: 0,
                history_bytes: 0,
            });
            if projection.active.len() >= SLOT_RECOVERY_ACTIVE_HOLDS {
                return Err(CommitError::Capacity("recovery holds".into()));
            }
            let entries = projection
                .history_entries
                .checked_add(1)
                .filter(|entries| *entries <= SLOT_RECOVERY_HISTORY_ENTRIES)
                .ok_or_else(|| CommitError::Capacity("recovery capture history".into()))?;
            let history_bytes = projection
                .history_bytes
                .checked_add(payload_bytes)
                .filter(|bytes| *bytes <= SLOT_RECOVERY_HISTORY_BYTES)
                .ok_or_else(|| CommitError::Capacity("recovery capture history".into()))?;
            let record = self.write_recovery_archive(&capture, payload).await?;
            if projection.active.insert(point_id.into(), record).is_some() {
                return Err(CommitError::IdempotencyConflict);
            }
            projection.history_entries = entries;
            projection.history_bytes = history_bytes;
            loaded.recovery = Some(projection);
            let mut state = loaded.state.clone();
            state.revision = captured_revision;
            state.metadata_format = Some(state.metadata_format.unwrap_or(0).max(5));
            if self.publish(&loaded, state, None, ()).await?.is_some() {
                return Ok(capture);
            }
        }
        Err(CommitError::Capacity(
            "slot recovery control contention".into(),
        ))
    }

    pub(in super::super) async fn release_recovery(
        &self,
        id: &IndexId,
        point_id: &str,
    ) -> Result<()> {
        layout::validate_recovery_point_id(point_id)?;
        let guard = self.tenure(id).await;
        tokio::time::timeout(
            Duration::from_secs(30),
            self.release_recovery_bounded(id, point_id, &guard),
        )
        .await
        .map_err(|_| CommitError::UnknownOutcome)?
    }

    async fn release_recovery_bounded(
        &self,
        id: &IndexId,
        point_id: &str,
        _guard: &OwnedMutexGuard<()>,
    ) -> Result<()> {
        for _ in 0..CONTEND_ATTEMPTS {
            let mut loaded = self.load(id).await?;
            let Some(projection) = loaded.recovery.clone() else {
                return Err(CommitError::NotFound);
            };
            let history = self.replay_recovery_history(id, &projection).await?;
            let Some(record) = projection.active.get(point_id) else {
                if history.released.contains_key(point_id) {
                    return Ok(());
                }
                return Err(CommitError::NotFound);
            };
            if history.released.contains_key(point_id) {
                return Err(CommitError::Corrupt(
                    "recovery point is both active and released".into(),
                ));
            }
            self.read_recovery_record_checked(record, false).await?;
            let mut released = record.clone();
            released.hold.released = true;

            let active_bytes = projection
                .active
                .iter()
                .filter(|(point, _)| point.as_str() != point_id)
                .try_fold(0u64, |total, (_, record)| {
                    total
                        .checked_add(record.serialized_capture_bytes)
                        .ok_or_else(|| CommitError::Capacity("recovery point bytes".into()))
                })?;
            let released_entries = projection
                .history_entries
                .checked_sub(projection.active.len() as u64 - 1)
                .ok_or_else(|| CommitError::Corrupt("recovery release count".into()))?;
            let released_bytes = projection
                .history_bytes
                .checked_sub(active_bytes)
                .ok_or_else(|| CommitError::Corrupt("recovery release bytes".into()))?;
            let mut records = Vec::new();
            let mut previous = None;
            if let Some((reference, page)) = &history.latest {
                if page.records.len() == SLOT_RECOVERY_HISTORY_PAGE_RECORDS {
                    previous = Some(reference.clone());
                } else {
                    // Repack only the incomplete latest page into a new immutable
                    // object. Older complete pages stay linked and immutable.
                    previous = page.previous.clone();
                    records = page.records.clone();
                }
            }
            records.push(released.clone());
            let mut page = SlotRecoveryHistoryPage {
                history_version: SLOT_RECOVERY_HISTORY_VERSION,
                index: id.clone(),
                previous,
                records,
                released_entries,
                released_bytes,
            };
            let mut body = Bytes::from(serde_json::to_vec(&page)?);
            if body.len() > MAX_CONTROL_BYTES {
                // A partial page can reach its byte limit before 64 entries.
                // Retain it as an immutable predecessor instead of repeatedly
                // repacking it into the same oversized candidate forever.
                page.previous = projection.released_history.clone();
                page.records = vec![released];
                body = Bytes::from(serde_json::to_vec(&page)?);
            }
            if body.len() > MAX_CONTROL_BYTES {
                return Err(CommitError::Capacity("recovery history page bytes".into()));
            }
            let context = layout::slot_archive_path(
                id,
                layout::SlotArchiveKind::RecoveryHistory,
                &released_entries.to_string(),
            )?;
            let archive = self.immutable(context.object_key, body).await?;
            let mut projection = projection;
            if projection.active.remove(point_id).is_none() {
                return Err(CommitError::Corrupt(
                    "recovery hold disappeared during release".into(),
                ));
            }
            projection.released_history = Some(archive);
            loaded.recovery = Some(projection);
            let mut state = loaded.state.clone();
            state.revision = state
                .revision
                .checked_add(1)
                .ok_or_else(|| CommitError::Capacity("recovery release revision".into()))?;
            if self.publish(&loaded, state, None, ()).await?.is_some() {
                return Ok(());
            }
        }
        Err(CommitError::Capacity(
            "slot recovery control contention".into(),
        ))
    }

    pub(in super::super) async fn evidence_cut(
        &self,
        loaded: &Loaded,
        identity: &SlotCutIdentity,
        historical: &mut Vec<(SlotCutIdentity, SealedCut)>,
        historical_bytes: &mut usize,
    ) -> Result<SealedCut> {
        if identity == &loaded.selected.control.sealed_cut {
            return Ok(loaded.selected.cut.clone());
        }
        if let Some((_, cut)) = historical.iter().find(|(known, _)| known == identity) {
            return Ok(cut.clone());
        }
        if historical.len() >= MAX_CUT_MEMBERS {
            return Err(CommitError::Capacity(
                "slot closure receipt cut count".into(),
            ));
        }
        let cut = self
            .read_historical_cut(loaded, identity, historical_bytes)
            .await?;
        historical.push((identity.clone(), cut.clone()));
        Ok(cut)
    }

    pub(super) async fn read_historical_cut(
        &self,
        loaded: &Loaded,
        identity: &SlotCutIdentity,
        historical_bytes: &mut usize,
    ) -> Result<SealedCut> {
        Ok(self
            .read_historical_cut_and_frontier(loaded, identity, historical_bytes)
            .await?
            .0)
    }

    pub(super) async fn read_historical_cut_and_frontier(
        &self,
        loaded: &Loaded,
        identity: &SlotCutIdentity,
        historical_bytes: &mut usize,
    ) -> Result<(SealedCut, SlotFrontier)> {
        // An earlier receipt can remain after compaction rather than borrowing
        // the live Root snapshot. Authenticate that exact immutable ancestor.
        root_trace::historical_cut_read(&identity.object.key);
        let body = self.blobs.get(&identity.object).await?;
        *historical_bytes = historical_bytes
            .checked_add(body.len())
            .filter(|total| *total <= MAX_BATCH_BYTES)
            .ok_or(CommitError::Capacity(
                "slot closure receipt cut bytes".into(),
            ))?;
        let (cut, frontier) = control::decode_cut_with_frontier(
            &body,
            &loaded.id,
            &loaded.state.schema,
            &identity.object.key,
        )
        .map_err(crate::slot_claim::codec)?;
        if cut.cut_id != identity.cut_id
            || cut.compaction_generation != identity.compaction_generation
            || frontier.last_sealed_slot != identity.terminal_slot
        {
            return Err(CommitError::Corrupt(
                "request evidence cut identity mismatch".into(),
            ));
        }
        Ok((cut, frontier))
    }

    pub(in super::super) async fn ensure_deletion_allowed(&self, id: &IndexId) -> Result<()> {
        let loaded = self.load(id).await?;
        if loaded.state.resource_retirement.is_some() {
            self.clear_idle_closed_runtime(id).await;
        }
        let Some(projection) = loaded.recovery.as_ref() else {
            return Ok(());
        };
        if !projection.active.is_empty() {
            return Err(CommitError::RecoveryProtected);
        }
        // Released history remains authoritative even with no active holds.
        // A broken or incomplete chain must not silently pass a deletion precheck.
        self.replay_recovery_history(id, projection).await?;
        Ok(())
    }
}
