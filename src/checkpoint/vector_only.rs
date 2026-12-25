//! Incremental canonical checkpoints for vector-only maintenance.
use super::*;

const RECORD_PAGE_COUNT_ERROR: &str = "packed canonical checkpoint page count";
const RECORD_PAGE_UPLOAD_WIDTH: usize = 4;
enum PlannedPage {
    Reuse(ObjectRef, u64),
    Write {
        bytes: Bytes,
        _reservation: super::page_budget::PageReservation,
    },
}

fn encode_for_build_with_limit<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
    pages: &mut Vec<(RecordPageRange, PlannedPage)>,
    budget: &BuildPageBudget,
    max_pages: usize,
) -> Result<()> {
    packed_vectors::encode_pages_emitting(id, schema, cursor, records, |bytes, range| {
        if pages.len() >= max_pages {
            return Err(Error::Capacity(RECORD_PAGE_COUNT_ERROR.into()));
        }
        let reservation = budget.try_reserve(bytes.len())?;
        pages.push((
            range,
            PlannedPage::Write {
                bytes,
                _reservation: reservation,
            },
        ));
        Ok(())
    })
}

pub(crate) struct CentroidBuild {
    pub(crate) cpu: std::sync::Arc<tokio::sync::Semaphore>,
    pub(crate) training_budget: BuildCentroidTrainingBudget,
    pub(crate) encoding: Option<CompactEncoding>,
    pub(crate) local_rerank: bool,
    pub(crate) bundle_profile: Option<BundleProfile>,
    pub(crate) scaled: Option<ScaledBuild>,
    pub(crate) hierarchical_ivf: Option<HierarchicalBuildConfig>,
}

pub(crate) enum ScaledBuild {
    Trained(scaled_flat::ScaledPostings),
    Reused(scaled_flat::ReusablePostings),
}

#[cfg(test)]
pub(crate) async fn save_vector_checkpoint(
    store: &dyn BlobStore,
    id: &IndexId,
    snapshot: &crate::model::Snapshot,
    changed: &BTreeSet<String>,
    upserts: BTreeMap<String, VersionedDocument>,
    budget: &BuildPageBudget,
    centroids: Option<CentroidBuild>,
) -> Result<Option<ObjectRef>> {
    save_vector_checkpoint_with_options(
        store, id, snapshot, changed, upserts, budget, centroids, false,
    )
    .await
}

fn hierarchical_options_match_base(
    base_cp: &Checkpoint,
    base_training: s3v_index::HierarchicalTrainingOptions,
    configured: s3v_index::HierarchicalTrainingOptions,
) -> bool {
    if base_training == configured {
        return true;
    }
    let Some(ranges) = base_cp.record_page_ranges.as_ref() else {
        return false;
    };
    let total_bytes: u64 = ranges.iter().map(|r| r.plaintext_bytes()).sum();
    configured.sized_for_bytes(total_bytes) == base_training
}

fn matching_hierarchical_layout(
    base_cp: &Checkpoint,
    base_dir: &hierarchical_ivf::HierarchicalIvfDirectory,
    schema: &IndexSchema,
    centroids: Option<&CentroidBuild>,
) -> Option<(usize, bool)> {
    let CentroidBuild {
        encoding,
        local_rerank,
        hierarchical_ivf: Some(h_config),
        ..
    } = centroids?
    else {
        return None;
    };
    if !hierarchical_options_match_base(base_cp, base_dir.training, h_config.options) {
        return None;
    }
    let expected_encoding = (*encoding).filter(|e| {
        matches!(
            e,
            CompactEncoding::Int8
                | CompactEncoding::RaBitQ
                | CompactEncoding::ExRaBitQ2
                | CompactEncoding::ExRaBitQ4
        ) && e.supported(schema)
    });
    let expected_local_rerank = expected_encoding.is_some() && *local_rerank;
    let expected_columnar_rerank = expected_local_rerank
        .then_some(h_config.columnar_rerank)
        .flatten();
    (base_dir.compact_encoding == expected_encoding
        && base_dir.local_rerank == expected_local_rerank
        && base_dir.columnar_rerank == expected_columnar_rerank)
        .then_some((h_config.max_l1_delta_segments, expected_local_rerank))
}

fn matching_incremental_l1_base(
    base_cp: &Checkpoint,
    base_dir: &hierarchical_ivf::HierarchicalIvfDirectory,
    schema: &IndexSchema,
    centroids: Option<&CentroidBuild>,
) -> bool {
    matching_hierarchical_layout(base_cp, base_dir, schema, centroids)
        .is_some_and(|(_, local_rerank)| local_rerank && base_dir.local_rerank)
}

/// Minimum total tombstones across existing L1 deltas and the incoming batch to
/// consolidate unconditionally instead of appending another delta segment.
const DELTA_VACUUM_MIN_TOMBSTONES: u64 = 64;
/// Minimum total tombstones required before applying the density ratio gate, so
/// small delete churn (e.g. 1-7 docs) still uses cheap L1 delta segments.
const DELTA_VACUUM_DENSITY_MIN_TOMBSTONES: u64 = 8;

/// Returns `true` when existing L1 delta tombstones plus incoming deletes are
/// strictly denser than 50% or numerous enough that consolidating into
/// canonical/L1 storage is preferable to appending another delta segment.
/// Strict `>` avoids triggering full rebuilds on balanced 50%-delete
/// steady-state fixed-size churn (e.g., 8 upserts + 8 deletes).
fn assess_delta_tombstone_vacuum(
    existing_deltas: &[delta_segments::DeltaSegmentRef],
    incoming_upserts: usize,
    incoming_changed: usize,
) -> bool {
    let incoming_deletes =
        u64::try_from(incoming_changed.saturating_sub(incoming_upserts)).unwrap_or(u64::MAX);
    if existing_deltas.is_empty() && incoming_deletes == 0 {
        return false;
    }
    let incoming_upserts = u64::try_from(incoming_upserts).unwrap_or(u64::MAX);
    let mut delta_records = 0_u64;
    let mut delta_tombstones = 0_u64;
    for seg in existing_deltas {
        delta_records = delta_records.saturating_add(seg.record_count);
        delta_tombstones = delta_tombstones.saturating_add(seg.tombstone_count);
    }
    let total_tombstones = delta_tombstones.saturating_add(incoming_deletes);
    if total_tombstones >= DELTA_VACUUM_MIN_TOMBSTONES {
        return true;
    }
    let total_mutations = delta_records
        .saturating_add(delta_tombstones)
        .saturating_add(incoming_upserts)
        .saturating_add(incoming_deletes);
    total_tombstones >= DELTA_VACUUM_DENSITY_MIN_TOMBSTONES
        && u128::from(total_tombstones) * 2 > u128::from(total_mutations)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckpointBuildMode {
    DeltaSegment,
    IncrementalL1,
    HierarchicalFull,
    ScaledFlatReused,
    ScaledFlatTrained,
    CentroidBlocks,
    PackedOnly,
    LegacyFull,
}

impl CheckpointBuildMode {
    pub(crate) const fn as_label(self) -> &'static str {
        match self {
            Self::DeltaSegment => "delta_segment",
            Self::IncrementalL1 => "incremental_l1",
            Self::HierarchicalFull => "hierarchical_full",
            Self::ScaledFlatReused => "scaled_flat_reused",
            Self::ScaledFlatTrained => "scaled_flat_trained",
            Self::CentroidBlocks => "centroid_blocks",
            Self::PackedOnly => "packed_only",
            Self::LegacyFull => "legacy_full",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IncrementalFallbackReason {
    None,
    NoBaseManifest,
    HasNewText,
    BaseHasLexicalPack,
    NonTreeBase,
    ConfigMismatch,
    DeltaLimitReached,
    DeltasDisabled,
    DeltaOverflow,
    TombstoneVacuum,
    TooManyAffectedL0s,
    MissingRemovedKey,
    PartitionEmptied,
    BaseIneligible,
    EncodingCapacity,
    NoRecordPageRanges,
    NonVectorOnly,
}

impl IncrementalFallbackReason {
    pub(crate) const fn as_label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::NoBaseManifest => "no_base_manifest",
            Self::HasNewText => "has_new_text",
            Self::BaseHasLexicalPack => "base_has_lexical_pack",
            Self::NonTreeBase => "non_tree_base",
            Self::ConfigMismatch => "config_mismatch",
            Self::DeltaLimitReached => "delta_limit_reached",
            Self::DeltasDisabled => "deltas_disabled",
            Self::DeltaOverflow => "delta_overflow",
            Self::TombstoneVacuum => "tombstone_vacuum",
            Self::TooManyAffectedL0s => "too_many_affected_l0s",
            Self::MissingRemovedKey => "missing_removed_key",
            Self::PartitionEmptied => "partition_emptied",
            Self::BaseIneligible => "base_ineligible",
            Self::EncodingCapacity => "encoding_capacity",
            Self::NoRecordPageRanges => "no_record_page_ranges",
            Self::NonVectorOnly => "non_vector_only",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CheckpointBuildOutcome {
    pub(crate) object: ObjectRef,
    pub(crate) mode: CheckpointBuildMode,
    /// Fallback reason reported for the executed build path (preserved for existing metrics).
    pub(crate) fallback_reason: IncrementalFallbackReason,
    /// Reason the cheap L1 delta-segment path was skipped before hierarchical IVF ran.
    pub(crate) delta_skip_reason: IncrementalFallbackReason,
}

#[derive(Clone, Debug)]
pub(crate) enum VectorCheckpointOutcome {
    Built(CheckpointBuildOutcome),
    Skipped(IncrementalFallbackReason),
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn save_vector_checkpoint_with_options(
    store: &dyn BlobStore,
    id: &IndexId,
    snapshot: &crate::model::Snapshot,
    changed: &BTreeSet<String>,
    upserts: BTreeMap<String, VersionedDocument>,
    budget: &BuildPageBudget,
    centroids: Option<CentroidBuild>,
    tree_manifest: bool,
) -> Result<Option<ObjectRef>> {
    match save_vector_checkpoint_with_options_observed(
        store,
        id,
        snapshot,
        changed,
        upserts,
        budget,
        centroids,
        tree_manifest,
    )
    .await?
    {
        VectorCheckpointOutcome::Built(outcome) => Ok(Some(outcome.object)),
        VectorCheckpointOutcome::Skipped(_) => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn save_vector_checkpoint_with_options_observed(
    store: &dyn BlobStore,
    id: &IndexId,
    snapshot: &crate::model::Snapshot,
    changed: &BTreeSet<String>,
    mut upserts: BTreeMap<String, VersionedDocument>,
    budget: &BuildPageBudget,
    centroids: Option<CentroidBuild>,
    tree_manifest: bool,
) -> Result<VectorCheckpointOutcome> {
    let schema = &snapshot.schema;
    let cursor = snapshot.cursor;
    let prefix = new_prefix(id);
    let plan_time = crate::read_trace::phase("checkpoint_plan_pages");
    let has_new_text = upserts.values().any(|doc| doc.document.text.is_some());
    let base_checkpoint = match &snapshot.manifest {
        Some(base) => {
            Some(read_manifest(store, id, schema, base.indexed_through, &base.object).await?)
        }
        None => None,
    };
    let base_has_lexical_pack = base_checkpoint.as_ref().is_some_and(|checkpoint| {
        checkpoint.lexical_pack.is_some()
            || checkpoint
                .lexical_packs
                .as_ref()
                .is_some_and(|packs| !packs.is_empty())
    });

    let allow_text_deltas = centroids
        .as_ref()
        .and_then(|c| c.hierarchical_ivf.as_ref())
        .is_some_and(|h| h.allow_text_delta_segments);
    let first_text_transition = has_new_text && !base_has_lexical_pack;
    let blocked_by_lexical_base = base_has_lexical_pack && !allow_text_deltas;
    let mut delta_skip_reason = if snapshot.manifest.is_none() {
        IncrementalFallbackReason::NoBaseManifest
    } else if first_text_transition {
        IncrementalFallbackReason::HasNewText
    } else if blocked_by_lexical_base {
        IncrementalFallbackReason::BaseHasLexicalPack
    } else {
        IncrementalFallbackReason::None
    };

    if !first_text_transition
        && !blocked_by_lexical_base
        && let (Some(base), Some(base_cp)) = (&snapshot.manifest, &base_checkpoint)
    {
        if base_cp.format_version != TREE_MANIFEST_VERSION
            || base_cp.record_directory.is_none()
            || base_cp.hierarchical_ivf.is_none()
        {
            delta_skip_reason = IncrementalFallbackReason::NonTreeBase;
        } else if base.indexed_through >= cursor {
            delta_skip_reason = IncrementalFallbackReason::BaseIneligible;
        } else if let Some(base_dir) = &base_cp.hierarchical_ivf {
            match matching_hierarchical_layout(base_cp, base_dir, schema, centroids.as_ref()) {
                None => {
                    delta_skip_reason = IncrementalFallbackReason::ConfigMismatch;
                }
                Some((0, _)) => {
                    delta_skip_reason = IncrementalFallbackReason::DeltasDisabled;
                }
                Some((max_deltas, _)) => {
                    let max_allowed = max_deltas.min(s3v_format::layout::MAX_L1_DELTA_SEGMENTS);
                    let existing_deltas = base_cp.delta_segments.as_deref().unwrap_or(&[]);
                    if existing_deltas.len() >= max_allowed {
                        delta_skip_reason = IncrementalFallbackReason::DeltaLimitReached;
                    } else if assess_delta_tombstone_vacuum(
                        existing_deltas,
                        upserts.len(),
                        changed.len(),
                    ) {
                        delta_skip_reason = IncrementalFallbackReason::TombstoneVacuum;
                    } else {
                        match super::delta_segments::build_and_upload_delta_segment(
                            store,
                            id,
                            schema,
                            &prefix,
                            existing_deltas.len(),
                            base.indexed_through,
                            cursor,
                            changed,
                            &upserts,
                            budget,
                        )
                        .await?
                        {
                            super::delta_segments::DeltaSegmentOutcome::Built(new_seg) => {
                                let mut next_deltas = existing_deltas.to_vec();
                                next_deltas.push(new_seg);
                                // Incremental rewrites can leave L1 partitions under newer prefixes than the
                                // base L0 centers while regenerating the sidecar at the incremental prefix.
                                // Delta checkpoints clone the directory without regenerating the sidecar, so
                                // omit it when prefixes are mixed instead of failing prefix validation.
                                let mut delta_dir = base_dir.clone();
                                if delta_dir.l0_filter_hints.is_some()
                                    && !delta_dir.has_uniform_sidecar_prefix()
                                {
                                    delta_dir.l0_filter_hints = None;
                                }
                                let mut delta_manifest = Checkpoint {
                                    format_version: TREE_MANIFEST_VERSION,
                                    index: id.clone(),
                                    schema: schema.clone(),
                                    indexed_through: cursor,
                                    records_pages: vec![],
                                    record_page_ranges: None,
                                    page_watermarks: None,
                                    text_files: vec![],
                                    centroids: None,
                                    scaled_flat: None,
                                    lexical_pack: None,
                                    record_directory: base_cp.record_directory.clone(),
                                    centroid_directory: None,
                                    lexical_packs: base_cp.lexical_packs.clone(),
                                    hierarchical_ivf: Some(delta_dir),
                                    delta_segments: Some(next_deltas),
                                    l0_centers_cache: None,
                                };
                                tree_manifest::validate_root_shape(
                                    &delta_manifest,
                                    id,
                                    schema,
                                    cursor,
                                    &prefix,
                                )?;
                                match encode_manifest_within_limit(&mut delta_manifest) {
                                    Ok(bytes) => {
                                        let key = format!("{prefix}/manifest");
                                        let manifest = store.put(&key, Bytes::from(bytes)).await?;
                                        checked_reference(&manifest, &key)?;
                                        return Ok(VectorCheckpointOutcome::Built(
                                            CheckpointBuildOutcome {
                                                object: manifest,
                                                mode: CheckpointBuildMode::DeltaSegment,
                                                fallback_reason: IncrementalFallbackReason::None,
                                                delta_skip_reason: IncrementalFallbackReason::None,
                                            },
                                        ));
                                    }
                                    Err(Error::Capacity(_)) => {
                                        delta_skip_reason =
                                            IncrementalFallbackReason::DeltaOverflow;
                                    }
                                    Err(err) => return Err(err),
                                }
                            }
                            super::delta_segments::DeltaSegmentOutcome::Skipped(reason) => {
                                delta_skip_reason = reason;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut effective_changed: Option<BTreeSet<String>> = None;
    if let Some(base_cp) = &base_checkpoint
        && let Some(existing_deltas) = &base_cp.delta_segments
    {
        let (delta_tombstones, mut merged_upserts) =
            super::delta_segments::load_delta_overlay(store, id, schema, existing_deltas).await?;
        let mut combined_changed: BTreeSet<String> = changed.clone();
        combined_changed.extend(delta_tombstones);
        combined_changed.extend(merged_upserts.keys().cloned());
        for key in changed {
            if !upserts.contains_key(key) {
                merged_upserts.remove(key);
            }
        }
        merged_upserts.extend(upserts);
        upserts = merged_upserts;
        effective_changed = Some(combined_changed);
    }
    let changed = effective_changed.as_ref().unwrap_or(changed);

    #[cfg(feature = "lexical-search")]
    let track_lexical = has_new_text || base_has_lexical_pack;
    let collect_incremental_l1 = base_checkpoint.as_ref().is_some_and(|base_cp| {
        base_cp.hierarchical_ivf.as_ref().is_some_and(|base_dir| {
            matching_incremental_l1_base(base_cp, base_dir, schema, centroids.as_ref())
        })
    });
    let mut old_vectors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut new_docs: BTreeMap<String, VersionedDocument> = BTreeMap::new();
    #[cfg(feature = "lexical-search")]
    let wal_upserts_snapshot: Option<BTreeMap<String, crate::text::LexicalDoc>> = track_lexical
        .then(|| {
            upserts
                .iter()
                .map(|(k, r)| {
                    (
                        k.clone(),
                        crate::text::LexicalDoc {
                            key: r.document.key.clone(),
                            sequence: r.sequence,
                            metadata: r.document.metadata.clone(),
                            text: r.document.text.clone(),
                        },
                    )
                })
                .collect()
        });
    let mut any_reused_page = false;
    #[cfg(feature = "lexical-search")]
    let mut full_live_records: BTreeMap<String, VersionedDocument> = BTreeMap::new();
    let mut pages = Vec::new();
    if let (Some(base), Some(checkpoint)) = (&snapshot.manifest, &base_checkpoint) {
        let Some(ranges) = &checkpoint.record_page_ranges else {
            return Ok(VectorCheckpointOutcome::Skipped(
                IncrementalFallbackReason::NoRecordPageRanges,
            ));
        };
        let mut keys = changed.iter().peekable();
        for (ordinal, range) in ranges.iter().enumerate() {
            // Use the same open-ended last interval as reusable checkpoints.
            let end = (ordinal + 1 < ranges.len()).then_some(range.last());
            let affected: Vec<_> = std::iter::from_fn(|| {
                keys.next_if(|key| end.is_none_or(|end| key.as_str() <= end))
            })
            .filter(|key| {
                upserts.contains_key(*key)
                    || (range.first() <= key.as_str() && key.as_str() <= range.last())
            })
            .collect();
            if affected.is_empty() {
                any_reused_page = true;
                #[cfg(feature = "lexical-search")]
                full_live_records.clear();
                let watermark = checkpoint
                    .page_watermarks
                    .as_ref()
                    .map_or(base.indexed_through, |watermarks| watermarks[ordinal]);
                pages.push((
                    range.clone(),
                    PlannedPage::Reuse(checkpoint.records_pages[ordinal].clone(), watermark),
                ));
                continue;
            }
            let (mut records, _) = read_record_pages(
                store,
                id,
                schema,
                base.indexed_through,
                checkpoint,
                RecordSelection::Ordinal(ordinal),
            )
            .await?;
            for key in affected {
                if collect_incremental_l1 && let Some(old_record) = records.get(key) {
                    old_vectors.insert(key.clone(), old_record.document.vector.clone());
                }
                if let Some(record) = upserts.remove(key) {
                    if collect_incremental_l1 {
                        new_docs.insert(key.clone(), record.clone());
                    }
                    records.insert(key.clone(), record);
                } else {
                    records.remove(key);
                }
            }
            #[cfg(feature = "lexical-search")]
            if track_lexical && !any_reused_page {
                for (key, record) in &records {
                    full_live_records.insert(key.clone(), record.clone());
                }
            }
            let previous_page_count = pages.len();
            match encode_for_build_with_limit(
                id,
                schema,
                cursor,
                records.values(),
                &mut pages,
                budget,
                s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES,
            ) {
                Ok(()) => {}
                Err(error) if matches!(&error, Error::Capacity(message) if message == RECORD_PAGE_COUNT_ERROR) =>
                {
                    return Err(error);
                }
                Err(error) if BuildPageBudget::is_budget_error(&error) => return Err(error),
                Err(Error::Capacity(_)) => {
                    pages.truncate(previous_page_count);
                    return Ok(VectorCheckpointOutcome::Skipped(
                        IncrementalFallbackReason::EncodingCapacity,
                    ));
                }
                Err(error) => return Err(error),
            }
        }
    }
    // No base pages means every live record comes from the committed tail.
    if !upserts.is_empty() {
        if collect_incremental_l1 {
            for (key, record) in &upserts {
                new_docs.insert(key.clone(), record.clone());
            }
        }
        #[cfg(feature = "lexical-search")]
        if track_lexical && !any_reused_page {
            for (key, record) in &upserts {
                full_live_records.insert(key.clone(), record.clone());
            }
        }
        encode_for_build_with_limit(
            id,
            schema,
            cursor,
            upserts.values(),
            &mut pages,
            budget,
            s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES,
        )?;
    }
    if pages.len() > s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES {
        return Err(Error::Capacity(RECORD_PAGE_COUNT_ERROR.into()));
    }

    drop(plan_time);
    let page_writes = crate::read_trace::phase("checkpoint_write_pages");
    let page_count = pages.len();
    let mut records_pages = vec![None; page_count];
    let mut record_page_ranges = Vec::with_capacity(page_count);
    let mut page_watermarks = Vec::with_capacity(page_count);
    let mut uploads = Vec::new();
    for (ordinal, (range, page)) in pages.into_iter().enumerate() {
        record_page_ranges.push(range);
        match page {
            PlannedPage::Reuse(reference, watermark) => {
                records_pages[ordinal] = Some(reference);
                page_watermarks.push(watermark);
            }
            PlannedPage::Write {
                bytes,
                _reservation,
            } => {
                page_watermarks.push(cursor);
                uploads.push((ordinal, bytes, _reservation));
            }
        }
    }
    let uploaded: Vec<(usize, ObjectRef)> = {
        use futures::{StreamExt, TryStreamExt};
        futures::stream::iter(uploads)
            .map(|(ordinal, bytes, _reservation)| {
                let prefix = &prefix;
                async move {
                    // Keep the exact page charge through the borrowed upload future.
                    let key = format!("{prefix}/packed-records/{ordinal}");
                    let reference = store.put(&key, bytes).await?;
                    checked_reference(&reference, &key)?;
                    drop(_reservation);
                    Ok::<_, Error>((ordinal, reference))
                }
            })
            .buffered(RECORD_PAGE_UPLOAD_WIDTH)
            .try_collect()
            .await?
    };
    for (ordinal, reference) in uploaded {
        records_pages[ordinal] = Some(reference);
    }
    let records_pages = records_pages
        .into_iter()
        .map(|entry| entry.expect("every record page is reused or uploaded"))
        .collect();
    let mut checkpoint = Checkpoint {
        format_version: FILTERED_PACKED_MANIFEST_VERSION,
        index: id.clone(),
        schema: schema.clone(),
        indexed_through: cursor,
        records_pages,
        record_page_ranges: Some(record_page_ranges),
        page_watermarks: Some(page_watermarks),
        text_files: vec![],
        centroids: None,
        scaled_flat: None,
        lexical_pack: None,
        record_directory: None,
        centroid_directory: None,
        lexical_packs: None,
        hierarchical_ivf: None,
        delta_segments: None,
        l0_centers_cache: None,
    };
    drop(page_writes);
    #[cfg(feature = "lexical-search")]
    let mut centroid_records_for_lexical: Option<BTreeMap<String, VersionedDocument>> = None;
    let mut build_mode = CheckpointBuildMode::PackedOnly;
    let mut fallback_reason = IncrementalFallbackReason::None;
    #[cfg(not(feature = "lexical-search"))]
    let _ = any_reused_page;
    if let Some(CentroidBuild {
        cpu,
        encoding,
        local_rerank,
        hierarchical_ivf: Some(config),
        ..
    }) = centroids
    {
        let _upload = crate::read_trace::phase("checkpoint_write_postings");
        let incremental_outcome = if snapshot.manifest.is_none() {
            hierarchical_ivf::IncrementalL1Outcome::Fallback(
                IncrementalFallbackReason::NoBaseManifest,
            )
        } else if let (Some(base), Some(base_cp)) = (&snapshot.manifest, &base_checkpoint) {
            if let Some(base_dir) = &base_cp.hierarchical_ivf {
                if !collect_incremental_l1 {
                    hierarchical_ivf::IncrementalL1Outcome::Fallback(
                        IncrementalFallbackReason::ConfigMismatch,
                    )
                } else if old_vectors.is_empty() && new_docs.is_empty() {
                    hierarchical_ivf::IncrementalL1Outcome::Fallback(
                        IncrementalFallbackReason::BaseIneligible,
                    )
                } else {
                    let base_watermark = base_cp
                        .delta_segments
                        .as_deref()
                        .and_then(|d| d.first())
                        .map_or(base.indexed_through, |d| d.base_through);
                    hierarchical_ivf::apply_incremental_l1_updates(
                        store,
                        id,
                        schema,
                        cursor,
                        base_watermark,
                        &prefix,
                        base_dir,
                        cpu.clone(),
                        old_vectors,
                        new_docs,
                    )
                    .await?
                }
            } else {
                hierarchical_ivf::IncrementalL1Outcome::Fallback(
                    IncrementalFallbackReason::NonTreeBase,
                )
            }
        } else {
            hierarchical_ivf::IncrementalL1Outcome::Fallback(
                IncrementalFallbackReason::NoBaseManifest,
            )
        };
        let (was_incremental, built) = match incremental_outcome {
            hierarchical_ivf::IncrementalL1Outcome::Applied(result) => {
                fallback_reason = delta_skip_reason;
                (true, Some(*result))
            }
            hierarchical_ivf::IncrementalL1Outcome::Fallback(reason) => {
                fallback_reason = reason;
                let res = hierarchical_ivf::build_hierarchical_ivf(
                    store,
                    id,
                    schema,
                    cursor,
                    &prefix,
                    &checkpoint,
                    cpu,
                    encoding,
                    local_rerank,
                    config,
                )
                .await?;
                (false, res)
            }
        };
        if let Some((directory, l0_centers)) = built {
            build_mode = if was_incremental {
                CheckpointBuildMode::IncrementalL1
            } else {
                CheckpointBuildMode::HierarchicalFull
            };
            checkpoint.format_version = TREE_MANIFEST_VERSION;
            checkpoint.hierarchical_ivf = Some(directory);
            checkpoint.l0_centers_cache = Some(l0_centers);
        }
    } else if let Some(CentroidBuild {
        encoding,
        local_rerank,
        scaled: Some(scaled),
        ..
    }) = centroids
    {
        let _upload = crate::read_trace::phase("checkpoint_write_postings");
        let canonical_pages = checkpoint.records_pages.len();
        let (clusters, directory) = match scaled {
            ScaledBuild::Trained(postings) => {
                build_mode = CheckpointBuildMode::ScaledFlatTrained;
                match encoding {
                    Some(
                        encoding @ (CompactEncoding::Int8
                        | CompactEncoding::RaBitQ
                        | CompactEncoding::ExRaBitQ2
                        | CompactEncoding::ExRaBitQ4),
                    ) => {
                        postings
                            .upload_compact(
                                store,
                                id,
                                schema,
                                cursor,
                                &prefix,
                                canonical_pages,
                                encoding,
                                local_rerank,
                                checkpoint.record_page_ranges.as_deref(),
                            )
                            .await?
                    }
                    _ => postings.upload(store, &prefix, canonical_pages).await?,
                }
            }
            ScaledBuild::Reused(postings) => {
                build_mode = CheckpointBuildMode::ScaledFlatReused;
                postings.upload(store, &prefix, canonical_pages).await?
            }
        };
        checkpoint.format_version = if directory.has_reused_scopes() {
            REUSED_SCALED_FLAT_MANIFEST_VERSION
        } else {
            SCALED_FLAT_MANIFEST_VERSION
        };
        checkpoint.centroids = Some(clusters);
        checkpoint.scaled_flat = Some(directory);
    } else if let Some(CentroidBuild {
        cpu,
        training_budget,
        encoding: compact,
        local_rerank,
        bundle_profile,
        scaled: None,
        hierarchical_ivf: None,
    }) = centroids
        && (schema.dimension <= 256 || compact.is_some_and(|e| e.supported(schema)))
    {
        let (records, _) = crate::read_trace::time(
            "checkpoint_centroid_source",
            read_record_pages(store, id, schema, cursor, &checkpoint, RecordSelection::All),
        )
        .await?;
        #[cfg(feature = "lexical-search")]
        if track_lexical && any_reused_page {
            centroid_records_for_lexical = Some(records.clone());
        }
        let centroid_plan = crate::read_trace::phase("checkpoint_plan_postings");
        let permit = cpu
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("CPU operations".into()))?;
        let permit = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
            permit,
            "checkpoint_centroids",
            || "checkpoint_build",
        );
        let (build_id, build_schema) = (id.clone(), schema.clone());
        let encoding = compact.filter(|encoding| encoding.supported(schema));
        let (returned, planned) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let is_eligible = encoding.map_or_else(
                || centroid_blocks::eligible(&build_schema, records.len()),
                |e| centroid_blocks::eligible_for_compact(&build_schema, records.len(), e),
            );
            let reservation = is_eligible
                .then(|| training_budget.reserve_worker(records.len(), build_schema.dimension))
                .transpose()?;
            let planned = match encoding {
                Some(encoding) => centroid_blocks::plan_compact(
                    &checkpoint,
                    encoding,
                    local_rerank,
                    bundle_profile.is_some(),
                    &records,
                ),
                None => centroid_blocks::plan_packed(&build_id, &build_schema, cursor, &records),
            };
            #[cfg(test)]
            let planned = training_budget.complete_worker_for_test(planned);
            drop(reservation);
            #[cfg(test)]
            training_budget.after_reservation_for_test();
            planned.map(|planned| (checkpoint, planned))
        })
        .await
        .map_err(|_| Error::Dependency("packed centroid build failed".into()))??;
        drop(centroid_plan);
        checkpoint = returned;
        if let Some(planned) = planned {
            let _upload = crate::read_trace::phase("checkpoint_write_postings");
            let kind = if encoding.is_some() {
                checkpoint.format_version = if bundle_profile.is_some() {
                    CANDIDATE_BUNDLE_MANIFEST_VERSION
                } else if local_rerank {
                    LOCAL_RERANK_MANIFEST_VERSION
                } else {
                    COMPACT_PACKED_MANIFEST_VERSION
                };
                "compact-centroids"
            } else {
                "packed-centroids"
            };
            let upload = centroid_blocks::upload(
                store,
                &prefix,
                kind,
                encoding,
                bundle_profile.filter(|_| encoding.is_some()),
                planned,
            );
            #[cfg(test)]
            let upload = crate::read_trace::posting_uploads::measure(upload);
            checkpoint.centroids = Some(upload.await?);
            build_mode = CheckpointBuildMode::CentroidBlocks;
        }
    }
    #[cfg(feature = "lexical-search")]
    let mut built_lexical: Vec<BuiltLexicalShard> = Vec::new();
    #[cfg(feature = "lexical-search")]
    if track_lexical {
        enum LexicalBuildSource {
            Records(BTreeMap<String, VersionedDocument>),
            BasePacks {
                packs: Vec<(Vec<crate::text::LexicalMember>, u64, TextArchive)>,
                changed: BTreeSet<String>,
                upserts: BTreeMap<String, crate::text::LexicalDoc>,
            },
        }
        let build_source = if !any_reused_page {
            full_live_records
                .values()
                .any(|doc| doc.document.text.is_some())
                .then_some(LexicalBuildSource::Records(full_live_records))
        } else if let Some(records) = centroid_records_for_lexical {
            records
                .values()
                .any(|doc| doc.document.text.is_some())
                .then_some(LexicalBuildSource::Records(records))
        } else if base_has_lexical_pack
            && let Some(base) = &snapshot.manifest
            && let Some(packs) =
                load_lexical_checkpoint_packs(store, id, schema, base.indexed_through, &base.object)
                    .await?
        {
            Some(LexicalBuildSource::BasePacks {
                packs,
                changed: changed.clone(),
                upserts: wal_upserts_snapshot.unwrap_or_default(),
            })
        } else if has_new_text && checkpoint.hierarchical_ivf.is_some() {
            // One-time transition from a vector-only hierarchical base with reused record pages
            // to a lexical-bearing checkpoint: load all live records so no existing text is lost
            // and subsequent incremental L1 checkpoints update lexical packs without re-scanning.
            let (records, _) = crate::read_trace::time(
                "checkpoint_lexical_source",
                read_record_pages(store, id, schema, cursor, &checkpoint, RecordSelection::All),
            )
            .await?;
            records
                .values()
                .any(|doc| doc.document.text.is_some())
                .then_some(LexicalBuildSource::Records(records))
        } else {
            None
        };

        if let Some(source) = build_source {
            let build_schema = schema.clone();
            built_lexical = tokio::task::spawn_blocking(move || match source {
                LexicalBuildSource::Records(records) => {
                    let entries: Vec<_> = records.into_iter().collect();
                    shard_and_build_lexical(
                        &entries,
                        |key, record| {
                            key.len()
                                + record.document.text.as_deref().map_or(0, str::len)
                                + record.document.metadata.len() * 64
                                + 128
                        },
                        &|shard| crate::text::TextIndex::build(&build_schema, shard),
                    )
                }
                LexicalBuildSource::BasePacks {
                    packs,
                    changed,
                    mut upserts,
                } => {
                    let mut docs = BTreeMap::new();
                    for (members, total_tokens, archive) in packs {
                        let base_index = crate::text::TextIndex::open_from_members(
                            &build_schema,
                            members,
                            total_tokens,
                            &archive,
                        )?;
                        docs.extend(base_index.export_lexical_docs()?);
                    }
                    for key in changed {
                        if let Some(doc) = upserts.remove(&key) {
                            docs.insert(key, doc);
                        } else {
                            docs.remove(&key);
                        }
                    }
                    for (key, doc) in upserts {
                        docs.insert(key, doc);
                    }
                    if !docs.values().any(|doc| doc.text.is_some()) {
                        return Ok(Vec::new());
                    }
                    let entries: Vec<_> = docs.into_iter().collect();
                    shard_and_build_lexical(
                        &entries,
                        |key, doc| {
                            key.len()
                                + doc.text.as_deref().map_or(0, str::len)
                                + doc.metadata.len() * 64
                                + 128
                        },
                        &|shard| {
                            crate::text::TextIndex::build_from_lexical_docs(&build_schema, shard)
                        },
                    )
                }
            })
            .await
            .map_err(|_| Error::Dependency("lexical checkpoint pack build failed".into()))??;
        }
    }

    let mut promote_to_tree = tree_manifest
        || checkpoint.records_pages.len() > MAX_PACKED_RECORD_PAGES
        || checkpoint.hierarchical_ivf.is_some();
    #[cfg(feature = "lexical-search")]
    if built_lexical.len() > 1 {
        promote_to_tree = true;
    }
    if !promote_to_tree {
        let mut probe = checkpoint.clone();
        strip_optional_manifest_hints(&mut probe);
        #[cfg(feature = "lexical-search")]
        let lexical_reserve = built_lexical
            .first()
            .map_or(0, |shard| shard.archive.files.len() * 320 + 2048);
        #[cfg(not(feature = "lexical-search"))]
        let lexical_reserve = 0usize;
        if serde_json::to_vec(&probe)?.len() + lexical_reserve > MAX_BATCH_BYTES {
            promote_to_tree = true;
        }
    }

    #[cfg(feature = "lexical-search")]
    if !built_lexical.is_empty() {
        if promote_to_tree {
            let mut shard_packs = Vec::with_capacity(built_lexical.len());
            for (shard_idx, built) in built_lexical.into_iter().enumerate() {
                let pack = upload_lexical_shard(
                    store,
                    &prefix,
                    &format!("lexical/packs/{shard_idx}"),
                    built,
                )
                .await?;
                shard_packs.push(tree_manifest::LexicalShardPack {
                    shard: shard_idx,
                    pack,
                });
            }
            checkpoint.lexical_packs = Some(shard_packs);
        } else {
            let built = built_lexical
                .into_iter()
                .next()
                .expect("single lexical shard");
            checkpoint.lexical_pack =
                Some(upload_lexical_shard(store, &prefix, "lexical", built).await?);
        }
    }

    let _manifest = crate::read_trace::phase("checkpoint_write_manifest");
    if promote_to_tree {
        checkpoint.format_version = TREE_MANIFEST_VERSION;
        validate_checkpoint(&checkpoint, id, schema, cursor, &prefix)?;
        tree_manifest::emit_tree_directory_chunks(store, &prefix, &mut checkpoint).await?;
        tree_manifest::validate_root_shape(&checkpoint, id, schema, cursor, &prefix)?;
    } else {
        validate_checkpoint(&checkpoint, id, schema, cursor, &prefix)?;
    }
    let bytes = encode_manifest_within_limit(&mut checkpoint)?;
    let key = format!("{prefix}/manifest");
    let manifest = store.put(&key, Bytes::from(bytes)).await?;
    checked_reference(&manifest, &key)?;
    Ok(VectorCheckpointOutcome::Built(CheckpointBuildOutcome {
        object: manifest,
        mode: build_mode,
        fallback_reason,
        delta_skip_reason,
    }))
}

#[cfg(feature = "lexical-search")]
struct BuiltLexicalShard {
    archive: TextArchive,
    members_json: Vec<u8>,
    doc_count: u64,
    total_tokens: u64,
}

#[cfg(feature = "lexical-search")]
const LEXICAL_SHARD_TARGET_BYTES: usize = 16 * 1024 * 1024;

#[cfg(feature = "lexical-search")]
fn try_finalize_lexical_shard(
    built: Result<crate::text::TextIndex>,
) -> Result<Option<BuiltLexicalShard>> {
    match built {
        Ok(index) => {
            let archive = match index.archive() {
                Ok(archive) => archive,
                Err(Error::Capacity(_)) => return Ok(None),
                Err(error) => return Err(error),
            };
            let members_json = serde_json::to_vec(index.members())?;
            if members_json.len() > crate::text::MAX_CORPUS_BYTES
                || members_json.len().div_ceil(MAX_BATCH_BYTES) > MAX_TEXT_CHUNKS
            {
                return Ok(None);
            }
            Ok(Some(BuiltLexicalShard {
                archive,
                members_json,
                doc_count: index.members().len() as u64,
                total_tokens: index.total_tokens(),
            }))
        }
        Err(Error::Capacity(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

#[cfg(feature = "lexical-search")]
fn shard_and_build_lexical<V: Clone>(
    entries: &[(String, V)],
    est_bytes: impl Fn(&str, &V) -> usize,
    build_one: &impl Fn(&BTreeMap<String, V>) -> Result<crate::text::TextIndex>,
) -> Result<Vec<BuiltLexicalShard>> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    let mut slices = Vec::new();
    let mut start = 0usize;
    while start < entries.len() {
        let mut end = start;
        let mut bytes = 0usize;
        while end < entries.len() && end - start < crate::text::MAX_CORPUS_RECORDS {
            let item_bytes = est_bytes(&entries[end].0, &entries[end].1);
            if end > start && bytes.saturating_add(item_bytes) > LEXICAL_SHARD_TARGET_BYTES {
                break;
            }
            bytes = bytes.saturating_add(item_bytes);
            end += 1;
        }
        slices.push(&entries[start..end]);
        start = end;
    }

    let mut shards = Vec::with_capacity(slices.len());
    let mut pending: Vec<&[(String, V)]> = slices.into_iter().rev().collect();
    while let Some(cur) = pending.pop() {
        let map: BTreeMap<String, V> = cur.iter().cloned().collect();
        if let Some(built) = try_finalize_lexical_shard(build_one(&map))? {
            if shards.len() >= s3v_format::layout::MAX_LEXICAL_PACK_SHARDS {
                return Ok(Vec::new());
            }
            shards.push(built);
        } else if cur.len() <= 1 {
            return Ok(Vec::new());
        } else {
            let mid = cur.len() / 2;
            pending.push(&cur[mid..]);
            pending.push(&cur[..mid]);
        }
    }
    Ok(shards)
}

#[cfg(feature = "lexical-search")]
async fn upload_lexical_shard(
    store: &dyn BlobStore,
    prefix: &str,
    lexical_subdir: &str,
    built: BuiltLexicalShard,
) -> Result<LexicalCheckpointPack> {
    enum UploadSlot {
        Member(usize),
        FileChunk(usize, usize),
    }

    let BuiltLexicalShard {
        archive,
        members_json,
        doc_count,
        total_tokens,
    } = built;
    let total_members_bytes = members_json.len() as u64;
    let total_members_sha = checksum(&members_json);
    let member_chunks_count = members_json.len().div_ceil(MAX_BATCH_BYTES);
    let mut file_meta = Vec::with_capacity(archive.files.len());
    let mut file_chunk_slots: Vec<Vec<Option<ObjectRef>>> = Vec::with_capacity(archive.files.len());
    let mut upload_tasks = Vec::new();
    for (chunk_idx, chunk) in members_json.chunks(MAX_BATCH_BYTES).enumerate() {
        let key = if chunk_idx == 0 {
            format!("{prefix}/{lexical_subdir}/members")
        } else {
            format!("{prefix}/{lexical_subdir}/members/{chunk_idx}")
        };
        upload_tasks.push((
            UploadSlot::Member(chunk_idx),
            key,
            Bytes::copy_from_slice(chunk),
        ));
    }
    for (file_number, file) in archive.files.into_iter().enumerate() {
        let chunk_count = file.bytes.len().div_ceil(MAX_BATCH_BYTES).max(1);
        file_chunk_slots.push(vec![None; chunk_count]);
        let sha = checksum(&file.bytes);
        let byte_len = file.bytes.len() as u64;
        if file.bytes.is_empty() {
            file_chunk_slots[file_number] = Vec::new();
        } else {
            for (chunk, payload) in file.bytes.chunks(MAX_BATCH_BYTES).enumerate() {
                let key = format!("{prefix}/{lexical_subdir}/files/{file_number}/{chunk}");
                upload_tasks.push((
                    UploadSlot::FileChunk(file_number, chunk),
                    key,
                    Bytes::copy_from_slice(payload),
                ));
            }
        }
        file_meta.push((file.name, byte_len, sha));
    }

    let mut uploaded = Vec::with_capacity(upload_tasks.len());
    let mut in_flight = FuturesUnordered::new();
    for (slot, key, payload) in upload_tasks {
        if in_flight.len() >= super::LEXICAL_UPLOAD_CONCURRENCY {
            let done = in_flight
                .next()
                .await
                .expect("bounded upload queue non-empty")?;
            uploaded.push(done);
        }
        in_flight.push(async move {
            let reference = store.put(&key, payload).await?;
            checked_reference(&reference, &key)?;
            Ok::<_, Error>((slot, reference))
        });
    }
    while let Some(done) = in_flight.next().await {
        uploaded.push(done?);
    }

    let mut member_slots: Vec<Option<ObjectRef>> = vec![None; member_chunks_count];
    for (slot, reference) in uploaded {
        match slot {
            UploadSlot::Member(idx) => member_slots[idx] = Some(reference),
            UploadSlot::FileChunk(fi, ci) => file_chunk_slots[fi][ci] = Some(reference),
        }
    }
    let mut member_iter = member_slots
        .into_iter()
        .map(|slot| slot.ok_or_else(|| Error::Dependency("missing uploaded member chunk".into())));
    let members_ref = member_iter
        .next()
        .transpose()?
        .ok_or_else(|| Error::Dependency("missing primary lexical member chunk".into()))?;
    let members_extra_chunks: Vec<ObjectRef> = member_iter.collect::<Result<_>>()?;
    let (members_bytes, members_sha256) = if members_extra_chunks.is_empty() {
        (None, None)
    } else {
        (Some(total_members_bytes), Some(total_members_sha))
    };
    let files = file_meta
        .into_iter()
        .zip(file_chunk_slots)
        .map(|((name, bytes, sha256), chunks)| {
            let chunks = chunks
                .into_iter()
                .map(|slot| {
                    slot.ok_or_else(|| {
                        Error::Dependency("missing uploaded lexical file chunk".into())
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(FileRef {
                name,
                chunks,
                bytes,
                sha256,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(LexicalCheckpointPack {
        files,
        members: members_ref,
        members_extra_chunks,
        members_bytes,
        members_sha256,
        doc_count,
        total_tokens,
    })
}

#[cfg(test)]
#[path = "vector_only/budget_tests.rs"]
mod budget_tests;

#[cfg(test)]
mod concurrency_tests {
    use super::*;
    use crate::{
        metrics::Metrics,
        model::{Document, Metric, Snapshot},
        storage::ObjectStoreBlob,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use tokio::sync::Barrier;

    struct BarrierPageStore {
        inner: ObjectStoreBlob,
        barrier: Arc<Barrier>,
        fail_key_suffix: Option<String>,
        record_puts: AtomicUsize,
        gated_once: AtomicBool,
    }

    impl BarrierPageStore {
        fn new(barrier_parties: usize, fail_key_suffix: Option<&str>) -> Self {
            Self {
                inner: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
                barrier: Arc::new(Barrier::new(barrier_parties)),
                fail_key_suffix: fail_key_suffix.map(str::to_owned),
                record_puts: AtomicUsize::new(0),
                gated_once: AtomicBool::new(false),
            }
        }
    }

    #[async_trait::async_trait]
    impl BlobStore for BarrierPageStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            if key.contains("/packed-records/") {
                let count = self.record_puts.fetch_add(1, Ordering::SeqCst);
                if count < 2
                    && !self.gated_once.load(Ordering::SeqCst)
                    && self.barrier.wait().await.is_leader()
                {
                    self.gated_once.store(true, Ordering::SeqCst);
                }
                if self
                    .fail_key_suffix
                    .as_ref()
                    .is_some_and(|suffix| key.ends_with(suffix))
                {
                    return Err(Error::Dependency("synthetic record upload failure".into()));
                }
            }
            self.inner.put(key, bytes).await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.inner.get(reference).await
        }
    }

    fn multi_page_records(count: usize) -> BTreeMap<String, VersionedDocument> {
        (0..count)
            .map(|sequence| {
                let key = format!("key_{sequence:03}");
                (
                    key.clone(),
                    VersionedDocument {
                        sequence: (sequence + 1) as u64,
                        document: Document {
                            key,
                            vector: vec![1.0],
                            text: Some("p".repeat(60 * 1024)),
                            metadata: BTreeMap::new(),
                        },
                    },
                )
            })
            .collect()
    }

    #[tokio::test]
    async fn record_page_uploads_run_concurrently_and_preserve_manifest_order() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let records = multi_page_records(32);
        let snapshot = Snapshot {
            schema: schema.clone(),
            cursor: records.len() as u64,
            wal_floor: 0,
            manifest: None,
            slot_cut: None,
            wal: vec![],
        };
        let budget =
            BuildPageBudget::new(DEFAULT_PAGE_BUDGET_BYTES, Arc::new(Metrics::default())).unwrap();
        let store = BarrierPageStore::new(2, None);

        let manifest_ref = tokio::time::timeout(
            Duration::from_secs(5),
            save_vector_checkpoint(
                &store,
                &id,
                &snapshot,
                &BTreeSet::new(),
                records,
                &budget,
                None,
            ),
        )
        .await
        .expect("two record page uploads must reach the barrier concurrently")
        .unwrap()
        .unwrap();

        let manifest = read_manifest(&store, &id, &schema, snapshot.cursor, &manifest_ref)
            .await
            .unwrap();
        assert!(manifest.records_pages.len() >= 2);
        for (ordinal, page_ref) in manifest.records_pages.iter().enumerate() {
            assert!(
                page_ref
                    .key
                    .ends_with(&format!("/packed-records/{ordinal}")),
                "manifest order mismatch at {ordinal}: {}",
                page_ref.key
            );
        }
        assert_eq!(budget.available_bytes() as u64, budget.capacity_bytes());
    }

    #[tokio::test]
    async fn record_page_upload_error_propagates_and_releases_page_reservations() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let records = multi_page_records(32);
        let snapshot = Snapshot {
            schema,
            cursor: records.len() as u64,
            wal_floor: 0,
            manifest: None,
            slot_cut: None,
            wal: vec![],
        };
        let budget =
            BuildPageBudget::new(DEFAULT_PAGE_BUDGET_BYTES, Arc::new(Metrics::default())).unwrap();
        let store = BarrierPageStore::new(2, Some("/packed-records/1"));

        let err = save_vector_checkpoint(
            &store,
            &id,
            &snapshot,
            &BTreeSet::new(),
            records,
            &budget,
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Dependency(ref msg) if msg == "synthetic record upload failure")
        );
        assert_eq!(budget.available_bytes() as u64, budget.capacity_bytes());
    }

    #[test]
    fn strip_optional_manifest_hints_clears_both_filter_bits_and_cluster_filter_hints() {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};

        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let hints = ClusterFilterHints {
            row_count: 2,
            fields: BTreeMap::from([(
                "k".repeat(256),
                ClusterFieldHint {
                    present_count: 2,
                    numeric_count: 2,
                    min_number: Some(serde_json::Number::from(1)),
                    max_number: Some(serde_json::Number::from(10)),
                },
            )]),
            fields_truncated: false,
        };
        let mut range = s3v_format::checkpoint::RecordPageRange::new("a".into(), "b".into(), 2);
        let filter_doc = VersionedDocument {
            sequence: 1,
            document: crate::model::Document {
                key: "a".into(),
                vector: vec![0.0],
                metadata: std::collections::BTreeMap::from([(
                    "tag".into(),
                    serde_json::json!("alpha"),
                )]),
                text: None,
            },
        };
        range.set_filter_bits(Some(s3v_format::checkpoint::PageFilter::from_records([
            &filter_doc,
        ])));
        assert!(range.filter_bits().is_some());
        let mut checkpoint = Checkpoint {
            format_version: FORMAT_VERSION,
            index: id,
            schema,
            indexed_through: 2,
            records_pages: vec![],
            record_page_ranges: Some(vec![range]),
            page_watermarks: None,
            text_files: vec![],
            centroids: Some(vec![centroid_blocks::Cluster {
                center: vec![0.0],
                pages: vec![],
                encoding: None,
                rerank_pages: vec![],
                filter_terms: None,
                filter_hints: Some(hints),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            }]),
            scaled_flat: None,
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
        };
        assert!(
            serde_json::to_string(&checkpoint)
                .unwrap()
                .contains("filter_hints")
        );
        strip_optional_manifest_hints(&mut checkpoint);
        assert!(
            checkpoint.record_page_ranges.as_ref().unwrap()[0]
                .filter_bits()
                .is_none()
        );
        assert!(
            checkpoint.centroids.as_ref().unwrap()[0]
                .filter_hints
                .is_none()
        );
        let json = serde_json::to_string(&checkpoint).unwrap();
        assert!(!json.contains("filter_hints"));
    }
}

#[cfg(test)]
mod delta_sidecar_tests {
    use super::*;
    use crate::{
        metrics::Metrics,
        model::{Document, ManifestRef, Metric, Snapshot},
        storage::ObjectStoreBlob,
    };
    use std::sync::Arc;

    #[allow(clippy::too_many_arguments)]
    async fn run_filtered_query(
        store: &dyn BlobStore,
        id: &IndexId,
        schema: &IndexSchema,
        cursor: u64,
        manifest_obj: ObjectRef,
        query_vec: &[f32],
        filter: &s3v_filter::Filter,
        l0_probes: usize,
        top_k: usize,
    ) -> BTreeSet<String> {
        let metrics = Arc::new(Metrics::default());
        let cache = crate::query::snapshot::SnapshotCache::new(64 * 1024 * 1024, metrics.clone());
        let wal_budget =
            crate::query::snapshot::decoded_wal_batch_budget(16 * 1024 * 1024, metrics.clone())
                .unwrap();
        let workspace =
            crate::query::snapshot::compact_workspace_budget(16 * 1024 * 1024, metrics).unwrap();
        let snapshot = Snapshot {
            cursor,
            schema: schema.clone(),
            wal_floor: cursor,
            slot_cut: None,
            manifest: Some(ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: cursor,
                object: manifest_obj,
            }),
            wal: vec![],
        };
        let (hits, _) = s3v_query::snapshot::with_hierarchical_l0_probes(l0_probes, async {
            crate::query::snapshot::search_centroid_snapshot(
                store,
                id,
                snapshot,
                &cache,
                &wal_budget,
                Arc::new(tokio::sync::Semaphore::new(4)),
                &workspace,
                Some(512),
                crate::query::CentroidQuery {
                    vector: query_vec,
                    top_k,
                    probes: 32,
                    filter: Some(filter),
                },
            )
            .await
        })
        .await
        .unwrap()
        .expect("hierarchical search route");
        hits.into_iter().map(|h| h.key).collect()
    }

    fn exact_keys(
        records: &BTreeMap<String, VersionedDocument>,
        filter: &s3v_filter::Filter,
    ) -> BTreeSet<String> {
        records
            .iter()
            .filter(|(_, doc)| s3v_filter::matches(filter, &doc.document.metadata))
            .map(|(k, _)| k.clone())
            .collect()
    }

    #[tokio::test]
    async fn delta_checkpoint_strips_mixed_prefix_sidecar_and_preserves_filtered_parity() {
        let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let id = IndexId {
            tenant: "tenant-delta-lh".into(),
            index: "idx-delta-lh".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Euclidean,
        };
        let anchors: [[f32; 8]; 4] = [
            [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let mut records = BTreeMap::new();
        let mut seq = 0u64;
        for (group, anchor) in anchors.iter().enumerate() {
            for i in 0..16usize {
                seq += 1;
                let key = format!("doc-g{group}-{i:02}");
                let mut vector = anchor.to_vec();
                vector[0] += (i as f32) * 0.01;
                vector[1] += ((i % 4) as f32) * 0.01;
                let metadata = BTreeMap::from([
                    ("group".into(), serde_json::json!(group as i64)),
                    ("tag".into(), serde_json::json!("base")),
                ]);
                records.insert(
                    key.clone(),
                    VersionedDocument {
                        sequence: seq,
                        document: Document {
                            key,
                            vector,
                            metadata,
                            text: None,
                        },
                    },
                );
            }
        }
        let cursor_a = seq;

        let metrics = Arc::new(Metrics::default());
        let budget = BuildPageBudget::new(64 * 1024 * 1024, metrics.clone()).unwrap();
        let training_budget = BuildCentroidTrainingBudget::new(64 * 1024 * 1024, metrics).unwrap();
        let build_cfg = |max_l1_delta_segments: usize| CentroidBuild {
            cpu: Arc::new(tokio::sync::Semaphore::new(2)),
            training_budget: training_budget.clone(),
            encoding: Some(CompactEncoding::ExRaBitQ4),
            local_rerank: true,
            bundle_profile: None,
            scaled: None,
            hierarchical_ivf: Some(HierarchicalBuildConfig {
                options: s3v_index::HierarchicalTrainingOptions {
                    l0_clusters: 4,
                    l1_per_l0: 2,
                    target_posting_bytes: 256,
                    samples_per_centroid: 16,
                    max_distance_coordinates: 1_000_000,
                    seed: 42,
                    colocated_max_bytes: None,
                },
                spill_dir: None,
                max_l1_delta_segments,
                columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
                write_l0_filter_hints: true,
                allow_text_delta_segments: false,
            }),
        };

        // 1. Full checkpoint A with L0 filter hints sidecar.
        let cp_a_ref = save_vector_checkpoint_with_options(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: cursor_a,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::new(),
            records.clone(),
            &budget,
            Some(build_cfg(2)),
            true,
        )
        .await
        .unwrap()
        .expect("full checkpoint A");
        let cp_a = read_manifest(&store, &id, &schema, cursor_a, &cp_a_ref)
            .await
            .unwrap();
        let dir_a = cp_a.hierarchical_ivf.as_ref().unwrap();
        let sidecar_a = dir_a
            .l0_filter_hints
            .clone()
            .expect("full checkpoint A must write l0_filter_hints");
        assert!(dir_a.has_uniform_sidecar_prefix());
        let l0_prefix_a = dir_a.l0_centers[0]
            .key
            .rsplit_once("/l0-centers/")
            .unwrap()
            .0
            .to_owned();

        // A delta checkpoint directly on uniform-prefix A preserves its sidecar.
        seq += 1;
        let uniform_delta_key = "doc-g0-00".to_owned();
        let mut uniform_delta_doc = records[&uniform_delta_key].clone();
        uniform_delta_doc.sequence = seq;
        uniform_delta_doc
            .document
            .metadata
            .insert("tag".into(), serde_json::json!("uniform-delta"));
        let cp_uniform_delta_ref = save_vector_checkpoint_with_options(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: Some(ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: cursor_a,
                    object: cp_a_ref.clone(),
                }),
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::from([uniform_delta_key.clone()]),
            BTreeMap::from([(uniform_delta_key, uniform_delta_doc)]),
            &budget,
            Some(build_cfg(2)),
            true,
        )
        .await
        .unwrap()
        .expect("uniform-prefix delta checkpoint");
        let cp_uniform_delta = read_manifest(&store, &id, &schema, seq, &cp_uniform_delta_ref)
            .await
            .unwrap();
        assert_eq!(
            cp_uniform_delta
                .hierarchical_ivf
                .as_ref()
                .unwrap()
                .l0_filter_hints
                .as_ref(),
            Some(&sidecar_a),
            "uniform-prefix delta checkpoint should retain its matching sidecar"
        );

        // 2. Mixed-prefix incremental rewrite B (only one L0 partition rewritten).
        seq += 1;
        let cursor_b = seq;
        let inc_key = "doc-g0-00".to_owned();
        let mut inc_doc = records[&inc_key].clone();
        inc_doc.sequence = cursor_b;
        inc_doc
            .document
            .metadata
            .insert("tag".into(), serde_json::json!("inc-b"));
        records.insert(inc_key.clone(), inc_doc.clone());

        let cp_b_ref = save_vector_checkpoint_with_options(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: cursor_b,
                wal_floor: 0,
                manifest: Some(ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 2,
                    indexed_through: cursor_a,
                    object: cp_a_ref,
                }),
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::from([inc_key.clone()]),
            BTreeMap::from([(inc_key.clone(), inc_doc)]),
            &budget,
            Some(build_cfg(0)),
            true,
        )
        .await
        .unwrap()
        .expect("incremental checkpoint B");
        let cp_b = read_manifest(&store, &id, &schema, cursor_b, &cp_b_ref)
            .await
            .unwrap();
        assert!(cp_b.delta_segments.is_none());
        let dir_b = cp_b.hierarchical_ivf.as_ref().unwrap();
        let sidecar_b = dir_b
            .l0_filter_hints
            .clone()
            .expect("incremental checkpoint B must regenerate l0_filter_hints");
        assert_ne!(sidecar_b, sidecar_a);
        assert!(
            dir_b
                .l1_partitions
                .iter()
                .any(|p| hierarchical_ivf::partition_prefix(p).unwrap() == l0_prefix_a),
            "incremental checkpoint B must reuse at least one base L1 partition"
        );
        assert!(
            dir_b
                .l1_partitions
                .iter()
                .any(|p| hierarchical_ivf::partition_prefix(p).unwrap() != l0_prefix_a),
            "incremental checkpoint B must rewrite at least one L1 partition"
        );
        assert!(
            !dir_b.has_uniform_sidecar_prefix(),
            "mixed-prefix incremental directory must not report uniform sidecar prefix"
        );

        // 3. Delta checkpoint C on top of mixed-prefix incremental directory B.
        let mut delta_changed = BTreeSet::new();
        let mut delta_upserts = BTreeMap::new();

        let deleted_key = "doc-g1-00".to_owned();
        records.remove(&deleted_key);
        delta_changed.insert(deleted_key);

        seq += 1;
        let inserted_key = "doc-delta-new".to_owned();
        let inserted_doc = VersionedDocument {
            sequence: seq,
            document: Document {
                key: inserted_key.clone(),
                vector: vec![10.05, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::from([
                    ("group".into(), serde_json::json!(0i64)),
                    ("tag".into(), serde_json::json!("delta-c")),
                ]),
                text: None,
            },
        };
        records.insert(inserted_key.clone(), inserted_doc.clone());
        delta_changed.insert(inserted_key.clone());
        delta_upserts.insert(inserted_key.clone(), inserted_doc);
        let cursor_c = seq;

        let cp_c_ref = save_vector_checkpoint_with_options(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: cursor_c,
                wal_floor: 0,
                manifest: Some(ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 3,
                    indexed_through: cursor_b,
                    object: cp_b_ref,
                }),
                slot_cut: None,
                wal: vec![],
            },
            &delta_changed,
            delta_upserts,
            &budget,
            Some(build_cfg(2)),
            true,
        )
        .await
        .expect("delta checkpoint C on mixed-prefix incremental directory must succeed")
        .expect("delta checkpoint C ref");

        let cp_c = read_manifest(&store, &id, &schema, cursor_c, &cp_c_ref)
            .await
            .expect("reload delta checkpoint C");
        assert_eq!(cp_c.delta_segments.as_ref().unwrap().len(), 1);
        let dir_c = cp_c.hierarchical_ivf.as_ref().unwrap();
        assert!(
            dir_c.l0_filter_hints.is_none(),
            "delta checkpoint C must omit mixed-prefix sidecar"
        );
        assert_eq!(dir_c.l0_centers, dir_b.l0_centers);
        assert_eq!(dir_c.l1_partitions, dir_b.l1_partitions);

        // 4. Filtered query parity against reloaded delta checkpoint C.
        let query_vec = vec![0.0_f32; 8];
        let filters = [
            s3v_filter::Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("inc-b"),
            },
            s3v_filter::Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("delta-c"),
            },
            s3v_filter::Filter::Eq {
                field: "group".into(),
                value: serde_json::json!(1i64),
            },
            s3v_filter::Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("no-such-tag"),
            },
        ];
        for filter in &filters {
            let expected = exact_keys(&records, filter);
            let actual = run_filtered_query(
                &store,
                &id,
                &schema,
                cursor_c,
                cp_c_ref.clone(),
                &query_vec,
                filter,
                dir_c.l0_count,
                records.len() + 4,
            )
            .await;
            assert_eq!(
                actual, expected,
                "filtered query parity mismatch for {filter:?}"
            );
        }

        // 5. Substituted stale or mixed-prefix sidecars remain rejected.
        let c_prefix = cp_c_ref.key.strip_suffix("/manifest").unwrap();
        let mut stale_sidecar_dir = dir_b.clone();
        stale_sidecar_dir.l0_filter_hints = Some(sidecar_a);
        assert!(
            stale_sidecar_dir
                .validate(&id, &schema, cursor_c, c_prefix, true)
                .unwrap_err()
                .to_string()
                .contains("prefix mismatch"),
            "substituted stale sidecar A must remain rejected"
        );

        let cp_c_raw: Checkpoint = decode(&store.get(&cp_c_ref).await.unwrap()).unwrap();
        let mut tampered_cp_c = cp_c_raw;
        tampered_cp_c
            .hierarchical_ivf
            .as_mut()
            .unwrap()
            .l0_filter_hints = Some(sidecar_b);
        let tampered_err =
            tree_manifest::validate_root_shape(&tampered_cp_c, &id, &schema, cursor_c, c_prefix)
                .unwrap_err()
                .to_string();
        assert!(
            tampered_err.contains("prefix mismatch"),
            "mixed-prefix sidecar B on delta checkpoint C must remain rejected, got: {tampered_err}"
        );
    }

    #[tokio::test]
    async fn checkpoint_build_attribution_and_fallback_reasons() {
        use crate::model::{Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Snapshot};
        use crate::storage::ObjectStoreBlob;
        use object_store::ObjectStore;

        let mem: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let store = ObjectStoreBlob::new(mem);
        let id = IndexId {
            tenant: "t-attr".into(),
            index: "idx-attr".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let mut records = BTreeMap::new();
        let mut seq = 0u64;
        for c in 0..4usize {
            let center = [
                if c == 0 { 1.0 } else { 0.0 },
                if c == 1 { 1.0 } else { 0.0 },
                if c == 2 { 1.0 } else { 0.0 },
                if c == 3 { 1.0 } else { 0.0 },
            ];
            for j in 0..8usize {
                seq += 1;
                let key = format!("c{c}-d{j}");
                records.insert(
                    key.clone(),
                    VersionedDocument {
                        sequence: seq,
                        document: Document {
                            key,
                            vector: vec![
                                center[0] + (j as f32) * 0.01,
                                center[1] + (j as f32) * 0.005,
                                center[2] + (j as f32) * 0.002,
                                center[3] + 0.01,
                            ],
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    },
                );
            }
        }
        let metrics = Arc::new(Metrics::default());
        let budget = BuildPageBudget::new(64 * 1024 * 1024, metrics.clone()).unwrap();
        let training_budget =
            BuildCentroidTrainingBudget::new(64 * 1024 * 1024, metrics.clone()).unwrap();
        let build_cfg = |max_l1_delta_segments: usize| CentroidBuild {
            cpu: Arc::new(tokio::sync::Semaphore::new(2)),
            training_budget: training_budget.clone(),
            encoding: Some(CompactEncoding::ExRaBitQ4),
            local_rerank: true,
            bundle_profile: None,
            scaled: None,
            hierarchical_ivf: Some(HierarchicalBuildConfig {
                options: s3v_index::HierarchicalTrainingOptions {
                    l0_clusters: 4,
                    l1_per_l0: 2,
                    target_posting_bytes: 256,
                    samples_per_centroid: 16,
                    max_distance_coordinates: 1_000_000,
                    seed: 42,
                    colocated_max_bytes: None,
                },
                spill_dir: None,
                max_l1_delta_segments,
                columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
                write_l0_filter_hints: false,
                allow_text_delta_segments: false,
            }),
        };

        // 1. Initial build -> hierarchical_full / no_base_manifest.
        let cp1 = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::new(),
            records,
            &budget,
            Some(build_cfg(1)),
            true,
        )
        .await
        .unwrap();
        let VectorCheckpointOutcome::Built(cp1) = cp1 else {
            panic!("expected cp1 built");
        };
        assert_eq!(cp1.mode, CheckpointBuildMode::HierarchicalFull);
        assert_eq!(
            cp1.fallback_reason,
            IncrementalFallbackReason::NoBaseManifest
        );
        metrics.observe_checkpoint_build_attribution(
            cp1.mode.as_label(),
            cp1.fallback_reason.as_label(),
            1000,
            5000,
            3,
        );

        let manifest1 = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: seq,
            object: cp1.object,
        };

        // 2. Pure-vector follow-up -> delta_segment / none.
        seq += 1;
        let vec_key = "c0-new".to_string();
        let vec_upsert = BTreeMap::from([(
            vec_key.clone(),
            VersionedDocument {
                sequence: seq,
                document: Document {
                    key: vec_key.clone(),
                    vector: vec![1.02, 0.01, 0.0, 0.01],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        )]);
        let cp2 = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: Some(manifest1.clone()),
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::from([vec_key]),
            vec_upsert,
            &budget,
            Some(build_cfg(1)),
            true,
        )
        .await
        .unwrap();
        let VectorCheckpointOutcome::Built(cp2) = cp2 else {
            panic!("expected cp2 built");
        };
        assert_eq!(cp2.mode, CheckpointBuildMode::DeltaSegment);
        assert_eq!(cp2.fallback_reason, IncrementalFallbackReason::None);

        let manifest2 = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 2,
            indexed_through: seq,
            object: cp2.object,
        };

        // 3. Delta limit reached (max_l1_delta_segments=1) -> incremental_l1 / delta_limit_reached.
        seq += 1;
        let vec_key2 = "c0-new-2".to_string();
        let vec_upsert2 = BTreeMap::from([(
            vec_key2.clone(),
            VersionedDocument {
                sequence: seq,
                document: Document {
                    key: vec_key2.clone(),
                    vector: vec![1.03, 0.02, 0.0, 0.01],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        )]);
        let cp3 = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: Some(manifest2),
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::from([vec_key2]),
            vec_upsert2,
            &budget,
            Some(build_cfg(1)),
            true,
        )
        .await
        .unwrap();
        let VectorCheckpointOutcome::Built(cp3) = cp3 else {
            panic!("expected cp3 built");
        };
        assert_eq!(cp3.mode, CheckpointBuildMode::IncrementalL1);
        assert_eq!(
            cp3.fallback_reason,
            IncrementalFallbackReason::DeltaLimitReached
        );

        let manifest3 = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 3,
            indexed_through: seq,
            object: cp3.object,
        };

        // 4. Text-bearing doc skips pure-vector L1 delta (`has_new_text`) but now reuses
        //    untouched L0/L1 partitions via incremental_l1 instead of full rebuild.
        seq += 1;
        let text_key = "c0-text".to_string();
        let text_upsert = BTreeMap::from([(
            text_key.clone(),
            VersionedDocument {
                sequence: seq,
                document: Document {
                    key: text_key.clone(),
                    vector: vec![1.04, 0.01, 0.0, 0.01],
                    metadata: BTreeMap::new(),
                    text: Some("soak doc 1".into()),
                },
            },
        )]);
        let cp4 = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: Some(manifest3),
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::from([text_key.clone()]),
            text_upsert,
            &budget,
            Some(build_cfg(1)),
            true,
        )
        .await
        .unwrap();
        let VectorCheckpointOutcome::Built(cp4) = cp4 else {
            panic!("expected cp4 built");
        };
        assert_eq!(cp4.mode, CheckpointBuildMode::IncrementalL1);
        assert_eq!(cp4.fallback_reason, IncrementalFallbackReason::HasNewText);

        #[cfg(feature = "lexical-search")]
        let cp4_for_next = {
            let packs4 = load_lexical_checkpoint_packs(&store, &id, &schema, seq, &cp4.object)
                .await
                .unwrap()
                .expect("cp4 must persist lexical packs on first-text transition");
            let mut keys4 = BTreeSet::new();
            for (members, _, _) in packs4 {
                for m in members {
                    keys4.insert(m.key);
                }
            }
            assert!(
                keys4.contains(&text_key),
                "cp4 lexical pack must contain {text_key}, got {keys4:?}"
            );

            let manifest4_seq = seq;
            let manifest4_obj = cp4.object.clone();
            let manifest4 = crate::model::ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 4,
                indexed_through: seq,
                object: cp4.object.clone(),
            };
            seq += 1;
            let vec_after_text = "c0-after-text".to_string();
            let vec_after_upsert = BTreeMap::from([(
                vec_after_text.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: Document {
                        key: vec_after_text.clone(),
                        vector: vec![1.05, 0.01, 0.0, 0.01],
                        metadata: BTreeMap::new(),
                        text: Some("soak doc 2".into()),
                    },
                },
            )]);
            // Default (allow_text_delta_segments=false): lexical base falls back to IncrementalL1 / BaseHasLexicalPack.
            let cp5_disabled = save_vector_checkpoint_with_options_observed(
                &store,
                &id,
                &Snapshot {
                    schema: schema.clone(),
                    cursor: seq,
                    wal_floor: 0,
                    manifest: Some(manifest4.clone()),
                    slot_cut: None,
                    wal: vec![],
                },
                &BTreeSet::from([vec_after_text.clone()]),
                vec_after_upsert.clone(),
                &budget,
                Some(build_cfg(1)),
                true,
            )
            .await
            .unwrap();
            let VectorCheckpointOutcome::Built(cp5_disabled) = cp5_disabled else {
                panic!("expected cp5_disabled built");
            };
            assert_eq!(cp5_disabled.mode, CheckpointBuildMode::IncrementalL1);
            assert_eq!(
                cp5_disabled.fallback_reason,
                IncrementalFallbackReason::BaseHasLexicalPack
            );

            // Opt-in (allow_text_delta_segments=true): text-bearing write on lexical base with
            // max_l1_delta_segments=1 -> DeltaSegment reusing lexical_packs.
            let make_allow_text_cfg = || {
                let mut cfg = build_cfg(1);
                cfg.hierarchical_ivf
                    .as_mut()
                    .unwrap()
                    .allow_text_delta_segments = true;
                cfg
            };
            let cp5 = save_vector_checkpoint_with_options_observed(
                &store,
                &id,
                &Snapshot {
                    schema: schema.clone(),
                    cursor: seq,
                    wal_floor: 0,
                    manifest: Some(manifest4),
                    slot_cut: None,
                    wal: vec![],
                },
                &BTreeSet::from([vec_after_text.clone()]),
                vec_after_upsert,
                &budget,
                Some(make_allow_text_cfg()),
                true,
            )
            .await
            .unwrap();
            let VectorCheckpointOutcome::Built(cp5) = cp5 else {
                panic!("expected cp5 built");
            };
            assert_eq!(cp5.mode, CheckpointBuildMode::DeltaSegment);
            assert_eq!(cp5.fallback_reason, IncrementalFallbackReason::None);

            let cp4_raw = read_manifest(&store, &id, &schema, manifest4_seq, &manifest4_obj)
                .await
                .unwrap();
            let cp5_raw = read_manifest(&store, &id, &schema, seq, &cp5.object)
                .await
                .unwrap();
            assert_eq!(
                cp5_raw.lexical_packs.as_ref().unwrap()[0].pack.members,
                cp4_raw.lexical_packs.as_ref().unwrap()[0].pack.members,
                "cp5 text delta must reuse cp4 lexical_packs without rewriting them"
            );
            assert_eq!(cp5_raw.delta_segments.as_ref().unwrap().len(), 1);

            // Second write on lexical delta base at max_l1_delta_segments=1 -> DeltaLimitReached consolidation.
            let manifest5 = crate::model::ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 5,
                indexed_through: seq,
                object: cp5.object,
            };
            seq += 1;
            let vec_only_on_lex = "c0-vec-only-on-lex".to_string();
            let vec_only_upsert = BTreeMap::from([(
                vec_only_on_lex.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: Document {
                        key: vec_only_on_lex.clone(),
                        vector: vec![1.06, 0.01, 0.0, 0.01],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            )]);
            let cp5b = save_vector_checkpoint_with_options_observed(
                &store,
                &id,
                &Snapshot {
                    schema: schema.clone(),
                    cursor: seq,
                    wal_floor: 0,
                    manifest: Some(manifest5),
                    slot_cut: None,
                    wal: vec![],
                },
                &BTreeSet::from([vec_only_on_lex.clone()]),
                vec_only_upsert,
                &budget,
                Some(make_allow_text_cfg()),
                true,
            )
            .await
            .unwrap();
            let VectorCheckpointOutcome::Built(cp5b) = cp5b else {
                panic!("expected cp5b built");
            };
            assert_eq!(cp5b.mode, CheckpointBuildMode::IncrementalL1);
            assert_eq!(
                cp5b.fallback_reason,
                IncrementalFallbackReason::DeltaLimitReached
            );
            let cp5b_raw = read_manifest(&store, &id, &schema, seq, &cp5b.object)
                .await
                .unwrap();
            assert!(
                cp5b_raw.delta_segments.is_none(),
                "cp5b consolidation must clear delta_segments"
            );
            let packs5b = load_lexical_checkpoint_packs(&store, &id, &schema, seq, &cp5b.object)
                .await
                .unwrap()
                .expect("cp5b must persist consolidated lexical packs");
            let mut keys5b = BTreeSet::new();
            for (members, _, _) in packs5b {
                for m in members {
                    keys5b.insert(m.key);
                }
            }
            assert!(
                keys5b.contains(&text_key)
                    && keys5b.contains(&vec_after_text)
                    && keys5b.contains(&vec_only_on_lex),
                "cp5b consolidated lexical pack must retain all docs, got {keys5b:?}"
            );
            (5u64, cp5b.object)
        };
        #[cfg(not(feature = "lexical-search"))]
        let cp4_for_next = (4u64, cp4.object);

        // 6. Mutating 3 of 4 L0 clusters in one checkpoint triggers hierarchical_full / too_many_affected_l0s.
        let (prev_gen, prev_obj) = cp4_for_next;
        let manifest_prev = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: prev_gen,
            indexed_through: seq,
            object: prev_obj,
        };
        let mut wide_changed = BTreeSet::new();
        let mut wide_upserts = BTreeMap::new();
        for (c, vec_val) in [
            (0usize, vec![1.09, 0.0, 0.0, 0.01]),
            (1usize, vec![0.0, 1.09, 0.0, 0.01]),
            (2usize, vec![0.0, 0.0, 1.09, 0.01]),
        ] {
            seq += 1;
            let k = format!("c{c}-wide");
            wide_changed.insert(k.clone());
            wide_upserts.insert(
                k.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: Document {
                        key: k,
                        vector: vec_val,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            );
        }
        // First wide batch on consolidated cp5b with max_l1_delta_segments=1 -> DeltaSegment (avoids full rebuild!).
        let make_wide_cfg = || {
            #[allow(unused_mut)]
            let mut cfg = build_cfg(1);
            #[cfg(feature = "lexical-search")]
            {
                cfg.hierarchical_ivf
                    .as_mut()
                    .unwrap()
                    .allow_text_delta_segments = true;
            }
            cfg
        };
        let cp6_delta = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: Some(manifest_prev),
                slot_cut: None,
                wal: vec![],
            },
            &wide_changed,
            wide_upserts,
            &budget,
            Some(make_wide_cfg()),
            true,
        )
        .await
        .unwrap();
        let VectorCheckpointOutcome::Built(cp6_delta) = cp6_delta else {
            panic!("expected cp6_delta built");
        };
        assert_eq!(cp6_delta.mode, CheckpointBuildMode::DeltaSegment);
        assert_eq!(cp6_delta.fallback_reason, IncrementalFallbackReason::None);

        // Second wide batch at max_l1_delta_segments=1 consolidates -> HierarchicalFull / TooManyAffectedL0s.
        let manifest_d = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: prev_gen + 1,
            indexed_through: seq,
            object: cp6_delta.object,
        };
        let mut wide_changed_2 = BTreeSet::new();
        let mut wide_upserts_2 = BTreeMap::new();
        for (c, vec_val) in [
            (0usize, vec![1.10, 0.0, 0.0, 0.01]),
            (1usize, vec![0.0, 1.10, 0.0, 0.01]),
            (2usize, vec![0.0, 0.0, 1.10, 0.01]),
        ] {
            seq += 1;
            let k = format!("c{c}-wide-2");
            wide_changed_2.insert(k.clone());
            wide_upserts_2.insert(
                k.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: Document {
                        key: k,
                        vector: vec_val,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            );
        }
        let cp6 = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema,
                cursor: seq,
                wal_floor: 0,
                manifest: Some(manifest_d),
                slot_cut: None,
                wal: vec![],
            },
            &wide_changed_2,
            wide_upserts_2,
            &budget,
            Some(make_wide_cfg()),
            true,
        )
        .await
        .unwrap();
        let VectorCheckpointOutcome::Built(cp6) = cp6 else {
            panic!("expected cp6 built");
        };
        assert_eq!(cp6.mode, CheckpointBuildMode::HierarchicalFull);
        assert_eq!(
            cp6.fallback_reason,
            IncrementalFallbackReason::TooManyAffectedL0s
        );

        let rendered = metrics.render_prometheus_text().unwrap();
        assert!(rendered.contains(
            "s3search_checkpoint_builds_total{fallback_reason=\"no_base_manifest\",mode=\"hierarchical_full\"} 1"
        ));
        assert!(rendered.contains(
            "s3search_checkpoint_logical_wal_bytes_total{mode=\"hierarchical_full\"} 1000"
        ));
        assert!(rendered.contains(
            "s3search_checkpoint_physical_upload_bytes_total{mode=\"hierarchical_full\"} 5000"
        ));
        assert!(rendered.contains(
            "s3search_checkpoint_physical_upload_objects_total{mode=\"hierarchical_full\"} 3"
        ));
    }

    #[cfg(feature = "lexical-search")]
    #[tokio::test]
    async fn first_text_transition_with_reused_pages_and_pending_delta() {
        use crate::model::{Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Snapshot};
        use crate::storage::ObjectStoreBlob;
        use object_store::ObjectStore;

        let mem: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let store = ObjectStoreBlob::new(mem);
        let id = IndexId {
            tenant: "t-lex-trans".into(),
            index: "idx-lex-trans".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        // Seed 240 pure-vector docs with ~6 KiB metadata each (> 1 MiB -> >= 2 record pages).
        let pad = "p".repeat(6 * 1024);
        let mut records = BTreeMap::new();
        let mut seq = 0u64;
        for c in 0..4usize {
            let center = [
                if c == 0 { 1.0 } else { 0.0 },
                if c == 1 { 1.0 } else { 0.0 },
                if c == 2 { 1.0 } else { 0.0 },
                if c == 3 { 1.0 } else { 0.0 },
            ];
            for j in 0..60usize {
                seq += 1;
                let key = format!("c{c}-d{j:03}");
                records.insert(
                    key.clone(),
                    VersionedDocument {
                        sequence: seq,
                        document: Document {
                            key,
                            vector: vec![
                                center[0] + (j as f32) * 0.001,
                                center[1] + (j as f32) * 0.0005,
                                center[2] + (j as f32) * 0.0002,
                                center[3] + 0.01,
                            ],
                            metadata: BTreeMap::from([("pad".into(), serde_json::json!(pad))]),
                            text: None,
                        },
                    },
                );
            }
        }
        let metrics = Arc::new(Metrics::default());
        let budget = BuildPageBudget::new(64 * 1024 * 1024, metrics.clone()).unwrap();
        let training_budget = BuildCentroidTrainingBudget::new(64 * 1024 * 1024, metrics).unwrap();
        let cfg = CentroidBuild {
            cpu: Arc::new(tokio::sync::Semaphore::new(2)),
            training_budget,
            encoding: Some(CompactEncoding::ExRaBitQ4),
            local_rerank: true,
            bundle_profile: None,
            scaled: None,
            hierarchical_ivf: Some(HierarchicalBuildConfig {
                options: s3v_index::HierarchicalTrainingOptions {
                    l0_clusters: 4,
                    l1_per_l0: 2,
                    target_posting_bytes: 256,
                    samples_per_centroid: 16,
                    max_distance_coordinates: 1_000_000,
                    seed: 19,
                    colocated_max_bytes: None,
                },
                spill_dir: None,
                max_l1_delta_segments: 2,
                columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
                write_l0_filter_hints: false,
                allow_text_delta_segments: false,
            }),
        };

        let VectorCheckpointOutcome::Built(cp1) = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::new(),
            records,
            &budget,
            Some(CentroidBuild {
                cpu: cfg.cpu.clone(),
                training_budget: cfg.training_budget.clone(),
                encoding: cfg.encoding,
                local_rerank: cfg.local_rerank,
                bundle_profile: cfg.bundle_profile,
                scaled: None,
                hierarchical_ivf: cfg.hierarchical_ivf.clone(),
            }),
            true,
        )
        .await
        .unwrap() else {
            panic!("expected cp1 built");
        };
        let cp1_manifest = read_manifest(&store, &id, &schema, seq, &cp1.object)
            .await
            .unwrap();
        assert!(
            cp1_manifest.record_page_ranges.as_ref().unwrap().len() >= 2,
            "fixture must produce >= 2 record pages to exercise any_reused_page branch"
        );
        let manifest1 = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: seq,
            object: cp1.object,
        };

        // Add a pending pure-vector delta segment on cluster 0.
        seq += 1;
        let delta_key = "c0-delta-vec".to_string();
        let delta_upsert = BTreeMap::from([(
            delta_key.clone(),
            VersionedDocument {
                sequence: seq,
                document: Document {
                    key: delta_key.clone(),
                    vector: vec![1.05, 0.01, 0.0, 0.01],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        )]);
        let VectorCheckpointOutcome::Built(cp_delta) =
            save_vector_checkpoint_with_options_observed(
                &store,
                &id,
                &Snapshot {
                    schema: schema.clone(),
                    cursor: seq,
                    wal_floor: 0,
                    manifest: Some(manifest1),
                    slot_cut: None,
                    wal: vec![],
                },
                &BTreeSet::from([delta_key.clone()]),
                delta_upsert,
                &budget,
                Some(CentroidBuild {
                    cpu: cfg.cpu.clone(),
                    training_budget: cfg.training_budget.clone(),
                    encoding: cfg.encoding,
                    local_rerank: cfg.local_rerank,
                    bundle_profile: cfg.bundle_profile,
                    scaled: None,
                    hierarchical_ivf: cfg.hierarchical_ivf.clone(),
                }),
                true,
            )
            .await
            .unwrap()
        else {
            panic!("expected cp_delta built");
        };
        assert_eq!(cp_delta.mode, CheckpointBuildMode::DeltaSegment);
        let manifest_delta = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 2,
            indexed_through: seq,
            object: cp_delta.object,
        };

        // Insert first text doc into cluster 0 ONLY -> page >= 1 reused (any_reused_page=true)
        // AND pending delta consolidated AND lexical pack built from consolidated canonical pages.
        seq += 1;
        let text_key = "c0-first-text".to_string();
        let text_upsert = BTreeMap::from([(
            text_key.clone(),
            VersionedDocument {
                sequence: seq,
                document: Document {
                    key: text_key.clone(),
                    vector: vec![1.06, 0.01, 0.0, 0.01],
                    metadata: BTreeMap::new(),
                    text: Some("first text transition token".into()),
                },
            },
        )]);
        let VectorCheckpointOutcome::Built(cp_text) = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: Some(manifest_delta),
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::from([text_key.clone()]),
            text_upsert,
            &budget,
            Some(cfg),
            true,
        )
        .await
        .unwrap() else {
            panic!("expected cp_text built");
        };
        assert_eq!(cp_text.mode, CheckpointBuildMode::IncrementalL1);
        assert_eq!(
            cp_text.fallback_reason,
            IncrementalFallbackReason::HasNewText
        );
        let cp_text_manifest = read_manifest(&store, &id, &schema, seq, &cp_text.object)
            .await
            .unwrap();
        assert!(
            cp_text_manifest.delta_segments.is_none(),
            "pending delta segment must be consolidated during first-text transition"
        );
        let (all_records, _) = read_record_pages(
            &store,
            &id,
            &schema,
            seq,
            &cp_text_manifest,
            RecordSelection::All,
        )
        .await
        .unwrap();
        assert_eq!(all_records.len(), 242, "240 base + 1 delta + 1 text");
        assert!(all_records.contains_key(&delta_key));
        assert!(all_records.contains_key(&text_key));
        let packs = load_lexical_checkpoint_packs(&store, &id, &schema, seq, &cp_text.object)
            .await
            .unwrap()
            .expect("lexical packs must be persisted on reused-page first-text transition");
        let lex_keys: BTreeSet<String> = packs
            .iter()
            .flat_map(|(members, _, _)| members.iter().map(|m| m.key.clone()))
            .collect();
        assert_eq!(
            lex_keys.len(),
            242,
            "lexical pack tracks all 242 live members"
        );
        assert!(lex_keys.contains(&delta_key));
        assert!(lex_keys.contains(&text_key));
        let mut exported_with_text = BTreeSet::new();
        for (members, total_tokens, archive) in packs {
            let idx =
                crate::text::TextIndex::open_from_members(&schema, members, total_tokens, &archive)
                    .unwrap();
            for (k, doc) in idx.export_lexical_docs().unwrap() {
                if doc.text.is_some() {
                    exported_with_text.insert(k);
                }
            }
        }
        assert_eq!(exported_with_text, BTreeSet::from([text_key]));
    }

    #[test]
    fn validate_tree_lexical_packs_prefix_rules() {
        let id = IndexId {
            tenant: "tenant-lp".into(),
            index: "idx-lp".into(),
        };
        let sha = "a".repeat(64);
        let ckpt_cur = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000002",
            id.tenant, id.index
        );
        let ckpt_old = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000001",
            id.tenant, id.index
        );
        let ckpt_other_tenant =
            "v1/tenants/other/indexes/idx-lp/checkpoints/00000000-0000-4000-8000-000000000001"
                .to_string();
        let make_pack = |prefix: &str, shard: usize| {
            let sub = format!("lexical/packs/{shard}");
            tree_manifest::LexicalShardPack {
                shard,
                pack: crate::checkpoint::LexicalCheckpointPack {
                    members: ObjectRef {
                        key: format!("{prefix}/{sub}/members"),
                        sha256: sha.clone(),
                        bytes: 1024,
                    },
                    members_bytes: None,
                    members_sha256: None,
                    members_extra_chunks: vec![],
                    files: vec![crate::checkpoint::FileRef {
                        name: "meta.json".into(),
                        chunks: vec![ObjectRef {
                            key: format!("{prefix}/{sub}/files/0/0"),
                            sha256: sha.clone(),
                            bytes: 1024,
                        }],
                        bytes: 1024,
                        sha256: sha.clone(),
                    }],
                    doc_count: 1,
                    total_tokens: 1,
                },
            }
        };

        // Reused prefix accepted when allow_reused_prefix == true and all shards match.
        let reused_two = vec![make_pack(&ckpt_old, 0), make_pack(&ckpt_old, 1)];
        assert!(
            super::super::validate_tree_lexical_packs(&id, &ckpt_cur, true, &reused_two).is_ok()
        );

        // Reused prefix rejected when allow_reused_prefix == false.
        assert!(
            super::super::validate_tree_lexical_packs(&id, &ckpt_cur, false, &reused_two).is_err()
        );

        // Cross-tenant/cross-index prefix rejected even when allow_reused_prefix == true.
        let cross = vec![make_pack(&ckpt_other_tenant, 0)];
        assert!(super::super::validate_tree_lexical_packs(&id, &ckpt_cur, true, &cross).is_err());

        // Mismatched prefix between shard 0 and shard 1 rejected.
        let mixed = vec![make_pack(&ckpt_old, 0), make_pack(&ckpt_cur, 1)];
        assert!(super::super::validate_tree_lexical_packs(&id, &ckpt_cur, true, &mixed).is_err());
    }

    #[test]
    fn assess_delta_tombstone_vacuum_thresholds_and_overflow() {
        let make_seg = |segment: usize, record_count: u64, tombstone_count: u64| {
            delta_segments::DeltaSegmentRef {
                segment,
                base_through: 1,
                through: 2,
                records_pages: vec![],
                record_page_ranges: vec![],
                tombstones: None,
                record_count,
                tombstone_count,
            }
        };
        let cases = [
            ("empty_deltas_pure_upserts", vec![], 10usize, 10usize, false),
            ("empty_deltas_small_delete_below_min", vec![], 0, 7, false),
            (
                "empty_deltas_exact_density_min_deletes_only",
                vec![],
                0,
                8,
                true,
            ),
            (
                "empty_deltas_at_half_density_boundary",
                vec![],
                8,
                16,
                false,
            ),
            (
                "empty_deltas_above_half_density_boundary",
                vec![],
                7,
                15,
                true,
            ),
            (
                "empty_deltas_below_half_density_boundary",
                vec![],
                9,
                17,
                false,
            ),
            (
                "existing_delta_low_density_below_count_limit",
                vec![make_seg(0, 100, 4)],
                0,
                4,
                false,
            ),
            (
                "existing_delta_combined_at_half_density_boundary",
                vec![make_seg(0, 4, 4)],
                4,
                8,
                false,
            ),
            (
                "existing_delta_combined_above_density_threshold",
                vec![make_seg(0, 4, 4)],
                0,
                4,
                true,
            ),
            (
                "existing_delta_below_absolute_count_limit",
                vec![make_seg(0, 1000, 63)],
                0,
                0,
                false,
            ),
            (
                "existing_delta_at_absolute_count_limit",
                vec![make_seg(0, 1000, 63)],
                0,
                1,
                true,
            ),
            (
                "overflow_safe_huge_records_below_count_limit",
                vec![make_seg(0, u64::MAX, 8)],
                0,
                0,
                false,
            ),
            (
                "overflow_safe_huge_tombstones_across_segments",
                vec![make_seg(0, 0, u64::MAX), make_seg(1, 0, u64::MAX)],
                usize::MAX,
                usize::MAX,
                true,
            ),
            (
                "overflow_safe_huge_upserts_zero_deletes",
                vec![],
                usize::MAX,
                usize::MAX,
                false,
            ),
            (
                "changed_less_than_upserts_saturates_to_zero_deletes",
                vec![],
                10,
                5,
                false,
            ),
        ];
        for (name, existing, upserts, changed, expected) in cases {
            let actual = assess_delta_tombstone_vacuum(&existing, upserts, changed);
            assert_eq!(actual, expected, "case {name}");
        }
    }

    #[tokio::test]
    async fn tombstone_heavy_batch_triggers_vacuum_and_preserves_live_keys() {
        let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let id = IndexId {
            tenant: "t-vacuum".into(),
            index: "idx-vacuum".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Euclidean,
        };
        let anchors: [[f32; 4]; 4] = [
            [10.0, 0.0, 0.0, 0.0],
            [-10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [0.0, -10.0, 0.0, 0.0],
        ];
        let mut records = BTreeMap::new();
        let mut seq = 0u64;
        for (group, anchor) in anchors.iter().enumerate() {
            for i in 0..16usize {
                seq += 1;
                let key = format!("doc-g{group}-{i:02}");
                let mut vector = anchor.to_vec();
                vector[0] += (i as f32) * 0.01;
                vector[1] += ((i % 4) as f32) * 0.01;
                records.insert(
                    key.clone(),
                    VersionedDocument {
                        sequence: seq,
                        document: Document {
                            key,
                            vector,
                            metadata: BTreeMap::from([(
                                "group".into(),
                                serde_json::json!(group as i64),
                            )]),
                            text: None,
                        },
                    },
                );
            }
        }

        let metrics = Arc::new(Metrics::default());
        let budget = BuildPageBudget::new(64 * 1024 * 1024, metrics.clone()).unwrap();
        let training_budget = BuildCentroidTrainingBudget::new(64 * 1024 * 1024, metrics).unwrap();
        let build_cfg = || CentroidBuild {
            cpu: Arc::new(tokio::sync::Semaphore::new(2)),
            training_budget: training_budget.clone(),
            encoding: Some(CompactEncoding::ExRaBitQ4),
            local_rerank: true,
            bundle_profile: None,
            scaled: None,
            hierarchical_ivf: Some(HierarchicalBuildConfig {
                options: s3v_index::HierarchicalTrainingOptions {
                    l0_clusters: 4,
                    l1_per_l0: 2,
                    target_posting_bytes: 256,
                    samples_per_centroid: 16,
                    max_distance_coordinates: 1_000_000,
                    seed: 42,
                    colocated_max_bytes: None,
                },
                spill_dir: None,
                max_l1_delta_segments: 4,
                columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
                write_l0_filter_hints: false,
                allow_text_delta_segments: false,
            }),
        };

        // 1. Seed full hierarchical checkpoint (64 docs).
        let VectorCheckpointOutcome::Built(cp1) = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::new(),
            records.clone(),
            &budget,
            Some(build_cfg()),
            true,
        )
        .await
        .unwrap() else {
            panic!("expected cp1 built");
        };
        assert_eq!(cp1.mode, CheckpointBuildMode::HierarchicalFull);
        let manifest1 = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: seq,
            object: cp1.object,
        };

        // 2. Append one pure-vector delta upsert in cluster 0 (below delta limit 4).
        seq += 1;
        let keep_key = "doc-delta-keep".to_string();
        let keep_doc = VersionedDocument {
            sequence: seq,
            document: Document {
                key: keep_key.clone(),
                vector: vec![10.05, 0.02, 0.0, 0.0],
                metadata: BTreeMap::from([("group".into(), serde_json::json!(0i64))]),
                text: None,
            },
        };
        records.insert(keep_key.clone(), keep_doc.clone());
        let VectorCheckpointOutcome::Built(cp_delta) =
            save_vector_checkpoint_with_options_observed(
                &store,
                &id,
                &Snapshot {
                    schema: schema.clone(),
                    cursor: seq,
                    wal_floor: 0,
                    manifest: Some(manifest1),
                    slot_cut: None,
                    wal: vec![],
                },
                &BTreeSet::from([keep_key.clone()]),
                BTreeMap::from([(keep_key.clone(), keep_doc)]),
                &budget,
                Some(build_cfg()),
                true,
            )
            .await
            .unwrap()
        else {
            panic!("expected cp_delta built");
        };
        assert_eq!(cp_delta.mode, CheckpointBuildMode::DeltaSegment);
        assert_eq!(cp_delta.delta_skip_reason, IncrementalFallbackReason::None);
        let manifest_delta = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 2,
            indexed_through: seq,
            object: cp_delta.object,
        };

        // 3. Delete 8 docs from cluster 0 with 0 upserts -> triggers TombstoneVacuum consolidation
        //    (8 tombstones / 9 total mutations) even though delta chain length is only 1 < 4.
        seq += 1;
        let mut delete_keys = BTreeSet::new();
        for i in 0..8usize {
            let k = format!("doc-g0-{i:02}");
            records.remove(&k);
            delete_keys.insert(k);
        }
        let VectorCheckpointOutcome::Built(cp_vac) = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: Some(manifest_delta),
                slot_cut: None,
                wal: vec![],
            },
            &delete_keys,
            BTreeMap::new(),
            &budget,
            Some(build_cfg()),
            true,
        )
        .await
        .unwrap() else {
            panic!("expected cp_vac built");
        };
        assert_eq!(cp_vac.mode, CheckpointBuildMode::IncrementalL1);
        assert_eq!(
            cp_vac.fallback_reason,
            IncrementalFallbackReason::TombstoneVacuum
        );
        assert_eq!(
            cp_vac.delta_skip_reason,
            IncrementalFallbackReason::TombstoneVacuum
        );
        assert_eq!(cp_vac.fallback_reason.as_label(), "tombstone_vacuum");

        let cp_vac_manifest = read_manifest(&store, &id, &schema, seq, &cp_vac.object)
            .await
            .unwrap();
        assert!(
            cp_vac_manifest.delta_segments.is_none(),
            "tombstone vacuum must consolidate pending delta segments"
        );
        let (live_records, _) = read_record_pages(
            &store,
            &id,
            &schema,
            seq,
            &cp_vac_manifest,
            RecordSelection::All,
        )
        .await
        .unwrap();
        let expected_keys: BTreeSet<String> = records.keys().cloned().collect();
        let actual_keys: BTreeSet<String> = live_records.keys().cloned().collect();
        assert_eq!(actual_keys, expected_keys);
        assert_eq!(actual_keys.len(), 57);
        assert!(actual_keys.contains(&keep_key));

        let g0_filter = s3v_filter::Filter::Eq {
            field: "group".into(),
            value: serde_json::json!(0i64),
        };
        let expected_g0 = exact_keys(&records, &g0_filter);
        let actual_g0 = run_filtered_query(
            &store,
            &id,
            &schema,
            seq,
            cp_vac.object,
            &[10.0, 0.0, 0.0, 0.0],
            &g0_filter,
            cp_vac_manifest.hierarchical_ivf.as_ref().unwrap().l0_count,
            records.len() + 4,
        )
        .await;
        assert_eq!(actual_g0, expected_g0);
        assert_eq!(actual_g0.len(), 9);
    }

    #[tokio::test]
    async fn tombstone_vacuum_with_single_l0_preserves_dual_attribution() {
        let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let id = IndexId {
            tenant: "t-vacuum-l0-one".into(),
            index: "idx-vacuum-l0-one".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Euclidean,
        };
        let mut records = BTreeMap::new();
        let mut seq = 0u64;
        for i in 0..16usize {
            seq += 1;
            let key = format!("doc-{i:02}");
            records.insert(
                key.clone(),
                VersionedDocument {
                    sequence: seq,
                    document: Document {
                        key,
                        vector: vec![1.0 + (i as f32) * 0.05, ((i % 4) as f32) * 0.02, 0.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            );
        }

        let metrics = Arc::new(Metrics::default());
        let budget = BuildPageBudget::new(64 * 1024 * 1024, metrics.clone()).unwrap();
        let training_budget = BuildCentroidTrainingBudget::new(64 * 1024 * 1024, metrics).unwrap();
        let build_cfg = || CentroidBuild {
            cpu: Arc::new(tokio::sync::Semaphore::new(2)),
            training_budget: training_budget.clone(),
            encoding: Some(CompactEncoding::ExRaBitQ4),
            local_rerank: true,
            bundle_profile: None,
            scaled: None,
            hierarchical_ivf: Some(HierarchicalBuildConfig {
                options: s3v_index::HierarchicalTrainingOptions {
                    l0_clusters: 1,
                    l1_per_l0: 2,
                    target_posting_bytes: 256,
                    samples_per_centroid: 16,
                    max_distance_coordinates: 1_000_000,
                    seed: 42,
                    colocated_max_bytes: None,
                },
                spill_dir: None,
                max_l1_delta_segments: 4,
                columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
                write_l0_filter_hints: false,
                allow_text_delta_segments: false,
            }),
        };

        // 1. Seed a single-L0 hierarchical checkpoint (l0_count == 1).
        let VectorCheckpointOutcome::Built(cp1) = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: vec![],
            },
            &BTreeSet::new(),
            records.clone(),
            &budget,
            Some(build_cfg()),
            true,
        )
        .await
        .unwrap() else {
            panic!("expected cp1 built");
        };
        assert_eq!(cp1.mode, CheckpointBuildMode::HierarchicalFull);
        let cp1_manifest = read_manifest(&store, &id, &schema, seq, &cp1.object)
            .await
            .unwrap();
        assert_eq!(cp1_manifest.hierarchical_ivf.as_ref().unwrap().l0_count, 1);
        let manifest1 = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: seq,
            object: cp1.object,
        };

        // 2. Append one pure-vector delta upsert (below delta limit 4).
        seq += 1;
        let keep_key = "doc-delta-keep".to_string();
        let keep_doc = VersionedDocument {
            sequence: seq,
            document: Document {
                key: keep_key.clone(),
                vector: vec![1.02, 0.01, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        records.insert(keep_key.clone(), keep_doc.clone());
        let VectorCheckpointOutcome::Built(cp_delta) =
            save_vector_checkpoint_with_options_observed(
                &store,
                &id,
                &Snapshot {
                    schema: schema.clone(),
                    cursor: seq,
                    wal_floor: 0,
                    manifest: Some(manifest1),
                    slot_cut: None,
                    wal: vec![],
                },
                &BTreeSet::from([keep_key.clone()]),
                BTreeMap::from([(keep_key.clone(), keep_doc)]),
                &budget,
                Some(build_cfg()),
                true,
            )
            .await
            .unwrap()
        else {
            panic!("expected cp_delta built");
        };
        assert_eq!(cp_delta.mode, CheckpointBuildMode::DeltaSegment);
        assert_eq!(cp_delta.delta_skip_reason, IncrementalFallbackReason::None);
        let manifest_delta = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 2,
            indexed_through: seq,
            object: cp_delta.object,
        };

        // 3. Delete 8 docs with 0 upserts -> triggers TombstoneVacuum on delta path,
        //    then hierarchical_ivf returns BaseIneligible because l0_count <= 1.
        //    Both reasons must be preserved on CheckpointBuildOutcome.
        seq += 1;
        let mut delete_keys = BTreeSet::new();
        for i in 0..8usize {
            let k = format!("doc-{i:02}");
            records.remove(&k);
            delete_keys.insert(k);
        }
        let VectorCheckpointOutcome::Built(cp_vac) = save_vector_checkpoint_with_options_observed(
            &store,
            &id,
            &Snapshot {
                schema: schema.clone(),
                cursor: seq,
                wal_floor: 0,
                manifest: Some(manifest_delta),
                slot_cut: None,
                wal: vec![],
            },
            &delete_keys,
            BTreeMap::new(),
            &budget,
            Some(build_cfg()),
            true,
        )
        .await
        .unwrap() else {
            panic!("expected cp_vac built");
        };
        assert_eq!(cp_vac.mode, CheckpointBuildMode::HierarchicalFull);
        assert_eq!(
            cp_vac.fallback_reason,
            IncrementalFallbackReason::BaseIneligible
        );
        assert_eq!(
            cp_vac.delta_skip_reason,
            IncrementalFallbackReason::TombstoneVacuum
        );

        let cp_vac_manifest = read_manifest(&store, &id, &schema, seq, &cp_vac.object)
            .await
            .unwrap();
        assert!(cp_vac_manifest.delta_segments.is_none());
        let (live_records, _) = read_record_pages(
            &store,
            &id,
            &schema,
            seq,
            &cp_vac_manifest,
            RecordSelection::All,
        )
        .await
        .unwrap();
        let expected_keys: BTreeSet<String> = records.keys().cloned().collect();
        let actual_keys: BTreeSet<String> = live_records.keys().cloned().collect();
        assert_eq!(actual_keys, expected_keys);
        assert_eq!(actual_keys.len(), 9);
        assert!(actual_keys.contains(&keep_key));
    }
}
