//! Immutable bounded checkpoint objects; metadata publication belongs to the engine.
use crate::{
    Error, Result,
    model::{FORMAT_VERSION, IndexId, IndexSchema, MAX_BATCH_BYTES, ObjectRef, VersionedDocument},
    query,
    storage::{BlobStore, ENVELOPE_HEADER_BYTES, MAX_OBJECT_BYTES, checked_path, checksum},
    text::{
        MAX_ARCHIVE_BYTES, MAX_ARCHIVE_FILES, MAX_CORPUS_BYTES, MAX_CORPUS_RECORDS, TextArchive,
        TextFile,
    },
};
use bytes::Bytes;
use futures::stream::{FuturesUnordered, StreamExt};
use s3v_query::snapshot::{
    CompactPageKind, CompactWorkspaceReservation, SharedCompactWorkspaceBudget,
};
pub(crate) mod candidate_bundles {
    //! Compatibility facade for derived candidate bundles.
    use crate::{Error, Result};

    pub(crate) use s3v_index::candidate_bundles::{BundleProfile, pack};

    pub(crate) fn decode(bytes: &[u8]) -> Result<Vec<(usize, &[u8])>> {
        s3v_index::candidate_bundles::decode(bytes).map_err(Error::from)
    }
}
mod centroid_blocks;
#[cfg(test)]
tokio::task_local! {
    pub(crate) static SHARED_POSTING_UPLOAD_WINDOW: bool;
    pub(crate) static SERIAL_POSTING_UPLOADS: bool;
}
pub(crate) mod flat_training;
pub(crate) use candidate_bundles::BundleProfile;
pub(crate) mod compact_candidates {
    //! Compatibility facade for compact candidate postings.
    use crate::{Error, Result, model::VersionedDocument};
    use bytes::Bytes;

    pub(crate) use s3v_index::compact_candidates::Encoding;

    pub(crate) fn encode_with_metric<'a>(
        encoding: Encoding,
        metric: crate::model::Metric,
        center: &[f64],
        dimension: usize,
        rows: impl IntoIterator<Item = (u32, &'a VersionedDocument)>,
    ) -> Result<Bytes> {
        s3v_index::compact_candidates::encode_with_metric(encoding, metric, center, dimension, rows)
            .map_err(Error::from)
    }

    pub(crate) fn decode(
        payload: &[u8],
        encoding: Encoding,
        dimension: usize,
    ) -> Result<s3v_index::CompactPage<'_>> {
        s3v_index::compact_candidates::decode(payload, encoding, dimension).map_err(Error::from)
    }
}
pub(crate) use compact_candidates::Encoding as CompactEncoding;
mod packed_vectors;
mod page_budget;
mod planning;
pub(crate) use page_budget::{BuildPageBudget, DEFAULT_PAGE_BUDGET_BYTES, MAX_PAGE_BUDGET_BYTES};
mod training_budget;
pub(crate) use training_budget::{
    BuildCentroidTrainingBudget, DEFAULT_TRAINING_BUDGET_BYTES, MAX_TRAINING_BUDGET_BYTES,
    TrainingReservation,
};
pub mod bulk_loader;
pub use bulk_loader::{
    BulkEncoding, BulkInputSource, BulkLoadConfig, BulkLoadReport, BulkPlacement,
    BulkShardSeedResult, DEFAULT_BULK_BATCH_SIZE, DEFAULT_BULK_PAGE_BUDGET_BYTES,
    DEFAULT_BULK_RESERVOIR_CAP, DEFAULT_BULK_SORT_RUN_BYTES, DEFAULT_BULK_WRITER_OWNER,
    bulk_load_shards,
};
mod delta_segments;
pub mod global_read_tree;
mod hierarchical_ivf;
pub(crate) mod protected_view;
pub(crate) mod scaled_flat;
#[allow(unused_imports)]
pub use global_read_tree::{
    DEFAULT_GLOBAL_TREE_L0_CLUSTERS, DEFAULT_GLOBAL_TREE_MULTI_ASSIGN, GlobalReadTreeHead,
    GlobalReadTreeManifest, LoadedGlobalReadTree, MAX_GLOBAL_READ_TREE_L0_CLUSTERS,
    build_and_publish_global_read_tree, build_and_publish_global_read_tree_from_representatives,
    load_global_read_tree,
};
#[allow(unused_imports)]
pub(crate) use hierarchical_ivf::HierarchicalBuildConfig;
mod spill_builder;
mod tree_manifest;
pub(crate) use tree_manifest::TREE_MANIFEST_VERSION;
mod vector_only;
#[cfg(test)]
pub(crate) use centroid_blocks::Cluster as CentroidCluster;
#[allow(unused_imports)]
pub(crate) use centroid_blocks::{
    MAX_BYTES as MAX_CENTROID_BYTES, MAX_PAGES as MAX_CENTROID_PAGES,
};
pub(crate) use centroid_blocks::{
    is_candidate_bundle, read_page as read_centroid_page,
    read_page_with_budget as read_centroid_page_with_budget, read_rerank_page,
    read_rerank_page_selected_with_workspace, read_rerank_page_with_workspace,
};
#[cfg(test)]
use planning::encode_pages;
pub use planning::{CheckpointChild, CheckpointPlan, plan_checkpoint};
use planning::{new_prefix, plan_checkpoint_with_boundaries};
use s3v_format::checkpoint::{PageFilter, RecordPage, RecordPageRange};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};
#[cfg(test)]
pub(crate) use vector_only::save_vector_checkpoint;
#[allow(unused_imports)]
pub(crate) use vector_only::{CentroidBuild, ScaledBuild, save_vector_checkpoint_with_options};

pub const MAX_CANONICAL_BYTES: u64 = s3v_format::layout::MAX_CANONICAL_BYTES;
pub const MAX_RECORD_PAGES: usize = s3v_format::layout::MAX_RECORD_PAGES;
pub const MAX_TEXT_CHUNKS: usize = s3v_format::layout::MAX_TEXT_CHUNKS;
/// Bounded read fan-out keeping combined member+archive reads strictly within
/// `ObjectStoreBlob`'s query lane and `DEFAULT_ENVELOPE_OPERATIONS = 16` even with concurrent foreground traffic.
pub(crate) const LEXICAL_DOWNLOAD_CONCURRENCY: usize = 4;
/// Matches `ENVELOPE_CPU_CONCURRENCY = 4` / `RECORD_PAGE_UPLOAD_WIDTH = 4` so parallel
/// lexical chunk encryption does not trip `Capacity("encryption CPU tasks")`.
#[cfg(feature = "lexical-search")]
pub(crate) const LEXICAL_UPLOAD_CONCURRENCY: usize = 4;
const CHECKPOINT_DEADLINE: Duration = Duration::from_secs(120);
const INDEXED_MANIFEST_VERSION: u32 = 2;
const REUSABLE_MANIFEST_VERSION: u32 = 4;
const VECTOR_MANIFEST_VERSION: u32 = 5;
const PACKED_MANIFEST_VERSION: u32 = 6;
const PACKED_CENTROID_MANIFEST_VERSION: u32 = 7;
const FILTERED_PACKED_MANIFEST_VERSION: u32 = 8;
const COMPACT_PACKED_MANIFEST_VERSION: u32 = 9;
const LOCAL_RERANK_MANIFEST_VERSION: u32 = 10;
const CANDIDATE_BUNDLE_MANIFEST_VERSION: u32 = 11;
const SCALED_FLAT_MANIFEST_VERSION: u32 = 14;
const REUSED_SCALED_FLAT_MANIFEST_VERSION: u32 = 15;

/// Self-contained classification of on-object checkpoint manifest format versions.
enum CheckpointFormat {
    IndexedJson,
    CentroidBlocks,
    ReusableVectorJson,
    VectorOnlyJson,
    PackedVectors,
    PackedCentroidBlocks,
    FilteredPacked,
    CompactPacked,
    LocalRerank,
    CandidateBundles,
    ScaledFlat,
    ReusedScaledFlat,
    TreeManifest,
}

impl CheckpointFormat {
    const fn from_version(version: u32) -> Option<Self> {
        match version {
            INDEXED_MANIFEST_VERSION => Some(Self::IndexedJson),
            centroid_blocks::MANIFEST_VERSION => Some(Self::CentroidBlocks),
            REUSABLE_MANIFEST_VERSION => Some(Self::ReusableVectorJson),
            VECTOR_MANIFEST_VERSION => Some(Self::VectorOnlyJson),
            PACKED_MANIFEST_VERSION => Some(Self::PackedVectors),
            PACKED_CENTROID_MANIFEST_VERSION => Some(Self::PackedCentroidBlocks),
            FILTERED_PACKED_MANIFEST_VERSION => Some(Self::FilteredPacked),
            COMPACT_PACKED_MANIFEST_VERSION => Some(Self::CompactPacked),
            LOCAL_RERANK_MANIFEST_VERSION => Some(Self::LocalRerank),
            CANDIDATE_BUNDLE_MANIFEST_VERSION => Some(Self::CandidateBundles),
            SCALED_FLAT_MANIFEST_VERSION => Some(Self::ScaledFlat),
            REUSED_SCALED_FLAT_MANIFEST_VERSION => Some(Self::ReusedScaledFlat),
            TREE_MANIFEST_VERSION => Some(Self::TreeManifest),
            _ => None,
        }
    }

    const fn is_packed(version: u32) -> bool {
        matches!(
            Self::from_version(version),
            Some(
                Self::PackedVectors
                    | Self::PackedCentroidBlocks
                    | Self::FilteredPacked
                    | Self::CompactPacked
                    | Self::LocalRerank
                    | Self::CandidateBundles
                    | Self::ScaledFlat
                    | Self::ReusedScaledFlat
                    | Self::TreeManifest
            )
        )
    }

    const fn is_vector_only(version: u32) -> bool {
        matches!(Self::from_version(version), Some(Self::VectorOnlyJson))
            || Self::is_packed(version)
    }
}
pub(crate) const MAX_PACKED_RECORD_PAGES: usize = s3v_format::layout::MAX_PACKED_RECORD_PAGES;
pub(crate) const MAX_PACKED_CENTROID_PAGES: usize = s3v_format::layout::MAX_PACKED_CENTROID_PAGES;
pub(crate) const MAX_PACKED_CENTROID_BYTES: u64 = s3v_format::layout::MAX_PACKED_CENTROID_BYTES;
const MAX_PACKED_CANONICAL_BYTES: u64 = s3v_format::layout::MAX_PACKED_CANONICAL_BYTES;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    format_version: u32,
    index: IndexId,
    schema: IndexSchema,
    indexed_through: u64,
    records_pages: Vec<ObjectRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    record_page_ranges: Option<Vec<RecordPageRange>>,
    text_files: Vec<FileRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    centroids: Option<Vec<centroid_blocks::Cluster>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scaled_flat: Option<scaled_flat::ScaledFlatDirectory>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    page_watermarks: Option<Vec<u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lexical_pack: Option<LexicalCheckpointPack>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    record_directory: Option<Vec<tree_manifest::RecordDirChunkRef>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    centroid_directory: Option<Vec<ObjectRef>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lexical_packs: Option<Vec<tree_manifest::LexicalShardPack>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hierarchical_ivf: Option<hierarchical_ivf::HierarchicalIvfDirectory>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    delta_segments: Option<Vec<delta_segments::DeltaSegmentRef>>,
    #[serde(skip)]
    pub(super) l0_centers_cache: Option<Vec<Vec<f64>>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LexicalCheckpointPack {
    files: Vec<FileRef>,
    members: ObjectRef,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    members_extra_chunks: Vec<ObjectRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    members_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    members_sha256: Option<String>,
    doc_count: u64,
    total_tokens: u64,
}
impl Checkpoint {
    async fn load_scaled_centers(&mut self, store: &dyn BlobStore) -> Result<()> {
        if let Some(directory) = &self.scaled_flat {
            directory
                .hydrate(
                    store,
                    self.centroids.as_mut().expect("validated scaled directory"),
                    self.schema.dimension,
                )
                .await?;
        }
        if let Some(directory) = &self.hierarchical_ivf
            && self.l0_centers_cache.is_none()
        {
            self.l0_centers_cache = Some(
                directory
                    .hydrate_l0_centers(store, self.schema.dimension)
                    .await?,
            );
        }
        Ok(())
    }

    fn packed(&self) -> bool {
        CheckpointFormat::is_packed(self.format_version)
    }

    fn hierarchical_l0_watermark(&self, l0: usize) -> u64 {
        if let Some(dir) = &self.hierarchical_ivf {
            if let Some(&watermark) = dir.l1_partition_watermarks.get(l0) {
                return watermark;
            }
            if let Some(first_delta) = self.delta_segments.as_deref().and_then(|d| d.first()) {
                return first_delta.base_through;
            }
        }
        self.indexed_through
    }

    fn centroid_page_watermark(&self, reference: &ObjectRef) -> u64 {
        if self.hierarchical_ivf.is_some() {
            if let Some((_, family, l0_str, _, _)) =
                hierarchical_ivf::parse_l1_page_key(&reference.key)
                && (family == "l1-postings" || family == "l1-rerank")
                && let Ok(l0) = l0_str.parse::<usize>()
                && l0_str == l0.to_string()
            {
                return self.hierarchical_l0_watermark(l0);
            }
            if let Some(first_delta) = self.delta_segments.as_deref().and_then(|d| d.first()) {
                return first_delta.base_through;
            }
        }
        self.scaled_flat
            .as_ref()
            .map_or(self.indexed_through, |directory| {
                directory.page_watermark(reference, self.indexed_through)
            })
    }

    fn compact_encoding(&self) -> Option<CompactEncoding> {
        if let Some(directory) = &self.hierarchical_ivf {
            return directory.compact_encoding;
        }
        self.centroids.as_ref()?.first()?.encoding
    }

    fn vector_only(&self) -> bool {
        CheckpointFormat::is_vector_only(self.format_version)
    }

    fn record_limits(&self) -> (usize, u64) {
        if self.format_version == TREE_MANIFEST_VERSION {
            (
                s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES,
                s3v_format::layout::MAX_TREE_CANONICAL_BYTES,
            )
        } else if self.packed() {
            (MAX_PACKED_RECORD_PAGES, MAX_PACKED_CANONICAL_BYTES)
        } else {
            (MAX_RECORD_PAGES, MAX_CANONICAL_BYTES)
        }
    }
}

fn strip_optional_manifest_hints(checkpoint: &mut Checkpoint) {
    if let Some(ranges) = &mut checkpoint.record_page_ranges {
        for range in ranges {
            range.set_filter_bits(None);
        }
    }
    if let Some(clusters) = &mut checkpoint.centroids {
        for cluster in clusters {
            cluster.filter_hints = None;
        }
    }
    if let Some(deltas) = &mut checkpoint.delta_segments {
        for seg in deltas {
            for range in &mut seg.record_page_ranges {
                range.set_filter_bits(None);
            }
        }
    }
}

fn encode_manifest_within_limit(checkpoint: &mut Checkpoint) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(checkpoint)?;
    if bytes.len() > MAX_BATCH_BYTES {
        strip_optional_manifest_hints(checkpoint);
        bytes = serde_json::to_vec(checkpoint)?;
    }
    if bytes.len() > MAX_BATCH_BYTES {
        return Err(Error::Capacity("checkpoint manifest exceeds 1 MiB".into()));
    }
    Ok(bytes)
}

fn is_packed_page(reference: &ObjectRef) -> bool {
    reference.key.rsplit('/').nth(1) == Some("packed-records")
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FileRef {
    name: String,
    chunks: Vec<ObjectRef>,
    bytes: u64,
    sha256: String,
}
pub async fn save_checkpoint(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    records: &BTreeMap<String, VersionedDocument>,
    archive: &TextArchive,
) -> Result<ObjectRef> {
    save_checkpoint_with_ranges(store, id, schema, indexed_through, records, archive, false).await
}

pub(crate) async fn save_indexed_checkpoint(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    records: &BTreeMap<String, VersionedDocument>,
    archive: &TextArchive,
) -> Result<ObjectRef> {
    save_checkpoint_with_ranges(store, id, schema, indexed_through, records, archive, true).await
}

pub(crate) async fn save_centroid_checkpoint(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
    archive: &TextArchive,
    build: CentroidBuild,
) -> Result<ObjectRef> {
    if !centroid_blocks::eligible(schema, records.len()) {
        return save_indexed_checkpoint(store, id, schema, cursor, records, archive).await;
    }
    let plan = plan_checkpoint(id, schema, cursor, records, archive, &new_prefix(id))?;
    let permit = build
        .cpu
        .try_acquire_owned()
        .map_err(|_| Error::Capacity("CPU operations".into()))?;
    let permit = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
        permit,
        "checkpoint_centroids",
        || "checkpoint_build",
    );
    let training_budget = build.training_budget;
    let (training_id, training_schema, training_records) =
        (id.clone(), schema.clone(), records.clone());
    let trained = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let reservation =
            training_budget.reserve_worker(training_records.len(), training_schema.dimension)?;
        let planned =
            centroid_blocks::plan(&training_id, &training_schema, cursor, &training_records);
        #[cfg(test)]
        let planned = training_budget.complete_worker_for_test(planned);
        drop(reservation);
        #[cfg(test)]
        training_budget.after_reservation_for_test();
        planned
    })
    .await
    .map_err(|_| Error::Dependency("centroid build failed".into()))??;
    upload_checkpoint(store, plan, true, trained, None).await
}

async fn save_checkpoint_with_ranges(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    records: &BTreeMap<String, VersionedDocument>,
    archive: &TextArchive,
    indexed: bool,
) -> Result<ObjectRef> {
    let plan = plan_checkpoint(
        id,
        schema,
        indexed_through,
        records,
        archive,
        &new_prefix(id),
    )?;
    upload_checkpoint(store, plan, indexed, None, None).await
}

pub(crate) struct ReusableBase<'a> {
    pub manifest: &'a crate::model::ManifestRef,
    pub changed: Option<&'a BTreeSet<String>>,
}

pub(crate) async fn save_reusable_checkpoint(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
    archive: &TextArchive,
    base: Option<ReusableBase<'_>>,
) -> Result<ObjectRef> {
    // The caller's reader pin or claimed job holds the base generation
    // through publication. Reuse only references reachable from that base.
    let prior = match &base {
        Some(base) => Some(
            read_manifest(
                store,
                id,
                schema,
                base.manifest.indexed_through,
                &base.manifest.object,
            )
            .await?,
        ),
        None => None,
    };
    let boundaries = prior
        .as_ref()
        .and_then(|prior| prior.record_page_ranges.as_deref())
        .unwrap_or_default();
    let prefix = new_prefix(id);
    let plan = match plan_checkpoint_with_boundaries(
        id, schema, cursor, records, archive, &prefix, boundaries,
    ) {
        Err(Error::Capacity(_)) if !boundaries.is_empty() => {
            plan_checkpoint(id, schema, cursor, records, archive, &prefix)?
        }
        result => result?,
    };
    let mut reused = BTreeMap::new();
    if let Some(prior) = prior
        && let Some(ranges) = &prior.record_page_ranges
    {
        let mut old = ranges.iter().enumerate().peekable();
        for (position, range) in plan.record_page_ranges.iter().enumerate() {
            while old
                .peek()
                .is_some_and(|(_, prior)| prior.first() < range.first())
            {
                old.next();
            }
            let Some(&(old_position, old_range)) = old.peek() else {
                break;
            };
            if old_range.first() != range.first() || old_range.last() != range.last() {
                continue;
            }
            let reference = &prior.records_pages[old_position];
            if is_packed_page(reference) {
                continue;
            }
            let watermark = prior
                .page_watermarks
                .as_ref()
                .map_or(prior.indexed_through, |watermarks| watermarks[old_position]);
            if base
                .as_ref()
                .and_then(|base| base.changed)
                .is_some_and(|changed| {
                    changed
                        .range::<str, _>((
                            std::ops::Bound::Included(range.first()),
                            std::ops::Bound::Included(range.last()),
                        ))
                        .next()
                        .is_none()
                })
            {
                // The input was loaded and validated from this exact base.
                // With equal endpoints and no replayed key in the interval,
                // the inherited page already contains these live versions.
                reused.insert(
                    position,
                    (reference.clone(), watermark, old_range.plaintext_bytes()),
                );
                continue;
            }
            let payload = store.get(reference).await?;
            if payload.len() as u64 != old_range.plaintext_bytes() {
                return Err(corrupt("reusable page length disagrees with manifest"));
            }
            let previous = decode_record_page(&payload, id, schema, watermark)?;
            let current =
                decode_record_page(plan.children[position].plaintext(), id, schema, cursor)?;
            if previous.records() == current.records()
                && previous
                    .records()
                    .iter()
                    .zip(current.records())
                    .all(|(old, new)| {
                        old.document
                            .vector
                            .iter()
                            .zip(&new.document.vector)
                            .all(|(old, new)| old.to_bits() == new.to_bits())
                    })
            {
                reused.insert(
                    position,
                    (reference.clone(), watermark, payload.len() as u64),
                );
            }
        }
    }
    upload_checkpoint(store, plan, true, None, Some(reused)).await
}

type ReusedPages = BTreeMap<usize, (ObjectRef, u64, u64)>;

async fn upload_checkpoint(
    store: &dyn BlobStore,
    mut plan: CheckpointPlan<'_>,
    indexed: bool,
    centroids: Option<centroid_blocks::PlannedClusters>,
    reused: Option<ReusedPages>,
) -> Result<ObjectRef> {
    tokio::time::timeout(CHECKPOINT_DEADLINE, async {
        let mut watermarks = reused
            .as_ref()
            .map(|_| vec![plan.indexed_through; plan.record_page_ranges.len()]);
        let mut references = vec![None; plan.children().len()];
        let mut uploads = Vec::new();
        for (position, child) in plan.children.iter().enumerate() {
            if let Some((reference, watermark, bytes)) =
                reused.as_ref().and_then(|pages| pages.get(&position))
            {
                references[position] = Some(reference.clone());
                watermarks.as_mut().expect("reusable checkpoint")[position] = *watermark;
                plan.record_page_ranges[position].set_plaintext_bytes(*bytes);
            } else {
                uploads.push((position, child.key().to_owned(), child.upload_bytes()));
            }
        }
        let uploaded: Vec<(usize, ObjectRef)> = {
            use futures::{StreamExt, TryStreamExt};
            futures::stream::iter(uploads)
                .map(|(position, key, bytes)| async move {
                    Ok::<_, Error>((position, store.put(&key, bytes).await?))
                })
                .buffered(4)
                .try_collect()
                .await?
        };
        for (position, reference) in uploaded {
            references[position] = Some(reference);
        }
        let references: Vec<ObjectRef> = references
            .into_iter()
            .map(|reference| reference.expect("every checkpoint child is reused or uploaded"))
            .collect();
        let directory = match centroids {
            Some(clusters) => Some(
                centroid_blocks::upload(store, &plan.prefix, "centroids", None, None, clusters)
                    .await?,
            ),
            None => None,
        };
        let manifest = plan.manifest_with_ranges(&references, indexed, directory, watermarks)?;
        let reference = store.put(manifest.key(), manifest.upload_bytes()).await?;
        manifest_prefix(&plan.id, &reference)?;
        Ok(reference)
    })
    .await
    .map_err(|_| Error::UnknownOutcome)?
}

/// Load canonical records and the lexical archive for full snapshot consumers.
pub async fn load_checkpoint(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    reference: &ObjectRef,
) -> Result<(BTreeMap<String, VersionedDocument>, TextArchive)> {
    let (records, archive) =
        load_checkpoint_with_optional_text(store, id, schema, indexed_through, reference).await?;
    Ok((
        records,
        archive.unwrap_or(TextArchive {
            format_version: FORMAT_VERSION,
            files: vec![],
        }),
    ))
}

pub(crate) async fn load_checkpoint_with_optional_text(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    reference: &ObjectRef,
) -> Result<(BTreeMap<String, VersionedDocument>, Option<TextArchive>)> {
    tokio::time::timeout(CHECKPOINT_DEADLINE, async {
        let mut checkpoint = read_manifest(store, id, schema, indexed_through, reference).await?;
        checkpoint.load_scaled_centers(store).await?;
        let (mut records, _) = read_record_pages(
            store,
            id,
            schema,
            indexed_through,
            &checkpoint,
            RecordSelection::All,
        )
        .await?;
        if let Some(deltas) = &checkpoint.delta_segments {
            let (tombstones, delta_upserts) =
                delta_segments::load_delta_overlay(store, id, schema, deltas).await?;
            for key in tombstones {
                records.remove(&key);
            }
            for (key, doc) in delta_upserts {
                records.insert(key, doc);
            }
        }
        if let Some(clusters) = &checkpoint.centroids {
            if let Some(encoding) = checkpoint.compact_encoding() {
                centroid_blocks::verify_compact(store, &checkpoint, clusters, encoding, &records)
                    .await?;
            } else {
                centroid_blocks::verify(
                    store,
                    id,
                    schema,
                    |reference| checkpoint.centroid_page_watermark(reference),
                    clusters,
                    &records,
                )
                .await?;
            }
        }
        let archive = if checkpoint.vector_only() {
            None
        } else {
            Some(read_text_archive(store, checkpoint.text_files).await?)
        };
        Ok((records, archive))
    })
    .await
    .map_err(|_| Error::Dependency("checkpoint read deadline exceeded".into()))?
}

/// Load the canonical records needed for vector ranking. Validate all manifest
/// references, and fetch only the payloads used by this query.
pub(crate) async fn load_checkpoint_records(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    reference: &ObjectRef,
) -> Result<(BTreeMap<String, VersionedDocument>, u64)> {
    tokio::time::timeout(CHECKPOINT_DEADLINE, async {
        let checkpoint = read_manifest(store, id, schema, indexed_through, reference).await?;
        let (mut records, mut bytes) = read_record_pages(
            store,
            id,
            schema,
            indexed_through,
            &checkpoint,
            RecordSelection::All,
        )
        .await?;
        if let Some(deltas) = &checkpoint.delta_segments {
            let (tombstones, delta_upserts) =
                delta_segments::load_delta_overlay(store, id, schema, deltas).await?;
            for key in tombstones {
                records.remove(&key);
            }
            for (key, doc) in delta_upserts {
                records.insert(key, doc);
            }
            for delta in deltas {
                for range in &delta.record_page_ranges {
                    bytes = bytes
                        .checked_add(range.plaintext_bytes())
                        .ok_or_else(|| corrupt("canonical byte count overflow"))?;
                }
            }
        }
        Ok((records, bytes))
    })
    .await
    .map_err(|_| Error::Dependency("checkpoint read deadline exceeded".into()))?
}

pub(crate) async fn load_checkpoint_keys(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    reference: &ObjectRef,
    keys: &BTreeSet<&str>,
) -> Result<BTreeMap<String, VersionedDocument>> {
    tokio::time::timeout(CHECKPOINT_DEADLINE, async {
        let checkpoint = read_manifest(store, id, schema, indexed_through, reference).await?;
        let (mut records, _) = read_record_pages(
            store,
            id,
            schema,
            indexed_through,
            &checkpoint,
            RecordSelection::Keys(keys),
        )
        .await?;
        if let Some(deltas) = &checkpoint.delta_segments {
            let (tombstones, delta_upserts) =
                delta_segments::load_delta_overlay_for_keys(store, id, schema, deltas, keys)
                    .await?;
            for key in tombstones {
                records.remove(&key);
            }
            for (key, doc) in delta_upserts {
                records.insert(key, doc);
            }
        }
        Ok(records)
    })
    .await
    .map_err(|_| Error::Dependency("checkpoint read deadline exceeded".into()))?
}

/// Read at most `limit` canonical records after `after`, excluding keys
/// superseded by the pinned WAL. Legacy manifests scan all pages.
pub(crate) async fn load_checkpoint_page(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    manifest: &crate::model::ManifestRef,
    selection: PageSelection<'_>,
) -> Result<BTreeMap<String, VersionedDocument>> {
    let checkpoint = read_manifest(
        store,
        id,
        schema,
        manifest.indexed_through,
        &manifest.object,
    )
    .await?;
    if let Some(deltas) = &checkpoint.delta_segments {
        let (tombstones, delta_upserts) =
            delta_segments::load_delta_overlay(store, id, schema, deltas).await?;
        let mut effective_changed: BTreeSet<&str> = selection.changed.iter().copied().collect();
        for key in &tombstones {
            effective_changed.insert(key.as_str());
        }
        for key in delta_upserts.keys() {
            effective_changed.insert(key.as_str());
        }
        let (mut records, _) = read_record_pages(
            store,
            id,
            schema,
            manifest.indexed_through,
            &checkpoint,
            RecordSelection::Page(PageSelection {
                after: selection.after,
                limit: selection.limit,
                changed: &effective_changed,
            }),
        )
        .await?;
        for (key, doc) in delta_upserts {
            if key.as_str() > selection.after && !selection.changed.contains(key.as_str()) {
                records.insert(key, doc);
            }
        }
        while records.len() > selection.limit {
            records.pop_last();
        }
        return Ok(records);
    }
    let (records, _) = read_record_pages(
        store,
        id,
        schema,
        manifest.indexed_through,
        &checkpoint,
        RecordSelection::Page(selection),
    )
    .await?;
    Ok(records)
}

pub(crate) struct PageSelection<'a> {
    pub after: &'a str,
    pub limit: usize,
    pub changed: &'a BTreeSet<&'a str>,
}

enum RecordSelection<'a> {
    All,
    Ordinal(usize),
    Keys(&'a BTreeSet<&'a str>),
    Page(PageSelection<'a>),
}

async fn read_manifest(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    reference: &ObjectRef,
) -> Result<Checkpoint> {
    query::validate_id(id)?;
    query::validate_schema(schema)?;
    let prefix = manifest_prefix(id, reference)?;
    let payload = store.get(reference).await?;
    let mut checkpoint: Checkpoint = decode(&payload)?;
    if checkpoint.format_version == TREE_MANIFEST_VERSION {
        tree_manifest::validate_root_shape(&checkpoint, id, schema, indexed_through, &prefix)?;
        tree_manifest::hydrate_checkpoint(store, &mut checkpoint).await?;
    } else if checkpoint.record_directory.is_some()
        || checkpoint.centroid_directory.is_some()
        || checkpoint.lexical_packs.is_some()
        || checkpoint.hierarchical_ivf.is_some()
    {
        return Err(corrupt(
            "legacy manifest cannot carry tree directory fields",
        ));
    }
    validate_checkpoint(&checkpoint, id, schema, indexed_through, &prefix)?;
    Ok(checkpoint)
}

async fn read_record_pages(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    checkpoint: &Checkpoint,
    selection: RecordSelection<'_>,
) -> Result<(BTreeMap<String, VersionedDocument>, u64)> {
    let (records, canonical_bytes, _) = read_record_pages_with_workspace(
        store,
        id,
        schema,
        indexed_through,
        checkpoint,
        selection,
        None,
        #[cfg(test)]
        false,
    )
    .await?;
    Ok((records, canonical_bytes))
}

// Keep every covered retained allocation in one value ahead of the reservation.
// Fields also drop in declaration order: records and validation state precede
// the test witness, which can prove their reservation is still held during cleanup.
struct CanonicalPageBody {
    records: BTreeMap<String, VersionedDocument>,
    last_key: Option<String>,
    sequences: BTreeSet<u64>,
    canonical_bytes: u64,
    #[cfg(test)]
    _drop_probe: Option<CanonicalDropProbe>,
}

impl CanonicalPageBody {
    fn new(
        _workspace: Option<&SharedCompactWorkspaceBudget>,
        #[cfg(test)] drop_order_probe: bool,
    ) -> Self {
        Self {
            records: BTreeMap::new(),
            last_key: None,
            sequences: BTreeSet::new(),
            canonical_bytes: 0,
            #[cfg(test)]
            _drop_probe: drop_order_probe.then(|| {
                CanonicalDropProbe(
                    _workspace
                        .expect("canonical drop probes require a workspace")
                        .clone(),
                )
            }),
        }
    }
}

#[cfg(test)]
struct CanonicalDropProbe(SharedCompactWorkspaceBudget);

#[cfg(test)]
impl Drop for CanonicalDropProbe {
    fn drop(&mut self) {
        assert!(
            self.0.reserved_bytes() > 0,
            "canonical records must be dropped before their workspace reservation"
        );
    }
}

pub(super) struct RecordPageSpec<'a> {
    pub(super) id: &'a IndexId,
    pub(super) schema: &'a IndexSchema,
    pub(super) reference: &'a ObjectRef,
    pub(super) range: Option<(&'a str, &'a str, u64, Option<&'a PageFilter>)>,
    pub(super) watermark: u64,
    pub(super) max_canonical_bytes: u64,
}

fn apply_record_page_payload(
    spec: RecordPageSpec<'_>,
    workspace: Option<&SharedCompactWorkspaceBudget>,
    payload: &[u8],
    selection: &RecordSelection<'_>,
    page: &mut CanonicalPageBody,
    page_reservation: &mut Option<CompactWorkspaceReservation>,
) -> Result<()> {
    let id = spec.id;
    let schema = spec.schema;
    if spec
        .range
        .is_some_and(|(_, _, plaintext_bytes, _)| plaintext_bytes != payload.len() as u64)
    {
        return Err(corrupt("record page length disagrees with manifest"));
    }
    page.canonical_bytes = page
        .canonical_bytes
        .checked_add(payload.len() as u64)
        .ok_or_else(|| corrupt("canonical size overflow"))?;
    if page.canonical_bytes > spec.max_canonical_bytes {
        return Err(corrupt("canonical byte limit"));
    }
    let watermark = spec.watermark;
    let records_in_page = if is_packed_page(spec.reference) {
        if let Some(workspace) = workspace {
            // Cheap framing/scope validation precedes admission; owned document
            // JSON, vector and map materialization follows it. No second read.
            let stats = packed_vectors::inspect_packed_records(payload, id, schema, watermark)?;
            *page_reservation = Some(
                workspace
                    .retain_page_records(stats, schema.dimension, CompactPageKind::Canonical)
                    .map_err(Error::from)?,
            );
        }
        packed_vectors::decode_packed_records(payload, id, schema, watermark)?
    } else {
        if let Some(workspace) = workspace {
            let stats = inspect_canonical_page(payload, id, schema, watermark)?;
            *page_reservation = Some(
                workspace
                    .retain_canonical_records(stats, schema.dimension)
                    .map_err(Error::from)?,
            );
        }
        decode_record_page(payload, id, schema, watermark)?.into_records()
    };
    if let Some((expected_first, expected_last, _, filter_bits)) = spec.range {
        if records_in_page.first().map(|r| r.document.key.as_str()) != Some(expected_first)
            || records_in_page.last().map(|r| r.document.key.as_str()) != Some(expected_last)
        {
            return Err(corrupt("record page range disagrees with contents"));
        }
        if let Some(bits) = filter_bits {
            let actual = PageFilter::from_records(&records_in_page);
            if *bits != actual {
                return Err(corrupt("record page filter disagrees with contents"));
            }
        }
    }
    for record in records_in_page {
        validate_record(schema, watermark, &record)
            .map_err(|_| corrupt("invalid canonical record"))?;
        if page
            .last_key
            .as_ref()
            .is_some_and(|key| key >= &record.document.key)
            || !page.sequences.insert(record.sequence)
        {
            return Err(corrupt(
                "canonical keys or sequences are not unique/ordered",
            ));
        }
        page.last_key = Some(record.document.key.clone());
        let key = record.document.key.as_str();
        let include = match selection {
            RecordSelection::All | RecordSelection::Ordinal(_) => true,
            RecordSelection::Keys(keys) => keys.contains(key),
            RecordSelection::Page(page_sel) => {
                page.records.len() < page_sel.limit
                    && key > page_sel.after
                    && !page_sel.changed.contains(key)
            }
        };
        if include {
            page.records.insert(record.document.key.clone(), record);
        }
    }
    Ok(())
}

pub(super) async fn read_single_record_page_with_workspace(
    store: &dyn BlobStore,
    spec: RecordPageSpec<'_>,
    workspace: Option<&SharedCompactWorkspaceBudget>,
    #[cfg(test)] drop_order_probe: bool,
) -> Result<(
    BTreeMap<String, VersionedDocument>,
    u64,
    Option<CompactWorkspaceReservation>,
)> {
    let mut page_reservation = None;
    let mut page = CanonicalPageBody::new(
        workspace,
        #[cfg(test)]
        drop_order_probe,
    );
    let payload = store.get(spec.reference).await?;
    apply_record_page_payload(
        spec,
        workspace,
        &payload,
        &RecordSelection::All,
        &mut page,
        &mut page_reservation,
    )?;
    Ok((page.records, page.canonical_bytes, page_reservation))
}

#[cfg_attr(test, allow(clippy::too_many_arguments))]
async fn read_record_pages_with_workspace(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    checkpoint: &Checkpoint,
    selection: RecordSelection<'_>,
    workspace: Option<&SharedCompactWorkspaceBudget>,
    #[cfg(test)] drop_order_probe: bool,
) -> Result<(
    BTreeMap<String, VersionedDocument>,
    u64,
    Option<CompactWorkspaceReservation>,
)> {
    let mut page_reservation = None;
    let mut page = CanonicalPageBody::new(
        workspace,
        #[cfg(test)]
        drop_order_probe,
    );
    let ordinals = match selection {
        RecordSelection::Ordinal(ordinal) => ordinal..ordinal + 1,
        _ => 0..checkpoint.records_pages.len(),
    };
    let selected_ordinals: Vec<usize> = ordinals
        .filter(|&ordinal| {
            let range = checkpoint
                .record_page_ranges
                .as_ref()
                .map(|ranges| &ranges[ordinal]);
            let skip = range.is_some_and(|range| match &selection {
                RecordSelection::Keys(keys) => {
                    keys.range(range.first()..=range.last()).next().is_none()
                }
                RecordSelection::Page(page) => range.last() <= page.after,
                RecordSelection::All | RecordSelection::Ordinal(_) => false,
            });
            !skip
        })
        .collect();
    let chunk_size =
        if matches!(&selection, RecordSelection::Keys(_)) && selected_ordinals.len() > 1 {
            4
        } else {
            1
        };
    'pages: for chunk in selected_ordinals.chunks(chunk_size) {
        let payloads = if chunk.len() == 1 {
            vec![store.get(&checkpoint.records_pages[chunk[0]]).await?]
        } else {
            futures::future::try_join_all(
                chunk
                    .iter()
                    .map(|&ordinal| store.get(&checkpoint.records_pages[ordinal])),
            )
            .await?
        };
        for (&ordinal, payload) in chunk.iter().zip(payloads) {
            let reference = &checkpoint.records_pages[ordinal];
            let range = checkpoint.record_page_ranges.as_ref().map(|ranges| {
                let r = &ranges[ordinal];
                (r.first(), r.last(), r.plaintext_bytes(), r.filter_bits())
            });
            let watermark = checkpoint
                .page_watermarks
                .as_ref()
                .map_or(indexed_through, |watermarks| watermarks[ordinal]);
            apply_record_page_payload(
                RecordPageSpec {
                    id,
                    schema,
                    reference,
                    range,
                    watermark,
                    max_canonical_bytes: checkpoint.record_limits().1,
                },
                workspace,
                &payload,
                &selection,
                &mut page,
                &mut page_reservation,
            )?;
            if checkpoint.record_page_ranges.is_some()
                && matches!(&selection, RecordSelection::Page(selection) if page.records.len() == selection.limit)
            {
                break 'pages;
            }
        }
    }
    Ok((page.records, page.canonical_bytes, page_reservation))
}

fn inspect_canonical_page(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
) -> Result<s3v_format::checkpoint::CanonicalPageStats> {
    s3v_format::checkpoint::inspect_canonical_page(payload, id, schema, indexed_through)
        .map_err(Error::from)
}

fn decode_record_page(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
) -> Result<RecordPage> {
    s3v_format::checkpoint::decode_canonical_page(payload, id, schema, indexed_through)
        .map_err(Error::from)
}

async fn fetch_refs_bounded(
    store: &dyn BlobStore,
    refs: Vec<(usize, usize, &ObjectRef)>,
) -> Result<Vec<(usize, usize, Bytes)>> {
    let mut results = Vec::with_capacity(refs.len());
    let mut in_flight = FuturesUnordered::new();
    for (outer, inner, reference) in refs {
        if in_flight.len() >= LEXICAL_DOWNLOAD_CONCURRENCY {
            let item = in_flight
                .next()
                .await
                .expect("bounded fetch queue non-empty")?;
            results.push(item);
        }
        in_flight.push(async move {
            let payload = store.get(reference).await?;
            Ok::<_, Error>((outer, inner, payload))
        });
    }
    while let Some(item) = in_flight.next().await {
        results.push(item?);
    }
    Ok(results)
}

fn assemble_text_archive(
    references: Vec<FileRef>,
    chunks_by_file: Vec<Vec<Option<Bytes>>>,
) -> Result<TextArchive> {
    let mut files = Vec::with_capacity(references.len());
    for (file, chunks) in references.into_iter().zip(chunks_by_file) {
        let mut bytes = Vec::with_capacity(file.bytes as usize);
        for chunk in chunks {
            let payload = chunk.ok_or_else(|| corrupt("missing text chunk"))?;
            let expected = (file.bytes as usize)
                .saturating_sub(bytes.len())
                .min(MAX_BATCH_BYTES);
            if payload.len() != expected {
                return Err(corrupt("text chunk length mismatch"));
            }
            bytes.extend_from_slice(&payload);
        }
        if bytes.len() as u64 != file.bytes || checksum(&bytes) != file.sha256 {
            return Err(corrupt("text file length or checksum mismatch"));
        }
        files.push(TextFile {
            name: file.name,
            bytes,
        });
    }
    Ok(TextArchive {
        format_version: FORMAT_VERSION,
        files,
    })
}

async fn read_text_archive(store: &dyn BlobStore, references: Vec<FileRef>) -> Result<TextArchive> {
    let mut chunks_by_file: Vec<Vec<Option<Bytes>>> = references
        .iter()
        .map(|file| vec![None; file.chunks.len()])
        .collect();
    let tasks: Vec<(usize, usize, &ObjectRef)> = references
        .iter()
        .enumerate()
        .flat_map(|(file_idx, file)| {
            file.chunks
                .iter()
                .enumerate()
                .map(move |(chunk_idx, reference)| (file_idx, chunk_idx, reference))
        })
        .collect();
    for (file_idx, chunk_idx, payload) in fetch_refs_bounded(store, tasks).await? {
        chunks_by_file[file_idx][chunk_idx] = Some(payload);
    }
    assemble_text_archive(references, chunks_by_file)
}

#[cfg(feature = "lexical-search")]
fn validate_lexical_members_header(
    has_extra: bool,
    total_bytes: Option<u64>,
    expected_sha: Option<&str>,
) -> Result<Option<(usize, &str)>> {
    if !has_extra && total_bytes.is_none() {
        return Ok(None);
    }
    let Some(total_bytes) = total_bytes else {
        return Err(corrupt("lexical pack missing members_bytes"));
    };
    let Some(expected_sha) = expected_sha else {
        return Err(corrupt("lexical pack missing members_sha256"));
    };
    let total_len =
        usize::try_from(total_bytes).map_err(|_| corrupt("lexical members byte overflow"))?;
    if total_len == 0 || total_len > MAX_CORPUS_BYTES {
        return Err(corrupt("lexical pack members exceed bounds"));
    }
    Ok(Some((total_len, expected_sha)))
}

#[cfg(feature = "lexical-search")]
fn assemble_lexical_members(
    ordered: Vec<Option<Bytes>>,
    validated_header: Option<(usize, &str)>,
) -> Result<Vec<crate::text::LexicalMember>> {
    let Some((total_len, expected_sha)) = validated_header else {
        let payload = ordered
            .into_iter()
            .next()
            .flatten()
            .ok_or_else(|| corrupt("missing lexical member chunk"))?;
        return decode(&payload);
    };
    let mut combined = Vec::with_capacity(total_len);
    for chunk in ordered {
        let payload = chunk.ok_or_else(|| corrupt("missing lexical member chunk"))?;
        let expected = total_len
            .saturating_sub(combined.len())
            .min(MAX_BATCH_BYTES);
        if payload.len() != expected {
            return Err(corrupt("lexical member chunk length mismatch"));
        }
        combined.extend_from_slice(&payload);
    }
    if combined.len() != total_len || checksum(&combined) != expected_sha {
        return Err(corrupt("lexical members length or checksum mismatch"));
    }
    serde_json::from_slice(&combined).map_err(|_| corrupt("invalid JSON encoding"))
}

#[cfg(all(test, feature = "lexical-search"))]
async fn read_lexical_members(
    store: &dyn BlobStore,
    primary: &ObjectRef,
    extra_chunks: &[ObjectRef],
    total_bytes: Option<u64>,
    expected_sha: Option<&str>,
) -> Result<Vec<crate::text::LexicalMember>> {
    let header =
        validate_lexical_members_header(!extra_chunks.is_empty(), total_bytes, expected_sha)?;
    let refs: Vec<(usize, usize, &ObjectRef)> = std::iter::once(primary)
        .chain(extra_chunks.iter())
        .enumerate()
        .map(|(idx, reference)| (idx, 0, reference))
        .collect();
    let mut ordered: Vec<Option<Bytes>> = vec![None; refs.len()];
    for (idx, _, payload) in fetch_refs_bounded(store, refs).await? {
        ordered[idx] = Some(payload);
    }
    assemble_lexical_members(ordered, header)
}

#[cfg(feature = "lexical-search")]
async fn load_one_lexical_pack(
    store: &dyn BlobStore,
    pack: LexicalCheckpointPack,
) -> Result<(Vec<crate::text::LexicalMember>, u64, TextArchive)> {
    let header = validate_lexical_members_header(
        !pack.members_extra_chunks.is_empty(),
        pack.members_bytes,
        pack.members_sha256.as_deref(),
    )?;
    let member_count = 1 + pack.members_extra_chunks.len();
    let mut member_chunks: Vec<Option<Bytes>> = vec![None; member_count];
    let mut chunks_by_file: Vec<Vec<Option<Bytes>>> = pack
        .files
        .iter()
        .map(|file| vec![None; file.chunks.len()])
        .collect();
    let file_chunk_count: usize = pack.files.iter().map(|file| file.chunks.len()).sum();
    let mut tasks = Vec::with_capacity(member_count + file_chunk_count);
    for (chunk_idx, reference) in std::iter::once(&pack.members)
        .chain(pack.members_extra_chunks.iter())
        .enumerate()
    {
        tasks.push((usize::MAX, chunk_idx, reference));
    }
    for (file_idx, file) in pack.files.iter().enumerate() {
        for (chunk_idx, reference) in file.chunks.iter().enumerate() {
            tasks.push((file_idx, chunk_idx, reference));
        }
    }
    for (outer, inner, payload) in fetch_refs_bounded(store, tasks).await? {
        if outer == usize::MAX {
            member_chunks[inner] = Some(payload);
        } else {
            chunks_by_file[outer][inner] = Some(payload);
        }
    }
    let members = assemble_lexical_members(member_chunks, header)?;
    let archive = assemble_text_archive(pack.files, chunks_by_file)?;
    if members.len() as u64 != pack.doc_count {
        return Err(corrupt("lexical pack member count mismatch"));
    }
    Ok((members, pack.total_tokens, archive))
}

#[cfg(feature = "lexical-search")]
pub(crate) async fn load_lexical_checkpoint_packs(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    reference: &ObjectRef,
) -> Result<Option<Vec<(Vec<crate::text::LexicalMember>, u64, TextArchive)>>> {
    tokio::time::timeout(CHECKPOINT_DEADLINE, async {
        let checkpoint = read_manifest(store, id, schema, indexed_through, reference).await?;
        if let Some(pack) = checkpoint.lexical_pack {
            return Ok(Some(vec![load_one_lexical_pack(store, pack).await?]));
        }
        let Some(packs) = checkpoint.lexical_packs else {
            return Ok(None);
        };
        let mut loaded = Vec::with_capacity(packs.len());
        for shard in packs {
            loaded.push(load_one_lexical_pack(store, shard.pack).await?);
        }
        Ok(Some(loaded))
    })
    .await
    .map_err(|_| Error::Dependency("lexical pack read deadline exceeded".into()))?
}

/// Validate a checkpoint's metadata closure without fetching record/text payloads.
/// Returned references include the manifest itself. This verifies references, not
/// descendant existence or Tantivy semantics; it is never deletion authorization.
pub async fn checkpoint_references(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
    reference: &ObjectRef,
) -> Result<Vec<ObjectRef>> {
    tokio::time::timeout(CHECKPOINT_DEADLINE, async {
        let prefix = manifest_prefix(id, reference)?;
        let checkpoint = read_manifest(store, id, schema, indexed_through, reference).await?;
        let dir_count = checkpoint.record_directory.as_ref().map_or(0, Vec::len)
            + checkpoint.centroid_directory.as_ref().map_or(0, Vec::len);
        let mut references =
            Vec::with_capacity(1 + dir_count + checkpoint.records_pages.len() + MAX_TEXT_CHUNKS);
        references.push(reference.clone());
        if let Some(record_dir) = checkpoint.record_directory {
            references.extend(record_dir.into_iter().map(|entry| entry.object));
        }
        references.extend(checkpoint.records_pages);
        if let Some(centroid_dir) = checkpoint.centroid_directory {
            references.extend(centroid_dir);
        }
        if let Some(directory) = checkpoint.scaled_flat {
            references.extend(directory.centers);
        }
        if let Some(directory) = checkpoint.hierarchical_ivf {
            let hierarchical_refs =
                hierarchical_ivf::collect_all_references(store, &prefix, schema, &directory)
                    .await?;
            references.extend(hierarchical_refs);
        }
        if let Some(deltas) = checkpoint.delta_segments {
            references.extend(delta_segments::collect_delta_references(&deltas));
        }
        for file in checkpoint.text_files {
            references.extend(file.chunks);
        }
        if let Some(pack) = checkpoint.lexical_pack {
            references.push(pack.members);
            references.extend(pack.members_extra_chunks);
            for file in pack.files {
                references.extend(file.chunks);
            }
        }
        if let Some(packs) = checkpoint.lexical_packs {
            for entry in packs {
                references.push(entry.pack.members);
                references.extend(entry.pack.members_extra_chunks);
                for file in entry.pack.files {
                    references.extend(file.chunks);
                }
            }
        }
        if let Some(clusters) = checkpoint.centroids {
            let mut seen = BTreeSet::new();
            references.extend(
                clusters
                    .into_iter()
                    .flat_map(|cluster| cluster.pages.into_iter().chain(cluster.rerank_pages))
                    .filter(|reference| seen.insert(reference.key.clone())),
            );
        }
        Ok(references)
    })
    .await
    .map_err(|_| Error::Dependency("checkpoint reference read deadline exceeded".into()))?
}

fn corrupt(message: &str) -> Error {
    Error::Corrupt(format!("checkpoint {message}"))
}
fn decode<T: for<'de> Deserialize<'de>>(payload: &[u8]) -> Result<T> {
    if payload.len() > MAX_BATCH_BYTES {
        return Err(corrupt("payload exceeds 1 MiB"));
    }
    serde_json::from_slice(payload).map_err(|_| corrupt("invalid JSON encoding"))
}
fn validate_record(schema: &IndexSchema, cursor: u64, record: &VersionedDocument) -> Result<()> {
    s3v_format::validate_record(schema, cursor, record).map_err(Error::from)
}
fn valid_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}
fn valid_sha(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn checked_reference(reference: &ObjectRef, expected_key: &str) -> Result<()> {
    if reference.key != expected_key
        || checked_path(&reference.key).is_err()
        || !valid_sha(&reference.sha256)
        || reference.bytes < ENVELOPE_HEADER_BYTES as u64
        || reference.bytes > MAX_OBJECT_BYTES as u64
    {
        return Err(corrupt("invalid or out-of-scope object reference"));
    }
    // Physical ciphertext bytes do not reveal decoded length after compression.
    // Logical page/file bounds are checked on authenticated payloads at load.
    Ok(())
}
fn manifest_prefix(id: &IndexId, reference: &ObjectRef) -> Result<String> {
    let index_prefix = format!("v1/tenants/{}/indexes/{}/checkpoints/", id.tenant, id.index);
    let unique = reference
        .key
        .strip_prefix(&index_prefix)
        .and_then(|s| s.strip_suffix("/manifest"))
        .ok_or_else(|| corrupt("manifest scope mismatch"))?;
    if uuid::Uuid::parse_str(unique).is_err()
        || uuid::Uuid::parse_str(unique)
            .map(|id| id.to_string())
            .ok()
            .as_deref()
            != Some(unique)
    {
        return Err(corrupt("manifest identity is not a canonical UUID"));
    }
    checked_reference(reference, &reference.key)?;
    Ok(format!("{index_prefix}{unique}"))
}
fn validate_checkpoint(
    checkpoint: &Checkpoint,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    prefix: &str,
) -> Result<()> {
    if !matches!(
        (
            checkpoint.format_version,
            &checkpoint.record_page_ranges,
            &checkpoint.centroids,
            &checkpoint.page_watermarks
        ),
        (FORMAT_VERSION, None, None, None)
            | (INDEXED_MANIFEST_VERSION, Some(_), None, None)
            | (centroid_blocks::MANIFEST_VERSION, Some(_), Some(_), None)
            | (REUSABLE_MANIFEST_VERSION, Some(_), None, Some(_))
            | (VECTOR_MANIFEST_VERSION, Some(_), None, Some(_))
            | (PACKED_MANIFEST_VERSION, Some(_), None, Some(_))
            | (PACKED_CENTROID_MANIFEST_VERSION, Some(_), Some(_), Some(_))
            | (FILTERED_PACKED_MANIFEST_VERSION, Some(_), _, Some(_))
            | (
                SCALED_FLAT_MANIFEST_VERSION | REUSED_SCALED_FLAT_MANIFEST_VERSION,
                Some(_),
                Some(_),
                Some(_)
            )
            | (
                COMPACT_PACKED_MANIFEST_VERSION
                    | LOCAL_RERANK_MANIFEST_VERSION
                    | CANDIDATE_BUNDLE_MANIFEST_VERSION,
                Some(_),
                Some(_),
                Some(_)
            )
            | (TREE_MANIFEST_VERSION, Some(_), _, Some(_))
    ) || checkpoint.index != *id
        || checkpoint.schema != *schema
        || checkpoint.indexed_through != cursor
        || if checkpoint.format_version == TREE_MANIFEST_VERSION {
            (checkpoint.scaled_flat.is_some() && checkpoint.centroids.is_none())
                || (checkpoint.hierarchical_ivf.is_some()
                    && (checkpoint.scaled_flat.is_some() || checkpoint.centroids.is_some()))
        } else {
            checkpoint.hierarchical_ivf.is_some()
                || matches!(
                    checkpoint.format_version,
                    SCALED_FLAT_MANIFEST_VERSION | REUSED_SCALED_FLAT_MANIFEST_VERSION
                ) != checkpoint.scaled_flat.is_some()
                || (checkpoint.format_version == REUSED_SCALED_FLAT_MANIFEST_VERSION)
                    != checkpoint
                        .scaled_flat
                        .as_ref()
                        .is_some_and(|directory| directory.has_reused_scopes())
        }
    {
        return Err(corrupt("manifest identity/schema/watermark mismatch"));
    }
    if checkpoint.records_pages.len() > checkpoint.record_limits().0
        || checkpoint.text_files.len() > MAX_ARCHIVE_FILES
        || (checkpoint.vector_only() && !checkpoint.text_files.is_empty())
    {
        return Err(corrupt("manifest page/file limits"));
    }
    if let Some(watermarks) = &checkpoint.page_watermarks {
        let base = format!("v1/tenants/{}/indexes/{}/checkpoints/", id.tenant, id.index);
        if watermarks.len() != checkpoint.records_pages.len() {
            return Err(corrupt("canonical page watermark count"));
        }
        let mut keys = BTreeSet::new();
        for (reference, &watermark) in checkpoint.records_pages.iter().zip(watermarks) {
            let scoped = reference
                .key
                .strip_prefix(&base)
                .and_then(|relative| relative.split_once('/'))
                .is_some_and(|(_, suffix)| {
                    suffix.starts_with("records/")
                        || (checkpoint.packed() && suffix.starts_with("packed-records/"))
                });
            if !scoped
                || watermark == 0
                || watermark > cursor
                || !keys.insert(&reference.key)
                || crate::storage::deletion_path(id, reference).is_err()
            {
                return Err(corrupt("invalid reusable canonical page"));
            }
        }
    } else {
        for (page, reference) in checkpoint.records_pages.iter().enumerate() {
            checked_reference(reference, &format!("{prefix}/records/{page}"))?;
        }
    }
    if let Some(ranges) = &checkpoint.record_page_ranges {
        if ranges.len() != checkpoint.records_pages.len() {
            return Err(corrupt("record page range count"));
        }
        let mut previous = None;
        let mut canonical_bytes = 0;
        for range in ranges {
            if query::validate_key(range.first()).is_err()
                || query::validate_key(range.last()).is_err()
                || range.first() > range.last()
                || previous.is_some_and(|last| last >= range.first())
                || !(1..=MAX_BATCH_BYTES as u64).contains(&range.plaintext_bytes())
                || (range.filter_bits().is_some()
                    && !matches!(
                        checkpoint.format_version,
                        FILTERED_PACKED_MANIFEST_VERSION
                            | COMPACT_PACKED_MANIFEST_VERSION
                            | LOCAL_RERANK_MANIFEST_VERSION
                            | CANDIDATE_BUNDLE_MANIFEST_VERSION
                            | SCALED_FLAT_MANIFEST_VERSION
                            | REUSED_SCALED_FLAT_MANIFEST_VERSION
                            | TREE_MANIFEST_VERSION
                    ))
            {
                return Err(corrupt("invalid or overlapping record page ranges"));
            }
            canonical_bytes += range.plaintext_bytes();
            previous = Some(range.last());
        }
        if canonical_bytes > checkpoint.record_limits().1 {
            return Err(corrupt("canonical byte limit"));
        }
    }
    if let Some(directory) = &checkpoint.hierarchical_ivf {
        directory.validate(
            id,
            schema,
            cursor,
            prefix,
            checkpoint.delta_segments.is_some() || !directory.l1_partition_watermarks.is_empty(),
        )?;
    } else if checkpoint.delta_segments.is_some() {
        return Err(corrupt("delta_segments require hierarchical_ivf"));
    } else if let Some(directory) = &checkpoint.scaled_flat {
        let clusters = checkpoint
            .centroids
            .as_ref()
            .expect("validated manifest shape");
        directory.validate(
            id,
            prefix,
            cursor,
            clusters,
            schema,
            checkpoint.records_pages.len(),
        )?;
    } else if let Some(clusters) = &checkpoint.centroids {
        let encoding = checkpoint.compact_encoding();
        let tree_format = checkpoint.format_version == TREE_MANIFEST_VERSION;
        if !tree_format
            && matches!(
                checkpoint.format_version,
                COMPACT_PACKED_MANIFEST_VERSION
                    | LOCAL_RERANK_MANIFEST_VERSION
                    | CANDIDATE_BUNDLE_MANIFEST_VERSION
            ) != encoding.is_some()
        {
            return Err(corrupt("compact centroid manifest version"));
        }
        let has_local_rerank = if tree_format {
            clusters
                .iter()
                .any(|cluster| !cluster.rerank_pages.is_empty())
        } else {
            matches!(
                checkpoint.format_version,
                LOCAL_RERANK_MANIFEST_VERSION | CANDIDATE_BUNDLE_MANIFEST_VERSION
            )
        };
        let has_candidate_bundles = if tree_format {
            clusters
                .first()
                .is_some_and(|cluster| cluster.pages.first().is_some_and(is_candidate_bundle))
        } else {
            checkpoint.format_version == CANDIDATE_BUNDLE_MANIFEST_VERSION
        };
        if !tree_format
            && matches!(
                checkpoint.format_version,
                LOCAL_RERANK_MANIFEST_VERSION | CANDIDATE_BUNDLE_MANIFEST_VERSION
            )
            && 1 + checkpoint.records_pages.len()
                + clusters
                    .iter()
                    .map(|cluster| cluster.pages.len() + cluster.rerank_pages.len())
                    .sum::<usize>()
                > crate::lifecycle::MAX_RETIREMENT_OBJECTS
        {
            return Err(corrupt("local rerank checkpoint reference limit"));
        }
        centroid_blocks::validate(
            clusters,
            schema,
            prefix,
            checkpoint.packed(),
            encoding,
            has_local_rerank,
            has_candidate_bundles,
        )?;
    }
    validate_file_refs(&checkpoint.text_files, prefix, "text")?;
    if let Some(deltas) = &checkpoint.delta_segments {
        if checkpoint.format_version != TREE_MANIFEST_VERSION {
            return Err(corrupt("delta_segments require tree manifest format"));
        }
        delta_segments::validate_delta_segments(id, cursor, deltas)?;
    }
    if let Some(pack) = &checkpoint.lexical_pack {
        if !checkpoint.packed() || checkpoint.format_version == TREE_MANIFEST_VERSION {
            return Err(corrupt("lexical pack invalid for checkpoint format"));
        }
        validate_lexical_pack(pack, prefix, "lexical")?;
    }
    if let Some(packs) = &checkpoint.lexical_packs {
        if checkpoint.format_version != TREE_MANIFEST_VERSION
            || packs.is_empty()
            || packs.len() > s3v_format::layout::MAX_LEXICAL_PACK_SHARDS
        {
            return Err(corrupt("lexical_packs bounds invalid"));
        }
        for (idx, entry) in packs.iter().enumerate() {
            if entry.shard != idx {
                return Err(corrupt("lexical_packs shard ordinal mismatch"));
            }
            validate_lexical_pack(
                &entry.pack,
                prefix,
                &format!("lexical/packs/{}", entry.shard),
            )?;
        }
    }
    Ok(())
}

fn validate_lexical_pack(
    pack: &LexicalCheckpointPack,
    prefix: &str,
    lexical_subdir: &str,
) -> Result<()> {
    if pack.files.is_empty()
        || pack.files.len() > MAX_ARCHIVE_FILES
        || pack.doc_count == 0
        || pack.doc_count > MAX_CORPUS_RECORDS as u64
    {
        return Err(corrupt("lexical pack limits"));
    }
    checked_reference(&pack.members, &format!("{prefix}/{lexical_subdir}/members"))?;
    if pack.members_extra_chunks.is_empty() {
        match (pack.members_bytes, &pack.members_sha256) {
            (None, None) => {}
            (Some(bytes), Some(sha))
                if bytes > 0 && bytes <= MAX_BATCH_BYTES as u64 && valid_sha(sha) => {}
            _ => return Err(corrupt("lexical pack single-chunk member metadata")),
        }
    } else {
        let (Some(total_bytes), Some(sha)) = (pack.members_bytes, &pack.members_sha256) else {
            return Err(corrupt("lexical pack chunked members missing metadata"));
        };
        let chunk_count = 1usize + pack.members_extra_chunks.len();
        if total_bytes <= MAX_BATCH_BYTES as u64
            || total_bytes > MAX_CORPUS_BYTES as u64
            || !valid_sha(sha)
            || chunk_count > MAX_TEXT_CHUNKS
            || chunk_count != (total_bytes as usize).div_ceil(MAX_BATCH_BYTES)
        {
            return Err(corrupt("lexical pack chunked members limits"));
        }
        for (idx, chunk) in pack.members_extra_chunks.iter().enumerate() {
            checked_reference(
                chunk,
                &format!("{prefix}/{lexical_subdir}/members/{}", idx + 1),
            )?;
        }
    }
    validate_file_refs(&pack.files, prefix, &format!("{lexical_subdir}/files"))?;
    Ok(())
}

fn validate_file_refs(files: &[FileRef], prefix: &str, subdir: &str) -> Result<()> {
    let mut names = BTreeSet::new();
    let mut total_bytes = 0u64;
    let mut total_chunks = 0usize;
    for (file_number, file) in files.iter().enumerate() {
        if !valid_filename(&file.name) || !names.insert(&file.name) || !valid_sha(&file.sha256) {
            return Err(corrupt("invalid text filename/checksum"));
        }
        total_bytes = total_bytes
            .checked_add(file.bytes)
            .ok_or_else(|| corrupt("text size overflow"))?;
        total_chunks = total_chunks
            .checked_add(file.chunks.len())
            .ok_or_else(|| corrupt("text chunk overflow"))?;
        if total_bytes > MAX_ARCHIVE_BYTES as u64
            || total_chunks > MAX_TEXT_CHUNKS
            || file.chunks.len() != (file.bytes as usize).div_ceil(MAX_BATCH_BYTES)
        {
            return Err(corrupt("text archive byte/chunk limits"));
        }
        for (chunk, reference) in file.chunks.iter().enumerate() {
            checked_reference(
                reference,
                &format!("{prefix}/{subdir}/{file_number}/{chunk}"),
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
