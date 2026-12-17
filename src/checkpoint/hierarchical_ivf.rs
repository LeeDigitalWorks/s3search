//! Format 16 two-level hierarchical IVF directory metadata and 3-pass streaming builder.
use super::{
    Checkpoint, CompactEncoding, MAX_BATCH_BYTES, RecordSelection, centroid_blocks,
    checked_reference, compact_candidates, corrupt, decode, fetch_refs_bounded, packed_vectors,
    read_record_pages, spill_builder::PartitionSpillWriter,
};
use crate::{
    Error, Result,
    model::{Document, IndexId, IndexSchema, ObjectRef, VersionedDocument},
    storage::BlobStore,
};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream::FuturesUnordered};
use s3v_format::{
    checkpoint::RecordPageRange,
    layout::{
        MAX_HIERARCHICAL_L0_CENTER_OBJECTS, MAX_HIERARCHICAL_L0_CLUSTERS,
        MAX_HIERARCHICAL_L1_CENTER_OBJECTS, MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER,
        MAX_HIERARCHICAL_L1_PER_L0, MAX_HIERARCHICAL_TOTAL_PAGES,
    },
};
use s3v_index::{HierarchicalCentroids, HierarchicalTrainingOptions};
use s3v_query::snapshot::HierarchicalL1Partition;
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::Semaphore;

pub(super) const RECIPE_F32: u32 = 1;
pub(super) const RECIPE_COMPACT_INT8: u32 = 2;
pub(super) const RECIPE_COMPACT_RABITQ: u32 = 3;
pub(super) const RECIPE_COMPACT_EXRABITQ2: u32 = 4;
pub(super) const RECIPE_COMPACT_EXRABITQ4: u32 = 5;
const IO_CONCURRENCY: usize = 4;
const RESERVE_PASSES_BOUND: u64 = 32;
const MAX_SAMPLE_CAP: usize = 131_072;
pub(super) const MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES: usize = 128 * 1024;

#[derive(Clone, Debug, Default)]
pub(crate) struct HierarchicalBuildConfig {
    pub options: HierarchicalTrainingOptions,
    pub spill_dir: Option<PathBuf>,
    pub max_l1_delta_segments: usize,
    pub columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HierarchicalIvfDirectory {
    pub(super) recipe: u32,
    pub(super) training: HierarchicalTrainingOptions,
    pub(super) l0_centers: Vec<ObjectRef>,
    pub(super) l0_count: usize,
    pub(super) l1_partitions: Vec<ObjectRef>,
    pub(super) center_f32: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) compact_encoding: Option<CompactEncoding>,
    #[serde(default)]
    pub(super) local_rerank: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) l1_partition_watermarks: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) l1_partition_leaf_counts: Vec<u32>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct L1PartitionDir {
    pub(super) l0: usize,
    pub(super) l1_centers: Vec<ObjectRef>,
    pub(super) clusters: Vec<centroid_blocks::Cluster>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) posting_filters: Option<s3v_format::PostingFilterRef>,
}

pub(super) fn cluster_columnar_row_count(cluster: &centroid_blocks::Cluster) -> Result<u32> {
    if cluster.columnar_rerank_meta.is_empty() {
        return Err(corrupt(
            "hierarchical L1 posting filter requires columnar rerank metadata",
        ));
    }
    cluster
        .columnar_rerank_meta
        .iter()
        .try_fold(0u32, |acc, meta| {
            acc.checked_add(meta.row_count)
                .ok_or_else(|| corrupt("hierarchical L1 columnar rerank row count overflow"))
        })
}

fn push_unique_reference(
    out: &mut Vec<ObjectRef>,
    seen: &mut std::collections::BTreeMap<String, (String, u64)>,
    reference: ObjectRef,
) -> Result<()> {
    let identity = (reference.sha256.clone(), reference.bytes);
    match seen.entry(reference.key.clone()) {
        std::collections::btree_map::Entry::Vacant(entry) => {
            entry.insert(identity);
            out.push(reference);
            Ok(())
        }
        std::collections::btree_map::Entry::Occupied(entry) => {
            if *entry.get() != identity {
                return Err(corrupt(
                    "conflicting object identity for duplicate hierarchical IVF reference",
                ));
            }
            Ok(())
        }
    }
}

struct JsonByteCounter(usize);

impl std::io::Write for JsonByteCounter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn serialized_json_len<T: Serialize>(value: &T) -> Result<usize> {
    let mut counter = JsonByteCounter(0);
    serde_json::to_writer(&mut counter, value)?;
    Ok(counter.0)
}

fn trim_last_range_descriptor(clusters: &mut [centroid_blocks::Cluster]) -> bool {
    for cluster in clusters.iter_mut().rev() {
        for slot in cluster.rerank_range_descriptors.iter_mut().rev() {
            if slot.take().is_some() {
                if cluster.rerank_range_descriptors.iter().all(Option::is_none) {
                    cluster.rerank_range_descriptors.clear();
                }
                return true;
            }
        }
    }
    false
}

pub(super) fn l1_partition_leaf_page_count(part: &L1PartitionDir) -> Result<usize> {
    let mut count = usize::from(part.posting_filters.is_some());
    for cluster in &part.clusters {
        count = count
            .checked_add(cluster.pages.len())
            .ok_or_else(|| Error::Capacity("hierarchical total page count overflow".into()))?;
        if !cluster.colocated_rerank {
            count = count
                .checked_add(cluster.rerank_pages.len())
                .ok_or_else(|| Error::Capacity("hierarchical total page count overflow".into()))?;
        }
    }
    Ok(count)
}

pub(super) fn finalize_l1_partition_dir(
    l0: usize,
    l1_centers: Vec<ObjectRef>,
    mut clusters: Vec<centroid_blocks::Cluster>,
    posting_filters: Option<s3v_format::PostingFilterRef>,
) -> Result<Bytes> {
    const FIELD_AND_ARRAY_BASE_BYTES: usize = 29;
    const NULL_SLOT_AND_COMMA_BYTES: usize = 5;
    const NULL_SLOT_BYTES: usize = 4;

    let mut used_descriptor_bytes = 0usize;
    let mut any_descriptors_kept = false;
    for cluster in &mut clusters {
        if cluster.rerank_range_descriptors.is_empty() {
            continue;
        }
        if cluster.rerank_range_descriptors.iter().all(Option::is_none) {
            cluster.rerank_range_descriptors.clear();
            continue;
        }
        let slot_count = cluster.rerank_range_descriptors.len();
        let array_overhead = FIELD_AND_ARRAY_BASE_BYTES
            .saturating_add(slot_count.saturating_mul(NULL_SLOT_AND_COMMA_BYTES));
        let mut cluster_active = false;
        for slot in &mut cluster.rerank_range_descriptors {
            if let Some(desc) = slot.as_ref() {
                let exact_desc_bytes = serialized_json_len(desc)?;
                let slot_delta = exact_desc_bytes.saturating_sub(NULL_SLOT_BYTES);
                let delta = if cluster_active {
                    slot_delta
                } else {
                    array_overhead.saturating_add(slot_delta)
                };
                if used_descriptor_bytes
                    .checked_add(delta)
                    .is_some_and(|next| next <= MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES)
                {
                    used_descriptor_bytes += delta;
                    cluster_active = true;
                } else {
                    *slot = None;
                }
            }
        }
        if cluster_active {
            any_descriptors_kept = true;
        } else {
            cluster.rerank_range_descriptors.clear();
        }
    }

    let mut partition_dir = L1PartitionDir {
        l0,
        l1_centers,
        clusters,
        posting_filters,
    };
    let mut dir_bytes = serde_json::to_vec(&partition_dir)?;
    if any_descriptors_kept {
        let saved: Vec<Vec<Option<s3v_format::EnvelopeRangeDescriptor>>> = partition_dir
            .clusters
            .iter_mut()
            .map(|c| std::mem::take(&mut c.rerank_range_descriptors))
            .collect();
        let baseline_len = serialized_json_len(&partition_dir)?;
        for (cluster, descriptors) in partition_dir.clusters.iter_mut().zip(saved) {
            cluster.rerank_range_descriptors = descriptors;
        }
        while dir_bytes.len().saturating_sub(baseline_len) > MAX_L1_DIR_RANGE_DESCRIPTOR_BYTES {
            if !trim_last_range_descriptor(&mut partition_dir.clusters) {
                break;
            }
            dir_bytes = serde_json::to_vec(&partition_dir)?;
        }
    }
    if dir_bytes.len() > MAX_BATCH_BYTES {
        let mut dropped_descriptors = false;
        for cluster in &mut partition_dir.clusters {
            if !cluster.rerank_range_descriptors.is_empty() {
                cluster.rerank_range_descriptors.clear();
                dropped_descriptors = true;
            }
        }
        if dropped_descriptors {
            dir_bytes = serde_json::to_vec(&partition_dir)?;
        }
    }
    if dir_bytes.len() > MAX_BATCH_BYTES {
        let mut dropped_hints = false;
        for cluster in &mut partition_dir.clusters {
            if cluster.filter_hints.take().is_some() {
                dropped_hints = true;
            }
        }
        if dropped_hints {
            dir_bytes = serde_json::to_vec(&partition_dir)?;
        }
    }
    if dir_bytes.len() > MAX_BATCH_BYTES {
        return Err(Error::Capacity(
            "hierarchical L1 partition directory exceeds 1 MiB".into(),
        ));
    }
    Ok(Bytes::from(dir_bytes))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn encode_and_upload_posting_filters(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    watermark: u64,
    prefix: &str,
    l0: usize,
    clusters: &[centroid_blocks::Cluster],
    cluster_filter_rows: Vec<Vec<VersionedDocument>>,
    cpu: &Arc<Semaphore>,
    total_leaf_pages: &mut usize,
) -> Result<Option<s3v_format::PostingFilterRef>> {
    encode_and_upload_posting_filters_with_limit(
        store,
        id,
        schema,
        watermark,
        prefix,
        l0,
        clusters,
        cluster_filter_rows,
        cpu,
        total_leaf_pages,
        MAX_HIERARCHICAL_TOTAL_PAGES,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn encode_and_upload_posting_filters_with_limit(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    watermark: u64,
    prefix: &str,
    l0: usize,
    clusters: &[centroid_blocks::Cluster],
    cluster_filter_rows: Vec<Vec<VersionedDocument>>,
    cpu: &Arc<Semaphore>,
    total_leaf_pages: &mut usize,
    max_total_leaf_pages: usize,
) -> Result<Option<s3v_format::PostingFilterRef>> {
    if clusters.is_empty() {
        return Ok(None);
    }
    if cluster_filter_rows.len() != clusters.len() {
        return Err(corrupt(
            "hierarchical L1 posting filter cluster count mismatch",
        ));
    }
    let mut bindings = Vec::with_capacity(clusters.len());
    let mut total_row_count = 0u32;
    for (cluster, rows) in clusters.iter().zip(&cluster_filter_rows) {
        let row_count = cluster_columnar_row_count(cluster)?;
        if row_count as usize != rows.len() {
            return Err(corrupt(
                "hierarchical L1 posting filter row count disagrees with columnar rerank metadata",
            ));
        }
        total_row_count = total_row_count.checked_add(row_count).ok_or_else(|| {
            Error::Capacity("hierarchical L1 posting filter row count overflow".into())
        })?;
        bindings.push(s3v_format::PostingFilterClusterBinding {
            row_count,
            posting_pages: &cluster.pages,
            posting_row_offsets: &cluster.posting_row_offsets,
        });
    }
    let layout_sha256 =
        s3v_format::compute_posting_filter_layout_sha256(&s3v_format::PostingFilterLayoutBinding {
            index: id,
            schema,
            l0,
            watermark,
            clusters: &bindings,
        });
    let offsets_by_cluster: Vec<Vec<u32>> = clusters
        .iter()
        .map(|cluster| cluster.posting_row_offsets.clone())
        .collect();
    let permit = cpu
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| Error::Dependency("CPU semaphore closed".into()))?;
    let encoded = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let inputs: Vec<s3v_format::PostingFilterClusterInput<'_>> = cluster_filter_rows
            .iter()
            .zip(&offsets_by_cluster)
            .map(|(rows, offsets)| s3v_format::PostingFilterClusterInput {
                rows,
                posting_row_offsets: offsets,
            })
            .collect();
        s3v_format::encode_posting_filter_index(
            l0,
            watermark,
            layout_sha256,
            &inputs,
            s3v_format::PostingFilterEncodeOptions::default(),
        )
    })
    .await
    .map_err(|_| Error::Dependency("hierarchical L1 posting filter encoding failed".into()))??;

    let Some(filter_bytes) = encoded else {
        return Ok(None);
    };
    let plaintext_bytes = u32::try_from(filter_bytes.len())
        .map_err(|_| Error::Capacity("hierarchical L1 posting filter size exceeds u32".into()))?;
    *total_leaf_pages = total_leaf_pages
        .checked_add(1)
        .ok_or_else(|| Error::Capacity("hierarchical total page count overflow".into()))?;
    if *total_leaf_pages > max_total_leaf_pages {
        return Err(Error::Capacity(
            "hierarchical total page count exceeds tree manifest limit".into(),
        ));
    }
    let filter_key = format!("{prefix}/l1-filters/{l0}");
    let object = store.put(&filter_key, filter_bytes).await?;
    checked_reference(&object, &filter_key)?;
    Ok(Some(s3v_format::PostingFilterRef {
        object,
        plaintext_bytes,
        row_count: total_row_count,
        layout_sha256,
    }))
}

fn expected_center_object_counts(count: usize, dimension: usize) -> Result<Vec<usize>> {
    let total = count
        .checked_mul(dimension)
        .ok_or_else(|| corrupt("hierarchical center element overflow"))?;
    let values_per_object = MAX_BATCH_BYTES / size_of::<f32>();
    Ok((0..total)
        .step_by(values_per_object)
        .map(|first| (total - first).min(values_per_object))
        .collect())
}

fn encode_centers_f32(centers: &[Vec<f64>], dimension: usize) -> Result<Vec<u8>> {
    let total_bytes = centers
        .len()
        .checked_mul(dimension)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| Error::Capacity("hierarchical center byte overflow".into()))?;
    let mut encoded = Vec::with_capacity(total_bytes);
    for center in centers {
        if center.len() != dimension {
            return Err(corrupt("hierarchical center dimension mismatch"));
        }
        for &coordinate in center {
            let narrowed = coordinate as f32;
            if !coordinate.is_finite() || !narrowed.is_finite() {
                return Err(corrupt("invalid hierarchical center coordinate"));
            }
            encoded.extend_from_slice(&narrowed.to_le_bytes());
        }
    }
    Ok(encoded)
}

pub(super) async fn upload_center_objects(
    store: &dyn BlobStore,
    key_prefix: &str,
    centers: &[Vec<f64>],
    dimension: usize,
    concurrency: usize,
) -> Result<Vec<ObjectRef>> {
    let raw = Bytes::from(encode_centers_f32(centers, dimension)?);
    let total = raw.len();
    futures::stream::iter((0..total).step_by(MAX_BATCH_BYTES).enumerate().map(
        |(ordinal, start)| {
            let slice = raw.slice(start..(start + MAX_BATCH_BYTES).min(total));
            (ordinal, slice)
        },
    ))
    .map(|(ordinal, slice)| async move {
        let key = format!("{key_prefix}/{ordinal}");
        let reference = store.put(&key, slice).await?;
        checked_reference(&reference, &key)?;
        Ok::<_, Error>(reference)
    })
    .buffered(concurrency.max(1))
    .try_collect()
    .await
}

async fn fetch_and_decode_centers(
    store: &dyn BlobStore,
    refs: &[ObjectRef],
    count: usize,
    dimension: usize,
) -> Result<Vec<Vec<f64>>> {
    let expected_counts = expected_center_object_counts(count, dimension)?;
    if refs.len() != expected_counts.len() {
        return Err(corrupt("hierarchical center object length"));
    }
    let tasks: Vec<(usize, usize, &ObjectRef)> = refs
        .iter()
        .enumerate()
        .map(|(idx, reference)| (idx, 0, reference))
        .collect();
    let mut payloads: Vec<Option<Bytes>> = vec![None; refs.len()];
    for (idx, _, payload) in fetch_refs_bounded(store, tasks).await? {
        payloads[idx] = Some(payload);
    }

    let mut centers = vec![Vec::with_capacity(dimension); count];
    let mut scalar_idx = 0usize;
    for (maybe_payload, expected_scalars) in payloads.into_iter().zip(expected_counts) {
        let payload = maybe_payload.ok_or_else(|| corrupt("missing hierarchical center chunk"))?;
        if payload.len() != expected_scalars * size_of::<f32>() {
            return Err(corrupt("hierarchical center payload length"));
        }
        for bytes in payload.chunks_exact(size_of::<f32>()) {
            let value = f32::from_le_bytes(bytes.try_into().expect("4 bytes"));
            if !value.is_finite() {
                return Err(corrupt("invalid hierarchical center coordinate"));
            }
            centers[scalar_idx / dimension].push(f64::from(value));
            scalar_idx += 1;
        }
    }
    Ok(centers)
}

impl HierarchicalIvfDirectory {
    pub(super) fn validate(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        cursor: u64,
        prefix: &str,
        allow_reused_dir_prefix: bool,
    ) -> Result<()> {
        self.training
            .validate()
            .map_err(|_| corrupt("invalid hierarchical training options"))?;
        if !self.center_f32 {
            return Err(corrupt("hierarchical IVF centers must be float32"));
        }
        if self.l0_count == 0
            || self.l0_count > MAX_HIERARCHICAL_L0_CLUSTERS
            || self.l1_partitions.len() != self.l0_count
        {
            return Err(corrupt("hierarchical L0 partition bounds invalid"));
        }
        match self.recipe {
            RECIPE_F32 => {
                if self.compact_encoding.is_some() || self.local_rerank {
                    return Err(corrupt("hierarchical f32 recipe mismatch"));
                }
            }
            RECIPE_COMPACT_INT8 => {
                if self.compact_encoding != Some(CompactEncoding::Int8)
                    || !CompactEncoding::Int8.supported(schema)
                {
                    return Err(corrupt("hierarchical compact Int8 recipe unsupported"));
                }
            }
            RECIPE_COMPACT_RABITQ => {
                if self.compact_encoding != Some(CompactEncoding::RaBitQ)
                    || !CompactEncoding::RaBitQ.supported(schema)
                {
                    return Err(corrupt("hierarchical compact RaBitQ recipe unsupported"));
                }
            }
            RECIPE_COMPACT_EXRABITQ2 => {
                if self.compact_encoding != Some(CompactEncoding::ExRaBitQ2)
                    || !CompactEncoding::ExRaBitQ2.supported(schema)
                {
                    return Err(corrupt("hierarchical compact ExRaBitQ2 recipe unsupported"));
                }
            }
            RECIPE_COMPACT_EXRABITQ4 => {
                if self.compact_encoding != Some(CompactEncoding::ExRaBitQ4)
                    || !CompactEncoding::ExRaBitQ4.supported(schema)
                {
                    return Err(corrupt("hierarchical compact ExRaBitQ4 recipe unsupported"));
                }
            }
            _ => return Err(corrupt("unsupported hierarchical IVF recipe")),
        }
        if self.columnar_rerank.is_some() && (!self.local_rerank || self.compact_encoding.is_none())
        {
            return Err(corrupt(
                "hierarchical columnar rerank requires compact local rerank",
            ));
        }

        let expected_tenant_prefix =
            format!("v1/tenants/{}/indexes/{}/checkpoints/", id.tenant, id.index);
        let expected_l0_objs =
            expected_center_object_counts(self.l0_count, schema.dimension)?.len();
        if expected_l0_objs > MAX_HIERARCHICAL_L0_CENTER_OBJECTS
            || self.l0_centers.len() != expected_l0_objs
        {
            return Err(corrupt("hierarchical L0 center object count mismatch"));
        }
        let first_l0 = self
            .l0_centers
            .first()
            .ok_or_else(|| corrupt("hierarchical IVF directory has no L0 centers"))?;
        let Some((l0_prefix, _)) = first_l0.key.rsplit_once("/l0-centers/") else {
            return Err(corrupt("hierarchical L0 center key malformed"));
        };
        if !l0_prefix.starts_with(&expected_tenant_prefix)
            || crate::storage::deletion_path(id, first_l0).is_err()
            || (l0_prefix != prefix && !allow_reused_dir_prefix)
        {
            return Err(corrupt("hierarchical IVF directory prefix mismatch"));
        }
        for (page, reference) in self.l0_centers.iter().enumerate() {
            checked_reference(reference, &format!("{l0_prefix}/l0-centers/{page}"))?;
        }
        for (l0, reference) in self.l1_partitions.iter().enumerate() {
            let part_prefix = partition_prefix(reference)?;
            if !part_prefix.starts_with(&expected_tenant_prefix)
                || crate::storage::deletion_path(id, reference).is_err()
                || (part_prefix != prefix && !allow_reused_dir_prefix)
            {
                return Err(corrupt("hierarchical IVF directory prefix mismatch"));
            }
            checked_reference(reference, &format!("{part_prefix}/l1-dir/{l0}"))?;
        }
        if !self.l1_partition_watermarks.is_empty()
            && (self.l1_partition_watermarks.len() != self.l0_count
                || self
                    .l1_partition_watermarks
                    .iter()
                    .any(|&wm| wm == 0 || wm > cursor))
        {
            return Err(corrupt("hierarchical L1 partition watermarks invalid"));
        }
        if !self.l1_partition_leaf_counts.is_empty() {
            if self.l1_partition_leaf_counts.len() != self.l0_count {
                return Err(corrupt("hierarchical L1 partition leaf counts invalid"));
            }
            let mut total_leaf_pages = 0usize;
            for &leaf_count in &self.l1_partition_leaf_counts {
                if leaf_count == 0 {
                    return Err(corrupt(
                        "hierarchical L1 partition leaf count must be positive",
                    ));
                }
                total_leaf_pages = total_leaf_pages
                    .checked_add(leaf_count as usize)
                    .ok_or_else(|| corrupt("hierarchical L1 partition leaf count overflow"))?;
            }
            if total_leaf_pages > MAX_HIERARCHICAL_TOTAL_PAGES {
                return Err(corrupt(
                    "hierarchical L1 partition leaf counts exceed tree manifest limit",
                ));
            }
        }
        Ok(())
    }

    pub(super) async fn hydrate_l0_centers(
        &self,
        store: &dyn BlobStore,
        dimension: usize,
    ) -> Result<Vec<Vec<f64>>> {
        fetch_and_decode_centers(store, &self.l0_centers, self.l0_count, dimension).await
    }
}

pub(super) fn validate_l1_partition(
    part: &L1PartitionDir,
    prefix: &str,
    schema: &IndexSchema,
    dir: &HierarchicalIvfDirectory,
    expected_l0: usize,
) -> Result<()> {
    if part.l0 != expected_l0
        || part.clusters.is_empty()
        || part.clusters.len() > MAX_HIERARCHICAL_L1_PER_L0
    {
        return Err(corrupt("hierarchical L1 partition bounds invalid"));
    }
    let expected_l1_objs =
        expected_center_object_counts(part.clusters.len(), schema.dimension)?.len();
    if expected_l1_objs > MAX_HIERARCHICAL_L1_CENTER_OBJECTS
        || part.l1_centers.len() != expected_l1_objs
    {
        return Err(corrupt("hierarchical L1 center object count mismatch"));
    }
    for (page, reference) in part.l1_centers.iter().enumerate() {
        checked_reference(
            reference,
            &format!("{prefix}/l1-centers/{expected_l0}/{page}"),
        )?;
    }

    let expect_rerank = matches!(
        dir.recipe,
        RECIPE_COMPACT_INT8
            | RECIPE_COMPACT_RABITQ
            | RECIPE_COMPACT_EXRABITQ2
            | RECIPE_COMPACT_EXRABITQ4
    ) && dir.local_rerank;
    for (l1, cluster) in part.clusters.iter().enumerate() {
        if !cluster.center.is_empty()
            || cluster.encoding != dir.compact_encoding
            || cluster.pages.is_empty()
            || cluster.pages.len() > MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER
        {
            return Err(corrupt("hierarchical L1 cluster metadata invalid"));
        }
        for (page, reference) in cluster.pages.iter().enumerate() {
            checked_reference(
                reference,
                &format!("{prefix}/l1-postings/{expected_l0}/{l1}/{page}"),
            )?;
        }
        if cluster.colocated_rerank {
            if !expect_rerank
                || dir.columnar_rerank.is_none()
                || cluster.pages.len() != 1
                || cluster.rerank_pages != cluster.pages
            {
                return Err(corrupt("hierarchical L1 colocated rerank metadata invalid"));
            }
        } else if expect_rerank {
            if cluster.rerank_pages.is_empty()
                || cluster.rerank_pages.len() > MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER
            {
                return Err(corrupt("hierarchical L1 rerank page bounds invalid"));
            }
            for (page, reference) in cluster.rerank_pages.iter().enumerate() {
                checked_reference(
                    reference,
                    &format!("{prefix}/l1-rerank/{expected_l0}/{l1}/{page}"),
                )?;
            }
        } else if !cluster.rerank_pages.is_empty() {
            return Err(corrupt("unexpected hierarchical L1 rerank pages"));
        }

        if !cluster.columnar_rerank_meta.is_empty() {
            if !expect_rerank
                || dir.columnar_rerank.is_none()
                || cluster.columnar_rerank_meta.len() != cluster.rerank_pages.len()
            {
                return Err(corrupt("hierarchical L1 columnar rerank meta invalid"));
            }
            let mut expected_first_row = 0u32;
            for meta in &cluster.columnar_rerank_meta {
                meta.validate(
                    schema.dimension,
                    centroid_blocks::SCALED_RERANK_BLOCK_BYTES as u64,
                )
                .map_err(|_| corrupt("hierarchical L1 columnar rerank meta invalid"))?;
                if meta.first_cluster_row != expected_first_row {
                    return Err(corrupt(
                        "hierarchical L1 columnar rerank meta row offset mismatch",
                    ));
                }
                expected_first_row = expected_first_row
                    .checked_add(meta.row_count)
                    .ok_or_else(|| corrupt("hierarchical L1 columnar rerank row count overflow"))?;
            }
        }

        if !cluster.posting_row_offsets.is_empty()
            && (cluster.posting_row_offsets.len() != cluster.pages.len()
                || cluster.posting_row_offsets[0] != 0
                || cluster
                    .posting_row_offsets
                    .windows(2)
                    .any(|pair| pair[0] >= pair[1]))
        {
            return Err(corrupt("hierarchical L1 posting row offsets invalid"));
        }

        if !cluster.rerank_range_descriptors.is_empty() {
            if cluster.rerank_range_descriptors.len() != cluster.rerank_pages.len() {
                return Err(corrupt(
                    "hierarchical L1 rerank range descriptor count mismatch",
                ));
            }
            for (idx, maybe_desc) in cluster.rerank_range_descriptors.iter().enumerate() {
                let Some(desc) = maybe_desc else {
                    continue;
                };
                desc.validate_structure().map_err(|_| {
                    corrupt("hierarchical L1 rerank range descriptor structure invalid")
                })?;
                let rerank_ref = &cluster.rerank_pages[idx];
                if desc.encoded_bytes() != rerank_ref.bytes {
                    return Err(corrupt(
                        "hierarchical L1 rerank range descriptor encoded_bytes mismatch",
                    ));
                }
                if s3v_format::decode_hex_sha256(&rerank_ref.sha256) != Some(desc.object_sha256()) {
                    return Err(corrupt(
                        "hierarchical L1 rerank range descriptor object_sha256 mismatch",
                    ));
                }
                if !cluster.colocated_rerank
                    && let Some(meta) = cluster.columnar_rerank_meta.get(idx)
                    && desc.plaintext_bytes() != meta.total_plaintext_bytes
                {
                    return Err(corrupt(
                        "hierarchical L1 rerank range descriptor plaintext_bytes mismatch",
                    ));
                }
            }
        }
    }

    if let Some(pf) = part.posting_filters.as_ref() {
        if !expect_rerank || dir.columnar_rerank.is_none() {
            return Err(corrupt(
                "hierarchical L1 posting filters require compact columnar rerank",
            ));
        }
        checked_reference(&pf.object, &format!("{prefix}/l1-filters/{expected_l0}"))?;
        if pf.plaintext_bytes == 0
            || (pf.plaintext_bytes as usize) > s3v_format::MAX_POSTING_FILTER_BYTES
            || pf.row_count == 0
        {
            return Err(corrupt("hierarchical L1 posting filter bounds invalid"));
        }
        let mut total_rows = 0u32;
        for cluster in &part.clusters {
            let cluster_rows = cluster_columnar_row_count(cluster)?;
            if cluster.posting_row_offsets.is_empty()
                || cluster
                    .posting_row_offsets
                    .last()
                    .copied()
                    .is_none_or(|last| last >= cluster_rows)
            {
                return Err(corrupt(
                    "hierarchical L1 posting filter offsets disagree with cluster row count",
                ));
            }
            total_rows = total_rows
                .checked_add(cluster_rows)
                .ok_or_else(|| corrupt("hierarchical L1 posting filter row count overflow"))?;
        }
        if total_rows != pf.row_count {
            return Err(corrupt("hierarchical L1 posting filter row count mismatch"));
        }
    }
    if let Some(&expected_leaf_count) = dir.l1_partition_leaf_counts.get(expected_l0) {
        let actual_leaf_count = l1_partition_leaf_page_count(part)
            .map_err(|_| corrupt("hierarchical L1 partition leaf count overflow"))?;
        if actual_leaf_count != expected_leaf_count as usize {
            return Err(corrupt("hierarchical L1 partition leaf count mismatch"));
        }
    }
    Ok(())
}

pub(super) fn partition_prefix(reference: &ObjectRef) -> Result<&str> {
    reference
        .key
        .rsplit_once("/l1-dir/")
        .map(|(prefix, _)| prefix)
        .ok_or_else(|| corrupt("hierarchical IVF partition key malformed"))
}

pub(super) fn parse_l1_page_key(key: &str) -> Option<(&str, &str, &str, &str, &str)> {
    let (rest, page) = key.rsplit_once('/')?;
    let (rest, l1) = rest.rsplit_once('/')?;
    let (rest, l0) = rest.rsplit_once('/')?;
    let (prefix, family) = rest.rsplit_once('/')?;
    Some((prefix, family, l0, l1, page))
}

pub(super) async fn load_l1_partition(
    store: &dyn BlobStore,
    schema: &IndexSchema,
    dir: &HierarchicalIvfDirectory,
    l0: usize,
) -> Result<HierarchicalL1Partition> {
    let Some(dir_ref) = dir.l1_partitions.get(l0) else {
        return Err(Error::Invalid(
            "hierarchical L0 partition out of bounds".into(),
        ));
    };
    let part_prefix = partition_prefix(dir_ref)?;
    let payload = store.get(dir_ref).await?;
    let mut part: L1PartitionDir = decode(&payload)?;
    validate_l1_partition(&part, part_prefix, schema, dir, l0)?;
    let centers = fetch_and_decode_centers(
        store,
        &part.l1_centers,
        part.clusters.len(),
        schema.dimension,
    )
    .await?;
    for (cluster, center) in part.clusters.iter_mut().zip(centers) {
        cluster.center = center;
    }
    Ok(
        HierarchicalL1Partition::new(l0, part.clusters, dir.compact_encoding, dir.local_rerank)
            .with_posting_filters(part.posting_filters),
    )
}

pub(super) async fn collect_all_references(
    store: &dyn BlobStore,
    _prefix: &str,
    schema: &IndexSchema,
    dir: &HierarchicalIvfDirectory,
) -> Result<Vec<ObjectRef>> {
    let mut out = Vec::with_capacity(dir.l0_centers.len() + dir.l1_partitions.len() * 4);
    let mut seen_keys = std::collections::BTreeMap::new();
    for reference in dir.l0_centers.iter().chain(dir.l1_partitions.iter()) {
        push_unique_reference(&mut out, &mut seen_keys, reference.clone())?;
    }

    let tasks: Vec<(usize, usize, &ObjectRef)> = dir
        .l1_partitions
        .iter()
        .enumerate()
        .map(|(l0, reference)| (l0, 0, reference))
        .collect();
    let mut payloads: Vec<Option<Bytes>> = vec![None; dir.l1_partitions.len()];
    for (l0, _, payload) in fetch_refs_bounded(store, tasks).await? {
        payloads[l0] = Some(payload);
    }

    for (l0, maybe_payload) in payloads.into_iter().enumerate() {
        let part_prefix = partition_prefix(&dir.l1_partitions[l0])?;
        let payload = maybe_payload.ok_or_else(|| corrupt("missing hierarchical L1 partition"))?;
        let part: L1PartitionDir = decode(&payload)?;
        validate_l1_partition(&part, part_prefix, schema, dir, l0)?;
        for reference in part.l1_centers {
            push_unique_reference(&mut out, &mut seen_keys, reference)?;
        }
        if let Some(pf) = part.posting_filters {
            push_unique_reference(&mut out, &mut seen_keys, pf.object)?;
        }
        for cluster in part.clusters {
            for reference in cluster.pages.into_iter().chain(cluster.rerank_pages) {
                push_unique_reference(&mut out, &mut seen_keys, reference)?;
            }
        }
    }
    Ok(out)
}

fn sample_budget(options: HierarchicalTrainingOptions, dimension: usize) -> usize {
    let k0 = options.l0_clusters.max(1) as u64;
    let dim = dimension.max(1) as u64;
    let work_cap = (options.max_distance_coordinates / (RESERVE_PASSES_BOUND * k0 * dim))
        .max(k0)
        .min(MAX_SAMPLE_CAP as u64) as usize;
    let desired = options
        .l0_clusters
        .saturating_mul(options.l1_per_l0)
        .saturating_mul(options.samples_per_centroid.min(32))
        .max(
            options
                .l0_clusters
                .saturating_mul(options.samples_per_centroid),
        );
    desired.min(work_cap).max(1)
}

pub(super) struct PreparedL1Cluster {
    pub(super) filter_terms: Option<Vec<u64>>,
    pub(super) filter_hints: s3v_index::centroid_blocks::ClusterFilterHints,
    pub(super) posting_pages: Vec<Bytes>,
    pub(super) rerank_pages: Vec<Bytes>,
    pub(super) colocated_rerank: bool,
    pub(super) columnar_rerank_meta: Vec<s3v_format::ColumnarRerankPageMeta>,
    pub(super) posting_row_offsets: Vec<u32>,
    pub(super) filter_rows: Option<Vec<VersionedDocument>>,
}

pub(super) struct L1EncodeContext<'a> {
    pub(super) id: &'a IndexId,
    pub(super) schema: &'a IndexSchema,
    pub(super) cursor: u64,
    pub(super) encoding: Option<CompactEncoding>,
    pub(super) local_rerank: bool,
    pub(super) columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    pub(super) colocated_max_bytes: Option<usize>,
    pub(super) canonical_ranges: Option<&'a [RecordPageRange]>,
}

pub(super) fn encode_l1_cluster_pages(
    ctx: &L1EncodeContext<'_>,
    center: &[f64],
    mut bucket: Vec<VersionedDocument>,
) -> Result<PreparedL1Cluster> {
    let L1EncodeContext {
        id,
        schema,
        cursor,
        encoding,
        local_rerank,
        columnar_rerank,
        colocated_max_bytes,
        canonical_ranges,
    } = *ctx;
    bucket.sort_by(|a, b| a.document.key.cmp(&b.document.key));
    let refs: Vec<&VersionedDocument> = bucket.iter().collect();
    let filter_terms = centroid_blocks::summarize(refs.clone());
    let filter_hints = centroid_blocks::summarize_hints(refs);

    match encoding {
        Some(
            enc @ (CompactEncoding::Int8
            | CompactEncoding::RaBitQ
            | CompactEncoding::ExRaBitQ2
            | CompactEncoding::ExRaBitQ4),
        ) => {
            if !enc.supported(schema) {
                return Err(Error::Invalid(format!(
                    "{enc:?} compact encoding unsupported for hierarchical IVF schema"
                )));
            }
            let (rerank_blocks, columnar_rerank_meta) = if local_rerank {
                if let Some(precision) = columnar_rerank {
                    let encoded = s3v_format::encode_columnar_rerank_pages_with_meta(
                        id,
                        schema,
                        cursor,
                        precision,
                        bucket.iter(),
                        centroid_blocks::SCALED_RERANK_BLOCK_BYTES,
                    )?;
                    let mut blocks = Vec::with_capacity(encoded.len());
                    let mut metas = Vec::with_capacity(encoded.len());
                    for (bytes, range, meta) in encoded {
                        blocks.push((bytes, range));
                        metas.push(meta);
                    }
                    (blocks, metas)
                } else {
                    (
                        packed_vectors::encode_pages_with_limit(
                            id,
                            schema,
                            cursor,
                            bucket.iter(),
                            centroid_blocks::SCALED_RERANK_BLOCK_BYTES,
                        )?,
                        Vec::new(),
                    )
                }
            } else {
                (Vec::new(), Vec::new())
            };
            if rerank_blocks.len() > MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER {
                return Err(Error::Capacity(
                    "hierarchical L1 cluster rerank page count exceeds 1024".into(),
                ));
            }
            let rows_per_page = enc.max_page_rows(schema.dimension).max(1);
            let mut posting_pages = Vec::new();
            let mut posting_row_offsets = Vec::new();
            let mut cumulative_rows = 0u32;
            for chunk in bucket.chunks(rows_per_page) {
                posting_row_offsets.push(cumulative_rows);
                let chunk_len = u32::try_from(chunk.len()).map_err(|_| {
                    Error::Capacity("hierarchical L1 cluster row count exceeds u32".into())
                })?;
                cumulative_rows = cumulative_rows.checked_add(chunk_len).ok_or_else(|| {
                    Error::Capacity("hierarchical L1 cluster row offset overflow".into())
                })?;
                let rows = chunk
                    .iter()
                    .map(|record| {
                        let key = record.document.key.as_str();
                        if local_rerank {
                            let ordinal =
                                rerank_blocks.partition_point(|(_, range)| range.last() < key);
                            rerank_blocks
                                .get(ordinal)
                                .filter(|(_, range)| range.first() <= key)
                                .map(|_| (ordinal as u32, record))
                                .ok_or_else(|| corrupt("missing hierarchical L1 rerank block"))
                        } else {
                            let ranges = canonical_ranges.ok_or_else(|| {
                                corrupt("missing canonical ranges for canonical-rerank L1 IVF")
                            })?;
                            let ordinal = ranges.partition_point(|range| range.last() < key);
                            ranges
                                .get(ordinal)
                                .filter(|range| range.first() <= key)
                                .map(|_| (ordinal as u32, record))
                                .ok_or_else(|| corrupt("missing canonical range for L1 IVF row"))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                posting_pages.push(compact_candidates::encode_with_metric(
                    enc,
                    schema.metric,
                    center,
                    schema.dimension,
                    rows,
                )?);
            }
            if posting_pages.len() > MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER {
                return Err(Error::Capacity(
                    "hierarchical L1 cluster posting page count exceeds 1024".into(),
                ));
            }
            let mut rerank_pages: Vec<Bytes> =
                rerank_blocks.into_iter().map(|(bytes, _)| bytes).collect();
            let mut colocated_rerank = false;
            if local_rerank
                && columnar_rerank.is_some()
                && posting_pages.len() == 1
                && rerank_pages.len() == 1
                && let Some(max_bytes) = colocated_max_bytes
            {
                let max_bytes = max_bytes.min(MAX_BATCH_BYTES);
                let combined_len = 13usize
                    .checked_add(posting_pages[0].len())
                    .and_then(|n| n.checked_add(rerank_pages[0].len()));
                if combined_len.is_some_and(|len| len <= max_bytes) {
                    let colocated_block = s3v_format::encode_colocated_cluster_block(
                        &posting_pages[0],
                        &rerank_pages[0],
                        max_bytes,
                    )?;
                    posting_pages = vec![colocated_block];
                    rerank_pages.clear();
                    colocated_rerank = true;
                }
            }
            let filter_rows = (local_rerank && columnar_rerank.is_some()).then(|| {
                bucket
                    .into_iter()
                    .map(|record| VersionedDocument {
                        sequence: 0,
                        document: Document {
                            key: String::new(),
                            vector: Vec::new(),
                            metadata: record.document.metadata,
                            text: None,
                        },
                    })
                    .collect()
            });
            Ok(PreparedL1Cluster {
                filter_terms,
                filter_hints,
                posting_pages,
                rerank_pages,
                colocated_rerank,
                columnar_rerank_meta,
                posting_row_offsets,
                filter_rows,
            })
        }
        Some(other) => Err(Error::Invalid(format!(
            "hierarchical IVF compact encoding {other:?} unsupported"
        ))),
        None => {
            let pages = packed_vectors::encode_pages_with_limit(
                id,
                schema,
                cursor,
                bucket.iter(),
                MAX_BATCH_BYTES,
            )?;
            if pages.len() > MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER {
                return Err(Error::Capacity(
                    "hierarchical L1 cluster f32 posting count exceeds 1024".into(),
                ));
            }
            Ok(PreparedL1Cluster {
                filter_terms,
                filter_hints,
                posting_pages: pages.into_iter().map(|(bytes, _)| bytes).collect(),
                rerank_pages: Vec::new(),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                filter_rows: None,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn build_hierarchical_ivf(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    prefix: &str,
    checkpoint: &Checkpoint,
    cpu: Arc<Semaphore>,
    encoding: Option<CompactEncoding>,
    local_rerank: bool,
    config: HierarchicalBuildConfig,
) -> Result<Option<(HierarchicalIvfDirectory, Vec<Vec<f64>>)>> {
    config.options.validate()?;
    if checkpoint.records_pages.is_empty() {
        return Ok(None);
    }
    let compact_encoding = match encoding {
        Some(
            enc @ (CompactEncoding::Int8
            | CompactEncoding::RaBitQ
            | CompactEncoding::ExRaBitQ2
            | CompactEncoding::ExRaBitQ4),
        ) if enc.supported(schema) => Some(enc),
        Some(
            CompactEncoding::Int8
            | CompactEncoding::RaBitQ
            | CompactEncoding::ExRaBitQ2
            | CompactEncoding::ExRaBitQ4,
        ) => None,
        Some(_) => {
            return Err(Error::Invalid(
                "hierarchical IVF supports only full-precision, Int8, RaBitQ, ExRaBitQ2, or ExRaBitQ4 compact encoding"
                    .into(),
            ));
        }
        None => None,
    };
    let effective_local_rerank = compact_encoding.is_some() && local_rerank;
    let effective_columnar_rerank = effective_local_rerank
        .then_some(config.columnar_rerank)
        .flatten();
    let recipe = match compact_encoding {
        Some(CompactEncoding::Int8) => RECIPE_COMPACT_INT8,
        Some(CompactEncoding::RaBitQ) => RECIPE_COMPACT_RABITQ,
        Some(CompactEncoding::ExRaBitQ2) => RECIPE_COMPACT_EXRABITQ2,
        Some(CompactEncoding::ExRaBitQ4) => RECIPE_COMPACT_EXRABITQ4,
        _ => RECIPE_F32,
    };

    // Pass 1: stream canonical pages one by one for deterministic reservoir sampling.
    let range_bytes: Option<u64> = checkpoint
        .record_page_ranges
        .as_ref()
        .map(|ranges| ranges.iter().map(|r| r.plaintext_bytes()).sum());
    let initial_options = range_bytes.map_or(config.options, |bytes| {
        config.options.sized_for_bytes(bytes)
    });
    let cap = sample_budget(initial_options, schema.dimension);
    let mut prng = s3v_proto::SplitMix64::from_seed(config.options.seed ^ 0x517c_c1b7_2722_0a95);
    let mut samples: Vec<Vec<f32>> = Vec::with_capacity(cap.min(1024));
    let mut seen = 0usize;
    for ordinal in 0..checkpoint.records_pages.len() {
        let (records, _) = read_record_pages(
            store,
            id,
            schema,
            cursor,
            checkpoint,
            RecordSelection::Ordinal(ordinal),
        )
        .await?;
        for record in records.into_values() {
            seen += 1;
            if samples.len() < cap {
                samples.push(record.document.vector);
            } else {
                let slot = prng.gen_range(seen);
                if slot < cap {
                    samples[slot] = record.document.vector;
                }
            }
        }
    }
    if samples.is_empty() {
        return Ok(None);
    }

    let total_canonical_bytes = range_bytes.unwrap_or_else(|| {
        (seen as u64)
            .saturating_mul(schema.dimension as u64)
            .saturating_mul(4)
    });
    let train_schema = schema.clone();
    let train_options = config.options.sized_for_bytes(total_canonical_bytes);
    let train_permit = cpu
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| Error::Dependency("CPU semaphore closed".into()))?;
    let centroids = tokio::task::spawn_blocking(move || {
        let _permit = train_permit;
        HierarchicalCentroids::train(&train_schema, &samples, train_options)
    })
    .await
    .map_err(|_| Error::Dependency("hierarchical centroid training failed".into()))??;
    let centroids = Arc::new(centroids);

    // Pass 2: stream canonical pages one by one into encrypted NVMe partition spill files.
    let raw_l0_count = centroids.l0_centers().len();
    let mut spill_writer = PartitionSpillWriter::new(config.spill_dir.as_deref(), raw_l0_count)?;
    for ordinal in 0..checkpoint.records_pages.len() {
        let (records, _) = read_record_pages(
            store,
            id,
            schema,
            cursor,
            checkpoint,
            RecordSelection::Ordinal(ordinal),
        )
        .await?;
        let batch_centroids = Arc::clone(&centroids);
        let assign_permit = cpu
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| Error::Dependency("CPU semaphore closed".into()))?;
        let assigned = tokio::task::spawn_blocking(move || {
            let _permit = assign_permit;
            records
                .into_values()
                .map(|record| {
                    let l0 = batch_centroids.assign_l0(&record.document.vector);
                    let l1 = batch_centroids.assign_l1(l0, &record.document.vector);
                    (l0, l1, record)
                })
                .collect::<Vec<_>>()
        })
        .await
        .map_err(|_| Error::Dependency("hierarchical spill assignment failed".into()))?;
        for (l0, l1, record) in assigned {
            spill_writer.push(l0, l1, &record)?;
        }
    }
    let mut spill_reader = spill_writer.finish_all()?;

    // Pass 3: process exactly one L0 partition at a time, upload L1 children 4-wide, and drop.
    let canonical_ranges = checkpoint.record_page_ranges.as_deref();
    let mut active_l0_centers: Vec<Vec<f64>> = Vec::with_capacity(raw_l0_count);
    let mut l1_partition_refs: Vec<ObjectRef> = Vec::with_capacity(raw_l0_count);
    let mut l1_partition_leaf_counts: Vec<u32> = Vec::with_capacity(raw_l0_count);
    let mut total_leaf_pages: usize = 0;

    for raw_l0 in 0..raw_l0_count {
        let entries = spill_reader.take_partition(raw_l0)?;
        if entries.is_empty() {
            continue;
        }
        let l1_centers_all = centroids.l1_centers(raw_l0);
        let mut buckets: Vec<Vec<VersionedDocument>> = vec![Vec::new(); l1_centers_all.len()];
        for (l1, record) in entries {
            let slot = buckets
                .get_mut(l1)
                .ok_or_else(|| corrupt("hierarchical spill L1 ordinal out of bounds"))?;
            slot.push(record);
        }

        let packed_l0 = l1_partition_refs.len();
        active_l0_centers.push(centroids.l0_centers()[raw_l0].clone());

        let mut active_l1_centers = Vec::new();
        let mut active_buckets = Vec::new();
        for (center, bucket) in l1_centers_all.iter().zip(buckets) {
            if !bucket.is_empty() {
                active_l1_centers.push(center.clone());
                active_buckets.push(bucket);
            }
        }
        let before_leaf_pages = total_leaf_pages;
        let dir_ref = encode_and_upload_l1_partition(
            store,
            id,
            schema,
            cursor,
            prefix,
            packed_l0,
            compact_encoding,
            effective_local_rerank,
            effective_columnar_rerank,
            train_options.colocated_max_bytes,
            canonical_ranges,
            active_l1_centers,
            active_buckets,
            &cpu,
            &mut total_leaf_pages,
            MAX_HIERARCHICAL_TOTAL_PAGES,
        )
        .await?;
        let part_leaf_pages = u32::try_from(total_leaf_pages - before_leaf_pages)
            .map_err(|_| Error::Capacity("hierarchical L1 partition leaf count overflow".into()))?;
        l1_partition_refs.push(dir_ref);
        l1_partition_leaf_counts.push(part_leaf_pages);
    }

    if active_l0_centers.is_empty() {
        return Ok(None);
    }
    let l0_centers = upload_center_objects(
        store,
        &format!("{prefix}/l0-centers"),
        &active_l0_centers,
        schema.dimension,
        IO_CONCURRENCY,
    )
    .await?;

    let dir = HierarchicalIvfDirectory {
        recipe,
        training: train_options,
        l0_centers,
        l0_count: active_l0_centers.len(),
        l1_partitions: l1_partition_refs,
        center_f32: true,
        compact_encoding,
        local_rerank: effective_local_rerank,
        columnar_rerank: effective_columnar_rerank,
        l1_partition_watermarks: Vec::new(),
        l1_partition_leaf_counts,
    };
    dir.validate(id, schema, cursor, prefix, false)?;
    Ok(Some((dir, active_l0_centers)))
}

#[allow(clippy::too_many_arguments)]
async fn encode_and_upload_l1_partition(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    prefix: &str,
    packed_l0: usize,
    compact_encoding: Option<CompactEncoding>,
    local_rerank: bool,
    columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    colocated_max_bytes: Option<usize>,
    canonical_ranges: Option<&[RecordPageRange]>,
    active_l1_centers: Vec<Vec<f64>>,
    active_buckets: Vec<Vec<VersionedDocument>>,
    cpu: &Arc<Semaphore>,
    total_leaf_pages: &mut usize,
    max_total_leaf_pages: usize,
) -> Result<ObjectRef> {
    if active_buckets.len() > MAX_HIERARCHICAL_L1_PER_L0 {
        return Err(Error::Capacity(
            "hierarchical L1 cluster count exceeds 128".into(),
        ));
    }
    let canonical_owned = canonical_ranges.map(|r| r.to_vec());
    let enc_id = id.clone();
    let enc_schema = schema.clone();
    let enc_centers = active_l1_centers.clone();
    let enc_permit = cpu
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| Error::Dependency("CPU semaphore closed".into()))?;
    let prepared = tokio::task::spawn_blocking(move || {
        let _permit = enc_permit;
        let ctx = L1EncodeContext {
            id: &enc_id,
            schema: &enc_schema,
            cursor,
            encoding: compact_encoding,
            local_rerank,
            columnar_rerank,
            colocated_max_bytes,
            canonical_ranges: canonical_owned.as_deref(),
        };
        active_buckets
            .into_iter()
            .zip(enc_centers)
            .map(|(bucket, center)| encode_l1_cluster_pages(&ctx, &center, bucket))
            .collect::<Result<Vec<_>>>()
    })
    .await
    .map_err(|_| Error::Dependency("hierarchical L1 encoding failed".into()))??;

    enum ChildSlot {
        Posting(usize, usize),
        Rerank(usize, usize),
    }

    struct ClusterBuildMeta {
        colocated_rerank: bool,
        filter_terms: Option<Vec<u64>>,
        filter_hints: s3v_index::centroid_blocks::ClusterFilterHints,
        columnar_rerank_meta: Vec<s3v_format::ColumnarRerankPageMeta>,
        posting_row_offsets: Vec<u32>,
    }

    let mut cluster_metas: Vec<ClusterBuildMeta> = Vec::with_capacity(prepared.len());
    let mut posting_slots: Vec<Vec<Option<ObjectRef>>> = Vec::with_capacity(prepared.len());
    let mut rerank_slots: Vec<Vec<Option<ObjectRef>>> = Vec::with_capacity(prepared.len());
    let mut rerank_desc_slots: Vec<Vec<Option<s3v_format::EnvelopeRangeDescriptor>>> =
        Vec::with_capacity(prepared.len());
    let emit_posting_filters =
        compact_encoding.is_some() && local_rerank && columnar_rerank.is_some();
    let mut cluster_filter_rows: Vec<Vec<VersionedDocument>> = if emit_posting_filters {
        Vec::with_capacity(prepared.len())
    } else {
        Vec::new()
    };
    let mut upload_tasks = Vec::new();
    for (packed_l1, item) in prepared.into_iter().enumerate() {
        let page_count = item.posting_pages.len();
        let rerank_count = item.rerank_pages.len();
        *total_leaf_pages = total_leaf_pages
            .checked_add(page_count + rerank_count)
            .ok_or_else(|| Error::Capacity("hierarchical total page count overflow".into()))?;
        if *total_leaf_pages > max_total_leaf_pages {
            return Err(Error::Capacity(
                "hierarchical total page count exceeds tree manifest limit".into(),
            ));
        }
        for (ordinal, bytes) in item.posting_pages.into_iter().enumerate() {
            upload_tasks.push((
                ChildSlot::Posting(packed_l1, ordinal),
                format!("{prefix}/l1-postings/{packed_l0}/{packed_l1}/{ordinal}"),
                bytes,
                false,
            ));
        }
        for (ordinal, bytes) in item.rerank_pages.into_iter().enumerate() {
            let capture_descriptor = !item.colocated_rerank
                && item.columnar_rerank_meta.get(ordinal).is_some_and(|meta| {
                    meta.total_plaintext_bytes > centroid_blocks::DIRECT_ORDINAL_FULL_GET_THRESHOLD
                });
            upload_tasks.push((
                ChildSlot::Rerank(packed_l1, ordinal),
                format!("{prefix}/l1-rerank/{packed_l0}/{packed_l1}/{ordinal}"),
                bytes,
                capture_descriptor,
            ));
        }
        posting_slots.push(vec![None; page_count]);
        rerank_slots.push(vec![None; rerank_count]);
        rerank_desc_slots.push(vec![None; rerank_count]);
        if emit_posting_filters {
            cluster_filter_rows.push(
                item.filter_rows
                    .ok_or_else(|| corrupt("missing cluster rows for posting filter build"))?,
            );
        }
        cluster_metas.push(ClusterBuildMeta {
            colocated_rerank: item.colocated_rerank,
            filter_terms: item.filter_terms,
            filter_hints: item.filter_hints,
            columnar_rerank_meta: item.columnar_rerank_meta,
            posting_row_offsets: item.posting_row_offsets,
        });
    }

    let mut in_flight = FuturesUnordered::new();
    for (slot, key, payload, capture_descriptor) in upload_tasks {
        if in_flight.len() >= IO_CONCURRENCY {
            let (done_slot, reference, descriptor) = in_flight
                .next()
                .await
                .expect("bounded L1 upload queue non-empty")?;
            match done_slot {
                ChildSlot::Posting(l1, page) => posting_slots[l1][page] = Some(reference),
                ChildSlot::Rerank(l1, page) => {
                    rerank_slots[l1][page] = Some(reference);
                    rerank_desc_slots[l1][page] = descriptor;
                }
            }
        }
        in_flight.push(async move {
            if capture_descriptor {
                let uploaded = store.put_with_range_descriptor(&key, payload).await?;
                checked_reference(&uploaded.reference, &key)?;
                if let Some(desc) = uploaded.range_descriptor.as_ref() {
                    desc.validate_structure()
                        .map_err(|_| corrupt("uploaded rerank range descriptor invalid"))?;
                }
                Ok::<_, Error>((slot, uploaded.reference, uploaded.range_descriptor))
            } else {
                let reference = store.put(&key, payload).await?;
                checked_reference(&reference, &key)?;
                Ok::<_, Error>((slot, reference, None))
            }
        });
    }
    while let Some(done) = in_flight.next().await {
        let (done_slot, reference, descriptor) = done?;
        match done_slot {
            ChildSlot::Posting(l1, page) => posting_slots[l1][page] = Some(reference),
            ChildSlot::Rerank(l1, page) => {
                rerank_slots[l1][page] = Some(reference);
                rerank_desc_slots[l1][page] = descriptor;
            }
        }
    }
    let clusters: Vec<centroid_blocks::Cluster> = cluster_metas
        .into_iter()
        .zip(posting_slots)
        .zip(rerank_slots)
        .zip(rerank_desc_slots)
        .map(|(((meta, p_slots), r_slots), d_slots)| {
            let pages = p_slots
                .into_iter()
                .map(|s| s.ok_or_else(|| Error::Dependency("missing L1 posting upload".into())))
                .collect::<Result<Vec<_>>>()?;
            let rerank_pages = if meta.colocated_rerank {
                pages.clone()
            } else {
                r_slots
                    .into_iter()
                    .map(|s| s.ok_or_else(|| Error::Dependency("missing L1 rerank upload".into())))
                    .collect::<Result<Vec<_>>>()?
            };
            let rerank_range_descriptors =
                if meta.colocated_rerank || d_slots.iter().all(Option::is_none) {
                    Vec::new()
                } else {
                    d_slots
                };
            Ok(centroid_blocks::Cluster {
                center: Vec::new(),
                pages,
                encoding: compact_encoding,
                rerank_pages,
                filter_terms: meta.filter_terms,
                filter_hints: Some(meta.filter_hints),
                colocated_rerank: meta.colocated_rerank,
                columnar_rerank_meta: meta.columnar_rerank_meta,
                posting_row_offsets: meta.posting_row_offsets,
                rerank_range_descriptors,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let posting_filters = if emit_posting_filters {
        encode_and_upload_posting_filters_with_limit(
            store,
            id,
            schema,
            cursor,
            prefix,
            packed_l0,
            &clusters,
            cluster_filter_rows,
            cpu,
            total_leaf_pages,
            max_total_leaf_pages,
        )
        .await?
    } else {
        None
    };

    let l1_centers = upload_center_objects(
        store,
        &format!("{prefix}/l1-centers/{packed_l0}"),
        &active_l1_centers,
        schema.dimension,
        IO_CONCURRENCY,
    )
    .await?;

    let dir_bytes = finalize_l1_partition_dir(packed_l0, l1_centers, clusters, posting_filters)?;
    let dir_key = format!("{prefix}/l1-dir/{packed_l0}");
    let dir_ref = store.put(&dir_key, dir_bytes).await?;
    checked_reference(&dir_ref, &dir_key)?;
    Ok(dir_ref)
}

fn l1_overflow_split_limit(target_posting_bytes: usize, dimension: usize) -> usize {
    (target_posting_bytes / (dimension * 2).max(64))
        .max(32)
        .saturating_mul(2)
}

fn split_overflowing_l1_clusters(
    schema: &IndexSchema,
    training: HierarchicalTrainingOptions,
    l0: usize,
    clusters: &mut Vec<(Vec<f64>, Vec<VersionedDocument>)>,
) -> Result<()> {
    let split_limit = l1_overflow_split_limit(training.target_posting_bytes, schema.dimension);
    let mut unsplit = vec![false; clusters.len()];
    let mut round = 0u64;
    while clusters.len() < MAX_HIERARCHICAL_L1_PER_L0 {
        let Some(idx) = clusters
            .iter()
            .enumerate()
            .find_map(|(i, (_, docs))| (!unsplit[i] && docs.len() > split_limit).then_some(i))
        else {
            break;
        };
        let docs = &clusters[idx].1;
        let step = (docs.len() / 256).max(1);
        let samples: Vec<Vec<f32>> = docs
            .iter()
            .step_by(step)
            .take(256)
            .map(|doc| doc.document.vector.clone())
            .collect();
        let split_options = HierarchicalTrainingOptions {
            l0_clusters: 1,
            l1_per_l0: 2,
            samples_per_centroid: 64,
            seed: training
                .seed
                .wrapping_add(l0 as u64 + 1)
                .wrapping_add(round.wrapping_mul(997)),
            ..training
        };
        round = round.wrapping_add(1);
        let trained = HierarchicalCentroids::train(schema, &samples, split_options)?;
        let sub_centers = trained.l1_centers(0);
        if sub_centers.len() < 2 {
            unsplit[idx] = true;
            continue;
        }
        let mut left = Vec::new();
        let mut right = Vec::new();
        for doc in &clusters[idx].1 {
            let side = s3v_index::rank_centers(schema.metric, sub_centers, &doc.document.vector, 1)
                .first()
                .copied()
                .unwrap_or(0);
            if side == 0 {
                left.push(doc.clone());
            } else {
                right.push(doc.clone());
            }
        }
        if left.is_empty() || right.is_empty() {
            unsplit[idx] = true;
            continue;
        }
        clusters[idx] = (sub_centers[0].clone(), left);
        unsplit[idx] = false;
        clusters.insert(idx + 1, (sub_centers[1].clone(), right));
        unsplit.insert(idx + 1, false);
    }
    Ok(())
}

async fn fetch_reused_l1_dir(
    store: &dyn BlobStore,
    l0: usize,
    dir_ref: &ObjectRef,
) -> Result<(usize, Bytes)> {
    let payload = store.get(dir_ref).await?;
    Ok((l0, payload))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn apply_incremental_l1_updates(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    base_through: u64,
    prefix: &str,
    base_dir: &HierarchicalIvfDirectory,
    cpu: Arc<Semaphore>,
    old_vectors: std::collections::BTreeMap<String, Vec<f32>>,
    new_docs: std::collections::BTreeMap<String, VersionedDocument>,
) -> Result<Option<(HierarchicalIvfDirectory, Vec<Vec<f64>>)>> {
    apply_incremental_l1_updates_with_page_limit(
        store,
        id,
        schema,
        cursor,
        base_through,
        prefix,
        base_dir,
        cpu,
        old_vectors,
        new_docs,
        MAX_HIERARCHICAL_TOTAL_PAGES,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn apply_incremental_l1_updates_with_page_limit(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    base_through: u64,
    prefix: &str,
    base_dir: &HierarchicalIvfDirectory,
    cpu: Arc<Semaphore>,
    old_vectors: std::collections::BTreeMap<String, Vec<f32>>,
    new_docs: std::collections::BTreeMap<String, VersionedDocument>,
    max_total_leaf_pages: usize,
) -> Result<Option<(HierarchicalIvfDirectory, Vec<Vec<f64>>)>> {
    if !base_dir.local_rerank
        || base_dir.l0_count <= 1
        || base_through == 0
        || (old_vectors.is_empty() && new_docs.is_empty())
    {
        return Ok(None);
    }
    let l0_centers = base_dir.hydrate_l0_centers(store, schema.dimension).await?;
    if l0_centers.len() != base_dir.l0_count {
        return Err(corrupt("hierarchical L0 center count mismatch"));
    }

    let mut removes_by_l0: std::collections::BTreeMap<usize, std::collections::BTreeSet<String>> =
        std::collections::BTreeMap::new();
    for (key, vector) in old_vectors {
        let l0 = s3v_index::rank_centers(schema.metric, &l0_centers, &vector, 1)
            .first()
            .copied()
            .ok_or_else(|| corrupt("empty hierarchical L0 centers"))?;
        removes_by_l0.entry(l0).or_default().insert(key);
    }

    let mut upserts_by_l0: std::collections::BTreeMap<usize, Vec<VersionedDocument>> =
        std::collections::BTreeMap::new();
    for (_, doc) in new_docs {
        let l0 = s3v_index::rank_centers(schema.metric, &l0_centers, &doc.document.vector, 1)
            .first()
            .copied()
            .ok_or_else(|| corrupt("empty hierarchical L0 centers"))?;
        upserts_by_l0.entry(l0).or_default().push(doc);
    }

    let mut affected_l0s: std::collections::BTreeSet<usize> =
        removes_by_l0.keys().copied().collect();
    affected_l0s.extend(upserts_by_l0.keys().copied());
    if affected_l0s.is_empty()
        || affected_l0s.len() == base_dir.l0_count
        || affected_l0s.len().saturating_mul(2) > base_dir.l0_count
    {
        return Ok(None);
    }

    let mut reused_leaf_counts: Vec<Option<u32>> = vec![None; base_dir.l0_count];
    let mut total_leaf_pages = 0usize;
    if base_dir.l1_partition_leaf_counts.len() == base_dir.l0_count {
        for (l0, &leaf_count) in base_dir.l1_partition_leaf_counts.iter().enumerate() {
            if affected_l0s.contains(&l0) {
                continue;
            }
            if leaf_count == 0 {
                return Err(corrupt(
                    "hierarchical L1 partition leaf count must be positive",
                ));
            }
            total_leaf_pages = total_leaf_pages
                .checked_add(leaf_count as usize)
                .ok_or_else(|| Error::Capacity("hierarchical total page count overflow".into()))?;
            if total_leaf_pages > max_total_leaf_pages {
                return Err(Error::Capacity(
                    "hierarchical total page count exceeds tree manifest limit".into(),
                ));
            }
            reused_leaf_counts[l0] = Some(leaf_count);
        }
    } else {
        // Legacy directories omit `l1_partition_leaf_counts`; stream reused L1 partition
        // directories with bounded concurrency, drop each payload immediately after decoding,
        // and fail fast as soon as the aggregate leaf-page limit is exceeded.
        let mut pending_reused = base_dir
            .l1_partitions
            .iter()
            .enumerate()
            .filter(|(l0, _)| !affected_l0s.contains(l0));
        let mut in_flight = FuturesUnordered::new();
        for _ in 0..IO_CONCURRENCY {
            if let Some((l0, dir_ref)) = pending_reused.next() {
                in_flight.push(fetch_reused_l1_dir(store, l0, dir_ref));
            }
        }
        while let Some(fetched) = in_flight.next().await {
            let (l0, payload) = fetched?;
            let dir_ref = &base_dir.l1_partitions[l0];
            let part_prefix = partition_prefix(dir_ref)?;
            let part: L1PartitionDir = decode(&payload)?;
            drop(payload);
            validate_l1_partition(&part, part_prefix, schema, base_dir, l0)?;
            let reused_pages = l1_partition_leaf_page_count(&part)?;
            let reused_u32 = u32::try_from(reused_pages).map_err(|_| {
                Error::Capacity("hierarchical L1 partition leaf count overflow".into())
            })?;
            total_leaf_pages = total_leaf_pages
                .checked_add(reused_pages)
                .ok_or_else(|| Error::Capacity("hierarchical total page count overflow".into()))?;
            if total_leaf_pages > max_total_leaf_pages {
                return Err(Error::Capacity(
                    "hierarchical total page count exceeds tree manifest limit".into(),
                ));
            }
            reused_leaf_counts[l0] = Some(reused_u32);
            if let Some((next_l0, next_ref)) = pending_reused.next() {
                in_flight.push(fetch_reused_l1_dir(store, next_l0, next_ref));
            }
        }
    }

    let mut new_l1_partitions = Vec::with_capacity(base_dir.l0_count);
    let mut new_watermarks = Vec::with_capacity(base_dir.l0_count);
    let mut new_leaf_counts = Vec::with_capacity(base_dir.l0_count);

    for (l0, reused_leaf_count) in reused_leaf_counts.into_iter().enumerate() {
        let l0_base_watermark = base_dir
            .l1_partition_watermarks
            .get(l0)
            .copied()
            .unwrap_or(base_through);
        if !affected_l0s.contains(&l0) {
            let leaf_count = reused_leaf_count
                .ok_or_else(|| corrupt("missing reused hierarchical L1 partition leaf count"))?;
            new_l1_partitions.push(base_dir.l1_partitions[l0].clone());
            new_watermarks.push(l0_base_watermark);
            new_leaf_counts.push(leaf_count);
            continue;
        }

        let dir_ref = &base_dir.l1_partitions[l0];
        let part_prefix = partition_prefix(dir_ref)?;
        let payload = store.get(dir_ref).await?;
        let part: L1PartitionDir = decode(&payload)?;
        validate_l1_partition(&part, part_prefix, schema, base_dir, l0)?;
        let l1_centers = fetch_and_decode_centers(
            store,
            &part.l1_centers,
            part.clusters.len(),
            schema.dimension,
        )
        .await?;

        let mut cluster_docs: Vec<Vec<VersionedDocument>> = Vec::with_capacity(part.clusters.len());
        for cluster in &part.clusters {
            let mut docs = Vec::new();
            for rerank_ref in &cluster.rerank_pages {
                let page_docs = centroid_blocks::read_rerank_page(
                    store,
                    id,
                    schema,
                    l0_base_watermark,
                    rerank_ref,
                )
                .await?;
                docs.extend(page_docs);
            }
            cluster_docs.push(docs);
        }

        if let Some(removes) = removes_by_l0.get(&l0) {
            let mut removed_keys = std::collections::BTreeSet::new();
            for docs in &mut cluster_docs {
                docs.retain(|doc| {
                    if removes.contains(&doc.document.key) {
                        removed_keys.insert(doc.document.key.clone());
                        false
                    } else {
                        true
                    }
                });
            }
            if removed_keys.len() != removes.len() {
                return Ok(None);
            }
        }

        if let Some(upserts) = upserts_by_l0.remove(&l0) {
            for doc in upserts {
                let l1 =
                    s3v_index::rank_centers(schema.metric, &l1_centers, &doc.document.vector, 1)
                        .first()
                        .copied()
                        .ok_or_else(|| corrupt("empty hierarchical L1 centers"))?;
                cluster_docs[l1].push(doc);
            }
        }

        let mut active_clusters: Vec<(Vec<f64>, Vec<VersionedDocument>)> = l1_centers
            .into_iter()
            .zip(cluster_docs)
            .filter(|(_, docs)| !docs.is_empty())
            .collect();
        if active_clusters.is_empty() {
            return Ok(None);
        }

        let split_schema = schema.clone();
        let split_training = base_dir.training;
        let split_permit = cpu
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| Error::Dependency("CPU semaphore closed".into()))?;
        let active_clusters = tokio::task::spawn_blocking(move || {
            let _permit = split_permit;
            split_overflowing_l1_clusters(&split_schema, split_training, l0, &mut active_clusters)?;
            Ok::<_, Error>(active_clusters)
        })
        .await
        .map_err(|_| Error::Dependency("hierarchical L1 split failed".into()))??;

        let (active_l1_centers, active_buckets): (Vec<_>, Vec<_>) =
            active_clusters.into_iter().unzip();
        let before_leaf_pages = total_leaf_pages;
        let new_dir_ref = encode_and_upload_l1_partition(
            store,
            id,
            schema,
            cursor,
            prefix,
            l0,
            base_dir.compact_encoding,
            base_dir.local_rerank,
            base_dir.columnar_rerank,
            base_dir.training.colocated_max_bytes,
            None,
            active_l1_centers,
            active_buckets,
            &cpu,
            &mut total_leaf_pages,
            max_total_leaf_pages,
        )
        .await?;
        let part_leaf_pages = u32::try_from(total_leaf_pages - before_leaf_pages)
            .map_err(|_| Error::Capacity("hierarchical L1 partition leaf count overflow".into()))?;
        new_l1_partitions.push(new_dir_ref);
        new_watermarks.push(cursor);
        new_leaf_counts.push(part_leaf_pages);
    }

    let new_dir = HierarchicalIvfDirectory {
        recipe: base_dir.recipe,
        training: base_dir.training,
        l0_centers: base_dir.l0_centers.clone(),
        l0_count: base_dir.l0_count,
        l1_partitions: new_l1_partitions,
        center_f32: base_dir.center_f32,
        compact_encoding: base_dir.compact_encoding,
        local_rerank: base_dir.local_rerank,
        columnar_rerank: base_dir.columnar_rerank,
        l1_partition_watermarks: new_watermarks,
        l1_partition_leaf_counts: new_leaf_counts,
    };
    new_dir.validate(id, schema, cursor, prefix, true)?;
    Ok(Some((new_dir, l0_centers)))
}
