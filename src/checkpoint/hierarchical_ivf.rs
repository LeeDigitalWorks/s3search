//! Format 16 two-level hierarchical IVF directory metadata and 3-pass streaming builder.
use super::{
    Checkpoint, CompactEncoding, MAX_BATCH_BYTES, RecordSelection, centroid_blocks,
    checked_reference, compact_candidates, corrupt, decode, fetch_refs_bounded, packed_vectors,
    read_record_pages, spill_builder::PartitionSpillWriter,
};
use crate::{
    Error, Result,
    model::{IndexId, IndexSchema, ObjectRef, VersionedDocument},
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
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct L1PartitionDir {
    pub(super) l0: usize,
    pub(super) l1_centers: Vec<ObjectRef>,
    pub(super) clusters: Vec<centroid_blocks::Cluster>,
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
    Ok(HierarchicalL1Partition::new(
        l0,
        part.clusters,
        dir.compact_encoding,
        dir.local_rerank,
    ))
}

pub(super) async fn collect_all_references(
    store: &dyn BlobStore,
    _prefix: &str,
    schema: &IndexSchema,
    dir: &HierarchicalIvfDirectory,
) -> Result<Vec<ObjectRef>> {
    let mut out = Vec::with_capacity(dir.l0_centers.len() + dir.l1_partitions.len() * 4);
    out.extend(dir.l0_centers.iter().cloned());
    out.extend(dir.l1_partitions.iter().cloned());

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

    let mut seen_keys = std::collections::BTreeSet::new();
    for (l0, maybe_payload) in payloads.into_iter().enumerate() {
        let part_prefix = partition_prefix(&dir.l1_partitions[l0])?;
        let payload = maybe_payload.ok_or_else(|| corrupt("missing hierarchical L1 partition"))?;
        let part: L1PartitionDir = decode(&payload)?;
        validate_l1_partition(&part, part_prefix, schema, dir, l0)?;
        for reference in part.l1_centers {
            if seen_keys.insert(reference.key.clone()) {
                out.push(reference);
            }
        }
        for cluster in part.clusters {
            for reference in cluster.pages.into_iter().chain(cluster.rerank_pages) {
                if seen_keys.insert(reference.key.clone()) {
                    out.push(reference);
                }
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
            let capture_offsets = local_rerank && columnar_rerank.is_some();
            let mut posting_pages = Vec::new();
            let mut posting_row_offsets = Vec::new();
            let mut cumulative_rows = 0u32;
            for chunk in bucket.chunks(rows_per_page) {
                if capture_offsets {
                    posting_row_offsets.push(cumulative_rows);
                    let chunk_len = u32::try_from(chunk.len()).map_err(|_| {
                        Error::Capacity("hierarchical L1 cluster row count exceeds u32".into())
                    })?;
                    cumulative_rows = cumulative_rows.checked_add(chunk_len).ok_or_else(|| {
                        Error::Capacity("hierarchical L1 cluster row offset overflow".into())
                    })?;
                }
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
            Ok(PreparedL1Cluster {
                filter_terms,
                filter_hints,
                posting_pages,
                rerank_pages,
                colocated_rerank,
                columnar_rerank_meta,
                posting_row_offsets,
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
        )
        .await?;
        l1_partition_refs.push(dir_ref);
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
    let mut upload_tasks = Vec::new();
    for (packed_l1, item) in prepared.into_iter().enumerate() {
        let page_count = item.posting_pages.len();
        let rerank_count = item.rerank_pages.len();
        *total_leaf_pages = total_leaf_pages
            .checked_add(page_count + rerank_count)
            .ok_or_else(|| Error::Capacity("hierarchical total page count overflow".into()))?;
        if *total_leaf_pages > MAX_HIERARCHICAL_TOTAL_PAGES {
            return Err(Error::Capacity(
                "hierarchical total page count exceeds tree manifest limit".into(),
            ));
        }
        for (ordinal, bytes) in item.posting_pages.into_iter().enumerate() {
            upload_tasks.push((
                ChildSlot::Posting(packed_l1, ordinal),
                format!("{prefix}/l1-postings/{packed_l0}/{packed_l1}/{ordinal}"),
                bytes,
            ));
        }
        for (ordinal, bytes) in item.rerank_pages.into_iter().enumerate() {
            upload_tasks.push((
                ChildSlot::Rerank(packed_l1, ordinal),
                format!("{prefix}/l1-rerank/{packed_l0}/{packed_l1}/{ordinal}"),
                bytes,
            ));
        }
        posting_slots.push(vec![None; page_count]);
        rerank_slots.push(vec![None; rerank_count]);
        cluster_metas.push(ClusterBuildMeta {
            colocated_rerank: item.colocated_rerank,
            filter_terms: item.filter_terms,
            filter_hints: item.filter_hints,
            columnar_rerank_meta: item.columnar_rerank_meta,
            posting_row_offsets: item.posting_row_offsets,
        });
    }

    let mut in_flight = FuturesUnordered::new();
    for (slot, key, payload) in upload_tasks {
        if in_flight.len() >= IO_CONCURRENCY {
            let (done_slot, reference) = in_flight
                .next()
                .await
                .expect("bounded L1 upload queue non-empty")?;
            match done_slot {
                ChildSlot::Posting(l1, page) => posting_slots[l1][page] = Some(reference),
                ChildSlot::Rerank(l1, page) => rerank_slots[l1][page] = Some(reference),
            }
        }
        in_flight.push(async move {
            let reference = store.put(&key, payload).await?;
            checked_reference(&reference, &key)?;
            Ok::<_, Error>((slot, reference))
        });
    }
    while let Some(done) = in_flight.next().await {
        let (done_slot, reference) = done?;
        match done_slot {
            ChildSlot::Posting(l1, page) => posting_slots[l1][page] = Some(reference),
            ChildSlot::Rerank(l1, page) => rerank_slots[l1][page] = Some(reference),
        }
    }
    let clusters: Vec<centroid_blocks::Cluster> = cluster_metas
        .into_iter()
        .zip(posting_slots)
        .zip(rerank_slots)
        .map(|((meta, p_slots), r_slots)| {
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
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let l1_centers = upload_center_objects(
        store,
        &format!("{prefix}/l1-centers/{packed_l0}"),
        &active_l1_centers,
        schema.dimension,
        IO_CONCURRENCY,
    )
    .await?;

    let mut partition_dir = L1PartitionDir {
        l0: packed_l0,
        l1_centers,
        clusters,
    };
    let mut dir_bytes = serde_json::to_vec(&partition_dir)?;
    if dir_bytes.len() > MAX_BATCH_BYTES {
        for cluster in &mut partition_dir.clusters {
            cluster.filter_hints = None;
        }
        dir_bytes = serde_json::to_vec(&partition_dir)?;
    }
    if dir_bytes.len() > MAX_BATCH_BYTES {
        return Err(Error::Capacity(
            "hierarchical L1 partition directory exceeds 1 MiB".into(),
        ));
    }
    let dir_key = format!("{prefix}/l1-dir/{packed_l0}");
    let dir_ref = store.put(&dir_key, Bytes::from(dir_bytes)).await?;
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

    let mut new_l1_partitions = Vec::with_capacity(base_dir.l0_count);
    let mut new_watermarks = Vec::with_capacity(base_dir.l0_count);
    let mut touched_leaf_pages = 0usize;

    for l0 in 0..base_dir.l0_count {
        let l0_base_watermark = base_dir
            .l1_partition_watermarks
            .get(l0)
            .copied()
            .unwrap_or(base_through);
        if !affected_l0s.contains(&l0) {
            new_l1_partitions.push(base_dir.l1_partitions[l0].clone());
            new_watermarks.push(l0_base_watermark);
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
            &mut touched_leaf_pages,
        )
        .await?;
        new_l1_partitions.push(new_dir_ref);
        new_watermarks.push(cursor);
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
    };
    new_dir.validate(id, schema, cursor, prefix, true)?;
    Ok(Some((new_dir, l0_centers)))
}
