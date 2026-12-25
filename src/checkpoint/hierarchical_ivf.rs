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
pub(super) const L0_FILTER_HINTS_MAGIC: &[u8; 5] = b"S3LH\x01";
const L0_FILTER_HINTS_HEADER_BYTES: usize = L0_FILTER_HINTS_MAGIC.len() + size_of::<u32>();
const L0_FILTER_HINTS_ZSTD_LEVEL: i32 = 3;
const L0_FILTER_HINTS_ZSTD_WINDOW_LOG: u32 = 21;
const MAX_L0_FILTER_HINTS_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;
const L0_FILTER_HINTS_DECODE_READ_BUFFER_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, Default)]
pub(crate) struct HierarchicalBuildConfig {
    pub options: HierarchicalTrainingOptions,
    pub spill_dir: Option<PathBuf>,
    pub max_l1_delta_segments: usize,
    pub columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    pub write_l0_filter_hints: bool,
    pub allow_text_delta_segments: bool,
}

impl HierarchicalBuildConfig {
    #[allow(dead_code)]
    pub(crate) fn with_write_l0_filter_hints(mut self, write: bool) -> Self {
        self.write_l0_filter_hints = write;
        self
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) l0_filter_hints: Option<ObjectRef>,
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

struct BoundedCountingWriter {
    written: usize,
    limit: usize,
}

impl std::io::Write for BoundedCountingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let next = self
            .written
            .checked_add(buf.len())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::WriteZero, "overflow"))?;
        if next > self.limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "limit exceeded",
            ));
        }
        self.written = next;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct BoundedVecWriter {
    buf: Vec<u8>,
    limit: usize,
}

impl std::io::Write for BoundedVecWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let next = self
            .buf
            .len()
            .checked_add(buf.len())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::WriteZero, "overflow"))?;
        if next > self.limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "limit exceeded",
            ));
        }
        self.buf.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct BoundedHintsFrameReader<R> {
    inner: R,
    expected_len: usize,
    read_bytes: usize,
    checked_prefix: bool,
}

impl<R: std::io::Read> std::io::Read for BoundedHintsFrameReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n == 0 {
            return Ok(0);
        }
        if !self.checked_prefix {
            self.checked_prefix = true;
            if buf[0] != b'[' {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "expected JSON array",
                ));
            }
        }
        let next = self.read_bytes.checked_add(n).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "length overflow")
        })?;
        if next > self.expected_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "decompressed payload exceeds declared length",
            ));
        }
        self.read_bytes = next;
        Ok(n)
    }
}

fn is_valid_l0_filter_hint(hint: &s3v_index::centroid_blocks::ClusterFilterHints) -> bool {
    // Active L0 partitions are always non-empty; a zero-row hint would falsely prove them empty.
    hint.row_count > 0 && hint.is_valid()
}

struct BoundedL0FilterHintsSeed {
    expected_len: usize,
}

impl<'de> serde::de::DeserializeSeed<'de> for BoundedL0FilterHintsSeed {
    type Value = Vec<Option<s3v_index::centroid_blocks::ClusterFilterHints>>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BoundedHintsVisitor {
            expected_len: usize,
        }

        impl<'de> serde::de::Visitor<'de> for BoundedHintsVisitor {
            type Value = Vec<Option<s3v_index::centroid_blocks::ClusterFilterHints>>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a bounded JSON array of optional L0 filter hints")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let cap = seq.size_hint().unwrap_or(0).min(self.expected_len);
                let mut values = Vec::with_capacity(cap);
                loop {
                    if values.len() == self.expected_len {
                        if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                            return Err(serde::de::Error::custom(
                                "hierarchical L0 filter hints length exceeds expected count",
                            ));
                        }
                        break;
                    }
                    let Some(item) = seq.next_element_seed(
                        super::group_directory::BoundedOptionalClusterFilterHintsSeed,
                    )?
                    else {
                        return Err(serde::de::Error::custom(
                            "hierarchical L0 filter hints length mismatch",
                        ));
                    };
                    if let Some(hint) = item.as_ref()
                        && !is_valid_l0_filter_hint(hint)
                    {
                        return Err(serde::de::Error::custom(
                            "hierarchical L0 filter hint invalid",
                        ));
                    }
                    values.push(item);
                }
                Ok(values)
            }
        }

        deserializer.deserialize_seq(BoundedHintsVisitor {
            expected_len: self.expected_len,
        })
    }
}

pub(super) fn encode_l0_filter_hints(
    hints: &[Option<s3v_index::centroid_blocks::ClusterFilterHints>],
) -> Result<Bytes> {
    if hints.is_empty() || hints.len() > MAX_HIERARCHICAL_L0_CLUSTERS {
        return Err(corrupt("hierarchical L0 filter hints length invalid"));
    }
    for hint in hints.iter().flatten() {
        if !is_valid_l0_filter_hint(hint) {
            return Err(corrupt("hierarchical L0 filter hint invalid"));
        }
    }
    let mut counter = BoundedCountingWriter {
        written: 0,
        limit: MAX_L0_FILTER_HINTS_UNCOMPRESSED_BYTES,
    };
    match serde_json::to_writer(&mut counter, hints) {
        Ok(()) => {}
        Err(err) if err.io_error_kind() == Some(std::io::ErrorKind::WriteZero) => {
            return Err(Error::Capacity(
                "hierarchical L0 filter hints exceed maximum uncompressed size".into(),
            ));
        }
        Err(err) => return Err(err.into()),
    }
    let exact_json_bytes = counter.written;
    let uncompressed_len = u32::try_from(exact_json_bytes).map_err(|_| {
        Error::Capacity("hierarchical L0 filter hints exceed maximum framing length".into())
    })?;
    let mut out = BoundedVecWriter {
        buf: Vec::with_capacity(
            L0_FILTER_HINTS_HEADER_BYTES.saturating_add(exact_json_bytes.min(64 * 1024)),
        ),
        limit: MAX_BATCH_BYTES,
    };
    out.buf.extend_from_slice(L0_FILTER_HINTS_MAGIC);
    out.buf.extend_from_slice(&uncompressed_len.to_le_bytes());

    let mut encoder = zstd::stream::write::Encoder::new(out, L0_FILTER_HINTS_ZSTD_LEVEL)
        .map_err(|_| corrupt("hierarchical L0 filter hints encoder init failed"))?;
    encoder
        .set_pledged_src_size(Some(exact_json_bytes as u64))
        .map_err(|_| corrupt("hierarchical L0 filter hints encoder size init failed"))?;
    encoder
        .window_log(L0_FILTER_HINTS_ZSTD_WINDOW_LOG)
        .map_err(|_| corrupt("hierarchical L0 filter hints encoder window init failed"))?;
    match serde_json::to_writer(&mut encoder, hints) {
        Ok(()) => {}
        Err(err) if err.io_error_kind() == Some(std::io::ErrorKind::WriteZero) => {
            return Err(Error::Capacity(
                "hierarchical L0 filter hints exceed 1 MiB object limit".into(),
            ));
        }
        Err(err) => return Err(err.into()),
    }
    let finished = match encoder.finish() {
        Ok(writer) => writer,
        Err(err) if err.kind() == std::io::ErrorKind::WriteZero => {
            return Err(Error::Capacity(
                "hierarchical L0 filter hints exceed 1 MiB object limit".into(),
            ));
        }
        Err(_) => return Err(corrupt("hierarchical L0 filter hints compression failed")),
    };
    Ok(Bytes::from(finished.buf))
}

pub(super) fn decode_l0_filter_hints(
    bytes: &[u8],
    expected_l0_count: usize,
) -> Result<Vec<Option<s3v_index::centroid_blocks::ClusterFilterHints>>> {
    if expected_l0_count == 0 || expected_l0_count > MAX_HIERARCHICAL_L0_CLUSTERS {
        return Err(corrupt(
            "hierarchical L0 filter hints expected count invalid",
        ));
    }
    if bytes.len() <= L0_FILTER_HINTS_HEADER_BYTES || bytes.len() > MAX_BATCH_BYTES {
        return Err(corrupt("hierarchical L0 filter hints payload size invalid"));
    }
    if !bytes.starts_with(L0_FILTER_HINTS_MAGIC) {
        return Err(corrupt("hierarchical L0 filter hints magic invalid"));
    }
    let len_bytes: [u8; 4] = bytes[L0_FILTER_HINTS_MAGIC.len()..L0_FILTER_HINTS_HEADER_BYTES]
        .try_into()
        .map_err(|_| corrupt("hierarchical L0 filter hints framing length invalid"))?;
    let uncompressed_len = u32::from_le_bytes(len_bytes) as usize;
    if uncompressed_len == 0 || uncompressed_len > MAX_L0_FILTER_HINTS_UNCOMPRESSED_BYTES {
        return Err(corrupt(
            "hierarchical L0 filter hints uncompressed length invalid",
        ));
    }
    let compressed = &bytes[L0_FILTER_HINTS_HEADER_BYTES..];
    let mut decoder = zstd::stream::read::Decoder::with_buffer(std::io::Cursor::new(compressed))
        .map_err(|_| corrupt("invalid hierarchical L0 filter hints zstd stream"))?;
    decoder
        .window_log_max(L0_FILTER_HINTS_ZSTD_WINDOW_LOG)
        .map_err(|_| corrupt("hierarchical L0 filter hints decoder window init failed"))?;
    let decoder = decoder.single_frame();
    let mut buf_reader = std::io::BufReader::with_capacity(
        L0_FILTER_HINTS_DECODE_READ_BUFFER_BYTES,
        BoundedHintsFrameReader {
            inner: decoder,
            expected_len: uncompressed_len,
            read_bytes: 0,
            checked_prefix: false,
        },
    );
    let mut de = serde_json::Deserializer::from_reader(&mut buf_reader);
    let parsed = serde::de::DeserializeSeed::deserialize(
        BoundedL0FilterHintsSeed {
            expected_len: expected_l0_count,
        },
        &mut de,
    )
    .map_err(|_| corrupt("invalid hierarchical L0 filter hints JSON encoding"))?;
    de.end()
        .map_err(|_| corrupt("trailing bytes in hierarchical L0 filter hints JSON"))?;
    drop(de);
    let mut tail = [0u8; 256];
    loop {
        let n = std::io::Read::read(&mut buf_reader, &mut tail)
            .map_err(|_| corrupt("corrupt hierarchical L0 filter hints zstd payload"))?;
        if n == 0 {
            break;
        }
        if !tail[..n].iter().all(u8::is_ascii_whitespace) {
            return Err(corrupt(
                "trailing bytes in hierarchical L0 filter hints zstd payload",
            ));
        }
    }
    let frame_reader = buf_reader.into_inner();
    if frame_reader.read_bytes != uncompressed_len {
        return Err(corrupt(
            "hierarchical L0 filter hints decompressed length mismatch",
        ));
    }
    let mut raw = frame_reader.inner.finish();
    let mut trailing = [0u8; 1];
    if std::io::Read::read(&mut raw, &mut trailing)
        .map_err(|_| corrupt("invalid trailing hierarchical L0 filter hints zstd bytes"))?
        != 0
    {
        return Err(corrupt(
            "trailing bytes after hierarchical L0 filter hints zstd frame",
        ));
    }
    Ok(parsed)
}

pub(super) async fn upload_l0_filter_hints(
    store: &dyn BlobStore,
    prefix: &str,
    hints: &[Option<s3v_index::centroid_blocks::ClusterFilterHints>],
) -> Result<ObjectRef> {
    let payload = encode_l0_filter_hints(hints)?;
    let key = format!("{prefix}/l0-filter-hints");
    let reference = store.put(&key, payload).await?;
    checked_reference(&reference, &key)?;
    Ok(reference)
}

pub(super) async fn load_l0_filter_hints(
    store: &dyn BlobStore,
    dir: &HierarchicalIvfDirectory,
) -> Result<Option<Vec<Option<s3v_index::centroid_blocks::ClusterFilterHints>>>> {
    let Some(hints_ref) = dir.l0_filter_hints.as_ref() else {
        return Ok(None);
    };
    let Some(hints_prefix) = hints_ref.key.strip_suffix("/l0-filter-hints") else {
        return Err(corrupt("hierarchical L0 filter hints key malformed"));
    };
    checked_reference(hints_ref, &format!("{hints_prefix}/l0-filter-hints"))?;
    let payload = store.get(hints_ref).await?;
    decode_l0_filter_hints(&payload, dir.l0_count).map(Some)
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
    /// Returns true when no L0 filter hints sidecar is present, or when the
    /// sidecar, every L0 center object, and every L1 partition share one prefix.
    pub(super) fn has_uniform_sidecar_prefix(&self) -> bool {
        let Some(hints_ref) = &self.l0_filter_hints else {
            return true;
        };
        let Some(hints_prefix) = hints_ref.key.strip_suffix("/l0-filter-hints") else {
            return false;
        };
        !self.l0_centers.is_empty()
            && !self.l1_partitions.is_empty()
            && self
                .l0_centers
                .iter()
                .all(|r| r.key.rsplit_once("/l0-centers/").map(|(p, _)| p) == Some(hints_prefix))
            && self
                .l1_partitions
                .iter()
                .all(|r| partition_prefix(r).ok() == Some(hints_prefix))
    }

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
        let mut all_parts_match_l0_prefix = true;
        for (l0, reference) in self.l1_partitions.iter().enumerate() {
            let part_prefix = partition_prefix(reference)?;
            if !part_prefix.starts_with(&expected_tenant_prefix)
                || crate::storage::deletion_path(id, reference).is_err()
                || (part_prefix != prefix && !allow_reused_dir_prefix)
            {
                return Err(corrupt("hierarchical IVF directory prefix mismatch"));
            }
            if part_prefix != l0_prefix {
                all_parts_match_l0_prefix = false;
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
        if let Some(hints_ref) = &self.l0_filter_hints {
            let Some(hints_prefix) = hints_ref.key.strip_suffix("/l0-filter-hints") else {
                return Err(corrupt("hierarchical L0 filter hints key malformed"));
            };
            // Only accept a reused sidecar prefix when the entire directory
            // (all L0 centers and every L1 partition) shares that exact prefix.
            let whole_dir_reused =
                allow_reused_dir_prefix && l0_prefix == hints_prefix && all_parts_match_l0_prefix;
            if !hints_prefix.starts_with(&expected_tenant_prefix)
                || crate::storage::deletion_path(id, hints_ref).is_err()
                || (hints_prefix != prefix && !whole_dir_reused)
            {
                return Err(corrupt("hierarchical IVF directory prefix mismatch"));
            }
            checked_reference(hints_ref, &format!("{hints_prefix}/l0-filter-hints"))?;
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
    if let Some(hints_ref) = &dir.l0_filter_hints {
        push_unique_reference(&mut out, &mut seen_keys, hints_ref.clone())?;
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
    let mut l0_filter_hints_vec: Vec<Option<s3v_index::centroid_blocks::ClusterFilterHints>> =
        if config.write_l0_filter_hints {
            Vec::with_capacity(raw_l0_count)
        } else {
            Vec::new()
        };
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
        let (dir_ref, l0_hint) = encode_and_upload_l1_partition(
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
            config.write_l0_filter_hints,
        )
        .await?;
        let part_leaf_pages = u32::try_from(total_leaf_pages - before_leaf_pages)
            .map_err(|_| Error::Capacity("hierarchical L1 partition leaf count overflow".into()))?;
        l1_partition_refs.push(dir_ref);
        l1_partition_leaf_counts.push(part_leaf_pages);
        if config.write_l0_filter_hints {
            l0_filter_hints_vec.push(l0_hint);
        }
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
    let l0_filter_hints = if config.write_l0_filter_hints {
        Some(upload_l0_filter_hints(store, prefix, &l0_filter_hints_vec).await?)
    } else {
        None
    };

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
        l0_filter_hints,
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
    compute_l0_hints: bool,
) -> Result<(
    ObjectRef,
    Option<s3v_index::centroid_blocks::ClusterFilterHints>,
)> {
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

    let l0_filter_hint = if compute_l0_hints {
        s3v_index::centroid_blocks::ClusterFilterHints::merge_from_clusters(&clusters)
    } else {
        None
    };
    let dir_bytes = finalize_l1_partition_dir(packed_l0, l1_centers, clusters, posting_filters)?;
    let dir_key = format!("{prefix}/l1-dir/{packed_l0}");
    let dir_ref = store.put(&dir_key, dir_bytes).await?;
    checked_reference(&dir_ref, &dir_key)?;
    Ok((dir_ref, l0_filter_hint))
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

pub(super) enum IncrementalL1Outcome {
    Applied(Box<(HierarchicalIvfDirectory, Vec<Vec<f64>>)>),
    Fallback(super::vector_only::IncrementalFallbackReason),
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
) -> Result<IncrementalL1Outcome> {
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
) -> Result<IncrementalL1Outcome> {
    if !base_dir.local_rerank
        || base_dir.l0_count <= 1
        || base_through == 0
        || (old_vectors.is_empty() && new_docs.is_empty())
    {
        return Ok(IncrementalL1Outcome::Fallback(
            super::vector_only::IncrementalFallbackReason::BaseIneligible,
        ));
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
        return Ok(IncrementalL1Outcome::Fallback(
            super::vector_only::IncrementalFallbackReason::TooManyAffectedL0s,
        ));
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

    let mut base_l0_hints = if base_dir.l0_filter_hints.is_some() {
        Some(
            load_l0_filter_hints(store, base_dir)
                .await?
                .ok_or_else(|| corrupt("missing base hierarchical L0 filter hints"))?,
        )
    } else {
        None
    };

    let mut new_l1_partitions = Vec::with_capacity(base_dir.l0_count);
    let mut new_watermarks = Vec::with_capacity(base_dir.l0_count);
    let mut new_leaf_counts = Vec::with_capacity(base_dir.l0_count);
    let mut new_l0_hints: Option<Vec<Option<s3v_index::centroid_blocks::ClusterFilterHints>>> =
        base_l0_hints
            .as_ref()
            .map(|_| Vec::with_capacity(base_dir.l0_count));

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
            if let (Some(base_hints), Some(out_hints)) =
                (base_l0_hints.as_mut(), new_l0_hints.as_mut())
            {
                out_hints.push(base_hints[l0].take());
            }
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
                return Ok(IncrementalL1Outcome::Fallback(
                    super::vector_only::IncrementalFallbackReason::MissingRemovedKey,
                ));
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
            return Ok(IncrementalL1Outcome::Fallback(
                super::vector_only::IncrementalFallbackReason::PartitionEmptied,
            ));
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
        // Regenerate hints only when the base directory already carries a sidecar
        // (preserving existing sidecar compatibility on incremental updates).
        let compute_l0_hints = new_l0_hints.is_some();
        let (new_dir_ref, l0_hint) = encode_and_upload_l1_partition(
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
            compute_l0_hints,
        )
        .await?;
        let part_leaf_pages = u32::try_from(total_leaf_pages - before_leaf_pages)
            .map_err(|_| Error::Capacity("hierarchical L1 partition leaf count overflow".into()))?;
        new_l1_partitions.push(new_dir_ref);
        new_watermarks.push(cursor);
        new_leaf_counts.push(part_leaf_pages);
        if let Some(out_hints) = new_l0_hints.as_mut() {
            out_hints.push(l0_hint);
        }
    }

    let l0_filter_hints = if let Some(out_hints) = new_l0_hints {
        Some(upload_l0_filter_hints(store, prefix, &out_hints).await?)
    } else {
        None
    };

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
        l0_filter_hints,
    };
    new_dir.validate(id, schema, cursor, prefix, true)?;
    Ok(IncrementalL1Outcome::Applied(Box::new((
        new_dir, l0_centers,
    ))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Metric;
    use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
    use std::collections::BTreeMap;

    fn make_hint(row_count: u64, min_cluster: i64, max_cluster: i64) -> ClusterFilterHints {
        let mut fields = BTreeMap::new();
        fields.insert(
            "cluster".to_owned(),
            ClusterFieldHint {
                present_count: row_count,
                numeric_count: row_count,
                min_number: Some(serde_json::Number::from(min_cluster)),
                max_number: Some(serde_json::Number::from(max_cluster)),
            },
        );
        ClusterFilterHints {
            row_count,
            fields,
            fields_truncated: false,
        }
    }

    fn framed_zstd(magic: &[u8; 5], claimed_len: u32, raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(magic.len() + 4 + raw.len());
        out.extend_from_slice(magic);
        out.extend_from_slice(&claimed_len.to_le_bytes());
        let mut encoder = zstd::stream::write::Encoder::new(out, 3).unwrap();
        encoder
            .set_pledged_src_size(Some(raw.len() as u64))
            .unwrap();
        encoder.window_log(L0_FILTER_HINTS_ZSTD_WINDOW_LOG).unwrap();
        std::io::Write::write_all(&mut encoder, raw).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn l0_filter_hints_sidecar_roundtrip_and_rejects_malformed() {
        let valid_truncated = ClusterFilterHints {
            row_count: 3,
            fields: BTreeMap::new(),
            fields_truncated: true,
        };
        let hints = vec![
            Some(make_hint(10, 0, 0)),
            None,
            Some(valid_truncated.clone()),
            Some(make_hint(5, 3, 4)),
        ];
        let encoded = encode_l0_filter_hints(&hints).expect("encode valid sidecar");
        assert!(encoded.starts_with(L0_FILTER_HINTS_MAGIC));
        let decoded = decode_l0_filter_hints(&encoded, hints.len()).expect("decode valid sidecar");
        assert_eq!(decoded, hints);

        // Encoding invalid hint fails closed.
        let invalid_hint = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "cluster".to_owned(),
                ClusterFieldHint {
                    present_count: 2,
                    numeric_count: 2,
                    min_number: Some(serde_json::Number::from(1i64)),
                    max_number: Some(serde_json::Number::from(2i64)),
                },
            )]),
            fields_truncated: false,
        };
        assert!(encode_l0_filter_hints(&[Some(invalid_hint.clone())]).is_err());

        // Zero-row hints are invalid for active L0 partitions on both encode and decode.
        let zero_row_hint = ClusterFilterHints {
            row_count: 0,
            fields: BTreeMap::new(),
            fields_truncated: false,
        };
        assert!(encode_l0_filter_hints(&[Some(zero_row_hint.clone())]).is_err());

        let valid_json = serde_json::to_vec(&hints).unwrap();
        let bad_magic = framed_zstd(b"S3GD\x01", valid_json.len() as u32, &valid_json);
        let zero_len = framed_zstd(L0_FILTER_HINTS_MAGIC, 0, &valid_json);
        let oversized_len = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            (MAX_L0_FILTER_HINTS_UNCOMPRESSED_BYTES + 1) as u32,
            &valid_json,
        );
        let wrong_claimed_len = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            valid_json.len() as u32 + 1,
            &valid_json,
        );
        let trailing_json = {
            let mut raw = valid_json.clone();
            raw.extend_from_slice(b" null");
            framed_zstd(L0_FILTER_HINTS_MAGIC, raw.len() as u32, &raw)
        };
        let invalid_json = serde_json::to_vec(&vec![Some(invalid_hint)]).unwrap();
        let invalid_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            invalid_json.len() as u32,
            &invalid_json,
        );
        let zero_row_json = serde_json::to_vec(&vec![Some(zero_row_hint)]).unwrap();
        let zero_row_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            zero_row_json.len() as u32,
            &zero_row_json,
        );
        let mut trailing_compressed_byte = encoded.to_vec();
        trailing_compressed_byte.push(0x00);
        let mut concatenated_frames = encoded.to_vec();
        concatenated_frames.extend_from_slice(&encoded[L0_FILTER_HINTS_HEADER_BYTES..]);
        let excess_nulls_json = {
            let mut buf = Vec::with_capacity(500_002);
            buf.push(b'[');
            for i in 0..100_000usize {
                if i > 0 {
                    buf.push(b',');
                }
                buf.extend_from_slice(b"null");
            }
            buf.push(b']');
            buf
        };
        let excess_nulls_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            excess_nulls_json.len() as u32,
            &excess_nulls_json,
        );
        let one_extra_null_json = b"[null,null,null,null,null]";
        let one_extra_null_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            one_extra_null_json.len() as u32,
            one_extra_null_json,
        );
        let mut corrupt_zstd = Vec::from(&L0_FILTER_HINTS_MAGIC[..]);
        corrupt_zstd.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        corrupt_zstd.extend_from_slice(&[0xff, 0x00, 0xaa, 0x55, 0xde, 0xad]);

        let cases: &[(&str, &[u8], usize)] = &[
            ("empty payload", &[], 4),
            ("raw json without magic", &valid_json, 4),
            ("wrong magic", &bad_magic, 4),
            ("truncated header", b"S3LH\x01\x01\x02\x03\x04", 4),
            ("zero uncompressed len", &zero_len, 4),
            ("oversized uncompressed len", &oversized_len, 4),
            ("claimed length mismatch", &wrong_claimed_len, 4),
            ("trailing json", &trailing_json, 4),
            ("trailing compressed byte", &trailing_compressed_byte, 4),
            ("concatenated zstd frames", &concatenated_frames, 4),
            ("corrupt zstd stream", &corrupt_zstd, 4),
            ("wrong l0_count", &encoded, 3),
            ("too few entries", &encoded, 5),
            ("one excess null", &one_extra_null_payload, 4),
            ("compressed excess nulls (4)", &excess_nulls_payload, 4),
            (
                "compressed excess nulls (max)",
                &excess_nulls_payload,
                MAX_HIERARCHICAL_L0_CLUSTERS,
            ),
            ("invalid hint fields", &invalid_payload, 1),
            ("zero-row hint entry", &zero_row_payload, 1),
        ];
        for (name, bytes, expected_len) in cases {
            assert!(
                decode_l0_filter_hints(bytes, *expected_len).is_err(),
                "expected decode_l0_filter_hints to fail closed for case '{name}'"
            );
        }

        // Exact-count decoding with all-null entries succeeds.
        let exact_nulls_json = b"[null,null,null,null]";
        let exact_nulls_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            exact_nulls_json.len() as u32,
            exact_nulls_json,
        );
        assert_eq!(
            decode_l0_filter_hints(&exact_nulls_payload, 4).expect("decode exact nulls"),
            vec![None, None, None, None]
        );

        // Nested `fields` map limits are enforced while decoding (before allocating excess entries).
        let max_fields = s3v_index::centroid_blocks::MAX_FILTER_HINT_FIELDS;
        let build_fields_json = |count: usize, value_json: &str| -> Vec<u8> {
            let mut buf = Vec::with_capacity(count * 32 + 64);
            buf.extend_from_slice(br#"[{"row_count":1,"fields":{"#);
            for i in 0..count {
                if i > 0 {
                    buf.push(b',');
                }
                buf.extend_from_slice(format!("\"f{i}\":{value_json}").as_bytes());
            }
            buf.extend_from_slice(br#"}}]"#);
            buf
        };
        // Oversized compressible map: 65th+ entries carry invalid values to verify
        // rejection occurs on the 65th key before decoding its value.
        let oversized_map_json = {
            let mut buf = Vec::with_capacity(4096);
            buf.extend_from_slice(br#"[{"row_count":1,"fields":{"#);
            for i in 0..max_fields {
                if i > 0 {
                    buf.push(b',');
                }
                buf.extend_from_slice(format!(r#""f{i}":{{"present_count":1}}"#).as_bytes());
            }
            for i in max_fields..4096usize {
                buf.extend_from_slice(format!(r#","f{i}":"not-an-object""#).as_bytes());
            }
            buf.extend_from_slice(br#"}}]"#);
            buf
        };
        let oversized_map_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            oversized_map_json.len() as u32,
            &oversized_map_json,
        );
        assert!(decode_l0_filter_hints(&oversized_map_payload, 1).is_err());
        let mut oversized_de = serde_json::Deserializer::from_slice(&oversized_map_json);
        let oversized_err = serde::de::DeserializeSeed::deserialize(
            BoundedL0FilterHintsSeed { expected_len: 1 },
            &mut oversized_de,
        )
        .unwrap_err()
        .to_string();
        assert!(
            oversized_err.contains("exceed maximum field count"),
            "65th field must be rejected before decoding its value, got: {oversized_err}"
        );

        let one_over_json = build_fields_json(max_fields + 1, r#"{"present_count":1}"#);
        let one_over_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            one_over_json.len() as u32,
            &one_over_json,
        );
        assert!(decode_l0_filter_hints(&one_over_payload, 1).is_err());
        let mut one_over_de = serde_json::Deserializer::from_slice(&one_over_json);
        assert!(
            serde::de::DeserializeSeed::deserialize(
                BoundedL0FilterHintsSeed { expected_len: 1 },
                &mut one_over_de
            )
            .unwrap_err()
            .to_string()
            .contains("exceed maximum field count"),
            "expected MAX_FILTER_HINT_FIELDS + 1 to fail"
        );

        let dup_key_json =
            br#"[{"row_count":1,"fields":{"a":{"present_count":1},"a":{"present_count":1}}}]"#;
        let dup_key_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            dup_key_json.len() as u32,
            dup_key_json,
        );
        assert!(decode_l0_filter_hints(&dup_key_payload, 1).is_err());
        let mut dup_de = serde_json::Deserializer::from_slice(dup_key_json);
        assert!(
            serde::de::DeserializeSeed::deserialize(
                BoundedL0FilterHintsSeed { expected_len: 1 },
                &mut dup_de
            )
            .unwrap_err()
            .to_string()
            .contains("duplicate field"),
            "duplicate field key must be rejected"
        );

        let exact_fields_json = build_fields_json(max_fields, r#"{"present_count":1}"#);
        let exact_fields_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            exact_fields_json.len() as u32,
            &exact_fields_json,
        );
        let exact_decoded =
            decode_l0_filter_hints(&exact_fields_payload, 1).expect("exact field limit succeeds");
        assert_eq!(exact_decoded.len(), 1);
        assert_eq!(exact_decoded[0].as_ref().unwrap().fields.len(), max_fields);
    }

    #[test]
    fn hierarchical_ivf_config_defaults_and_legacy_json_compat() {
        assert!(!HierarchicalBuildConfig::default().write_l0_filter_hints);
        assert!(
            HierarchicalBuildConfig::default()
                .with_write_l0_filter_hints(true)
                .write_l0_filter_hints
        );
        assert!(!super::super::bulk_loader::BulkLoadConfig::default().write_l0_filter_hints);
        assert!(
            super::super::bulk_loader::BulkLoadConfig::default()
                .with_write_l0_filter_hints(true)
                .write_l0_filter_hints
        );

        let dir = HierarchicalIvfDirectory {
            recipe: RECIPE_COMPACT_INT8,
            training: HierarchicalTrainingOptions::default(),
            l0_centers: Vec::new(),
            l0_count: 1,
            l1_partitions: Vec::new(),
            center_f32: true,
            compact_encoding: Some(CompactEncoding::Int8),
            local_rerank: true,
            columnar_rerank: None,
            l1_partition_watermarks: Vec::new(),
            l1_partition_leaf_counts: Vec::new(),
            l0_filter_hints: None,
        };
        let serialized = serde_json::to_value(&dir).unwrap();
        assert!(
            serialized.get("l0_filter_hints").is_none(),
            "None l0_filter_hints must be omitted for rolling-upgrade compatibility"
        );
        let legacy: HierarchicalIvfDirectory = serde_json::from_value(serialized).unwrap();
        assert!(legacy.l0_filter_hints.is_none());
    }

    struct TrackingBlobStore {
        inner: crate::storage::ObjectStoreBlob,
        gets: std::sync::Mutex<Vec<String>>,
    }

    impl TrackingBlobStore {
        fn new() -> Self {
            Self {
                inner: crate::storage::ObjectStoreBlob::new(Arc::new(
                    object_store::memory::InMemory::new(),
                )),
                gets: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn take_gets(&self) -> Vec<String> {
            std::mem::take(&mut *self.gets.lock().unwrap())
        }
    }

    #[async_trait::async_trait]
    impl BlobStore for TrackingBlobStore {
        async fn put(&self, key: &str, body: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, body).await
        }
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.gets.lock().unwrap().push(reference.key.clone());
            self.inner.get(reference).await
        }
        async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
            self.inner.delete(id, reference).await
        }
    }

    #[tokio::test]
    async fn build_collect_refs_and_incremental_update_l0_filter_hints() {
        let store = TrackingBlobStore::new();
        let id = IndexId {
            tenant: "tenant-lh".into(),
            index: "idx-lh".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 4,
            metric: Metric::Euclidean,
        };
        let options = HierarchicalTrainingOptions {
            l0_clusters: 4,
            l1_per_l0: 2,
            target_posting_bytes: 256,
            samples_per_centroid: 8,
            max_distance_coordinates: 1_000_000,
            seed: 42,
            colocated_max_bytes: None,
        };
        let anchors = [
            [10.0_f32, 0.0, 0.0, 0.0],
            [-10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [0.0, -10.0, 0.0, 0.0],
        ];
        let mut records = std::collections::BTreeMap::new();
        let mut seq = 1u64;
        for (g, anchor) in anchors.iter().enumerate() {
            for i in 0..16usize {
                let key = format!("doc-g{g}-{i:02}");
                let vector = vec![
                    anchor[0] + (i as f32) * 0.01,
                    anchor[1] + ((i % 4) as f32) * 0.01,
                    anchor[2],
                    anchor[3],
                ];
                let metadata =
                    BTreeMap::from([("cluster".to_owned(), serde_json::json!(g as i64))]);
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
                seq += 1;
            }
        }
        let cursor = seq - 1;
        let base_prefix = crate::checkpoint::new_prefix(&id);
        let legacy_prefix = crate::checkpoint::new_prefix(&id);
        let legacy_inc_prefix = crate::checkpoint::new_prefix(&id);
        let inc_prefix = crate::checkpoint::new_prefix(&id);
        let bad_inc_prefix = crate::checkpoint::new_prefix(&id);
        let packed_pages = packed_vectors::encode_pages_with_limit(
            &id,
            &schema,
            cursor,
            records.values(),
            MAX_BATCH_BYTES,
        )
        .unwrap();
        let mut records_pages = Vec::new();
        let mut record_page_ranges = Vec::new();
        for (ord, (bytes, range)) in packed_pages.into_iter().enumerate() {
            let pkey = format!("{base_prefix}/packed-records/{ord}");
            let r = store.put(&pkey, bytes).await.unwrap();
            records_pages.push(r);
            record_page_ranges.push(range);
        }
        let base_ckpt = Checkpoint {
            format_version: crate::model::FORMAT_VERSION,
            index: id.clone(),
            schema: schema.clone(),
            indexed_through: cursor,
            records_pages,
            record_page_ranges: Some(record_page_ranges),
            page_watermarks: None,
            text_files: Vec::new(),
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
        let cpu = Arc::new(Semaphore::new(2));

        // Build legacy base without sidecar.
        let (legacy_dir, _) = build_hierarchical_ivf(
            &store,
            &id,
            &schema,
            cursor,
            &legacy_prefix,
            &base_ckpt,
            cpu.clone(),
            Some(CompactEncoding::Int8),
            true,
            HierarchicalBuildConfig {
                options,
                spill_dir: None,
                max_l1_delta_segments: 0,
                columnar_rerank: None,
                write_l0_filter_hints: false,
                allow_text_delta_segments: false,
            },
        )
        .await
        .unwrap()
        .expect("legacy build");
        assert!(legacy_dir.l0_filter_hints.is_none());

        // Incremental update on legacy base keeps l0_filter_hints = None.
        let target_key = "doc-g0-00".to_owned();
        let target_vec = records[&target_key].document.vector.clone();
        let new_doc = VersionedDocument {
            sequence: cursor + 1,
            document: Document {
                key: target_key.clone(),
                vector: target_vec.clone(),
                metadata: BTreeMap::from([("cluster".to_owned(), serde_json::json!(99i64))]),
                text: None,
            },
        };
        let IncrementalL1Outcome::Applied(legacy_inc_boxed) =
            apply_incremental_l1_updates_with_page_limit(
                &store,
                &id,
                &schema,
                cursor + 1,
                cursor,
                &legacy_inc_prefix,
                &legacy_dir,
                cpu.clone(),
                std::collections::BTreeMap::from([(target_key.clone(), target_vec.clone())]),
                std::collections::BTreeMap::from([(target_key.clone(), new_doc.clone())]),
                MAX_HIERARCHICAL_TOTAL_PAGES,
            )
            .await
            .unwrap()
        else {
            panic!("legacy incremental build");
        };
        let (legacy_inc_dir, _) = *legacy_inc_boxed;
        assert!(legacy_inc_dir.l0_filter_hints.is_none());

        // Build checkpoint with write_l0_filter_hints = true.
        let (dir_with_hints, l0_centers) = build_hierarchical_ivf(
            &store,
            &id,
            &schema,
            cursor,
            &base_prefix,
            &base_ckpt,
            cpu.clone(),
            Some(CompactEncoding::Int8),
            true,
            HierarchicalBuildConfig {
                options,
                spill_dir: None,
                max_l1_delta_segments: 0,
                columnar_rerank: None,
                write_l0_filter_hints: false,
                allow_text_delta_segments: false,
            }
            .with_write_l0_filter_hints(true),
        )
        .await
        .unwrap()
        .expect("hints build");
        let base_hints_ref = dir_with_hints
            .l0_filter_hints
            .clone()
            .expect("l0_filter_hints sidecar uploaded");
        let refs = collect_all_references(&store, &base_prefix, &schema, &dir_with_hints)
            .await
            .unwrap();
        assert!(
            refs.contains(&base_hints_ref),
            "collect_all_references must include l0_filter_hints for GC retention"
        );
        let base_hints = load_l0_filter_hints(&store, &dir_with_hints)
            .await
            .unwrap()
            .expect("loaded base hints");
        assert_eq!(base_hints.len(), dir_with_hints.l0_count);
        assert!(base_hints.iter().all(Option::is_some));

        let touched_l0 = s3v_index::rank_centers(schema.metric, &l0_centers, &target_vec, 1)[0];
        let _ = store.take_gets();
        let IncrementalL1Outcome::Applied(inc_boxed) =
            apply_incremental_l1_updates_with_page_limit(
                &store,
                &id,
                &schema,
                cursor + 1,
                cursor,
                &inc_prefix,
                &dir_with_hints,
                cpu.clone(),
                std::collections::BTreeMap::from([(target_key.clone(), target_vec.clone())]),
                std::collections::BTreeMap::from([(target_key.clone(), new_doc.clone())]),
                MAX_HIERARCHICAL_TOTAL_PAGES,
            )
            .await
            .unwrap()
        else {
            panic!("incremental build with hints");
        };
        let (inc_dir, _) = *inc_boxed;
        let gets = store.take_gets();
        let inc_hints_ref = inc_dir
            .l0_filter_hints
            .clone()
            .expect("incremental l0_filter_hints sidecar");
        assert_ne!(inc_hints_ref, base_hints_ref);
        let inc_hints = load_l0_filter_hints(&store, &inc_dir)
            .await
            .unwrap()
            .expect("loaded incremental hints");
        assert_eq!(inc_hints.len(), dir_with_hints.l0_count);
        for l0 in 0..dir_with_hints.l0_count {
            if l0 == touched_l0 {
                assert_ne!(
                    inc_hints[l0], base_hints[l0],
                    "dirty L0 {l0} hint must reflect updated metadata"
                );
                let max_cluster = inc_hints[l0].as_ref().unwrap().fields["cluster"]
                    .max_number
                    .as_ref()
                    .unwrap()
                    .as_i64()
                    .unwrap();
                assert_eq!(max_cluster, 99);
            } else {
                assert_eq!(
                    inc_hints[l0], base_hints[l0],
                    "untouched L0 {l0} hint must be preserved verbatim"
                );
                let marker = format!("/l1-dir/{l0}");
                assert!(
                    gets.iter().all(|k| !k.contains(&marker)),
                    "untouched L0 {l0} must incur 0 l1-dir GETs"
                );
            }
        }

        // Zero-row sidecar entry substituted for a populated L1 partition fails closed.
        let mut zero_row_entries = base_hints.clone();
        zero_row_entries[touched_l0] = Some(ClusterFilterHints {
            row_count: 0,
            fields: BTreeMap::new(),
            fields_truncated: false,
        });
        let zero_row_json = serde_json::to_vec(&zero_row_entries).unwrap();
        let zero_row_payload = framed_zstd(
            L0_FILTER_HINTS_MAGIC,
            zero_row_json.len() as u32,
            &zero_row_json,
        );
        let zero_row_key = format!("{}/l0-filter-hints", crate::checkpoint::new_prefix(&id));
        let zero_row_ref = store
            .put(&zero_row_key, Bytes::from(zero_row_payload))
            .await
            .unwrap();
        let mut zero_row_dir = dir_with_hints.clone();
        zero_row_dir.l0_filter_hints = Some(zero_row_ref);
        let populated_part = load_l1_partition(&store, &schema, &zero_row_dir, touched_l0)
            .await
            .unwrap();
        assert!(!populated_part.clusters.is_empty());
        assert!(
            load_l0_filter_hints(&store, &zero_row_dir).await.is_err(),
            "zero-row sidecar entry must fail closed for populated L1 partition"
        );

        // Stale prior-prefix sidecar substitution on incremental directory is rejected,
        // while whole-directory reuse (all L0 centers, L1 partitions, and sidecar sharing one prefix) is accepted.
        let mut stale_inc_dir = inc_dir.clone();
        stale_inc_dir.l0_filter_hints = Some(base_hints_ref.clone());
        assert!(
            stale_inc_dir
                .validate(&id, &schema, cursor + 1, &inc_prefix, true)
                .is_err(),
            "incremental directory must reject stale prior-prefix l0_filter_hints"
        );

        let delta_prefix = crate::checkpoint::new_prefix(&id);
        assert!(
            dir_with_hints
                .validate(&id, &schema, cursor + 1, &delta_prefix, true)
                .is_ok(),
            "whole-directory reuse must allow matching prior-prefix l0_filter_hints"
        );
        assert!(
            dir_with_hints
                .validate(&id, &schema, cursor + 1, &delta_prefix, false)
                .is_err(),
            "non-reused directory validation must reject prior-prefix l0_filter_hints"
        );
        let mut mismatched_reuse_dir = dir_with_hints.clone();
        mismatched_reuse_dir.l0_filter_hints = Some(inc_hints_ref.clone());
        assert!(
            mismatched_reuse_dir
                .validate(&id, &schema, cursor + 1, &delta_prefix, true)
                .is_err(),
            "reused directory must reject sidecar from a different prefix than L0/L1"
        );

        let dummy_record_dir = vec![super::super::tree_manifest::RecordDirChunkRef {
            object: base_ckpt.records_pages[0].clone(),
            page_count: 1,
            first_key: "a".to_owned(),
            last_key: "z".to_owned(),
            plaintext_bytes: 1,
        }];
        let mut inc_manifest = base_ckpt.clone();
        inc_manifest.format_version = super::super::tree_manifest::TREE_MANIFEST_VERSION;
        inc_manifest.indexed_through = cursor + 1;
        inc_manifest.records_pages.clear();
        inc_manifest.record_page_ranges = None;
        inc_manifest.record_directory = Some(dummy_record_dir);
        inc_manifest.hierarchical_ivf = Some(stale_inc_dir);
        inc_manifest.delta_segments = None;
        assert!(
            super::super::tree_manifest::validate_root_shape(
                &inc_manifest,
                &id,
                &schema,
                cursor + 1,
                &inc_prefix,
            )
            .unwrap_err()
            .to_string()
            .contains("prefix mismatch"),
            "incremental tree manifest must reject stale prior-prefix sidecar"
        );
        // Even if every L1 partition and L0 center share base_prefix, an incremental
        // rewrite (delta_segments = None) still requires sidecar at current prefix.
        let mut stale_whole_inc_dir = dir_with_hints.clone();
        stale_whole_inc_dir.l1_partition_watermarks = vec![cursor; dir_with_hints.l0_count];
        let mut stale_whole_inc_manifest = inc_manifest.clone();
        stale_whole_inc_manifest.hierarchical_ivf = Some(stale_whole_inc_dir);
        assert!(
            super::super::tree_manifest::validate_root_shape(
                &stale_whole_inc_manifest,
                &id,
                &schema,
                cursor + 1,
                &inc_prefix,
            )
            .unwrap_err()
            .to_string()
            .contains("prefix mismatch"),
            "incremental tree manifest without delta_segments must require sidecar at current prefix"
        );

        // Corrupt sidecar fails closed on incremental update.
        let mut corrupt_dir = dir_with_hints.clone();
        let bad_hints_key = format!("{}/l0-filter-hints", crate::checkpoint::new_prefix(&id));
        let bad_ref = store
            .put(&bad_hints_key, Bytes::from_static(b"not-s3lh-payload"))
            .await
            .unwrap();
        corrupt_dir.l0_filter_hints = Some(bad_ref);
        assert!(
            apply_incremental_l1_updates_with_page_limit(
                &store,
                &id,
                &schema,
                cursor + 1,
                cursor,
                &bad_inc_prefix,
                &corrupt_dir,
                cpu,
                std::collections::BTreeMap::from([(target_key.clone(), target_vec)]),
                std::collections::BTreeMap::from([(target_key, new_doc)]),
                MAX_HIERARCHICAL_TOTAL_PAGES,
            )
            .await
            .is_err(),
            "corrupt base l0_filter_hints must fail closed"
        );
    }
}
