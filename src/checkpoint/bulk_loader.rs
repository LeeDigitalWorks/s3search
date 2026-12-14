//! Streaming bounded-RAM Format-16 + Hierarchical IVF + RaBitQ/Int8 bulk shard loader.
//!
//! Streams input records (`synthetic`, `fvecs:/path`, `jsonl:/path`) filtered by
//! `s3v_format::sharding::shard_for_key`, maintains a memory-bounded reservoir
//! sample for 2-level IVF centroid training, external-merge-sorts records per shard
//! via encrypted local spill files (`SpillDirGuard`), streams packed 1 MiB canonical
//! pages (`packed-records/{ordinal}`) and partitioned L0/L1 IVF postings (`l1-postings`,
//! `l1-rerank`, `l1-centers`, `l1-dir`, `l0-centers`, `record-dir`, `manifest`),
//! and atomically seeds each empty shard at generation 1 via `claim_writer` +
//! `metadata.seed_bulk_manifest`.

use super::{
    BuildPageBudget, Checkpoint, CompactEncoding, MAX_BATCH_BYTES, centroid_blocks,
    checked_reference, compact_candidates, corrupt, encode_manifest_within_limit, hierarchical_ivf,
    new_prefix, packed_vectors,
    spill_builder::{
        PartitionSpillWriter, SPILL_FLUSH_TARGET_BYTES, SpillDirGuard, decode_spill_frame,
        encode_spill_entry, new_ephemeral_cipher, read_next_encrypted_frame, write_encrypted_frame,
    },
    tree_manifest::{self, TREE_MANIFEST_VERSION},
    validate_checkpoint,
};
use crate::{
    Error, Result,
    catalog::IndexRecord,
    metadata::{Metadata, SeedBulkManifestRequest},
    metrics::Metrics,
    model::{
        Document, FORMAT_VERSION, IndexId, IndexSchema, ManifestRef, Metric, ObjectRef,
        VersionedDocument,
    },
    query,
    storage::BlobStore,
};
use aes_gcm::Aes256Gcm;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream::FuturesUnordered};
use s3v_format::{
    checkpoint::{PageFilter, RecordPageRange, encode_packed_record_frame, packed_page_prefix},
    layout::{
        MAX_HIERARCHICAL_L0_CLUSTERS, MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER,
        MAX_HIERARCHICAL_L1_PER_L0, MAX_HIERARCHICAL_TOTAL_PAGES, MAX_TREE_PACKED_RECORD_PAGES,
    },
    sharding::{MAX_LOGICAL_SHARDS, ShardRouting, shard_for_key, shard_for_key_bytes},
};
use s3v_index::{HierarchicalCentroids, HierarchicalTrainingOptions, rank_centers};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
    fs::File,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::Semaphore;
use zeroize::{Zeroize, Zeroizing};

pub const DEFAULT_BULK_RESERVOIR_CAP: usize = 65_536;
pub const DEFAULT_BULK_SORT_RUN_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_BULK_BATCH_SIZE: usize = 256;
pub const DEFAULT_BULK_PAGE_BUDGET_BYTES: u64 = 64 * 1024 * 1024;
pub const DEFAULT_BULK_WRITER_OWNER: &str = "s3search-bulk-loader";

const MAX_RESERVOIR_AND_TRAIN_BYTES: usize = 64 * 1024 * 1024;
const MAX_CENTROID_TABLE_BYTES: usize = 64 * 1024 * 1024;
const MERGE_FAN_IN: usize = 64;
const PAGE_UPLOAD_WIDTH: usize = 4;
const L1_UPLOAD_WIDTH: usize = 4;
const MAX_JSONL_LINE_BYTES: usize = 2 * MAX_BATCH_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BulkEncoding {
    #[serde(rename = "rabitq")]
    RaBitQ,
    #[serde(rename = "exrabitq2")]
    ExRaBitQ2,
    #[serde(rename = "exrabitq4")]
    ExRaBitQ4,
    Int8,
    F32,
}

impl BulkEncoding {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rabitq" => Ok(Self::RaBitQ),
            "exrabitq2" => Ok(Self::ExRaBitQ2),
            "exrabitq4" => Ok(Self::ExRaBitQ4),
            "int8" => Ok(Self::Int8),
            "f32" | "none" | "float32" => Ok(Self::F32),
            other => Err(Error::Invalid(format!(
                "unsupported bulk encoding '{other}'; expected rabitq, exrabitq2, exrabitq4, int8, or f32"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RaBitQ => "rabitq",
            Self::ExRaBitQ2 => "exrabitq2",
            Self::ExRaBitQ4 => "exrabitq4",
            Self::Int8 => "int8",
            Self::F32 => "f32",
        }
    }

    pub(crate) fn compact_encoding(self) -> Option<CompactEncoding> {
        match self {
            Self::RaBitQ => Some(CompactEncoding::RaBitQ),
            Self::ExRaBitQ2 => Some(CompactEncoding::ExRaBitQ2),
            Self::ExRaBitQ4 => Some(CompactEncoding::ExRaBitQ4),
            Self::Int8 => Some(CompactEncoding::Int8),
            Self::F32 => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BulkPlacement {
    #[default]
    KeyHash,
    ClusterAffinity,
}

impl BulkPlacement {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "key-hash" | "key_hash" => Ok(Self::KeyHash),
            "cluster-affinity" | "cluster_affinity" => Ok(Self::ClusterAffinity),
            other => Err(Error::Invalid(format!(
                "unsupported bulk placement '{other}'; expected key-hash or cluster-affinity"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::KeyHash => "key-hash",
            Self::ClusterAffinity => "cluster-affinity",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BulkInputSource {
    Synthetic {
        count: usize,
    },
    Fvecs {
        path: PathBuf,
        max_records: Option<usize>,
    },
    Jsonl {
        path: PathBuf,
        max_records: Option<usize>,
    },
}

impl BulkInputSource {
    pub fn parse(raw: &str, count: Option<usize>) -> Result<Self> {
        if raw.eq_ignore_ascii_case("synthetic") {
            let count = count
                .ok_or_else(|| Error::Invalid("--input synthetic requires --count <N>".into()))?;
            if count == 0 {
                return Err(Error::Invalid(
                    "--count must be > 0 for synthetic input".into(),
                ));
            }
            return Ok(Self::Synthetic { count });
        }
        if let Some(path_str) = raw.strip_prefix("fvecs:") {
            if path_str.is_empty() {
                return Err(Error::Invalid("fvecs: input path cannot be empty".into()));
            }
            return Ok(Self::Fvecs {
                path: PathBuf::from(path_str),
                max_records: count,
            });
        }
        if let Some(path_str) = raw.strip_prefix("jsonl:") {
            if path_str.is_empty() {
                return Err(Error::Invalid("jsonl: input path cannot be empty".into()));
            }
            return Ok(Self::Jsonl {
                path: PathBuf::from(path_str),
                max_records: count,
            });
        }
        Err(Error::Invalid(format!(
            "unsupported --input '{raw}'; expected synthetic, fvecs:/path, or jsonl:/path"
        )))
    }
}

#[derive(Clone, Debug)]
pub struct BulkLoadConfig {
    pub encoding: BulkEncoding,
    pub placement: BulkPlacement,
    pub local_rerank: bool,
    pub columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    pub seed: u64,
    pub batch_size: usize,
    pub reservoir_cap: usize,
    pub sort_run_bytes: usize,
    pub page_budget_bytes: u64,
    pub spill_dir: Option<PathBuf>,
    pub writer_owner: String,
    pub hierarchical_options: HierarchicalTrainingOptions,
}

impl Default for BulkLoadConfig {
    fn default() -> Self {
        Self {
            encoding: BulkEncoding::RaBitQ,
            placement: BulkPlacement::KeyHash,
            local_rerank: true,
            columnar_rerank: None,
            seed: HierarchicalTrainingOptions::default().seed,
            batch_size: DEFAULT_BULK_BATCH_SIZE,
            reservoir_cap: DEFAULT_BULK_RESERVOIR_CAP,
            sort_run_bytes: DEFAULT_BULK_SORT_RUN_BYTES,
            page_budget_bytes: DEFAULT_BULK_PAGE_BUDGET_BYTES,
            spill_dir: None,
            writer_owner: DEFAULT_BULK_WRITER_OWNER.to_owned(),
            hierarchical_options: HierarchicalTrainingOptions::default(),
        }
    }
}

impl BulkLoadConfig {
    pub fn validate(&self, schema: &IndexSchema) -> Result<()> {
        s3v_format::validate_schema(schema)?;
        if self.batch_size == 0 || self.batch_size > 65_536 {
            return Err(Error::Invalid(
                "bulk loader batch_size must be 1..=65536".into(),
            ));
        }
        if self.reservoir_cap == 0 || self.reservoir_cap > DEFAULT_BULK_RESERVOIR_CAP {
            return Err(Error::Invalid(format!(
                "bulk loader reservoir_cap must be 1..={DEFAULT_BULK_RESERVOIR_CAP}"
            )));
        }
        if self.sort_run_bytes < 1024 {
            return Err(Error::Invalid(
                "bulk loader sort_run_bytes must be >= 1024".into(),
            ));
        }
        if self.page_budget_bytes < MAX_BATCH_BYTES as u64 {
            return Err(Error::Invalid(
                "bulk loader page_budget_bytes must be >= 1 MiB".into(),
            ));
        }
        s3v_format::layout::validate_resource_id(&self.writer_owner)?;
        self.hierarchical_options.validate()?;
        if let Some(enc) = self.encoding.compact_encoding()
            && !enc.supported(schema)
        {
            return Err(Error::Invalid(format!(
                "bulk encoding {} is unsupported for schema metric {:?} / dimension {}",
                self.encoding.as_str(),
                schema.metric,
                schema.dimension
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BulkShardSeedResult {
    pub shard_ordinal: u16,
    pub shard_id: IndexId,
    pub records_loaded: u64,
    pub pages_written: usize,
    pub l0_clusters: usize,
    pub already_seeded: bool,
    pub skipped_empty: bool,
    pub manifest: Option<ManifestRef>,
    #[serde(skip)]
    pub l0_centers: Option<Vec<Vec<f32>>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BulkLoadReport {
    pub tenant: String,
    pub bucket: String,
    pub index: String,
    pub shard_start: u16,
    pub shard_end: u16,
    pub total_shards: usize,
    pub total_records_loaded: u64,
    pub shards: Vec<BulkShardSeedResult>,
    pub global_read_tree: Option<super::GlobalReadTreeHead>,
}

use s3v_proto::SplitMix64;

fn next_signed_f32(prng: &mut SplitMix64) -> f32 {
    (((prng.next_u64() & 0xFFFF) as f32) / 32_768.0) - 1.0
}

pub(crate) fn compute_reservoir_cap(
    configured_cap: usize,
    options: HierarchicalTrainingOptions,
    dimension: usize,
) -> usize {
    let dim = dimension.max(1);
    let min_k0 = 1usize;
    let bytes_per_sample = dim.saturating_mul(size_of::<f32>() + size_of::<f64>());
    let ram_cap = (MAX_RESERVOIR_AND_TRAIN_BYTES / bytes_per_sample.max(1)).max(min_k0);
    let max_k0 = options.l0_clusters.max(1) as u64;
    let work_cap = (options.max_distance_coordinates / (32 * max_k0 * dim as u64))
        .max(max_k0)
        .min(DEFAULT_BULK_RESERVOIR_CAP as u64) as usize;
    configured_cap
        .min(DEFAULT_BULK_RESERVOIR_CAP)
        .min(ram_cap)
        .min(work_cap)
        .max(1)
}

pub(crate) fn bound_hierarchical_options_for_ram(
    options: HierarchicalTrainingOptions,
    total_canonical_bytes: u64,
    dimension: usize,
) -> HierarchicalTrainingOptions {
    let mut sized = options.sized_for_bytes(total_canonical_bytes);
    let cluster_bytes = dimension.max(1).saturating_mul(size_of::<f64>());
    let max_clusters = (MAX_CENTROID_TABLE_BYTES / cluster_bytes.max(1)).max(1);
    while sized.l0_clusters.saturating_mul(sized.l1_per_l0) > max_clusters {
        if sized.l1_per_l0 > 1 {
            sized.l1_per_l0 = (sized.l1_per_l0 / 2).max(1);
        } else if sized.l0_clusters > 1 {
            sized.l0_clusters = (sized.l0_clusters / 2).max(1);
        } else {
            break;
        }
    }
    sized
}

struct ReservoirSampler {
    cap: usize,
    seen: usize,
    samples: Vec<Vec<f32>>,
    prng: SplitMix64,
}

impl ReservoirSampler {
    fn new(cap: usize, seed: u64) -> Self {
        Self {
            cap: cap.max(1),
            seen: 0,
            samples: Vec::with_capacity(cap.min(1024)),
            prng: SplitMix64::from_seed(seed ^ 0x517c_c1b7_2722_0a95),
        }
    }

    fn observe(&mut self, vector: &[f32]) {
        self.seen += 1;
        if self.samples.len() < self.cap {
            self.samples.push(vector.to_vec());
        } else {
            let slot = self.prng.gen_range(self.seen);
            if slot < self.cap {
                self.samples[slot].clear();
                self.samples[slot].extend_from_slice(vector);
            }
        }
    }

    fn finish(self) -> Vec<Vec<f32>> {
        self.samples
    }
}

fn estimate_doc_bytes(doc: &Document) -> usize {
    let meta_est = doc.metadata.len().saturating_mul(64);
    64usize
        .saturating_add(doc.key.len())
        .saturating_add(doc.vector.len().saturating_mul(size_of::<f32>()))
        .saturating_add(doc.text.as_deref().map_or(0, str::len))
        .saturating_add(meta_est)
}

#[derive(Clone)]
struct EncryptedSpillMeta {
    path: PathBuf,
    stream_id: u32,
    frame_count: u64,
    record_count: usize,
}

struct EncryptedStreamWriter {
    path: PathBuf,
    stream_id: u32,
    cipher: Arc<Aes256Gcm>,
    buffer: Zeroizing<Vec<u8>>,
    next_seq: u64,
    record_count: usize,
}

impl EncryptedStreamWriter {
    fn new(path: PathBuf, stream_id: u32, cipher: Arc<Aes256Gcm>) -> Self {
        Self {
            path,
            stream_id,
            cipher,
            buffer: Zeroizing::new(Vec::new()),
            next_seq: 0,
            record_count: 0,
        }
    }

    fn push(&mut self, record: &VersionedDocument) -> Result<()> {
        if self.buffer.len() >= SPILL_FLUSH_TARGET_BYTES {
            self.flush_buffer()?;
        }
        encode_spill_entry(&mut self.buffer, 0, record)?;
        self.record_count += 1;
        if self.buffer.len() >= SPILL_FLUSH_TARGET_BYTES {
            self.flush_buffer()?;
        }
        Ok(())
    }

    fn flush_buffer(&mut self) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let seq = self.next_seq;
        self.next_seq = seq
            .checked_add(1)
            .ok_or_else(|| Error::Capacity("bulk spill frame sequence overflow".into()))?;
        write_encrypted_frame(
            &self.path,
            &self.cipher,
            self.stream_id,
            seq,
            &self.buffer[..],
        )?;
        self.buffer.zeroize();
        Ok(())
    }

    fn finish(mut self) -> Result<EncryptedSpillMeta> {
        self.flush_buffer()?;
        Ok(EncryptedSpillMeta {
            path: self.path,
            stream_id: self.stream_id,
            frame_count: self.next_seq,
            record_count: self.record_count,
        })
    }
}

struct EncryptedStreamReader {
    meta: EncryptedSpillMeta,
    cipher: Arc<Aes256Gcm>,
    file: Option<File>,
    seen_frames: u64,
    decoded_records: usize,
}

impl EncryptedStreamReader {
    fn open(meta: EncryptedSpillMeta, cipher: Arc<Aes256Gcm>) -> Result<Self> {
        let file = if meta.frame_count > 0 {
            Some(File::open(&meta.path).map_err(|_| corrupt("missing bulk spill file"))?)
        } else {
            None
        };
        Ok(Self {
            meta,
            cipher,
            file,
            seen_frames: 0,
            decoded_records: 0,
        })
    }

    fn next_frame(&mut self, out: &mut Vec<VersionedDocument>) -> Result<bool> {
        out.clear();
        let Some(file) = self.file.as_mut() else {
            if self.meta.record_count != 0 {
                return Err(corrupt("missing spill frames for non-empty bulk stream"));
            }
            return Ok(false);
        };
        let Some(plaintext) =
            read_next_encrypted_frame(file, &self.cipher, self.meta.stream_id, self.seen_frames)?
        else {
            self.cleanup_file()?;
            if self.seen_frames != self.meta.frame_count
                || self.decoded_records != self.meta.record_count
            {
                return Err(corrupt("bulk spill frame or record count mismatch"));
            }
            return Ok(false);
        };
        self.seen_frames += 1;
        let mut pairs = Vec::new();
        decode_spill_frame(&plaintext, &mut pairs)?;
        self.decoded_records += pairs.len();
        out.extend(pairs.into_iter().map(|(_, doc)| doc));
        Ok(true)
    }

    fn cleanup_file(&mut self) -> Result<()> {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.meta.path);
        }
        Ok(())
    }
}

impl Drop for EncryptedStreamReader {
    fn drop(&mut self) {
        let _ = self.cleanup_file();
    }
}

struct RunAccumulator {
    guard_dir: PathBuf,
    cipher: Arc<Aes256Gcm>,
    next_stream_id: u32,
    sort_run_bytes: usize,
    in_mem: BTreeMap<String, VersionedDocument>,
    in_mem_bytes: usize,
    runs: Vec<EncryptedSpillMeta>,
    arrival_seq: u64,
    approx_canonical_bytes: u64,
}

impl RunAccumulator {
    fn new(
        guard_dir: PathBuf,
        cipher: Arc<Aes256Gcm>,
        next_stream_id: &mut u32,
        sort_run_bytes: usize,
    ) -> Self {
        let start_id = *next_stream_id;
        *next_stream_id = next_stream_id.saturating_add(1);
        let _ = start_id;
        Self {
            guard_dir,
            cipher,
            next_stream_id: *next_stream_id,
            sort_run_bytes,
            in_mem: BTreeMap::new(),
            in_mem_bytes: 0,
            runs: Vec::new(),
            arrival_seq: 0,
            approx_canonical_bytes: 0,
        }
    }

    fn alloc_stream_id(&mut self, next_stream_id: &mut u32) -> Result<u32> {
        let id = *next_stream_id;
        *next_stream_id = next_stream_id
            .checked_add(1)
            .ok_or_else(|| Error::Capacity("bulk spill stream id overflow".into()))?;
        self.next_stream_id = *next_stream_id;
        Ok(id)
    }

    fn push(&mut self, doc: Document, next_stream_id: &mut u32) -> Result<()> {
        self.arrival_seq = self
            .arrival_seq
            .checked_add(1)
            .ok_or_else(|| Error::Capacity("bulk loader sequence overflow".into()))?;
        let doc_bytes = estimate_doc_bytes(&doc);
        let versioned = VersionedDocument {
            sequence: self.arrival_seq,
            document: doc,
        };
        if let Some(prev) = self
            .in_mem
            .insert(versioned.document.key.clone(), versioned)
        {
            let prev_bytes = estimate_doc_bytes(&prev.document);
            self.in_mem_bytes = self.in_mem_bytes.saturating_sub(prev_bytes);
            self.approx_canonical_bytes = self
                .approx_canonical_bytes
                .saturating_sub(prev_bytes as u64);
        }
        self.in_mem_bytes = self.in_mem_bytes.saturating_add(doc_bytes);
        self.approx_canonical_bytes = self.approx_canonical_bytes.saturating_add(doc_bytes as u64);

        if self.in_mem_bytes >= self.sort_run_bytes {
            self.flush_run(next_stream_id)?;
        }
        Ok(())
    }

    fn flush_run(&mut self, next_stream_id: &mut u32) -> Result<()> {
        if self.in_mem.is_empty() {
            return Ok(());
        }
        let stream_id = self.alloc_stream_id(next_stream_id)?;
        let path = self.guard_dir.join(format!("run_{stream_id}.spill"));
        let mut writer = EncryptedStreamWriter::new(path, stream_id, Arc::clone(&self.cipher));
        let map = std::mem::take(&mut self.in_mem);
        self.in_mem_bytes = 0;
        for (_, doc) in map {
            writer.push(&doc)?;
        }
        self.runs.push(writer.finish()?);
        Ok(())
    }
}

struct HeapCursor {
    key: String,
    arrival_seq: u64,
    run_idx: usize,
    doc: VersionedDocument,
}

impl PartialEq for HeapCursor {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
            && self.arrival_seq == other.arrival_seq
            && self.run_idx == other.run_idx
    }
}

impl Eq for HeapCursor {}

impl Ord for HeapCursor {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key
            .cmp(&other.key)
            .then_with(|| other.arrival_seq.cmp(&self.arrival_seq))
            .then_with(|| self.run_idx.cmp(&other.run_idx))
    }
}

impl PartialOrd for HeapCursor {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

struct RunFeed {
    reader: EncryptedStreamReader,
    buf: Vec<VersionedDocument>,
    pos: usize,
}

impl RunFeed {
    fn open(meta: EncryptedSpillMeta, cipher: Arc<Aes256Gcm>) -> Result<Self> {
        let mut reader = EncryptedStreamReader::open(meta, cipher)?;
        let mut buf = Vec::new();
        reader.next_frame(&mut buf)?;
        Ok(Self {
            reader,
            buf,
            pos: 0,
        })
    }

    fn next_doc(&mut self) -> Result<Option<VersionedDocument>> {
        while self.pos >= self.buf.len() {
            if !self.reader.next_frame(&mut self.buf)? {
                return Ok(None);
            }
            self.pos = 0;
        }
        let doc = self.buf[self.pos].clone();
        self.pos += 1;
        Ok(Some(doc))
    }
}

fn merge_runs_group(
    runs: Vec<EncryptedSpillMeta>,
    out_path: PathBuf,
    out_stream_id: u32,
    cipher: Arc<Aes256Gcm>,
) -> Result<EncryptedSpillMeta> {
    let mut feeds: Vec<RunFeed> = runs
        .into_iter()
        .map(|meta| RunFeed::open(meta, Arc::clone(&cipher)))
        .collect::<Result<_>>()?;
    let mut heap: BinaryHeap<Reverse<HeapCursor>> = BinaryHeap::with_capacity(feeds.len());
    for (run_idx, feed) in feeds.iter_mut().enumerate() {
        if let Some(doc) = feed.next_doc()? {
            heap.push(Reverse(HeapCursor {
                key: doc.document.key.clone(),
                arrival_seq: doc.sequence,
                run_idx,
                doc,
            }));
        }
    }

    let mut writer = EncryptedStreamWriter::new(out_path, out_stream_id, cipher);
    let mut last_emitted_key: Option<String> = None;
    while let Some(Reverse(item)) = heap.pop() {
        if let Some(next_doc) = feeds[item.run_idx].next_doc()? {
            heap.push(Reverse(HeapCursor {
                key: next_doc.document.key.clone(),
                arrival_seq: next_doc.sequence,
                run_idx: item.run_idx,
                doc: next_doc,
            }));
        }
        if last_emitted_key.as_deref() == Some(item.key.as_str()) {
            // Older duplicate of an already emitted key (heap orders largest arrival_seq first).
            continue;
        }
        last_emitted_key = Some(item.key);
        writer.push(&item.doc)?;
    }
    writer.finish()
}

fn kway_merge_to_single_stream(
    guard_dir: &Path,
    cipher: Arc<Aes256Gcm>,
    mut runs: Vec<EncryptedSpillMeta>,
    next_stream_id: &mut u32,
) -> Result<EncryptedSpillMeta> {
    while runs.len() > MERGE_FAN_IN {
        let mut next_level = Vec::with_capacity(runs.len().div_ceil(MERGE_FAN_IN));
        let mut iter = runs.into_iter();
        loop {
            let batch: Vec<_> = iter.by_ref().take(MERGE_FAN_IN).collect();
            if batch.is_empty() {
                break;
            }
            if batch.len() == 1 {
                next_level.push(batch.into_iter().next().expect("single"));
                continue;
            }
            let stream_id = *next_stream_id;
            *next_stream_id = next_stream_id
                .checked_add(1)
                .ok_or_else(|| Error::Capacity("bulk merge stream id overflow".into()))?;
            let path = guard_dir.join(format!("merge_{stream_id}.spill"));
            next_level.push(merge_runs_group(
                batch,
                path,
                stream_id,
                Arc::clone(&cipher),
            )?);
        }
        runs = next_level;
    }

    let stream_id = *next_stream_id;
    *next_stream_id = next_stream_id
        .checked_add(1)
        .ok_or_else(|| Error::Capacity("bulk merge stream id overflow".into()))?;
    let path = guard_dir.join(format!("sorted_{stream_id}.spill"));
    merge_runs_group(runs, path, stream_id, cipher)
}

type PageUploadFuture<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<(usize, ObjectRef)>> + Send + 'a>>;

struct PackedPageStreamer<'a> {
    store: &'a dyn BlobStore,
    schema: &'a IndexSchema,
    cursor: u64,
    prefix: String,
    page_prefix_bytes: Vec<u8>,
    budget: &'a BuildPageBudget,
    current_page: Vec<u8>,
    first_key: String,
    last_key: String,
    current_page_docs: Vec<VersionedDocument>,
    next_ordinal: usize,
    ranges: Vec<RecordPageRange>,
    uploaded: Vec<Option<ObjectRef>>,
    in_flight: FuturesUnordered<PageUploadFuture<'a>>,
}

impl<'a> PackedPageStreamer<'a> {
    fn new(
        store: &'a dyn BlobStore,
        id: &'a IndexId,
        schema: &'a IndexSchema,
        cursor: u64,
        prefix: String,
        budget: &'a BuildPageBudget,
    ) -> Result<Self> {
        let page_prefix_bytes = packed_page_prefix(id, schema, cursor)?;
        let current_page = page_prefix_bytes.clone();
        Ok(Self {
            store,
            schema,
            cursor,
            prefix,
            page_prefix_bytes,
            budget,
            current_page,
            first_key: String::new(),
            last_key: String::new(),
            current_page_docs: Vec::new(),
            next_ordinal: 0,
            ranges: Vec::new(),
            uploaded: Vec::new(),
            in_flight: FuturesUnordered::new(),
        })
    }

    async fn push(&mut self, record: &VersionedDocument) -> Result<()> {
        s3v_format::validate_record(self.schema, self.cursor, record)?;
        let frame = encode_packed_record_frame(record)?;
        if self.page_prefix_bytes.len() + frame.len() > MAX_BATCH_BYTES {
            return Err(Error::Capacity(
                "packed checkpoint record exceeds 1 MiB page".into(),
            ));
        }
        if self.current_page.len() + frame.len() > MAX_BATCH_BYTES {
            self.emit_current_page().await?;
        }
        if self.current_page.len() == self.page_prefix_bytes.len() {
            self.first_key.clear();
            self.first_key.push_str(&record.document.key);
        }
        self.last_key.clear();
        self.last_key.push_str(&record.document.key);
        self.current_page_docs.push(record.clone());
        self.current_page.extend_from_slice(&frame);
        Ok(())
    }

    async fn emit_current_page(&mut self) -> Result<()> {
        if self.current_page.len() <= self.page_prefix_bytes.len() {
            return Ok(());
        }
        if self.next_ordinal >= MAX_TREE_PACKED_RECORD_PAGES {
            return Err(Error::Capacity(
                "packed canonical checkpoint page count exceeds tree limit".into(),
            ));
        }
        while self.in_flight.len() >= PAGE_UPLOAD_WIDTH {
            let (ord, reference) = self
                .in_flight
                .next()
                .await
                .expect("non-empty page upload queue")?;
            self.uploaded[ord] = Some(reference);
        }
        let page_bytes = Bytes::from(std::mem::replace(
            &mut self.current_page,
            self.page_prefix_bytes.clone(),
        ));
        let page_docs = std::mem::take(&mut self.current_page_docs);
        let filter_bits = PageFilter::from_records(page_docs.iter());
        let mut range = RecordPageRange::new(
            std::mem::take(&mut self.first_key),
            std::mem::take(&mut self.last_key),
            page_bytes.len() as u64,
        );
        range.set_filter_bits(Some(filter_bits));
        self.ranges.push(range);

        let ordinal = self.next_ordinal;
        self.next_ordinal += 1;
        self.uploaded.push(None);

        let reservation = self.budget.try_reserve(page_bytes.len())?;
        let key = format!("{}/packed-records/{ordinal}", self.prefix);
        let store = self.store;
        self.in_flight.push(Box::pin(async move {
            let reference = store.put(&key, page_bytes).await?;
            checked_reference(&reference, &key)?;
            drop(reservation);
            Ok((ordinal, reference))
        }));
        Ok(())
    }

    async fn finish(mut self) -> Result<(Vec<ObjectRef>, Vec<RecordPageRange>)> {
        self.emit_current_page().await?;
        while let Some(done) = self.in_flight.next().await {
            let (ord, reference) = done?;
            self.uploaded[ord] = Some(reference);
        }
        let refs = self
            .uploaded
            .into_iter()
            .map(|slot| slot.ok_or_else(|| Error::Dependency("missing packed page upload".into())))
            .collect::<Result<Vec<_>>>()?;
        Ok((refs, self.ranges))
    }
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

async fn upload_center_objects(
    store: &dyn BlobStore,
    key_prefix: &str,
    centers: &[Vec<f64>],
    dimension: usize,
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
    .buffered(L1_UPLOAD_WIDTH)
    .try_collect()
    .await
}

struct PreparedL1Cluster {
    filter_terms: Option<Vec<u64>>,
    filter_hints: s3v_index::centroid_blocks::ClusterFilterHints,
    posting_pages: Vec<Bytes>,
    rerank_pages: Vec<Bytes>,
}

struct L1EncodeContext<'a> {
    id: &'a IndexId,
    schema: &'a IndexSchema,
    cursor: u64,
    encoding: Option<CompactEncoding>,
    local_rerank: bool,
    columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    canonical_ranges: Option<&'a [RecordPageRange]>,
}

fn encode_l1_cluster(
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
                    "{enc:?} compact encoding unsupported for bulk hierarchical IVF schema"
                )));
            }
            let rerank_blocks = if local_rerank {
                if let Some(precision) = columnar_rerank {
                    s3v_format::encode_columnar_rerank_pages_with_limit(
                        id,
                        schema,
                        cursor,
                        precision,
                        bucket.iter(),
                        MAX_BATCH_BYTES,
                    )?
                } else {
                    packed_vectors::encode_pages_with_limit(
                        id,
                        schema,
                        cursor,
                        bucket.iter(),
                        MAX_BATCH_BYTES,
                    )?
                }
            } else {
                Vec::new()
            };
            if rerank_blocks.len() > MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER {
                return Err(Error::Capacity(
                    "hierarchical L1 cluster rerank page count exceeds 1024".into(),
                ));
            }
            let rows_per_page = enc.max_page_rows(schema.dimension).max(1);
            let mut posting_pages = Vec::new();
            for chunk in bucket.chunks(rows_per_page) {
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
            Ok(PreparedL1Cluster {
                filter_terms,
                filter_hints,
                posting_pages,
                rerank_pages: rerank_blocks.into_iter().map(|(bytes, _)| bytes).collect(),
            })
        }
        Some(other) => Err(Error::Invalid(format!(
            "bulk hierarchical IVF compact encoding {other:?} unsupported"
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
            })
        }
    }
}

const SYNTHETIC_CLUSTERS_PER_SHARD: usize = 4;

fn normalize_synthetic_vector(metric: Metric, dimension: usize, vec: &mut [f32]) {
    if metric == Metric::Cosine || dimension > 1 {
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for slot in vec.iter_mut() {
                *slot /= norm;
            }
        } else if !vec.is_empty() {
            vec[0] = 1.0;
        }
    } else if metric == Metric::Cosine && !vec.is_empty() && vec[0] == 0.0 {
        vec[0] = 1.0;
    }
}

fn format_synthetic_key_buf(buf: &mut [u8; 48], seed: u64, doc_index: usize) -> usize {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    buf[..5].copy_from_slice(b"bulk-");
    let mut pos = 5usize;
    for shift in (0..16).rev() {
        buf[pos] = HEX[((seed >> (shift * 4)) & 0xf) as usize];
        pos += 1;
    }
    buf[pos] = b'-';
    pos += 1;

    let mut digits = [0u8; 20];
    let mut rem = doc_index;
    let mut dlen = 0usize;
    loop {
        digits[dlen] = b'0' + (rem % 10) as u8;
        dlen += 1;
        rem /= 10;
        if rem == 0 {
            break;
        }
    }
    let width = dlen.max(12);
    for _ in dlen..width {
        buf[pos] = b'0';
        pos += 1;
    }
    for j in (0..dlen).rev() {
        buf[pos] = digits[j];
        pos += 1;
    }
    pos
}

fn generate_synthetic_vector(
    seed: u64,
    doc_index: usize,
    dimension: usize,
    metric: Metric,
) -> Vec<f32> {
    let mut prng =
        SplitMix64::from_seed(seed ^ (doc_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let cluster_count = 16usize.min(dimension.max(1));
    let cluster = doc_index % cluster_count;
    let secondary = (cluster + 1) % dimension.max(1);
    let mut vec = vec![0.0_f32; dimension];
    for (d, slot) in vec.iter_mut().enumerate() {
        *slot = next_signed_f32(&mut prng) * 0.05;
        if d == cluster % dimension {
            *slot += 1.0;
        } else if d == secondary {
            *slot += 0.45;
        }
    }
    normalize_synthetic_vector(metric, dimension, &mut vec);
    vec
}

fn generate_shard_cluster_centers(
    seed: u64,
    shard: usize,
    dimension: usize,
    metric: Metric,
) -> Vec<Vec<f32>> {
    let dim = dimension.max(1);
    let mut anchor_prng = SplitMix64::from_seed(
        seed ^ (shard as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15),
    );
    let anchor: Vec<f32> = (0..dim)
        .map(|_| next_signed_f32(&mut anchor_prng))
        .collect();
    let mut centers = Vec::with_capacity(SYNTHETIC_CLUSTERS_PER_SHARD);
    for c in 0..SYNTHETIC_CLUSTERS_PER_SHARD {
        let mut sub_prng = SplitMix64::from_seed(
            seed ^ ((shard as u64).wrapping_mul(17).wrapping_add(c as u64 + 1))
                .wrapping_mul(0xbf58_476d_1ce4_e5b9),
        );
        let mut center = Vec::with_capacity(dim);
        for &a in &anchor {
            center.push(a * 0.85 + next_signed_f32(&mut sub_prng) * 0.35);
        }
        normalize_synthetic_vector(metric, dim, &mut center);
        centers.push(center);
    }
    centers
}

fn generate_clustered_synthetic_vector(
    seed: u64,
    shard: usize,
    local_index: usize,
    center: &[f32],
    dimension: usize,
    metric: Metric,
) -> Vec<f32> {
    let mut prng = SplitMix64::from_seed(
        seed ^ ((shard as u64) << 32) ^ (local_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
    );
    let mut vec = Vec::with_capacity(dimension);
    for &c in center {
        vec.push(c + next_signed_f32(&mut prng) * 0.08);
    }
    normalize_synthetic_vector(metric, dimension, &mut vec);
    vec
}

fn coarse_cluster_reservoir_cap(shard_count: usize, dimension: usize) -> usize {
    let k0 = shard_count.clamp(1, MAX_HIERARCHICAL_L0_CLUSTERS);
    let desired = (k0 * 64).clamp(1024, 16_384);
    let opts = HierarchicalTrainingOptions {
        l0_clusters: k0,
        l1_per_l0: 1,
        samples_per_centroid: 32,
        ..HierarchicalTrainingOptions::default()
    };
    compute_reservoir_cap(desired, opts, dimension).max(k0.min(desired))
}

fn train_coarse_shard_centroids(
    schema: &IndexSchema,
    samples: &[Vec<f32>],
    shard_count: usize,
    seed: u64,
) -> Result<Option<HierarchicalCentroids>> {
    if shard_count <= 1 || samples.is_empty() {
        return Ok(None);
    }
    let k = shard_count
        .min(samples.len())
        .clamp(1, MAX_HIERARCHICAL_L0_CLUSTERS);
    let opts = HierarchicalTrainingOptions {
        l0_clusters: k,
        l1_per_l0: 1,
        samples_per_centroid: 32,
        seed: seed ^ 0x434c_5553_5445_5231,
        ..HierarchicalTrainingOptions::default()
    };
    Ok(Some(HierarchicalCentroids::train(schema, samples, opts)?))
}

fn assign_cluster_shard(
    schema: &IndexSchema,
    trained: Option<&HierarchicalCentroids>,
    vector: &[f32],
    shard_count: usize,
) -> usize {
    match trained {
        Some(centroids) if shard_count > 1 => {
            let ranked = rank_centers(schema.metric, centroids.l0_centers(), vector, 1);
            ranked.first().copied().unwrap_or(0) % shard_count
        }
        _ => 0,
    }
}

fn open_fvecs_reader(path: &Path) -> Result<BufReader<File>> {
    let file = File::open(path).map_err(|err| {
        Error::Invalid(format!(
            "failed to open fvecs file {}: {err}",
            path.display()
        ))
    })?;
    Ok(BufReader::with_capacity(1024 * 1024, file))
}

fn read_next_fvecs_raw(
    reader: &mut BufReader<File>,
    idx: usize,
    dimension: usize,
    raw_vec: &mut [u8],
) -> Result<bool> {
    let mut dim_bytes = [0u8; 4];
    let first_read = reader
        .read(&mut dim_bytes)
        .map_err(|err| Error::Invalid(format!("failed reading fvecs header: {err}")))?;
    if first_read == 0 {
        return Ok(false);
    }
    if first_read < 4 {
        reader
            .read_exact(&mut dim_bytes[first_read..])
            .map_err(|_| Error::Corrupt("truncated fvecs record dimension header".into()))?;
    }
    let dim = i32::from_le_bytes(dim_bytes);
    if dim <= 0 || dim as usize != dimension {
        return Err(Error::Invalid(format!(
            "fvecs record {idx} dimension {dim} does not match schema dimension {dimension}"
        )));
    }
    reader
        .read_exact(raw_vec)
        .map_err(|_| Error::Corrupt(format!("truncated fvecs vector payload at record {idx}")))?;
    Ok(true)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonlInputRecord {
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    id: Option<String>,
    vector: Vec<f32>,
    #[serde(default)]
    metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    text: Option<String>,
}

/// Stream records from `input` matching `shard_start..shard_end`, invoking `on_doc(shard, doc)`.
#[allow(clippy::too_many_arguments)]
fn stream_input_records(
    input: &BulkInputSource,
    schema: &IndexSchema,
    shard_count: usize,
    shard_start: u16,
    shard_end: u16,
    seed: u64,
    placement: BulkPlacement,
    mut on_doc: impl FnMut(u16, Document) -> Result<()>,
) -> Result<()> {
    let start_usize = shard_start as usize;
    let end_usize = shard_end as usize;
    match input {
        BulkInputSource::Synthetic { count } => match placement {
            BulkPlacement::KeyHash => {
                let mut key_buf = [0u8; 48];
                for i in 0..*count {
                    let key_len = format_synthetic_key_buf(&mut key_buf, seed, i);
                    let key_bytes = &key_buf[..key_len];
                    let shard = shard_for_key_bytes(key_bytes, shard_count);
                    if shard < start_usize || shard >= end_usize {
                        continue;
                    }
                    let key = std::str::from_utf8(key_bytes)
                        .expect("synthetic ASCII key")
                        .to_owned();
                    let vector =
                        generate_synthetic_vector(seed, i, schema.dimension, schema.metric);
                    let mut metadata = BTreeMap::new();
                    metadata.insert("cluster".into(), serde_json::json!(i % 16));
                    metadata.insert("shard".into(), serde_json::json!(shard));
                    let doc = Document {
                        key,
                        vector,
                        metadata,
                        text: None,
                    };
                    s3v_format::validate_document(schema, &doc)?;
                    on_doc(shard as u16, doc)?;
                }
                Ok(())
            }
            BulkPlacement::ClusterAffinity => {
                let base_per_shard = *count / shard_count;
                let extra = *count % shard_count;
                for shard in start_usize..end_usize {
                    let local_count = base_per_shard + usize::from(shard < extra);
                    if local_count == 0 {
                        continue;
                    }
                    let centers = generate_shard_cluster_centers(
                        seed,
                        shard,
                        schema.dimension,
                        schema.metric,
                    );
                    for local_i in 0..local_count {
                        let key = if shard_count > 1 {
                            format!("s{shard}__bulk-{seed:016x}-{local_i:012}")
                        } else {
                            format!("bulk-{seed:016x}-{local_i:012}")
                        };
                        let center = &centers[local_i % SYNTHETIC_CLUSTERS_PER_SHARD];
                        let vector = generate_clustered_synthetic_vector(
                            seed,
                            shard,
                            local_i,
                            center,
                            schema.dimension,
                            schema.metric,
                        );
                        let mut metadata = BTreeMap::new();
                        metadata.insert(
                            "cluster".into(),
                            serde_json::json!(local_i % SYNTHETIC_CLUSTERS_PER_SHARD),
                        );
                        metadata.insert("shard".into(), serde_json::json!(shard));
                        let doc = Document {
                            key,
                            vector,
                            metadata,
                            text: None,
                        };
                        s3v_format::validate_document(schema, &doc)?;
                        on_doc(shard as u16, doc)?;
                    }
                }
                Ok(())
            }
        },
        BulkInputSource::Fvecs { path, max_records } => {
            let trained = if placement == BulkPlacement::ClusterAffinity && shard_count > 1 {
                let mut reader = open_fvecs_reader(path)?;
                let mut raw_vec = vec![0u8; schema.dimension.saturating_mul(4)];
                let mut vec_buf = vec![0.0_f32; schema.dimension];
                let cap = coarse_cluster_reservoir_cap(shard_count, schema.dimension);
                let mut reservoir = ReservoirSampler::new(cap, seed ^ 0x4656_4543_5331);
                let mut idx = 0usize;
                while max_records.is_none_or(|limit| idx < limit)
                    && read_next_fvecs_raw(&mut reader, idx, schema.dimension, &mut raw_vec)?
                {
                    for (dst, chunk) in vec_buf.iter_mut().zip(raw_vec.chunks_exact(4)) {
                        *dst = f32::from_le_bytes(chunk.try_into().expect("4 bytes"));
                    }
                    reservoir.observe(&vec_buf);
                    idx += 1;
                }
                let samples = reservoir.finish();
                if samples.is_empty() {
                    return Ok(());
                }
                train_coarse_shard_centroids(schema, &samples, shard_count, seed)?
            } else {
                None
            };

            let mut reader = open_fvecs_reader(path)?;
            let mut idx = 0usize;
            let mut raw_vec = vec![0u8; schema.dimension.saturating_mul(4)];
            while max_records.is_none_or(|cap| idx < cap)
                && read_next_fvecs_raw(&mut reader, idx, schema.dimension, &mut raw_vec)?
            {
                let cur_idx = idx;
                idx += 1;
                match placement {
                    BulkPlacement::KeyHash => {
                        let key = format!("fvecs-{cur_idx:012}");
                        let shard = shard_for_key(&key, shard_count);
                        if shard < start_usize || shard >= end_usize {
                            continue;
                        }
                        let mut vector = Vec::with_capacity(schema.dimension);
                        for chunk in raw_vec.chunks_exact(4) {
                            vector.push(f32::from_le_bytes(chunk.try_into().expect("4 bytes")));
                        }
                        let doc = Document {
                            key,
                            vector,
                            metadata: BTreeMap::new(),
                            text: None,
                        };
                        s3v_format::validate_document(schema, &doc)?;
                        on_doc(shard as u16, doc)?;
                    }
                    BulkPlacement::ClusterAffinity => {
                        let mut vector = Vec::with_capacity(schema.dimension);
                        for chunk in raw_vec.chunks_exact(4) {
                            vector.push(f32::from_le_bytes(chunk.try_into().expect("4 bytes")));
                        }
                        let shard =
                            assign_cluster_shard(schema, trained.as_ref(), &vector, shard_count);
                        if shard < start_usize || shard >= end_usize {
                            continue;
                        }
                        let key = if shard_count > 1 {
                            format!("s{shard}__fvecs-{cur_idx:012}")
                        } else {
                            format!("fvecs-{cur_idx:012}")
                        };
                        let doc = Document {
                            key,
                            vector,
                            metadata: BTreeMap::new(),
                            text: None,
                        };
                        s3v_format::validate_document(schema, &doc)?;
                        on_doc(shard as u16, doc)?;
                    }
                }
            }
            Ok(())
        }
        BulkInputSource::Jsonl { path, max_records } => {
            let trained = if placement == BulkPlacement::ClusterAffinity && shard_count > 1 {
                let file = File::open(path).map_err(|err| {
                    Error::Invalid(format!(
                        "failed to open jsonl file {}: {err}",
                        path.display()
                    ))
                })?;
                let mut reader = BufReader::with_capacity(1024 * 1024, file);
                let mut line = String::new();
                let mut count_read = 0usize;
                let mut line_no = 0usize;
                let cap = coarse_cluster_reservoir_cap(shard_count, schema.dimension);
                let mut reservoir = ReservoirSampler::new(cap, seed ^ 0x4a53_4f4e_4c31);
                loop {
                    if max_records.is_some_and(|limit| count_read >= limit) {
                        break;
                    }
                    line.clear();
                    let n = {
                        let mut limited = (&mut reader).take((MAX_JSONL_LINE_BYTES + 1) as u64);
                        limited.read_line(&mut line).map_err(|err| {
                            Error::Invalid(format!(
                                "failed reading jsonl line {}: {err}",
                                line_no + 1
                            ))
                        })?
                    };
                    if n == 0 {
                        break;
                    }
                    if n > MAX_JSONL_LINE_BYTES {
                        return Err(Error::Invalid(format!(
                            "jsonl line {} exceeds {} byte limit",
                            line_no + 1,
                            MAX_JSONL_LINE_BYTES
                        )));
                    }
                    line_no += 1;
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let parsed: JsonlInputRecord =
                        serde_json::from_str(trimmed).map_err(|err| {
                            Error::Invalid(format!("invalid jsonl record at line {line_no}: {err}"))
                        })?;
                    let key = parsed.key.or(parsed.id).ok_or_else(|| {
                        Error::Invalid(format!("jsonl record at line {line_no} missing 'key'"))
                    })?;
                    query::validate_key(&key)?;
                    count_read += 1;
                    reservoir.observe(&parsed.vector);
                }
                let samples = reservoir.finish();
                if samples.is_empty() {
                    return Ok(());
                }
                train_coarse_shard_centroids(schema, &samples, shard_count, seed)?
            } else {
                None
            };

            let file = File::open(path).map_err(|err| {
                Error::Invalid(format!(
                    "failed to open jsonl file {}: {err}",
                    path.display()
                ))
            })?;
            let mut reader = BufReader::with_capacity(1024 * 1024, file);
            let mut line = String::new();
            let mut count_read = 0usize;
            let mut line_no = 0usize;
            loop {
                if max_records.is_some_and(|cap| count_read >= cap) {
                    break;
                }
                line.clear();
                let n = {
                    let mut limited = (&mut reader).take((MAX_JSONL_LINE_BYTES + 1) as u64);
                    limited.read_line(&mut line).map_err(|err| {
                        Error::Invalid(format!("failed reading jsonl line {}: {err}", line_no + 1))
                    })?
                };
                if n == 0 {
                    break;
                }
                if n > MAX_JSONL_LINE_BYTES {
                    return Err(Error::Invalid(format!(
                        "jsonl line {} exceeds {} byte limit",
                        line_no + 1,
                        MAX_JSONL_LINE_BYTES
                    )));
                }
                line_no += 1;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let parsed: JsonlInputRecord = serde_json::from_str(trimmed).map_err(|err| {
                    Error::Invalid(format!("invalid jsonl record at line {line_no}: {err}"))
                })?;
                let key = parsed.key.or(parsed.id).ok_or_else(|| {
                    Error::Invalid(format!("jsonl record at line {line_no} missing 'key'"))
                })?;
                query::validate_key(&key)?;
                count_read += 1;
                let (shard, routed_key) = match placement {
                    BulkPlacement::KeyHash => (shard_for_key(&key, shard_count), key),
                    BulkPlacement::ClusterAffinity => {
                        let shard = assign_cluster_shard(
                            schema,
                            trained.as_ref(),
                            &parsed.vector,
                            shard_count,
                        );
                        if shard < start_usize || shard >= end_usize {
                            continue;
                        }
                        let routed = if shard_count <= 1 {
                            key
                        } else {
                            let direct_prefix = format!("s{shard}__");
                            if key.starts_with(&direct_prefix) {
                                key
                            } else {
                                let prefixed = format!("{direct_prefix}{key}");
                                query::validate_key(&prefixed)?;
                                prefixed
                            }
                        };
                        (shard, routed)
                    }
                };
                if shard < start_usize || shard >= end_usize {
                    continue;
                }
                let doc = Document {
                    key: routed_key,
                    vector: parsed.vector,
                    metadata: parsed.metadata,
                    text: parsed.text,
                };
                s3v_format::validate_document(schema, &doc)?;
                on_doc(shard as u16, doc)?;
            }
            Ok(())
        }
    }
}

enum PreExistingState {
    Empty,
    AlreadySeededGen1(ManifestRef),
}

enum ShardIngestSink {
    AlreadySeeded(ManifestRef, u64),
    Direct {
        runs: RunAccumulator,
        reservoir: ReservoirSampler,
    },
    RawSpill(EncryptedStreamWriter),
}

/// Bulk-load shards `[shard_start, shard_end)` of `record` using strictly bounded RAM.
#[allow(clippy::too_many_arguments)]
pub async fn bulk_load_shards(
    store: &dyn BlobStore,
    metadata: &dyn Metadata,
    record: &IndexRecord,
    shard_start: u16,
    shard_end: u16,
    input: &BulkInputSource,
    config: &BulkLoadConfig,
    cpu: Arc<Semaphore>,
    metrics: Arc<Metrics>,
) -> Result<BulkLoadReport> {
    let schema = &record.schema;
    config.validate(schema)?;
    let shard_count = record.shard_count();
    if shard_count == 0 || shard_count > MAX_LOGICAL_SHARDS {
        return Err(Error::Invalid(format!(
            "index shard_count {shard_count} outside 1..={MAX_LOGICAL_SHARDS}"
        )));
    }
    if shard_start >= shard_end || (shard_end as usize) > shard_count {
        return Err(Error::Invalid(format!(
            "invalid half-open shard range [{shard_start}, {shard_end}) for shard_count {shard_count} (max logical shards {MAX_LOGICAL_SHARDS})"
        )));
    }
    if config.placement == BulkPlacement::ClusterAffinity
        && shard_count > 1
        && record.shard_routing != ShardRouting::HashTag
    {
        return Err(Error::Invalid(format!(
            "bulk placement cluster-affinity requires shard_routing hash_tag on multi-shard index '{}' (found {:?})",
            record.name, record.shard_routing
        )));
    }

    let shards = record.effective_shards();
    let assigned_count = (shard_end - shard_start) as usize;
    let mut pre_states = Vec::with_capacity(assigned_count);
    for shard_ord in shard_start..shard_end {
        let shard_id = &shards[shard_ord as usize];
        let snap = metadata.snapshot(shard_id).await?;
        if snap.wal.is_empty() && snap.manifest.is_none() && snap.cursor == 0 {
            pre_states.push(PreExistingState::Empty);
        } else if snap.wal.is_empty()
            && let Some(manifest) = snap.manifest
            && manifest.generation == 1
            && manifest.indexed_through == snap.cursor
            && snap.cursor > 0
        {
            pre_states.push(PreExistingState::AlreadySeededGen1(manifest));
        } else {
            return Err(Error::GenerationConflict);
        }
    }

    let guard = SpillDirGuard::new(config.spill_dir.as_deref())?;
    let (_key, cipher) = new_ephemeral_cipher()?;
    let cipher = Arc::new(cipher);
    let mut next_stream_id = 0u32;

    let res_cap = compute_reservoir_cap(
        config.reservoir_cap,
        config.hierarchical_options,
        schema.dimension,
    );

    let mut sinks: Vec<ShardIngestSink> = Vec::with_capacity(assigned_count);
    for (idx, pre) in pre_states.into_iter().enumerate() {
        let shard_ord = shard_start + idx as u16;
        match pre {
            PreExistingState::AlreadySeededGen1(manifest) => {
                sinks.push(ShardIngestSink::AlreadySeeded(manifest, 0));
            }
            PreExistingState::Empty if assigned_count == 1 => {
                let runs = RunAccumulator::new(
                    guard.path().to_path_buf(),
                    Arc::clone(&cipher),
                    &mut next_stream_id,
                    config.sort_run_bytes,
                );
                let reservoir = ReservoirSampler::new(res_cap, config.seed ^ shard_ord as u64);
                sinks.push(ShardIngestSink::Direct { runs, reservoir });
            }
            PreExistingState::Empty => {
                let stream_id = next_stream_id;
                next_stream_id = next_stream_id
                    .checked_add(1)
                    .ok_or_else(|| Error::Capacity("bulk spill stream id overflow".into()))?;
                let path = guard.path().join(format!("shard_raw_{shard_ord}.spill"));
                sinks.push(ShardIngestSink::RawSpill(EncryptedStreamWriter::new(
                    path,
                    stream_id,
                    Arc::clone(&cipher),
                )));
            }
        }
    }

    stream_input_records(
        input,
        schema,
        shard_count,
        shard_start,
        shard_end,
        config.seed,
        config.placement,
        |shard_ord, doc| {
            let local_idx = (shard_ord - shard_start) as usize;
            match &mut sinks[local_idx] {
                ShardIngestSink::AlreadySeeded(_, count) => {
                    *count += 1;
                    Ok(())
                }
                ShardIngestSink::Direct { runs, reservoir } => {
                    reservoir.observe(&doc.vector);
                    runs.push(doc, &mut next_stream_id)
                }
                ShardIngestSink::RawSpill(writer) => {
                    let versioned = VersionedDocument {
                        sequence: 1,
                        document: doc,
                    };
                    writer.push(&versioned)
                }
            }
        },
    )?;

    let mut results = Vec::with_capacity(assigned_count);
    let mut total_records_loaded = 0u64;
    let budget = BuildPageBudget::new(config.page_budget_bytes, metrics)?;

    for (idx, sink) in sinks.into_iter().enumerate() {
        let shard_ord = shard_start + idx as u16;
        let shard_id = &shards[shard_ord as usize];
        match sink {
            ShardIngestSink::AlreadySeeded(manifest, count) => {
                if count != manifest.indexed_through {
                    return Err(Error::GenerationConflict);
                }
                total_records_loaded += count;
                results.push(BulkShardSeedResult {
                    shard_ordinal: shard_ord,
                    shard_id: shard_id.clone(),
                    records_loaded: count,
                    pages_written: 0,
                    l0_clusters: 0,
                    already_seeded: true,
                    skipped_empty: false,
                    manifest: Some(manifest),
                    l0_centers: None,
                });
            }
            ShardIngestSink::Direct { runs, reservoir } => {
                let res = seed_single_shard(
                    store,
                    metadata,
                    shard_ord,
                    shard_id,
                    schema,
                    config,
                    &budget,
                    &cpu,
                    guard.path(),
                    Arc::clone(&cipher),
                    &mut next_stream_id,
                    runs,
                    reservoir,
                )
                .await?;
                total_records_loaded += res.records_loaded;
                results.push(res);
            }
            ShardIngestSink::RawSpill(writer) => {
                let raw_meta = writer.finish()?;
                let mut runs = RunAccumulator::new(
                    guard.path().to_path_buf(),
                    Arc::clone(&cipher),
                    &mut next_stream_id,
                    config.sort_run_bytes,
                );
                let mut reservoir = ReservoirSampler::new(res_cap, config.seed ^ shard_ord as u64);
                let mut reader = EncryptedStreamReader::open(raw_meta, Arc::clone(&cipher))?;
                let mut frame = Vec::new();
                while reader.next_frame(&mut frame)? {
                    for doc in frame.drain(..) {
                        reservoir.observe(&doc.document.vector);
                        runs.push(doc.document, &mut next_stream_id)?;
                    }
                }
                drop(reader);

                let res = seed_single_shard(
                    store,
                    metadata,
                    shard_ord,
                    shard_id,
                    schema,
                    config,
                    &budget,
                    &cpu,
                    guard.path(),
                    Arc::clone(&cipher),
                    &mut next_stream_id,
                    runs,
                    reservoir,
                )
                .await?;
                total_records_loaded += res.records_loaded;
                results.push(res);
            }
        }
    }

    Ok(BulkLoadReport {
        tenant: record.id.tenant.clone(),
        bucket: record.bucket.clone(),
        index: record.name.clone(),
        shard_start,
        shard_end,
        total_shards: shard_count,
        total_records_loaded,
        shards: results,
        global_read_tree: None,
    })
}

#[allow(clippy::too_many_arguments)]
async fn seed_single_shard(
    store: &dyn BlobStore,
    metadata: &dyn Metadata,
    shard_ordinal: u16,
    shard_id: &IndexId,
    schema: &IndexSchema,
    config: &BulkLoadConfig,
    budget: &BuildPageBudget,
    cpu: &Arc<Semaphore>,
    guard_dir: &Path,
    cipher: Arc<Aes256Gcm>,
    next_stream_id: &mut u32,
    mut runs: RunAccumulator,
    reservoir: ReservoirSampler,
) -> Result<BulkShardSeedResult> {
    enum SortedSource {
        InMem(BTreeMap<String, VersionedDocument>),
        MergedSpill(EncryptedSpillMeta),
    }

    let approx_canonical_bytes = runs.approx_canonical_bytes;
    let (source, unique_count) = if runs.runs.is_empty() {
        let map = std::mem::take(&mut runs.in_mem);
        let len = map.len();
        (SortedSource::InMem(map), len)
    } else {
        runs.flush_run(next_stream_id)?;
        let spilled_runs = std::mem::take(&mut runs.runs);
        let merged_meta = kway_merge_to_single_stream(
            guard_dir,
            Arc::clone(&cipher),
            spilled_runs,
            next_stream_id,
        )?;
        let len = merged_meta.record_count;
        (SortedSource::MergedSpill(merged_meta), len)
    };

    if unique_count == 0 {
        return Ok(BulkShardSeedResult {
            shard_ordinal,
            shard_id: shard_id.clone(),
            records_loaded: 0,
            pages_written: 0,
            l0_clusters: 0,
            already_seeded: false,
            skipped_empty: true,
            manifest: None,
            l0_centers: None,
        });
    }

    let cursor = unique_count as u64;
    let samples = reservoir.finish();
    let train_options = bound_hierarchical_options_for_ram(
        config.hierarchical_options,
        approx_canonical_bytes.max(1),
        schema.dimension,
    );
    let train_schema = schema.clone();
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
    .map_err(|_| Error::Dependency("bulk hierarchical centroid training failed".into()))??;
    let centroids = Arc::new(centroids);

    let prefix = new_prefix(shard_id);
    let raw_l0_count = centroids.l0_centers().len();
    let mut spill_writer = PartitionSpillWriter::new(config.spill_dir.as_deref(), raw_l0_count)?;
    let mut page_streamer =
        PackedPageStreamer::new(store, shard_id, schema, cursor, prefix.clone(), budget)?;

    let mut next_seq = 1u64;
    let mut batch: Vec<VersionedDocument> = Vec::with_capacity(config.batch_size);
    match source {
        SortedSource::InMem(map) => {
            for (_, mut doc) in map {
                doc.sequence = next_seq;
                next_seq += 1;
                page_streamer.push(&doc).await?;
                batch.push(doc);
                if batch.len() >= config.batch_size {
                    assign_and_spill_batch(&centroids, cpu, &mut spill_writer, &mut batch).await?;
                }
            }
        }
        SortedSource::MergedSpill(meta) => {
            let mut reader = EncryptedStreamReader::open(meta, Arc::clone(&cipher))?;
            let mut frame = Vec::new();
            while reader.next_frame(&mut frame)? {
                for mut doc in frame.drain(..) {
                    doc.sequence = next_seq;
                    next_seq += 1;
                    page_streamer.push(&doc).await?;
                    batch.push(doc);
                    if batch.len() >= config.batch_size {
                        assign_and_spill_batch(&centroids, cpu, &mut spill_writer, &mut batch)
                            .await?;
                    }
                }
            }
        }
    }
    if !batch.is_empty() {
        assign_and_spill_batch(&centroids, cpu, &mut spill_writer, &mut batch).await?;
    }

    let (records_pages, record_page_ranges) = page_streamer.finish().await?;
    let page_count = records_pages.len();
    let page_watermarks = vec![cursor; page_count];
    let mut spill_reader = spill_writer.finish_all()?;

    let compact_encoding = config.encoding.compact_encoding();
    let effective_local_rerank = compact_encoding.is_some() && config.local_rerank;
    let effective_columnar_rerank = effective_local_rerank
        .then_some(config.columnar_rerank)
        .flatten();
    let recipe = match compact_encoding {
        Some(CompactEncoding::Int8) => hierarchical_ivf::RECIPE_COMPACT_INT8,
        Some(CompactEncoding::RaBitQ) => hierarchical_ivf::RECIPE_COMPACT_RABITQ,
        Some(CompactEncoding::ExRaBitQ2) => hierarchical_ivf::RECIPE_COMPACT_EXRABITQ2,
        Some(CompactEncoding::ExRaBitQ4) => hierarchical_ivf::RECIPE_COMPACT_EXRABITQ4,
        _ => hierarchical_ivf::RECIPE_F32,
    };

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
        for (l1, doc) in entries {
            let slot = buckets
                .get_mut(l1)
                .ok_or_else(|| corrupt("bulk hierarchical spill L1 ordinal out of bounds"))?;
            slot.push(doc);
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
        if active_buckets.len() > MAX_HIERARCHICAL_L1_PER_L0 {
            return Err(Error::Capacity(
                "hierarchical L1 cluster count exceeds 128".into(),
            ));
        }

        let canonical_owned = if effective_local_rerank {
            None
        } else {
            Some(record_page_ranges.clone())
        };
        let mut clusters = Vec::with_capacity(active_buckets.len());

        // Encode and upload one L1 cluster at a time to keep RAM strictly bounded.
        for (packed_l1, (bucket, center)) in active_buckets
            .into_iter()
            .zip(active_l1_centers.iter())
            .enumerate()
        {
            let enc_id = shard_id.clone();
            let enc_schema = schema.clone();
            let enc_center = center.clone();
            let enc_ranges = canonical_owned.clone();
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
                    local_rerank: effective_local_rerank,
                    columnar_rerank: effective_columnar_rerank,
                    canonical_ranges: enc_ranges.as_deref(),
                };
                encode_l1_cluster(&ctx, &enc_center, bucket)
            })
            .await
            .map_err(|_| Error::Dependency("bulk hierarchical L1 encoding failed".into()))??;

            let posting_count = prepared.posting_pages.len();
            let rerank_count = prepared.rerank_pages.len();
            total_leaf_pages = total_leaf_pages
                .checked_add(posting_count + rerank_count)
                .ok_or_else(|| Error::Capacity("hierarchical total page count overflow".into()))?;
            if total_leaf_pages > MAX_HIERARCHICAL_TOTAL_PAGES {
                return Err(Error::Capacity(
                    "hierarchical total page count exceeds tree manifest limit".into(),
                ));
            }

            enum Slot {
                Posting(usize),
                Rerank(usize),
            }
            let mut posting_slots = vec![None; posting_count];
            let mut rerank_slots = vec![None; rerank_count];
            let mut in_flight = FuturesUnordered::new();

            let uploads = prepared
                .posting_pages
                .into_iter()
                .enumerate()
                .map(|(ord, bytes)| {
                    (
                        Slot::Posting(ord),
                        format!("{prefix}/l1-postings/{packed_l0}/{packed_l1}/{ord}"),
                        bytes,
                    )
                })
                .chain(
                    prepared
                        .rerank_pages
                        .into_iter()
                        .enumerate()
                        .map(|(ord, bytes)| {
                            (
                                Slot::Rerank(ord),
                                format!("{prefix}/l1-rerank/{packed_l0}/{packed_l1}/{ord}"),
                                bytes,
                            )
                        }),
                );

            for (slot, key, payload) in uploads {
                if in_flight.len() >= L1_UPLOAD_WIDTH {
                    let (done_slot, reference) =
                        in_flight.next().await.expect("non-empty L1 upload queue")?;
                    match done_slot {
                        Slot::Posting(ord) => posting_slots[ord] = Some(reference),
                        Slot::Rerank(ord) => rerank_slots[ord] = Some(reference),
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
                    Slot::Posting(ord) => posting_slots[ord] = Some(reference),
                    Slot::Rerank(ord) => rerank_slots[ord] = Some(reference),
                }
            }

            let pages = posting_slots
                .into_iter()
                .map(|s| s.ok_or_else(|| Error::Dependency("missing L1 posting upload".into())))
                .collect::<Result<Vec<_>>>()?;
            let rerank_pages = rerank_slots
                .into_iter()
                .map(|s| s.ok_or_else(|| Error::Dependency("missing L1 rerank upload".into())))
                .collect::<Result<Vec<_>>>()?;
            clusters.push(centroid_blocks::Cluster {
                center: Vec::new(),
                pages,
                encoding: compact_encoding,
                rerank_pages,
                filter_terms: prepared.filter_terms,
                filter_hints: Some(prepared.filter_hints),
            });
        }

        let l1_centers = upload_center_objects(
            store,
            &format!("{prefix}/l1-centers/{packed_l0}"),
            &active_l1_centers,
            schema.dimension,
        )
        .await?;

        let mut partition_dir = hierarchical_ivf::L1PartitionDir {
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
        l1_partition_refs.push(dir_ref);
    }

    if active_l0_centers.is_empty() || active_l0_centers.len() > MAX_HIERARCHICAL_L0_CLUSTERS {
        return Err(Error::Corrupt(
            "bulk hierarchical IVF produced invalid L0 partition count".into(),
        ));
    }

    let l0_centers_refs = upload_center_objects(
        store,
        &format!("{prefix}/l0-centers"),
        &active_l0_centers,
        schema.dimension,
    )
    .await?;

    let l0_clusters = active_l0_centers.len();
    let dir = hierarchical_ivf::HierarchicalIvfDirectory {
        recipe,
        training: train_options,
        l0_centers: l0_centers_refs,
        l0_count: l0_clusters,
        l1_partitions: l1_partition_refs,
        center_f32: true,
        compact_encoding,
        local_rerank: effective_local_rerank,
        columnar_rerank: effective_columnar_rerank,
    };
    dir.validate(shard_id, &prefix, schema, false)?;

    const MAX_SHARD_REP_SAMPLES: usize = 64;
    let sampled_l0_f32: Vec<Vec<f32>> = if active_l0_centers.len() <= MAX_SHARD_REP_SAMPLES {
        active_l0_centers
            .iter()
            .map(|c| c.iter().map(|&v| v as f32).collect())
            .collect()
    } else {
        (0..MAX_SHARD_REP_SAMPLES)
            .map(|i| {
                let idx = (i * active_l0_centers.len()) / MAX_SHARD_REP_SAMPLES;
                active_l0_centers[idx].iter().map(|&v| v as f32).collect()
            })
            .collect()
    };

    let mut checkpoint = Checkpoint {
        format_version: TREE_MANIFEST_VERSION,
        index: shard_id.clone(),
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
        hierarchical_ivf: Some(dir),
        delta_segments: None,
        l0_centers_cache: Some(active_l0_centers),
    };

    validate_checkpoint(&checkpoint, shard_id, schema, cursor, &prefix)?;
    tree_manifest::emit_tree_directory_chunks(store, &prefix, &mut checkpoint).await?;
    tree_manifest::validate_root_shape(&checkpoint, shard_id, schema, cursor, &prefix)?;
    let manifest_bytes = encode_manifest_within_limit(&mut checkpoint)?;
    let manifest_key = format!("{prefix}/manifest");
    let manifest_obj = store
        .put(&manifest_key, Bytes::from(manifest_bytes))
        .await?;
    checked_reference(&manifest_obj, &manifest_key)?;

    let writer = metadata
        .claim_writer(shard_id, &config.writer_owner)
        .await?;
    let proposed = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: cursor,
        object: manifest_obj,
    };
    match metadata
        .seed_bulk_manifest(SeedBulkManifestRequest {
            id: shard_id,
            writer: &writer,
            manifest: &proposed,
        })
        .await
    {
        Ok(seeded) => Ok(BulkShardSeedResult {
            shard_ordinal,
            shard_id: shard_id.clone(),
            records_loaded: cursor,
            pages_written: page_count,
            l0_clusters,
            already_seeded: false,
            skipped_empty: false,
            manifest: Some(seeded),
            l0_centers: Some(sampled_l0_f32),
        }),
        Err(Error::GenerationConflict) => {
            let snap = metadata.snapshot(shard_id).await?;
            if snap.wal.is_empty()
                && let Some(existing) = snap.manifest
                && existing.generation == 1
                && existing.indexed_through == cursor
                && snap.cursor == cursor
            {
                Ok(BulkShardSeedResult {
                    shard_ordinal,
                    shard_id: shard_id.clone(),
                    records_loaded: cursor,
                    pages_written: 0,
                    l0_clusters,
                    already_seeded: true,
                    skipped_empty: false,
                    manifest: Some(existing),
                    l0_centers: None,
                })
            } else {
                Err(Error::GenerationConflict)
            }
        }
        Err(err) => Err(err),
    }
}

async fn assign_and_spill_batch(
    centroids: &Arc<HierarchicalCentroids>,
    cpu: &Arc<Semaphore>,
    spill_writer: &mut PartitionSpillWriter,
    batch: &mut Vec<VersionedDocument>,
) -> Result<()> {
    let taken = std::mem::take(batch);
    let batch_centroids = Arc::clone(centroids);
    let permit = cpu
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| Error::Dependency("CPU semaphore closed".into()))?;
    let assigned = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        taken
            .into_iter()
            .map(|doc| {
                let l0 = batch_centroids.assign_l0(&doc.document.vector);
                let l1 = batch_centroids.assign_l1(l0, &doc.document.vector);
                (l0, l1, doc)
            })
            .collect::<Vec<_>>()
    })
    .await
    .map_err(|_| Error::Dependency("bulk hierarchical spill assignment failed".into()))?;
    for (l0, l1, doc) in assigned {
        spill_writer.push(l0, l1, &doc)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::{Catalog, MemoryCatalog},
        metadata::object::ObjectMetadata,
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use s3v_query::snapshot::ProtectedCheckpointFactory;

    #[test]
    fn reservoir_cap_and_centroid_budget_stay_bounded_up_to_4096_dim() {
        let opts = HierarchicalTrainingOptions::default();
        let cap_16 = compute_reservoir_cap(DEFAULT_BULK_RESERVOIR_CAP, opts, 16);
        assert_eq!(cap_16, DEFAULT_BULK_RESERVOIR_CAP);

        let cap_4096 = compute_reservoir_cap(DEFAULT_BULK_RESERVOIR_CAP, opts, 4096);
        // 64 MiB / (4096 * 12) = 1365 samples -> ~67 MiB combined f32+f64.
        assert!(cap_4096 >= opts.l0_clusters);
        assert!(cap_4096 * 4096 * 12 <= MAX_RESERVOIR_AND_TRAIN_BYTES + 4096 * 12);

        let bounded = bound_hierarchical_options_for_ram(opts, 64 * 1024 * 1024 * 1024, 4096);
        assert!(
            bounded.l0_clusters * bounded.l1_per_l0 * 4096 * size_of::<f64>()
                <= MAX_CENTROID_TABLE_BYTES
        );
    }

    #[test]
    fn input_source_and_encoding_parsers_validate_edge_cases() {
        assert_eq!(BulkEncoding::parse("rabitq").unwrap(), BulkEncoding::RaBitQ);
        assert_eq!(BulkEncoding::parse("INT8").unwrap(), BulkEncoding::Int8);
        assert_eq!(BulkEncoding::parse("f32").unwrap(), BulkEncoding::F32);
        assert!(BulkEncoding::parse("one-bit").is_err());

        assert!(matches!(
            BulkInputSource::parse("synthetic", Some(100)).unwrap(),
            BulkInputSource::Synthetic { count: 100 }
        ));
        assert!(BulkInputSource::parse("synthetic", None).is_err());
        assert!(BulkInputSource::parse("synthetic", Some(0)).is_err());
        assert!(BulkInputSource::parse("fvecs:", None).is_err());
        assert!(BulkInputSource::parse("jsonl:", None).is_err());
        assert!(BulkInputSource::parse("parquet:/tmp/a", None).is_err());
    }

    #[tokio::test]
    async fn external_merge_sort_spill_deduplicates_and_cleans_up_temp_dir() {
        let backend = Arc::new(InMemory::new());
        let store = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let metadata =
            Arc::new(ObjectMetadata::new(backend.clone(), "bulk-spill-unit", None).unwrap());
        let catalog = MemoryCatalog::new(metadata.clone());
        let tenant = "tenant-unit";
        let bucket = "bucket-unit";
        catalog.create_bucket(tenant, bucket).await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 32,
            metric: Metric::Cosine,
        };
        let record = catalog
            .create_sharded_index(tenant, bucket, "idx-unit", &schema, Vec::new(), 2)
            .await
            .unwrap();

        let tmp = tempfile::TempDir::new().unwrap();
        let jsonl_path = tmp.path().join("unsorted_dups.jsonl");
        let mut lines = String::new();
        // Write 300 unsorted records plus duplicates to force multiple small sorted runs.
        for i in (0..300usize).rev() {
            let v = generate_synthetic_vector(7, i, 32, Metric::Cosine);
            lines.push_str(&format!(
                "{{\"key\":\"k-{i:04}\",\"vector\":{},\"metadata\":{{\"rev\":1}}}}\n",
                serde_json::to_string(&v).unwrap()
            ));
        }
        // Overwrite k-0005 with a newer value.
        let v_new = generate_synthetic_vector(99, 5, 32, Metric::Cosine);
        lines.push_str(&format!(
            "{{\"key\":\"k-0005\",\"vector\":{},\"metadata\":{{\"rev\":2}}}}\n",
            serde_json::to_string(&v_new).unwrap()
        ));
        std::fs::write(&jsonl_path, lines).unwrap();

        let spill_root = tmp.path().join("spill");
        let cfg = BulkLoadConfig {
            encoding: BulkEncoding::RaBitQ,
            local_rerank: true,
            sort_run_bytes: 8 * 1024, // Force dozens of sorted runs to exercise k-way merge.
            spill_dir: Some(spill_root.clone()),
            ..BulkLoadConfig::default()
        };
        let report = bulk_load_shards(
            store.as_ref(),
            metadata.as_ref(),
            &record,
            0,
            2,
            &BulkInputSource::Jsonl {
                path: jsonl_path,
                max_records: None,
            },
            &cfg,
            Arc::new(Semaphore::new(2)),
            Arc::new(Metrics::default()),
        )
        .await
        .unwrap();

        assert_eq!(report.total_records_loaded, 300);
        assert_eq!(std::fs::read_dir(&spill_root).unwrap().count(), 0);

        // Verify shard 0/1 contain valid Format-16 checkpoints and updated k-0005.
        let target_shard = shard_for_key("k-0005", 2);
        let target_id = &record.effective_shards()[target_shard];
        let snap = metadata.snapshot(target_id).await.unwrap();
        let manifest = snap.manifest.unwrap();
        assert_eq!(manifest.generation, 1);
        let (docs, _) = super::super::load_checkpoint(
            store.as_ref(),
            target_id,
            &schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap();
        assert_eq!(
            docs["k-0005"].document.metadata["rev"],
            serde_json::json!(2)
        );

        let query_store = crate::storage::query::RootQueryStore::new(store.as_ref());
        let view = super::super::protected_view::RootCheckpointFactory
            .open_view(&query_store, target_id, &schema, &manifest)
            .await
            .unwrap();
        assert_eq!(view.compact_encoding(), Some(s3v_index::Encoding::RaBitQ));
    }

    #[tokio::test]
    async fn bulk_load_supports_dim_4096_and_canonical_rerank_mode() {
        let backend = Arc::new(InMemory::new());
        let store = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let metadata =
            Arc::new(ObjectMetadata::new(backend.clone(), "bulk-4096-unit", None).unwrap());
        let catalog = MemoryCatalog::new(metadata.clone());
        let tenant = "tenant-4096";
        let bucket = "bucket-4096";
        catalog.create_bucket(tenant, bucket).await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: s3v_format::MAX_DIMENSION,
            metric: Metric::Cosine,
        };
        let record = catalog
            .create_index(tenant, bucket, "idx-4096", &schema)
            .await
            .unwrap();

        let cfg = BulkLoadConfig {
            encoding: BulkEncoding::RaBitQ,
            local_rerank: false,
            seed: 123,
            batch_size: 16,
            ..BulkLoadConfig::default()
        };
        let report = bulk_load_shards(
            store.as_ref(),
            metadata.as_ref(),
            &record,
            0,
            1,
            &BulkInputSource::Synthetic { count: 24 },
            &cfg,
            Arc::new(Semaphore::new(2)),
            Arc::new(Metrics::default()),
        )
        .await
        .unwrap();
        assert_eq!(report.total_records_loaded, 24);
        let m = report.shards[0].manifest.as_ref().unwrap();
        let refs = super::super::checkpoint_references(
            store.as_ref(),
            &record.id,
            &schema,
            m.indexed_through,
            &m.object,
        )
        .await
        .unwrap();
        assert!(refs.iter().any(|r| r.key.contains("/l1-postings/")));
        assert!(!refs.iter().any(|r| r.key.contains("/l1-rerank/")));
    }

    #[test]
    fn stack_synthetic_key_formatter_matches_std_format() {
        let mut buf = [0u8; 48];
        for seed in [0_u64, 2026, u64::MAX] {
            for idx in [0usize, 1, 99, 1_000_000_000_000] {
                let len = format_synthetic_key_buf(&mut buf, seed, idx);
                let got = std::str::from_utf8(&buf[..len]).unwrap();
                assert_eq!(got, format!("bulk-{seed:016x}-{idx:012}"));
            }
        }
    }

    #[tokio::test]
    async fn cluster_affinity_requires_hash_tag_and_routes_only_assigned_shards() {
        let backend = Arc::new(InMemory::new());
        let store = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let metadata =
            Arc::new(ObjectMetadata::new(backend.clone(), "cluster-aff-unit", None).unwrap());
        let catalog = MemoryCatalog::new(metadata.clone());
        let tenant = "tenant-aff";
        let bucket = "bucket-aff";
        catalog.create_bucket(tenant, bucket).await.unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 16,
            metric: Metric::Cosine,
        };
        let key_hash_record = catalog
            .create_sharded_index(tenant, bucket, "idx-kh", &schema, vec![], 4)
            .await
            .unwrap();

        let aff_cfg = BulkLoadConfig {
            placement: BulkPlacement::ClusterAffinity,
            seed: 77,
            batch_size: 16,
            ..BulkLoadConfig::default()
        };
        let err = bulk_load_shards(
            store.as_ref(),
            metadata.as_ref(),
            &key_hash_record,
            0,
            4,
            &BulkInputSource::Synthetic { count: 40 },
            &aff_cfg,
            Arc::new(Semaphore::new(2)),
            Arc::new(Metrics::default()),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));

        let ht_record = catalog
            .create_sharded_index_with_routing(
                tenant,
                bucket,
                "idx-ht",
                &schema,
                vec![],
                4,
                ShardRouting::HashTag,
            )
            .await
            .unwrap();
        let report = bulk_load_shards(
            store.as_ref(),
            metadata.as_ref(),
            &ht_record,
            1,
            3,
            &BulkInputSource::Synthetic { count: 40 },
            &aff_cfg,
            Arc::new(Semaphore::new(2)),
            Arc::new(Metrics::default()),
        )
        .await
        .unwrap();
        assert_eq!(report.total_records_loaded, 20);
        assert_eq!(report.shards.len(), 2);
        for res in &report.shards {
            assert_eq!(res.records_loaded, 10);
            assert!(res.l0_centers.as_ref().is_some_and(|c| !c.is_empty()));
            let m = res.manifest.as_ref().unwrap();
            let (docs, _) = super::super::load_checkpoint(
                store.as_ref(),
                &res.shard_id,
                &schema,
                m.indexed_through,
                &m.object,
            )
            .await
            .unwrap();
            assert_eq!(docs.len(), 10);
            let prefix = format!("s{}__", res.shard_ordinal);
            for k in docs.keys() {
                assert!(k.starts_with(&prefix), "unexpected key {k}");
                assert_eq!(
                    s3v_format::sharding::shard_for_key_with_routing(k, 4, ShardRouting::HashTag),
                    res.shard_ordinal as usize
                );
            }
        }
    }
}
