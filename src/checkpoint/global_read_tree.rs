//! Decoupled Global 2-Level Centroid Read Tree (`L0` coarse shard router)
//! for `K`-shard logical indexes (`v1/tenants/{tenant}/global-trees/...`).
use super::{
    MAX_BATCH_BYTES, RecordSelection, checked_reference, corrupt, decode, fetch_refs_bounded,
    read_manifest, read_record_pages,
};
use crate::{
    Error, Result,
    metadata::Metadata,
    model::{IndexId, IndexSchema, Metric, Mutation, ObjectRef, Snapshot},
    storage::BlobStore,
};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream::FuturesOrdered};
#[cfg(test)]
use s3v_format::INLINE_SHARD_BITSET_BITS;
use s3v_format::{
    MAX_LOGICAL_SHARDS, ShardBitSet,
    layout::{
        MAX_GLOBAL_TREE_SHARD_REP_OBJECTS, MAX_HIERARCHICAL_L0_CENTER_OBJECTS,
        MAX_HIERARCHICAL_L0_CLUSTERS, MAX_SCALED_FLAT_DIMENSION,
    },
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{Cursor, Read},
    time::{SystemTime, UNIX_EPOCH},
};

pub const GLOBAL_READ_TREE_FORMAT_VERSION: u32 = 1;
pub const MAX_GLOBAL_READ_TREE_L0_CLUSTERS: usize = MAX_HIERARCHICAL_L0_CLUSTERS;
pub const DEFAULT_GLOBAL_TREE_L0_CLUSTERS: usize = 64;
pub const DEFAULT_GLOBAL_TREE_MULTI_ASSIGN: usize = 2;

const SHARD_SAMPLE_CONCURRENCY: usize = 16;
const MAX_SAMPLES_PER_SHARD: usize = 64;
const MAX_GLOBAL_TRAIN_SAMPLES: usize = 32_768;
const GLOBAL_TREE_MANIFEST_ZSTD_MAGIC: &[u8; 5] = b"S3GM\x01";
const GLOBAL_TREE_MANIFEST_ZSTD_HEADER_BYTES: usize =
    GLOBAL_TREE_MANIFEST_ZSTD_MAGIC.len() + size_of::<u32>();
const MAX_GLOBAL_TREE_MANIFEST_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;
const GLOBAL_TREE_MANIFEST_ZSTD_LEVEL: i32 = 3;

fn encode_global_tree_manifest(manifest: &GlobalReadTreeManifest) -> Result<Bytes> {
    let encoded = serde_json::to_vec(manifest)?;
    if encoded.len() <= MAX_BATCH_BYTES {
        return Ok(Bytes::from(encoded));
    }
    if encoded.len() > MAX_GLOBAL_TREE_MANIFEST_UNCOMPRESSED_BYTES {
        return Err(Error::Capacity(
            "global read tree manifest exceeds maximum uncompressed size".into(),
        ));
    }
    let uncompressed_len = u32::try_from(encoded.len()).map_err(|_| {
        Error::Capacity("global read tree manifest exceeds maximum framing length".into())
    })?;
    let compressed = zstd::bulk::compress(&encoded, GLOBAL_TREE_MANIFEST_ZSTD_LEVEL)
        .map_err(|_| corrupt("global read tree manifest compression failed"))?;
    let mut framed = Vec::with_capacity(GLOBAL_TREE_MANIFEST_ZSTD_HEADER_BYTES + compressed.len());
    framed.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
    framed.extend_from_slice(&uncompressed_len.to_le_bytes());
    framed.extend_from_slice(&compressed);
    if framed.len() > MAX_BATCH_BYTES {
        return Err(Error::Capacity(
            "global read tree manifest exceeds 1 MiB object limit".into(),
        ));
    }
    Ok(Bytes::from(framed))
}

fn decode_global_tree_manifest(bytes: &[u8]) -> Result<GlobalReadTreeManifest> {
    if bytes.len() > MAX_BATCH_BYTES {
        return Err(corrupt("payload exceeds 1 MiB"));
    }
    if bytes.starts_with(b"{") {
        return serde_json::from_slice(bytes)
            .map_err(|_| corrupt("invalid global read tree manifest JSON encoding"));
    }
    if bytes.starts_with(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC) {
        if bytes.len() <= GLOBAL_TREE_MANIFEST_ZSTD_HEADER_BYTES {
            return Err(corrupt(
                "truncated global read tree manifest framing header",
            ));
        }
        let len_bytes: [u8; 4] = bytes
            [GLOBAL_TREE_MANIFEST_ZSTD_MAGIC.len()..GLOBAL_TREE_MANIFEST_ZSTD_HEADER_BYTES]
            .try_into()
            .map_err(|_| corrupt("invalid global read tree manifest framing length"))?;
        let uncompressed_len = u32::from_le_bytes(len_bytes) as usize;
        if uncompressed_len == 0 || uncompressed_len > MAX_GLOBAL_TREE_MANIFEST_UNCOMPRESSED_BYTES {
            return Err(corrupt(
                "global read tree manifest uncompressed length invalid",
            ));
        }
        let compressed = &bytes[GLOBAL_TREE_MANIFEST_ZSTD_HEADER_BYTES..];
        let decoder = zstd::stream::read::Decoder::new(Cursor::new(compressed))
            .map_err(|_| corrupt("invalid global read tree manifest zstd stream"))?
            .single_frame();
        let mut decompressed = Vec::with_capacity(uncompressed_len);
        let mut limited = decoder.take((uncompressed_len + 1) as u64);
        limited
            .read_to_end(&mut decompressed)
            .map_err(|_| corrupt("corrupt global read tree manifest zstd payload"))?;
        if decompressed.len() != uncompressed_len || !decompressed.starts_with(b"{") {
            return Err(corrupt(
                "global read tree manifest decompressed payload mismatch",
            ));
        }
        let mut reader = limited.into_inner().finish();
        let mut trailing = [0u8; 1];
        if reader
            .read(&mut trailing)
            .map_err(|_| corrupt("invalid trailing global read tree manifest zstd bytes"))?
            != 0
        {
            return Err(corrupt(
                "trailing bytes after global read tree manifest zstd frame",
            ));
        }
        return serde_json::from_slice(&decompressed)
            .map_err(|_| corrupt("invalid global read tree manifest JSON encoding"));
    }
    Err(corrupt("invalid global read tree manifest framing"))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalReadTreeManifest {
    pub format_version: u32,
    pub tenant: String,
    pub logical_index: String,
    pub shard_count: usize,
    pub shard_ids: Vec<IndexId>,
    pub l0_count: usize,
    pub l0_centers: Vec<ObjectRef>,
    pub coarse_shard_routing: Vec<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_manifest_digests: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_rep_counts: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_rep_objects: Vec<ObjectRef>,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalReadTreeHead {
    pub tree_uuid: String,
    pub manifest: ObjectRef,
    pub shard_count: usize,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_assign: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoadedGlobalReadTree {
    pub manifest: GlobalReadTreeManifest,
    pub l0_centers: Vec<Vec<f64>>,
    pub l0_centers_f32: Option<s3v_index::FlatCentersF32>,
}

pub const DEFAULT_ROUTE_DISTANCE_RATIO: f64 = 1.6;

impl LoadedGlobalReadTree {
    fn l0_count(&self) -> usize {
        self.l0_centers_f32
            .as_ref()
            .map_or(self.l0_centers.len(), s3v_index::FlatCentersF32::len)
    }
}

enum RankedL0Groups {
    F32(Vec<(usize, f32)>),
    F64(Vec<(usize, f64)>),
}

impl RankedL0Groups {
    fn best_dist(&self) -> Option<f64> {
        match self {
            Self::F32(rows) => rows.first().map(|&(_, dist)| f64::from(dist)),
            Self::F64(rows) => rows.first().map(|&(_, dist)| dist),
        }
    }
}

impl LoadedGlobalReadTree {
    /// Score global coarse `L0` centroids against `query` in RAM and collect the
    /// union of `coarse_shard_routing[g]` in ascending centroid distance order
    /// until `max_shards` unique shard ordinals are gathered, applying adaptive
    /// distance-ratio pruning past bounded min-probes so separated clusters
    /// avoid tail-shard fanout while tight clusters preserve recall.
    pub fn route_shards(&self, metric: Metric, query: &[f32], max_shards: usize) -> Vec<usize> {
        self.route_shards_with_ratio(metric, query, max_shards, DEFAULT_ROUTE_DISTANCE_RATIO)
    }

    /// Adaptive distance-ratio variant of [`Self::route_shards`]; pass
    /// `f64::INFINITY` to disable pruning and always fill up to `max_shards`.
    pub fn route_shards_with_ratio(
        &self,
        metric: Metric,
        query: &[f32],
        max_shards: usize,
        distance_ratio: f64,
    ) -> Vec<usize> {
        self.route_shards_with_filter(metric, query, max_shards, distance_ratio, |_| true)
    }

    /// Filter-aware variant of [`Self::route_shards_with_ratio`]; only shards where
    /// `allow_shard(shard_idx)` returns `true` count toward `max_shards`. When
    /// `distance_ratio` is non-finite and fewer than `max_shards` eligible shards were
    /// found in `coarse_shard_routing`, falls back in ascending ordinal order across
    /// remaining eligible shards so no uncovered eligible shard is dropped.
    pub fn route_shards_with_filter(
        &self,
        metric: Metric,
        query: &[f32],
        max_shards: usize,
        distance_ratio: f64,
        mut allow_shard: impl FnMut(usize) -> bool,
    ) -> Vec<usize> {
        let shard_count = self.manifest.shard_count;
        let l0_count = self.l0_count();
        if max_shards == 0 || shard_count == 0 || l0_count == 0 {
            return Vec::new();
        }
        let cap = max_shards.min(shard_count);
        let top_l0_bound = (cap * 4).max(16).min(l0_count);
        let ranked = self.rank_l0_groups(metric, query, top_l0_bound);
        let Some(best_dist) = ranked.best_dist() else {
            return Vec::new();
        };
        let min_probes = if cap >= 4 { 2 } else { 1 };
        let cutoff = if distance_ratio.is_finite() && distance_ratio >= 1.0 && best_dist.is_finite()
        {
            Some(if best_dist <= 1e-6 {
                1e-4 * distance_ratio
            } else {
                best_dist * distance_ratio
            })
        } else {
            None
        };
        let mut seen = ShardBitSet::new(shard_count);
        let mut out = if let Some(out) = self.collect_ranked_shards(
            &ranked,
            cap,
            min_probes,
            cutoff,
            &mut seen,
            &mut allow_shard,
        ) {
            out
        } else if top_l0_bound < l0_count {
            // Only if partial top_l0_bound had high shard overlap (or filtered pruning) and did
            // not hit cap or cutoff, rank all remaining L0 centroids cleanly.
            let full = self.rank_l0_groups(metric, query, l0_count);
            seen = ShardBitSet::new(shard_count);
            self.collect_ranked_shards(&full, cap, min_probes, cutoff, &mut seen, &mut allow_shard)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if cutoff.is_none() && out.len() < cap {
            for shard_idx in 0..shard_count {
                if seen.insert(shard_idx) && allow_shard(shard_idx) {
                    out.push(shard_idx);
                    if out.len() == cap {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Return all shards not in `already_probed`, ordered by descending `GlobalReadTree`
    /// centroid proximity, followed deterministically by any uncovered shard ordinals in ascending order.
    pub fn route_remaining_shards(
        &self,
        metric: Metric,
        query: &[f32],
        already_probed: &[usize],
    ) -> Vec<usize> {
        self.route_remaining_shards_with_distances(metric, query, already_probed)
            .into_iter()
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Return all shards not in `already_probed` paired with their minimum `L0` centroid
    /// distance in ascending proximity order, followed deterministically by any uncovered shard
    /// ordinals in ascending order with `f64::INFINITY`.
    pub fn route_remaining_shards_with_distances(
        &self,
        metric: Metric,
        query: &[f32],
        already_probed: &[usize],
    ) -> Vec<(usize, f64)> {
        let shard_count = self.manifest.shard_count;
        if shard_count == 0 {
            return Vec::new();
        }
        let mut seen = ShardBitSet::new(shard_count);
        for &idx in already_probed {
            seen.insert(idx);
        }
        let mut remaining =
            Vec::with_capacity(shard_count.saturating_sub(already_probed.len().min(shard_count)));
        let l0_count = self.l0_count();
        if l0_count > 0 {
            let ranked = self.rank_l0_groups(metric, query, l0_count);
            match ranked {
                RankedL0Groups::F32(rows) => {
                    self.collect_remaining_with_distances(
                        &rows,
                        shard_count,
                        &mut seen,
                        &mut remaining,
                    );
                }
                RankedL0Groups::F64(rows) => {
                    self.collect_remaining_with_distances(
                        &rows,
                        shard_count,
                        &mut seen,
                        &mut remaining,
                    );
                }
            }
        }
        for idx in 0..shard_count {
            if seen.insert(idx) {
                remaining.push((idx, f64::INFINITY));
            }
        }
        remaining
    }

    fn collect_remaining_with_distances<D: Copy + Into<f64>>(
        &self,
        ranked: &[(usize, D)],
        shard_count: usize,
        seen: &mut ShardBitSet,
        remaining: &mut Vec<(usize, f64)>,
    ) {
        for &(group, dist) in ranked {
            let dist = dist.into();
            let Some(shards) = self.manifest.coarse_shard_routing.get(group) else {
                continue;
            };
            for &shard_idx in shards {
                if shard_idx < shard_count && seen.insert(shard_idx) {
                    remaining.push((shard_idx, dist));
                }
            }
        }
    }

    fn rank_l0_groups(&self, metric: Metric, query: &[f32], top_k: usize) -> RankedL0Groups {
        if let Some(flat) = self.l0_centers_f32.as_ref() {
            let limit = top_k.min(flat.len());
            if let Some(rows) = flat.rank_with_distances(metric, query, limit) {
                return RankedL0Groups::F32(rows);
            }
            return RankedL0Groups::F64(
                flat.rank_f64_fallback_with_distances(metric, query, limit),
            );
        }
        RankedL0Groups::F64(s3v_index::rank_centers_with_distances(
            metric,
            &self.l0_centers,
            query,
            top_k,
        ))
    }

    fn collect_ranked_shards(
        &self,
        ranked: &RankedL0Groups,
        cap: usize,
        min_probes: usize,
        cutoff: Option<f64>,
        seen: &mut ShardBitSet,
        allow_shard: &mut impl FnMut(usize) -> bool,
    ) -> Option<Vec<usize>> {
        match ranked {
            RankedL0Groups::F32(rows) => {
                self.collect_routed_shards(rows, cap, min_probes, cutoff, seen, allow_shard)
            }
            RankedL0Groups::F64(rows) => {
                self.collect_routed_shards(rows, cap, min_probes, cutoff, seen, allow_shard)
            }
        }
    }

    fn collect_routed_shards<D: Copy + Into<f64>>(
        &self,
        ranked: &[(usize, D)],
        cap: usize,
        min_probes: usize,
        cutoff: Option<f64>,
        seen: &mut ShardBitSet,
        allow_shard: &mut impl FnMut(usize) -> bool,
    ) -> Option<Vec<usize>> {
        let shard_count = seen.len();
        let mut out = Vec::with_capacity(cap);
        for &(group, dist) in ranked {
            let dist = dist.into();
            if out.len() >= min_probes
                && let Some(limit) = cutoff
                && dist > limit
            {
                return Some(out);
            }
            let Some(shards) = self.manifest.coarse_shard_routing.get(group) else {
                continue;
            };
            for &shard_idx in shards {
                if shard_idx < shard_count && seen.insert(shard_idx) && allow_shard(shard_idx) {
                    out.push(shard_idx);
                    if out.len() == cap {
                        return Some(out);
                    }
                }
            }
        }
        if ranked.len() >= self.l0_count() {
            Some(out)
        } else {
            None
        }
    }
}

fn now_epoch_ms() -> Result<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .ok_or_else(|| Error::Dependency("system clock unavailable".into()))
}

fn expected_center_counts(count: usize, dimension: usize) -> Result<Vec<usize>> {
    let total = count
        .checked_mul(dimension)
        .ok_or_else(|| corrupt("global read tree center element overflow"))?;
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
        .ok_or_else(|| Error::Capacity("global read tree center byte overflow".into()))?;
    let mut encoded = Vec::with_capacity(total_bytes);
    for center in centers {
        if center.len() != dimension {
            return Err(corrupt("global read tree center dimension mismatch"));
        }
        for &coordinate in center {
            let narrowed = coordinate as f32;
            if !coordinate.is_finite() || !narrowed.is_finite() {
                return Err(corrupt("invalid global read tree center coordinate"));
            }
            encoded.extend_from_slice(&narrowed.to_le_bytes());
        }
    }
    Ok(encoded)
}

async fn upload_chunked_bytes(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    raw: Bytes,
) -> Result<Vec<ObjectRef>> {
    let total = raw.len();
    futures::stream::iter((0..total).step_by(MAX_BATCH_BYTES).enumerate().map(
        |(ordinal, start)| {
            let slice = raw.slice(start..(start + MAX_BATCH_BYTES).min(total));
            (ordinal, slice)
        },
    ))
    .map(|(ordinal, slice)| async move {
        let key = format!("{key_prefix}/{ordinal}");
        let reference = blobs.put(&key, slice).await?;
        checked_reference(&reference, &key)?;
        Ok::<_, Error>(reference)
    })
    .buffered(SHARD_SAMPLE_CONCURRENCY)
    .try_collect()
    .await
}

async fn upload_center_chunks(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    centers: &[Vec<f64>],
    dimension: usize,
) -> Result<Vec<ObjectRef>> {
    let raw = Bytes::from(encode_centers_f32(centers, dimension)?);
    upload_chunked_bytes(blobs, key_prefix, raw).await
}

struct ShardRepChunkDecoder<'a> {
    dimension: usize,
    counts: &'a [u32],
    out: Vec<(String, Vec<Vec<f32>>)>,
    shard_idx: usize,
    current_vec: Vec<f32>,
    pending_f32: [u8; 4],
    pending_len: usize,
}

impl<'a> ShardRepChunkDecoder<'a> {
    fn new(manifest: &'a GlobalReadTreeManifest, dimension: usize) -> Self {
        let mut out = Vec::with_capacity(manifest.shard_count);
        for (digest, &count) in manifest
            .shard_manifest_digests
            .iter()
            .zip(manifest.shard_rep_counts.iter())
        {
            out.push((
                digest.clone(),
                Vec::with_capacity((count as usize).min(MAX_SAMPLES_PER_SHARD)),
            ));
        }
        let mut decoder = Self {
            dimension,
            counts: &manifest.shard_rep_counts,
            out,
            shard_idx: 0,
            current_vec: Vec::with_capacity(dimension),
            pending_f32: [0u8; 4],
            pending_len: 0,
        };
        decoder.advance_completed_shards();
        decoder
    }

    fn advance_completed_shards(&mut self) {
        while self.shard_idx < self.counts.len()
            && self.out[self.shard_idx].1.len() >= self.counts[self.shard_idx] as usize
        {
            self.shard_idx += 1;
        }
    }

    fn push_coordinate(&mut self, value: f32) -> Result<()> {
        if !value.is_finite() {
            return Err(corrupt("invalid cached global shard rep coordinate"));
        }
        if self.shard_idx >= self.counts.len() {
            return Err(corrupt("global read tree shard rep trailing coordinate"));
        }
        self.current_vec.push(value);
        if self.current_vec.len() == self.dimension {
            let completed =
                std::mem::replace(&mut self.current_vec, Vec::with_capacity(self.dimension));
            self.out[self.shard_idx].1.push(completed);
            self.advance_completed_shards();
        }
        Ok(())
    }

    fn push_chunk(&mut self, payload: &[u8]) -> Result<()> {
        let mut slice = payload;
        if self.pending_len > 0 {
            let needed = size_of::<f32>() - self.pending_len;
            if slice.len() < needed {
                self.pending_f32[self.pending_len..self.pending_len + slice.len()]
                    .copy_from_slice(slice);
                self.pending_len += slice.len();
                return Ok(());
            }
            self.pending_f32[self.pending_len..].copy_from_slice(&slice[..needed]);
            self.pending_len = 0;
            slice = &slice[needed..];
            self.push_coordinate(f32::from_le_bytes(self.pending_f32))?;
        }

        let mut chunks = slice.chunks_exact(size_of::<f32>());
        for bytes in &mut chunks {
            let value = f32::from_le_bytes(bytes.try_into().expect("4 bytes"));
            self.push_coordinate(value)?;
        }
        let remainder = chunks.remainder();
        if !remainder.is_empty() {
            self.pending_f32[..remainder.len()].copy_from_slice(remainder);
            self.pending_len = remainder.len();
        }
        Ok(())
    }

    fn finish(self) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
        if self.pending_len != 0
            || !self.current_vec.is_empty()
            || self.shard_idx != self.counts.len()
        {
            return Err(corrupt("global read tree truncated shard rep"));
        }
        Ok(self.out)
    }
}

async fn upload_shard_rep_chunk(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    ordinal: usize,
    payload: Bytes,
) -> Result<ObjectRef> {
    let key = format!("{key_prefix}/{ordinal}");
    let reference = blobs.put(&key, payload).await?;
    checked_reference(&reference, &key)?;
    Ok(reference)
}

async fn upload_shard_reps_f32_streamed_with_chunk_bytes(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    shard_reps: &[Vec<Vec<f32>>],
    dimension: usize,
    chunk_bytes: usize,
) -> Result<(Vec<u32>, Vec<ObjectRef>)> {
    if chunk_bytes == 0 {
        return Err(Error::Invalid("shard rep chunk_bytes must be > 0".into()));
    }
    let vec_bytes = dimension
        .max(1)
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| Error::Capacity("global read tree rep byte overflow".into()))?;
    let max_total_bytes = MAX_GLOBAL_TREE_SHARD_REP_OBJECTS * chunk_bytes;
    let max_total_vecs = max_total_bytes / vec_bytes;
    let per_shard_cache_cap =
        (max_total_vecs / shard_reps.len().max(1)).clamp(1, MAX_SAMPLES_PER_SHARD);
    let mut remaining = max_total_vecs;
    let mut counts = Vec::with_capacity(shard_reps.len());
    let mut chunk_buf: Vec<u8> = Vec::new();
    let mut next_ordinal = 0usize;
    let mut uploaded_refs = Vec::new();
    let mut in_flight = FuturesOrdered::new();

    for reps in shard_reps {
        let cap = per_shard_cache_cap.min(remaining);
        let selected = select_evenly_spaced(reps, cap);
        remaining = remaining.saturating_sub(selected.len());
        counts.push(
            u32::try_from(selected.len())
                .map_err(|_| Error::Capacity("shard rep count overflow".into()))?,
        );
        for vec in &selected {
            if vec.len() != dimension {
                return Err(corrupt("global read tree shard rep dimension mismatch"));
            }
            for &coordinate in vec {
                if !coordinate.is_finite() {
                    return Err(corrupt("invalid global read tree shard rep value"));
                }
                let le_bytes = coordinate.to_le_bytes();
                let mut offset = 0usize;
                while offset < le_bytes.len() {
                    if chunk_buf.is_empty() {
                        chunk_buf.reserve(chunk_bytes);
                    }
                    let take = (chunk_bytes - chunk_buf.len()).min(le_bytes.len() - offset);
                    chunk_buf.extend_from_slice(&le_bytes[offset..offset + take]);
                    offset += take;
                    if chunk_buf.len() == chunk_bytes {
                        if in_flight.len() >= SHARD_SAMPLE_CONCURRENCY
                            && let Some(res) = in_flight.next().await
                        {
                            uploaded_refs.push(res?);
                        }
                        let payload = Bytes::from(std::mem::take(&mut chunk_buf));
                        let ordinal = next_ordinal;
                        next_ordinal += 1;
                        in_flight
                            .push_back(upload_shard_rep_chunk(blobs, key_prefix, ordinal, payload));
                    }
                }
            }
        }
    }

    if !chunk_buf.is_empty() {
        if in_flight.len() >= SHARD_SAMPLE_CONCURRENCY
            && let Some(res) = in_flight.next().await
        {
            uploaded_refs.push(res?);
        }
        let payload = Bytes::from(chunk_buf);
        in_flight.push_back(upload_shard_rep_chunk(
            blobs,
            key_prefix,
            next_ordinal,
            payload,
        ));
    }

    while let Some(res) = in_flight.next().await {
        uploaded_refs.push(res?);
    }
    Ok((counts, uploaded_refs))
}

async fn upload_shard_reps_f32_streamed(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    shard_reps: &[Vec<Vec<f32>>],
    dimension: usize,
) -> Result<(Vec<u32>, Vec<ObjectRef>)> {
    upload_shard_reps_f32_streamed_with_chunk_bytes(
        blobs,
        key_prefix,
        shard_reps,
        dimension,
        MAX_BATCH_BYTES,
    )
    .await
}

async fn fetch_and_decode_cached_shard_reps_with_chunk_bytes(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
    chunk_bytes: usize,
) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
    if chunk_bytes == 0 || dimension == 0 {
        return Err(corrupt("global read tree shard rep geometry invalid"));
    }
    if manifest.shard_manifest_digests.len() != manifest.shard_count
        || manifest.shard_rep_counts.len() != manifest.shard_count
    {
        return Err(corrupt(
            "global read tree shard rep manifest length mismatch",
        ));
    }
    if manifest
        .shard_rep_counts
        .iter()
        .any(|&c| c > MAX_SAMPLES_PER_SHARD as u32)
    {
        return Err(corrupt("global read tree shard rep count exceeds limit"));
    }
    let total_vecs = manifest
        .shard_rep_counts
        .iter()
        .try_fold(0usize, |acc, &c| acc.checked_add(c as usize))
        .ok_or_else(|| corrupt("global read tree shard rep count overflow"))?;
    if total_vecs == 0 {
        if !manifest.shard_rep_objects.is_empty() {
            return Err(corrupt(
                "global read tree zero shard reps with non-empty objects",
            ));
        }
        return Ok(vec![(String::new(), Vec::new()); manifest.shard_count]);
    }
    let expected_bytes = total_vecs
        .checked_mul(dimension)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| corrupt("global read tree shard rep byte overflow"))?;
    let expected_chunks = expected_bytes.div_ceil(chunk_bytes);
    if manifest.shard_rep_objects.len() != expected_chunks
        || manifest.shard_rep_objects.len() > MAX_GLOBAL_TREE_SHARD_REP_OBJECTS
    {
        return Err(corrupt("global read tree shard rep chunk count mismatch"));
    }

    let mut decoder = ShardRepChunkDecoder::new(manifest, dimension);
    for (window_idx, chunk_refs) in manifest
        .shard_rep_objects
        .chunks(SHARD_SAMPLE_CONCURRENCY)
        .enumerate()
    {
        let tasks: Vec<(usize, usize, &ObjectRef)> = chunk_refs
            .iter()
            .enumerate()
            .map(|(local_idx, reference)| (local_idx, 0, reference))
            .collect();
        let mut window_payloads: Vec<Option<Bytes>> = vec![None; chunk_refs.len()];
        for (local_idx, _, payload) in fetch_refs_bounded(blobs, tasks).await? {
            window_payloads[local_idx] = Some(payload);
        }
        for (local_idx, maybe_payload) in window_payloads.into_iter().enumerate() {
            let chunk_idx = window_idx * SHARD_SAMPLE_CONCURRENCY + local_idx;
            let payload = maybe_payload.ok_or_else(|| corrupt("missing global shard rep chunk"))?;
            let chunk_start = chunk_idx * chunk_bytes;
            let expected_len = (expected_bytes - chunk_start).min(chunk_bytes);
            if payload.len() != expected_len {
                return Err(corrupt("global read tree shard rep chunk length mismatch"));
            }
            decoder.push_chunk(&payload)?;
        }
    }
    decoder.finish()
}

async fn fetch_and_decode_cached_shard_reps(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
    fetch_and_decode_cached_shard_reps_with_chunk_bytes(blobs, manifest, dimension, MAX_BATCH_BYTES)
        .await
}

struct PriorTreeState {
    head: Option<GlobalReadTreeHead>,
    manifest: Option<GlobalReadTreeManifest>,
    head_etag: Option<String>,
    head_present: bool,
}

async fn try_load_prior_manifest_body(
    blobs: &dyn BlobStore,
    base_prefix: &str,
    tenant: &str,
    logical_index: &str,
    shard_ids: &[IndexId],
    head_bytes: &[u8],
) -> Option<(GlobalReadTreeHead, GlobalReadTreeManifest)> {
    let head = decode::<GlobalReadTreeHead>(head_bytes).ok()?;
    if head.shard_count != shard_ids.len() {
        return None;
    }
    let expected_manifest_key = format!("{base_prefix}/{}/manifest", head.tree_uuid);
    checked_reference(&head.manifest, &expected_manifest_key).ok()?;
    let manifest_payload = blobs.get(&head.manifest).await.ok()?;
    let manifest = decode_global_tree_manifest(&manifest_payload).ok()?;
    if manifest.shard_ids != shard_ids
        || manifest.shard_manifest_digests.len() != shard_ids.len()
        || manifest.shard_rep_counts.len() != shard_ids.len()
        || manifest.shard_rep_objects.is_empty()
        || validate_tree_manifest(&manifest, tenant, logical_index, &head.tree_uuid).is_err()
    {
        return None;
    }
    Some((head, manifest))
}

async fn load_prior_tree_manifest(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    shard_ids: &[IndexId],
) -> Result<PriorTreeState> {
    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let head_key = format!("{base_prefix}/head");
    let Some((head_bytes, head_etag)) = blobs.read_global_tree_head(&head_key).await? else {
        return Ok(PriorTreeState {
            head: None,
            manifest: None,
            head_etag: None,
            head_present: false,
        });
    };
    let (head, manifest) = match try_load_prior_manifest_body(
        blobs,
        &base_prefix,
        tenant,
        logical_index,
        shard_ids,
        &head_bytes,
    )
    .await
    {
        Some((head, manifest)) => (Some(head), Some(manifest)),
        None => (None, None),
    };
    Ok(PriorTreeState {
        head,
        manifest,
        head_etag,
        head_present: true,
    })
}

async fn fetch_and_decode_global_centers(
    blobs: &dyn BlobStore,
    refs: &[ObjectRef],
    count: usize,
) -> Result<Vec<Vec<f64>>> {
    if refs.is_empty() || refs.len() > MAX_HIERARCHICAL_L0_CENTER_OBJECTS || count == 0 {
        return Err(corrupt("global read tree center object bounds invalid"));
    }
    let tasks: Vec<(usize, usize, &ObjectRef)> = refs
        .iter()
        .enumerate()
        .map(|(idx, reference)| (idx, 0, reference))
        .collect();
    let mut payloads: Vec<Option<Bytes>> = vec![None; refs.len()];
    for (idx, _, payload) in fetch_refs_bounded(blobs, tasks).await? {
        payloads[idx] = Some(payload);
    }
    let total_bytes: usize = payloads
        .iter()
        .map(|p| {
            p.as_ref()
                .ok_or_else(|| corrupt("missing global read tree center chunk"))
                .map(Bytes::len)
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .sum();
    if total_bytes == 0 || !total_bytes.is_multiple_of(size_of::<f32>()) {
        return Err(corrupt("global read tree center payload unaligned"));
    }
    let total_floats = total_bytes / size_of::<f32>();
    if !total_floats.is_multiple_of(count) {
        return Err(corrupt("global read tree center float count mismatch"));
    }
    let dimension = total_floats / count;
    if !(1..=MAX_SCALED_FLAT_DIMENSION).contains(&dimension) {
        return Err(corrupt("global read tree dimension out of bounds"));
    }
    let expected_counts = expected_center_counts(count, dimension)?;
    if refs.len() != expected_counts.len() {
        return Err(corrupt("global read tree center chunk count mismatch"));
    }

    let mut centers = vec![Vec::with_capacity(dimension); count];
    let mut scalar_idx = 0usize;
    for (maybe_payload, expected_scalars) in payloads.into_iter().zip(expected_counts) {
        let payload = maybe_payload.expect("checked above");
        if payload.len() != expected_scalars * size_of::<f32>() {
            return Err(corrupt("global read tree center chunk length mismatch"));
        }
        for bytes in payload.chunks_exact(size_of::<f32>()) {
            let value = f32::from_le_bytes(bytes.try_into().expect("4 bytes"));
            if !value.is_finite() {
                return Err(corrupt("invalid global read tree center value"));
            }
            centers[scalar_idx / dimension].push(f64::from(value));
            scalar_idx += 1;
        }
    }
    Ok(centers)
}

fn narrow_f64_centers(centers: &[Vec<f64>]) -> Vec<Vec<f32>> {
    centers
        .iter()
        .map(|center| center.iter().map(|&c| c as f32).collect())
        .collect()
}

/// Deterministically selects up to `limit` evenly spaced indices from `0..len`
/// without directional prefix bias.
///
/// - Returns `Vec::new()` when `limit == 0 || len == 0`.
/// - Returns `0..len` when `len <= limit`.
/// - Returns `[len / 2]` when `limit == 1 && len > 1`.
/// - When `limit >= 2 && len > limit`, returns strictly increasing indices
///   spanning `[0, len - 1]` with exact outer mirror symmetry
///   (`out[i] + out[limit - 1 - i] == len - 1`) and deterministic
///   lower-midpoint center (`(len - 1) / 2`) when `limit` is odd.
fn select_evenly_spaced_indices(len: usize, limit: usize) -> Vec<usize> {
    if limit == 0 || len == 0 {
        return Vec::new();
    }
    if len <= limit {
        return (0..len).collect();
    }
    if limit == 1 {
        return vec![len / 2];
    }
    let span = (len - 1) as u128;
    let denom = (limit - 1) as u128;
    let half = limit / 2;
    let mut indices = vec![0usize; limit];
    for i in 0..half {
        let left = ((i as u128 * span + denom / 2) / denom) as usize;
        indices[i] = left;
        indices[limit - 1 - i] = (len - 1) - left;
    }
    if limit % 2 == 1 {
        indices[half] = (len - 1) / 2;
    }
    indices
}

fn select_evenly_spaced(items: &[Vec<f32>], limit: usize) -> Vec<Vec<f32>> {
    select_evenly_spaced_indices(items.len(), limit)
        .into_iter()
        .map(|idx| items[idx].clone())
        .collect()
}

fn select_record_page_ordinals(page_count: usize, limit: usize) -> Vec<usize> {
    select_evenly_spaced_indices(page_count, limit)
}

/// Samples up to `limit` training representatives across shards without dropping tail shards.
///
/// - Skips empty shards and returns `Vec::new()` when `limit == 0` or all shards are empty.
/// - Canonicalizes by `shard_idx` so output is invariant across reversed/rotated shard lists.
/// - When `nonempty_shards <= limit`, allocates an equal water-filled quota per shard (clamped by
///   shard size, redistributing leftover capacity fairly without prefix bias) and picks evenly
///   spaced representatives across each shard's full range.
/// - When `nonempty_shards > limit`, evenly samples `limit` nonempty shards across the full range.
fn sample_global_training_representatives(
    shard_reps: &[(usize, Vec<Vec<f32>>)],
    limit: usize,
) -> Vec<Vec<f32>> {
    if limit == 0 {
        return Vec::new();
    }
    let mut nonempty: Vec<(usize, &[Vec<f32>])> = shard_reps
        .iter()
        .filter(|(_, reps)| !reps.is_empty())
        .map(|(shard_idx, reps)| (*shard_idx, reps.as_slice()))
        .collect();
    if nonempty.is_empty() {
        return Vec::new();
    }
    nonempty.sort_by_key(|(shard_idx, _)| *shard_idx);

    let total_reps: usize = nonempty.iter().map(|(_, reps)| reps.len()).sum();
    if total_reps <= limit {
        let mut out = Vec::with_capacity(total_reps);
        for (_, reps) in nonempty {
            out.extend(reps.iter().cloned());
        }
        return out;
    }

    let m = nonempty.len();
    if m > limit {
        return select_evenly_spaced_indices(m, limit)
            .into_iter()
            .map(|shard_pos| {
                let reps = nonempty[shard_pos].1;
                reps[reps.len() / 2].clone()
            })
            .collect();
    }

    let mut by_len: Vec<usize> = (0..m).collect();
    by_len.sort_by_key(|&i| (nonempty[i].1.len(), i));

    let mut takes = vec![0usize; m];
    let mut remaining_budget = limit;
    let mut cutoff = m;
    for (k, &idx) in by_len.iter().enumerate() {
        let rem_shards = m - k;
        let share = remaining_budget / rem_shards;
        if nonempty[idx].1.len() <= share {
            takes[idx] = nonempty[idx].1.len();
            remaining_budget -= takes[idx];
        } else {
            cutoff = k;
            break;
        }
    }

    if cutoff < m {
        let eligible: Vec<usize> = (0..m).filter(|&i| takes[i] == 0).collect();
        let rem_shards = eligible.len();
        let share = remaining_budget / rem_shards;
        let rem = remaining_budget % rem_shards;
        for &idx in &eligible {
            takes[idx] = share;
        }
        for pos in select_evenly_spaced_indices(rem_shards, rem) {
            takes[eligible[pos]] += 1;
        }
    }

    let mut out = Vec::with_capacity(limit);
    for ((_, reps), &take) in nonempty.iter().zip(&takes) {
        out.extend(select_evenly_spaced(reps, take));
    }
    out
}

async fn sample_shard_representatives_from_snapshot(
    blobs: &dyn BlobStore,
    shard_id: &IndexId,
    schema: &IndexSchema,
    snapshot: &Snapshot,
) -> Result<Vec<Vec<f32>>> {
    if let Some(manifest_ref) = &snapshot.manifest {
        let mut checkpoint = read_manifest(
            blobs,
            shard_id,
            schema,
            manifest_ref.indexed_through,
            &manifest_ref.object,
        )
        .await?;
        checkpoint.load_scaled_centers(blobs).await?;
        if let Some(l0_centers) = &checkpoint.l0_centers_cache
            && !l0_centers.is_empty()
        {
            return Ok(narrow_f64_centers(l0_centers));
        }
        if let Some(clusters) = &checkpoint.centroids
            && !clusters.is_empty()
        {
            let centers: Vec<Vec<f64>> = clusters.iter().map(|c| c.center.clone()).collect();
            return Ok(narrow_f64_centers(&centers));
        }
        if !checkpoint.records_pages.is_empty() {
            let page_count = checkpoint.records_pages.len();
            let mut vectors = Vec::new();
            for ordinal in select_record_page_ordinals(page_count, MAX_SAMPLES_PER_SHARD) {
                let (records, _) = read_record_pages(
                    blobs,
                    shard_id,
                    schema,
                    manifest_ref.indexed_through,
                    &checkpoint,
                    RecordSelection::Ordinal(ordinal),
                )
                .await?;
                for record in records.into_values() {
                    vectors.push(record.document.vector);
                }
            }
            if !vectors.is_empty() {
                return Ok(select_evenly_spaced(&vectors, MAX_SAMPLES_PER_SHARD));
            }
        }
    }

    if snapshot.wal.is_empty() {
        return Ok(Vec::new());
    }
    let tasks: Vec<(usize, usize, &ObjectRef)> = snapshot
        .wal
        .iter()
        .enumerate()
        .map(|(idx, entry)| (idx, 0, &entry.object))
        .collect();
    let mut payloads: Vec<Option<Bytes>> = vec![None; snapshot.wal.len()];
    for (idx, _, payload) in fetch_refs_bounded(blobs, tasks).await? {
        payloads[idx] = Some(payload);
    }
    let mut live: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (entry, maybe_payload) in snapshot.wal.iter().zip(payloads) {
        let payload =
            maybe_payload.ok_or_else(|| corrupt("missing WAL payload for global tree"))?;
        let batch = s3v_query::decode_wal_payload(shard_id, schema, entry, &payload)
            .map_err(|err| Error::Corrupt(format!("global tree WAL decode failed: {err}")))?;
        for mutation in batch.mutations {
            match mutation {
                Mutation::Upsert { document } => {
                    live.insert(document.key, document.vector);
                }
                Mutation::Delete { key } => {
                    live.remove(&key);
                }
            }
        }
    }
    let live_vecs: Vec<Vec<f32>> = live.into_values().collect();
    Ok(select_evenly_spaced(&live_vecs, MAX_SAMPLES_PER_SHARD))
}

#[allow(clippy::too_many_arguments)]
fn snapshot_has_unindexed_wal(snapshot: &Snapshot) -> bool {
    let indexed_through = snapshot
        .manifest
        .as_ref()
        .map_or(0, |manifest| manifest.indexed_through);
    snapshot.cursor > indexed_through
        || snapshot
            .wal
            .iter()
            .any(|wal| wal.token.last_sequence > indexed_through)
}

fn validate_global_tree_build_params(
    tenant: &str,
    logical_index: &str,
    shard_ids: &[IndexId],
    l0_clusters: usize,
    multi_assign: usize,
) -> Result<()> {
    if tenant.is_empty()
        || logical_index.is_empty()
        || shard_ids.is_empty()
        || shard_ids.len() > MAX_LOGICAL_SHARDS
        || l0_clusters == 0
        || l0_clusters > MAX_GLOBAL_READ_TREE_L0_CLUSTERS
        || multi_assign == 0
    {
        return Err(Error::Invalid(
            "invalid global read tree build parameters".into(),
        ));
    }
    for shard_id in shard_ids {
        if shard_id.tenant != tenant {
            return Err(Error::Invalid(
                "global read tree shard tenant mismatch".into(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree(
    blobs: &dyn BlobStore,
    metadata: &dyn Metadata,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    l0_clusters: usize,
    multi_assign: usize,
) -> Result<GlobalReadTreeHead> {
    validate_global_tree_build_params(tenant, logical_index, shard_ids, l0_clusters, multi_assign)?;

    let prior_state = load_prior_tree_manifest(blobs, tenant, logical_index, shard_ids).await?;
    if prior_state.head_present && prior_state.head_etag.is_none() {
        return Err(Error::GenerationConflict);
    }

    let mut fetched_snapshots = futures::stream::iter(shard_ids.iter().enumerate().map(
        |(idx, shard_id)| async move {
            let snapshot = metadata.snapshot(shard_id).await?;
            let unindexed_wal = snapshot_has_unindexed_wal(&snapshot);
            let digest = if !unindexed_wal {
                snapshot
                    .manifest
                    .as_ref()
                    .map(|m| m.object.sha256.clone())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            Ok::<_, Error>((idx, snapshot, digest))
        },
    ))
    .buffer_unordered(SHARD_SAMPLE_CONCURRENCY);

    let mut snapshots: Vec<Option<(Snapshot, String)>> = vec![None; shard_ids.len()];
    while let Some((idx, snapshot, digest)) = fetched_snapshots.try_next().await? {
        snapshots[idx] = Some((snapshot, digest));
    }

    let mut matched_shards = vec![false; shard_ids.len()];
    let mut matched_count = 0usize;
    if let Some(pm) = prior_state.manifest.as_ref() {
        for (idx, entry) in snapshots.iter().enumerate() {
            let (_, current_digest) = entry.as_ref().expect("every shard snapshot fetched");
            if !current_digest.is_empty()
                && pm
                    .shard_manifest_digests
                    .get(idx)
                    .is_some_and(|cached_digest| cached_digest == current_digest)
            {
                matched_shards[idx] = true;
                matched_count += 1;
            }
        }
    }

    let cached_reps = if matched_count > 0 {
        let pm = prior_state
            .manifest
            .as_ref()
            .expect("matched_count > 0 requires prior_manifest");
        fetch_and_decode_cached_shard_reps(blobs, pm, schema.dimension)
            .await
            .ok()
    } else {
        None
    };

    let mut ordered_reps: Vec<Option<(Vec<Vec<f32>>, String)>> = vec![None; shard_ids.len()];
    let mut unmatched_indices = Vec::new();
    let mut changed_count = 0usize;
    for idx in 0..shard_ids.len() {
        let (_, current_digest) = snapshots[idx]
            .as_ref()
            .expect("every shard snapshot fetched");
        if matched_shards[idx]
            && let Some(reps_list) = cached_reps.as_ref()
            && let Some((cached_digest, reps)) = reps_list.get(idx)
            && !cached_digest.is_empty()
            && cached_digest == current_digest
            && !reps.is_empty()
        {
            ordered_reps[idx] = Some((reps.clone(), current_digest.clone()));
        } else {
            unmatched_indices.push(idx);
            if !matched_shards[idx] {
                changed_count += 1;
            }
        }
    }

    let changed_indices = unmatched_indices.clone();
    let snapshots_ref = &snapshots;
    let mut sampled_unmatched =
        futures::stream::iter(unmatched_indices.into_iter().map(|idx| async move {
            let shard_id = &shard_ids[idx];
            let (snapshot, current_digest) = snapshots_ref[idx]
                .as_ref()
                .expect("every shard snapshot fetched");
            let reps =
                sample_shard_representatives_from_snapshot(blobs, shard_id, schema, snapshot)
                    .await?;
            Ok::<_, Error>((idx, reps, current_digest.clone()))
        }))
        .buffer_unordered(SHARD_SAMPLE_CONCURRENCY);
    while let Some((idx, reps, digest)) = sampled_unmatched.try_next().await? {
        ordered_reps[idx] = Some((reps, digest));
    }

    let mut per_shard_reps = Vec::with_capacity(shard_ids.len());
    let mut shard_manifest_digests = Vec::with_capacity(shard_ids.len());
    for entry in ordered_reps {
        let (reps, digest) = entry.expect("every shard sampled");
        per_shard_reps.push(reps);
        shard_manifest_digests.push(digest);
    }

    let total_samples: usize = per_shard_reps.iter().map(Vec::len).sum();
    let eff_l0 = l0_clusters
        .clamp(1, MAX_GLOBAL_READ_TREE_L0_CLUSTERS)
        .min(total_samples.min(MAX_GLOBAL_TRAIN_SAMPLES));
    let eff_multi = if eff_l0 == 0 {
        0
    } else {
        multi_assign.clamp(1, eff_l0)
    };

    if changed_count == 0
        && total_samples > 0
        && let Some(prior_head) = prior_state.head.as_ref()
        && let Some(pm) = prior_state.manifest.as_ref()
        && pm.shard_count == shard_ids.len()
        && pm.shard_ids == shard_ids
        && pm.l0_count == eff_l0
        && prior_head.multi_assign == Some(eff_multi)
        && pm.shard_manifest_digests == shard_manifest_digests
    {
        return Ok(prior_head.clone());
    }

    if shard_ids.len() >= 4
        && (1..=shard_ids.len() / 4).contains(&changed_count)
        && changed_indices.len() <= shard_ids.len() / 4
        && total_samples > 0
        && let Some(prior_head) = prior_state.head.as_ref()
        && prior_head.multi_assign == Some(eff_multi)
        && let Some(pm) = prior_state.manifest.as_ref()
        && pm.shard_count == shard_ids.len()
        && pm.shard_ids == shard_ids
        && pm.l0_count == eff_l0
        && pm.coarse_shard_routing.len() == eff_l0
        && let Ok(prior_l0_centers) =
            fetch_and_decode_global_centers(blobs, &pm.l0_centers, pm.l0_count).await
        && prior_l0_centers.len() == eff_l0
        && prior_l0_centers
            .iter()
            .all(|center| center.len() == schema.dimension)
    {
        let delta_centers = prior_l0_centers.clone();
        let prior_routing = pm.coarse_shard_routing.clone();
        let delta_reps = per_shard_reps.clone();
        let delta_changed = changed_indices.clone();
        let routing_metric = schema.metric;
        let updated_routing = tokio::task::spawn_blocking(move || {
            apply_delta_routing_update(
                routing_metric,
                &delta_centers,
                &prior_routing,
                &delta_reps,
                &delta_changed,
                eff_multi,
            )
        })
        .await
        .ok()
        .flatten();
        if let Some(coarse_shard_routing) = updated_routing {
            return publish_global_read_tree(
                blobs,
                tenant,
                logical_index,
                schema,
                shard_ids,
                prior_l0_centers,
                coarse_shard_routing,
                per_shard_reps,
                shard_manifest_digests,
                eff_multi,
                prior_state.head_etag,
            )
            .await;
        }
    }

    let precomputed_l0_centers = if changed_count == 0
        && let Some(pm) = prior_state.manifest.as_ref()
        && pm.l0_count == eff_l0
    {
        fetch_and_decode_global_centers(blobs, &pm.l0_centers, pm.l0_count)
            .await
            .ok()
    } else {
        None
    };

    build_and_publish_global_read_tree_with_prior_centers(
        blobs,
        tenant,
        logical_index,
        schema,
        shard_ids,
        per_shard_reps,
        shard_manifest_digests,
        l0_clusters,
        multi_assign,
        precomputed_l0_centers,
        prior_state.head_etag,
        prior_state.head_present,
    )
    .await
}

/// Build and publish a Global Read Tree directly from caller-supplied per-shard
/// representative vectors (for example, L0 centroids retained during bulk loading),
/// avoiding extra S3 shard manifest reads while caching per-shard representatives for
/// incremental rebuilds.
#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree_from_representatives(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    per_shard_reps: Vec<Vec<Vec<f32>>>,
    shard_manifest_digests: Vec<String>,
    l0_clusters: usize,
    multi_assign: usize,
) -> Result<GlobalReadTreeHead> {
    validate_global_tree_build_params(tenant, logical_index, shard_ids, l0_clusters, multi_assign)?;
    let head_key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/head");
    let (prior_head_etag, prior_head_present) = match blobs.read_global_tree_head(&head_key).await?
    {
        Some((_, etag)) => (etag, true),
        None => (None, false),
    };
    if prior_head_present && prior_head_etag.is_none() {
        return Err(Error::GenerationConflict);
    }
    build_and_publish_global_read_tree_with_prior_centers(
        blobs,
        tenant,
        logical_index,
        schema,
        shard_ids,
        per_shard_reps,
        shard_manifest_digests,
        l0_clusters,
        multi_assign,
        None,
        prior_head_etag,
        prior_head_present,
    )
    .await
}

fn accumulate_shard_group_distances(
    routing_metric: Metric,
    centers: &[Vec<f64>],
    eff_multi: usize,
    shard_idx: usize,
    reps: &[Vec<f32>],
    group_dists: &mut [BTreeMap<usize, f64>],
) {
    for vec in reps {
        let coords = s3v_index::coordinates(routing_metric, vec);
        let top_groups = s3v_index::rank_centers(routing_metric, centers, vec, eff_multi);
        for g in top_groups {
            let dist = s3v_index::squared_distance(&centers[g], &coords);
            group_dists[g]
                .entry(shard_idx)
                .and_modify(|prev| {
                    if dist < *prev {
                        *prev = dist;
                    }
                })
                .or_insert(dist);
        }
    }
}

fn score_single_shard_groups(
    routing_metric: Metric,
    centers: &[Vec<f64>],
    eff_multi: usize,
    reps: &[Vec<f32>],
) -> BTreeMap<usize, f64> {
    let mut per_group = BTreeMap::new();
    for vec in reps {
        let coords = s3v_index::coordinates(routing_metric, vec);
        let top_groups = s3v_index::rank_centers(routing_metric, centers, vec, eff_multi);
        for g in top_groups {
            let dist = s3v_index::squared_distance(&centers[g], &coords);
            per_group
                .entry(g)
                .and_modify(|prev| {
                    if dist < *prev {
                        *prev = dist;
                    }
                })
                .or_insert(dist);
        }
    }
    per_group
}

fn min_dist_to_center(routing_metric: Metric, center: &[f64], reps: &[Vec<f32>]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for vec in reps {
        let coords = s3v_index::coordinates(routing_metric, vec);
        let dist = s3v_index::squared_distance(center, &coords);
        best = Some(match best {
            Some(prev) if prev <= dist => prev,
            _ => dist,
        });
    }
    best
}

fn apply_delta_routing_update(
    routing_metric: Metric,
    centers: &[Vec<f64>],
    prior_routing: &[Vec<usize>],
    per_shard_reps: &[Vec<Vec<f32>>],
    changed_indices: &[usize],
    eff_multi: usize,
) -> Option<Vec<Vec<usize>>> {
    let g_count = centers.len();
    let shard_count = per_shard_reps.len();
    if g_count == 0 || prior_routing.len() != g_count {
        return None;
    }
    let mut is_changed = vec![false; shard_count];
    for &idx in changed_indices {
        if idx >= shard_count {
            return None;
        }
        is_changed[idx] = true;
    }

    let mut delta_group_dists: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); g_count];
    for &shard_idx in changed_indices {
        accumulate_shard_group_distances(
            routing_metric,
            centers,
            eff_multi,
            shard_idx,
            &per_shard_reps[shard_idx],
            &mut delta_group_dists,
        );
    }

    let mut unchanged_scores: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
    let mut updated = Vec::with_capacity(g_count);
    for (g, prior_group) in prior_routing.iter().enumerate() {
        let remaining: Vec<usize> = prior_group
            .iter()
            .copied()
            .filter(|&s| s < shard_count && !is_changed[s])
            .collect();
        if delta_group_dists[g].is_empty() {
            updated.push(remaining);
            continue;
        }
        if remaining.is_empty() {
            let mut entries: Vec<(usize, f64)> =
                delta_group_dists[g].iter().map(|(&s, &d)| (s, d)).collect();
            entries.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            updated.push(entries.into_iter().map(|(s, _)| s).collect());
            continue;
        }

        let mut entries: Vec<(usize, f64)> =
            Vec::with_capacity(remaining.len() + delta_group_dists[g].len());
        for shard_idx in remaining {
            let shard_groups = unchanged_scores.entry(shard_idx).or_insert_with(|| {
                score_single_shard_groups(
                    routing_metric,
                    centers,
                    eff_multi,
                    &per_shard_reps[shard_idx],
                )
            });
            let dist = match shard_groups.get(&g).copied() {
                Some(d) => d,
                None => {
                    min_dist_to_center(routing_metric, &centers[g], &per_shard_reps[shard_idx])?
                }
            };
            entries.push((shard_idx, dist));
        }
        for (&shard_idx, &dist) in &delta_group_dists[g] {
            entries.push((shard_idx, dist));
        }
        entries.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        updated.push(entries.into_iter().map(|(s, _)| s).collect());
    }
    Some(updated)
}

#[allow(clippy::too_many_arguments)]
async fn publish_global_read_tree(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    global_l0_centers: Vec<Vec<f64>>,
    coarse_shard_routing: Vec<Vec<usize>>,
    raw_per_shard: Vec<Vec<Vec<f32>>>,
    shard_manifest_digests: Vec<String>,
    eff_multi: usize,
    prior_head_etag: Option<String>,
) -> Result<GlobalReadTreeHead> {
    let g_count = global_l0_centers.len();
    let tree_uuid = uuid::Uuid::new_v4().to_string();
    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let tree_prefix = format!("{base_prefix}/{tree_uuid}");
    let l0_centers = upload_center_chunks(
        blobs,
        &format!("{tree_prefix}/l0-centers"),
        &global_l0_centers,
        schema.dimension,
    )
    .await?;

    let (cached_digests, shard_rep_counts, shard_rep_objects) =
        if !shard_manifest_digests.is_empty() {
            let (counts, rep_refs) = upload_shard_reps_f32_streamed(
                blobs,
                &format!("{tree_prefix}/shard-reps"),
                &raw_per_shard,
                schema.dimension,
            )
            .await?;
            if rep_refs.is_empty() {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                (shard_manifest_digests, counts, rep_refs)
            }
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

    let created_at_ms = now_epoch_ms()?;
    let manifest = GlobalReadTreeManifest {
        format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
        tenant: tenant.to_string(),
        logical_index: logical_index.to_string(),
        shard_count: shard_ids.len(),
        shard_ids: shard_ids.to_vec(),
        l0_count: g_count,
        l0_centers,
        coarse_shard_routing,
        shard_manifest_digests: cached_digests,
        shard_rep_counts,
        shard_rep_objects,
        created_at_ms,
    };
    validate_tree_manifest(&manifest, tenant, logical_index, &tree_uuid)?;
    let manifest_key = format!("{tree_prefix}/manifest");
    let manifest_bytes = encode_global_tree_manifest(&manifest)?;
    let manifest_ref = blobs.put(&manifest_key, manifest_bytes).await?;
    checked_reference(&manifest_ref, &manifest_key)?;

    let head = GlobalReadTreeHead {
        tree_uuid,
        manifest: manifest_ref,
        shard_count: shard_ids.len(),
        updated_at_ms: now_epoch_ms()?,
        multi_assign: Some(eff_multi),
    };
    let head_key = format!("{base_prefix}/head");
    let head_bytes = serde_json::to_vec(&head)?;
    blobs
        .cas_put_global_tree_head(
            &head_key,
            Bytes::from(head_bytes),
            prior_head_etag.as_deref(),
        )
        .await?;
    Ok(head)
}

#[allow(clippy::too_many_arguments)]
async fn build_and_publish_global_read_tree_with_prior_centers(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    per_shard_reps: Vec<Vec<Vec<f32>>>,
    shard_manifest_digests: Vec<String>,
    l0_clusters: usize,
    multi_assign: usize,
    precomputed_l0_centers: Option<Vec<Vec<f64>>>,
    prior_head_etag: Option<String>,
    prior_head_present: bool,
) -> Result<GlobalReadTreeHead> {
    validate_global_tree_build_params(tenant, logical_index, shard_ids, l0_clusters, multi_assign)?;
    if per_shard_reps.len() != shard_ids.len()
        || (!shard_manifest_digests.is_empty() && shard_manifest_digests.len() != shard_ids.len())
    {
        return Err(Error::Invalid(
            "invalid global read tree build parameters".into(),
        ));
    }
    if prior_head_present && prior_head_etag.is_none() {
        return Err(Error::GenerationConflict);
    }

    let shard_reps: Vec<(usize, Vec<Vec<f32>>)> = per_shard_reps.into_iter().enumerate().collect();
    let train_samples =
        sample_global_training_representatives(&shard_reps, MAX_GLOBAL_TRAIN_SAMPLES);
    if train_samples.is_empty() {
        return Err(Error::Invalid(
            "global read tree requires at least one live vector or centroid".into(),
        ));
    }
    let eff_l0 = l0_clusters
        .clamp(1, MAX_GLOBAL_READ_TREE_L0_CLUSTERS)
        .min(train_samples.len());
    let global_l0_centers = match precomputed_l0_centers {
        Some(centers) if centers.len() == eff_l0 => centers,
        _ => {
            let train_options = s3v_index::HierarchicalTrainingOptions {
                l0_clusters: eff_l0,
                l1_per_l0: 1,
                samples_per_centroid: 32,
                ..s3v_index::HierarchicalTrainingOptions::default()
            };
            let train_schema = schema.clone();
            let trained = tokio::task::spawn_blocking(move || {
                s3v_index::HierarchicalCentroids::train(
                    &train_schema,
                    &train_samples,
                    train_options,
                )
            })
            .await
            .map_err(|_| Error::Dependency("global read tree centroid training failed".into()))??;
            trained.l0_centers().to_vec()
        }
    };
    let g_count = global_l0_centers.len();
    if g_count == 0 || g_count > MAX_GLOBAL_READ_TREE_L0_CLUSTERS {
        return Err(corrupt(
            "global read tree produced invalid L0 centroid count",
        ));
    }
    let eff_multi = multi_assign.clamp(1, g_count);

    let routing_metric = schema.metric;
    let raw_per_shard: Vec<Vec<Vec<f32>>> = shard_reps.iter().map(|(_, r)| r.clone()).collect();
    let (global_l0_centers, coarse_shard_routing) = tokio::task::spawn_blocking(move || {
        // Track minimum squared distance from any representative in `shard_idx` to group `g`.
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .clamp(1, 16)
            .min(shard_reps.len().max(1));
        let chunk_size = shard_reps.len().div_ceil(workers).max(1);
        let partial_maps: Vec<Vec<BTreeMap<usize, f64>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = shard_reps
                .chunks(chunk_size)
                .map(|chunk| {
                    let centers = &global_l0_centers;
                    scope.spawn(move || {
                        let mut local: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); g_count];
                        for (shard_idx, reps) in chunk {
                            accumulate_shard_group_distances(
                                routing_metric,
                                centers,
                                eff_multi,
                                *shard_idx,
                                reps,
                                &mut local,
                            );
                        }
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("coarse shard routing worker"))
                .collect()
        });
        let mut group_shard_dists: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); g_count];
        for worker_maps in partial_maps {
            for (g, map) in worker_maps.into_iter().enumerate() {
                for (shard_idx, dist) in map {
                    group_shard_dists[g]
                        .entry(shard_idx)
                        .and_modify(|prev| {
                            if dist < *prev {
                                *prev = dist;
                            }
                        })
                        .or_insert(dist);
                }
            }
        }
        let coarse_shard_routing: Vec<Vec<usize>> = group_shard_dists
            .into_iter()
            .map(|dist_map| {
                let mut entries: Vec<(usize, f64)> = dist_map.into_iter().collect();
                entries.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                entries
                    .into_iter()
                    .map(|(shard_idx, _)| shard_idx)
                    .collect()
            })
            .collect();
        (global_l0_centers, coarse_shard_routing)
    })
    .await
    .map_err(|_| Error::Dependency("global read tree coarse shard routing failed".into()))?;

    publish_global_read_tree(
        blobs,
        tenant,
        logical_index,
        schema,
        shard_ids,
        global_l0_centers,
        coarse_shard_routing,
        raw_per_shard,
        shard_manifest_digests,
        eff_multi,
        prior_head_etag,
    )
    .await
}

fn validate_tree_manifest(
    manifest: &GlobalReadTreeManifest,
    tenant: &str,
    logical_index: &str,
    tree_uuid: &str,
) -> Result<()> {
    if manifest.format_version != GLOBAL_READ_TREE_FORMAT_VERSION
        || manifest.tenant != tenant
        || manifest.logical_index != logical_index
        || manifest.shard_count == 0
        || manifest.shard_count > MAX_LOGICAL_SHARDS
        || manifest.shard_ids.len() != manifest.shard_count
        || manifest.l0_count == 0
        || manifest.l0_count > MAX_GLOBAL_READ_TREE_L0_CLUSTERS
        || manifest.coarse_shard_routing.len() != manifest.l0_count
        || manifest.l0_centers.is_empty()
        || manifest.l0_centers.len() > MAX_HIERARCHICAL_L0_CENTER_OBJECTS
    {
        return Err(corrupt("global read tree manifest bounds invalid"));
    }
    for shard_id in &manifest.shard_ids {
        if shard_id.tenant != tenant {
            return Err(corrupt("global read tree shard tenant mismatch"));
        }
    }
    let tree_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}/{tree_uuid}");
    for (page, reference) in manifest.l0_centers.iter().enumerate() {
        checked_reference(reference, &format!("{tree_prefix}/l0-centers/{page}"))?;
    }
    for group_shards in &manifest.coarse_shard_routing {
        let mut seen = BTreeSet::new();
        for &shard_idx in group_shards {
            if shard_idx >= manifest.shard_count || !seen.insert(shard_idx) {
                return Err(corrupt("global read tree shard routing invalid"));
            }
        }
    }
    if (!manifest.shard_manifest_digests.is_empty()
        && manifest.shard_manifest_digests.len() != manifest.shard_count)
        || (!manifest.shard_rep_counts.is_empty()
            && manifest.shard_rep_counts.len() != manifest.shard_count)
    {
        return Err(corrupt("global read tree shard rep cache length mismatch"));
    }
    if manifest
        .shard_rep_counts
        .iter()
        .any(|&c| c > MAX_SAMPLES_PER_SHARD as u32)
    {
        return Err(corrupt("global read tree shard rep count exceeds limit"));
    }
    let total_vecs = manifest
        .shard_rep_counts
        .iter()
        .try_fold(0usize, |acc, &c| acc.checked_add(c as usize))
        .ok_or_else(|| corrupt("global read tree shard rep count overflow"))?;
    if total_vecs == 0 {
        if !manifest.shard_rep_objects.is_empty() {
            return Err(corrupt(
                "global read tree zero shard reps with non-empty objects",
            ));
        }
    } else if manifest.shard_rep_objects.is_empty()
        || manifest.shard_rep_objects.len() > MAX_GLOBAL_TREE_SHARD_REP_OBJECTS
        || manifest.shard_manifest_digests.len() != manifest.shard_count
        || manifest.shard_rep_counts.len() != manifest.shard_count
    {
        return Err(corrupt("global read tree shard rep cache bounds invalid"));
    }
    if !manifest.shard_rep_objects.is_empty() {
        for (page, reference) in manifest.shard_rep_objects.iter().enumerate() {
            checked_reference(reference, &format!("{tree_prefix}/shard-reps/{page}"))?;
        }
    }
    Ok(())
}

pub async fn load_global_read_tree(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
) -> Result<Option<LoadedGlobalReadTree>> {
    if tenant.is_empty() || logical_index.is_empty() {
        return Err(Error::Invalid(
            "global read tree tenant and index required".into(),
        ));
    }
    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let head_key = format!("{base_prefix}/head");
    let Some((head_bytes, _)) = blobs.read_global_tree_head(&head_key).await? else {
        return Ok(None);
    };
    let head: GlobalReadTreeHead = decode(&head_bytes)?;
    if uuid::Uuid::parse_str(&head.tree_uuid)
        .ok()
        .is_none_or(|parsed| parsed.to_string() != head.tree_uuid)
    {
        return Err(corrupt("global read tree head UUID invalid"));
    }
    let expected_manifest_key = format!("{base_prefix}/{}/manifest", head.tree_uuid);
    checked_reference(&head.manifest, &expected_manifest_key)?;

    let manifest_payload = blobs.get(&head.manifest).await?;
    let manifest = decode_global_tree_manifest(&manifest_payload)?;
    if head.shard_count != manifest.shard_count {
        return Err(corrupt("global read tree head shard_count mismatch"));
    }
    validate_tree_manifest(&manifest, tenant, logical_index, &head.tree_uuid)?;
    let l0_centers =
        fetch_and_decode_global_centers(blobs, &manifest.l0_centers, manifest.l0_count).await?;
    let l0_centers_f32 = s3v_index::FlatCentersF32::from_f64_rows(&l0_centers);
    let l0_centers = if l0_centers_f32.is_some() {
        Vec::new()
    } else {
        l0_centers
    };
    Ok(Some(LoadedGlobalReadTree {
        manifest,
        l0_centers,
        l0_centers_f32,
    }))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalTreeOrphanScanReport {
    pub scanned: usize,
    pub deleted: usize,
    pub skipped_young: usize,
    pub skipped_protected: usize,
    pub truncated: bool,
}

async fn read_active_global_tree_prefix(
    blobs: &crate::storage::ObjectStoreBlob,
    base_prefix: &str,
    head_key: &str,
) -> Result<Option<String>> {
    let Some((head_bytes, _)) = blobs.read_global_tree_head(head_key).await? else {
        return Ok(None);
    };
    let head: GlobalReadTreeHead = decode(&head_bytes)?;
    if uuid::Uuid::parse_str(&head.tree_uuid)
        .ok()
        .is_none_or(|parsed| parsed.to_string() != head.tree_uuid)
    {
        return Err(corrupt("global read tree head UUID invalid"));
    }
    let expected_manifest_key = format!("{base_prefix}/{}/manifest", head.tree_uuid);
    checked_reference(&head.manifest, &expected_manifest_key)?;
    Ok(Some(format!("{base_prefix}/{}/", head.tree_uuid)))
}

fn page_has_aged_global_tree_candidate(
    entries: &[object_store::ObjectMeta],
    exact_prefix: &str,
    head_key: &str,
    active_prefix: Option<&str>,
    now_ms: u64,
) -> Result<bool> {
    for row in entries {
        let key = row.location.as_ref();
        if !key.starts_with(exact_prefix)
            || key == head_key
            || active_prefix.is_some_and(|prefix| key.starts_with(prefix))
            || s3v_format::layout::validate_global_read_tree_key(key).is_err()
        {
            continue;
        }
        let last_modified_ms: u64 = row
            .last_modified
            .timestamp_millis()
            .try_into()
            .map_err(|_| corrupt("invalid global read tree object timestamp"))?;
        if now_ms >= last_modified_ms
            && now_ms - last_modified_ms >= crate::storage::ORPHAN_GRACE_MS
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Reclaim aged superseded global read tree artifacts for one logical index,
/// protecting active `head`, active `head.tree_uuid/*`, and objects younger than `ORPHAN_GRACE`.
pub async fn scan_global_tree_orphans(
    blobs: &crate::storage::ObjectStoreBlob,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    max_listed: usize,
    max_deletes: usize,
) -> Result<GlobalTreeOrphanScanReport> {
    const DEFAULT_GLOBAL_TREE_LIST_PAGE: usize = 256;
    scan_global_tree_orphans_with_page_size(
        blobs,
        tenant,
        logical_index,
        now_ms,
        max_listed,
        max_deletes,
        DEFAULT_GLOBAL_TREE_LIST_PAGE,
    )
    .await
}

async fn scan_global_tree_orphans_with_page_size(
    blobs: &crate::storage::ObjectStoreBlob,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    max_listed: usize,
    max_deletes: usize,
    page_size: usize,
) -> Result<GlobalTreeOrphanScanReport> {
    s3v_format::layout::validate_resource_id(tenant)?;
    s3v_format::layout::validate_resource_id(logical_index)?;

    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let head_key = format!("{base_prefix}/head");
    let exact_prefix = format!("{base_prefix}/");
    let list_prefix = object_store::path::Path::from(base_prefix.as_str());

    let initial_active = read_active_global_tree_prefix(blobs, &base_prefix, &head_key).await?;
    let mut remaining_budget = max_listed.max(1);
    let page_limit = page_size.max(1);
    let mut after: Option<object_store::path::Path> = None;
    let mut report = GlobalTreeOrphanScanReport::default();

    loop {
        if remaining_budget == 0 {
            report.truncated = true;
            break;
        }
        let batch_limit = remaining_budget.min(page_limit);
        let page = blobs
            .list_prefix_page(&list_prefix, after.as_ref(), batch_limit)
            .await?;
        remaining_budget = remaining_budget.saturating_sub(page.entries.len());
        if page.entries.is_empty() {
            break;
        }

        let has_aged = page_has_aged_global_tree_candidate(
            &page.entries,
            &exact_prefix,
            &head_key,
            initial_active.as_deref(),
            now_ms,
        )?;
        let latest_active = if has_aged {
            read_active_global_tree_prefix(blobs, &base_prefix, &head_key).await?
        } else {
            None
        };

        let mut last_key: Option<String> = None;
        for row in page.entries {
            let key = row.location.to_string();
            if !key.starts_with(&exact_prefix) {
                last_key = Some(key);
                continue;
            }
            report.scanned += 1;
            if key == head_key
                || initial_active
                    .as_deref()
                    .is_some_and(|prefix| key.starts_with(prefix))
                || latest_active
                    .as_deref()
                    .is_some_and(|prefix| key.starts_with(prefix))
                || s3v_format::layout::validate_global_read_tree_key(&key).is_err()
            {
                report.skipped_protected += 1;
                last_key = Some(key);
                continue;
            }
            let last_modified_ms: u64 = row
                .last_modified
                .timestamp_millis()
                .try_into()
                .map_err(|_| corrupt("invalid global read tree object timestamp"))?;
            if now_ms < last_modified_ms
                || now_ms - last_modified_ms < crate::storage::ORPHAN_GRACE_MS
            {
                report.skipped_young += 1;
                last_key = Some(key);
                continue;
            }
            if report.deleted >= max_deletes {
                report.truncated = true;
                return Ok(report);
            }
            blobs
                .delete_global_tree_orphan(tenant, logical_index, &key, now_ms, last_modified_ms)
                .await?;
            report.deleted += 1;
            last_key = Some(key);
        }

        if !page.has_more {
            break;
        }
        after = last_key
            .as_deref()
            .map(object_store::path::Path::parse)
            .transpose()
            .map_err(|_| corrupt("invalid global read tree listing cursor path"))?;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        checkpoint::{
            BuildCentroidTrainingBudget, BuildPageBudget, CentroidBuild, CompactEncoding,
            HierarchicalBuildConfig,
        },
        engine::{Engine, Principal},
        metadata::memory::MemoryMetadata,
        metrics::Metrics,
        model::{Document, FORMAT_VERSION, Snapshot, VersionedDocument},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use std::sync::Arc;

    #[tokio::test]
    async fn global_read_tree_roundtrip_build_load_cas_update_and_route_pruning() {
        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let tenant = "tenant-grt";
        let logical_index = "idx-grt-001";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };

        // Missing head yields Ok(None).
        assert!(
            load_global_read_tree(blobs.as_ref(), tenant, logical_index)
                .await
                .unwrap()
                .is_none()
        );

        let shard_ids: Vec<IndexId> = (0..8)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("shard-{i:04}"),
            })
            .collect();

        // Empty shards reject cleanly.
        for shard_id in &shard_ids {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
        }
        assert!(
            build_and_publish_global_read_tree(
                blobs.as_ref(),
                metadata.as_ref(),
                tenant,
                logical_index,
                &schema,
                &shard_ids,
                8,
                1,
            )
            .await
            .is_err()
        );

        // Populate each shard `s` with vectors pointing sharply along basis axis `s % 8`.
        for (shard_idx, shard_id) in shard_ids.iter().enumerate() {
            let writer = engine
                .claim_writer(&principal, shard_id, "grt-writer")
                .await
                .unwrap();
            let mut mutations = Vec::new();
            for j in 0..8usize {
                let mut vec = vec![0.01_f32; 8];
                vec[shard_idx] = 1.0 + (j as f32) * 0.01;
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("doc-{shard_idx:02}-{j:02}"),
                        vector: vec,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                });
            }
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("wal-{shard_idx}"),
                    mutations,
                )
                .await
                .unwrap();
        }

        // First build publishes via PutMode::Create.
        let head_v1 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            1,
        )
        .await
        .unwrap();
        assert_eq!(head_v1.shard_count, 8);

        let loaded = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .expect("global read tree head present");
        assert_eq!(loaded.manifest.shard_count, 8);
        assert_eq!(loaded.manifest.shard_ids, shard_ids);
        assert_eq!(loaded.l0_count(), 8);
        assert!(loaded.l0_centers_f32.is_some());
        assert!(loaded.l0_centers.is_empty());

        // Query aligned to shard 5 must route shard 5 first in `<= 2` shards.
        let mut q5 = vec![0.0_f32; 8];
        q5[5] = 1.0;
        let routed = loaded.route_shards(Metric::Cosine, &q5, 2);
        assert!(!routed.is_empty() && routed.len() <= 2);
        assert_eq!(routed[0], 5);

        // Checkpoint shard 5 to Hierarchical IVF and verify rebuild updates head via CAS.
        let mut cp_docs = BTreeMap::new();
        for j in 0..8u64 {
            let mut vec = vec![0.01_f32; 8];
            vec[5] = 1.0 + (j as f32) * 0.01;
            let key = format!("doc-05-{j:02}");
            cp_docs.insert(
                key.clone(),
                VersionedDocument {
                    sequence: j + 1,
                    document: Document {
                        key,
                        vector: vec,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            );
        }
        let page_budget =
            BuildPageBudget::new(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let train_budget =
            BuildCentroidTrainingBudget::new(8 * 1024 * 1024, Arc::new(Metrics::default()))
                .unwrap();
        let cp_obj = super::super::save_vector_checkpoint_with_options(
            blobs.as_ref(),
            &shard_ids[5],
            &Snapshot {
                cursor: 8,
                schema: schema.clone(),
                wal_floor: 0,
                slot_cut: None,
                manifest: None,
                wal: vec![],
            },
            &BTreeSet::new(),
            cp_docs,
            &page_budget,
            Some(CentroidBuild {
                cpu: Arc::new(tokio::sync::Semaphore::new(2)),
                training_budget: train_budget,
                encoding: Some(CompactEncoding::RaBitQ),
                local_rerank: false,
                bundle_profile: None,
                scaled: None,
                hierarchical_ivf: Some(HierarchicalBuildConfig {
                    options: s3v_index::HierarchicalTrainingOptions {
                        l0_clusters: 2,
                        l1_per_l0: 2,
                        samples_per_centroid: 8,
                        ..Default::default()
                    },
                    spill_dir: None,
                    max_l1_delta_segments: 0,
                    columnar_rerank: None,
                }),
            }),
            true,
        )
        .await
        .unwrap()
        .unwrap();
        let pub_writer = engine
            .claim_writer(&principal, &shard_ids[5], "grt-cp-writer")
            .await
            .unwrap();
        let cp_manifest = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 8,
            object: cp_obj,
        };
        metadata
            .publish_manifest(crate::metadata::PublishManifestRequest {
                id: &shard_ids[5],
                writer: &pub_writer,
                expected_generation: 0,
                manifest: &cp_manifest,
            })
            .await
            .unwrap();

        let head_v2 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            2,
        )
        .await
        .unwrap();
        assert_ne!(head_v2.tree_uuid, head_v1.tree_uuid);

        let reloaded = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        let routed_v2 = reloaded.route_shards(Metric::Cosine, &q5, 2);
        assert!(routed_v2.contains(&5));
    }

    #[tokio::test]
    async fn global_read_tree_rejects_corrupt_head_or_manifest() {
        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let tenant = "tenant-grt-corrupt";
        let logical_index = "idx-bad";
        let head_key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/head");
        let bad_head = GlobalReadTreeHead {
            tree_uuid: uuid::Uuid::new_v4().to_string(),
            manifest: ObjectRef {
                key: format!(
                    "v1/tenants/{tenant}/global-trees/{logical_index}/wrong-uuid/manifest"
                ),
                sha256: "a".repeat(64),
                bytes: 128,
            },
            shard_count: 8,
            updated_at_ms: 1,
            multi_assign: None,
        };
        blobs
            .cas_put_global_tree_head(
                &head_key,
                Bytes::from(serde_json::to_vec(&bad_head).unwrap()),
                None,
            )
            .await
            .unwrap();
        assert!(matches!(
            load_global_read_tree(blobs.as_ref(), tenant, logical_index).await,
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    async fn global_read_tree_encrypted_build_load_and_route_roundtrip() {
        use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey, inspect_envelope};
        use object_store::ObjectStoreExt as _;

        let tenant = "tenant-grt-enc";
        let logical_index = "idx-grt-enc";
        let keys = LocalKeyManager::new(tenant.into(), "kek-v1".into(), SecretKey::new([42u8; 32]))
            .unwrap();
        let codec = Arc::new(EnvelopeCodec::new(Arc::new(keys)));

        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(
            ObjectStoreBlob::new(backend.clone())
                .with_encryption(codec)
                .with_conditional_blobs(),
        );
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };

        let shard_ids: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: if i == 0 {
                    logical_index.into()
                } else {
                    format!("shard-enc-{i:04}")
                },
            })
            .collect();

        for (shard_idx, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "enc-writer")
                .await
                .unwrap();
            let mut vec = vec![0.02_f32; 8];
            vec[shard_idx] = 1.0;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    "seed",
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{shard_idx}"),
                            vector: vec,
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
        }

        let head = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            4,
            1,
        )
        .await
        .unwrap();
        assert_eq!(head.shard_count, 4);

        // Verify stored `head` and `manifest` objects are real encrypted envelopes on storage.
        let head_key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/head");
        let raw_head = backend
            .get(&object_store::path::Path::from(head_key))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(
            inspect_envelope(&raw_head).unwrap().index.index,
            logical_index
        );

        let raw_manifest = backend
            .get(&object_store::path::Path::from(head.manifest.key.clone()))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(
            inspect_envelope(&raw_manifest).unwrap().index.index,
            logical_index
        );

        let loaded = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .expect("encrypted global read tree should load and decrypt");
        let mut q2 = vec![0.02_f32; 8];
        q2[2] = 1.0;
        let routed = loaded.route_shards(Metric::Cosine, &q2, 1);
        assert_eq!(routed, vec![2]);
    }

    #[tokio::test]
    async fn incremental_global_read_tree_rebuild_reuses_unchanged_shard_reps_and_accepts_legacy_manifest()
     {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingBlobStore {
            inner: Arc<dyn BlobStore>,
            shard_checkpoint_gets: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl BlobStore for CountingBlobStore {
            async fn put(&self, key: &str, value: Bytes) -> Result<ObjectRef> {
                self.inner.put(key, value).await
            }

            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                if reference.key.contains("/checkpoints/") {
                    self.shard_checkpoint_gets.fetch_add(1, Ordering::Relaxed);
                }
                self.inner.get(reference).await
            }

            async fn read_global_tree_head(
                &self,
                key: &str,
            ) -> Result<Option<(Bytes, Option<String>)>> {
                self.inner.read_global_tree_head(key).await
            }

            async fn cas_put_global_tree_head(
                &self,
                key: &str,
                bytes: Bytes,
                expected_etag: Option<&str>,
            ) -> Result<ObjectRef> {
                self.inner
                    .cas_put_global_tree_head(key, bytes, expected_etag)
                    .await
            }
        }

        let legacy_json = r#"{
            "format_version": 1,
            "tenant": "tenant-a",
            "logical_index": "idx-a",
            "shard_count": 1,
            "shard_ids": [{"tenant": "tenant-a", "index": "s0"}],
            "l0_count": 1,
            "l0_centers": [{"key": "v1/tenants/tenant-a/global-trees/idx-a/00000000-0000-0000-0000-000000000000/l0-centers/0", "sha256": "a", "bytes": 16}],
            "coarse_shard_routing": [[0]],
            "created_at_ms": 1
        }"#;
        let legacy: GlobalReadTreeManifest = serde_json::from_str(legacy_json).unwrap();
        assert!(legacy.shard_manifest_digests.is_empty());
        assert!(legacy.shard_rep_counts.is_empty());
        assert!(legacy.shard_rep_objects.is_empty());

        let backend = Arc::new(InMemory::new());
        let raw_blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let blobs = Arc::new(CountingBlobStore {
            inner: Arc::clone(&raw_blobs),
            shard_checkpoint_gets: AtomicUsize::new(0),
        });
        let metadata = Arc::new(MemoryMetadata::default());
        let tenant = "tenant-inc";
        let logical_index = "idx-inc";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("shard-{i:02}"),
            })
            .collect();
        let engine = Engine::new(metadata.clone(), Arc::clone(&raw_blobs))
            .with_vector_only_checkpoints(true);
        for (shard_ord, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "inc-writer")
                .await
                .unwrap();
            let mut vec = vec![0.02_f32; 8];
            vec[shard_ord] = 1.0;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("init-{shard_ord}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("k-{shard_ord}"),
                            vector: vec,
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        // Initial build reads each shard's checkpoint manifest/records (`> 0` checkpoint GETs).
        blobs.shard_checkpoint_gets.store(0, Ordering::Relaxed);
        let head1 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            4,
            1,
        )
        .await
        .unwrap();
        let first_build_gets = blobs.shard_checkpoint_gets.load(Ordering::Relaxed);
        assert!(first_build_gets >= 4);

        // Incremental rebuild with all 4 shards unchanged and clean (`wal.is_empty()`): ZERO shard checkpoint GETs!
        blobs.shard_checkpoint_gets.store(0, Ordering::Relaxed);
        let head2 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            4,
            1,
        )
        .await
        .unwrap();
        assert_eq!(head1, head2);
        assert_eq!(blobs.shard_checkpoint_gets.load(Ordering::Relaxed), 0);

        // Mutate and checkpoint ONLY shard 3 -> incremental rebuild re-reads only shard 3 (`< first_build_gets`, `>= 1`).
        let writer3 = engine
            .claim_writer(&principal, &shard_ids[3], "inc-writer-2")
            .await
            .unwrap();
        let mut shifted = vec![0.02_f32; 8];
        shifted[3] = 0.5;
        shifted[7] = 1.0;
        engine
            .apply(
                &principal,
                &shard_ids[3],
                &writer3,
                "shift-3",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "k-3-shifted".into(),
                        vector: shifted.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shard_ids[3], &writer3, 1)
            .await
            .unwrap();

        blobs.shard_checkpoint_gets.store(0, Ordering::Relaxed);
        let _head3 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            4,
            1,
        )
        .await
        .unwrap();
        let delta_gets = blobs.shard_checkpoint_gets.load(Ordering::Relaxed);
        assert!(delta_gets >= 1 && delta_gets < first_build_gets);

        let loaded = load_global_read_tree(raw_blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.route_shards(Metric::Cosine, &shifted, 1), vec![3]);
    }

    #[tokio::test]
    async fn global_read_tree_24_shards_succeeds_under_default_immutable_io_budget() {
        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        assert_eq!(blobs.io_budget().capacity(), (8, 16));
        let metadata = Arc::new(MemoryMetadata::default());
        let tenant = "tenant-24s";
        let logical_index = "idx-24s";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..24)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("shard-{i:02}"),
            })
            .collect();
        let engine =
            Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);

        for (shard_ord, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "writer-24s")
                .await
                .unwrap();
            let mut vec = vec![0.02_f32; 8];
            vec[shard_ord % 8] = 1.0;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("init-{shard_ord}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("k-{shard_ord}"),
                            vector: vec,
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        let head1 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            1,
        )
        .await
        .expect("initial 24-shard global read tree build must fit default IO budget");

        let head2 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            1,
        )
        .await
        .expect("cached incremental 24-shard global read tree rebuild must fit default IO budget");
        assert_ne!(head1.tree_uuid, head2.tree_uuid);

        let loaded = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.manifest.shard_count, 24);
    }

    #[tokio::test]
    async fn incremental_rebuild_all_unchanged_skips_checkpoint_gets_and_updates_multi_assign() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingBlobStore {
            inner: Arc<dyn BlobStore>,
            shard_checkpoint_gets: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl BlobStore for CountingBlobStore {
            async fn put(&self, key: &str, value: Bytes) -> Result<ObjectRef> {
                self.inner.put(key, value).await
            }

            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                if reference.key.contains("/checkpoints/") {
                    self.shard_checkpoint_gets.fetch_add(1, Ordering::Relaxed);
                }
                self.inner.get(reference).await
            }

            async fn read_global_tree_head(
                &self,
                key: &str,
            ) -> Result<Option<(Bytes, Option<String>)>> {
                self.inner.read_global_tree_head(key).await
            }

            async fn cas_put_global_tree_head(
                &self,
                key: &str,
                bytes: Bytes,
                expected_etag: Option<&str>,
            ) -> Result<ObjectRef> {
                self.inner
                    .cas_put_global_tree_head(key, bytes, expected_etag)
                    .await
            }
        }

        let backend = Arc::new(InMemory::new());
        let raw_blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let blobs = Arc::new(CountingBlobStore {
            inner: Arc::clone(&raw_blobs),
            shard_checkpoint_gets: AtomicUsize::new(0),
        });
        let metadata = Arc::new(MemoryMetadata::default());
        let tenant = "tenant-fast-inc";
        let logical_index = "idx-fast-inc";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("shard-{i:02}"),
            })
            .collect();
        let engine = Engine::new(metadata.clone(), Arc::clone(&raw_blobs))
            .with_vector_only_checkpoints(true);
        for (shard_ord, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "fast-writer")
                .await
                .unwrap();
            let mut vec = vec![0.02_f32; 8];
            vec[shard_ord] = 1.0;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("init-{shard_ord}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("k-{shard_ord}"),
                            vector: vec,
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        // Initial build reads shard checkpoints and builds with multi_assign=1.
        let head1 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            4,
            1,
        )
        .await
        .unwrap();

        // Unchanged rebuild with higher multi_assign=2 reuses L0 centers with zero checkpoint GETs
        // while recomputing coarse_shard_routing for the new multi_assign.
        blobs.shard_checkpoint_gets.store(0, Ordering::Relaxed);
        let head2 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            4,
            2,
        )
        .await
        .unwrap();
        assert_ne!(head1.tree_uuid, head2.tree_uuid);
        assert_eq!(blobs.shard_checkpoint_gets.load(Ordering::Relaxed), 0);

        let loaded1 = {
            let bytes = raw_blobs.get(&head1.manifest).await.unwrap();
            decode_global_tree_manifest(&bytes).unwrap()
        };
        let loaded2 = load_global_read_tree(raw_blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded2.manifest.l0_count, 4);
        let total_assigns_1: usize = loaded1.coarse_shard_routing.iter().map(Vec::len).sum();
        let total_assigns_2: usize = loaded2
            .manifest
            .coarse_shard_routing
            .iter()
            .map(Vec::len)
            .sum();
        assert!(total_assigns_2 > total_assigns_1);
        let mut q = vec![0.02_f32; 8];
        q[2] = 1.0;
        assert_eq!(loaded2.route_shards(Metric::Cosine, &q, 1), vec![2]);
    }

    #[test]
    fn route_shards_adaptive_prunes_distant_shards_and_preserves_tight_clusters() {
        let mut centers = Vec::with_capacity(6);
        let mut routing = Vec::with_capacity(6);
        for shard in 0..6usize {
            let mut center = vec![0.0_f64; 8];
            center[shard] = 1.0;
            centers.push(center);
            routing.push(vec![shard]);
        }
        // Group 1 sits close to group 0 so tight clusters keep >= min-probes + neighbors.
        centers[1] = vec![0.98, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let tree = LoadedGlobalReadTree {
            manifest: GlobalReadTreeManifest {
                format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                tenant: "t".into(),
                logical_index: "i".into(),
                shard_count: 6,
                shard_ids: (0..6)
                    .map(|i| IndexId {
                        tenant: "t".into(),
                        index: format!("s{i}"),
                    })
                    .collect(),
                l0_count: 6,
                l0_centers: Vec::new(),
                coarse_shard_routing: routing,
                shard_manifest_digests: Vec::new(),
                shard_rep_counts: Vec::new(),
                shard_rep_objects: Vec::new(),
                created_at_ms: 1,
            },
            l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers,
        };

        // Well-separated query around center 4 prunes down to min_probes (=2 for cap>=4).
        let mut separated = vec![0.0_f32; 8];
        separated[4] = 1.0;
        let pruned = tree.route_shards(Metric::Euclidean, &separated, 6);
        assert_eq!(pruned.len(), 2);
        assert_eq!(pruned[0], 4);
        assert_eq!(
            tree.route_shards_with_ratio(Metric::Euclidean, &separated, 6, f64::INFINITY)
                .len(),
            6
        );

        // Tight-cluster query between shard 0 and shard 1 preserves both shards within ratio.
        let tight = vec![0.99_f32, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let kept = tree.route_shards(Metric::Euclidean, &tight, 6);
        assert!(kept.len() >= 2 && kept.len() < 6);
        assert!(kept.contains(&0) && kept.contains(&1));

        // Filter-aware routing skips proven-empty shards and finds singleton shard 5 even when
        // query is anchored on center 0 (with cap = 2).
        let singleton =
            tree.route_shards_with_filter(Metric::Euclidean, &tight, 2, f64::INFINITY, |s| s == 5);
        assert_eq!(singleton, vec![5]);
        assert!(
            tree.route_shards_with_filter(Metric::Euclidean, &tight, 2, f64::INFINITY, |_| false)
                .is_empty()
        );
    }

    #[tokio::test]
    async fn concurrent_global_read_tree_builders_fence_predecessor_head_and_reject_stale_cas() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Barrier;

        struct BarrierHeadStore {
            inner: Arc<dyn BlobStore>,
            barrier: Arc<Barrier>,
            reads: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl BlobStore for BarrierHeadStore {
            async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
                self.inner.put(key, bytes).await
            }

            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                self.inner.get(reference).await
            }

            async fn read_global_tree_head(
                &self,
                key: &str,
            ) -> Result<Option<(Bytes, Option<String>)>> {
                let res = self.inner.read_global_tree_head(key).await?;
                if self.reads.fetch_add(1, Ordering::SeqCst) < 2 {
                    self.barrier.wait().await;
                }
                Ok(res)
            }

            async fn cas_put_global_tree_head(
                &self,
                key: &str,
                bytes: Bytes,
                expected_etag: Option<&str>,
            ) -> Result<ObjectRef> {
                self.inner
                    .cas_put_global_tree_head(key, bytes, expected_etag)
                    .await
            }
        }

        let backend = Arc::new(InMemory::new());
        let raw_blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), Arc::clone(&raw_blobs))
            .with_vector_only_checkpoints(true);
        let tenant = "tenant-fence";
        let logical_index = "idx-fence";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("shard-{i:02}"),
            })
            .collect();
        for (idx, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "fence-writer")
                .await
                .unwrap();
            let mut vec = vec![0.02_f32; 8];
            vec[idx] = 1.0;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("init-{idx}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{idx}"),
                            vector: vec,
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
        }

        // 1. Concurrent initial builders from absent head (None): first wins, second gets GenerationConflict.
        let store1 = Arc::new(BarrierHeadStore {
            inner: Arc::clone(&raw_blobs),
            barrier: Arc::new(Barrier::new(2)),
            reads: AtomicUsize::new(0),
        });
        let (r1, r2) = tokio::join!(
            build_and_publish_global_read_tree(
                store1.as_ref(),
                metadata.as_ref(),
                tenant,
                logical_index,
                &schema,
                &shard_ids,
                4,
                1,
            ),
            build_and_publish_global_read_tree(
                store1.as_ref(),
                metadata.as_ref(),
                tenant,
                logical_index,
                &schema,
                &shard_ids,
                4,
                1,
            ),
        );
        let outcomes = [r1, r2];
        assert_eq!(outcomes.iter().filter(|r| r.is_ok()).count(), 1);
        assert_eq!(
            outcomes
                .iter()
                .filter(|r| matches!(r, Err(Error::GenerationConflict)))
                .count(),
            1
        );

        // 2. Concurrent rebuilds from existing head v1: both capture v1's ETag; first wins, second fails with GenerationConflict.
        let store2 = Arc::new(BarrierHeadStore {
            inner: Arc::clone(&raw_blobs),
            barrier: Arc::new(Barrier::new(2)),
            reads: AtomicUsize::new(0),
        });
        let (u1, u2) = tokio::join!(
            build_and_publish_global_read_tree(
                store2.as_ref(),
                metadata.as_ref(),
                tenant,
                logical_index,
                &schema,
                &shard_ids,
                4,
                2,
            ),
            build_and_publish_global_read_tree(
                store2.as_ref(),
                metadata.as_ref(),
                tenant,
                logical_index,
                &schema,
                &shard_ids,
                4,
                2,
            ),
        );
        let winner_v2 = match (u1, u2) {
            (Ok(head), Err(Error::GenerationConflict))
            | (Err(Error::GenerationConflict), Ok(head)) => head,
            other => panic!("expected 1 Ok and 1 GenerationConflict, got {other:?}"),
        };

        // 3. Concurrent builds via build_and_publish_global_read_tree_from_representatives also fence predecessor.
        let reps: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|i| {
                let mut v = vec![0.02_f32; 8];
                v[i] = 1.0;
                vec![v]
            })
            .collect();
        let digests: Vec<String> = (0..4).map(|i| format!("{i:064x}")).collect();
        let store3 = Arc::new(BarrierHeadStore {
            inner: Arc::clone(&raw_blobs),
            barrier: Arc::new(Barrier::new(2)),
            reads: AtomicUsize::new(0),
        });
        let (rep1, rep2) = tokio::join!(
            build_and_publish_global_read_tree_from_representatives(
                store3.as_ref(),
                tenant,
                logical_index,
                &schema,
                &shard_ids,
                reps.clone(),
                digests.clone(),
                4,
                1,
            ),
            build_and_publish_global_read_tree_from_representatives(
                store3.as_ref(),
                tenant,
                logical_index,
                &schema,
                &shard_ids,
                reps,
                digests,
                4,
                1,
            ),
        );
        let winner_v3 = match (rep1, rep2) {
            (Ok(head), Err(Error::GenerationConflict))
            | (Err(Error::GenerationConflict), Ok(head)) => head,
            other => panic!("expected 1 Ok and 1 GenerationConflict, got {other:?}"),
        };
        assert_ne!(winner_v2.tree_uuid, winner_v3.tree_uuid);

        let loaded = load_global_read_tree(raw_blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        let mut q = vec![0.02_f32; 8];
        q[3] = 1.0;
        assert_eq!(loaded.route_shards(Metric::Cosine, &q, 1), vec![3]);
    }

    #[tokio::test]
    async fn scan_global_tree_orphans_reclaims_aged_superseded_trees_while_protecting_active_and_young()
     {
        use object_store::{
            CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
            ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
        };

        #[derive(Debug)]
        struct TimestampShiftStore {
            inner: Arc<InMemory>,
            young_prefix: String,
            shift: std::time::Duration,
        }

        impl TimestampShiftStore {
            fn adjust(&self, mut meta: ObjectMeta) -> ObjectMeta {
                if !meta.location.as_ref().contains(&self.young_prefix) {
                    meta.last_modified -= self.shift;
                }
                meta
            }
        }

        impl std::fmt::Display for TimestampShiftStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "TimestampShiftStore")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for TimestampShiftStore {
            async fn put_opts(
                &self,
                l: &Path,
                p: PutPayload,
                o: PutOptions,
            ) -> object_store::Result<PutResult> {
                self.inner.put_opts(l, p, o).await
            }
            async fn put_multipart_opts(
                &self,
                l: &Path,
                o: PutMultipartOptions,
            ) -> object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(l, o).await
            }
            async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
                let mut res = self.inner.get_opts(l, o).await?;
                res.meta = self.adjust(res.meta);
                Ok(res)
            }
            fn delete_stream(
                &self,
                locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
                self.inner.delete_stream(locs)
            }
            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
                let young_prefix = self.young_prefix.clone();
                let shift = self.shift;
                self.inner
                    .list(prefix)
                    .map(move |item| {
                        item.map(|mut meta| {
                            if !meta.location.as_ref().contains(&young_prefix) {
                                meta.last_modified -= shift;
                            }
                            meta
                        })
                    })
                    .boxed()
            }
            async fn list_with_delimiter(
                &self,
                p: Option<&Path>,
            ) -> object_store::Result<ListResult> {
                self.inner.list_with_delimiter(p).await
            }
            async fn copy_opts(
                &self,
                f: &Path,
                t: &Path,
                o: CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(f, t, o).await
            }
        }

        let inner = Arc::new(InMemory::new());
        let young_uuid = uuid::Uuid::new_v4().to_string();
        let shift = std::time::Duration::from_millis(crate::storage::ORPHAN_GRACE_MS + 60_000);
        let backend = Arc::new(TimestampShiftStore {
            inner: Arc::clone(&inner),
            young_prefix: young_uuid.clone(),
            shift,
        });
        let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine =
            Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
        let tenant = "tenant-grt-gc";
        let logical_index = "idx-grt-gc";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("shard-{i:02}"),
            })
            .collect();
        for (idx, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "gc-writer")
                .await
                .unwrap();
            let mut vec = vec![0.02_f32; 8];
            vec[idx] = 1.0;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("init-{idx}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{idx}"),
                            vector: vec,
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
        }

        let head_v1 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            4,
            1,
        )
        .await
        .unwrap();
        let head_v2 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            4,
            2,
        )
        .await
        .unwrap();
        assert_ne!(head_v1.tree_uuid, head_v2.tree_uuid);

        // Stage a young in-flight tree UUID artifact and an unrecognized non-canonical key.
        let young_manifest_key =
            format!("v1/tenants/{tenant}/global-trees/{logical_index}/{young_uuid}/manifest");
        let young_centers_key =
            format!("v1/tenants/{tenant}/global-trees/{logical_index}/{young_uuid}/l0-centers/0");
        let unrecognized_key =
            format!("v1/tenants/{tenant}/global-trees/{logical_index}/custom-note");
        for k in [&young_manifest_key, &young_centers_key, &unrecognized_key] {
            blobs.put(k, Bytes::from_static(b"keep-me")).await.unwrap();
        }

        let now_ms = now_epoch_ms().unwrap();
        let report = scan_global_tree_orphans_with_page_size(
            blobs.as_ref(),
            tenant,
            logical_index,
            now_ms,
            100,
            100,
            2,
        )
        .await
        .unwrap();

        assert!(!report.truncated);
        // v1 has manifest + l0-centers/0 + shard-reps/0 = 3 objects.
        assert_eq!(report.deleted, 3);
        assert_eq!(report.skipped_young, 2);
        // Active head + v2 (manifest + l0-centers/0 + shard-reps/0) + unrecognized = 5.
        assert_eq!(report.skipped_protected, 5);

        let v1_prefix = format!(
            "v1/tenants/{tenant}/global-trees/{logical_index}/{}/",
            head_v1.tree_uuid
        );
        let v2_prefix = format!(
            "v1/tenants/{tenant}/global-trees/{logical_index}/{}/",
            head_v2.tree_uuid
        );
        let remaining: Vec<String> = inner
            .list(Some(&Path::from(format!(
                "v1/tenants/{tenant}/global-trees/{logical_index}"
            ))))
            .map_ok(|m| m.location.to_string())
            .try_collect()
            .await
            .unwrap();
        assert!(
            !remaining.iter().any(|k| k.starts_with(&v1_prefix)),
            "superseded v1 artifacts must all be reclaimed: {remaining:?}"
        );
        assert!(
            remaining
                .iter()
                .any(|k| k == &format!("v1/tenants/{tenant}/global-trees/{logical_index}/head"))
        );
        assert!(remaining.iter().any(|k| k.starts_with(&v2_prefix)));
        assert!(remaining.contains(&young_manifest_key));
        assert!(remaining.contains(&young_centers_key));
        assert!(remaining.contains(&unrecognized_key));

        let loaded = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.manifest.l0_count, 4);
    }

    #[tokio::test]
    async fn global_read_tree_noop_rebuild_skips_puts_when_no_shards_changed() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingPutBlobStore {
            inner: Arc<dyn BlobStore>,
            put_calls: AtomicUsize,
            cas_put_head_calls: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl BlobStore for CountingPutBlobStore {
            async fn put(&self, key: &str, value: Bytes) -> Result<ObjectRef> {
                self.put_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.put(key, value).await
            }

            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                self.inner.get(reference).await
            }

            async fn read_global_tree_head(
                &self,
                key: &str,
            ) -> Result<Option<(Bytes, Option<String>)>> {
                self.inner.read_global_tree_head(key).await
            }

            async fn cas_put_global_tree_head(
                &self,
                key: &str,
                bytes: Bytes,
                expected_etag: Option<&str>,
            ) -> Result<ObjectRef> {
                self.cas_put_head_calls.fetch_add(1, Ordering::Relaxed);
                self.inner
                    .cas_put_global_tree_head(key, bytes, expected_etag)
                    .await
            }
        }

        let backend = Arc::new(InMemory::new());
        let raw_blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let counting_blobs = Arc::new(CountingPutBlobStore {
            inner: Arc::clone(&raw_blobs),
            put_calls: AtomicUsize::new(0),
            cas_put_head_calls: AtomicUsize::new(0),
        });
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), Arc::clone(&raw_blobs))
            .with_vector_only_checkpoints(true);
        let tenant = "tenant-grt-noop";
        let logical_index = "idx-grt-noop";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..8)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("shard-{i:02}"),
            })
            .collect();

        for (shard_ord, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "noop-writer")
                .await
                .unwrap();
            let mut vec = vec![0.01_f32; 8];
            vec[shard_ord] = 1.0;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("init-{shard_ord}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{shard_ord:02}"),
                            vector: vec,
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        let head_v1 = build_and_publish_global_read_tree(
            counting_blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            2,
        )
        .await
        .unwrap();
        assert!(counting_blobs.put_calls.load(Ordering::Relaxed) > 0);
        assert_eq!(counting_blobs.cas_put_head_calls.load(Ordering::Relaxed), 1);

        counting_blobs.put_calls.store(0, Ordering::Relaxed);
        counting_blobs
            .cas_put_head_calls
            .store(0, Ordering::Relaxed);

        let head_v2 = build_and_publish_global_read_tree(
            counting_blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            2,
        )
        .await
        .unwrap();
        assert_eq!(counting_blobs.put_calls.load(Ordering::Relaxed), 0);
        assert_eq!(counting_blobs.cas_put_head_calls.load(Ordering::Relaxed), 0);
        assert_eq!(head_v2, head_v1);
    }

    #[tokio::test]
    async fn global_read_tree_delta_update_reuses_l0_centers_updates_changed_shard_and_preserves_fencing()
     {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct StaleHeadRaceStore {
            inner: Arc<dyn BlobStore>,
            raced: AtomicBool,
        }

        #[async_trait::async_trait]
        impl BlobStore for StaleHeadRaceStore {
            async fn put(&self, key: &str, value: Bytes) -> Result<ObjectRef> {
                self.inner.put(key, value).await
            }

            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                self.inner.get(reference).await
            }

            async fn read_global_tree_head(
                &self,
                key: &str,
            ) -> Result<Option<(Bytes, Option<String>)>> {
                let res = self.inner.read_global_tree_head(key).await?;
                if !self.raced.swap(true, Ordering::SeqCst)
                    && let Some((head_bytes, etag)) = res.as_ref()
                {
                    let mut competing_head: GlobalReadTreeHead = decode(head_bytes)?;
                    competing_head.updated_at_ms = competing_head.updated_at_ms.saturating_add(1);
                    let competing_bytes = Bytes::from(serde_json::to_vec(&competing_head)?);
                    self.inner
                        .cas_put_global_tree_head(key, competing_bytes, etag.as_deref())
                        .await?;
                }
                Ok(res)
            }

            async fn cas_put_global_tree_head(
                &self,
                key: &str,
                bytes: Bytes,
                expected_etag: Option<&str>,
            ) -> Result<ObjectRef> {
                self.inner
                    .cas_put_global_tree_head(key, bytes, expected_etag)
                    .await
            }
        }

        let backend = Arc::new(InMemory::new());
        let blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine =
            Engine::new(metadata.clone(), Arc::clone(&blobs)).with_vector_only_checkpoints(true);
        let tenant = "tenant-grt-delta";
        let logical_index = "idx-grt-delta";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..8)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("shard-{i:02}"),
            })
            .collect();

        for (shard_ord, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "delta-writer")
                .await
                .unwrap();
            let mut vec = vec![0.0_f32; 8];
            vec[shard_ord] = 1.0;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("init-{shard_ord}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{shard_ord:02}-00"),
                            vector: vec,
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        let head_v1 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            1,
        )
        .await
        .unwrap();
        let tree_v1 = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();

        // Mutate and checkpoint ONLY shard 2 so its vector now aligns toward axis 6.
        let writer2 = engine
            .claim_writer(&principal, &shard_ids[2], "delta-writer-2")
            .await
            .unwrap();
        let mut vec2 = vec![0.0_f32; 8];
        vec2[6] = 1.0;
        vec2[2] = 0.25;
        engine
            .apply(
                &principal,
                &shard_ids[2],
                &writer2,
                "move-2-to-6",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "doc-02-00".into(),
                        vector: vec2,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shard_ids[2], &writer2, 1)
            .await
            .unwrap();

        let head_v2 = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            1,
        )
        .await
        .unwrap();
        assert_ne!(head_v2.tree_uuid, head_v1.tree_uuid);

        let tree_v2 = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        assert!(tree_v2.l0_centers_f32.is_some());
        assert_eq!(tree_v2.l0_centers_f32, tree_v1.l0_centers_f32);
        assert_eq!(tree_v2.l0_centers, tree_v1.l0_centers);

        // Untouched 7 shards keep exact routing in every group and route queries identically.
        for g in 0..tree_v1.manifest.l0_count {
            let v1_untouched: Vec<usize> = tree_v1.manifest.coarse_shard_routing[g]
                .iter()
                .copied()
                .filter(|&s| s != 2)
                .collect();
            let v2_untouched: Vec<usize> = tree_v2.manifest.coarse_shard_routing[g]
                .iter()
                .copied()
                .filter(|&s| s != 2)
                .collect();
            assert_eq!(v2_untouched, v1_untouched);
        }
        for shard_ord in [0usize, 1, 3, 4, 5, 6, 7] {
            let mut q = vec![0.0_f32; 8];
            q[shard_ord] = 1.0;
            assert_eq!(tree_v2.route_shards(Metric::Cosine, &q, 1), vec![shard_ord]);
        }

        // Changed shard 2 moved out of its prior group and into axis 6's group behind shard 6.
        let shard2_groups_v1: Vec<usize> = tree_v1
            .manifest
            .coarse_shard_routing
            .iter()
            .enumerate()
            .filter_map(|(g, shards)| shards.contains(&2).then_some(g))
            .collect();
        let shard2_groups_v2: Vec<usize> = tree_v2
            .manifest
            .coarse_shard_routing
            .iter()
            .enumerate()
            .filter_map(|(g, shards)| shards.contains(&2).then_some(g))
            .collect();
        let shard6_group = tree_v2
            .manifest
            .coarse_shard_routing
            .iter()
            .position(|shards| shards.contains(&6))
            .expect("shard 6 must belong to a group");
        assert_ne!(shard2_groups_v2, shard2_groups_v1);
        assert_eq!(shard2_groups_v2, vec![shard6_group]);
        assert_eq!(
            tree_v2.manifest.coarse_shard_routing[shard6_group],
            vec![6, 2]
        );

        // Mutate 1 of 8 shards again and inject a stale prior_head_etag race -> GenerationConflict.
        let writer3 = engine
            .claim_writer(&principal, &shard_ids[3], "delta-writer-3")
            .await
            .unwrap();
        let mut shifted3 = vec![0.01_f32; 8];
        shifted3[5] = 1.0;
        engine
            .apply(
                &principal,
                &shard_ids[3],
                &writer3,
                "move-3-to-5",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "doc-03-00".into(),
                        vector: shifted3,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shard_ids[3], &writer3, 1)
            .await
            .unwrap();

        let racing_store = StaleHeadRaceStore {
            inner: Arc::clone(&blobs),
            raced: AtomicBool::new(false),
        };
        let conflict = build_and_publish_global_read_tree(
            &racing_store,
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            1,
        )
        .await;
        assert!(matches!(conflict, Err(Error::GenerationConflict)));
    }

    #[test]
    fn route_shards_exact_parity_across_shard_counts_and_edge_cases() {
        let make_tree = |shard_count: usize,
                         centers: Vec<Vec<f64>>,
                         routing: Vec<Vec<usize>>|
         -> (LoadedGlobalReadTree, LoadedGlobalReadTree) {
            let l0_count = centers.len();
            let manifest = GlobalReadTreeManifest {
                format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                tenant: "t".into(),
                logical_index: "i".into(),
                shard_count,
                shard_ids: (0..shard_count)
                    .map(|i| IndexId {
                        tenant: "t".into(),
                        index: format!("s{i:03}"),
                    })
                    .collect(),
                l0_count,
                l0_centers: Vec::new(),
                coarse_shard_routing: routing,
                shard_manifest_digests: Vec::new(),
                shard_rep_counts: Vec::new(),
                shard_rep_objects: Vec::new(),
                created_at_ms: 1,
            };
            let tree_f32 = LoadedGlobalReadTree {
                manifest: manifest.clone(),
                l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
                l0_centers: Vec::new(),
            };
            assert!(tree_f32.l0_centers_f32.is_some());
            let tree_f64 = LoadedGlobalReadTree {
                manifest,
                l0_centers_f32: None,
                l0_centers: centers,
            };
            (tree_f32, tree_f64)
        };

        for shard_count in [8usize, 64, 256, 512, 1024] {
            let l0_count = shard_count.max(24);
            let mut centers = Vec::with_capacity(l0_count);
            let mut routing = Vec::with_capacity(l0_count);
            for g in 0..l0_count {
                // Groups 2 and 3 share the exact same center to exercise ordinal tie-breaking.
                let coord = if g == 3 { 2 } else { g } as f64 * 0.5;
                centers.push(vec![coord, 0.0, 0.0, 0.0]);
                let shards = match g {
                    0 => vec![shard_count - 1, 1, 0],
                    1 => vec![1, 2, shard_count - 1],
                    2 => vec![3, 0],
                    3 => vec![4, 3],
                    _ => vec![g % shard_count, (g + 1) % shard_count],
                };
                routing.push(shards);
            }
            let (tree_f32, tree_f64) = make_tree(shard_count, centers, routing);

            // 1. Dedup order, high shard bits, and ordinal tie-breaking.
            let q_zero = [0.0_f32, 0.0, 0.0, 0.0];
            let got_f32 =
                tree_f32.route_shards_with_ratio(Metric::Euclidean, &q_zero, 5, f64::INFINITY);
            let got_f64 =
                tree_f64.route_shards_with_ratio(Metric::Euclidean, &q_zero, 5, f64::INFINITY);
            assert_eq!(got_f32, vec![shard_count - 1, 1, 0, 2, 3]);
            assert_eq!(got_f32, got_f64, "shard_count={shard_count}");

            // 2. Distance-ratio cutoff at zero best_dist and non-zero best_dist.
            let cutoff_zero_f32 =
                tree_f32.route_shards_with_ratio(Metric::Euclidean, &q_zero, shard_count, 1.6);
            let cutoff_zero_f64 =
                tree_f64.route_shards_with_ratio(Metric::Euclidean, &q_zero, shard_count, 1.6);
            assert_eq!(cutoff_zero_f32, vec![shard_count - 1, 1, 0]);
            assert_eq!(cutoff_zero_f32, cutoff_zero_f64);

            let q_mid = [0.375_f32, 0.0, 0.0, 0.0];
            let cutoff_mid_f32 =
                tree_f32.route_shards_with_ratio(Metric::Euclidean, &q_mid, shard_count, 1.6);
            let cutoff_mid_f64 =
                tree_f64.route_shards_with_ratio(Metric::Euclidean, &q_mid, shard_count, 1.6);
            assert_eq!(cutoff_mid_f32, vec![1, 2, shard_count - 1]);
            assert_eq!(cutoff_mid_f32, cutoff_mid_f64);

            // 3. Full shard coverage from high-end query exercises every bit word up to shard_count - 1.
            let q_high = [((l0_count - 1) as f32) * 0.5, 0.0, 0.0, 0.0];
            let full_f32 = tree_f32.route_shards_with_ratio(
                Metric::Euclidean,
                &q_high,
                shard_count,
                f64::INFINITY,
            );
            let full_f64 = tree_f64.route_shards_with_ratio(
                Metric::Euclidean,
                &q_high,
                shard_count,
                f64::INFINITY,
            );
            assert_eq!(full_f32, full_f64, "shard_count={shard_count}");
            assert_eq!(full_f32.len(), shard_count);
            let unique: BTreeSet<usize> = full_f32.iter().copied().collect();
            assert_eq!(unique.len(), shard_count);

            // 4. Full-rank fallback when top_l0_bound (=16 for cap=4) has complete shard overlap.
            let fb_count = shard_count.max(32);
            let mut fb_centers = Vec::with_capacity(fb_count);
            let mut fb_routing = Vec::with_capacity(fb_count);
            for g in 0..fb_count {
                fb_centers.push(vec![(g as f64) * 0.5, 0.0, 0.0, 0.0]);
                if g < 20 {
                    fb_routing.push(vec![shard_count - 1, 0]);
                } else {
                    fb_routing.push(vec![(g - 19) % shard_count]);
                }
            }
            let (fb_f32, fb_f64) = make_tree(shard_count, fb_centers, fb_routing);
            let fallback_f32 =
                fb_f32.route_shards_with_ratio(Metric::Euclidean, &q_zero, 4, f64::INFINITY);
            let fallback_f64 =
                fb_f64.route_shards_with_ratio(Metric::Euclidean, &q_zero, 4, f64::INFINITY);
            assert_eq!(fallback_f32, vec![shard_count - 1, 0, 1, 2]);
            assert_eq!(fallback_f32, fallback_f64, "shard_count={shard_count}");
        }

        // Verify inline (<= 1_024) vs heap (> 1_024) ShardBitSet boundaries directly.
        let mut inline_seen = ShardBitSet::new(512);
        assert!(inline_seen.is_inline());
        for idx in [0, 63, 64, 255, 256, 511] {
            assert!(inline_seen.insert(idx));
            assert!(!inline_seen.insert(idx));
        }

        let mut mid_seen = ShardBitSet::new(600);
        assert!(mid_seen.is_inline());
        for idx in [0, 511, 512, 599] {
            assert!(mid_seen.insert(idx));
            assert!(!mid_seen.insert(idx));
        }

        let mut inline_max_seen = ShardBitSet::new(INLINE_SHARD_BITSET_BITS);
        assert!(inline_max_seen.is_inline());
        for idx in [0, 511, 512, 1023] {
            assert!(inline_max_seen.insert(idx));
            assert!(!inline_max_seen.insert(idx));
        }

        for count in [INLINE_SHARD_BITSET_BITS + 1, 2048, MAX_LOGICAL_SHARDS] {
            let mut heap_seen = ShardBitSet::new(count);
            assert!(!heap_seen.is_inline(), "count={count} must spill to heap");
            let mut probes = vec![0usize, 511, 512, 1023, 1024];
            if count - 1 > 1024 {
                probes.push(count - 1);
            }
            for idx in probes {
                assert!(heap_seen.insert(idx), "count={count}, idx={idx}");
                assert!(!heap_seen.insert(idx), "count={count}, idx={idx}");
            }
        }
    }

    #[test]
    fn route_shards_crossing_inline_boundary() {
        for shard_count in [511usize, 512, 513, 768, 1023, 1024] {
            let l0_count = shard_count.max(32);
            let mut centers = Vec::with_capacity(l0_count);
            let mut routing = Vec::with_capacity(l0_count);
            for g in 0..l0_count {
                centers.push(vec![g as f64 * 0.25, 0.0, 0.0, 0.0]);
                let shards = match g {
                    0 => vec![shard_count - 1, shard_count / 2, 0],
                    1 => vec![0, shard_count - 1, 511.min(shard_count - 1), 1],
                    2 => vec![512.min(shard_count - 1), 2],
                    _ => vec![g % shard_count, (g + 3) % shard_count],
                };
                routing.push(shards);
            }
            let manifest = GlobalReadTreeManifest {
                format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                tenant: "t".into(),
                logical_index: "i".into(),
                shard_count,
                shard_ids: (0..shard_count)
                    .map(|i| IndexId {
                        tenant: "t".into(),
                        index: format!("s{i:04}"),
                    })
                    .collect(),
                l0_count,
                l0_centers: Vec::new(),
                coarse_shard_routing: routing,
                shard_manifest_digests: Vec::new(),
                shard_rep_counts: Vec::new(),
                shard_rep_objects: Vec::new(),
                created_at_ms: 1,
            };
            let tree_f32 = LoadedGlobalReadTree {
                manifest: manifest.clone(),
                l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
                l0_centers: Vec::new(),
            };
            assert!(tree_f32.l0_centers_f32.is_some());
            let tree_f64 = LoadedGlobalReadTree {
                manifest,
                l0_centers_f32: None,
                l0_centers: centers,
            };
            let q = [0.0_f32, 0.0, 0.0, 0.0];
            let got_f32 = tree_f32.route_shards_with_ratio(Metric::Euclidean, &q, 8, f64::INFINITY);
            let got_f64 = tree_f64.route_shards_with_ratio(Metric::Euclidean, &q, 8, f64::INFINITY);
            assert_eq!(got_f32, got_f64, "shard_count={shard_count}");
            assert_eq!(got_f32.len(), 8, "shard_count={shard_count}");
            let unique: std::collections::BTreeSet<usize> = got_f32.iter().copied().collect();
            assert_eq!(
                unique.len(),
                got_f32.len(),
                "duplicate shards for {shard_count}"
            );
            assert!(
                got_f32.iter().all(|&s| s < shard_count),
                "out-of-range shard for {shard_count}"
            );
            assert_eq!(
                got_f32[0],
                shard_count - 1,
                "high shard missing for {shard_count}"
            );

            let all_probed =
                tree_f32.route_shards_with_ratio(Metric::Euclidean, &q, shard_count, f64::INFINITY);
            assert_eq!(all_probed.len(), shard_count, "shard_count={shard_count}");
        }
    }

    #[test]
    fn route_remaining_shards_orders_by_proximity_excludes_probed_and_falls_back() {
        let shard_count = 10usize;
        // Group 0 -> shard 9, Group 1 -> shard 3, Group 2 -> shard 7, Group 3 -> shard 1.
        // Shards {0, 2, 4, 5, 6, 8} are omitted from coarse routing to exercise fallback order.
        let centers = vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![2.0, 0.0, 0.0, 0.0],
            vec![3.0, 0.0, 0.0, 0.0],
        ];
        let routing = vec![vec![9], vec![3], vec![7], vec![1]];
        let manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: "t".into(),
            logical_index: "i".into(),
            shard_count,
            shard_ids: (0..shard_count)
                .map(|i| IndexId {
                    tenant: "t".into(),
                    index: format!("s{i:03}"),
                })
                .collect(),
            l0_count: centers.len(),
            l0_centers: Vec::new(),
            coarse_shard_routing: routing,
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            created_at_ms: 1,
        };
        let tree = LoadedGlobalReadTree {
            manifest,
            l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers,
        };
        let q = [0.0_f32, 0.0, 0.0, 0.0];
        assert_eq!(
            tree.route_remaining_shards_with_distances(Metric::Euclidean, &q, &[9, 7, 999]),
            vec![
                (3, 1.0),
                (1, 9.0),
                (0, f64::INFINITY),
                (2, f64::INFINITY),
                (4, f64::INFINITY),
                (5, f64::INFINITY),
                (6, f64::INFINITY),
                (8, f64::INFINITY),
            ]
        );
        assert_eq!(
            tree.route_remaining_shards(Metric::Euclidean, &q, &[9, 7, 999]),
            vec![3, 1, 0, 2, 4, 5, 6, 8]
        );
        // Empty already_probed emits proximity-ordered routed shards followed by uncovered ordinals.
        assert_eq!(
            tree.route_remaining_shards(Metric::Euclidean, &q, &[]),
            vec![9, 3, 7, 1, 0, 2, 4, 5, 6, 8]
        );

        // Multi-assign shard keeps minimum L0 centroid distance across groups.
        let mut multi_tree = tree;
        multi_tree.manifest.coarse_shard_routing = vec![vec![9, 1], vec![3], vec![7], vec![1]];
        let with_multi =
            multi_tree.route_remaining_shards_with_distances(Metric::Euclidean, &q, &[9]);
        assert_eq!(
            &with_multi[..3],
            &[(1, 0.0), (3, 1.0), (7, 4.0)],
            "multi-assigned shard 1 must take minimum distance from group 0"
        );
    }

    fn build_synthetic_routing_tree(
        shard_count: usize,
        warm_summaries: bool,
    ) -> LoadedGlobalReadTree {
        let l0_count = shard_count.max(32);
        let dim = 16usize;
        let mut centers = Vec::with_capacity(l0_count);
        let mut routing = Vec::with_capacity(l0_count);
        for g in 0..l0_count {
            let mut center = vec![0.0_f64; dim];
            center[g % dim] = 1.0 + (g / dim) as f64 * 0.1;
            centers.push(center);
            if warm_summaries {
                let shards = match g {
                    0 => vec![
                        shard_count - 1,
                        511.min(shard_count - 1),
                        512.min(shard_count - 1),
                        0,
                    ],
                    1 => vec![
                        1023.min(shard_count - 1),
                        shard_count / 2,
                        1.min(shard_count - 1),
                    ],
                    _ => vec![
                        g % shard_count,
                        (g + 7) % shard_count,
                        (g + 31) % shard_count,
                    ],
                };
                routing.push(shards);
            } else {
                routing.push(Vec::new());
            }
        }
        let manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: "t-bitset".into(),
            logical_index: "idx-bitset".into(),
            shard_count,
            shard_ids: (0..shard_count)
                .map(|i| IndexId {
                    tenant: "t-bitset".into(),
                    index: format!("s{i:04}"),
                })
                .collect(),
            l0_count,
            l0_centers: Vec::new(),
            coarse_shard_routing: routing,
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            created_at_ms: 1,
        };
        LoadedGlobalReadTree {
            manifest,
            l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers,
        }
    }

    #[test]
    fn routing_bitset_inline_to_heap_transition_across_boundary_shards() {
        let boundary_counts = [1usize, 511, 512, 513, 768, 1023, 1024];
        let query = [
            1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];

        for &shard_count in &boundary_counts {
            let mut seen = ShardBitSet::new(shard_count);
            assert!(
                seen.is_inline(),
                "shard_count={shard_count} (<= {INLINE_SHARD_BITSET_BITS}) must use inline bitset"
            );

            let mut boundary_ordinals = Vec::new();
            for ord in [0usize, 511, 512, 1023, shard_count - 1] {
                if ord < shard_count && !boundary_ordinals.contains(&ord) {
                    boundary_ordinals.push(ord);
                }
            }
            for ord in boundary_ordinals {
                assert!(seen.insert(ord), "first insert for {ord} in {shard_count}");
                assert!(
                    !seen.insert(ord),
                    "duplicate insert for {ord} in {shard_count}"
                );
            }

            let warm_tree = build_synthetic_routing_tree(shard_count, true);
            let missing_tree = build_synthetic_routing_tree(shard_count, false);
            let probe_cap = 8usize.min(shard_count);

            let warm =
                warm_tree.route_shards_with_ratio(Metric::Cosine, &query, probe_cap, f64::INFINITY);
            assert_eq!(warm.len(), probe_cap, "warm len for {shard_count}");
            assert_eq!(
                warm.iter().copied().collect::<BTreeSet<_>>().len(),
                warm.len(),
                "duplicate warm shards for {shard_count}"
            );
            assert!(warm.iter().all(|&s| s < shard_count));

            let missing = missing_tree.route_shards_with_ratio(
                Metric::Cosine,
                &query,
                probe_cap,
                f64::INFINITY,
            );
            assert_eq!(
                missing,
                (0..probe_cap).collect::<Vec<_>>(),
                "missing summaries must deterministically fall back to ascending ordinals for {shard_count}"
            );

            let remaining = warm_tree.route_remaining_shards(Metric::Cosine, &query, &warm);
            assert_eq!(
                remaining.len() + warm.len(),
                shard_count,
                "remaining + probed must partition 0..{shard_count}"
            );
            let combined: BTreeSet<usize> = warm.iter().chain(remaining.iter()).copied().collect();
            assert_eq!(combined.len(), shard_count);
            assert!(combined.iter().all(|&s| s < shard_count));
        }

        assert!(!ShardBitSet::new(INLINE_SHARD_BITSET_BITS + 1).is_inline());
    }

    #[test]
    fn cross_512_boundary_routing_stays_inline_with_filtered_parity() {
        let query = [
            1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let fixed_probes = 8usize;

        for shard_count in [511usize, 512, 513, 768, 1024] {
            let bitset = ShardBitSet::new(shard_count);
            assert!(
                bitset.is_inline(),
                "shard_count={shard_count} must remain inline"
            );

            let tree_f32 = build_synthetic_routing_tree(shard_count, true);
            let tree_f64 = LoadedGlobalReadTree {
                manifest: tree_f32.manifest.clone(),
                l0_centers: tree_f32.l0_centers.clone(),
                l0_centers_f32: None,
            };

            let unfiltered_f32 = tree_f32.route_shards_with_ratio(
                Metric::Cosine,
                &query,
                fixed_probes,
                f64::INFINITY,
            );
            let unfiltered_f64 = tree_f64.route_shards_with_ratio(
                Metric::Cosine,
                &query,
                fixed_probes,
                f64::INFINITY,
            );
            assert_eq!(unfiltered_f32.len(), fixed_probes);
            assert_eq!(
                unfiltered_f32, unfiltered_f64,
                "unfiltered f32/f64 parity failed for {shard_count}"
            );

            let allow = |idx: usize| idx == 0 || idx == 511 || idx == 512 || idx % 17 == 3;
            let filtered_f32 = tree_f32.route_shards_with_filter(
                Metric::Cosine,
                &query,
                fixed_probes,
                f64::INFINITY,
                allow,
            );
            let filtered_f64 = tree_f64.route_shards_with_filter(
                Metric::Cosine,
                &query,
                fixed_probes,
                f64::INFINITY,
                allow,
            );
            assert_eq!(filtered_f32.len(), fixed_probes);
            assert_eq!(
                filtered_f32, filtered_f64,
                "filtered f32/f64 parity failed for {shard_count}"
            );
            assert!(filtered_f32.iter().all(|&s| s < shard_count && allow(s)));
            let unique: BTreeSet<usize> = filtered_f32.iter().copied().collect();
            assert_eq!(unique.len(), fixed_probes);

            // Missing-summary tree with filter deterministically emits the first eligible ordinals.
            let missing_tree = build_synthetic_routing_tree(shard_count, false);
            let fallback_filtered = missing_tree.route_shards_with_filter(
                Metric::Cosine,
                &query,
                fixed_probes,
                f64::INFINITY,
                allow,
            );
            let expected_fallback: Vec<usize> = (0..shard_count)
                .filter(|&s| allow(s))
                .take(fixed_probes)
                .collect();
            assert_eq!(
                fallback_filtered, expected_fallback,
                "filtered fallback parity failed for {shard_count}"
            );
        }
    }

    #[test]
    #[ignore = "Benchmarks GlobalReadTree routing across 511/512/513/768/1024 shards with warm vs missing summaries"]
    fn global_read_tree_routing_benchmark_across_inline_heap_boundary() {
        let probes = 8usize;
        let iters = 10_000usize;
        let query = [
            1.0_f32, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        println!("\n=== GlobalReadTree Routing Benchmark (probes={probes}, iters={iters}) ===");
        println!(
            "{:<8} | {:<8} | {:>12} | {:>12}",
            "Shards", "Bitset", "Warm (us/q)", "Missing (us/q)"
        );
        for &shard_count in &[511usize, 512, 513, 768, 1024] {
            let warm_tree = build_synthetic_routing_tree(shard_count, true);
            let missing_tree = build_synthetic_routing_tree(shard_count, false);

            let mut acc = 0usize;
            let t_warm = std::time::Instant::now();
            for _ in 0..iters {
                let routed = warm_tree.route_shards_with_ratio(
                    Metric::Cosine,
                    &query,
                    probes,
                    f64::INFINITY,
                );
                assert_eq!(routed.len(), probes);
                acc = acc.wrapping_add(routed[0]);
            }
            let warm_us = t_warm.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t_missing = std::time::Instant::now();
            for _ in 0..iters {
                let routed = missing_tree.route_shards_with_ratio(
                    Metric::Cosine,
                    &query,
                    probes,
                    f64::INFINITY,
                );
                assert_eq!(routed.len(), probes);
                acc = acc.wrapping_add(routed[0]);
            }
            let missing_us = t_missing.elapsed().as_secs_f64() * 1e6 / iters as f64;
            std::hint::black_box(acc);
            let bitset = if shard_count <= INLINE_SHARD_BITSET_BITS {
                "inline"
            } else {
                "heap"
            };
            println!("{shard_count:<8} | {bitset:<8} | {warm_us:>12.3} | {missing_us:>12.3}");
        }
    }

    fn make_parity_tree_pair(
        shard_count: usize,
        centers: Vec<Vec<f64>>,
        routing: Vec<Vec<usize>>,
    ) -> (LoadedGlobalReadTree, LoadedGlobalReadTree) {
        let manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: "t-parity".into(),
            logical_index: "idx-parity".into(),
            shard_count,
            shard_ids: (0..shard_count)
                .map(|i| IndexId {
                    tenant: "t-parity".into(),
                    index: format!("s{i:04}"),
                })
                .collect(),
            l0_count: centers.len(),
            l0_centers: Vec::new(),
            coarse_shard_routing: routing,
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            created_at_ms: 1,
        };
        let tree_f32 = LoadedGlobalReadTree {
            manifest: manifest.clone(),
            l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers.clone(),
        };
        assert!(tree_f32.l0_centers_f32.is_some());
        let tree_f64 = LoadedGlobalReadTree {
            manifest,
            l0_centers_f32: None,
            l0_centers: centers,
        };
        (tree_f32, tree_f64)
    }

    fn reference_route_shards(
        tree: &LoadedGlobalReadTree,
        metric: Metric,
        query: &[f32],
        max_shards: usize,
        distance_ratio: f64,
        mut allow_shard: impl FnMut(usize) -> bool,
    ) -> Vec<usize> {
        let shard_count = tree.manifest.shard_count;
        if max_shards == 0 || shard_count == 0 || tree.l0_centers.is_empty() {
            return Vec::new();
        }
        let cap = max_shards.min(shard_count);
        let ranked = s3v_index::rank_centers_with_distances(
            metric,
            &tree.l0_centers,
            query,
            tree.l0_centers.len(),
        );
        let Some(&(_, best_dist)) = ranked.first() else {
            return Vec::new();
        };
        let min_probes = if cap >= 4 { 2 } else { 1 };
        let cutoff = if distance_ratio.is_finite() && distance_ratio >= 1.0 && best_dist.is_finite()
        {
            Some(if best_dist <= 1e-6 {
                1e-4 * distance_ratio
            } else {
                best_dist * distance_ratio
            })
        } else {
            None
        };
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for (group, dist) in ranked {
            if out.len() >= min_probes
                && let Some(limit) = cutoff
                && dist > limit
            {
                return out;
            }
            if let Some(shards) = tree.manifest.coarse_shard_routing.get(group) {
                for &shard_idx in shards {
                    if shard_idx < shard_count && seen.insert(shard_idx) && allow_shard(shard_idx) {
                        out.push(shard_idx);
                        if out.len() == cap {
                            return out;
                        }
                    }
                }
            }
        }
        if cutoff.is_none() && out.len() < cap {
            for shard_idx in 0..shard_count {
                if seen.insert(shard_idx) && allow_shard(shard_idx) {
                    out.push(shard_idx);
                    if out.len() == cap {
                        break;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn route_shards_table_parity_and_uncovered_fallback() {
        #[derive(Clone, Copy)]
        enum Topology {
            CoveredOverlapping,
            UncoveredSinglePass,
            UncoveredTwoPass,
        }

        #[derive(Clone, Copy)]
        enum FilterKind {
            Unfiltered,
            Selective10Pct,
            Selective1Pct,
            ZeroMatch,
        }

        impl FilterKind {
            fn name(self) -> &'static str {
                match self {
                    Self::Unfiltered => "100%",
                    Self::Selective10Pct => "~10%",
                    Self::Selective1Pct => "~1%",
                    Self::ZeroMatch => "0%",
                }
            }

            fn allows(self, shard_idx: usize) -> bool {
                match self {
                    Self::Unfiltered => true,
                    Self::Selective10Pct => shard_idx.is_multiple_of(10),
                    Self::Selective1Pct => shard_idx.is_multiple_of(100),
                    Self::ZeroMatch => false,
                }
            }
        }

        let shard_counts = [
            1usize, 16, 64, 511, 512, 513, 768, 1023, 1024, 1025, 2048, 4096,
        ];
        let query = [0.0_f32, 0.0, 0.0, 0.0];

        let cases = [
            (
                "covered_inf_unfiltered",
                Topology::CoveredOverlapping,
                8usize,
                f64::INFINITY,
                FilterKind::Unfiltered,
            ),
            (
                "covered_inf_10pct",
                Topology::CoveredOverlapping,
                8,
                f64::INFINITY,
                FilterKind::Selective10Pct,
            ),
            (
                "covered_inf_1pct",
                Topology::CoveredOverlapping,
                8,
                f64::INFINITY,
                FilterKind::Selective1Pct,
            ),
            (
                "covered_inf_0pct",
                Topology::CoveredOverlapping,
                8,
                f64::INFINITY,
                FilterKind::ZeroMatch,
            ),
            (
                "covered_ratio_unfiltered",
                Topology::CoveredOverlapping,
                8,
                1.6,
                FilterKind::Unfiltered,
            ),
            (
                "covered_ratio_10pct",
                Topology::CoveredOverlapping,
                8,
                1.6,
                FilterKind::Selective10Pct,
            ),
            (
                "uncovered_single_pass_inf_unfiltered",
                Topology::UncoveredSinglePass,
                8,
                f64::INFINITY,
                FilterKind::Unfiltered,
            ),
            (
                "uncovered_single_pass_inf_10pct",
                Topology::UncoveredSinglePass,
                8,
                f64::INFINITY,
                FilterKind::Selective10Pct,
            ),
            (
                "uncovered_single_pass_inf_1pct",
                Topology::UncoveredSinglePass,
                8,
                f64::INFINITY,
                FilterKind::Selective1Pct,
            ),
            (
                "uncovered_single_pass_inf_0pct",
                Topology::UncoveredSinglePass,
                8,
                f64::INFINITY,
                FilterKind::ZeroMatch,
            ),
            (
                "uncovered_single_pass_ratio_unfiltered",
                Topology::UncoveredSinglePass,
                8,
                1.6,
                FilterKind::Unfiltered,
            ),
            (
                "uncovered_two_pass_inf_unfiltered",
                Topology::UncoveredTwoPass,
                4,
                f64::INFINITY,
                FilterKind::Unfiltered,
            ),
            (
                "uncovered_two_pass_inf_10pct",
                Topology::UncoveredTwoPass,
                4,
                f64::INFINITY,
                FilterKind::Selective10Pct,
            ),
            (
                "uncovered_two_pass_inf_1pct",
                Topology::UncoveredTwoPass,
                4,
                f64::INFINITY,
                FilterKind::Selective1Pct,
            ),
            (
                "uncovered_two_pass_inf_0pct",
                Topology::UncoveredTwoPass,
                4,
                f64::INFINITY,
                FilterKind::ZeroMatch,
            ),
            (
                "uncovered_two_pass_ratio_10pct",
                Topology::UncoveredTwoPass,
                4,
                1.6,
                FilterKind::Selective10Pct,
            ),
        ];

        for shard_count in shard_counts {
            assert_eq!(
                ShardBitSet::new(shard_count).is_inline(),
                shard_count <= INLINE_SHARD_BITSET_BITS,
                "ShardBitSet storage class mismatch at shard_count={shard_count}"
            );

            for (case_name, topology, max_shards, distance_ratio, filter_kind) in cases {
                let (l0_count, routing) = match topology {
                    Topology::CoveredOverlapping => {
                        let l0_count = shard_count.max(32);
                        let routing = (0..l0_count)
                            .map(|g| {
                                vec![
                                    (shard_count - 1 - (g % shard_count)),
                                    g % shard_count,
                                    (g + 7) % shard_count,
                                ]
                            })
                            .collect();
                        (l0_count, routing)
                    }
                    Topology::UncoveredSinglePass => {
                        // top_l0_bound = (8*4).max(16).min(16) = 16 >= l0_centers.len().
                        let l0_count = 16usize;
                        let covered_cap = (shard_count / 2).clamp(1, 4);
                        let routing = (0..l0_count)
                            .map(|g| match g {
                                0 => vec![0],
                                1 => vec![shard_count - 1, 0],
                                _ => vec![g % covered_cap],
                            })
                            .collect();
                        (l0_count, routing)
                    }
                    Topology::UncoveredTwoPass => {
                        // max_shards=4 => top_l0_bound = 16 < 40 (two-pass when not filled).
                        let l0_count = 40usize;
                        let covered_cap = (shard_count / 2).clamp(1, 4);
                        let routing = (0..l0_count)
                            .map(|g| {
                                if g < 20 {
                                    vec![0, (g % covered_cap)]
                                } else {
                                    Vec::new()
                                }
                            })
                            .collect();
                        (l0_count, routing)
                    }
                };
                let centers: Vec<Vec<f64>> = (0..l0_count)
                    .map(|g| vec![(g as f64 + 1.0) * 0.5, 0.0, 0.0, 0.0])
                    .collect();
                let (tree_f32, tree_f64) = make_parity_tree_pair(shard_count, centers, routing);

                let expected = reference_route_shards(
                    &tree_f64,
                    Metric::Euclidean,
                    &query,
                    max_shards,
                    distance_ratio,
                    |s| filter_kind.allows(s),
                );
                let got_f32 = tree_f32.route_shards_with_filter(
                    Metric::Euclidean,
                    &query,
                    max_shards,
                    distance_ratio,
                    |s| filter_kind.allows(s),
                );
                let got_f64 = tree_f64.route_shards_with_filter(
                    Metric::Euclidean,
                    &query,
                    max_shards,
                    distance_ratio,
                    |s| filter_kind.allows(s),
                );

                assert_eq!(
                    got_f32,
                    expected,
                    "f32 parity mismatch case={case_name} filter={} shard_count={shard_count}",
                    filter_kind.name()
                );
                assert_eq!(
                    got_f64,
                    expected,
                    "f64 parity mismatch case={case_name} filter={} shard_count={shard_count}",
                    filter_kind.name()
                );
                assert!(got_f32.len() <= max_shards.min(shard_count));
                assert!(
                    got_f32
                        .iter()
                        .all(|&s| s < shard_count && filter_kind.allows(s)),
                    "invalid shard emitted case={case_name} shard_count={shard_count}"
                );
                assert_eq!(
                    got_f32.iter().copied().collect::<BTreeSet<_>>().len(),
                    got_f32.len(),
                    "duplicate shard emitted case={case_name} shard_count={shard_count}"
                );
            }
        }
    }

    #[test]
    fn route_shards_filter_single_evaluation_across_overlapping_groups_and_fallback() {
        let query = [0.0_f32, 0.0, 0.0, 0.0];

        // 1. Single-pass path (top_l0_bound >= l0_centers.len()): 16 overlapping L0 groups plus
        //    uncovered shards in [covered_end..shard_count). Every shard ordinal must be checked
        //    at most ONCE total across all overlapping L0 groups and the uncovered fallback loop.
        for shard_count in [16usize, 64, 512, 1024, 1025, 2048, 4096] {
            let l0_count = 16usize;
            let max_shards = 8usize;
            let covered_end = (shard_count / 2).max(2);
            let centers: Vec<Vec<f64>> = (0..l0_count)
                .map(|g| vec![(g as f64 + 1.0) * 0.5, 0.0, 0.0, 0.0])
                .collect();
            let routing: Vec<Vec<usize>> = (0..l0_count)
                .map(|g| {
                    vec![
                        0,
                        1,
                        covered_end - 1,
                        g % covered_end,
                        (g + 3) % covered_end,
                    ]
                })
                .collect();
            let (tree_f32, tree_f64) = make_parity_tree_pair(shard_count, centers, routing);

            for (case_name, predicate, expected_prefix) in [
                (
                    "reject_covered_accept_uncovered",
                    Box::new(|s: usize| s >= covered_end) as Box<dyn Fn(usize) -> bool>,
                    (covered_end..(covered_end + max_shards).min(shard_count)).collect::<Vec<_>>(),
                ),
                (
                    "accept_one_covered_and_last_uncovered",
                    Box::new(move |s: usize| s == 0 || s == shard_count - 1),
                    vec![0, shard_count - 1],
                ),
                (
                    "zero_match_full_fallback",
                    Box::new(|_: usize| false),
                    Vec::new(),
                ),
            ] {
                for (variant, tree) in [("f32", &tree_f32), ("f64", &tree_f64)] {
                    let mut calls = vec![0usize; shard_count];
                    let got = tree.route_shards_with_filter(
                        Metric::Euclidean,
                        &query,
                        max_shards,
                        f64::INFINITY,
                        |s| {
                            calls[s] += 1;
                            predicate(s)
                        },
                    );
                    assert_eq!(
                        got, expected_prefix,
                        "single-pass output mismatch case={case_name} variant={variant} shard_count={shard_count}"
                    );
                    assert!(
                        calls.iter().all(|&c| c <= 1),
                        "single-pass allow_shard invoked >1 time: case={case_name} variant={variant} shard_count={shard_count} calls={calls:?}"
                    );
                    let total_calls: usize = calls.iter().sum();
                    assert!(
                        total_calls <= shard_count,
                        "total calls {total_calls} exceeded shard_count={shard_count}"
                    );
                    if got.len() < max_shards.min(shard_count) {
                        assert_eq!(
                            total_calls, shard_count,
                            "exhausted fallback must check every shard exactly once: case={case_name} shard_count={shard_count}"
                        );
                    }
                }
            }
        }

        // 2. Two-pass path (top_l0_bound < l0_centers.len()): 40 L0 groups, max_shards = 4 =>
        //    top_l0_bound = 16 < 40.
        for shard_count in [16usize, 64, 512, 1024, 1025, 2048, 4096] {
            let l0_count = 40usize;
            let max_shards = 4usize;
            let centers: Vec<Vec<f64>> = (0..l0_count)
                .map(|g| vec![(g as f64 + 1.0) * 0.5, 0.0, 0.0, 0.0])
                .collect();
            // Groups 0..16 overlap heavily on {0, 1, 2, 3}.
            // Groups 16..40 overlap heavily on {4, 5, 6, 7} (no overlap with 0..16).
            // Shards 8..shard_count are uncovered.
            let routing: Vec<Vec<usize>> = (0..l0_count)
                .map(|g| {
                    if g < 16 {
                        vec![0, 1, 2, 3, g % 4]
                    } else {
                        vec![4, 5, 6, 7, 4 + (g % 4)]
                    }
                })
                .collect();
            let (tree_f32, tree_f64) = make_parity_tree_pair(shard_count, centers, routing);

            // 2a: Pass 1 fills cap=4 immediately -> pass 2 never runs, every shard checked <= 1.
            for (variant, tree) in [("f32", &tree_f32), ("f64", &tree_f64)] {
                let mut calls = vec![0usize; shard_count];
                let got = tree.route_shards_with_filter(
                    Metric::Euclidean,
                    &query,
                    max_shards,
                    f64::INFINITY,
                    |s| {
                        calls[s] += 1;
                        true
                    },
                );
                assert_eq!(got, vec![0, 1, 2, 3], "variant={variant}");
                assert!(
                    calls.iter().all(|&c| c <= 1),
                    "pass-1 hit cap must check each shard <= 1 time: shard_count={shard_count}"
                );
            }

            // 2b: Pass 1 rejects {0..4}, falls back to pass 2 (full) and uncovered fallback.
            // Pass 2 evaluates {4..8} at most ONCE across 24 overlapping groups, and uncovered
            // fallback reuses `seen` so {0..8} are NOT re-evaluated and {8..} are checked <= 1.
            for (variant, tree) in [("f32", &tree_f32), ("f64", &tree_f64)] {
                let mut calls = vec![0usize; shard_count];
                let got = tree.route_shards_with_filter(
                    Metric::Euclidean,
                    &query,
                    max_shards,
                    f64::INFINITY,
                    |s| {
                        calls[s] += 1;
                        s >= shard_count - 2
                    },
                );
                assert_eq!(
                    got,
                    vec![shard_count - 2, shard_count - 1],
                    "variant={variant} shard_count={shard_count}"
                );
                // Pass-1 shards {0..4} are evaluated once in pass 1 and once in pass 2 (<= 2),
                // never 16+24+1 times.
                assert!(
                    calls[..4].iter().all(|&c| c == 2),
                    "pass-1 + pass-2 shards must be evaluated once per pass: calls={:?}",
                    &calls[..8]
                );
                // Tail-group shards {4..8} (24 overlapping groups) and uncovered shards {8..}
                // are evaluated strictly <= 1 time (never re-evaluated in fallback!).
                assert!(
                    calls[4..].iter().all(|&c| c == 1),
                    "pass-2-only and uncovered shards must be evaluated exactly once: shard_count={shard_count} calls={:?}",
                    &calls[4..16.min(shard_count)]
                );
            }
        }
    }

    #[test]
    #[ignore = "Release microbenchmark for GlobalReadTree routing across 511/512/513/768/1024 shards and filter selectivities"]
    fn global_read_tree_routing_512_vs_1024_microbench() {
        let max_probes = 8usize;
        let warmup_iters = 1_000usize;
        let iters = 50_000usize;
        let query = [
            1.0_f32, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        println!(
            "\n=== GlobalReadTree Routing Microbenchmark (max_probes={max_probes}, iters={iters}) ==="
        );
        println!(
            "{:<8} | {:<8} | {:>12} | {:>12} | {:>12} | {:>12}",
            "Shards", "Bitset", "100% (ns/q)", "10% (ns/q)", "1% (ns/q)", "0% (ns/q)"
        );
        println!("{}", "-".repeat(78));

        for &shard_count in &[511usize, 512, 513, 768, 1024] {
            let tree = build_synthetic_routing_tree(shard_count, true);
            let bitset_kind = if ShardBitSet::new(shard_count).is_inline() {
                "inline"
            } else {
                "heap"
            };

            let run_fraction = |allow: fn(usize) -> bool| -> f64 {
                let mut acc = 0usize;
                for _ in 0..warmup_iters {
                    let routed = tree.route_shards_with_filter(
                        Metric::Cosine,
                        std::hint::black_box(&query),
                        max_probes,
                        f64::INFINITY,
                        allow,
                    );
                    acc = acc.wrapping_add(routed.len());
                }
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let routed = tree.route_shards_with_filter(
                        Metric::Cosine,
                        std::hint::black_box(&query),
                        max_probes,
                        f64::INFINITY,
                        allow,
                    );
                    acc = acc.wrapping_add(routed.first().copied().unwrap_or(0));
                    std::hint::black_box(routed);
                }
                std::hint::black_box(acc);
                t0.elapsed().as_secs_f64() * 1e9 / iters as f64
            };

            let ns_100 = run_fraction(|_| true);
            let ns_10 = run_fraction(|s| s % 10 == 0);
            let ns_1 = run_fraction(|s| s % 100 == 0);
            let ns_0 = run_fraction(|_| false);

            println!(
                "{shard_count:<8} | {bitset_kind:<8} | {ns_100:>12.1} | {ns_10:>12.1} | {ns_1:>12.1} | {ns_0:>12.1}"
            );
        }
    }

    #[test]
    fn select_evenly_spaced_indices_is_symmetric_and_spans_full_range() {
        assert!(select_evenly_spaced_indices(0, 10).is_empty());
        assert!(select_evenly_spaced_indices(10, 0).is_empty());
        assert_eq!(select_evenly_spaced_indices(5, 8), vec![0, 1, 2, 3, 4]);
        assert_eq!(select_evenly_spaced_indices(5, 5), vec![0, 1, 2, 3, 4]);
        assert_eq!(select_evenly_spaced_indices(7, 1), vec![3]);
        assert_eq!(select_evenly_spaced_indices(8, 1), vec![4]);

        let indices = select_evenly_spaced_indices(64, 32);
        assert_eq!(indices.len(), 32);
        assert_eq!(indices.first().copied(), Some(0));
        assert_eq!(indices.last().copied(), Some(63));
        assert!(indices.windows(2).all(|w| w[0] < w[1]));
        for j in 0..16 {
            assert_eq!(indices[j] + indices[31 - j], 63);
        }
        let sum: usize = indices.iter().sum();
        assert_eq!(sum, 32 * 63 / 2); // 1008 -> mean 31.5, zero directional bias.

        let ordinals = select_record_page_ordinals(127, MAX_SAMPLES_PER_SHARD);
        assert_eq!(ordinals.len(), MAX_SAMPLES_PER_SHARD);
        assert_eq!(ordinals.first().copied(), Some(0));
        assert_eq!(ordinals.last().copied(), Some(126));
        assert!(ordinals.windows(2).all(|w| w[0] < w[1]));

        let idx_64_43 = select_evenly_spaced_indices(64, 43);
        assert_eq!(idx_64_43.len(), 43);
        assert!(idx_64_43.windows(2).all(|w| w[0] < w[1]));
        for i in 0..21 {
            assert_eq!(idx_64_43[i] + idx_64_43[42 - i], 63);
        }
        assert_eq!(idx_64_43[21], 31);
        let mean_64_43 = idx_64_43.iter().sum::<usize>() as f64 / 43.0;
        assert!(
            (mean_64_43 - 31.5).abs() <= 0.02,
            "mean={mean_64_43} deviates from 31.5"
        );
    }

    #[test]
    fn select_evenly_spaced_indices_exhaustive_monotonicity_and_mirror_symmetry() {
        fn assert_invariants(len: usize, limit: usize) {
            let idx = select_evenly_spaced_indices(len, limit);
            assert_eq!(idx.len(), limit, "len={len}, limit={limit}");
            assert_eq!(idx[0], 0, "len={len}, limit={limit}");
            assert_eq!(idx[limit - 1], len - 1, "len={len}, limit={limit}");
            assert!(
                idx.windows(2).all(|w| w[0] < w[1]),
                "non-monotonic for len={len}, limit={limit}: {idx:?}"
            );
            for i in 0..(limit / 2) {
                assert_eq!(
                    idx[i] + idx[limit - 1 - i],
                    len - 1,
                    "mirror symmetry broken at i={i} for len={len}, limit={limit}: {idx:?}"
                );
            }
            if limit % 2 == 1 {
                assert_eq!(
                    idx[limit / 2],
                    (len - 1) / 2,
                    "center mismatch for len={len}, limit={limit}"
                );
            }
            let mean = idx.iter().sum::<usize>() as f64 / limit as f64;
            let target = (len - 1) as f64 / 2.0;
            assert!(
                (mean - target).abs() <= 0.5 / limit as f64 + 1e-12,
                "mean bias too large for len={len}, limit={limit}: mean={mean}, target={target}"
            );
        }

        for len in 2..=128 {
            for limit in 2..len {
                assert_invariants(len, limit);
            }
        }
        for len in [256usize, 512, 768, 1024] {
            for limit in [
                2,
                3,
                15,
                16,
                43,
                64,
                127,
                128,
                len / 3,
                len / 2,
                len / 2 + 1,
                len - 2,
                len - 1,
            ] {
                assert_invariants(len, limit);
            }
        }
    }

    #[test]
    fn sample_global_training_representatives_stratifies_512_through_1024_shards() {
        let reps_per_shard = 64usize;
        let mut first_shard_extra_count = 0usize;
        let mut last_shard_extra_count = 0usize;
        for shard_count in 512usize..=1_024 {
            let shard_reps: Vec<(usize, Vec<Vec<f32>>)> = (0..shard_count)
                .map(|s| {
                    let reps = (0..reps_per_shard)
                        .map(|r| vec![s as f32, r as f32])
                        .collect();
                    (s, reps)
                })
                .collect();

            let sampled =
                sample_global_training_representatives(&shard_reps, MAX_GLOBAL_TRAIN_SAMPLES);
            assert_eq!(
                sampled.len(),
                MAX_GLOBAL_TRAIN_SAMPLES,
                "shard_count={shard_count} must hit limit exactly"
            );

            let mut per_shard_counts = vec![0usize; shard_count];
            let mut per_shard_max_rep = vec![0usize; shard_count];
            for v in &sampled {
                let s = v[0] as usize;
                let r = v[1] as usize;
                per_shard_counts[s] += 1;
                per_shard_max_rep[s] = per_shard_max_rep[s].max(r);
            }

            let min_expected = MAX_GLOBAL_TRAIN_SAMPLES / shard_count;
            let max_expected =
                min_expected + usize::from(!MAX_GLOBAL_TRAIN_SAMPLES.is_multiple_of(shard_count));
            let min_observed = *per_shard_counts.iter().min().unwrap();
            let max_observed = *per_shard_counts.iter().max().unwrap();
            assert!(
                max_observed - min_observed <= 1,
                "shard_count={shard_count} spread {}..={} exceeds 1",
                min_observed,
                max_observed
            );
            if per_shard_counts[0] > min_expected {
                first_shard_extra_count += 1;
            }
            if per_shard_counts[shard_count - 1] > min_expected {
                last_shard_extra_count += 1;
            }
            assert_eq!(
                per_shard_counts[0],
                per_shard_counts[shard_count - 1],
                "shard_count={shard_count} first shard ({}) != last shard ({})",
                per_shard_counts[0],
                per_shard_counts[shard_count - 1]
            );
            for s in 0..shard_count {
                assert!(
                    (min_expected..=max_expected).contains(&per_shard_counts[s]),
                    "shard_count={shard_count} shard {s} got {} samples (expected {min_expected}..={max_expected})",
                    per_shard_counts[s]
                );
                assert!(
                    per_shard_max_rep[s] >= 48,
                    "shard_count={shard_count} shard {s} should sample full rep range, max rep={}",
                    per_shard_max_rep[s]
                );
            }
        }
        assert_eq!(
            first_shard_extra_count, last_shard_extra_count,
            "first_shard_extra_count ({first_shard_extra_count}) != last_shard_extra_count ({last_shard_extra_count})"
        );
        assert!(first_shard_extra_count > 0);
    }

    #[test]
    fn sample_global_training_representatives_handles_empty_under_limit_skew_and_gt_limit() {
        // limit == 0 and all-empty inputs return empty.
        let basic = vec![(0usize, vec![vec![0.0, 0.0]])];
        assert!(sample_global_training_representatives(&basic, 0).is_empty());
        let all_empty: Vec<(usize, Vec<Vec<f32>>)> = vec![(0, vec![]), (1, vec![])];
        assert!(sample_global_training_representatives(&all_empty, 16).is_empty());

        // Mixed empty & nonempty with total <= limit keeps all reps without dropping any.
        let under_limit = vec![
            (0usize, vec![]),
            (1, vec![vec![1.0, 0.0], vec![1.0, 1.0]]),
            (2, vec![]),
            (3, vec![vec![3.0, 0.0]]),
        ];
        let got_under = sample_global_training_representatives(&under_limit, 10);
        assert_eq!(got_under.len(), 3);
        assert_eq!(
            got_under,
            vec![vec![1.0, 0.0], vec![1.0, 1.0], vec![3.0, 0.0]]
        );

        // Skewed sizes with empty shards: leftover capacity from tiny shards redistributes fairly.
        let skewed = vec![
            (0usize, vec![]),
            (1, (0..2).map(|r| vec![1.0, r as f32]).collect()),
            (2, vec![]),
            (3, (0..100).map(|r| vec![3.0, r as f32]).collect()),
            (4, (0..3).map(|r| vec![4.0, r as f32]).collect()),
            (5, (0..100).map(|r| vec![5.0, r as f32]).collect()),
            (6, (0..100).map(|r| vec![6.0, r as f32]).collect()),
        ];
        let got_skewed = sample_global_training_representatives(&skewed, 100);
        assert_eq!(got_skewed.len(), 100);
        let mut counts = BTreeMap::new();
        for v in &got_skewed {
            *counts.entry(v[0] as usize).or_insert(0usize) += 1;
        }
        assert_eq!(counts.get(&1), Some(&2));
        assert_eq!(counts.get(&4), Some(&3));
        assert_eq!(counts.get(&3), Some(&32));
        assert_eq!(counts.get(&5), Some(&31));
        assert_eq!(counts.get(&6), Some(&32));
        assert!(!counts.contains_key(&0) && !counts.contains_key(&2));

        // nonempty_shards > limit: evenly samples `limit` nonempty shards across the full range.
        let many_shards: Vec<(usize, Vec<Vec<f32>>)> = (0..250)
            .map(|s| {
                if s % 5 == 0 {
                    (s, Vec::new())
                } else {
                    (
                        s,
                        vec![
                            vec![s as f32, 0.0],
                            vec![s as f32, 1.0],
                            vec![s as f32, 2.0],
                        ],
                    )
                }
            })
            .collect();
        let got_many = sample_global_training_representatives(&many_shards, 20);
        assert_eq!(got_many.len(), 20);
        let picked_shards: Vec<usize> = got_many.iter().map(|v| v[0] as usize).collect();
        let unique: BTreeSet<usize> = picked_shards.iter().copied().collect();
        assert_eq!(unique.len(), 20);
        assert_eq!(picked_shards.first().copied(), Some(1));
        assert!(
            *picked_shards.last().unwrap() >= 230,
            "expected tail shard coverage, got last={}",
            picked_shards.last().unwrap()
        );
    }

    #[test]
    fn sample_global_training_representatives_is_invariant_to_shard_order() {
        let base_513: Vec<(usize, Vec<Vec<f32>>)> = (0..513)
            .map(|s| {
                let len = if s % 17 == 0 { 5 } else { 64 };
                let reps = (0..len).map(|r| vec![s as f32, r as f32]).collect();
                (s, reps)
            })
            .collect();
        let mut reversed_513 = base_513.clone();
        reversed_513.reverse();
        let mut rotated_513 = base_513.clone();
        rotated_513.rotate_left(197);

        let expected_513 =
            sample_global_training_representatives(&base_513, MAX_GLOBAL_TRAIN_SAMPLES);
        assert_eq!(
            sample_global_training_representatives(&reversed_513, MAX_GLOBAL_TRAIN_SAMPLES),
            expected_513
        );
        assert_eq!(
            sample_global_training_representatives(&rotated_513, MAX_GLOBAL_TRAIN_SAMPLES),
            expected_513
        );

        let many: Vec<(usize, Vec<Vec<f32>>)> = (0..300)
            .map(|s| {
                if s % 7 == 0 {
                    (s, Vec::new())
                } else {
                    (s, vec![vec![s as f32, 0.0], vec![s as f32, 1.0]])
                }
            })
            .collect();
        let mut rev_many = many.clone();
        rev_many.reverse();
        let mut rot_many = many.clone();
        rot_many.rotate_left(113);

        let expected_many = sample_global_training_representatives(&many, 32);
        assert_eq!(
            sample_global_training_representatives(&rev_many, 32),
            expected_many
        );
        assert_eq!(
            sample_global_training_representatives(&rot_many, 32),
            expected_many
        );
    }

    #[tokio::test]
    async fn load_global_read_tree_drops_redundant_f64_centers_and_keeps_overflow_fallback() {
        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let tenant = "tenant-grt-load-mem";
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Euclidean,
        };

        // 1. Normal centers populate `l0_centers_f32` and drop redundant `l0_centers`.
        let normal_index = "idx-normal-centers";
        let normal_shards: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("normal-{i:02}"),
            })
            .collect();
        let normal_centers = vec![
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let normal_routing = vec![vec![0], vec![1], vec![2], vec![3]];
        publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            normal_index,
            &schema,
            &normal_shards,
            normal_centers.clone(),
            normal_routing,
            Vec::new(),
            Vec::new(),
            1,
            None,
        )
        .await
        .unwrap();

        let loaded_normal = load_global_read_tree(blobs.as_ref(), tenant, normal_index)
            .await
            .unwrap()
            .expect("normal global read tree present");
        assert!(loaded_normal.l0_centers_f32.is_some());
        assert!(loaded_normal.l0_centers.is_empty());
        assert_eq!(loaded_normal.l0_count(), 4);

        let query_normal = vec![1.2_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let scalar_normal = s3v_index::rank_centers_with_distances(
            Metric::Euclidean,
            &normal_centers,
            &query_normal,
            4,
        );
        let RankedL0Groups::F32(ranked_normal) =
            loaded_normal.rank_l0_groups(Metric::Euclidean, &query_normal, 4)
        else {
            panic!("expected FlatCentersF32 ranking for normal centers");
        };
        assert_eq!(ranked_normal.len(), scalar_normal.len());
        for ((got_idx, got_dist), (exp_idx, exp_dist)) in
            ranked_normal.iter().zip(scalar_normal.iter())
        {
            assert_eq!(got_idx, exp_idx);
            assert!(
                (f64::from(*got_dist) - *exp_dist).abs() <= 1e-4,
                "distance mismatch for center {got_idx}: got {got_dist}, expected {exp_dist}"
            );
        }

        // 2. Centers whose squared norm overflows `f32::MAX` retain `l0_centers` and rank via `f64`.
        let norm_overflow_index = "idx-norm-overflow-centers";
        let overflow_shards: Vec<IndexId> = (0..3)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("overflow-{i:02}"),
            })
            .collect();
        let norm_overflow_centers = vec![
            vec![1e20_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![2e20_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![3e20_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let overflow_routing = vec![vec![0], vec![1], vec![2]];
        publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            norm_overflow_index,
            &schema,
            &overflow_shards,
            norm_overflow_centers.clone(),
            overflow_routing.clone(),
            Vec::new(),
            Vec::new(),
            1,
            None,
        )
        .await
        .unwrap();

        let loaded_norm_overflow =
            load_global_read_tree(blobs.as_ref(), tenant, norm_overflow_index)
                .await
                .unwrap()
                .expect("norm-overflow global read tree present");
        assert!(loaded_norm_overflow.l0_centers_f32.is_none());
        assert_eq!(loaded_norm_overflow.l0_centers.len(), 3);
        assert_eq!(loaded_norm_overflow.l0_count(), 3);

        let query_norm_overflow = vec![2.1e20_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let expected_norm_overflow = s3v_index::rank_centers_with_distances(
            Metric::Euclidean,
            &loaded_norm_overflow.l0_centers,
            &query_norm_overflow,
            3,
        );
        let RankedL0Groups::F64(ranked_norm_overflow) =
            loaded_norm_overflow.rank_l0_groups(Metric::Euclidean, &query_norm_overflow, 3)
        else {
            panic!("expected f64 ranking fallback when center squared norm overflows f32::MAX");
        };
        assert_eq!(ranked_norm_overflow, expected_norm_overflow);
        assert_eq!(
            ranked_norm_overflow
                .iter()
                .map(|&(idx, _)| idx)
                .collect::<Vec<_>>(),
            vec![1, 2, 0]
        );
        assert_eq!(
            loaded_norm_overflow.route_shards_with_ratio(
                Metric::Euclidean,
                &query_norm_overflow,
                3,
                f64::INFINITY,
            ),
            vec![1, 2, 0]
        );

        // 3. Centers with finite `f32` norm whose query squared distance overflows `f32::MAX`
        // still drop `l0_centers` and preserve exact `f64` fallback ranking via `FlatCentersF32`.
        let dist_overflow_index = "idx-dist-overflow-centers";
        let dist_overflow_centers = vec![
            vec![-1.5e19_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![-1.0e19_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![-1.25e19_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];
        publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            dist_overflow_index,
            &schema,
            &overflow_shards,
            dist_overflow_centers.clone(),
            overflow_routing,
            Vec::new(),
            Vec::new(),
            1,
            None,
        )
        .await
        .unwrap();

        let loaded_dist_overflow =
            load_global_read_tree(blobs.as_ref(), tenant, dist_overflow_index)
                .await
                .unwrap()
                .expect("dist-overflow global read tree present");
        assert!(loaded_dist_overflow.l0_centers_f32.is_some());
        assert!(loaded_dist_overflow.l0_centers.is_empty());
        assert_eq!(loaded_dist_overflow.l0_count(), 3);

        let query_dist_overflow = vec![1.0e19_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let narrowed_dist_overflow_centers: Vec<Vec<f64>> = dist_overflow_centers
            .iter()
            .map(|row| row.iter().map(|&v| f64::from(v as f32)).collect())
            .collect();
        let expected_dist_overflow = s3v_index::rank_centers_with_distances(
            Metric::Euclidean,
            &narrowed_dist_overflow_centers,
            &query_dist_overflow,
            3,
        );
        let RankedL0Groups::F64(ranked_dist_overflow) =
            loaded_dist_overflow.rank_l0_groups(Metric::Euclidean, &query_dist_overflow, 3)
        else {
            panic!("expected FlatCentersF32 f64 fallback when squared distance overflows f32::MAX");
        };
        assert_eq!(ranked_dist_overflow, expected_dist_overflow);
        assert_eq!(
            ranked_dist_overflow
                .iter()
                .map(|&(idx, _)| idx)
                .collect::<Vec<_>>(),
            vec![1, 2, 0]
        );
    }

    #[test]
    fn global_read_tree_4096_manifest_json_size_and_validation() {
        let tenant = "tenant-scale-4096";
        let logical_index = "idx-scale-4096";
        let tree_uuid = "11111111-1111-4111-8111-111111111111";
        let shard_count = MAX_LOGICAL_SHARDS;
        assert_eq!(shard_count, 4096);
        assert_eq!(MAX_GLOBAL_TREE_SHARD_REP_OBJECTS, 256);

        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("{i:032x}"),
            })
            .collect();
        let shard_manifest_digests: Vec<String> =
            (0..shard_count).map(|i| format!("{i:064x}")).collect();
        let shard_rep_counts = vec![64u32; shard_count];
        let tree_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}/{tree_uuid}");
        let shard_rep_objects: Vec<ObjectRef> = (0..MAX_GLOBAL_TREE_SHARD_REP_OBJECTS)
            .map(|page| ObjectRef {
                key: format!("{tree_prefix}/shard-reps/{page}"),
                sha256: format!("{page:064x}"),
                bytes: MAX_BATCH_BYTES as u64,
            })
            .collect();
        let l0_count = 64usize;
        let l0_centers: Vec<ObjectRef> = (0..2)
            .map(|page| ObjectRef {
                key: format!("{tree_prefix}/l0-centers/{page}"),
                sha256: format!("{page:064x}"),
                bytes: MAX_BATCH_BYTES as u64,
            })
            .collect();
        let mut coarse_shard_routing = vec![Vec::new(); l0_count];
        for s in 0..shard_count {
            coarse_shard_routing[s % l0_count].push(s);
            coarse_shard_routing[(s + 1) % l0_count].push(s);
        }

        let manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count,
            shard_ids,
            l0_count,
            l0_centers,
            coarse_shard_routing,
            shard_manifest_digests,
            shard_rep_counts,
            shard_rep_objects,
            created_at_ms: 1_700_000_000_000,
        };
        validate_tree_manifest(&manifest, tenant, logical_index, tree_uuid).unwrap();

        let manifest_json = serde_json::to_vec(&manifest).unwrap();
        println!(
            "GlobalReadTreeManifest 4,096-shard JSON size: {} bytes (limit={})",
            manifest_json.len(),
            MAX_BATCH_BYTES
        );
        assert!(
            manifest_json.len() <= MAX_BATCH_BYTES,
            "4,096-shard GlobalReadTreeManifest JSON ({} bytes) exceeded MAX_BATCH_BYTES ({MAX_BATCH_BYTES})",
            manifest_json.len()
        );

        // Reject shard_count > 4096 (4097).
        let mut over_shards = manifest.clone();
        over_shards.shard_count = MAX_LOGICAL_SHARDS + 1;
        over_shards.shard_ids.push(IndexId {
            tenant: tenant.into(),
            index: "extra".into(),
        });
        over_shards.shard_manifest_digests.push("0".repeat(64));
        over_shards.shard_rep_counts.push(1);
        assert!(validate_tree_manifest(&over_shards, tenant, logical_index, tree_uuid).is_err());

        // Reject shard_rep_objects.len() > MAX_GLOBAL_TREE_SHARD_REP_OBJECTS (257).
        let mut over_rep_objects = manifest;
        over_rep_objects.shard_rep_objects.push(ObjectRef {
            key: format!("{tree_prefix}/shard-reps/{MAX_GLOBAL_TREE_SHARD_REP_OBJECTS}"),
            sha256: "0".repeat(64),
            bytes: 16,
        });
        assert!(
            validate_tree_manifest(&over_rep_objects, tenant, logical_index, tree_uuid).is_err()
        );
    }

    #[test]
    fn global_read_tree_routing_inline_1024_vs_heap_1025_2048_4096() {
        let query = [
            1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        for (shard_count, expect_inline) in [
            (1024usize, true),
            (1025, false),
            (2048, false),
            (4096, false),
        ] {
            let bitset = ShardBitSet::new(shard_count);
            assert_eq!(
                bitset.is_inline(),
                expect_inline,
                "shard_count={shard_count}"
            );

            let tree_f32 = build_synthetic_routing_tree(shard_count, true);
            let tree_f64 = LoadedGlobalReadTree {
                manifest: tree_f32.manifest.clone(),
                l0_centers: tree_f32.l0_centers.clone(),
                l0_centers_f32: None,
            };
            let probes = 16usize;
            let got_f32 =
                tree_f32.route_shards_with_ratio(Metric::Cosine, &query, probes, f64::INFINITY);
            let got_f64 =
                tree_f64.route_shards_with_ratio(Metric::Cosine, &query, probes, f64::INFINITY);
            assert_eq!(got_f32, got_f64, "shard_count={shard_count}");
            assert_eq!(got_f32.len(), probes);

            let allow = |s: usize| s >= shard_count - 20 || s == 0;
            let filt_f32 = tree_f32.route_shards_with_filter(
                Metric::Cosine,
                &query,
                probes,
                f64::INFINITY,
                allow,
            );
            let filt_f64 = tree_f64.route_shards_with_filter(
                Metric::Cosine,
                &query,
                probes,
                f64::INFINITY,
                allow,
            );
            assert_eq!(
                filt_f32, filt_f64,
                "filtered parity shard_count={shard_count}"
            );
            assert!(filt_f32.iter().all(|&s| s < shard_count && allow(s)));
        }
    }

    #[tokio::test]
    async fn global_read_tree_streamed_shard_reps_cross_chunk_boundary_and_windows() {
        let backend = Arc::new(InMemory::new());
        let blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let tenant = "tenant-stream";
        let logical_index = "idx-stream";
        let tree_uuid = "22222222-2222-4222-8222-222222222222";
        let tree_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}/{tree_uuid}");

        // 1. Real MAX_BATCH_BYTES boundary split: dimension=3 (12 bytes/vec), 2,048 shards * 43 vecs
        //    = 88,064 vecs = 1,056,768 bytes (> MAX_BATCH_BYTES = 1,048,576). Vector #87,381 starts at
        //    byte 1,048,572, straddling 4 bytes in chunk 0 and 8 bytes in chunk 1.
        let shard_count = 2_048usize;
        let dim = 3usize;
        let vecs_per_shard = 43usize;
        let raw_reps: Vec<Vec<Vec<f32>>> = (0..shard_count)
            .map(|s| {
                (0..vecs_per_shard)
                    .map(|v| vec![s as f32 + 0.25, v as f32 + 0.5, (s * 43 + v) as f32])
                    .collect()
            })
            .collect();
        let (counts, rep_refs) = upload_shard_reps_f32_streamed(
            blobs.as_ref(),
            &format!("{tree_prefix}/shard-reps"),
            &raw_reps,
            dim,
        )
        .await
        .unwrap();
        assert_eq!(rep_refs.len(), 2);
        assert_eq!(
            rep_refs[0].bytes as usize,
            MAX_BATCH_BYTES + s3v_format::layout::ENVELOPE_HEADER_BYTES
        );
        assert_eq!(
            rep_refs[1].bytes as usize,
            88_064 * 12 - MAX_BATCH_BYTES + s3v_format::layout::ENVELOPE_HEADER_BYTES
        );

        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("s-{i:04}"),
            })
            .collect();
        let digests: Vec<String> = (0..shard_count).map(|i| format!("{i:064x}")).collect();
        let manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count,
            shard_ids: shard_ids.clone(),
            l0_count: 1,
            l0_centers: vec![ObjectRef {
                key: format!("{tree_prefix}/l0-centers/0"),
                sha256: "0".repeat(64),
                bytes: 12,
            }],
            coarse_shard_routing: vec![vec![0]],
            shard_manifest_digests: digests.clone(),
            shard_rep_counts: counts,
            shard_rep_objects: rep_refs,
            created_at_ms: 1,
        };
        let decoded = fetch_and_decode_cached_shard_reps(blobs.as_ref(), &manifest, dim)
            .await
            .unwrap();
        assert_eq!(decoded.len(), shard_count);
        for s in 0..shard_count {
            assert_eq!(decoded[s].0, digests[s]);
            assert_eq!(decoded[s].1, raw_reps[s], "mismatch at shard {s}");
        }

        // 2. Multi-window streaming (> SHARD_SAMPLE_CONCURRENCY = 16 chunks) with odd chunk size (13 bytes,
        //    splitting individual f32 values across chunk boundaries) and empty shards interspersed.
        let win_shards = 40usize;
        let win_dim = 5usize;
        let win_reps: Vec<Vec<Vec<f32>>> = (0..win_shards)
            .map(|s| {
                if s % 7 == 0 {
                    Vec::new()
                } else {
                    (0..3)
                        .map(|v| {
                            (0..win_dim)
                                .map(|d| (s * 100 + v * 10 + d) as f32 + 0.125)
                                .collect()
                        })
                        .collect()
                }
            })
            .collect();
        let win_chunk_bytes = 13usize;
        let win_prefix = format!("{tree_prefix}/win/shard-reps");
        let (win_counts, win_refs) = upload_shard_reps_f32_streamed_with_chunk_bytes(
            blobs.as_ref(),
            &win_prefix,
            &win_reps,
            win_dim,
            win_chunk_bytes,
        )
        .await
        .unwrap();
        assert!(
            win_refs.len() > SHARD_SAMPLE_CONCURRENCY,
            "expected > {SHARD_SAMPLE_CONCURRENCY} chunks to test multiple windows, got {}",
            win_refs.len()
        );
        let win_digests: Vec<String> = (0..win_shards).map(|i| format!("{i:064x}")).collect();
        let win_manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count: win_shards,
            shard_ids: (0..win_shards)
                .map(|i| IndexId {
                    tenant: tenant.into(),
                    index: format!("w-{i:04}"),
                })
                .collect(),
            l0_count: 1,
            l0_centers: vec![ObjectRef {
                key: format!("{tree_prefix}/l0-centers/0"),
                sha256: "0".repeat(64),
                bytes: 20,
            }],
            coarse_shard_routing: vec![vec![0]],
            shard_manifest_digests: win_digests.clone(),
            shard_rep_counts: win_counts,
            shard_rep_objects: win_refs,
            created_at_ms: 1,
        };
        let win_decoded = fetch_and_decode_cached_shard_reps_with_chunk_bytes(
            blobs.as_ref(),
            &win_manifest,
            win_dim,
            win_chunk_bytes,
        )
        .await
        .unwrap();
        for s in 0..win_shards {
            assert_eq!(win_decoded[s].0, win_digests[s]);
            assert_eq!(win_decoded[s].1, win_reps[s], "window shard {s}");
        }

        // Corrupt chunk length mismatch fails closed.
        let mut bad_manifest = win_manifest;
        bad_manifest.shard_rep_counts[1] += 1;
        assert!(
            fetch_and_decode_cached_shard_reps_with_chunk_bytes(
                blobs.as_ref(),
                &bad_manifest,
                win_dim,
                win_chunk_bytes,
            )
            .await
            .is_err()
        );
    }

    #[tokio::test]
    async fn global_read_tree_delta_rebuild_reuses_multi_chunk_shard_reps() {
        let backend = Arc::new(InMemory::new());
        let raw_blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let tenant = "tenant-delta-mc";
        let logical_index = "idx-delta-mc";
        let principal = Principal::local(tenant.into()).unwrap();
        // 32 shards x 32 vecs x 512 dims x 4B = 2,097,152 bytes = 2 full MAX_BATCH_BYTES chunks.
        let dim = 512usize;
        let shard_count = 32usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("mc-shard-{i:02}"),
            })
            .collect();
        let engine = Engine::new(metadata.clone(), Arc::clone(&raw_blobs))
            .with_vector_only_checkpoints(true);

        for (s, shard_id) in shard_ids.iter().enumerate() {
            engine
                .create_index(&principal, shard_id, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "mc-writer")
                .await
                .unwrap();
            let mut mutations = Vec::with_capacity(32);
            for v in 0..32usize {
                let mut vec = vec![0.01_f32; dim];
                vec[(s * 16 + v) % dim] = 1.0;
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("doc-{s}-{v}"),
                        vector: vec,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                });
            }
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("init-{s}"),
                    mutations,
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        let head1 = build_and_publish_global_read_tree(
            raw_blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            2,
        )
        .await
        .unwrap();
        let manifest1_bytes = raw_blobs.get(&head1.manifest).await.unwrap();
        let manifest1 = decode_global_tree_manifest(&manifest1_bytes).unwrap();
        assert_eq!(manifest1.shard_rep_objects.len(), 2);

        // Mutate shard 0 only and trigger delta rebuild; verify cached multi-chunk reps are reused.
        let writer0 = engine
            .claim_writer(&principal, &shard_ids[0], "mc-writer-delta")
            .await
            .unwrap();
        let mut delta_vec = vec![0.0_f32; dim];
        delta_vec[dim - 1] = 1.0;
        engine
            .apply(
                &principal,
                &shard_ids[0],
                &writer0,
                "delta-0",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "doc-delta-0".into(),
                        vector: delta_vec,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shard_ids[0], &writer0, 1)
            .await
            .unwrap();

        let head2 = build_and_publish_global_read_tree(
            raw_blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            8,
            2,
        )
        .await
        .unwrap();
        assert_ne!(head2.tree_uuid, head1.tree_uuid);
        let manifest2_bytes = raw_blobs.get(&head2.manifest).await.unwrap();
        let manifest2 = decode_global_tree_manifest(&manifest2_bytes).unwrap();
        assert_eq!(manifest2.shard_rep_objects.len(), 3);
        assert_eq!(manifest2.shard_rep_counts[0], 33);
        assert_eq!(
            manifest2.shard_rep_counts[1..],
            manifest1.shard_rep_counts[1..]
        );
        assert_ne!(
            manifest2.shard_manifest_digests[0],
            manifest1.shard_manifest_digests[0]
        );
        assert_eq!(
            manifest2.shard_manifest_digests[1..],
            manifest1.shard_manifest_digests[1..]
        );
    }

    #[tokio::test]
    async fn global_read_tree_4096_max_tenant_512_l0_zstd_manifest_roundtrip_and_malformed_decode()
    {
        let tenant_owned = "t".repeat(128);
        let tenant = tenant_owned.as_str();
        let logical_index = "idx-max-tenant-4096-l0-512";
        let tree_uuid = "22222222-2222-4222-8222-222222222222";
        let shard_count = MAX_LOGICAL_SHARDS;
        let l0_count = MAX_GLOBAL_READ_TREE_L0_CLUSTERS;
        assert_eq!(shard_count, 4096);
        assert_eq!(l0_count, 512);
        assert_eq!(MAX_GLOBAL_TREE_SHARD_REP_OBJECTS, 256);

        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("{i:032x}"),
            })
            .collect();
        let digests: Vec<String> = (0..shard_count).map(|i| format!("{i:064x}")).collect();
        let tree_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}/{tree_uuid}");
        let shard_rep_objects: Vec<ObjectRef> = (0..MAX_GLOBAL_TREE_SHARD_REP_OBJECTS)
            .map(|page| ObjectRef {
                key: format!("{tree_prefix}/shard-reps/{page}"),
                sha256: format!("{page:064x}"),
                bytes: MAX_BATCH_BYTES as u64,
            })
            .collect();
        let l0_centers_refs: Vec<ObjectRef> = (0..2)
            .map(|page| ObjectRef {
                key: format!("{tree_prefix}/l0-centers/{page}"),
                sha256: format!("{page:064x}"),
                bytes: MAX_BATCH_BYTES as u64,
            })
            .collect();
        let mut coarse_shard_routing = vec![Vec::new(); l0_count];
        for s in 0..shard_count {
            coarse_shard_routing[s % l0_count].push(s);
            coarse_shard_routing[(s + 1) % l0_count].push(s);
        }

        let max_manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count,
            shard_ids: shard_ids.clone(),
            l0_count,
            l0_centers: l0_centers_refs,
            coarse_shard_routing,
            shard_manifest_digests: digests.clone(),
            shard_rep_counts: vec![MAX_SAMPLES_PER_SHARD as u32; shard_count],
            shard_rep_objects,
            created_at_ms: 1_700_000_000_000,
        };
        validate_tree_manifest(&max_manifest, tenant, logical_index, tree_uuid).unwrap();

        let plain_json = serde_json::to_vec(&max_manifest).unwrap();
        assert!(
            plain_json.len() > MAX_BATCH_BYTES,
            "expected 128-byte tenant 4,096-shard manifest JSON ({}) > MAX_BATCH_BYTES ({MAX_BATCH_BYTES})",
            plain_json.len()
        );
        let compressed_manifest = encode_global_tree_manifest(&max_manifest).unwrap();
        assert!(compressed_manifest.starts_with(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC));
        assert!(
            compressed_manifest.len() <= MAX_BATCH_BYTES / 2,
            "expected S3GM\\x01 manifest ({}) comfortably under MAX_BATCH_BYTES ({MAX_BATCH_BYTES})",
            compressed_manifest.len()
        );
        assert_eq!(
            decode_global_tree_manifest(&compressed_manifest).unwrap(),
            max_manifest
        );

        // Small manifests remain plain JSON for V1 rollback compatibility.
        let mut small_manifest = max_manifest.clone();
        small_manifest.shard_count = 1;
        small_manifest.shard_ids.truncate(1);
        small_manifest.l0_count = 1;
        small_manifest.l0_centers.truncate(1);
        small_manifest.coarse_shard_routing = vec![vec![0]];
        small_manifest.shard_manifest_digests.truncate(1);
        small_manifest.shard_rep_counts = vec![1];
        small_manifest.shard_rep_objects.truncate(1);
        let small_encoded = encode_global_tree_manifest(&small_manifest).unwrap();
        assert!(small_encoded.starts_with(b"{"));
        assert_eq!(
            decode_global_tree_manifest(&small_encoded).unwrap(),
            small_manifest
        );

        // Full publish -> load -> route -> delta rebuild round-trip with 128-byte tenant,
        // 4,096 shards, 512 L0 clusters, full 4,096 SHA-256 digests, and rep metadata.
        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let dim = 16usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let corner_vec = |cluster: usize| -> Vec<f32> {
            let mut v = vec![0.0_f32; dim];
            for (bit, slot) in v.iter_mut().take(9).enumerate() {
                *slot = if (cluster >> bit) & 1 == 1 { 1.0 } else { -1.0 };
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            v
        };
        let l0_centers_512: Vec<Vec<f64>> = (0..l0_count)
            .map(|c| corner_vec(c).into_iter().map(f64::from).collect())
            .collect();
        let mut per_shard_reps: Vec<Vec<Vec<f32>>> = (0..shard_count)
            .map(|s| vec![corner_vec(s % l0_count)])
            .collect();
        let head1 = build_and_publish_global_read_tree_with_prior_centers(
            blobs.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            per_shard_reps.clone(),
            digests.clone(),
            l0_count,
            2,
            Some(l0_centers_512),
            None,
            false,
        )
        .await
        .unwrap();
        let raw_manifest_1 = blobs.get(&head1.manifest).await.unwrap();
        assert!(raw_manifest_1.starts_with(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC));
        assert!(raw_manifest_1.len() <= MAX_BATCH_BYTES);

        let loaded1 = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded1.manifest.shard_count, shard_count);
        assert_eq!(loaded1.manifest.l0_count, l0_count);
        assert_eq!(loaded1.manifest.shard_manifest_digests.len(), shard_count);
        assert_eq!(loaded1.manifest.shard_rep_counts.len(), shard_count);
        assert!(!loaded1.manifest.shard_rep_objects.is_empty());

        let query = corner_vec(3);
        let routed1 = loaded1.route_shards(Metric::Cosine, &query, 16);
        assert!(!routed1.is_empty());
        assert!(routed1.contains(&3));

        // Delta rebuild from S3GM\x01 prior manifest via try_load_prior_manifest_body.
        let prior_state =
            load_prior_tree_manifest(blobs.as_ref(), tenant, logical_index, &shard_ids)
                .await
                .unwrap();
        let prior_manifest = prior_state
            .manifest
            .expect("S3GM\\x01 prior manifest must decode");
        let cached = fetch_and_decode_cached_shard_reps(blobs.as_ref(), &prior_manifest, dim)
            .await
            .unwrap();
        assert_eq!(cached.len(), shard_count);

        let q5 = corner_vec(5);
        per_shard_reps[0] = vec![q5.clone()];
        let mut updated_digests = digests;
        updated_digests[0] = format!("{:064x}", 0xffff_ffff_usize);
        let prior_centers =
            fetch_and_decode_global_centers(blobs.as_ref(), &prior_manifest.l0_centers, l0_count)
                .await
                .unwrap();
        let updated_routing = apply_delta_routing_update(
            Metric::Cosine,
            &prior_centers,
            &prior_manifest.coarse_shard_routing,
            &per_shard_reps,
            &[0],
            2,
        )
        .unwrap();
        let head2 = publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            prior_centers,
            updated_routing,
            per_shard_reps,
            updated_digests.clone(),
            2,
            prior_state.head_etag,
        )
        .await
        .unwrap();
        assert_ne!(head1.tree_uuid, head2.tree_uuid);

        let loaded2 = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            loaded2.manifest.shard_manifest_digests[0],
            updated_digests[0]
        );
        let routed2 = loaded2.route_shards(Metric::Cosine, &q5, 4096);
        assert!(routed2.contains(&0));

        // Fail-closed rejection of malformed / truncated / bomb / trailing-byte S3GM\x01 payloads.
        let valid_json = serde_json::to_vec(&small_manifest).unwrap();
        let valid_compressed =
            zstd::bulk::compress(&valid_json, GLOBAL_TREE_MANIFEST_ZSTD_LEVEL).unwrap();

        let mut wrong_smaller_len = Vec::new();
        wrong_smaller_len.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        wrong_smaller_len.extend_from_slice(&((valid_json.len() - 1) as u32).to_le_bytes());
        wrong_smaller_len.extend_from_slice(&valid_compressed);

        let mut wrong_larger_len = Vec::new();
        wrong_larger_len.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        wrong_larger_len.extend_from_slice(&((valid_json.len() + 1) as u32).to_le_bytes());
        wrong_larger_len.extend_from_slice(&valid_compressed);

        let mut zero_len = Vec::new();
        zero_len.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        zero_len.extend_from_slice(&0u32.to_le_bytes());
        zero_len.extend_from_slice(&valid_compressed);

        let mut over_max_len = Vec::new();
        over_max_len.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        over_max_len.extend_from_slice(
            &((MAX_GLOBAL_TREE_MANIFEST_UNCOMPRESSED_BYTES + 1) as u32).to_le_bytes(),
        );
        over_max_len.extend_from_slice(&valid_compressed);

        let non_json_payload = b"not-json-manifest";
        let non_json_compressed =
            zstd::bulk::compress(non_json_payload, GLOBAL_TREE_MANIFEST_ZSTD_LEVEL).unwrap();
        let mut non_json_framed = Vec::new();
        non_json_framed.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        non_json_framed.extend_from_slice(&(non_json_payload.len() as u32).to_le_bytes());
        non_json_framed.extend_from_slice(&non_json_compressed);

        let mut trailing_garbage = Vec::new();
        trailing_garbage.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        trailing_garbage.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        trailing_garbage.extend_from_slice(&valid_compressed);
        trailing_garbage.extend_from_slice(b"extra");

        let empty_zstd_frame = zstd::bulk::compress(&[], GLOBAL_TREE_MANIFEST_ZSTD_LEVEL).unwrap();
        let mut trailing_second_frame = Vec::new();
        trailing_second_frame.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        trailing_second_frame.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        trailing_second_frame.extend_from_slice(&valid_compressed);
        trailing_second_frame.extend_from_slice(&empty_zstd_frame);

        let mut corrupt_zstd_payload = Vec::new();
        corrupt_zstd_payload.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        corrupt_zstd_payload.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        corrupt_zstd_payload.extend_from_slice(b"\xde\xad\xbe\xef\x00\x01");

        let bomb_payload = vec![b' '; 64 * 1024];
        let bomb_compressed =
            zstd::bulk::compress(&bomb_payload, GLOBAL_TREE_MANIFEST_ZSTD_LEVEL).unwrap();
        let mut bomb_framed = Vec::new();
        bomb_framed.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        bomb_framed.extend_from_slice(&64u32.to_le_bytes());
        bomb_framed.extend_from_slice(&bomb_compressed);

        for (case_name, bad_bytes) in [
            ("empty", Vec::new()),
            ("unknown-magic", b"S3GM\x02\x01\x00\x00\x00{}".to_vec()),
            ("truncated-magic", b"S3GM".to_vec()),
            ("truncated-header", b"S3GM\x01\x01\x00".to_vec()),
            ("header-only", b"S3GM\x01\x10\x00\x00\x00".to_vec()),
            ("claimed-zero-len", zero_len),
            ("claimed-oversized-len", over_max_len),
            ("claimed-smaller-than-actual", wrong_smaller_len),
            ("claimed-larger-than-actual", wrong_larger_len),
            ("missing-json-brace-prefix", non_json_framed),
            ("trailing-garbage", trailing_garbage),
            ("trailing-second-frame", trailing_second_frame),
            ("corrupt-zstd-stream", corrupt_zstd_payload),
            ("zstd-bomb-small-claim", bomb_framed),
            ("over-1mib-raw", vec![b'{'; MAX_BATCH_BYTES + 1]),
        ] {
            match decode_global_tree_manifest(&bad_bytes) {
                Err(Error::Corrupt(_)) => {}
                Err(other) => panic!("case {case_name} expected Error::Corrupt, got {other:?}"),
                Ok(_) => panic!("case {case_name} unexpectedly succeeded"),
            }
        }
    }

    #[tokio::test]
    async fn global_read_tree_rejects_inconsistent_shard_rep_counts_and_objects() {
        let tenant = "tenant-rep-bounds";
        let logical_index = "idx-rep-bounds";
        let tree_uuid = "33333333-3333-4333-8333-333333333333";
        let tree_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}/{tree_uuid}");
        let shard_count = 2usize;
        let base_manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count,
            shard_ids: (0..shard_count)
                .map(|i| IndexId {
                    tenant: tenant.into(),
                    index: format!("s{i}"),
                })
                .collect(),
            l0_count: 1,
            l0_centers: vec![ObjectRef {
                key: format!("{tree_prefix}/l0-centers/0"),
                sha256: "0".repeat(64),
                bytes: 32,
            }],
            coarse_shard_routing: vec![vec![0, 1]],
            shard_manifest_digests: vec!["0".repeat(64); shard_count],
            shard_rep_counts: vec![0; shard_count],
            shard_rep_objects: Vec::new(),
            created_at_ms: 1,
        };
        validate_tree_manifest(&base_manifest, tenant, logical_index, tree_uuid).unwrap();

        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());

        // 1. Zero total vectors with non-empty shard_rep_objects must fail closed.
        let mut zero_count_with_objects = base_manifest.clone();
        zero_count_with_objects.shard_rep_objects = vec![ObjectRef {
            key: format!("{tree_prefix}/shard-reps/0"),
            sha256: "a".repeat(64),
            bytes: 32,
        }];
        assert!(matches!(
            validate_tree_manifest(&zero_count_with_objects, tenant, logical_index, tree_uuid),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            fetch_and_decode_cached_shard_reps(blobs.as_ref(), &zero_count_with_objects, 4).await,
            Err(Error::Corrupt(_))
        ));

        // 2. Non-zero total vectors with empty shard_rep_objects must fail closed.
        let mut nonzero_count_without_objects = base_manifest.clone();
        nonzero_count_without_objects.shard_rep_counts = vec![1, 0];
        assert!(matches!(
            validate_tree_manifest(
                &nonzero_count_without_objects,
                tenant,
                logical_index,
                tree_uuid,
            ),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            fetch_and_decode_cached_shard_reps(blobs.as_ref(), &nonzero_count_without_objects, 4)
                .await,
            Err(Error::Corrupt(_))
        ));

        // 3. Per-shard count > MAX_SAMPLES_PER_SHARD must fail closed.
        let mut over_per_shard_cap = base_manifest;
        over_per_shard_cap.shard_rep_counts = vec![MAX_SAMPLES_PER_SHARD as u32 + 1, 0];
        over_per_shard_cap.shard_rep_objects = vec![ObjectRef {
            key: format!("{tree_prefix}/shard-reps/0"),
            sha256: "b".repeat(64),
            bytes: (MAX_SAMPLES_PER_SHARD + 1) as u64 * 16 + 16,
        }];
        assert!(matches!(
            validate_tree_manifest(&over_per_shard_cap, tenant, logical_index, tree_uuid),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            fetch_and_decode_cached_shard_reps(blobs.as_ref(), &over_per_shard_cap, 4).await,
            Err(Error::Corrupt(_))
        ));
    }
}
