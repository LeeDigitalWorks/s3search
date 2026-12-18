//! Decoupled Global 2-Level Centroid Read Tree (`L0` coarse shard router)
//! for `K`-shard logical indexes (`v1/tenants/{tenant}/global-trees/...`).
#[cfg(test)]
use super::read_manifest;
use super::{
    Checkpoint, MAX_BATCH_BYTES, adjust_wal_reservation as adjust_reservation, checked_reference,
    corrupt, decode,
    delta_segments::{
        load_delta_vectors_budgeted, overlay_delete_entry_bytes as wal_delete_entry_bytes,
        overlay_retained_bytes, overlay_upsert_entry_bytes as wal_upsert_entry_bytes,
    },
    fetch_refs_bounded, read_manifest_budgeted, read_record_page_with_wal_budget,
};
use crate::{
    Error, Result,
    metadata::Metadata,
    metrics::Metrics,
    model::{IndexId, IndexSchema, Metric, Mutation, ObjectRef, Snapshot, WalRef},
    query::snapshot::{
        DEFAULT_WAL_BATCH_BUDGET_BYTES, SharedWalBatchBudget, WalBatchReservation,
        decoded_wal_batch_budget,
    },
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
use serde::{
    Deserialize, Serialize,
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fmt,
    io::{self, BufReader, Cursor, Read, Write},
    marker::PhantomData,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

pub const GLOBAL_READ_TREE_FORMAT_VERSION: u32 = 1;
pub const MAX_GLOBAL_READ_TREE_L0_CLUSTERS: usize = MAX_HIERARCHICAL_L0_CLUSTERS;
pub const DEFAULT_GLOBAL_TREE_L0_CLUSTERS: usize = 64;
pub const DEFAULT_GLOBAL_TREE_MULTI_ASSIGN: usize = 2;

const SHARD_SAMPLE_CONCURRENCY: usize = 16;
const GLOBAL_TREE_WAL_FETCH_WINDOW: usize = 4;
const MAX_SAMPLES_PER_SHARD: usize = 64;
const MAX_GLOBAL_TRAIN_SAMPLES: usize = 32_768;
const GLOBAL_TREE_MANIFEST_ZSTD_MAGIC: &[u8; 5] = b"S3GM\x01";
const GLOBAL_TREE_MANIFEST_ZSTD_HEADER_BYTES: usize =
    GLOBAL_TREE_MANIFEST_ZSTD_MAGIC.len() + size_of::<u32>();
const MAX_GLOBAL_TREE_MANIFEST_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;
const GLOBAL_TREE_MANIFEST_ZSTD_LEVEL: i32 = 3;
const GLOBAL_TREE_MANIFEST_ZSTD_WINDOW_LOG: u32 = 21;
const ZSTD_MANIFEST_COMPRESS_WORKSPACE_BYTES: u64 = 4 * 1024 * 1024;
// Explicit 2 MiB window (log 21) plus 1 MiB covering ZSTD_DCtx tables, two 128 KiB output blocks,
// and a 128 KiB input block.
const ZSTD_MANIFEST_DECOMPRESS_WORKSPACE_BYTES: u64 =
    (1u64 << GLOBAL_TREE_MANIFEST_ZSTD_WINDOW_LOG) + 1024 * 1024;
const MANIFEST_DECODE_READ_BUFFER_BYTES: usize = 64 * 1024;
const MAX_MANIFEST_JSON_STRING_BYTES: usize = 8 * 1024;
const MAX_MANIFEST_JSON_NUMBER_BYTES: usize = 64;
const MANIFEST_JSON_STREAM_SCRATCH_BYTES: u64 =
    (MAX_MANIFEST_JSON_STRING_BYTES.next_power_of_two() * 2) as u64;
const WAL_METADATA_ENTRY_OVERHEAD_BYTES: u64 =
    (size_of::<String>() + size_of::<serde_json::Value>() + 64) as u64;

struct BoundedCountingWriter {
    written: usize,
    limit: usize,
}

impl Write for BoundedCountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let next = self
            .written
            .checked_add(buf.len())
            .filter(|&n| n <= self.limit)
            .ok_or_else(|| io::Error::new(io::ErrorKind::WriteZero, "limit exceeded"))?;
        self.written = next;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct BoundedVecWriter {
    buf: Vec<u8>,
    limit: usize,
}

impl Write for BoundedVecWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let next = self
            .buf
            .len()
            .checked_add(buf.len())
            .filter(|&n| n <= self.limit)
            .ok_or_else(|| io::Error::new(io::ErrorKind::WriteZero, "limit exceeded"))?;
        self.buf.extend_from_slice(buf);
        debug_assert_eq!(self.buf.len(), next);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct JsonTokenLenLimiter {
    max_string_bytes: usize,
    max_number_bytes: usize,
    in_string: bool,
    escaped: bool,
    current_string_len: usize,
    current_number_len: usize,
    max_token_len: usize,
}

impl JsonTokenLenLimiter {
    fn new(max_string_bytes: usize, max_number_bytes: usize) -> Self {
        Self {
            max_string_bytes,
            max_number_bytes,
            in_string: false,
            escaped: false,
            current_string_len: 0,
            current_number_len: 0,
            max_token_len: 0,
        }
    }

    fn feed(&mut self, bytes: &[u8]) -> std::result::Result<(), ()> {
        for &b in bytes {
            if !self.in_string {
                if b == b'"' {
                    self.max_token_len = self.max_token_len.max(self.current_number_len);
                    self.current_number_len = 0;
                    self.in_string = true;
                    self.escaped = false;
                    self.current_string_len = 0;
                } else if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.current_number_len = self.current_number_len.saturating_add(1);
                    if self.current_number_len > self.max_number_bytes {
                        return Err(());
                    }
                } else {
                    self.max_token_len = self.max_token_len.max(self.current_number_len);
                    self.current_number_len = 0;
                }
                continue;
            }
            if self.escaped {
                self.escaped = false;
            } else if b == b'\\' {
                self.escaped = true;
            } else if b == b'"' {
                self.max_token_len = self.max_token_len.max(self.current_string_len);
                self.in_string = false;
                self.current_string_len = 0;
                continue;
            }
            self.current_string_len = self.current_string_len.saturating_add(1);
            if self.current_string_len > self.max_string_bytes {
                return Err(());
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> std::result::Result<usize, ()> {
        if self.in_string {
            return Err(());
        }
        self.max_token_len = self.max_token_len.max(self.current_number_len);
        self.current_number_len = 0;
        Ok(self.max_token_len)
    }
}

fn scan_max_json_token_bytes_with_limits(
    bytes: &[u8],
    max_string_bytes: usize,
    max_number_bytes: usize,
) -> Result<usize> {
    let mut limiter = JsonTokenLenLimiter::new(max_string_bytes, max_number_bytes);
    limiter
        .feed(bytes)
        .and_then(|()| limiter.finish())
        .map_err(|()| corrupt("JSON token invalid or exceeds maximum length"))
}

fn scan_max_json_token_bytes(bytes: &[u8]) -> Result<usize> {
    scan_max_json_token_bytes_with_limits(
        bytes,
        MAX_MANIFEST_JSON_STRING_BYTES,
        MAX_MANIFEST_JSON_NUMBER_BYTES,
    )
}

fn json_token_scratch_bound(max_token_bytes: usize) -> u64 {
    if max_token_bytes == 0 {
        0
    } else {
        (max_token_bytes.max(4).next_power_of_two() * 2) as u64
    }
}

struct ManifestFrameReader<R> {
    inner: R,
    expected_len: usize,
    read_bytes: usize,
    checked_prefix: bool,
    token_limiter: JsonTokenLenLimiter,
}

impl<R> ManifestFrameReader<R> {
    fn new(inner: R, expected_len: usize) -> Self {
        Self {
            inner,
            expected_len,
            read_bytes: 0,
            checked_prefix: false,
            token_limiter: JsonTokenLenLimiter::new(
                MAX_MANIFEST_JSON_STRING_BYTES,
                MAX_MANIFEST_JSON_NUMBER_BYTES,
            ),
        }
    }
}

impl<R: Read> Read for ManifestFrameReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n == 0 {
            self.token_limiter.finish().map_err(|()| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "global read tree manifest ended inside unterminated JSON string",
                )
            })?;
            return Ok(0);
        }
        if !self.checked_prefix {
            self.checked_prefix = true;
            if buf[0] != b'{' {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "global read tree manifest missing JSON object prefix",
                ));
            }
        }
        let next = self
            .read_bytes
            .checked_add(n)
            .filter(|&total| total <= self.expected_len)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "global read tree manifest decompressed length exceeded header claim",
                )
            })?;
        self.token_limiter.feed(&buf[..n]).map_err(|()| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "global read tree manifest JSON token exceeds maximum length",
            )
        })?;
        self.read_bytes = next;
        Ok(n)
    }
}

fn measure_json_bytes_bounded<T: Serialize>(
    value: &T,
    limit: usize,
    over_limit_msg: &'static str,
) -> Result<usize> {
    let mut counter = BoundedCountingWriter { written: 0, limit };
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => Ok(counter.written),
        Err(err) if err.io_error_kind() == Some(io::ErrorKind::WriteZero) => {
            Err(Error::Capacity(over_limit_msg.into()))
        }
        Err(err) => Err(err.into()),
    }
}

fn encode_global_tree_manifest_budgeted(
    manifest: &GlobalReadTreeManifest,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(Bytes, Option<WalBatchReservation>)> {
    let exact_json_bytes = measure_json_bytes_bounded(
        manifest,
        MAX_GLOBAL_TREE_MANIFEST_UNCOMPRESSED_BYTES,
        "global read tree manifest exceeds maximum uncompressed size",
    )?;
    if exact_json_bytes <= MAX_BATCH_BYTES {
        let mut res = wal_budget
            .map(|b| {
                b.try_reserve_bytes(exact_json_bytes as u64)
                    .map_err(Error::from)
            })
            .transpose()?;
        let mut encoded = Vec::with_capacity(exact_json_bytes);
        serde_json::to_writer(&mut encoded, manifest)?;
        let cap = encoded.capacity() as u64;
        if let (Some(b), Some(r)) = (wal_budget, res.as_mut())
            && cap != exact_json_bytes as u64
        {
            let mut held = exact_json_bytes as u64;
            adjust_reservation(b, r, &mut held, cap)?;
        }
        return Ok((Bytes::from(encoded), res));
    }

    let uncompressed_len = u32::try_from(exact_json_bytes).map_err(|_| {
        Error::Capacity("global read tree manifest exceeds maximum framing length".into())
    })?;
    let peak_bytes =
        (MAX_BATCH_BYTES as u64).saturating_add(ZSTD_MANIFEST_COMPRESS_WORKSPACE_BYTES);
    let mut res = wal_budget
        .map(|b| b.try_reserve_bytes(peak_bytes).map_err(Error::from))
        .transpose()?;
    let mut out = BoundedVecWriter {
        buf: Vec::with_capacity(MAX_BATCH_BYTES),
        limit: MAX_BATCH_BYTES,
    };
    out.buf.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
    out.buf.extend_from_slice(&uncompressed_len.to_le_bytes());

    let mut encoder = zstd::stream::write::Encoder::new(out, GLOBAL_TREE_MANIFEST_ZSTD_LEVEL)
        .map_err(|_| corrupt("global read tree manifest encoder init failed"))?;
    encoder
        .set_pledged_src_size(Some(exact_json_bytes as u64))
        .map_err(|_| corrupt("global read tree manifest encoder size init failed"))?;
    encoder
        .window_log(GLOBAL_TREE_MANIFEST_ZSTD_WINDOW_LOG)
        .map_err(|_| corrupt("global read tree manifest encoder window init failed"))?;
    match serde_json::to_writer(&mut encoder, manifest) {
        Ok(()) => {}
        Err(err) if err.io_error_kind() == Some(io::ErrorKind::WriteZero) => {
            return Err(Error::Capacity(
                "global read tree manifest exceeds 1 MiB object limit".into(),
            ));
        }
        Err(err) => return Err(err.into()),
    }
    let finished = match encoder.finish() {
        Ok(writer) => writer,
        Err(err) if err.kind() == io::ErrorKind::WriteZero => {
            return Err(Error::Capacity(
                "global read tree manifest exceeds 1 MiB object limit".into(),
            ));
        }
        Err(_) => return Err(corrupt("global read tree manifest compression failed")),
    };
    let compact = if finished.buf.capacity() == finished.buf.len() {
        finished.buf
    } else {
        let mut exact = Vec::with_capacity(finished.buf.len());
        exact.extend_from_slice(&finished.buf);
        drop(finished);
        exact
    };
    if let Some(reservation) = res.as_mut() {
        reservation.shrink_to(compact.capacity() as u64);
    }
    Ok((Bytes::from(compact), res))
}

#[cfg(test)]
fn encode_global_tree_manifest(manifest: &GlobalReadTreeManifest) -> Result<Bytes> {
    encode_global_tree_manifest_budgeted(manifest, None).map(|(bytes, _)| bytes)
}

fn encode_global_tree_head_budgeted(
    head: &GlobalReadTreeHead,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(Bytes, Option<WalBatchReservation>)> {
    let exact_head_bytes = measure_json_bytes_bounded(
        head,
        MAX_BATCH_BYTES,
        "global read tree head exceeds 1 MiB object limit",
    )?;
    let mut res = wal_budget
        .map(|b| {
            b.try_reserve_bytes(exact_head_bytes as u64)
                .map_err(Error::from)
        })
        .transpose()?;
    let mut encoded = Vec::with_capacity(exact_head_bytes);
    serde_json::to_writer(&mut encoded, head)?;
    let cap = encoded.capacity() as u64;
    if let (Some(b), Some(r)) = (wal_budget, res.as_mut())
        && cap != exact_head_bytes as u64
    {
        let mut held = exact_head_bytes as u64;
        adjust_reservation(b, r, &mut held, cap)?;
    }
    Ok((Bytes::from(encoded), res))
}

fn object_ref_heap_capacity(obj: &ObjectRef) -> usize {
    obj.key.capacity().saturating_add(obj.sha256.capacity())
}

fn global_tree_manifest_retained_bytes(manifest: &GlobalReadTreeManifest) -> u64 {
    let shard_ids_bytes = manifest
        .shard_ids
        .capacity()
        .saturating_mul(size_of::<IndexId>())
        .saturating_add(
            manifest
                .shard_ids
                .iter()
                .map(|id| id.tenant.capacity().saturating_add(id.index.capacity()))
                .sum::<usize>(),
        );
    let l0_centers_bytes = manifest
        .l0_centers
        .capacity()
        .saturating_mul(size_of::<ObjectRef>())
        .saturating_add(
            manifest
                .l0_centers
                .iter()
                .map(object_ref_heap_capacity)
                .sum::<usize>(),
        );
    let digests_bytes = manifest
        .shard_manifest_digests
        .capacity()
        .saturating_mul(size_of::<String>())
        .saturating_add(
            manifest
                .shard_manifest_digests
                .iter()
                .map(String::capacity)
                .sum::<usize>(),
        );
    let rep_counts_bytes = manifest
        .shard_rep_counts
        .capacity()
        .saturating_mul(size_of::<u32>());
    let rep_objects_bytes = manifest
        .shard_rep_objects
        .capacity()
        .saturating_mul(size_of::<ObjectRef>())
        .saturating_add(
            manifest
                .shard_rep_objects
                .iter()
                .map(object_ref_heap_capacity)
                .sum::<usize>(),
        );
    let pm_digest_bytes = manifest
        .partition_map_digest
        .as_ref()
        .map_or(0, String::capacity);
    (size_of::<GlobalReadTreeManifest>() as u64)
        .saturating_add(manifest.tenant.capacity() as u64)
        .saturating_add(manifest.logical_index.capacity() as u64)
        .saturating_add(shard_ids_bytes as u64)
        .saturating_add(l0_centers_bytes as u64)
        .saturating_add(coarse_routing_retained_bytes(
            &manifest.coarse_shard_routing,
        ))
        .saturating_add(digests_bytes as u64)
        .saturating_add(rep_counts_bytes as u64)
        .saturating_add(rep_objects_bytes as u64)
        .saturating_add(pm_digest_bytes as u64)
}

struct ManifestBudgetTracker<'a> {
    wal_budget: Option<&'a SharedWalBatchBudget>,
    reservation: Option<WalBatchReservation>,
    held_bytes: u64,
    capacity_error: Option<Error>,
}

impl<'a> ManifestBudgetTracker<'a> {
    fn new(wal_budget: Option<&'a SharedWalBatchBudget>, initial_bytes: u64) -> Result<Self> {
        let reservation = wal_budget
            .map(|b| b.try_reserve_bytes(initial_bytes).map_err(Error::from))
            .transpose()?;
        let held_bytes = if reservation.is_some() {
            initial_bytes
        } else {
            0
        };
        Ok(Self {
            wal_budget,
            reservation,
            held_bytes,
            capacity_error: None,
        })
    }

    fn reserve_delta<E: de::Error>(&mut self, add_bytes: u64) -> std::result::Result<(), E> {
        if add_bytes == 0 {
            return Ok(());
        }
        if let (Some(budget), Some(reservation)) = (self.wal_budget, self.reservation.as_mut()) {
            match budget.try_reserve_bytes(add_bytes) {
                Ok(extra) => {
                    reservation.absorb(extra);
                    self.held_bytes = self.held_bytes.saturating_add(add_bytes);
                }
                Err(err) => {
                    self.capacity_error = Some(Error::from(err));
                    return Err(E::custom(
                        "global read tree manifest decode exceeded WAL budget",
                    ));
                }
            }
        }
        Ok(())
    }

    fn reserve_for_vec_push<T, E: de::Error>(
        &mut self,
        vec: &mut Vec<T>,
    ) -> std::result::Result<(), E> {
        let old_cap = vec.capacity();
        if vec.len() < old_cap {
            return Ok(());
        }
        let next_cap = if old_cap == 0 {
            4usize
        } else {
            old_cap.checked_mul(2).ok_or_else(|| {
                self.capacity_error =
                    Some(Error::Capacity("manifest vector capacity overflow".into()));
                E::custom("manifest vector capacity overflow")
            })?
        };
        let delta_elems = next_cap - old_cap;
        let delta_bytes = (delta_elems as u64)
            .checked_mul(size_of::<T>() as u64)
            .ok_or_else(|| {
                self.capacity_error = Some(Error::Capacity("manifest vector byte overflow".into()));
                E::custom("manifest vector byte overflow")
            })?;
        self.reserve_delta::<E>(delta_bytes)?;
        vec.reserve_exact(delta_elems);
        let actual_cap = vec.capacity();
        if actual_cap > next_cap {
            let extra = ((actual_cap - next_cap) as u64).saturating_mul(size_of::<T>() as u64);
            self.reserve_delta::<E>(extra)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct BudgetedCopySeed<T>(PhantomData<T>);

impl<'de, T: Deserialize<'de>> DeserializeSeed<'de> for BudgetedCopySeed<T> {
    type Value = T;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        T::deserialize(deserializer)
    }
}

#[derive(Clone, Copy)]
struct BudgetedStringSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedStringSeed<'a, 'b> {
    type Value = String;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
        let len = v.len();
        self.tracker.borrow_mut().reserve_delta::<E>(len as u64)?;
        let mut s = String::with_capacity(len);
        s.push_str(v);
        if s.capacity() > len {
            self.tracker
                .borrow_mut()
                .reserve_delta::<E>((s.capacity() - len) as u64)?;
        }
        Ok(s)
    }

    fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
        self.tracker
            .borrow_mut()
            .reserve_delta::<E>(v.capacity() as u64)?;
        Ok(v)
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedStringSeed<'a, 'b> {
    type Value = String;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_string(self)
    }
}

#[derive(Clone, Copy)]
struct BudgetedOptionStringSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedOptionStringSeed<'a, 'b> {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an optional string")
    }

    fn visit_none<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        BudgetedStringSeed {
            tracker: self.tracker,
        }
        .deserialize(deserializer)
        .map(Some)
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedOptionStringSeed<'a, 'b> {
    type Value = Option<String>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_option(self)
    }
}

#[derive(Clone, Copy)]
struct BudgetedVecSeed<'a, 'b, S> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
    item_seed: S,
}

impl<'de, 'a, 'b, S> Visitor<'de> for BudgetedVecSeed<'a, 'b, S>
where
    S: DeserializeSeed<'de> + Copy,
{
    type Value = Vec<S::Value>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut vec = Vec::new();
        while let Some(elem) = seq.next_element_seed(self.item_seed)? {
            self.tracker
                .borrow_mut()
                .reserve_for_vec_push::<S::Value, A::Error>(&mut vec)?;
            vec.push(elem);
        }
        Ok(vec)
    }
}

impl<'de, 'a, 'b, S> DeserializeSeed<'de> for BudgetedVecSeed<'a, 'b, S>
where
    S: DeserializeSeed<'de> + Copy,
{
    type Value = Vec<S::Value>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_seq(self)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedIndexIdField {
    Tenant,
    Index,
}

#[derive(Clone, Copy)]
struct BudgetedIndexIdSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedIndexIdSeed<'a, 'b> {
    type Value = IndexId;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct IndexId")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut tenant = None;
        let mut index = None;
        let str_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        while let Some(key) = map.next_key()? {
            match key {
                BudgetedIndexIdField::Tenant => {
                    if tenant.is_some() {
                        return Err(de::Error::duplicate_field("tenant"));
                    }
                    tenant = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedIndexIdField::Index => {
                    if index.is_some() {
                        return Err(de::Error::duplicate_field("index"));
                    }
                    index = Some(map.next_value_seed(str_seed)?);
                }
            }
        }
        Ok(IndexId {
            tenant: tenant.ok_or_else(|| de::Error::missing_field("tenant"))?,
            index: index.ok_or_else(|| de::Error::missing_field("index"))?,
        })
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedIndexIdSeed<'a, 'b> {
    type Value = IndexId;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_struct("IndexId", &["tenant", "index"], self)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedObjectRefField {
    Key,
    Sha256,
    Bytes,
}

#[derive(Clone, Copy)]
struct BudgetedObjectRefSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedObjectRefSeed<'a, 'b> {
    type Value = ObjectRef;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct ObjectRef")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut key = None;
        let mut sha256 = None;
        let mut bytes = None;
        let str_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        while let Some(field) = map.next_key()? {
            match field {
                BudgetedObjectRefField::Key => {
                    if key.is_some() {
                        return Err(de::Error::duplicate_field("key"));
                    }
                    key = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedObjectRefField::Sha256 => {
                    if sha256.is_some() {
                        return Err(de::Error::duplicate_field("sha256"));
                    }
                    sha256 = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedObjectRefField::Bytes => {
                    if bytes.is_some() {
                        return Err(de::Error::duplicate_field("bytes"));
                    }
                    bytes = Some(map.next_value()?);
                }
            }
        }
        Ok(ObjectRef {
            key: key.ok_or_else(|| de::Error::missing_field("key"))?,
            sha256: sha256.ok_or_else(|| de::Error::missing_field("sha256"))?,
            bytes: bytes.ok_or_else(|| de::Error::missing_field("bytes"))?,
        })
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedObjectRefSeed<'a, 'b> {
    type Value = ObjectRef;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_struct("ObjectRef", &["key", "sha256", "bytes"], self)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedManifestField {
    FormatVersion,
    Tenant,
    LogicalIndex,
    ShardCount,
    ShardIds,
    L0Count,
    L0Centers,
    CoarseShardRouting,
    ShardManifestDigests,
    ShardRepCounts,
    ShardRepObjects,
    PartitionMapVersion,
    PartitionMapDigest,
    CreatedAtMs,
}

#[derive(Clone, Copy)]
struct BudgetedManifestSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedManifestSeed<'a, 'b> {
    type Value = GlobalReadTreeManifest;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct GlobalReadTreeManifest")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut format_version = None;
        let mut tenant = None;
        let mut logical_index = None;
        let mut shard_count = None;
        let mut shard_ids = None;
        let mut l0_count = None;
        let mut l0_centers = None;
        let mut coarse_shard_routing = None;
        let mut shard_manifest_digests = None;
        let mut shard_rep_counts = None;
        let mut shard_rep_objects = None;
        let mut partition_map_version = None;
        let mut partition_map_digest = None;
        let mut created_at_ms = None;

        let str_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        let index_id_vec_seed = BudgetedVecSeed {
            tracker: self.tracker,
            item_seed: BudgetedIndexIdSeed {
                tracker: self.tracker,
            },
        };
        let obj_ref_vec_seed = BudgetedVecSeed {
            tracker: self.tracker,
            item_seed: BudgetedObjectRefSeed {
                tracker: self.tracker,
            },
        };
        let routing_seed = BudgetedVecSeed {
            tracker: self.tracker,
            item_seed: BudgetedVecSeed {
                tracker: self.tracker,
                item_seed: BudgetedCopySeed::<usize>(PhantomData),
            },
        };
        let string_vec_seed = BudgetedVecSeed {
            tracker: self.tracker,
            item_seed: str_seed,
        };
        let u32_vec_seed = BudgetedVecSeed {
            tracker: self.tracker,
            item_seed: BudgetedCopySeed::<u32>(PhantomData),
        };
        let opt_str_seed = BudgetedOptionStringSeed {
            tracker: self.tracker,
        };

        while let Some(field) = map.next_key()? {
            match field {
                BudgetedManifestField::FormatVersion => {
                    if format_version.is_some() {
                        return Err(de::Error::duplicate_field("format_version"));
                    }
                    format_version = Some(map.next_value()?);
                }
                BudgetedManifestField::Tenant => {
                    if tenant.is_some() {
                        return Err(de::Error::duplicate_field("tenant"));
                    }
                    tenant = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedManifestField::LogicalIndex => {
                    if logical_index.is_some() {
                        return Err(de::Error::duplicate_field("logical_index"));
                    }
                    logical_index = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedManifestField::ShardCount => {
                    if shard_count.is_some() {
                        return Err(de::Error::duplicate_field("shard_count"));
                    }
                    shard_count = Some(map.next_value()?);
                }
                BudgetedManifestField::ShardIds => {
                    if shard_ids.is_some() {
                        return Err(de::Error::duplicate_field("shard_ids"));
                    }
                    shard_ids = Some(map.next_value_seed(index_id_vec_seed)?);
                }
                BudgetedManifestField::L0Count => {
                    if l0_count.is_some() {
                        return Err(de::Error::duplicate_field("l0_count"));
                    }
                    l0_count = Some(map.next_value()?);
                }
                BudgetedManifestField::L0Centers => {
                    if l0_centers.is_some() {
                        return Err(de::Error::duplicate_field("l0_centers"));
                    }
                    l0_centers = Some(map.next_value_seed(obj_ref_vec_seed)?);
                }
                BudgetedManifestField::CoarseShardRouting => {
                    if coarse_shard_routing.is_some() {
                        return Err(de::Error::duplicate_field("coarse_shard_routing"));
                    }
                    coarse_shard_routing = Some(map.next_value_seed(routing_seed)?);
                }
                BudgetedManifestField::ShardManifestDigests => {
                    if shard_manifest_digests.is_some() {
                        return Err(de::Error::duplicate_field("shard_manifest_digests"));
                    }
                    shard_manifest_digests = Some(map.next_value_seed(string_vec_seed)?);
                }
                BudgetedManifestField::ShardRepCounts => {
                    if shard_rep_counts.is_some() {
                        return Err(de::Error::duplicate_field("shard_rep_counts"));
                    }
                    shard_rep_counts = Some(map.next_value_seed(u32_vec_seed)?);
                }
                BudgetedManifestField::ShardRepObjects => {
                    if shard_rep_objects.is_some() {
                        return Err(de::Error::duplicate_field("shard_rep_objects"));
                    }
                    shard_rep_objects = Some(map.next_value_seed(obj_ref_vec_seed)?);
                }
                BudgetedManifestField::PartitionMapVersion => {
                    if partition_map_version.is_some() {
                        return Err(de::Error::duplicate_field("partition_map_version"));
                    }
                    partition_map_version = Some(map.next_value()?);
                }
                BudgetedManifestField::PartitionMapDigest => {
                    if partition_map_digest.is_some() {
                        return Err(de::Error::duplicate_field("partition_map_digest"));
                    }
                    partition_map_digest = Some(map.next_value_seed(opt_str_seed)?);
                }
                BudgetedManifestField::CreatedAtMs => {
                    if created_at_ms.is_some() {
                        return Err(de::Error::duplicate_field("created_at_ms"));
                    }
                    created_at_ms = Some(map.next_value()?);
                }
            }
        }
        Ok(GlobalReadTreeManifest {
            format_version: format_version
                .ok_or_else(|| de::Error::missing_field("format_version"))?,
            tenant: tenant.ok_or_else(|| de::Error::missing_field("tenant"))?,
            logical_index: logical_index
                .ok_or_else(|| de::Error::missing_field("logical_index"))?,
            shard_count: shard_count.ok_or_else(|| de::Error::missing_field("shard_count"))?,
            shard_ids: shard_ids.ok_or_else(|| de::Error::missing_field("shard_ids"))?,
            l0_count: l0_count.ok_or_else(|| de::Error::missing_field("l0_count"))?,
            l0_centers: l0_centers.ok_or_else(|| de::Error::missing_field("l0_centers"))?,
            coarse_shard_routing: coarse_shard_routing
                .ok_or_else(|| de::Error::missing_field("coarse_shard_routing"))?,
            shard_manifest_digests: shard_manifest_digests.unwrap_or_default(),
            shard_rep_counts: shard_rep_counts.unwrap_or_default(),
            shard_rep_objects: shard_rep_objects.unwrap_or_default(),
            partition_map_version: partition_map_version.unwrap_or_default(),
            partition_map_digest: partition_map_digest.unwrap_or_default(),
            created_at_ms: created_at_ms
                .ok_or_else(|| de::Error::missing_field("created_at_ms"))?,
        })
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedManifestSeed<'a, 'b> {
    type Value = GlobalReadTreeManifest;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "GlobalReadTreeManifest",
            &[
                "format_version",
                "tenant",
                "logical_index",
                "shard_count",
                "shard_ids",
                "l0_count",
                "l0_centers",
                "coarse_shard_routing",
                "shard_manifest_digests",
                "shard_rep_counts",
                "shard_rep_objects",
                "partition_map_version",
                "partition_map_digest",
                "created_at_ms",
            ],
            self,
        )
    }
}

#[derive(Clone, Copy)]
struct BudgetedWalScalarSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedWalScalarSeed<'a, 'b> {
    type Value = serde_json::Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a finite JSON scalar")
    }

    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(serde_json::Value::Null)
    }

    fn visit_none<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(serde_json::Value::Null)
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
        Ok(serde_json::Value::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
        Ok(serde_json::Value::Number(v.into()))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
        Ok(serde_json::Value::Number(v.into()))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
        serde_json::Number::from_f64(v)
            .map(serde_json::Value::Number)
            .ok_or_else(|| de::Error::custom("non-finite metadata number"))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
        BudgetedStringSeed {
            tracker: self.tracker,
        }
        .visit_str(v)
        .map(serde_json::Value::String)
    }

    fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
        BudgetedStringSeed {
            tracker: self.tracker,
        }
        .visit_string(v)
        .map(serde_json::Value::String)
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedWalScalarSeed<'a, 'b> {
    type Value = serde_json::Value;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

#[derive(Clone, Copy)]
struct BudgetedWalMetadataSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedWalMetadataSeed<'a, 'b> {
    type Value = BTreeMap<String, serde_json::Value>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a document metadata map")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut out = BTreeMap::new();
        let key_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        let val_seed = BudgetedWalScalarSeed {
            tracker: self.tracker,
        };
        while let Some((key, value)) = map.next_entry_seed(key_seed, val_seed)? {
            if !out.contains_key(&key) {
                if out.len() >= s3v_format::MAX_METADATA_FIELDS {
                    return Err(de::Error::custom("metadata exceeds 32 fields"));
                }
                self.tracker
                    .borrow_mut()
                    .reserve_delta::<A::Error>(WAL_METADATA_ENTRY_OVERHEAD_BYTES)?;
            }
            out.insert(key, value);
        }
        Ok(out)
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedWalMetadataSeed<'a, 'b> {
    type Value = BTreeMap<String, serde_json::Value>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_map(self)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedDocumentField {
    Key,
    Vector,
    Metadata,
    Text,
}

#[derive(Clone, Copy)]
struct BudgetedDocumentSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedDocumentSeed<'a, 'b> {
    type Value = crate::model::Document;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct Document")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut key = None;
        let mut vector = None;
        let mut metadata = None;
        let mut text = None;
        let str_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        let opt_str_seed = BudgetedOptionStringSeed {
            tracker: self.tracker,
        };
        let f32_vec_seed = BudgetedVecSeed {
            tracker: self.tracker,
            item_seed: BudgetedCopySeed::<f32>(PhantomData),
        };
        let meta_seed = BudgetedWalMetadataSeed {
            tracker: self.tracker,
        };
        while let Some(field) = map.next_key()? {
            match field {
                BudgetedDocumentField::Key => {
                    if key.is_some() {
                        return Err(de::Error::duplicate_field("key"));
                    }
                    key = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedDocumentField::Vector => {
                    if vector.is_some() {
                        return Err(de::Error::duplicate_field("vector"));
                    }
                    vector = Some(map.next_value_seed(f32_vec_seed)?);
                }
                BudgetedDocumentField::Metadata => {
                    if metadata.is_some() {
                        return Err(de::Error::duplicate_field("metadata"));
                    }
                    metadata = Some(map.next_value_seed(meta_seed)?);
                }
                BudgetedDocumentField::Text => {
                    if text.is_some() {
                        return Err(de::Error::duplicate_field("text"));
                    }
                    text = Some(map.next_value_seed(opt_str_seed)?);
                }
            }
        }
        Ok(crate::model::Document {
            key: key.ok_or_else(|| de::Error::missing_field("key"))?,
            vector: vector.ok_or_else(|| de::Error::missing_field("vector"))?,
            metadata: metadata.unwrap_or_default(),
            text: text.unwrap_or_default(),
        })
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedDocumentSeed<'a, 'b> {
    type Value = crate::model::Document;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_struct("Document", &["key", "vector", "metadata", "text"], self)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum BudgetedMutationOp {
    Upsert,
    Delete,
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedMutationField {
    Op,
    Document,
    Key,
}

#[derive(Clone, Copy)]
struct BudgetedMutationSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedMutationSeed<'a, 'b> {
    type Value = Mutation;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("enum Mutation")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut op = None;
        let mut document = None;
        let mut key = None;
        let doc_seed = BudgetedDocumentSeed {
            tracker: self.tracker,
        };
        let str_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        while let Some(field) = map.next_key()? {
            match field {
                BudgetedMutationField::Op => {
                    if op.is_some() {
                        return Err(de::Error::duplicate_field("op"));
                    }
                    op = Some(map.next_value::<BudgetedMutationOp>()?);
                }
                BudgetedMutationField::Document => {
                    if document.is_some() {
                        return Err(de::Error::duplicate_field("document"));
                    }
                    document = Some(map.next_value_seed(doc_seed)?);
                }
                BudgetedMutationField::Key => {
                    if key.is_some() {
                        return Err(de::Error::duplicate_field("key"));
                    }
                    key = Some(map.next_value_seed(str_seed)?);
                }
            }
        }
        match (
            op.ok_or_else(|| de::Error::missing_field("op"))?,
            document,
            key,
        ) {
            (BudgetedMutationOp::Upsert, Some(document), None) => Ok(Mutation::Upsert { document }),
            (BudgetedMutationOp::Upsert, None, _) => Err(de::Error::missing_field("document")),
            (BudgetedMutationOp::Upsert, _, Some(_)) => {
                Err(de::Error::unknown_field("key", &["document"]))
            }
            (BudgetedMutationOp::Delete, None, Some(key)) => Ok(Mutation::Delete { key }),
            (BudgetedMutationOp::Delete, _, None) => Err(de::Error::missing_field("key")),
            (BudgetedMutationOp::Delete, Some(_), _) => {
                Err(de::Error::unknown_field("document", &["key"]))
            }
        }
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedMutationSeed<'a, 'b> {
    type Value = Mutation;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_map(self)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedWalBatchField {
    FormatVersion,
    Index,
    SchemaVersion,
    RequestId,
    Mutations,
}

#[derive(Clone, Copy)]
struct BudgetedWalBatchSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedWalBatchSeed<'a, 'b> {
    type Value = crate::model::WalBatch;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct WalBatch")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut format_version = None;
        let mut index = None;
        let mut schema_version = None;
        let mut request_id = None;
        let mut mutations = None;
        let id_seed = BudgetedIndexIdSeed {
            tracker: self.tracker,
        };
        let str_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        let mutations_seed = BudgetedVecSeed {
            tracker: self.tracker,
            item_seed: BudgetedMutationSeed {
                tracker: self.tracker,
            },
        };
        while let Some(field) = map.next_key()? {
            match field {
                BudgetedWalBatchField::FormatVersion => {
                    if format_version.is_some() {
                        return Err(de::Error::duplicate_field("format_version"));
                    }
                    format_version = Some(map.next_value()?);
                }
                BudgetedWalBatchField::Index => {
                    if index.is_some() {
                        return Err(de::Error::duplicate_field("index"));
                    }
                    index = Some(map.next_value_seed(id_seed)?);
                }
                BudgetedWalBatchField::SchemaVersion => {
                    if schema_version.is_some() {
                        return Err(de::Error::duplicate_field("schema_version"));
                    }
                    schema_version = Some(map.next_value()?);
                }
                BudgetedWalBatchField::RequestId => {
                    if request_id.is_some() {
                        return Err(de::Error::duplicate_field("request_id"));
                    }
                    request_id = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedWalBatchField::Mutations => {
                    if mutations.is_some() {
                        return Err(de::Error::duplicate_field("mutations"));
                    }
                    mutations = Some(map.next_value_seed(mutations_seed)?);
                }
            }
        }
        Ok(crate::model::WalBatch {
            format_version: format_version
                .ok_or_else(|| de::Error::missing_field("format_version"))?,
            index: index.ok_or_else(|| de::Error::missing_field("index"))?,
            schema_version: schema_version
                .ok_or_else(|| de::Error::missing_field("schema_version"))?,
            request_id: request_id.ok_or_else(|| de::Error::missing_field("request_id"))?,
            mutations: mutations.ok_or_else(|| de::Error::missing_field("mutations"))?,
        })
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedWalBatchSeed<'a, 'b> {
    type Value = crate::model::WalBatch;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "WalBatch",
            &[
                "format_version",
                "index",
                "schema_version",
                "request_id",
                "mutations",
            ],
            self,
        )
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedSlotHeaderField {
    SlotFormatVersion,
    Index,
    Slot,
    Kind,
    Epoch,
    Owner,
    AttemptId,
}

#[derive(Clone, Copy)]
struct BudgetedSlotHeaderSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedSlotHeaderSeed<'a, 'b> {
    type Value = s3v_proto::SlotHeader;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct SlotHeader")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut slot_format_version = None;
        let mut index = None;
        let mut slot = None;
        let mut kind = None;
        let mut epoch = None;
        let mut owner = None;
        let mut attempt_id = None;
        let id_seed = BudgetedIndexIdSeed {
            tracker: self.tracker,
        };
        let str_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        while let Some(field) = map.next_key()? {
            match field {
                BudgetedSlotHeaderField::SlotFormatVersion => {
                    if slot_format_version.is_some() {
                        return Err(de::Error::duplicate_field("slot_format_version"));
                    }
                    slot_format_version = Some(map.next_value()?);
                }
                BudgetedSlotHeaderField::Index => {
                    if index.is_some() {
                        return Err(de::Error::duplicate_field("index"));
                    }
                    index = Some(map.next_value_seed(id_seed)?);
                }
                BudgetedSlotHeaderField::Slot => {
                    if slot.is_some() {
                        return Err(de::Error::duplicate_field("slot"));
                    }
                    slot = Some(map.next_value()?);
                }
                BudgetedSlotHeaderField::Kind => {
                    if kind.is_some() {
                        return Err(de::Error::duplicate_field("kind"));
                    }
                    kind = Some(map.next_value()?);
                }
                BudgetedSlotHeaderField::Epoch => {
                    if epoch.is_some() {
                        return Err(de::Error::duplicate_field("epoch"));
                    }
                    epoch = Some(map.next_value()?);
                }
                BudgetedSlotHeaderField::Owner => {
                    if owner.is_some() {
                        return Err(de::Error::duplicate_field("owner"));
                    }
                    owner = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedSlotHeaderField::AttemptId => {
                    if attempt_id.is_some() {
                        return Err(de::Error::duplicate_field("attempt_id"));
                    }
                    attempt_id = Some(map.next_value_seed(str_seed)?);
                }
            }
        }
        Ok(s3v_proto::SlotHeader {
            slot_format_version: slot_format_version
                .ok_or_else(|| de::Error::missing_field("slot_format_version"))?,
            index: index.ok_or_else(|| de::Error::missing_field("index"))?,
            slot: slot.ok_or_else(|| de::Error::missing_field("slot"))?,
            kind: kind.ok_or_else(|| de::Error::missing_field("kind"))?,
            epoch: epoch.ok_or_else(|| de::Error::missing_field("epoch"))?,
            owner: owner.ok_or_else(|| de::Error::missing_field("owner"))?,
            attempt_id: attempt_id.ok_or_else(|| de::Error::missing_field("attempt_id"))?,
        })
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedSlotHeaderSeed<'a, 'b> {
    type Value = s3v_proto::SlotHeader;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "SlotHeader",
            &[
                "slot_format_version",
                "index",
                "slot",
                "kind",
                "epoch",
                "owner",
                "attempt_id",
            ],
            self,
        )
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedSlotPlanField {
    Header,
    SchemaVersion,
    RequestId,
    BatchDigest,
    Token,
}

#[derive(Clone, Copy)]
struct BudgetedSlotPlanSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedSlotPlanSeed<'a, 'b> {
    type Value = s3v_proto::SlotPlan;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct SlotPlan")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut header = None;
        let mut schema_version = None;
        let mut request_id = None;
        let mut batch_digest = None;
        let mut token = None;
        let header_seed = BudgetedSlotHeaderSeed {
            tracker: self.tracker,
        };
        let str_seed = BudgetedStringSeed {
            tracker: self.tracker,
        };
        while let Some(field) = map.next_key()? {
            match field {
                BudgetedSlotPlanField::Header => {
                    if header.is_some() {
                        return Err(de::Error::duplicate_field("header"));
                    }
                    header = Some(map.next_value_seed(header_seed)?);
                }
                BudgetedSlotPlanField::SchemaVersion => {
                    if schema_version.is_some() {
                        return Err(de::Error::duplicate_field("schema_version"));
                    }
                    schema_version = Some(map.next_value()?);
                }
                BudgetedSlotPlanField::RequestId => {
                    if request_id.is_some() {
                        return Err(de::Error::duplicate_field("request_id"));
                    }
                    request_id = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedSlotPlanField::BatchDigest => {
                    if batch_digest.is_some() {
                        return Err(de::Error::duplicate_field("batch_digest"));
                    }
                    batch_digest = Some(map.next_value_seed(str_seed)?);
                }
                BudgetedSlotPlanField::Token => {
                    if token.is_some() {
                        return Err(de::Error::duplicate_field("token"));
                    }
                    token = Some(map.next_value()?);
                }
            }
        }
        Ok(s3v_proto::SlotPlan {
            header: header.ok_or_else(|| de::Error::missing_field("header"))?,
            schema_version: schema_version
                .ok_or_else(|| de::Error::missing_field("schema_version"))?,
            request_id: request_id.ok_or_else(|| de::Error::missing_field("request_id"))?,
            batch_digest: batch_digest.ok_or_else(|| de::Error::missing_field("batch_digest"))?,
            token: token.ok_or_else(|| de::Error::missing_field("token"))?,
        })
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedSlotPlanSeed<'a, 'b> {
    type Value = s3v_proto::SlotPlan;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "SlotPlan",
            &[
                "header",
                "schema_version",
                "request_id",
                "batch_digest",
                "token",
            ],
            self,
        )
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedSlotDataField {
    Plan,
    Batch,
}

#[derive(Clone, Copy)]
struct BudgetedSlotDataSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedSlotDataSeed<'a, 'b> {
    type Value = s3v_proto::SlotData;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct SlotData")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut plan = None;
        let mut batch = None;
        let plan_seed = BudgetedSlotPlanSeed {
            tracker: self.tracker,
        };
        let batch_seed = BudgetedWalBatchSeed {
            tracker: self.tracker,
        };
        while let Some(field) = map.next_key()? {
            match field {
                BudgetedSlotDataField::Plan => {
                    if plan.is_some() {
                        return Err(de::Error::duplicate_field("plan"));
                    }
                    plan = Some(map.next_value_seed(plan_seed)?);
                }
                BudgetedSlotDataField::Batch => {
                    if batch.is_some() {
                        return Err(de::Error::duplicate_field("batch"));
                    }
                    batch = Some(map.next_value_seed(batch_seed)?);
                }
            }
        }
        Ok(s3v_proto::SlotData {
            plan: plan.ok_or_else(|| de::Error::missing_field("plan"))?,
            batch: batch.ok_or_else(|| de::Error::missing_field("batch"))?,
        })
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedSlotDataSeed<'a, 'b> {
    type Value = s3v_proto::SlotData;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_struct("SlotData", &["plan", "batch"], self)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum BudgetedSlotRecordField {
    Kind,
    Record,
}

#[derive(Clone, Copy)]
struct BudgetedSlotDataRecordSeed<'a, 'b> {
    tracker: &'b RefCell<ManifestBudgetTracker<'a>>,
}

impl<'de, 'a, 'b> Visitor<'de> for BudgetedSlotDataRecordSeed<'a, 'b> {
    type Value = s3v_proto::SlotData;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct SlotRecord::Data")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut kind = None;
        let mut record = None;
        let data_seed = BudgetedSlotDataSeed {
            tracker: self.tracker,
        };
        while let Some(field) = map.next_key()? {
            match field {
                BudgetedSlotRecordField::Kind => {
                    if kind.is_some() {
                        return Err(de::Error::duplicate_field("kind"));
                    }
                    let k: s3v_proto::SlotKind = map.next_value()?;
                    if k != s3v_proto::SlotKind::Data {
                        return Err(de::Error::custom(
                            "committed WAL reference resolves to a fence",
                        ));
                    }
                    kind = Some(k);
                }
                BudgetedSlotRecordField::Record => {
                    if record.is_some() {
                        return Err(de::Error::duplicate_field("record"));
                    }
                    record = Some(map.next_value_seed(data_seed)?);
                }
            }
        }
        let _ = kind.ok_or_else(|| de::Error::missing_field("kind"))?;
        record.ok_or_else(|| de::Error::missing_field("record"))
    }
}

impl<'de, 'a, 'b> DeserializeSeed<'de> for BudgetedSlotDataRecordSeed<'a, 'b> {
    type Value = s3v_proto::SlotData;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_map(self)
    }
}

fn decode_wal_payload_budgeted(
    shard_id: &IndexId,
    schema: &IndexSchema,
    reference: &WalRef,
    payload: &[u8],
    wal_budget: &SharedWalBatchBudget,
) -> Result<(crate::model::WalBatch, WalBatchReservation)> {
    if reference.slot.is_none() {
        if payload.len() > MAX_BATCH_BYTES
            || s3v_format::layout::checksum(payload) != reference.digest
        {
            return Err(corrupt("WAL digest or length mismatch"));
        }
        let max_token = scan_max_json_token_bytes_with_limits(
            payload,
            MAX_BATCH_BYTES,
            MAX_MANIFEST_JSON_NUMBER_BYTES,
        )?;
        let initial_bytes = (size_of::<crate::model::WalBatch>() as u64)
            .saturating_add(json_token_scratch_bound(max_token));
        let tracker = RefCell::new(ManifestBudgetTracker::new(Some(wal_budget), initial_bytes)?);
        let mut de = serde_json::Deserializer::from_slice(payload);
        let batch = match (BudgetedWalBatchSeed { tracker: &tracker }).deserialize(&mut de) {
            Ok(batch) => batch,
            Err(_) => {
                if let Some(err) = tracker.borrow_mut().capacity_error.take() {
                    return Err(err);
                }
                return Err(corrupt("invalid WAL encoding"));
            }
        };
        de.end().map_err(|_| corrupt("invalid WAL encoding"))?;
        drop(de);
        if batch.index != *shard_id {
            return Err(corrupt("WAL index identity mismatch"));
        }
        s3v_query::validate_original_wal_pair(schema, reference, &batch)
            .map_err(|err| Error::Corrupt(format!("global tree WAL decode failed: {err}")))?;
        let tracker = tracker.into_inner();
        return Ok((
            batch,
            tracker
                .reservation
                .expect("wal_budget produces reservation"),
        ));
    }

    let ordinal = reference.slot.expect("checked slot ordinal");
    if payload.is_empty() {
        return Err(corrupt("empty slot payload"));
    }
    if payload.len() > MAX_BATCH_BYTES {
        return Err(Error::Capacity("slot payload exceeds 1 MiB".into()));
    }
    let expected_slot = s3v_format::layout::slot_ordinal(shard_id, &reference.object.key)
        .map_err(|err| Error::Corrupt(format!("global tree WAL decode failed: {err}")))?;
    let max_token = scan_max_json_token_bytes_with_limits(
        payload,
        MAX_BATCH_BYTES,
        MAX_MANIFEST_JSON_NUMBER_BYTES,
    )?;
    let initial_bytes = (size_of::<s3v_proto::SlotData>() as u64)
        .saturating_add(json_token_scratch_bound(max_token));
    let tracker = RefCell::new(ManifestBudgetTracker::new(Some(wal_budget), initial_bytes)?);
    let mut de = serde_json::Deserializer::from_slice(payload);
    let data = match (BudgetedSlotDataRecordSeed { tracker: &tracker }).deserialize(&mut de) {
        Ok(data) => data,
        Err(_) => {
            if let Some(err) = tracker.borrow_mut().capacity_error.take() {
                return Err(err);
            }
            return Err(corrupt("invalid slot payload encoding"));
        }
    };
    de.end()
        .map_err(|_| corrupt("invalid slot payload encoding"))?;
    drop(de);
    if data.plan.header.slot != expected_slot {
        return Err(corrupt("slot header does not match its object key"));
    }
    let validate_res = wal_budget
        .try_reserve_bytes(payload.len().max(4).next_power_of_two() as u64)
        .map_err(Error::from)?;
    let slot_record = s3v_proto::SlotRecord::Data(data);
    s3v_format::slot::validate_slot(&slot_record, shard_id, schema)
        .map_err(|err| Error::Corrupt(format!("global tree WAL decode failed: {err}")))?;
    drop(validate_res);
    let s3v_proto::SlotRecord::Data(data) = slot_record else {
        unreachable!("SlotData was just wrapped in SlotRecord::Data");
    };
    if data.plan.batch_digest != reference.digest
        || data.plan.request_id != reference.request_id
        || data.plan.header.slot != ordinal
        || data.plan.token != reference.token
        || data.batch.index != *shard_id
    {
        return Err(corrupt("slot frame does not match its committed reference"));
    }
    let tracker = tracker.into_inner();
    Ok((
        data.batch,
        tracker
            .reservation
            .expect("wal_budget produces reservation"),
    ))
}

fn decode_global_tree_manifest_budgeted(
    bytes: &[u8],
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(GlobalReadTreeManifest, Option<WalBatchReservation>)> {
    if bytes.len() > MAX_BATCH_BYTES {
        return Err(corrupt("payload exceeds 1 MiB"));
    }
    if bytes.starts_with(b"{") {
        let max_token_bytes = scan_max_json_token_bytes(bytes)?;
        let initial_bytes = (size_of::<GlobalReadTreeManifest>() as u64)
            .saturating_add(json_token_scratch_bound(max_token_bytes));
        let tracker = RefCell::new(ManifestBudgetTracker::new(wal_budget, initial_bytes)?);
        let mut de = serde_json::Deserializer::from_slice(bytes);
        let manifest = match (BudgetedManifestSeed { tracker: &tracker }).deserialize(&mut de) {
            Ok(manifest) => manifest,
            Err(_) => {
                if let Some(err) = tracker.borrow_mut().capacity_error.take() {
                    return Err(err);
                }
                return Err(corrupt("invalid global read tree manifest JSON encoding"));
            }
        };
        de.end()
            .map_err(|_| corrupt("invalid global read tree manifest JSON encoding"))?;
        drop(de);
        let mut tracker = tracker.into_inner();
        if let (Some(b), Some(reservation)) = (wal_budget, tracker.reservation.as_mut()) {
            adjust_reservation(
                b,
                reservation,
                &mut tracker.held_bytes,
                global_tree_manifest_retained_bytes(&manifest),
            )?;
        }
        return Ok((manifest, tracker.reservation));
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
        let initial_bytes = (size_of::<GlobalReadTreeManifest>() as u64)
            .saturating_add(ZSTD_MANIFEST_DECOMPRESS_WORKSPACE_BYTES)
            .saturating_add(MANIFEST_DECODE_READ_BUFFER_BYTES as u64)
            .saturating_add(MANIFEST_JSON_STREAM_SCRATCH_BYTES);
        let tracker = RefCell::new(ManifestBudgetTracker::new(wal_budget, initial_bytes)?);
        let compressed = &bytes[GLOBAL_TREE_MANIFEST_ZSTD_HEADER_BYTES..];
        let mut decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(compressed))
            .map_err(|_| corrupt("invalid global read tree manifest zstd stream"))?;
        decoder
            .window_log_max(GLOBAL_TREE_MANIFEST_ZSTD_WINDOW_LOG)
            .map_err(|_| corrupt("global read tree manifest decoder window init failed"))?;
        let decoder = decoder.single_frame();
        let mut buf_reader = BufReader::with_capacity(
            MANIFEST_DECODE_READ_BUFFER_BYTES,
            ManifestFrameReader::new(decoder, uncompressed_len),
        );
        let mut de = serde_json::Deserializer::from_reader(&mut buf_reader);
        let manifest = match (BudgetedManifestSeed { tracker: &tracker }).deserialize(&mut de) {
            Ok(manifest) => manifest,
            Err(_) => {
                if let Some(err) = tracker.borrow_mut().capacity_error.take() {
                    return Err(err);
                }
                return Err(corrupt("invalid global read tree manifest JSON encoding"));
            }
        };
        de.end()
            .map_err(|_| corrupt("trailing bytes inside global read tree manifest JSON stream"))?;
        drop(de);
        let mut tail = [0u8; 256];
        loop {
            let n = buf_reader
                .read(&mut tail)
                .map_err(|_| corrupt("corrupt global read tree manifest zstd payload"))?;
            if n == 0 {
                break;
            }
            if !tail[..n].iter().all(u8::is_ascii_whitespace) {
                return Err(corrupt(
                    "trailing bytes inside global read tree manifest zstd payload",
                ));
            }
        }
        let frame_reader = buf_reader.into_inner();
        if frame_reader.read_bytes != uncompressed_len {
            return Err(corrupt(
                "global read tree manifest decompressed length mismatch",
            ));
        }
        let mut raw = frame_reader.inner.finish();
        let mut trailing = [0u8; 1];
        if raw
            .read(&mut trailing)
            .map_err(|_| corrupt("invalid trailing global read tree manifest zstd bytes"))?
            != 0
        {
            return Err(corrupt(
                "trailing bytes after global read tree manifest zstd frame",
            ));
        }
        let mut tracker = tracker.into_inner();
        if let (Some(b), Some(reservation)) = (wal_budget, tracker.reservation.as_mut()) {
            adjust_reservation(
                b,
                reservation,
                &mut tracker.held_bytes,
                global_tree_manifest_retained_bytes(&manifest),
            )?;
        }
        return Ok((manifest, tracker.reservation));
    }
    Err(corrupt("invalid global read tree manifest framing"))
}

fn decode_global_tree_manifest(bytes: &[u8]) -> Result<GlobalReadTreeManifest> {
    decode_global_tree_manifest_budgeted(bytes, None).map(|(manifest, _)| manifest)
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_map_version: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_map_digest: Option<String>,
    pub created_at_ms: u64,
}

/// Deterministic content digest over the partition map's routing generation and ownership table.
pub fn virtual_partition_map_digest(map: &s3v_format::VirtualPartitionMap) -> String {
    let encoded = serde_json::to_vec(&(
        map.map_version(),
        map.shard_count(),
        map.pin_shard_count(),
        map.routing(),
        map.owners(),
    ))
    .expect("VirtualPartitionMap fields serialize cleanly");
    crate::engine::hex_digest(&encoded)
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
    .buffered(GLOBAL_TREE_WAL_FETCH_WINDOW)
    .try_collect()
    .await
}

async fn upload_center_chunks(
    blobs: &dyn BlobStore,
    key_prefix: &str,
    centers: &[Vec<f64>],
    dimension: usize,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<Vec<ObjectRef>> {
    let estimated_bytes = centers
        .len()
        .checked_mul(dimension)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| Error::Capacity("global read tree center byte overflow".into()))?;
    let _raw_res = wal_budget
        .map(|b| {
            b.try_reserve_bytes(estimated_bytes as u64)
                .map_err(Error::from)
        })
        .transpose()?;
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
    payload_res: Option<WalBatchReservation>,
) -> Result<ObjectRef> {
    let _payload_res = payload_res;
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
    wal_budget: Option<&SharedWalBatchBudget>,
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

    let mut sim_remaining = max_total_vecs;
    let mut total_selected_vecs = 0usize;
    for reps in shard_reps {
        let cap = per_shard_cache_cap.min(sim_remaining);
        let take = reps.len().min(cap);
        sim_remaining = sim_remaining.saturating_sub(take);
        total_selected_vecs = total_selected_vecs.saturating_add(take);
    }
    let mut remaining_upload_bytes = total_selected_vecs
        .checked_mul(vec_bytes)
        .ok_or_else(|| Error::Capacity("global read tree rep upload byte overflow".into()))?;

    let mut remaining = max_total_vecs;
    let mut counts = Vec::with_capacity(shard_reps.len());
    let mut chunk_buf: Vec<u8> = Vec::new();
    let mut active_buf_res: Option<WalBatchReservation> = None;
    let mut next_ordinal = 0usize;
    let mut uploaded_refs = Vec::new();
    let mut in_flight = FuturesOrdered::new();

    for reps in shard_reps {
        let cap = per_shard_cache_cap.min(remaining);
        let selected_indices = select_evenly_spaced_indices(reps.len(), cap);
        remaining = remaining.saturating_sub(selected_indices.len());
        counts.push(
            u32::try_from(selected_indices.len())
                .map_err(|_| Error::Capacity("shard rep count overflow".into()))?,
        );
        for vec_idx in selected_indices {
            let vec = &reps[vec_idx];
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
                        if in_flight.len() >= GLOBAL_TREE_WAL_FETCH_WINDOW
                            && let Some(res) = in_flight.next().await
                        {
                            uploaded_refs.push(res?);
                        }
                        let chunk_cap = chunk_bytes.min(remaining_upload_bytes);
                        active_buf_res = wal_budget
                            .map(|b| b.try_reserve_bytes(chunk_cap as u64).map_err(Error::from))
                            .transpose()?;
                        remaining_upload_bytes = remaining_upload_bytes.saturating_sub(chunk_cap);
                        chunk_buf.reserve(chunk_cap);
                    }
                    let take = (chunk_bytes - chunk_buf.len()).min(le_bytes.len() - offset);
                    chunk_buf.extend_from_slice(&le_bytes[offset..offset + take]);
                    offset += take;
                    if chunk_buf.len() == chunk_bytes {
                        let payload = Bytes::from(std::mem::take(&mut chunk_buf));
                        let payload_res = active_buf_res.take();
                        let ordinal = next_ordinal;
                        next_ordinal += 1;
                        in_flight.push_back(upload_shard_rep_chunk(
                            blobs,
                            key_prefix,
                            ordinal,
                            payload,
                            payload_res,
                        ));
                    }
                }
            }
        }
    }

    if !chunk_buf.is_empty() {
        if in_flight.len() >= GLOBAL_TREE_WAL_FETCH_WINDOW
            && let Some(res) = in_flight.next().await
        {
            uploaded_refs.push(res?);
        }
        let payload = Bytes::from(chunk_buf);
        let payload_res = active_buf_res.take();
        in_flight.push_back(upload_shard_rep_chunk(
            blobs,
            key_prefix,
            next_ordinal,
            payload,
            payload_res,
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
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(Vec<u32>, Vec<ObjectRef>)> {
    upload_shard_reps_f32_streamed_with_chunk_bytes(
        blobs,
        key_prefix,
        shard_reps,
        dimension,
        MAX_BATCH_BYTES,
        wal_budget,
    )
    .await
}

#[cfg(test)]
async fn fetch_and_decode_cached_shard_reps_with_chunk_bytes(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
    chunk_bytes: usize,
) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
    let (decoded, _) = fetch_and_decode_cached_shard_reps_budgeted_with_chunk_bytes(
        blobs,
        manifest,
        dimension,
        chunk_bytes,
        None,
    )
    .await?;
    Ok(decoded)
}

async fn fetch_and_decode_cached_shard_reps_budgeted_with_chunk_bytes(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
    chunk_bytes: usize,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(Vec<(String, Vec<Vec<f32>>)>, Option<WalBatchReservation>)> {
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
        let empty_res = wal_budget
            .map(|b| b.try_reserve_bytes(0).map_err(Error::from))
            .transpose()?;
        return Ok((
            vec![(String::new(), Vec::new()); manifest.shard_count],
            empty_res,
        ));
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

    let decoded_res = wal_budget
        .map(|b| {
            let per_vec_bytes = (dimension as u64)
                .saturating_mul(size_of::<f32>() as u64)
                .saturating_add(24);
            let total_decoded_bytes = (total_vecs as u64).saturating_mul(per_vec_bytes);
            b.try_reserve_bytes(total_decoded_bytes)
                .map_err(Error::from)
        })
        .transpose()?;

    let mut decoder = ShardRepChunkDecoder::new(manifest, dimension);
    for (window_idx, chunk_refs) in manifest
        .shard_rep_objects
        .chunks(GLOBAL_TREE_WAL_FETCH_WINDOW)
        .enumerate()
    {
        let window_declared_bytes: u64 = chunk_refs
            .iter()
            .fold(0_u64, |acc, r| acc.saturating_add(r.bytes));
        let mut _window_res = wal_budget
            .map(|b| {
                b.try_reserve_bytes(window_declared_bytes)
                    .map_err(Error::from)
            })
            .transpose()?;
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
            let chunk_idx = window_idx * GLOBAL_TREE_WAL_FETCH_WINDOW + local_idx;
            let payload = maybe_payload.ok_or_else(|| corrupt("missing global shard rep chunk"))?;
            let chunk_start = chunk_idx * chunk_bytes;
            let expected_len = (expected_bytes - chunk_start).min(chunk_bytes);
            if payload.len() != expected_len {
                return Err(corrupt("global read tree shard rep chunk length mismatch"));
            }
            if let Some(budget) = wal_budget
                && let Some(window_res) = _window_res.as_mut()
            {
                let declared = chunk_refs[local_idx].bytes;
                let actual = payload.len() as u64;
                if actual > declared {
                    let extra = budget
                        .try_reserve_bytes(actual - declared)
                        .map_err(Error::from)?;
                    window_res.absorb(extra);
                }
            }
            decoder.push_chunk(&payload)?;
        }
    }
    Ok((decoder.finish()?, decoded_res))
}

#[cfg(test)]
async fn fetch_and_decode_cached_shard_reps(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
    fetch_and_decode_cached_shard_reps_with_chunk_bytes(blobs, manifest, dimension, MAX_BATCH_BYTES)
        .await
}

async fn fetch_and_decode_cached_shard_reps_budgeted(
    blobs: &dyn BlobStore,
    manifest: &GlobalReadTreeManifest,
    dimension: usize,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(Vec<(String, Vec<Vec<f32>>)>, WalBatchReservation)> {
    let (decoded, maybe_res) = fetch_and_decode_cached_shard_reps_budgeted_with_chunk_bytes(
        blobs,
        manifest,
        dimension,
        MAX_BATCH_BYTES,
        Some(wal_budget),
    )
    .await?;
    Ok((
        decoded,
        maybe_res.expect("budgeted cached shard reps must return reservation"),
    ))
}

struct PriorTreeState {
    head: Option<GlobalReadTreeHead>,
    manifest: Option<GlobalReadTreeManifest>,
    manifest_res: Option<WalBatchReservation>,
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
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<
    Option<(
        GlobalReadTreeHead,
        GlobalReadTreeManifest,
        Option<WalBatchReservation>,
    )>,
> {
    let Ok(head) = decode::<GlobalReadTreeHead>(head_bytes) else {
        return Ok(None);
    };
    if head.shard_count != shard_ids.len() || head.manifest.bytes > MAX_BATCH_BYTES as u64 {
        return Ok(None);
    }
    let expected_manifest_key = format!("{base_prefix}/{}/manifest", head.tree_uuid);
    if checked_reference(&head.manifest, &expected_manifest_key).is_err() {
        return Ok(None);
    }
    let payload_res = wal_budget
        .map(|b| {
            b.try_reserve_bytes(head.manifest.bytes)
                .map_err(Error::from)
        })
        .transpose()?;
    let manifest_payload = match blobs.get(&head.manifest).await {
        Ok(payload) => payload,
        Err(err @ Error::Capacity(_)) => return Err(err),
        Err(_) => return Ok(None),
    };
    let (manifest, manifest_res) =
        match decode_global_tree_manifest_budgeted(&manifest_payload, wal_budget) {
            Ok(decoded) => decoded,
            Err(err @ Error::Capacity(_)) => return Err(err),
            Err(_) => return Ok(None),
        };
    drop(manifest_payload);
    drop(payload_res);
    if manifest.shard_ids != shard_ids
        || manifest.shard_manifest_digests.len() != shard_ids.len()
        || manifest.shard_rep_counts.len() != shard_ids.len()
        || manifest.shard_rep_objects.is_empty()
        || validate_tree_manifest(&manifest, tenant, logical_index, &head.tree_uuid).is_err()
    {
        return Ok(None);
    }
    Ok(Some((head, manifest, manifest_res)))
}

async fn load_prior_tree_manifest(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    shard_ids: &[IndexId],
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<PriorTreeState> {
    let base_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}");
    let head_key = format!("{base_prefix}/head");
    let Some((head_bytes, head_etag)) = blobs.read_global_tree_head(&head_key).await? else {
        return Ok(PriorTreeState {
            head: None,
            manifest: None,
            manifest_res: None,
            head_etag: None,
            head_present: false,
        });
    };
    let (head, manifest, manifest_res) = match try_load_prior_manifest_body(
        blobs,
        &base_prefix,
        tenant,
        logical_index,
        shard_ids,
        &head_bytes,
        wal_budget,
    )
    .await?
    {
        Some((head, manifest, manifest_res)) => (Some(head), Some(manifest), manifest_res),
        None => (None, None, None),
    };
    Ok(PriorTreeState {
        head,
        manifest,
        manifest_res,
        head_etag,
        head_present: true,
    })
}

async fn fetch_and_decode_global_centers(
    blobs: &dyn BlobStore,
    refs: &[ObjectRef],
    count: usize,
) -> Result<Vec<Vec<f64>>> {
    let (centers, _) = fetch_and_decode_global_centers_budgeted(blobs, refs, count, None).await?;
    Ok(centers)
}

async fn fetch_and_decode_global_centers_budgeted(
    blobs: &dyn BlobStore,
    refs: &[ObjectRef],
    count: usize,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<(Vec<Vec<f64>>, Option<WalBatchReservation>)> {
    if refs.is_empty() || refs.len() > MAX_HIERARCHICAL_L0_CENTER_OBJECTS || count == 0 {
        return Err(corrupt("global read tree center object bounds invalid"));
    }
    let declared_bytes: u64 = refs
        .iter()
        .fold(0_u64, |acc, r| acc.saturating_add(r.bytes));
    let _fetch_res = wal_budget
        .map(|b| b.try_reserve_bytes(declared_bytes).map_err(Error::from))
        .transpose()?;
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

    let retained_res = wal_budget
        .map(|b| {
            let per_center = (dimension as u64)
                .saturating_mul(size_of::<f64>() as u64)
                .saturating_add(24);
            b.try_reserve_bytes((count as u64).saturating_mul(per_center))
                .map_err(Error::from)
        })
        .transpose()?;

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
    Ok((centers, retained_res))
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

fn take_evenly_spaced(mut items: Vec<Vec<f32>>, limit: usize) -> Vec<Vec<f32>> {
    let indices = select_evenly_spaced_indices(items.len(), limit);
    let mut out = Vec::with_capacity(indices.len());
    for idx in indices {
        out.push(std::mem::take(&mut items[idx]));
    }
    out
}

#[derive(Clone, Copy)]
struct GroupShardDist {
    dist: f64,
    shard_idx: u32,
    group: u16,
}

#[allow(clippy::ptr_arg)]
fn coarse_routing_retained_bytes(routing: &Vec<Vec<usize>>) -> u64 {
    let inner: usize = routing.iter().map(Vec::capacity).sum();
    (routing
        .capacity()
        .saturating_mul(size_of::<Vec<usize>>())
        .saturating_add(inner.saturating_mul(size_of::<usize>()))) as u64
}

fn ranking_scratch_bytes(g_count: usize, eff_multi: usize, dimension: usize) -> u64 {
    if g_count == 0 || eff_multi == 0 {
        return 0;
    }
    (g_count as u64)
        .saturating_mul(size_of::<(usize, f64)>() as u64)
        .saturating_add((dimension as u64).saturating_mul(size_of::<f64>() as u64))
}

fn coarse_routing_workspace_bytes(
    max_assoc: usize,
    g_count: usize,
    eff_multi: usize,
    workers: usize,
    dimension: usize,
) -> u64 {
    let worker_scratch = (workers as u64).saturating_mul(
        (g_count as u64)
            .saturating_mul((size_of::<f64>() + size_of::<usize>() + size_of::<bool>()) as u64)
            .saturating_add(ranking_scratch_bytes(g_count, eff_multi, dimension)),
    );
    let pair_lists = (max_assoc as u64)
        .saturating_mul(2)
        .saturating_mul(size_of::<GroupShardDist>() as u64);
    let output_lists = (g_count as u64)
        .saturating_mul(size_of::<Vec<usize>>() as u64)
        .saturating_add((max_assoc as u64).saturating_mul(size_of::<usize>() as u64));
    worker_scratch
        .saturating_add(pair_lists)
        .saturating_add(output_lists)
}

#[allow(clippy::ptr_arg)]
fn delta_routing_workspace_bytes(
    prior_routing: &Vec<Vec<usize>>,
    per_shard_reps: &[Vec<Vec<f32>>],
    changed_indices: &[usize],
    g_count: usize,
    eff_multi: usize,
    dimension: usize,
    include_prior_clone: bool,
) -> u64 {
    let shard_count = per_shard_reps.len();
    let total_assoc: usize = per_shard_reps
        .iter()
        .map(|reps| reps.len().saturating_mul(eff_multi).min(g_count))
        .sum();
    let delta_assoc: usize = changed_indices
        .iter()
        .filter_map(|&idx| per_shard_reps.get(idx))
        .map(|reps| reps.len().saturating_mul(eff_multi).min(g_count))
        .sum();
    let unchanged_assoc = total_assoc.saturating_sub(delta_assoc);

    let prior_bytes = coarse_routing_retained_bytes(prior_routing);
    let prior_clone_bytes = if include_prior_clone { prior_bytes } else { 0 };
    let unchanged_cache_bytes = (shard_count as u64)
        .saturating_mul(size_of::<Option<Vec<(u16, f64)>>>() as u64)
        .saturating_add((unchanged_assoc as u64).saturating_mul(size_of::<(u16, f64)>() as u64));
    let delta_triples_bytes =
        (delta_assoc as u64).saturating_mul(size_of::<GroupShardDist>() as u64);
    let output_bytes =
        prior_bytes.saturating_add((delta_assoc as u64).saturating_mul(size_of::<usize>() as u64));
    let scratch_bytes = (shard_count as u64)
        .saturating_mul((size_of::<bool>() + size_of::<(usize, f64)>()) as u64)
        .saturating_add(
            (g_count as u64)
                .saturating_mul((size_of::<f64>() + size_of::<usize>() + size_of::<bool>()) as u64),
        )
        .saturating_add(ranking_scratch_bytes(g_count, eff_multi, dimension));

    prior_clone_bytes
        .saturating_add(unchanged_cache_bytes)
        .saturating_add(delta_triples_bytes)
        .saturating_add(output_bytes)
        .saturating_add(scratch_bytes)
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
    #[cfg(test)]
    blocking_worker_test_hooks::record_training_sample_call();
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

#[allow(clippy::ptr_arg)]
fn sampled_vector_bytes(vector: &Vec<f32>) -> u64 {
    (vector.capacity() as u64)
        .saturating_mul(size_of::<f32>() as u64)
        .saturating_add(size_of::<Vec<f32>>() as u64)
}

#[allow(clippy::ptr_arg)]
fn vecs_retained_bytes(vecs: &Vec<Vec<f32>>) -> u64 {
    let outer_slack = vecs
        .capacity()
        .saturating_sub(vecs.len())
        .saturating_mul(size_of::<Vec<f32>>()) as u64;
    vecs.iter().fold(outer_slack, |acc, v| {
        acc.saturating_add(sampled_vector_bytes(v))
    })
}

#[cfg(test)]
mod blocking_worker_test_hooks {
    use std::sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum BlockingPhase {
        DeltaRouting,
        CentroidTraining,
        CoarseRouting,
    }

    struct ActiveGate {
        logical_index: String,
        phase: BlockingPhase,
        entered: Option<std::sync::mpsc::Sender<()>>,
        release: Option<std::sync::mpsc::Receiver<()>>,
        exited: std::sync::mpsc::Sender<()>,
    }

    pub(super) struct ExitGuard(Option<std::sync::mpsc::Sender<()>>);

    impl Drop for ExitGuard {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    tokio::task_local! {
        pub(super) static TASK_TRAIN_CALLS: Arc<AtomicUsize>;
    }
    static ACTIVE_GATE: OnceLock<Mutex<Vec<ActiveGate>>> = OnceLock::new();

    pub(super) fn record_training_sample_call() {
        let _ = TASK_TRAIN_CALLS.try_with(|c| {
            c.fetch_add(1, Ordering::SeqCst);
        });
    }

    pub(super) fn arm_gate(
        logical_index: &str,
        phase: BlockingPhase,
    ) -> (
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
        std::sync::mpsc::Receiver<()>,
    ) {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (exited_tx, exited_rx) = std::sync::mpsc::channel();
        let mut gates = ACTIVE_GATE
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap();
        gates.retain(|g| !(g.logical_index == logical_index && g.phase == phase));
        gates.push(ActiveGate {
            logical_index: logical_index.to_owned(),
            phase,
            entered: Some(entered_tx),
            release: Some(release_rx),
            exited: exited_tx,
        });
        (entered_rx, release_tx, exited_rx)
    }

    pub(super) fn disarm_gate(logical_index: &str, phase: BlockingPhase) {
        let mut gates = ACTIVE_GATE
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap();
        gates.retain(|g| !(g.logical_index == logical_index && g.phase == phase));
    }

    pub(super) fn enter(logical_index: &str, phase: BlockingPhase) -> ExitGuard {
        let gate = {
            let mut gates = ACTIVE_GATE
                .get_or_init(|| Mutex::new(Vec::new()))
                .lock()
                .unwrap();
            gates
                .iter()
                .position(|g| g.logical_index == logical_index && g.phase == phase)
                .map(|idx| gates.swap_remove(idx))
        };
        if let Some(mut g) = gate {
            if let Some(entered) = g.entered.take() {
                let _ = entered.send(());
            }
            if let Some(release) = g.release.take() {
                let _ = release.recv();
            }
            ExitGuard(Some(g.exited))
        } else {
            ExitGuard(None)
        }
    }
}

async fn load_checkpoint_centers_budgeted(
    blobs: &dyn BlobStore,
    checkpoint: &mut Checkpoint,
    wal_budget: &SharedWalBatchBudget,
) -> Result<Option<(Vec<Vec<f32>>, WalBatchReservation)>> {
    let dim = u64::try_from(checkpoint.schema.dimension).unwrap_or(0);
    let f64_vec_bytes = dim
        .saturating_mul(size_of::<f64>() as u64)
        .saturating_add(24);
    let f32_vec_bytes = dim
        .saturating_mul(size_of::<f32>() as u64)
        .saturating_add(24);
    let mut load_bytes = 0_u64;
    if let Some(scaled) = &checkpoint.scaled_flat {
        for r in &scaled.centers {
            load_bytes = load_bytes.saturating_add(r.bytes);
        }
        let centroid_count = checkpoint.centroids.as_ref().map_or(0, Vec::len) as u64;
        load_bytes = load_bytes.saturating_add(centroid_count.saturating_mul(f64_vec_bytes));
    }
    if let Some(hier) = &checkpoint.hierarchical_ivf
        && checkpoint.l0_centers_cache.is_none()
    {
        for r in &hier.l0_centers {
            load_bytes = load_bytes.saturating_add(r.bytes);
        }
        load_bytes =
            load_bytes.saturating_add((hier.l0_count as u64).saturating_mul(f64_vec_bytes));
    }
    let load_res = wal_budget
        .try_reserve_bytes(load_bytes)
        .map_err(Error::from)?;
    checkpoint.load_scaled_centers(blobs).await?;
    let res_and_vecs = if let Some(l0_centers) = &checkpoint.l0_centers_cache
        && !l0_centers.is_empty()
    {
        let indices = select_evenly_spaced_indices(l0_centers.len(), MAX_SAMPLES_PER_SHARD);
        let mut res = wal_budget
            .try_reserve_bytes((indices.len() as u64).saturating_mul(f32_vec_bytes))
            .map_err(Error::from)?;
        let mut held = res.bytes();
        let vecs: Vec<Vec<f32>> = indices
            .into_iter()
            .map(|idx| l0_centers[idx].iter().map(|&c| c as f32).collect())
            .collect();
        adjust_reservation(wal_budget, &mut res, &mut held, vecs_retained_bytes(&vecs))?;
        Some((vecs, res))
    } else if let Some(clusters) = &checkpoint.centroids
        && !clusters.is_empty()
    {
        let indices = select_evenly_spaced_indices(clusters.len(), MAX_SAMPLES_PER_SHARD);
        let mut res = wal_budget
            .try_reserve_bytes((indices.len() as u64).saturating_mul(f32_vec_bytes))
            .map_err(Error::from)?;
        let mut held = res.bytes();
        let vecs: Vec<Vec<f32>> = indices
            .into_iter()
            .map(|idx| clusters[idx].center.iter().map(|&c| c as f32).collect())
            .collect();
        adjust_reservation(wal_budget, &mut res, &mut held, vecs_retained_bytes(&vecs))?;
        Some((vecs, res))
    } else {
        None
    };
    checkpoint.l0_centers_cache = None;
    checkpoint.centroids = None;
    drop(load_res);
    Ok(res_and_vecs)
}

#[allow(clippy::too_many_arguments)]
async fn sample_checkpoint_record_pages(
    blobs: &dyn BlobStore,
    shard_id: &IndexId,
    shard_idx: usize,
    schema: &IndexSchema,
    indexed_through: u64,
    checkpoint: &Checkpoint,
    wal_upserts: &BTreeMap<String, Vec<f32>>,
    wal_deletes: &BTreeSet<String>,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(Vec<Vec<f32>>, WalBatchReservation)> {
    let mut ckpt_vecs = Vec::new();
    let mut ckpt_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut ckpt_bytes = 0_u64;
    let page_count = checkpoint.records_pages.len();
    for ordinal in select_record_page_ordinals(page_count, MAX_SAMPLES_PER_SHARD) {
        let (records, _, page_decode_res) = read_record_page_with_wal_budget(
            blobs,
            shard_id,
            schema,
            indexed_through,
            checkpoint,
            ordinal,
            wal_budget,
        )
        .await?;
        let mut page_vecs = Vec::new();
        for (key, record) in records {
            if !wal_deletes.contains(&key)
                && !wal_upserts.contains_key(&key)
                && partition_map.is_none_or(|map| map.shard_for_key(&key) == shard_idx)
            {
                page_vecs.push(record.document.vector);
            }
        }
        let sampled = take_evenly_spaced(page_vecs, MAX_SAMPLES_PER_SHARD);
        let added_bytes = vecs_retained_bytes(&sampled);
        let next_bytes = ckpt_bytes.saturating_add(added_bytes);
        adjust_reservation(wal_budget, &mut ckpt_res, &mut ckpt_bytes, next_bytes)?;
        ckpt_vecs.extend(sampled);
        if ckpt_vecs.len() > MAX_SAMPLES_PER_SHARD * 2 {
            ckpt_vecs = take_evenly_spaced(ckpt_vecs, MAX_SAMPLES_PER_SHARD);
        }
        adjust_reservation(
            wal_budget,
            &mut ckpt_res,
            &mut ckpt_bytes,
            vecs_retained_bytes(&ckpt_vecs),
        )?;
        drop(page_decode_res);
    }
    Ok((ckpt_vecs, ckpt_res))
}

#[allow(clippy::too_many_arguments)]
async fn replay_wal_sampling_overlay(
    blobs: &dyn BlobStore,
    shard_id: &IndexId,
    shard_idx: usize,
    schema: &IndexSchema,
    entries: &[&WalRef],
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    track_deletes: bool,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(
    BTreeMap<String, Vec<f32>>,
    BTreeSet<String>,
    WalBatchReservation,
)> {
    let mut wal_upserts: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut wal_deletes: BTreeSet<String> = BTreeSet::new();
    let mut overlay_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut overlay_bytes = 0_u64;
    if entries.is_empty() {
        return Ok((wal_upserts, wal_deletes, overlay_res));
    }

    let max_window_bytes =
        ((wal_budget.capacity_bytes() as u64) / 4).clamp(1, MAX_BATCH_BYTES as u64);
    let mut cursor = 0usize;
    while cursor < entries.len() {
        let mut window_end = cursor + 1;
        let mut window_declared_bytes = entries[cursor].object.bytes;
        while window_end < entries.len() && (window_end - cursor) < GLOBAL_TREE_WAL_FETCH_WINDOW {
            let next_bytes = entries[window_end].object.bytes;
            if window_declared_bytes.saturating_add(next_bytes) > max_window_bytes {
                break;
            }
            window_declared_bytes = window_declared_bytes.saturating_add(next_bytes);
            window_end += 1;
        }
        let window_entries = &entries[cursor..window_end];
        let mut window_res = wal_budget
            .try_reserve_bytes(window_declared_bytes)
            .map_err(Error::from)?;
        let tasks: Vec<(usize, usize, &ObjectRef)> = window_entries
            .iter()
            .enumerate()
            .map(|(idx, entry)| (idx, 0, &entry.object))
            .collect();
        let mut payloads: Vec<Option<Bytes>> = vec![None; window_entries.len()];
        for (idx, _, payload) in fetch_refs_bounded(blobs, tasks).await? {
            payloads[idx] = Some(payload);
        }
        for (entry, maybe_payload) in window_entries.iter().zip(payloads) {
            let payload =
                maybe_payload.ok_or_else(|| corrupt("missing WAL payload for global tree"))?;
            let actual_len = payload.len() as u64;
            if actual_len > entry.object.bytes {
                let extra = wal_budget
                    .try_reserve_bytes(actual_len - entry.object.bytes)
                    .map_err(Error::from)?;
                window_res.absorb(extra);
            }
            let (batch, decode_res) =
                decode_wal_payload_budgeted(shard_id, schema, entry, &payload, wal_budget)?;
            drop(payload);
            for mutation in batch.mutations {
                match mutation {
                    Mutation::Upsert { document } => {
                        let owned = partition_map
                            .is_none_or(|map| map.shard_for_key(&document.key) == shard_idx);
                        let mut next_bytes = overlay_bytes;
                        if let Some((prev_key, prev_vec)) = wal_upserts.get_key_value(&document.key)
                        {
                            next_bytes = next_bytes
                                .saturating_sub(wal_upsert_entry_bytes(prev_key, prev_vec));
                        }
                        if let Some(prev_del) = wal_deletes.get(&document.key) {
                            next_bytes =
                                next_bytes.saturating_sub(wal_delete_entry_bytes(prev_del));
                        }
                        if owned {
                            next_bytes = next_bytes.saturating_add(wal_upsert_entry_bytes(
                                &document.key,
                                &document.vector,
                            ));
                            adjust_reservation(
                                wal_budget,
                                &mut overlay_res,
                                &mut overlay_bytes,
                                next_bytes,
                            )?;
                            wal_deletes.remove(&document.key);
                            wal_upserts.insert(document.key, document.vector);
                        } else {
                            if track_deletes {
                                next_bytes = next_bytes
                                    .saturating_add(wal_delete_entry_bytes(&document.key));
                            }
                            adjust_reservation(
                                wal_budget,
                                &mut overlay_res,
                                &mut overlay_bytes,
                                next_bytes,
                            )?;
                            wal_upserts.remove(&document.key);
                            if track_deletes {
                                wal_deletes.insert(document.key);
                            }
                        }
                    }
                    Mutation::Delete { key } => {
                        let mut next_bytes = overlay_bytes;
                        if let Some((prev_key, prev_vec)) = wal_upserts.get_key_value(&key) {
                            next_bytes = next_bytes
                                .saturating_sub(wal_upsert_entry_bytes(prev_key, prev_vec));
                        }
                        if let Some(prev_del) = wal_deletes.get(&key) {
                            next_bytes =
                                next_bytes.saturating_sub(wal_delete_entry_bytes(prev_del));
                        }
                        if track_deletes {
                            next_bytes = next_bytes.saturating_add(wal_delete_entry_bytes(&key));
                        }
                        adjust_reservation(
                            wal_budget,
                            &mut overlay_res,
                            &mut overlay_bytes,
                            next_bytes,
                        )?;
                        wal_upserts.remove(&key);
                        if track_deletes {
                            wal_deletes.insert(key);
                        }
                    }
                }
            }
            drop(decode_res);
        }
        drop(window_res);
        cursor = window_end;
    }
    Ok((wal_upserts, wal_deletes, overlay_res))
}

async fn sample_shard_representatives_from_snapshot(
    blobs: &dyn BlobStore,
    shard_id: &IndexId,
    shard_idx: usize,
    schema: &IndexSchema,
    snapshot: &Snapshot,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: &SharedWalBatchBudget,
) -> Result<(Vec<Vec<f32>>, WalBatchReservation)> {
    let unindexed_wal = snapshot_has_unindexed_wal(snapshot);
    let rebalanced_map = partition_map.is_some_and(|map| map.map_version() > 1);
    if !unindexed_wal && !rebalanced_map {
        if let Some(manifest_ref) = &snapshot.manifest {
            let (mut checkpoint, checkpoint_res) = read_manifest_budgeted(
                blobs,
                shard_id,
                schema,
                manifest_ref.indexed_through,
                &manifest_ref.object,
                true,
                wal_budget,
            )
            .await?;
            if let Some((centers, centers_res)) =
                load_checkpoint_centers_budgeted(blobs, &mut checkpoint, wal_budget).await?
            {
                drop(checkpoint);
                drop(checkpoint_res);
                return Ok((centers, centers_res));
            }
            if !checkpoint.records_pages.is_empty() {
                let empty_upserts = BTreeMap::new();
                let empty_deletes = BTreeSet::new();
                let (vectors, mut ckpt_res) = sample_checkpoint_record_pages(
                    blobs,
                    shard_id,
                    shard_idx,
                    schema,
                    manifest_ref.indexed_through,
                    &checkpoint,
                    &empty_upserts,
                    &empty_deletes,
                    None,
                    wal_budget,
                )
                .await?;
                drop(checkpoint);
                drop(checkpoint_res);
                if !vectors.is_empty() {
                    let final_vecs = take_evenly_spaced(vectors, MAX_SAMPLES_PER_SHARD);
                    let mut held = ckpt_res.bytes();
                    adjust_reservation(
                        wal_budget,
                        &mut ckpt_res,
                        &mut held,
                        vecs_retained_bytes(&final_vecs),
                    )?;
                    return Ok((final_vecs, ckpt_res));
                }
            } else {
                drop(checkpoint);
                drop(checkpoint_res);
            }
        }

        if snapshot.wal.is_empty() {
            return Ok((
                Vec::new(),
                wal_budget.try_reserve_bytes(0).map_err(Error::from)?,
            ));
        }
        let wal_entries: Vec<&WalRef> = snapshot.wal.iter().collect();
        let (live, _, mut overlay_res) = replay_wal_sampling_overlay(
            blobs,
            shard_id,
            shard_idx,
            schema,
            &wal_entries,
            None,
            false,
            wal_budget,
        )
        .await?;
        let live_vecs: Vec<Vec<f32>> = live.into_values().collect();
        let final_vecs = take_evenly_spaced(live_vecs, MAX_SAMPLES_PER_SHARD);
        let mut held = overlay_res.bytes();
        adjust_reservation(
            wal_budget,
            &mut overlay_res,
            &mut held,
            vecs_retained_bytes(&final_vecs),
        )?;
        return Ok((final_vecs, overlay_res));
    }

    let indexed_through = snapshot.manifest.as_ref().map_or(0, |m| m.indexed_through);
    let unindexed_entries: Vec<&WalRef> = snapshot
        .wal
        .iter()
        .filter(|entry| entry.token.last_sequence > indexed_through)
        .collect();
    let (mut wal_upserts, mut wal_deletes, mut overlay_res) = replay_wal_sampling_overlay(
        blobs,
        shard_id,
        shard_idx,
        schema,
        &unindexed_entries,
        partition_map,
        snapshot.manifest.is_some(),
        wal_budget,
    )
    .await?;

    let mut ckpt_vecs = Vec::new();
    let mut ckpt_res = None;
    if let Some(manifest_ref) = &snapshot.manifest {
        let (mut checkpoint, checkpoint_res) = read_manifest_budgeted(
            blobs,
            shard_id,
            schema,
            manifest_ref.indexed_through,
            &manifest_ref.object,
            !rebalanced_map,
            wal_budget,
        )
        .await?;
        if !checkpoint.records_pages.is_empty() {
            if let Some(segments) = checkpoint.delta_segments.as_deref() {
                let (delta_upserts, delta_deletes, delta_res) = load_delta_vectors_budgeted(
                    blobs,
                    shard_id,
                    schema,
                    shard_idx,
                    segments,
                    partition_map,
                    &wal_upserts,
                    &wal_deletes,
                    wal_budget,
                )
                .await?;
                overlay_res.absorb(delta_res);
                wal_upserts.extend(delta_upserts);
                wal_deletes.extend(delta_deletes);
                let mut held = overlay_res.bytes();
                adjust_reservation(
                    wal_budget,
                    &mut overlay_res,
                    &mut held,
                    overlay_retained_bytes(&wal_upserts, &wal_deletes),
                )?;
            }
            let (vecs, res) = sample_checkpoint_record_pages(
                blobs,
                shard_id,
                shard_idx,
                schema,
                manifest_ref.indexed_through,
                &checkpoint,
                &wal_upserts,
                &wal_deletes,
                partition_map,
                wal_budget,
            )
            .await?;
            ckpt_vecs = vecs;
            ckpt_res = Some(res);
        } else if !rebalanced_map
            && let Some((centers, res)) =
                load_checkpoint_centers_budgeted(blobs, &mut checkpoint, wal_budget).await?
        {
            ckpt_vecs = centers;
            ckpt_res = Some(res);
        }
        drop(checkpoint);
        drop(checkpoint_res);
    }

    if let Some(res) = ckpt_res.take() {
        overlay_res.absorb(res);
    }
    let wal_vecs: Vec<Vec<f32>> = wal_upserts.into_values().collect();
    let final_vecs = match (ckpt_vecs.is_empty(), wal_vecs.is_empty()) {
        (true, true) => Vec::new(),
        (false, true) => take_evenly_spaced(ckpt_vecs, MAX_SAMPLES_PER_SHARD),
        (true, false) => take_evenly_spaced(wal_vecs, MAX_SAMPLES_PER_SHARD),
        (false, false) => {
            let wal_take = wal_vecs.len().clamp(1, (MAX_SAMPLES_PER_SHARD / 2).max(1));
            let ckpt_take = MAX_SAMPLES_PER_SHARD.saturating_sub(wal_take);
            let mut combined = take_evenly_spaced(ckpt_vecs, ckpt_take);
            combined.extend(take_evenly_spaced(wal_vecs, wal_take));
            combined
        }
    };
    let mut held = overlay_res.bytes();
    adjust_reservation(
        wal_budget,
        &mut overlay_res,
        &mut held,
        vecs_retained_bytes(&final_vecs),
    )?;
    Ok((final_vecs, overlay_res))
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
    build_and_publish_global_read_tree_with_partition_map(
        blobs,
        metadata,
        tenant,
        logical_index,
        schema,
        shard_ids,
        l0_clusters,
        multi_assign,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree_with_partition_map(
    blobs: &dyn BlobStore,
    metadata: &dyn Metadata,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    l0_clusters: usize,
    multi_assign: usize,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
) -> Result<GlobalReadTreeHead> {
    build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs,
        metadata,
        tenant,
        logical_index,
        schema,
        shard_ids,
        l0_clusters,
        multi_assign,
        partition_map,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree_with_partition_map_and_budget(
    blobs: &dyn BlobStore,
    metadata: &dyn Metadata,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    l0_clusters: usize,
    multi_assign: usize,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: Option<&SharedWalBatchBudget>,
) -> Result<GlobalReadTreeHead> {
    validate_global_tree_build_params(tenant, logical_index, shard_ids, l0_clusters, multi_assign)?;
    let default_wal_budget;
    let wal_budget = match wal_budget {
        Some(budget) => budget,
        None => {
            default_wal_budget = decoded_wal_batch_budget(
                DEFAULT_WAL_BATCH_BUDGET_BYTES as u64,
                Arc::new(Metrics::default()),
            )?;
            &default_wal_budget
        }
    };

    let mut prior_state =
        load_prior_tree_manifest(blobs, tenant, logical_index, shard_ids, Some(wal_budget)).await?;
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

    let expected_pm_version = partition_map.map(s3v_format::VirtualPartitionMap::map_version);
    let expected_pm_digest = partition_map.map(virtual_partition_map_digest);
    let same_partition_map = prior_state.manifest.as_ref().is_some_and(|pm| {
        pm.partition_map_version == expected_pm_version
            && pm.partition_map_digest == expected_pm_digest
    });

    let mut matched_shards = vec![false; shard_ids.len()];
    let mut matched_count = 0usize;
    if same_partition_map && let Some(pm) = prior_state.manifest.as_ref() {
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

    let mut retained_reps_res = wal_budget.try_reserve_bytes(0).map_err(Error::from)?;
    let mut cached_reps = if matched_count > 0 {
        let pm = prior_state
            .manifest
            .as_ref()
            .expect("matched_count > 0 requires prior_manifest");
        match fetch_and_decode_cached_shard_reps_budgeted(blobs, pm, schema.dimension, wal_budget)
            .await
        {
            Ok(res) => Some(res),
            Err(err @ Error::Capacity(_)) => return Err(err),
            Err(_) => None,
        }
    } else {
        None
    };

    let mut ordered_reps: Vec<Option<(Vec<Vec<f32>>, String)>> = vec![None; shard_ids.len()];
    let mut unmatched_indices = Vec::new();
    let mut changed_count = 0usize;
    let mut matched_cached_bytes = 0_u64;
    for idx in 0..shard_ids.len() {
        let (_, current_digest) = snapshots[idx]
            .as_ref()
            .expect("every shard snapshot fetched");
        if matched_shards[idx]
            && let Some((reps_list, _)) = cached_reps.as_mut()
            && let Some((cached_digest, reps)) = reps_list.get_mut(idx)
            && !cached_digest.is_empty()
            && cached_digest == current_digest
            && !reps.is_empty()
        {
            let taken = std::mem::take(reps);
            matched_cached_bytes = matched_cached_bytes.saturating_add(vecs_retained_bytes(&taken));
            ordered_reps[idx] = Some((taken, current_digest.clone()));
        } else {
            unmatched_indices.push(idx);
            if !matched_shards[idx] {
                changed_count += 1;
            }
        }
    }
    if let Some((reps_list, mut cached_res)) = cached_reps {
        drop(reps_list);
        let mut held = cached_res.bytes();
        adjust_reservation(wal_budget, &mut cached_res, &mut held, matched_cached_bytes)?;
        retained_reps_res.absorb(cached_res);
    }

    let changed_indices = unmatched_indices.clone();
    let snapshots_ref = &snapshots;
    let mut sampled_unmatched =
        futures::stream::iter(unmatched_indices.into_iter().map(|idx| async move {
            let shard_id = &shard_ids[idx];
            let (snapshot, current_digest) = snapshots_ref[idx]
                .as_ref()
                .expect("every shard snapshot fetched");
            let (reps, shard_res) = sample_shard_representatives_from_snapshot(
                blobs,
                shard_id,
                idx,
                schema,
                snapshot,
                partition_map,
                wal_budget,
            )
            .await?;
            Ok::<_, Error>((idx, reps, shard_res, current_digest.clone()))
        }))
        .buffer_unordered(SHARD_SAMPLE_CONCURRENCY);
    while let Some((idx, reps, shard_res, digest)) = sampled_unmatched.try_next().await? {
        retained_reps_res.absorb(shard_res);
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
        && same_partition_map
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
        && same_partition_map
        && let Some(prior_head) = prior_state.head.as_ref()
        && prior_head.multi_assign == Some(eff_multi)
        && let Some(pm) = prior_state.manifest.as_ref()
        && pm.shard_count == shard_ids.len()
        && pm.shard_ids == shard_ids
        && pm.l0_count == eff_l0
        && pm.coarse_shard_routing.len() == eff_l0
    {
        let prior_l0 = match fetch_and_decode_global_centers_budgeted(
            blobs,
            &pm.l0_centers,
            pm.l0_count,
            Some(wal_budget),
        )
        .await
        {
            Ok((centers, res)) => Some((centers, res)),
            Err(err @ Error::Capacity(_)) => return Err(err),
            Err(_) => None,
        };
        if let Some((prior_l0_centers, prior_l0_res)) = prior_l0
            && prior_l0_centers.len() == eff_l0
            && prior_l0_centers
                .iter()
                .all(|center| center.len() == schema.dimension)
        {
            let mut prior_manifest = prior_state
                .manifest
                .take()
                .expect("checked prior_state.manifest");
            let prior_routing = std::mem::take(&mut prior_manifest.coarse_shard_routing);
            drop(prior_manifest);
            let mut prior_routing_res = prior_state
                .manifest_res
                .take()
                .expect("wal_budget produces manifest reservation");
            prior_routing_res.shrink_to(coarse_routing_retained_bytes(&prior_routing));

            let delta_ws_bytes = delta_routing_workspace_bytes(
                &prior_routing,
                &per_shard_reps,
                &changed_indices,
                eff_l0,
                eff_multi,
                schema.dimension,
                false,
            );
            let delta_extra_res = wal_budget
                .try_reserve_bytes(delta_ws_bytes)
                .map_err(Error::from)?;
            let mut delta_routing_res = prior_routing_res;
            delta_routing_res.absorb(delta_extra_res);
            let delta_changed = changed_indices.clone();
            let routing_metric = schema.metric;
            #[cfg(test)]
            let gate_index = logical_index.to_owned();
            let (
                prior_l0_centers,
                prior_l0_res,
                returned_reps,
                returned_reps_res,
                updated_routing,
                delta_routing_res,
            ) = tokio::task::spawn_blocking(move || {
                #[cfg(test)]
                let _exit_guard = blocking_worker_test_hooks::enter(
                    &gate_index,
                    blocking_worker_test_hooks::BlockingPhase::DeltaRouting,
                );
                let updated = apply_delta_routing_update(
                    routing_metric,
                    &prior_l0_centers,
                    &prior_routing,
                    &per_shard_reps,
                    &delta_changed,
                    eff_multi,
                );
                drop(prior_routing);
                let kept_routing_res = if let Some(ref routing) = updated {
                    delta_routing_res.shrink_to(coarse_routing_retained_bytes(routing));
                    Some(delta_routing_res)
                } else {
                    drop(delta_routing_res);
                    None
                };
                (
                    prior_l0_centers,
                    prior_l0_res,
                    per_shard_reps,
                    retained_reps_res,
                    updated,
                    kept_routing_res,
                )
            })
            .await
            .map_err(|_| Error::Dependency("global read tree delta routing failed".into()))?;
            per_shard_reps = returned_reps;
            retained_reps_res = returned_reps_res;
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
                    partition_map,
                    Some(wal_budget),
                    prior_l0_res,
                    Some(retained_reps_res),
                    delta_routing_res,
                )
                .await;
            }
        }
    }

    let (precomputed_l0_centers, precomputed_l0_res) = if changed_count == 0
        && let Some(pm) = prior_state.manifest.as_ref()
        && pm.l0_count == eff_l0
    {
        match fetch_and_decode_global_centers_budgeted(
            blobs,
            &pm.l0_centers,
            pm.l0_count,
            Some(wal_budget),
        )
        .await
        {
            Ok((centers, res)) => (Some(centers), res),
            Err(err @ Error::Capacity(_)) => return Err(err),
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };
    drop(prior_state.manifest.take());
    drop(prior_state.manifest_res.take());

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
        precomputed_l0_res,
        prior_state.head_etag,
        prior_state.head_present,
        partition_map,
        Some(wal_budget),
        Some(retained_reps_res),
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
    build_and_publish_global_read_tree_from_representatives_with_partition_map(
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
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_and_publish_global_read_tree_from_representatives_with_partition_map(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    schema: &IndexSchema,
    shard_ids: &[IndexId],
    per_shard_reps: Vec<Vec<Vec<f32>>>,
    shard_manifest_digests: Vec<String>,
    l0_clusters: usize,
    multi_assign: usize,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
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
        None,
        prior_head_etag,
        prior_head_present,
        partition_map,
        None,
        None,
    )
    .await
}

struct ShardGroupScratch {
    best: Vec<f64>,
    visited: Vec<bool>,
    touched: Vec<usize>,
}

impl ShardGroupScratch {
    fn new(g_count: usize) -> Self {
        Self {
            best: vec![f64::INFINITY; g_count],
            visited: vec![false; g_count],
            touched: Vec::with_capacity(g_count),
        }
    }
}

fn collect_shard_group_dists(
    routing_metric: Metric,
    centers: &[Vec<f64>],
    eff_multi: usize,
    reps: &[Vec<f32>],
    scratch: &mut ShardGroupScratch,
    mut emit: impl FnMut(u16, f64),
) {
    for vec in reps {
        for (g, dist) in
            s3v_index::rank_centers_with_distances(routing_metric, centers, vec, eff_multi)
        {
            if !scratch.visited[g] {
                scratch.visited[g] = true;
                scratch.touched.push(g);
                scratch.best[g] = dist;
            } else if dist < scratch.best[g] {
                scratch.best[g] = dist;
            }
        }
    }
    for g in scratch.touched.drain(..) {
        emit(g as u16, scratch.best[g]);
        scratch.visited[g] = false;
    }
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
    if g_count == 0
        || prior_routing.len() != g_count
        || u16::try_from(g_count.saturating_sub(1)).is_err()
        || u32::try_from(shard_count.saturating_sub(1)).is_err()
    {
        return None;
    }
    let mut is_changed = vec![false; shard_count];
    for &idx in changed_indices {
        if idx >= shard_count {
            return None;
        }
        is_changed[idx] = true;
    }

    let mut scratch = ShardGroupScratch::new(g_count);

    let delta_cap: usize = changed_indices
        .iter()
        .map(|&idx| {
            per_shard_reps[idx]
                .len()
                .saturating_mul(eff_multi)
                .min(g_count)
        })
        .sum();
    let mut delta_triples = Vec::with_capacity(delta_cap);
    for &shard_idx in changed_indices {
        let shard_u32 = shard_idx as u32;
        collect_shard_group_dists(
            routing_metric,
            centers,
            eff_multi,
            &per_shard_reps[shard_idx],
            &mut scratch,
            |group, dist| {
                delta_triples.push(GroupShardDist {
                    dist,
                    shard_idx: shard_u32,
                    group,
                });
            },
        );
    }
    delta_triples.sort_unstable_by(|a, b| {
        a.group
            .cmp(&b.group)
            .then_with(|| a.dist.total_cmp(&b.dist))
            .then_with(|| a.shard_idx.cmp(&b.shard_idx))
    });

    let mut unchanged_scores: Vec<Option<Vec<(u16, f64)>>> = vec![None; shard_count];
    let mut updated = Vec::with_capacity(g_count);
    let mut delta_cursor = 0usize;
    let mut entries: Vec<(usize, f64)> = Vec::with_capacity(shard_count);

    for (g, prior_group) in prior_routing.iter().enumerate() {
        let g_u16 = g as u16;
        let start = delta_cursor;
        while delta_cursor < delta_triples.len() && delta_triples[delta_cursor].group == g_u16 {
            delta_cursor += 1;
        }
        let delta_slice = &delta_triples[start..delta_cursor];

        if delta_slice.is_empty() {
            let remaining_count = prior_group
                .iter()
                .filter(|&&s| s < shard_count && !is_changed[s])
                .count();
            let mut remaining = Vec::with_capacity(remaining_count);
            remaining.extend(
                prior_group
                    .iter()
                    .copied()
                    .filter(|&s| s < shard_count && !is_changed[s]),
            );
            updated.push(remaining);
            continue;
        }
        if !prior_group
            .iter()
            .any(|&s| s < shard_count && !is_changed[s])
        {
            updated.push(delta_slice.iter().map(|e| e.shard_idx as usize).collect());
            continue;
        }

        entries.clear();
        for shard_idx in prior_group
            .iter()
            .copied()
            .filter(|&s| s < shard_count && !is_changed[s])
        {
            let shard_groups = unchanged_scores[shard_idx].get_or_insert_with(|| {
                let cap = per_shard_reps[shard_idx]
                    .len()
                    .saturating_mul(eff_multi)
                    .min(g_count);
                let mut pairs = Vec::with_capacity(cap);
                collect_shard_group_dists(
                    routing_metric,
                    centers,
                    eff_multi,
                    &per_shard_reps[shard_idx],
                    &mut scratch,
                    |group, dist| pairs.push((group, dist)),
                );
                pairs.sort_unstable_by_key(|&(group, _)| group);
                pairs
            });
            let dist = match shard_groups.binary_search_by_key(&g_u16, |&(group, _)| group) {
                Ok(pos) => shard_groups[pos].1,
                Err(_) => {
                    min_dist_to_center(routing_metric, &centers[g], &per_shard_reps[shard_idx])?
                }
            };
            entries.push((shard_idx, dist));
        }
        for entry in delta_slice {
            entries.push((entry.shard_idx as usize, entry.dist));
        }
        entries.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        updated.push(entries.iter().map(|&(s, _)| s).collect());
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
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: Option<&SharedWalBatchBudget>,
    l0_centers_res: Option<WalBatchReservation>,
    retained_reps_res: Option<WalBatchReservation>,
    routing_res: Option<WalBatchReservation>,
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
        wal_budget,
    )
    .await?;
    drop(global_l0_centers);
    drop(l0_centers_res);

    let (cached_digests, shard_rep_counts, shard_rep_objects) =
        if !shard_manifest_digests.is_empty() {
            let (counts, rep_refs) = upload_shard_reps_f32_streamed(
                blobs,
                &format!("{tree_prefix}/shard-reps"),
                &raw_per_shard,
                schema.dimension,
                wal_budget,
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
    drop(raw_per_shard);
    drop(retained_reps_res);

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
        partition_map_version: partition_map.map(s3v_format::VirtualPartitionMap::map_version),
        partition_map_digest: partition_map.map(virtual_partition_map_digest),
        created_at_ms,
    };
    validate_tree_manifest(&manifest, tenant, logical_index, &tree_uuid)?;
    let manifest_key = format!("{tree_prefix}/manifest");
    let (manifest_bytes, manifest_res) =
        encode_global_tree_manifest_budgeted(&manifest, wal_budget)?;
    let manifest_ref = blobs.put(&manifest_key, manifest_bytes).await?;
    checked_reference(&manifest_ref, &manifest_key)?;
    drop(manifest);
    drop(routing_res);
    drop(manifest_res);

    let head = GlobalReadTreeHead {
        tree_uuid,
        manifest: manifest_ref,
        shard_count: shard_ids.len(),
        updated_at_ms: now_epoch_ms()?,
        multi_assign: Some(eff_multi),
    };
    let head_key = format!("{base_prefix}/head");
    let (head_bytes, head_res) = encode_global_tree_head_budgeted(&head, wal_budget)?;
    blobs
        .cas_put_global_tree_head(&head_key, head_bytes, prior_head_etag.as_deref())
        .await?;
    drop(head_res);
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
    precomputed_l0_res: Option<WalBatchReservation>,
    prior_head_etag: Option<String>,
    prior_head_present: bool,
    partition_map: Option<&s3v_format::VirtualPartitionMap>,
    wal_budget: Option<&SharedWalBatchBudget>,
    retained_reps_res: Option<WalBatchReservation>,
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
    let total_reps: usize = shard_reps.iter().map(|(_, reps)| reps.len()).sum();
    if total_reps == 0 {
        return Err(Error::Invalid(
            "global read tree requires at least one live vector or centroid".into(),
        ));
    }
    let planned_train_count = total_reps.min(MAX_GLOBAL_TRAIN_SAMPLES);
    let eff_l0 = l0_clusters
        .clamp(1, MAX_GLOBAL_READ_TREE_L0_CLUSTERS)
        .min(planned_train_count);
    let (global_l0_centers, l0_centers_res) = match precomputed_l0_centers {
        Some(centers) if centers.len() == eff_l0 => (centers, precomputed_l0_res),
        _ => {
            drop(precomputed_l0_res);
            let f32_vec_bytes = (schema.dimension as u64)
                .saturating_mul(size_of::<f32>() as u64)
                .saturating_add(24);
            let planned_train_bytes = (planned_train_count as u64).saturating_mul(f32_vec_bytes);
            let workspace_bytes = s3v_index::HierarchicalCentroids::l0_only_workspace_bytes(
                planned_train_count,
                eff_l0,
                schema.dimension,
            );
            let mut train_res = wal_budget
                .map(|b| {
                    b.try_reserve_bytes(planned_train_bytes.saturating_add(workspace_bytes))
                        .map_err(Error::from)
                })
                .transpose()?;
            let f64_vec_bytes = (schema.dimension as u64)
                .saturating_mul(size_of::<f64>() as u64)
                .saturating_add(24);
            let centers_res = wal_budget
                .map(|b| {
                    b.try_reserve_bytes((eff_l0 as u64).saturating_mul(f64_vec_bytes))
                        .map_err(Error::from)
                })
                .transpose()?;
            let train_samples =
                sample_global_training_representatives(&shard_reps, MAX_GLOBAL_TRAIN_SAMPLES);
            if let Some(res) = train_res.as_mut() {
                let actual_workspace = s3v_index::HierarchicalCentroids::l0_only_workspace_bytes(
                    train_samples.len(),
                    eff_l0,
                    schema.dimension,
                );
                res.shrink_to(vecs_retained_bytes(&train_samples).saturating_add(actual_workspace));
            }
            let train_options = s3v_index::HierarchicalTrainingOptions {
                l0_clusters: eff_l0,
                l1_per_l0: 1,
                samples_per_centroid: 32,
                ..s3v_index::HierarchicalTrainingOptions::default()
            };
            let train_schema = schema.clone();
            #[cfg(test)]
            let gate_train_index = logical_index.to_owned();
            tokio::task::spawn_blocking(move || {
                #[cfg(test)]
                let _exit_guard = blocking_worker_test_hooks::enter(
                    &gate_train_index,
                    blocking_worker_test_hooks::BlockingPhase::CentroidTraining,
                );
                let _train_res = train_res;
                let res = s3v_index::HierarchicalCentroids::train_l0_only(
                    &train_schema,
                    &train_samples,
                    train_options,
                )?;
                drop(train_samples);
                drop(_train_res);
                Ok::<_, Error>((res, centers_res))
            })
            .await
            .map_err(|_| Error::Dependency("global read tree centroid training failed".into()))??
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
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, 16)
        .min(shard_reps.len().max(1));
    let max_assoc: usize = shard_reps
        .iter()
        .map(|(_, reps)| reps.len().saturating_mul(eff_multi).min(g_count))
        .sum();
    let routing_ws_bytes =
        coarse_routing_workspace_bytes(max_assoc, g_count, eff_multi, workers, schema.dimension);
    let mut routing_res = wal_budget
        .map(|b| b.try_reserve_bytes(routing_ws_bytes).map_err(Error::from))
        .transpose()?;
    #[cfg(test)]
    let gate_coarse_index = logical_index.to_owned();
    let (
        global_l0_centers,
        l0_centers_res,
        coarse_shard_routing,
        routing_res,
        shard_reps,
        retained_reps_res,
    ) = tokio::task::spawn_blocking(move || {
        #[cfg(test)]
        let _exit_guard = blocking_worker_test_hooks::enter(
            &gate_coarse_index,
            blocking_worker_test_hooks::BlockingPhase::CoarseRouting,
        );
        // Track minimum squared distance from any representative in `shard_idx` to group `g`.
        let chunk_size = shard_reps.len().div_ceil(workers).max(1);
        let partial_lists: Vec<Vec<GroupShardDist>> = std::thread::scope(|scope| {
            let handles: Vec<_> = shard_reps
                .chunks(chunk_size)
                .map(|chunk| {
                    let centers = &global_l0_centers;
                    scope.spawn(move || {
                        let chunk_cap: usize = chunk
                            .iter()
                            .map(|(_, reps)| reps.len().saturating_mul(eff_multi).min(g_count))
                            .sum();
                        let mut local = Vec::with_capacity(chunk_cap);
                        let mut scratch = ShardGroupScratch::new(g_count);
                        for &(shard_idx, ref reps) in chunk {
                            let shard_u32 = shard_idx as u32;
                            collect_shard_group_dists(
                                routing_metric,
                                centers,
                                eff_multi,
                                reps,
                                &mut scratch,
                                |group, dist| {
                                    local.push(GroupShardDist {
                                        dist,
                                        shard_idx: shard_u32,
                                        group,
                                    });
                                },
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
        let total_assoc: usize = partial_lists.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total_assoc);
        for part in partial_lists {
            all.extend(part);
        }
        all.sort_unstable_by(|a, b| {
            a.group
                .cmp(&b.group)
                .then_with(|| a.dist.total_cmp(&b.dist))
                .then_with(|| a.shard_idx.cmp(&b.shard_idx))
        });
        let mut group_counts = vec![0usize; g_count];
        for entry in &all {
            group_counts[entry.group as usize] += 1;
        }
        let mut coarse_shard_routing: Vec<Vec<usize>> =
            group_counts.into_iter().map(Vec::with_capacity).collect();
        for entry in all {
            coarse_shard_routing[entry.group as usize].push(entry.shard_idx as usize);
        }
        if let Some(reservation) = routing_res.as_mut() {
            reservation.shrink_to(coarse_routing_retained_bytes(&coarse_shard_routing));
        }
        (
            global_l0_centers,
            l0_centers_res,
            coarse_shard_routing,
            routing_res,
            shard_reps,
            retained_reps_res,
        )
    })
    .await
    .map_err(|_| Error::Dependency("global read tree coarse shard routing failed".into()))?;
    let raw_per_shard: Vec<Vec<Vec<f32>>> = shard_reps.into_iter().map(|(_, r)| r).collect();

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
        partition_map,
        wal_budget,
        l0_centers_res,
        retained_reps_res,
        routing_res,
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
    match (
        manifest.partition_map_version,
        manifest.partition_map_digest.as_deref(),
    ) {
        (Some(version), Some(digest))
            if version > 0
                && digest.len() == 64
                && digest.bytes().all(|b| b.is_ascii_hexdigit()) => {}
        (None, None) => {}
        _ => return Err(corrupt("global read tree partition map stamp invalid")),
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
                partition_map_version: None,
                partition_map_digest: None,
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
                partition_map_version: None,
                partition_map_digest: None,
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
                partition_map_version: None,
                partition_map_digest: None,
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
            partition_map_version: None,
            partition_map_digest: None,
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
            partition_map_version: None,
            partition_map_digest: None,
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
            partition_map_version: None,
            partition_map_digest: None,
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
            None,
            None,
            None,
            None,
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
            None,
            None,
            None,
            None,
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
            None,
            None,
            None,
            None,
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
            partition_map_version: None,
            partition_map_digest: None,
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
            None,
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
            partition_map_version: None,
            partition_map_digest: None,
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
            None,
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
            partition_map_version: None,
            partition_map_digest: None,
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
            partition_map_version: None,
            partition_map_digest: None,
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
            None,
            false,
            None,
            None,
            None,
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
            load_prior_tree_manifest(blobs.as_ref(), tenant, logical_index, &shard_ids, None)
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
            None,
            None,
            None,
            None,
            None,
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
            partition_map_version: None,
            partition_map_digest: None,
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m9_01_hierarchical_checkpoint_center_hydration_enforces_budget_and_recovers() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let principal = Principal::local("tenant-m9-01".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 512,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: "tenant-m9-01".into(),
            index: "idx-m9-01-s0".into(),
        };
        metadata.create_index(&shard_id, &schema).await.unwrap();

        let l0_clusters = 32usize;
        let doc_count = 128u64;
        let writer = engine
            .claim_writer(&principal, &shard_id, "m901-writer")
            .await
            .unwrap();
        let mut docs = BTreeMap::new();
        for j in 0..doc_count {
            let mut vec = vec![0.0_f32; schema.dimension];
            vec[(j as usize) % schema.dimension] = 1.0;
            vec[((j as usize) * 7 + 1) % schema.dimension] += 0.25;
            let key = format!("m901-doc-{j:03}");
            let doc = Document {
                key: key.clone(),
                vector: vec,
                metadata: BTreeMap::new(),
                text: None,
            };
            engine
                .apply(
                    &principal,
                    &shard_id,
                    &writer,
                    &format!("m901-wal-{j:03}"),
                    vec![Mutation::Upsert {
                        document: doc.clone(),
                    }],
                )
                .await
                .unwrap();
            docs.insert(
                key,
                VersionedDocument {
                    sequence: j + 1,
                    document: doc,
                },
            );
        }
        let snap = metadata.snapshot(&shard_id).await.unwrap();
        let page_budget =
            BuildPageBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let train_budget =
            BuildCentroidTrainingBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default()))
                .unwrap();
        let cp_obj = super::super::save_vector_checkpoint_with_options(
            blobs.as_ref(),
            &shard_id,
            &snap,
            &BTreeSet::new(),
            docs,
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
                        target_posting_bytes: 1024,
                        l0_clusters,
                        l1_per_l0: 1,
                        samples_per_centroid: 4,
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
        metadata
            .publish_manifest(crate::metadata::PublishManifestRequest {
                id: &shard_id,
                writer: &writer,
                expected_generation: 0,
                manifest: &crate::model::ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: snap.cursor,
                    object: cp_obj.clone(),
                },
            })
            .await
            .unwrap();

        let cp = read_manifest(blobs.as_ref(), &shard_id, &schema, snap.cursor, &cp_obj)
            .await
            .unwrap();
        let hier = cp
            .hierarchical_ivf
            .as_ref()
            .expect("expected hierarchical IVF checkpoint");
        assert!(hier.l0_count >= 4, "unexpected l0_count={}", hier.l0_count);
        let final_reps_bytes = (hier.l0_count.min(MAX_SAMPLES_PER_SHARD) as u64)
            * ((schema.dimension as u64) * 4 + 24);
        let hydration_bytes = hier.l0_centers.iter().map(|r| r.bytes).sum::<u64>()
            + (hier.l0_count as u64) * ((schema.dimension as u64) * 8 + 24);
        assert!(hydration_bytes > final_reps_bytes);

        // Final f32 representatives fit inside `small_budget`, while hierarchical f64 center
        // hydration + encoded chunks exceed it.
        let small_budget_bytes =
            (final_reps_bytes + (hydration_bytes - final_reps_bytes) / 2) as usize;
        let small_budget =
            decoded_wal_batch_budget(small_budget_bytes as u64, Arc::new(Metrics::default()))
                .unwrap();
        let err = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            "tenant-m9-01",
            "m901-tree",
            &schema,
            std::slice::from_ref(&shard_id),
            4,
            1,
            None,
            Some(&small_budget),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "hierarchical center hydration must enforce budget before loading: {err:?}"
        );
        assert_eq!(small_budget.reserved_bytes(), 0);

        let large_budget = decoded_wal_batch_budget(
            (hydration_bytes * 4).max(1024 * 1024),
            Arc::new(Metrics::default()),
        )
        .unwrap();
        build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            "tenant-m9-01",
            "m901-tree",
            &schema,
            std::slice::from_ref(&shard_id),
            4,
            1,
            None,
            Some(&large_budget),
        )
        .await
        .expect("hierarchical tree build must succeed when center hydration fits budget");
        assert_eq!(large_budget.reserved_bytes(), 0);
        assert!(
            load_global_read_tree(blobs.as_ref(), "tenant-m9-01", "m901-tree")
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m9_02_training_samples_reserve_before_allocation_and_skip_when_precomputed() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let principal = Principal::local("tenant-m9-02".into()).unwrap();
        let dim = 256;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..4)
            .map(|s| IndexId {
                tenant: "tenant-m9-02".into(),
                index: format!("m902-s{s}"),
            })
            .collect();
        for (s, shard_id) in shard_ids.iter().enumerate() {
            metadata.create_index(shard_id, &schema).await.unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "m902-w")
                .await
                .unwrap();
            let mut mutations = Vec::with_capacity(32);
            for i in 0..32usize {
                let mut vec = vec![0.0_f32; dim];
                vec[(s * 32 + i) % dim] = 1.0;
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("m902-k-{s}-{i:02}"),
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
                    &format!("m902-wal-{s}"),
                    mutations,
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        // 128 retained reps across 4 shards = 134,144 B (~131 KiB).
        // A 200 KiB budget holds retained reps (~131 KiB) but cannot hold the 131 KiB training copy.
        let tight_budget =
            decoded_wal_batch_budget(200 * 1024, Arc::new(Metrics::default())).unwrap();
        let tight_calls = Arc::new(AtomicUsize::new(0));
        let err = blocking_worker_test_hooks::TASK_TRAIN_CALLS
            .scope(tight_calls.clone(), async {
                build_and_publish_global_read_tree_with_partition_map_and_budget(
                    blobs.as_ref(),
                    metadata.as_ref(),
                    "tenant-m9-02",
                    "m902-tree",
                    &schema,
                    &shard_ids,
                    4,
                    1,
                    None,
                    Some(&tight_budget),
                )
                .await
            })
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Capacity when training copy exceeds budget, got {err:?}"
        );
        assert_eq!(
            tight_calls.load(Ordering::SeqCst),
            0,
            "training sample vector clone must NOT allocate when admission rejects"
        );
        assert_eq!(tight_budget.reserved_bytes(), 0);

        // Initial publish succeeds with sufficient capacity (1 MiB).
        let ok_budget =
            decoded_wal_batch_budget(1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let build_calls = Arc::new(AtomicUsize::new(0));
        blocking_worker_test_hooks::TASK_TRAIN_CALLS
            .scope(build_calls.clone(), async {
                build_and_publish_global_read_tree_with_partition_map_and_budget(
                    blobs.as_ref(),
                    metadata.as_ref(),
                    "tenant-m9-02",
                    "m902-tree",
                    &schema,
                    &shard_ids,
                    4,
                    1,
                    None,
                    Some(&ok_budget),
                )
                .await
            })
            .await
            .unwrap();
        assert_eq!(build_calls.load(Ordering::SeqCst), 1);
        assert_eq!(ok_budget.reserved_bytes(), 0);

        // Rebuilding with changed_count == 0 and a different multi_assign uses precomputed L0 centers,
        // skips training sample construction completely, and fits within a 266 KiB budget
        // (~259 KiB cached reps decode peak), whereas a non-precomputed full training build at the
        // same 266 KiB budget (~270 KiB with training copy) rejects before allocating training samples.
        let precomputed_budget =
            decoded_wal_batch_budget(266 * 1024, Arc::new(Metrics::default())).unwrap();
        let precomputed_calls = Arc::new(AtomicUsize::new(0));
        blocking_worker_test_hooks::TASK_TRAIN_CALLS
            .scope(precomputed_calls.clone(), async {
                build_and_publish_global_read_tree_with_partition_map_and_budget(
                    blobs.as_ref(),
                    metadata.as_ref(),
                    "tenant-m9-02",
                    "m902-tree",
                    &schema,
                    &shard_ids,
                    4,
                    2,
                    None,
                    Some(&precomputed_budget),
                )
                .await
            })
            .await
            .expect("precomputed L0 centers path must skip training copy allocation");
        assert_eq!(
            precomputed_calls.load(Ordering::SeqCst),
            0,
            "precomputed L0 centers path must not construct training samples"
        );
        assert_eq!(precomputed_budget.reserved_bytes(), 0);

        let non_precomputed_err = blocking_worker_test_hooks::TASK_TRAIN_CALLS
            .scope(precomputed_calls.clone(), async {
                build_and_publish_global_read_tree_with_partition_map_and_budget(
                    blobs.as_ref(),
                    metadata.as_ref(),
                    "tenant-m9-02",
                    "m902-tree",
                    &schema,
                    &shard_ids,
                    8,
                    2,
                    None,
                    Some(&precomputed_budget),
                )
                .await
            })
            .await
            .unwrap_err();
        assert!(matches!(non_precomputed_err, Error::Capacity(_)));
        assert_eq!(precomputed_calls.load(Ordering::SeqCst), 0);
        assert_eq!(precomputed_budget.reserved_bytes(), 0);
        assert_eq!(tight_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn m9_03_cancellation_keeps_blocking_worker_reservations_until_exit() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let principal = Principal::local("tenant-m9-03".into()).unwrap();
        let dim = 256;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..4)
            .map(|s| IndexId {
                tenant: "tenant-m9-03".into(),
                index: format!("m903-s{s}"),
            })
            .collect();
        for (s, shard_id) in shard_ids.iter().enumerate() {
            metadata.create_index(shard_id, &schema).await.unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "m903-w")
                .await
                .unwrap();
            let mut mutations = Vec::with_capacity(32);
            for i in 0..32usize {
                let mut vec = vec![0.0_f32; dim];
                vec[(s * 32 + i) % dim] = 1.0;
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("m903-k-{s}-{i:02}"),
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
                    &format!("m903-wal-{s}"),
                    mutations,
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        let tree_name = "m903-tree";
        let budget = decoded_wal_batch_budget(1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let retained_bytes = 128 * (dim * size_of::<f32>() + 24);
        let centers_bytes = 4 * (dim * size_of::<f64>() + 24);
        let train_workspace_bytes = retained_bytes
            + s3v_index::HierarchicalCentroids::l0_only_workspace_bytes(128, 4, dim) as usize;
        let coarse_routing_min_bytes = coarse_routing_workspace_bytes(128, 4, 1, 1, dim) as usize;

        // Phases 1 & 2: cancel during CentroidTraining, then cancel during CoarseRouting.
        for phase in [
            blocking_worker_test_hooks::BlockingPhase::CentroidTraining,
            blocking_worker_test_hooks::BlockingPhase::CoarseRouting,
        ] {
            let (entered_rx, release_tx, exited_rx) =
                blocking_worker_test_hooks::arm_gate(tree_name, phase);
            let mut fut = Box::pin(
                build_and_publish_global_read_tree_with_partition_map_and_budget(
                    blobs.as_ref(),
                    metadata.as_ref(),
                    "tenant-m9-03",
                    tree_name,
                    &schema,
                    &shard_ids,
                    4,
                    1,
                    None,
                    Some(&budget),
                ),
            );
            tokio::select! {
                biased;
                res = tokio::task::spawn_blocking(move || {
                    entered_rx
                        .recv_timeout(std::time::Duration::from_secs(5))
                        .unwrap()
                }) => {
                    res.unwrap();
                }
                build_res = &mut fut => {
                    panic!("build finished unexpectedly before {phase:?} gate: {build_res:?}");
                }
            }
            drop(fut);

            let held = budget.reserved_bytes();
            let expected_min_held = match phase {
                blocking_worker_test_hooks::BlockingPhase::CentroidTraining => {
                    train_workspace_bytes + centers_bytes
                }
                blocking_worker_test_hooks::BlockingPhase::CoarseRouting => {
                    retained_bytes + centers_bytes + coarse_routing_min_bytes
                }
                blocking_worker_test_hooks::BlockingPhase::DeltaRouting => unreachable!(),
            };
            assert!(
                held >= expected_min_held,
                "cancelling awaiting future must NOT release reservations while {phase:?} worker is live (held={held}, expected_min={expected_min_held})"
            );
            let compete_req = (budget.capacity_bytes() - held / 2) as u64;
            assert!(
                budget.try_reserve_bytes(compete_req).is_err(),
                "competing reservation must stay blocked until {phase:?} blocking worker exits"
            );

            let _ = release_tx.send(());
            tokio::task::spawn_blocking(move || {
                exited_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap()
            })
            .await
            .unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while budget.reserved_bytes() > 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("budget reservations must drain to zero once blocking worker exits");
            let reclaimed = budget.try_reserve_bytes(compete_req).unwrap();
            drop(reclaimed);
            assert_eq!(budget.reserved_bytes(), 0);
        }

        // Complete an initial build so DeltaRouting can run on a 1-shard update.
        build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            "tenant-m9-03",
            tree_name,
            &schema,
            &shard_ids,
            4,
            1,
            None,
            Some(&budget),
        )
        .await
        .unwrap();
        assert_eq!(budget.reserved_bytes(), 0);

        let w0 = engine
            .claim_writer(&principal, &shard_ids[0], "m903-w0")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &shard_ids[0],
                &w0,
                "m903-wal-extra",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "m903-extra".into(),
                        vector: vec![0.5_f32; dim],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let snap0 = metadata.snapshot(&shard_ids[0]).await.unwrap();
        engine
            .checkpoint(
                &principal,
                &shard_ids[0],
                &w0,
                snap0.manifest.unwrap().generation,
            )
            .await
            .unwrap();

        let (entered_rx, release_tx, exited_rx) = blocking_worker_test_hooks::arm_gate(
            tree_name,
            blocking_worker_test_hooks::BlockingPhase::DeltaRouting,
        );
        let mut delta_fut = Box::pin(
            build_and_publish_global_read_tree_with_partition_map_and_budget(
                blobs.as_ref(),
                metadata.as_ref(),
                "tenant-m9-03",
                tree_name,
                &schema,
                &shard_ids,
                4,
                1,
                None,
                Some(&budget),
            ),
        );
        tokio::select! {
            biased;
            res = tokio::task::spawn_blocking(move || {
                entered_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap()
            }) => {
                res.unwrap();
            }
            build_res = &mut delta_fut => {
                panic!("delta build finished unexpectedly before gate: {build_res:?}");
            }
        }
        drop(delta_fut);
        let held = budget.reserved_bytes();
        let expected_delta_min = retained_bytes + centers_bytes;
        assert!(
            held >= expected_delta_min,
            "cancelling awaiting future must NOT release reservations while DeltaRouting worker is live (held={held}, expected_min={expected_delta_min})"
        );
        let compete_req = (budget.capacity_bytes() - held / 2) as u64;
        assert!(budget.try_reserve_bytes(compete_req).is_err());
        let _ = release_tx.send(());
        tokio::task::spawn_blocking(move || {
            exited_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap()
        })
        .await
        .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while budget.reserved_bytes() > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("DeltaRouting reservations must drain to zero on exit");
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m10_02_training_workspace_enforces_budget_before_worker_and_recovers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let principal = Principal::local("tenant-m10-02".into()).unwrap();
        let dim = 256;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..4)
            .map(|s| IndexId {
                tenant: "tenant-m10-02".into(),
                index: format!("m1002-s{s}"),
            })
            .collect();
        for (s, shard_id) in shard_ids.iter().enumerate() {
            metadata.create_index(shard_id, &schema).await.unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "m1002-w")
                .await
                .unwrap();
            let mut mutations = Vec::with_capacity(32);
            for i in 0..32usize {
                let mut vec = vec![0.0_f32; dim];
                vec[(s * 32 + i) % dim] = 1.0;
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("m1002-k-{s}-{i:02}"),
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
                    &format!("m1002-wal-{s}"),
                    mutations,
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        let retained_bytes = 128 * (dim * size_of::<f32>() + 24);
        let train_samples_bytes = retained_bytes;
        let centers_bytes = 4 * (dim * size_of::<f64>() + 24);
        let workspace_bytes =
            s3v_index::HierarchicalCentroids::l0_only_workspace_bytes(128, 4, dim) as usize;
        // Budget admits retained reps + train_samples + L0 centers, but falls short of the
        // HierarchicalCentroids::train_l0_only f64 workspace.
        let no_workspace_cap =
            retained_bytes + train_samples_bytes + centers_bytes + workspace_bytes / 2;
        let no_workspace_budget =
            decoded_wal_batch_budget(no_workspace_cap as u64, Arc::new(Metrics::default()))
                .unwrap();
        let train_calls = Arc::new(AtomicUsize::new(0));
        let err = blocking_worker_test_hooks::TASK_TRAIN_CALLS
            .scope(train_calls.clone(), async {
                build_and_publish_global_read_tree_with_partition_map_and_budget(
                    blobs.as_ref(),
                    metadata.as_ref(),
                    "tenant-m10-02",
                    "m1002-tree",
                    &schema,
                    &shard_ids,
                    4,
                    1,
                    None,
                    Some(&no_workspace_budget),
                )
                .await
            })
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "training workspace must reject via Error::Capacity when budget omits workspace: {err:?}"
        );
        assert_eq!(
            train_calls.load(Ordering::SeqCst),
            0,
            "training workspace admission failure must reject before sampling or entering spawn_blocking"
        );
        assert_eq!(no_workspace_budget.reserved_bytes(), 0);

        let full_cap =
            retained_bytes + train_samples_bytes + centers_bytes + workspace_bytes + 64 * 1024;
        let full_budget =
            decoded_wal_batch_budget(full_cap as u64, Arc::new(Metrics::default())).unwrap();
        build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            "tenant-m10-02",
            "m1002-tree",
            &schema,
            &shard_ids,
            4,
            1,
            None,
            Some(&full_budget),
        )
        .await
        .expect("build must succeed once training workspace fits budget");
        assert_eq!(full_budget.reserved_bytes(), 0);
        assert!(
            load_global_read_tree(blobs.as_ref(), "tenant-m10-02", "m1002-tree")
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn m10_03_checkpoint_and_wal_sampling_move_without_double_copy() {
        let dim = 256usize;
        let owned: Vec<Vec<f32>> = (0..96)
            .map(|i| {
                let mut v = vec![0.0_f32; dim];
                v[i % dim] = (i + 1) as f32;
                v
            })
            .collect();
        let orig_ptrs: Vec<usize> = owned.iter().map(|v| v.as_ptr() as usize).collect();
        let selected_idx = select_evenly_spaced_indices(owned.len(), MAX_SAMPLES_PER_SHARD);
        let expected_ptrs: Vec<usize> = selected_idx.iter().map(|&idx| orig_ptrs[idx]).collect();
        let moved = take_evenly_spaced(owned, MAX_SAMPLES_PER_SHARD);
        let moved_ptrs: Vec<usize> = moved.iter().map(|v| v.as_ptr() as usize).collect();
        assert_eq!(
            moved_ptrs, expected_ptrs,
            "take_evenly_spaced must move selected Vec<f32> allocations without cloning"
        );

        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let principal = Principal::local("tenant-m10-03".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: "tenant-m10-03".into(),
            index: "m1003-s0".into(),
        };
        metadata.create_index(&shard_id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &shard_id, "m1003-w")
            .await
            .unwrap();
        let ckpt_docs: Vec<Mutation> = (0..80usize)
            .map(|i| {
                let mut v = vec![0.0_f32; dim];
                v[i % dim] = 1.0;
                Mutation::Upsert {
                    document: Document {
                        key: format!("ckpt-{i:03}"),
                        vector: v,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }
            })
            .collect();
        engine
            .apply(&principal, &shard_id, &writer, "m1003-wal-0", ckpt_docs)
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shard_id, &writer, 0)
            .await
            .unwrap();

        let wal_docs: Vec<Mutation> = (0..80usize)
            .map(|i| {
                let mut v = vec![0.0_f32; dim];
                v[(i + 80) % dim] = 1.0;
                Mutation::Upsert {
                    document: Document {
                        key: format!("wal-{i:03}"),
                        vector: v,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }
            })
            .collect();
        engine
            .apply(&principal, &shard_id, &writer, "m1003-wal-1", wal_docs)
            .await
            .unwrap();

        let snapshot = metadata.snapshot(&shard_id).await.unwrap();
        let budget = decoded_wal_batch_budget(512 * 1024, Arc::new(Metrics::default())).unwrap();
        let (sampled, res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &budget,
        )
        .await
        .unwrap();
        assert_eq!(sampled.len(), MAX_SAMPLES_PER_SHARD);
        assert!(sampled.iter().all(|v| v.len() == dim));
        assert_eq!(res.bytes(), vecs_retained_bytes(&sampled));
        drop(res);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m11_01_l0_training_workspace_accounts_for_all_four_emeans_center_arrays() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let principal = Principal::local("tenant-m11-01".into()).unwrap();
        let dim = 512usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..4)
            .map(|s| IndexId {
                tenant: "tenant-m11-01".into(),
                index: format!("m1101-s{s}"),
            })
            .collect();
        for (s, shard_id) in shard_ids.iter().enumerate() {
            metadata.create_index(shard_id, &schema).await.unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "m1101-w")
                .await
                .unwrap();
            let mut mutations = Vec::with_capacity(16);
            for i in 0..16usize {
                let mut vec = vec![0.0_f32; dim];
                vec[(s * 16 + i) % dim] = 1.0;
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("m1101-k-{s}-{i:02}"),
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
                    &format!("m1101-wal-{s}"),
                    mutations,
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }

        // Independently computed budget between the old 2-center estimate (~923 KiB) and
        // actual 4-center e-means multi-cluster training peak (~1,189 KiB).
        let mid_budget = decoded_wal_batch_budget(1_050_000, Arc::new(Metrics::default())).unwrap();
        let train_calls = Arc::new(AtomicUsize::new(0));
        let err = blocking_worker_test_hooks::TASK_TRAIN_CALLS
            .scope(train_calls.clone(), async {
                build_and_publish_global_read_tree_with_partition_map_and_budget(
                    blobs.as_ref(),
                    metadata.as_ref(),
                    "tenant-m11-01",
                    "m1101-tree",
                    &schema,
                    &shard_ids,
                    32,
                    1,
                    None,
                    Some(&mid_budget),
                )
                .await
            })
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Error::Capacity when 4-center training workspace exceeds mid_budget: {err:?}"
        );
        assert_eq!(
            train_calls.load(Ordering::SeqCst),
            0,
            "workspace rejection must occur before training sample construction or worker launch"
        );
        assert_eq!(mid_budget.reserved_bytes(), 0);

        let full_budget =
            decoded_wal_batch_budget(1_400_000, Arc::new(Metrics::default())).unwrap();
        build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            "tenant-m11-01",
            "m1101-tree",
            &schema,
            &shard_ids,
            32,
            1,
            None,
            Some(&full_budget),
        )
        .await
        .expect("build must recover once full 4-center training workspace fits budget");
        assert_eq!(full_budget.reserved_bytes(), 0);
        assert!(
            load_global_read_tree(blobs.as_ref(), "tenant-m11-01", "m1101-tree")
                .await
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn m11_02_compressible_manifest_reserves_encoding_workspace_before_serialization() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let tenant = "tenant-m11-02";
        let logical_index = "m1102-tree";
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };

        let init_shards: Vec<IndexId> = (0..2)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("init-{i:02}"),
            })
            .collect();
        let init_centers = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
        let head_v1 = publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            logical_index,
            &schema,
            &init_shards,
            init_centers,
            vec![vec![0], vec![1]],
            Vec::new(),
            Vec::new(),
            1,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .await
        .unwrap();
        let head_key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/head");
        let (_, head_etag) = blobs
            .read_global_tree_head(&head_key)
            .await
            .unwrap()
            .unwrap();

        let large_shards: Vec<IndexId> = (0..MAX_LOGICAL_SHARDS)
            .map(|i| IndexId {
                tenant: tenant.into(),
                index: format!("s-{i:04}"),
            })
            .collect();
        let large_l0 = 64usize;
        let large_centers: Vec<Vec<f64>> = (0..large_l0)
            .map(|g| vec![g as f64, 1.0, 0.0, 0.0])
            .collect();
        let all_shards_row: Vec<usize> = (0..MAX_LOGICAL_SHARDS).collect();
        let large_routing = vec![all_shards_row; large_l0];

        // Budget admits the final compressed manifest (~60 KiB) but cannot cover the bounded
        // zstd serialization + compression workspace (~5 MiB).
        let tight_budget =
            decoded_wal_batch_budget(512 * 1024, Arc::new(Metrics::default())).unwrap();
        let err = publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            logical_index,
            &schema,
            &large_shards,
            large_centers.clone(),
            large_routing.clone(),
            Vec::new(),
            Vec::new(),
            large_l0,
            head_etag.clone(),
            None,
            Some(&tight_budget),
            None,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Error::Capacity when >1 MiB manifest encoding workspace exceeds budget: {err:?}"
        );
        assert_eq!(tight_budget.reserved_bytes(), 0);
        let (cur_bytes, _) = blobs
            .read_global_tree_head(&head_key)
            .await
            .unwrap()
            .unwrap();
        let current_head: GlobalReadTreeHead = serde_json::from_slice(&cur_bytes).unwrap();
        assert_eq!(
            current_head.tree_uuid, head_v1.tree_uuid,
            "rejected manifest serialization must not advance head"
        );

        let ok_budget =
            decoded_wal_batch_budget(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let head_v2 = publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            logical_index,
            &schema,
            &large_shards,
            large_centers,
            large_routing,
            Vec::new(),
            Vec::new(),
            large_l0,
            head_etag,
            None,
            Some(&ok_budget),
            None,
            None,
            None,
        )
        .await
        .expect("large compressible manifest must succeed once encoding workspace fits budget");
        assert_ne!(head_v2.tree_uuid, head_v1.tree_uuid);
        assert_eq!(ok_budget.reserved_bytes(), 0);
        let (upd_bytes, _) = blobs
            .read_global_tree_head(&head_key)
            .await
            .unwrap()
            .unwrap();
        let updated_head: GlobalReadTreeHead = serde_json::from_slice(&upd_bytes).unwrap();
        assert_eq!(updated_head.tree_uuid, head_v2.tree_uuid);
        let updated = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(updated.manifest.shard_count, MAX_LOGICAL_SHARDS);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m11_03_coarse_and_delta_routing_enforce_memory_budget_and_recover() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let tenant = "tenant-m11-03-coarse";
        let dim = 2usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_count = 512usize;
        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|s| IndexId {
                tenant: tenant.into(),
                index: format!("m1103-c-{s:03}"),
            })
            .collect();
        let per_shard_reps: Vec<Vec<Vec<f32>>> = (0..shard_count)
            .map(|s| {
                let angle = (s as f32) * 0.012;
                vec![
                    vec![angle.cos(), angle.sin()],
                    vec![(angle + 0.5).cos(), (angle + 0.5).sin()],
                ]
            })
            .collect();

        // 1. Full CoarseRouting: 256 KiB comfortably admits 2D reps + L0 training + centers (~92 KiB),
        //    but rejects the 512-shard x 64-group x 64-multi-assign routing workspace (>1 MiB).
        let tight_coarse_budget =
            decoded_wal_batch_budget(256 * 1024, Arc::new(Metrics::default())).unwrap();
        let coarse_err = build_and_publish_global_read_tree_with_prior_centers(
            blobs.as_ref(),
            tenant,
            "m1103-coarse",
            &schema,
            &shard_ids,
            per_shard_reps.clone(),
            Vec::new(),
            64,
            64,
            None,
            None,
            None,
            false,
            None,
            Some(&tight_coarse_budget),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(coarse_err, Error::Capacity(_)),
            "expected Error::Capacity from coarse routing workspace admission: {coarse_err:?}"
        );
        assert_eq!(tight_coarse_budget.reserved_bytes(), 0);
        assert!(
            load_global_read_tree(blobs.as_ref(), tenant, "m1103-coarse")
                .await
                .unwrap()
                .is_none()
        );

        let full_coarse_budget =
            decoded_wal_batch_budget(4 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        build_and_publish_global_read_tree_with_prior_centers(
            blobs.as_ref(),
            tenant,
            "m1103-coarse",
            &schema,
            &shard_ids,
            per_shard_reps,
            Vec::new(),
            64,
            64,
            None,
            None,
            None,
            false,
            None,
            Some(&full_coarse_budget),
            None,
        )
        .await
        .expect("coarse routing must succeed with sufficient budget");
        assert_eq!(full_coarse_budget.reserved_bytes(), 0);
        assert!(
            load_global_read_tree(blobs.as_ref(), tenant, "m1103-coarse")
                .await
                .unwrap()
                .is_some()
        );

        // 2. Incremental DeltaRouting: 64 shards x 32 L0 x 32 multi-assign at dim=2.
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let delta_tenant = "tenant-m11-03-delta";
        let principal = Principal::local(delta_tenant.into()).unwrap();
        let delta_shards: Vec<IndexId> = (0..64)
            .map(|s| IndexId {
                tenant: delta_tenant.into(),
                index: format!("m1103-d-{s:02}"),
            })
            .collect();
        for (s, shard_id) in delta_shards.iter().enumerate() {
            metadata.create_index(shard_id, &schema).await.unwrap();
            let writer = engine
                .claim_writer(&principal, shard_id, "m1103-dw")
                .await
                .unwrap();
            let angle = (s as f32) * 0.09;
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("m1103-dwal-{s}"),
                    vec![
                        Mutation::Upsert {
                            document: Document {
                                key: format!("dk-{s}-0"),
                                vector: vec![angle.cos(), angle.sin()],
                                metadata: BTreeMap::new(),
                                text: None,
                            },
                        },
                        Mutation::Upsert {
                            document: Document {
                                key: format!("dk-{s}-1"),
                                vector: vec![(angle + 0.3).cos(), (angle + 0.3).sin()],
                                metadata: BTreeMap::new(),
                                text: None,
                            },
                        },
                    ],
                )
                .await
                .unwrap();
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }
        let head1 = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            delta_tenant,
            "m1103-delta",
            &schema,
            &delta_shards,
            32,
            32,
            None,
            None,
        )
        .await
        .unwrap();

        let w0 = engine
            .claim_writer(&principal, &delta_shards[0], "m1103-dw0")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &delta_shards[0],
                &w0,
                "m1103-dwal-extra",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "dk-0-extra".into(),
                        vector: vec![-1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let snap0 = metadata.snapshot(&delta_shards[0]).await.unwrap();
        engine
            .checkpoint(
                &principal,
                &delta_shards[0],
                &w0,
                snap0.manifest.unwrap().generation,
            )
            .await
            .unwrap();

        // 36 KiB fits cached 2D reps + prior L0 centers (<20 KiB), but rejects DeltaRouting (~70 KiB).
        let tight_delta_budget =
            decoded_wal_batch_budget(36 * 1024, Arc::new(Metrics::default())).unwrap();
        let delta_err = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            delta_tenant,
            "m1103-delta",
            &schema,
            &delta_shards,
            32,
            32,
            None,
            Some(&tight_delta_budget),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(delta_err, Error::Capacity(_)),
            "expected Error::Capacity from delta routing workspace admission: {delta_err:?}"
        );
        assert_eq!(tight_delta_budget.reserved_bytes(), 0);
        let delta_head_key = format!("v1/tenants/{delta_tenant}/global-trees/m1103-delta/head");
        let (kept_bytes, _) = blobs
            .read_global_tree_head(&delta_head_key)
            .await
            .unwrap()
            .unwrap();
        let kept_head: GlobalReadTreeHead = serde_json::from_slice(&kept_bytes).unwrap();
        assert_eq!(kept_head.tree_uuid, head1.tree_uuid);

        let full_delta_budget =
            decoded_wal_batch_budget(512 * 1024, Arc::new(Metrics::default())).unwrap();
        let head2 = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            delta_tenant,
            "m1103-delta",
            &schema,
            &delta_shards,
            32,
            32,
            None,
            Some(&full_delta_budget),
        )
        .await
        .expect("delta routing must succeed once routing workspace fits budget");
        assert_ne!(head2.tree_uuid, head1.tree_uuid);
        assert_eq!(full_delta_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m12_01_incremental_routing_preallocates_exact_257_way_capacity_and_accounts_for_scratch()
     {
        let dim = 16usize;
        let g_count = 257usize;
        let eff_multi = 257usize;
        let shard_count = 260usize;

        let mut centers = Vec::with_capacity(g_count);
        for g in 0..g_count {
            let mut c = vec![0.0_f64; dim];
            c[g % dim] = 1.0 + (g / dim) as f64 * 0.05;
            centers.push(c);
        }

        let mut per_shard_reps = Vec::with_capacity(shard_count);
        for s in 0..shard_count {
            let mut v = vec![0.0_f32; dim];
            v[s % dim] = 1.0;
            per_shard_reps.push(vec![v]);
        }

        // Build prior routing where some rows hold excess capacity before delta update.
        let mut prior_routing: Vec<Vec<usize>> = (0..g_count)
            .map(|_| {
                let mut row = Vec::with_capacity(shard_count + 32);
                row.extend(0..shard_count);
                row
            })
            .collect();
        let retained_with_slack = coarse_routing_retained_bytes(&prior_routing);
        prior_routing.iter_mut().for_each(Vec::shrink_to_fit);
        assert!(
            retained_with_slack > coarse_routing_retained_bytes(&prior_routing),
            "coarse_routing_retained_bytes must charge backing Vec::capacity rather than len"
        );

        let updated = apply_delta_routing_update(
            Metric::Euclidean,
            &centers,
            &prior_routing,
            &per_shard_reps,
            &[0],
            eff_multi,
        )
        .expect("257-way delta update must succeed");
        assert_eq!(updated.len(), g_count);
        for (g, row) in updated.iter().enumerate() {
            assert_eq!(
                row.capacity(),
                row.len(),
                "updated routing group {g} must not retain unused slack capacity"
            );
            assert_eq!(row.len(), shard_count);
        }

        // Verify rank_centers_with_distances scratch & capacity accounting at 257 and 512 centers.
        for check_centers in [257usize, 512usize] {
            let mut probe_centers = Vec::with_capacity(check_centers);
            for g in 0..check_centers {
                let mut c = vec![0.0_f64; dim];
                c[g % dim] = 1.0 + (g / dim) as f64 * 0.05;
                probe_centers.push(c);
            }
            let ranked = s3v_index::rank_centers_with_distances(
                Metric::Euclidean,
                &probe_centers,
                &per_shard_reps[0][0],
                check_centers,
            );
            assert_eq!(ranked.capacity(), check_centers);
            let scratch = ranking_scratch_bytes(check_centers, check_centers, dim);
            let expected_scratch =
                (check_centers * size_of::<(usize, f64)>() + dim * size_of::<f64>()) as u64;
            assert_eq!(scratch, expected_scratch);
        }
        assert_eq!(ranking_scratch_bytes(g_count, 0, dim), 0);

        let coarse_small_dim =
            coarse_routing_workspace_bytes(shard_count, g_count, eff_multi, 2, 4);
        let coarse_large_dim =
            coarse_routing_workspace_bytes(shard_count, g_count, eff_multi, 2, 1024);
        assert_eq!(
            coarse_large_dim - coarse_small_dim,
            2 * ((1024 - 4) * size_of::<f64>()) as u64
        );

        let delta_no_clone = delta_routing_workspace_bytes(
            &prior_routing,
            &per_shard_reps,
            &[0],
            g_count,
            eff_multi,
            dim,
            false,
        );
        let delta_with_clone = delta_routing_workspace_bytes(
            &prior_routing,
            &per_shard_reps,
            &[0],
            g_count,
            eff_multi,
            dim,
            true,
        );
        assert_eq!(
            delta_with_clone - delta_no_clone,
            coarse_routing_retained_bytes(&prior_routing)
        );

        // End-to-end 257-way incremental rebuild with overlapping reps across 260 shards:
        // verify admission rejects BEFORE DeltaRouting worker execution under a tight budget
        // derived from first principles, and succeeds when raised above the threshold.
        let e2e_dim = 4usize;
        let e2e_g = 257usize;
        let e2e_multi = 257usize;
        let e2e_shards = 260usize;
        let tenant = "tenant-m12-01";
        let logical_index = "m1201-e2e";
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine =
            Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: e2e_dim,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..e2e_shards)
            .map(|s| IndexId {
                tenant: tenant.into(),
                index: format!("m1201-s{s:03}"),
            })
            .collect();
        for shard_id in &shard_ids {
            metadata.create_index(shard_id, &schema).await.unwrap();
        }
        let w0 = engine
            .claim_writer(&principal, &shard_ids[0], "m1201-w0")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &shard_ids[0],
                &w0,
                "m1201-wal-0",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "k-0".into(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shard_ids[0], &w0, 0)
            .await
            .unwrap();
        let snap0 = metadata.snapshot(&shard_ids[0]).await.unwrap();
        let digest0 = snap0.manifest.as_ref().unwrap().object.sha256.clone();

        let mut digests = Vec::with_capacity(e2e_shards);
        digests.push(digest0);
        for (s, shard_id) in shard_ids.iter().enumerate().skip(1) {
            let w = metadata.claim_writer(shard_id, "m1201-seed").await.unwrap();
            let digest = format!("{s:064x}");
            let mref = crate::model::ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: format!(
                        "v1/tenants/{tenant}/indexes/{}/checkpoints/00000000-0000-4000-8000-{s:012x}/manifest",
                        shard_id.index
                    ),
                    sha256: digest.clone(),
                    bytes: 128,
                },
            };
            metadata
                .seed_bulk_manifest(crate::metadata::SeedBulkManifestRequest {
                    id: shard_id,
                    writer: &w,
                    manifest: &mref,
                })
                .await
                .unwrap();
            digests.push(digest);
        }

        let e2e_centers: Vec<Vec<f64>> = (0..e2e_g)
            .map(|g| vec![1.0 + (g as f64) * 0.001, 0.0, 0.0, 0.0])
            .collect();
        let e2e_routing: Vec<Vec<usize>> = (0..e2e_g).map(|_| (0..e2e_shards).collect()).collect();
        let e2e_reps: Vec<Vec<Vec<f32>>> = (0..e2e_shards)
            .map(|_| vec![vec![1.0_f32, 0.0, 0.0, 0.0]])
            .collect();
        let head1 = publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            e2e_centers,
            e2e_routing,
            e2e_reps,
            digests,
            e2e_multi,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .await
        .unwrap();

        // Mutate shard 0 so the rebuild runs the 1-shard incremental DeltaRouting path.
        engine
            .apply(
                &principal,
                &shard_ids[0],
                &w0,
                "m1201-wal-1",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "k-0-extra".into(),
                        vector: vec![0.0, 1.0, 0.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(
                &principal,
                &shard_ids[0],
                &w0,
                snap0.manifest.unwrap().generation,
            )
            .await
            .unwrap();

        // Independent first-principles lower bound for simultaneous live allocations at DeltaRouting:
        // prior_routing + output_routing + unchanged_scores(259*257) + delta_triples(257) +
        // scratch + retained_reps(260) + prior_l0_centers(257).
        let retained_routing_bytes =
            e2e_g * size_of::<Vec<usize>>() + (e2e_g * e2e_shards) * size_of::<usize>();
        let unchanged_scores_bytes = e2e_shards * size_of::<Option<Vec<(u16, f64)>>>()
            + ((e2e_shards - 1) * e2e_multi) * size_of::<(u16, f64)>();
        let delta_triples_bytes = e2e_multi * size_of::<GroupShardDist>();
        let output_routing_bytes = retained_routing_bytes + e2e_multi * size_of::<usize>();
        let scratch_bytes = e2e_shards * (size_of::<bool>() + size_of::<(usize, f64)>())
            + e2e_g * (size_of::<f64>() + size_of::<usize>() + size_of::<bool>())
            + (e2e_g * size_of::<(usize, f64)>() + e2e_dim * size_of::<f64>());
        let reps_retained = e2e_shards * (e2e_dim * size_of::<f32>() + 24);
        let centers_retained = e2e_g * (e2e_dim * size_of::<f64>() + 24);
        let independent_delta_threshold = retained_routing_bytes
            + unchanged_scores_bytes
            + delta_triples_bytes
            + output_routing_bytes
            + scratch_bytes
            + reps_retained
            + centers_retained;

        let tight_budget = decoded_wal_batch_budget(
            (independent_delta_threshold - 16 * 1024) as u64,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let (entered_rx, release_tx, exited_rx) = blocking_worker_test_hooks::arm_gate(
            logical_index,
            blocking_worker_test_hooks::BlockingPhase::DeltaRouting,
        );
        let err = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            e2e_g,
            e2e_multi,
            None,
            Some(&tight_budget),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Error::Capacity before DeltaRouting worker under tight 257-way budget: {err:?}"
        );
        assert!(
            matches!(
                entered_rx.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ),
            "DeltaRouting worker must NOT execute when admission rejects delta workspace"
        );
        let _ = release_tx.send(());
        blocking_worker_test_hooks::disarm_gate(
            logical_index,
            blocking_worker_test_hooks::BlockingPhase::DeltaRouting,
        );
        drop(entered_rx);
        drop(exited_rx);
        assert_eq!(tight_budget.reserved_bytes(), 0);
        let head_key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/head");
        let (kept_head_bytes, _) = blobs
            .read_global_tree_head(&head_key)
            .await
            .unwrap()
            .unwrap();
        let kept_head: GlobalReadTreeHead = decode(&kept_head_bytes).unwrap();
        assert_eq!(kept_head.tree_uuid, head1.tree_uuid);

        let recovery_budget = decoded_wal_batch_budget(
            (independent_delta_threshold + 4 * 1024 * 1024) as u64,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let head2 = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            e2e_g,
            e2e_multi,
            None,
            Some(&recovery_budget),
        )
        .await
        .expect("257-way incremental rebuild must succeed above independent threshold");
        assert_ne!(head2.tree_uuid, head1.tree_uuid);
        assert_eq!(recovery_budget.reserved_bytes(), 0);
        let loaded = load_global_read_tree(blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .expect("rebuilt 257-way tree must reload");
        assert_eq!(loaded.manifest.coarse_shard_routing.len(), e2e_g);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m12_02_prior_manifest_decoding_enforces_budget_on_unchanged_and_incremental_rebuilds()
    {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine =
            Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
        let tenant = "tenant-m12-02";
        let logical_index = "m1202-zstd-tree";
        let principal = Principal::local(tenant.into()).unwrap();
        let dim = 4usize;
        let l0_count = 128usize;
        let multi_assign = 2usize;
        let shard_count = 2048usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|s| IndexId {
                tenant: tenant.into(),
                index: format!("m1202-s{s:04}"),
            })
            .collect();
        for shard_id in &shard_ids {
            metadata.create_index(shard_id, &schema).await.unwrap();
        }
        let w0 = engine
            .claim_writer(&principal, &shard_ids[0], "m1202-w0")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &shard_ids[0],
                &w0,
                "m1202-wal-0",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "k-0".into(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shard_ids[0], &w0, 0)
            .await
            .unwrap();
        let snap0 = metadata.snapshot(&shard_ids[0]).await.unwrap();
        let digest0 = snap0.manifest.as_ref().unwrap().object.sha256.clone();

        let mut digests = Vec::with_capacity(shard_count);
        digests.push(digest0);
        for (s, shard_id) in shard_ids.iter().enumerate().skip(1) {
            let w = metadata.claim_writer(shard_id, "m1202-seed").await.unwrap();
            let digest = format!("{s:064x}");
            let mref = crate::model::ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: format!(
                        "v1/tenants/{tenant}/indexes/{}/checkpoints/00000000-0000-4000-8000-{s:012x}/manifest",
                        shard_id.index
                    ),
                    sha256: digest.clone(),
                    bytes: 128,
                },
            };
            metadata
                .seed_bulk_manifest(crate::metadata::SeedBulkManifestRequest {
                    id: shard_id,
                    writer: &w,
                    manifest: &mref,
                })
                .await
                .unwrap();
            digests.push(digest);
        }

        let l0_centers: Vec<Vec<f64>> = (0..l0_count)
            .map(|g| {
                let angle = (g as f64) * 0.04;
                vec![angle.cos(), angle.sin(), 0.0, 0.0]
            })
            .collect();
        let coarse_shard_routing: Vec<Vec<usize>> =
            (0..l0_count).map(|_| (0..shard_count).collect()).collect();
        let raw_per_shard: Vec<Vec<Vec<f32>>> = (0..shard_count)
            .map(|s| {
                let angle = (s as f32) * 0.003;
                vec![vec![angle.cos(), angle.sin(), 0.0, 0.0]]
            })
            .collect();

        // Publish a large real tree whose manifest > 1 MiB JSON and compresses to < 256 KiB S3GM\x01.
        let head1 = publish_global_read_tree(
            blobs.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            l0_centers,
            coarse_shard_routing,
            raw_per_shard,
            digests,
            multi_assign,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .await
        .unwrap();
        let wire_manifest = blobs.get(&head1.manifest).await.unwrap();
        assert!(wire_manifest.starts_with(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC));
        assert!(
            head1.manifest.bytes < 256 * 1024,
            "compressed manifest bytes={} unexpectedly large",
            head1.manifest.bytes
        );

        // Unchanged rebuild under a budget (1 MiB) larger than compressed wire size (<256 KiB)
        // but smaller than decompression + JSON decode workspace (>6 MiB) must reject.
        let tight_prior_budget =
            decoded_wal_batch_budget(1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let noop_err = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            l0_count,
            multi_assign,
            None,
            Some(&tight_prior_budget),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(noop_err, Error::Capacity(_)),
            "expected Error::Capacity when prior S3GM\\x01 decode peak exceeds budget: {noop_err:?}"
        );
        assert_eq!(tight_prior_budget.reserved_bytes(), 0);

        // Unchanged rebuild with ample budget succeeds with no-op and releases reservation.
        let ample_noop_budget =
            decoded_wal_batch_budget(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let head_noop = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            l0_count,
            multi_assign,
            None,
            Some(&ample_noop_budget),
        )
        .await
        .unwrap();
        assert_eq!(head_noop.tree_uuid, head1.tree_uuid);
        assert_eq!(ample_noop_budget.reserved_bytes(), 0);

        // Mutate shard 0 and test 1-shard incremental rebuild under tight vs ample budget.
        engine
            .apply(
                &principal,
                &shard_ids[0],
                &w0,
                "m1202-wal-1",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "k-0-extra".into(),
                        vector: vec![0.0, 0.0, 1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(
                &principal,
                &shard_ids[0],
                &w0,
                snap0.manifest.unwrap().generation,
            )
            .await
            .unwrap();

        let delta_err = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            l0_count,
            multi_assign,
            None,
            Some(&tight_prior_budget),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(delta_err, Error::Capacity(_)),
            "expected Error::Capacity on 1-shard incremental rebuild under tight budget: {delta_err:?}"
        );
        assert_eq!(tight_prior_budget.reserved_bytes(), 0);

        let full_delta_budget =
            decoded_wal_batch_budget(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let head2 = build_and_publish_global_read_tree_with_partition_map_and_budget(
            blobs.as_ref(),
            metadata.as_ref(),
            tenant,
            logical_index,
            &schema,
            &shard_ids,
            l0_count,
            multi_assign,
            None,
            Some(&full_delta_budget),
        )
        .await
        .expect("1-shard incremental rebuild must succeed with sufficient budget");
        assert_ne!(head2.tree_uuid, head1.tree_uuid);
        assert_eq!(full_delta_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m12_04_compressed_manifest_put_retains_compacted_backing_capacity() {
        use std::sync::Mutex;

        struct ManifestPutBarrierStore {
            inner: Arc<dyn BlobStore>,
            entered_tx: Mutex<Option<tokio::sync::oneshot::Sender<usize>>>,
            release_rx: Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
        }

        #[async_trait::async_trait]
        impl BlobStore for ManifestPutBarrierStore {
            async fn put(&self, key: &str, value: Bytes) -> Result<ObjectRef> {
                if key.ends_with("/manifest") {
                    let put_len = value.len();
                    if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                        let _ = tx.send(put_len);
                    }
                    let rx = self.release_rx.lock().unwrap().take();
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                }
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
                self.inner
                    .cas_put_global_tree_head(key, bytes, expected_etag)
                    .await
            }
        }

        let shard_count = 2048usize;
        let tenant = "tenant-m12-04";
        let logical_index = "m1204-zstd";
        let dim = 4usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|s| IndexId {
                tenant: tenant.into(),
                index: format!("m1204-shard-{s:04}"),
            })
            .collect();
        let l0_count = 128usize;
        let l0_centers: Vec<Vec<f64>> = (0..l0_count)
            .map(|g| vec![(g as f64) * 0.01, 1.0, 0.0, 0.0])
            .collect();
        let coarse_shard_routing: Vec<Vec<usize>> =
            (0..l0_count).map(|_| (0..shard_count).collect()).collect();
        let raw_per_shard: Vec<Vec<Vec<f32>>> = (0..shard_count)
            .map(|_| vec![vec![1.0_f32, 0.0, 0.0, 0.0]])
            .collect();
        let shard_manifest_digests: Vec<String> =
            (0..shard_count).map(|s| format!("{s:064x}")).collect();

        // Direct encoder check: compressed output compacts from MAX_BATCH_BYTES buffer down to exact len.
        let sample_manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count,
            shard_ids: shard_ids.clone(),
            l0_count,
            l0_centers: Vec::new(),
            coarse_shard_routing: coarse_shard_routing.clone(),
            shard_manifest_digests: shard_manifest_digests.clone(),
            shard_rep_counts: vec![1; shard_count],
            shard_rep_objects: Vec::new(),
            partition_map_version: None,
            partition_map_digest: None,
            created_at_ms: 1,
        };
        let direct_budget =
            decoded_wal_batch_budget(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (encoded, direct_res) =
            encode_global_tree_manifest_budgeted(&sample_manifest, Some(&direct_budget)).unwrap();
        let direct_res = direct_res.unwrap();
        assert!(encoded.starts_with(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC));
        assert!(
            encoded.len() < 256 * 1024,
            "compressed manifest should stay well below MAX_BATCH_BYTES (len={})",
            encoded.len()
        );
        assert_eq!(direct_res.bytes(), encoded.len() as u64);
        assert_eq!(direct_budget.reserved_bytes(), encoded.len());
        drop(direct_res);
        assert_eq!(direct_budget.reserved_bytes(), 0);

        // End-to-end publish barrier: while blobs.put("/manifest", bytes) is in flight, the held
        // budget equals compacted encoded length rather than preallocated MAX_BATCH_BYTES.
        let raw_blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())).with_conditional_blobs());
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let barrier_blobs = Arc::new(ManifestPutBarrierStore {
            inner: raw_blobs.clone(),
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
        });
        let publish_budget =
            decoded_wal_batch_budget(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let publish_budget_task = publish_budget.clone();
        let publish_blobs = barrier_blobs.clone();
        let handle = tokio::spawn(async move {
            publish_global_read_tree(
                publish_blobs.as_ref(),
                tenant,
                logical_index,
                &schema,
                &shard_ids,
                l0_centers,
                coarse_shard_routing,
                raw_per_shard,
                shard_manifest_digests,
                2,
                None,
                None,
                Some(&publish_budget_task),
                None,
                None,
                None,
            )
            .await
        });

        let put_len = tokio::time::timeout(std::time::Duration::from_secs(10), entered_rx)
            .await
            .expect("manifest put must reach barrier within timeout")
            .unwrap();
        assert!(
            put_len < 256 * 1024,
            "published S3GM\\x01 manifest put length={put_len} must be compacted"
        );
        assert_eq!(
            publish_budget.reserved_bytes(),
            put_len,
            "in-flight manifest PUT reservation must match compacted backing capacity"
        );
        let budget_cap = publish_budget.capacity_bytes();
        assert!(
            publish_budget
                .try_reserve_bytes((budget_cap - put_len + 1) as u64)
                .is_err(),
            "compacted manifest PUT capacity must remain charged against competing admission"
        );
        let fit = publish_budget
            .try_reserve_bytes((budget_cap - put_len) as u64)
            .expect("budget above compacted manifest capacity must stay available at PUT barrier");
        drop(fit);
        let _ = release_tx.send(());

        let published_head = handle.await.unwrap().unwrap();
        let published_wire = raw_blobs.get(&published_head.manifest).await.unwrap();
        assert_eq!(published_wire.len(), put_len);
        assert!(published_wire.starts_with(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC));
        assert_eq!(publish_budget.reserved_bytes(), 0);
        let loaded = load_global_read_tree(raw_blobs.as_ref(), tenant, logical_index)
            .await
            .unwrap()
            .expect("published S3GM\\x01 manifest must reload cleanly");
        assert_eq!(loaded.manifest.shard_count, shard_count);
    }

    #[test]
    fn m13_02_plaintext_non_power_of_two_manifest_enforces_exact_vec_growth_and_outer_capacity() {
        let shard_count = 257usize;
        let l0_count = 512usize;
        let tenant = "tenant-m13-02";
        let logical_index = "m1302-np2";

        let mut outer_slack_routing: Vec<Vec<usize>> = Vec::with_capacity(l0_count);
        for _ in 0..shard_count {
            outer_slack_routing.push(vec![0, 1]);
        }
        let with_outer_slack = coarse_routing_retained_bytes(&outer_slack_routing);
        outer_slack_routing.shrink_to_fit();
        assert_eq!(outer_slack_routing.capacity(), shard_count);
        assert!(
            with_outer_slack > coarse_routing_retained_bytes(&outer_slack_routing),
            "coarse_routing_retained_bytes must charge outer Vec::capacity()"
        );

        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|s| IndexId {
                tenant: tenant.into(),
                index: format!("s{s}"),
            })
            .collect();
        let manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count,
            shard_ids,
            l0_count,
            l0_centers: vec![ObjectRef {
                key: format!(
                    "v1/tenants/{tenant}/global-trees/{logical_index}/uuid/l0-centers/chunk-00000"
                ),
                sha256: "a".repeat(64),
                bytes: 64,
            }],
            coarse_shard_routing: (0..l0_count).map(|_| (0..shard_count).collect()).collect(),
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            partition_map_version: None,
            partition_map_digest: None,
            created_at_ms: 1,
        };
        let encoded = encode_global_tree_manifest(&manifest).unwrap();
        assert!(
            encoded.starts_with(b"{"),
            "manifest must stay plaintext JSON"
        );
        assert!(encoded.len() < MAX_BATCH_BYTES);

        let expected_decoded_row_cap = 512usize;
        let min_routing_heap = l0_count * size_of::<Vec<usize>>()
            + l0_count * expected_decoded_row_cap * size_of::<usize>();
        let three_times_json = encoded.len() * 3;
        assert!(
            three_times_json < min_routing_heap,
            "3x JSON ({three_times_json}) must be below non-power-of-two decoded routing heap ({min_routing_heap})"
        );

        // Under the old 3x JSON heuristic this budget would admit decode before blowing past capacity.
        let mid_budget =
            decoded_wal_batch_budget(three_times_json as u64, Arc::new(Metrics::default()))
                .unwrap();
        let err = decode_global_tree_manifest_budgeted(&encoded, Some(&mid_budget)).unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Error::Capacity during exact Vec growth reservation, got {err:?}"
        );
        assert_eq!(mid_budget.reserved_bytes(), 0);

        let ample_budget =
            decoded_wal_batch_budget(4 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (decoded, res) =
            decode_global_tree_manifest_budgeted(&encoded, Some(&ample_budget)).unwrap();
        let res = res.unwrap();
        assert_eq!(decoded, manifest);
        assert_eq!(res.bytes(), global_tree_manifest_retained_bytes(&decoded));
        assert!(res.bytes() > three_times_json as u64);
        assert_eq!(ample_budget.reserved_bytes(), res.bytes() as usize);
        drop(res);
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }

    #[test]
    fn m14_01_manifest_json_string_scratch_is_bounded_and_admitted_on_plaintext_and_compressed() {
        let tenant = "tenant-m14-01";
        let logical_index = "m1401-scratch";
        let manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: "PLACEHOLDER".into(),
            logical_index: logical_index.into(),
            shard_count: 1,
            shard_ids: vec![IndexId {
                tenant: tenant.into(),
                index: "s0".into(),
            }],
            l0_count: 1,
            l0_centers: vec![ObjectRef {
                key: format!(
                    "v1/tenants/{tenant}/global-trees/{logical_index}/uuid/l0-centers/chunk-00000"
                ),
                sha256: "a".repeat(64),
                bytes: 64,
            }],
            coarse_shard_routing: vec![vec![0]],
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            partition_map_version: None,
            partition_map_digest: None,
            created_at_ms: 1,
        };
        let raw = serde_json::to_string(&manifest).unwrap();

        // 1. Escaped plaintext string (680 x \u0061 = 4,080 raw JSON bytes, 680 decoded bytes):
        // scratch bound (8 KiB) must be admitted BEFORE serde_json unescapes into its scratch buffer.
        let escaped_4k = "\\u0061".repeat(680);
        let escaped_json = raw.replace("PLACEHOLDER", &escaped_4k).into_bytes();
        assert!(escaped_json.len() < MAX_BATCH_BYTES);
        let mut expected_manifest = manifest.clone();
        expected_manifest.tenant = "a".repeat(680);
        let retained_bytes = global_tree_manifest_retained_bytes(&expected_manifest);
        let expected_scratch = json_token_scratch_bound(escaped_4k.len());
        assert_eq!(expected_scratch, 8 * 1024);

        let no_scratch_budget =
            decoded_wal_batch_budget(retained_bytes + 2048, Arc::new(Metrics::default())).unwrap();
        let err = decode_global_tree_manifest_budgeted(&escaped_json, Some(&no_scratch_budget))
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "escaped string scratch exceeding budget must fail before deserialization: {err:?}"
        );
        assert_eq!(no_scratch_budget.reserved_bytes(), 0);

        let ample_plain_budget = decoded_wal_batch_budget(
            retained_bytes + expected_scratch + 4096,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let (decoded, res) =
            decode_global_tree_manifest_budgeted(&escaped_json, Some(&ample_plain_budget)).unwrap();
        let res = res.unwrap();
        assert_eq!(decoded.tenant, expected_manifest.tenant);
        assert_eq!(res.bytes(), global_tree_manifest_retained_bytes(&decoded));
        assert_eq!(ample_plain_budget.reserved_bytes(), res.bytes() as usize);
        drop(res);
        assert_eq!(ample_plain_budget.reserved_bytes(), 0);

        // 2. Oversized plaintext escaped string (> MAX_MANIFEST_JSON_STRING_BYTES) fails closed cleanly.
        let oversized_escaped = "\\u0061".repeat(3000);
        let oversized_plain = raw.replace("PLACEHOLDER", &oversized_escaped).into_bytes();
        assert!(oversized_plain.len() < MAX_BATCH_BYTES);
        let ample_reject_budget =
            decoded_wal_batch_budget(4 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let err =
            decode_global_tree_manifest_budgeted(&oversized_plain, Some(&ample_reject_budget))
                .unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(_)),
            "oversized plaintext JSON string must fail with Corrupt, got {err:?}"
        );
        assert_eq!(ample_reject_budget.reserved_bytes(), 0);

        // 3. Multi-MiB compressed string inside S3GM\x01:
        //    - Tight budget (< decoder workspace) rejects with Capacity before allocating Decoder.
        //    - Ample budget aborts mid-stream at MAX_MANIFEST_JSON_STRING_BYTES with Corrupt.
        let multi_mib_json = format!(
            "{{\"format_version\":1,\"tenant\":\"{}\"}}",
            "a".repeat(2 * 1024 * 1024)
        );
        let compressed_big =
            zstd::bulk::compress(multi_mib_json.as_bytes(), GLOBAL_TREE_MANIFEST_ZSTD_LEVEL)
                .unwrap();
        let mut framed_big = Vec::new();
        framed_big.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        framed_big.extend_from_slice(&(multi_mib_json.len() as u32).to_le_bytes());
        framed_big.extend_from_slice(&compressed_big);
        assert!(framed_big.len() < 64 * 1024);

        let sub_workspace_budget =
            decoded_wal_batch_budget(2 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let cap_err =
            decode_global_tree_manifest_budgeted(&framed_big, Some(&sub_workspace_budget))
                .unwrap_err();
        assert!(
            matches!(cap_err, Error::Capacity(_)),
            "compressed decode below workspace budget must return Capacity: {cap_err:?}"
        );
        assert_eq!(sub_workspace_budget.reserved_bytes(), 0);

        let large_zstd_budget =
            decoded_wal_batch_budget(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let corrupt_err =
            decode_global_tree_manifest_budgeted(&framed_big, Some(&large_zstd_budget))
                .unwrap_err();
        assert!(
            matches!(corrupt_err, Error::Corrupt(_)),
            "streaming 2 MiB JSON string must be aborted mid-stream at 8 KiB limit: {corrupt_err:?}"
        );
        assert_eq!(large_zstd_budget.reserved_bytes(), 0);
    }

    #[test]
    fn m14_02_zstd_manifest_decoder_enforces_window_log_max_and_full_streaming_workspace() {
        let shard_count = 2048usize;
        let l0_count = 256usize;
        let tenant = "tenant-m14-02";
        let logical_index = "m1402-zstd";
        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|s| IndexId {
                tenant: tenant.into(),
                index: format!("m1402-shard-{s:04}"),
            })
            .collect();
        let large_manifest = GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count,
            shard_ids,
            l0_count,
            l0_centers: vec![ObjectRef {
                key: format!(
                    "v1/tenants/{tenant}/global-trees/{logical_index}/uuid/l0-centers/chunk-00000"
                ),
                sha256: "a".repeat(64),
                bytes: 64,
            }],
            coarse_shard_routing: (0..l0_count).map(|_| (0..shard_count).collect()).collect(),
            shard_manifest_digests: (0..shard_count).map(|s| format!("{s:064x}")).collect(),
            shard_rep_counts: vec![1; shard_count],
            shard_rep_objects: vec![ObjectRef {
                key: format!(
                    "v1/tenants/{tenant}/global-trees/{logical_index}/uuid/shard-reps/chunk-00000"
                ),
                sha256: "b".repeat(64),
                bytes: 64,
            }],
            partition_map_version: None,
            partition_map_digest: None,
            created_at_ms: 1,
        };
        let raw_json = serde_json::to_vec(&large_manifest).unwrap();
        assert!(
            raw_json.len() > (1usize << GLOBAL_TREE_MANIFEST_ZSTD_WINDOW_LOG),
            "test manifest JSON ({}) must exceed 2 MiB to trigger larger zstd window when unlocked",
            raw_json.len()
        );

        // 1. Compress with window_log = 22 (4 MiB > 21): decoder.window_log_max(21) must reject cleanly.
        let mut oversized_win_framed = Vec::new();
        oversized_win_framed.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        oversized_win_framed.extend_from_slice(&(raw_json.len() as u32).to_le_bytes());
        let mut big_win_enc = zstd::stream::write::Encoder::new(
            oversized_win_framed,
            GLOBAL_TREE_MANIFEST_ZSTD_LEVEL,
        )
        .unwrap();
        big_win_enc
            .set_pledged_src_size(Some(raw_json.len() as u64))
            .unwrap();
        big_win_enc
            .window_log(GLOBAL_TREE_MANIFEST_ZSTD_WINDOW_LOG + 1)
            .unwrap();
        std::io::Write::write_all(&mut big_win_enc, &raw_json).unwrap();
        let oversized_win_bytes = big_win_enc.finish().unwrap();
        assert!(oversized_win_bytes.len() < MAX_BATCH_BYTES);

        let check_budget =
            decoded_wal_batch_budget(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let win_err =
            decode_global_tree_manifest_budgeted(&oversized_win_bytes, Some(&check_budget))
                .unwrap_err();
        assert!(
            matches!(win_err, Error::Corrupt(_)),
            "window_log > 21 must fail closed with Corrupt, got {win_err:?}"
        );
        assert_eq!(check_budget.reserved_bytes(), 0);

        // 2. Encode with production encoder (window_log = 21) and verify full streaming workspace peak:
        //    retained + 2 MiB (too small for 3 MiB+ streaming workspace) must fail with Capacity,
        //    while retained + 4 MiB succeeds and releases streaming workspace down to exact retained.
        let (encoded, _) = encode_global_tree_manifest_budgeted(&large_manifest, None).unwrap();
        assert!(encoded.starts_with(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC));

        let unbudgeted = decode_global_tree_manifest(&encoded).unwrap();
        let retained_bytes = global_tree_manifest_retained_bytes(&unbudgeted);

        let sub_3mib_budget =
            decoded_wal_batch_budget(2_500_000, Arc::new(Metrics::default())).unwrap();
        let err_initial =
            decode_global_tree_manifest_budgeted(&encoded, Some(&sub_3mib_budget)).unwrap_err();
        assert!(
            matches!(err_initial, Error::Capacity(_)),
            "2.5 MiB budget below ZSTD_MANIFEST_DECOMPRESS_WORKSPACE_BYTES must fail: {err_initial:?}"
        );
        assert_eq!(sub_3mib_budget.reserved_bytes(), 0);

        let sub_peak_budget = decoded_wal_batch_budget(
            retained_bytes + (2 * 1024 * 1024),
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let err_peak =
            decode_global_tree_manifest_budgeted(&encoded, Some(&sub_peak_budget)).unwrap_err();
        assert!(
            matches!(err_peak, Error::Capacity(_)),
            "retained + 2 MiB budget must reject full 3 MiB+ streaming workspace peak: {err_peak:?}"
        );
        assert_eq!(sub_peak_budget.reserved_bytes(), 0);

        let ample_budget = decoded_wal_batch_budget(
            retained_bytes + ZSTD_MANIFEST_DECOMPRESS_WORKSPACE_BYTES + 1024 * 1024,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let (decoded, res) =
            decode_global_tree_manifest_budgeted(&encoded, Some(&ample_budget)).unwrap();
        let res = res.unwrap();
        assert_eq!(decoded, large_manifest);
        assert_eq!(res.bytes(), retained_bytes);
        assert_eq!(ample_budget.reserved_bytes(), retained_bytes as usize);
        drop(res);
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }

    #[test]
    fn m15_01_manifest_json_numeric_tokens_are_bounded_on_plaintext_and_compressed() {
        let oversized_num = "9".repeat(128);
        let plain_num_json = format!(
            "{{\"format_version\":1,\"tenant\":\"t\",\"logical_index\":\"i\",\"shard_count\":{oversized_num}}}"
        );
        assert!(plain_num_json.len() < MAX_BATCH_BYTES);
        let plain_budget =
            decoded_wal_batch_budget(4 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let err =
            decode_global_tree_manifest_budgeted(plain_num_json.as_bytes(), Some(&plain_budget))
                .unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(_)),
            "128-digit plaintext JSON number must fail with Corrupt, got {err:?}"
        );
        assert_eq!(plain_budget.reserved_bytes(), 0);

        let multi_mib_num = "9".repeat(2 * 1024 * 1024);
        let compressed_num_json =
            format!("{{\"shard_count\":{multi_mib_num},\"format_version\":1}}");
        let compressed = zstd::bulk::compress(
            compressed_num_json.as_bytes(),
            GLOBAL_TREE_MANIFEST_ZSTD_LEVEL,
        )
        .unwrap();
        let mut framed = Vec::new();
        framed.extend_from_slice(GLOBAL_TREE_MANIFEST_ZSTD_MAGIC);
        framed.extend_from_slice(&(compressed_num_json.len() as u32).to_le_bytes());
        framed.extend_from_slice(&compressed);
        assert!(framed.len() < 64 * 1024);

        let sub_workspace_budget =
            decoded_wal_batch_budget(2 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let cap_err =
            decode_global_tree_manifest_budgeted(&framed, Some(&sub_workspace_budget)).unwrap_err();
        assert!(
            matches!(cap_err, Error::Capacity(_)),
            "expected Capacity before Decoder under 2 MiB budget, got {cap_err:?}"
        );
        assert_eq!(sub_workspace_budget.reserved_bytes(), 0);

        let ample_budget =
            decoded_wal_batch_budget(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let corrupt_err =
            decode_global_tree_manifest_budgeted(&framed, Some(&ample_budget)).unwrap_err();
        assert!(
            matches!(corrupt_err, Error::Corrupt(_)),
            "2 MiB compressed JSON number must abort mid-stream at 64 digits with Corrupt: {corrupt_err:?}"
        );
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }

    #[test]
    fn m15_02_unterminated_plaintext_escaped_string_rejected_before_scratch_allocation() {
        let escaped_4k = "\\u0061".repeat(680);
        let truncated_plain = format!("{{\"format_version\":1,\"tenant\":\"{escaped_4k}");
        assert!(truncated_plain.len() < MAX_BATCH_BYTES);

        for budget_bytes in [256u64, 1024 * 1024u64] {
            let budget =
                decoded_wal_batch_budget(budget_bytes, Arc::new(Metrics::default())).unwrap();
            let err =
                decode_global_tree_manifest_budgeted(truncated_plain.as_bytes(), Some(&budget))
                    .unwrap_err();
            assert!(
                matches!(err, Error::Corrupt(_)),
                "unterminated escaped string under budget={budget_bytes} must reject with Corrupt, got {err:?}"
            );
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m15_03_wal_sampling_decode_enforces_budget_on_metadata_heavy_batches() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let tenant = "tenant-m15-03";
        let principal = Principal::local(tenant.into()).unwrap();
        let dim = 4usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: tenant.into(),
            index: "m1503-s0".into(),
        };
        metadata.create_index(&shard_id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &shard_id, "m1503-w")
            .await
            .unwrap();

        let mut docs_mutations = Vec::with_capacity(128);
        for i in 0..128usize {
            let mut meta = BTreeMap::new();
            for m in 0..s3v_format::MAX_METADATA_FIELDS {
                meta.insert(format!("f{m:02}"), serde_json::json!(i as i64));
            }
            let mut vec = vec![0.0_f32; dim];
            vec[i % dim] = 1.0;
            docs_mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("k-{i:03}"),
                    vector: vec,
                    metadata: meta,
                    text: Some("t".into()),
                },
            });
        }
        engine
            .apply(
                &principal,
                &shard_id,
                &writer,
                "m1503-wal-0",
                docs_mutations,
            )
            .await
            .unwrap();

        let snapshot = metadata.snapshot(&shard_id).await.unwrap();
        assert_eq!(snapshot.wal.len(), 1);
        let wire_bytes = snapshot.wal[0].object.bytes;

        // Wire payload + 1x decode allocation (the old budget) fits comfortably inside
        // `wire_bytes * 2 + 4096`, whereas full BTreeMap + serde_json::Value + Document graph
        // allocations far exceed it and must fail with Error::Capacity.
        let tight_budget = decoded_wal_batch_budget(
            wire_bytes.saturating_mul(2).saturating_add(4096),
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let err = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &tight_budget,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "metadata-heavy WAL batch must reject under wire-only decode budget: {err:?}"
        );
        assert_eq!(tight_budget.reserved_bytes(), 0);

        let ample_budget =
            decoded_wal_batch_budget(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (reps, res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(reps.len(), MAX_SAMPLES_PER_SHARD);
        assert_eq!(res.bytes(), vecs_retained_bytes(&reps));
        assert_eq!(ample_budget.reserved_bytes(), res.bytes() as usize);
        drop(res);
        assert_eq!(ample_budget.reserved_bytes(), 0);

        // Slot-framed SlotRecord::Data and fence rejection parity check.
        let raw_payload = blobs.get(&snapshot.wal[0].object).await.unwrap();
        let orig_batch =
            s3v_query::decode_wal_payload(&shard_id, &schema, &snapshot.wal[0], &raw_payload)
                .unwrap();
        let slot_key = s3v_format::layout::slot_key(&shard_id, 1).unwrap();
        let mut slot_ref = snapshot.wal[0].clone();
        slot_ref.slot = Some(1);
        slot_ref.object.key = slot_key.clone();
        slot_ref.token.first_sequence = 1;
        slot_ref.token.last_sequence = orig_batch.mutations.len() as u64;
        let slot_record = s3v_proto::SlotRecord::Data(s3v_proto::SlotData {
            plan: s3v_proto::SlotPlan {
                header: s3v_proto::SlotHeader {
                    slot_format_version: s3v_proto::SLOT_FORMAT_VERSION,
                    index: shard_id.clone(),
                    slot: 1,
                    kind: s3v_proto::SlotKind::Data,
                    epoch: 1,
                    owner: "m1503-w".into(),
                    attempt_id: uuid::Uuid::new_v4().to_string(),
                },
                schema_version: schema.version,
                request_id: slot_ref.request_id.clone(),
                batch_digest: slot_ref.digest.clone(),
                token: slot_ref.token.clone(),
            },
            batch: orig_batch.clone(),
        });
        let slot_wire = s3v_format::slot::encode_slot(&slot_record, &shard_id, &schema).unwrap();

        let tight_slot_budget = decoded_wal_batch_budget(
            (slot_wire.len() as u64) * 2 + 4096,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let slot_err = decode_wal_payload_budgeted(
            &shard_id,
            &schema,
            &slot_ref,
            &slot_wire,
            &tight_slot_budget,
        )
        .unwrap_err();
        assert!(
            matches!(slot_err, Error::Capacity(_)),
            "metadata-heavy slot WAL batch must reject under wire-only budget: {slot_err:?}"
        );
        assert_eq!(tight_slot_budget.reserved_bytes(), 0);

        let (decoded_slot_batch, slot_res) =
            decode_wal_payload_budgeted(&shard_id, &schema, &slot_ref, &slot_wire, &ample_budget)
                .unwrap();
        assert_eq!(decoded_slot_batch, orig_batch);
        drop(slot_res);
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m16_01_wal_vector_capacity_and_outer_collection_capacity_are_charged_consistently() {
        let dim = 2049usize;
        let logical_vec_bytes = (dim * size_of::<f32>()) as u64;
        let mut slack_vec = Vec::with_capacity(4096);
        slack_vec.resize(dim, 1.0_f32);
        let mut slack_key = String::with_capacity(128);
        slack_key.push('k');
        assert!(sampled_vector_bytes(&slack_vec) >= 4096 * size_of::<f32>() as u64);
        assert!(sampled_vector_bytes(&slack_vec) > logical_vec_bytes);
        assert!(wal_upsert_entry_bytes(&slack_key, &slack_vec) > logical_vec_bytes + 128);
        assert!(wal_delete_entry_bytes(&slack_key) >= 128);

        let mut slack_outer: Vec<Vec<f32>> = Vec::with_capacity(64);
        slack_outer.push(vec![1.0_f32; dim]);
        let with_outer_slack = vecs_retained_bytes(&slack_outer);
        slack_outer.shrink_to_fit();
        assert!(
            with_outer_slack > vecs_retained_bytes(&slack_outer),
            "vecs_retained_bytes must charge outer Vec::capacity()"
        );

        // End-to-end 2049-dim WAL batches across both original and slot-framed formats:
        // BudgetedVecSeed doubles capacity from 2048 -> 4096 floats (16,384 B vs 8,196 B logical).
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let tenant = "tenant-m16-01";
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: tenant.into(),
            index: "m1601-s0".into(),
        };
        metadata.create_index(&shard_id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &shard_id, "m1601-w")
            .await
            .unwrap();

        let doc_count = 16usize;
        let mut mutations = Vec::with_capacity(doc_count);
        for i in 0..doc_count {
            let mut vec = vec![0.0_f32; dim];
            vec[i % dim] = 1.0;
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("k-{i:02}"),
                    vector: vec,
                    metadata: BTreeMap::new(),
                    text: None,
                },
            });
        }
        engine
            .apply(&principal, &shard_id, &writer, "m1601-wal-0", mutations)
            .await
            .unwrap();

        let snapshot = metadata.snapshot(&shard_id).await.unwrap();
        let logical_total = (doc_count as u64) * logical_vec_bytes; // ~131 KiB
        let allocated_total = (doc_count as u64) * (4096 * size_of::<f32>() as u64); // 262 KiB
        assert!(logical_total < allocated_total);

        let wire_payload = blobs.get(&snapshot.wal[0].object).await.unwrap();
        // Budget sits between logical vector bytes and geometric allocated vector capacity.
        let mid_budget_bytes = logical_total + 64 * 1024;
        assert!(mid_budget_bytes < allocated_total);

        let tight_orig_budget =
            decoded_wal_batch_budget(mid_budget_bytes, Arc::new(Metrics::default())).unwrap();
        let orig_err = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &tight_orig_budget,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(orig_err, Error::Capacity(_)),
            "expected Error::Capacity between logical len and allocated Vec::capacity: {orig_err:?}"
        );
        assert_eq!(tight_orig_budget.reserved_bytes(), 0);

        let ample_budget =
            decoded_wal_batch_budget(4 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (reps, res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(reps.len(), doc_count);
        assert_eq!(res.bytes(), vecs_retained_bytes(&reps));
        assert!(
            res.bytes() >= allocated_total,
            "retained reservation ({}) must reflect geometric capacity (>= {allocated_total})",
            res.bytes()
        );
        drop(res);
        assert_eq!(ample_budget.reserved_bytes(), 0);

        // Repeat on slot-framed WAL format.
        let orig_batch =
            s3v_query::decode_wal_payload(&shard_id, &schema, &snapshot.wal[0], &wire_payload)
                .unwrap();
        let slot_key = s3v_format::layout::slot_key(&shard_id, 1).unwrap();
        let mut slot_ref = snapshot.wal[0].clone();
        slot_ref.slot = Some(1);
        slot_ref.object.key = slot_key;
        slot_ref.token.first_sequence = 1;
        slot_ref.token.last_sequence = orig_batch.mutations.len() as u64;
        let slot_record = s3v_proto::SlotRecord::Data(s3v_proto::SlotData {
            plan: s3v_proto::SlotPlan {
                header: s3v_proto::SlotHeader {
                    slot_format_version: s3v_proto::SLOT_FORMAT_VERSION,
                    index: shard_id.clone(),
                    slot: 1,
                    kind: s3v_proto::SlotKind::Data,
                    epoch: 1,
                    owner: "m1601-w".into(),
                    attempt_id: uuid::Uuid::new_v4().to_string(),
                },
                schema_version: schema.version,
                request_id: slot_ref.request_id.clone(),
                batch_digest: slot_ref.digest.clone(),
                token: slot_ref.token.clone(),
            },
            batch: orig_batch,
        });
        let slot_wire = s3v_format::slot::encode_slot(&slot_record, &shard_id, &schema).unwrap();
        let stored_slot_ref = blobs.put(&slot_ref.object.key, slot_wire).await.unwrap();
        slot_ref.object = stored_slot_ref;

        let tight_slot_budget =
            decoded_wal_batch_budget(mid_budget_bytes, Arc::new(Metrics::default())).unwrap();
        let slot_err = replay_wal_sampling_overlay(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &[&slot_ref],
            None,
            false,
            &tight_slot_budget,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(slot_err, Error::Capacity(_)),
            "expected Error::Capacity on slot WAL between logical len and allocated capacity: {slot_err:?}"
        );
        assert_eq!(tight_slot_budget.reserved_bytes(), 0);

        let (slot_upserts, _, slot_overlay_res) = replay_wal_sampling_overlay(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &[&slot_ref],
            None,
            false,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(slot_upserts.len(), doc_count);
        assert!(slot_overlay_res.bytes() >= allocated_total);
        drop(slot_overlay_res);
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m16_02_tree_manifest_directory_hydration_enforces_shared_budget() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let tenant = "tenant-m16-02";
        let dim = 4usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: tenant.into(),
            index: "m1602-s0".into(),
        };
        metadata.create_index(&shard_id, &schema).await.unwrap();
        let writer = metadata.claim_writer(&shard_id, "m1602-w").await.unwrap();

        let ckpt_id = "00000000-0000-4000-8000-000000000162";
        let prefix = format!(
            "v1/tenants/{tenant}/indexes/{}/checkpoints/{ckpt_id}",
            shard_id.index
        );

        let mut record_dir = Vec::new();
        let mut key_seq = 0usize;
        for dir_idx in 0..4usize {
            let mut pages = Vec::new();
            let mut ranges = Vec::new();
            let mut watermarks = Vec::new();
            for page_idx in 0..16usize {
                let first_k = format!("k-{key_seq:05}");
                key_seq += 1;
                let last_k = format!("k-{key_seq:05}");
                key_seq += 1;
                let page_key = format!("{prefix}/packed-records/{}", dir_idx * 16 + page_idx);
                let page_ref = ObjectRef {
                    key: page_key,
                    sha256: "a".repeat(64),
                    bytes: 1024,
                };
                pages.push(page_ref);
                ranges.push(s3v_format::checkpoint::RecordPageRange::new(
                    first_k, last_k, 1024,
                ));
                watermarks.push(1);
            }
            let first_key = ranges.first().unwrap().first().to_string();
            let last_key = ranges.last().unwrap().last().to_string();
            let chunk = crate::checkpoint::tree_manifest::RecordDirChunk {
                pages,
                ranges,
                watermarks,
            };
            let chunk_bytes = Bytes::from(serde_json::to_vec(&chunk).unwrap());
            let chunk_ref = blobs
                .put(&format!("{prefix}/record-dir/{dir_idx}"), chunk_bytes)
                .await
                .unwrap();
            record_dir.push(crate::checkpoint::tree_manifest::RecordDirChunkRef {
                object: chunk_ref,
                page_count: 16,
                first_key,
                last_key,
                plaintext_bytes: 16 * 1024,
            });
        }

        let mut centroid_dir = Vec::new();
        for cdir_idx in 0..2usize {
            let mut clusters = Vec::new();
            for c_idx in 0..32usize {
                let mut page_refs = Vec::new();
                for p in 0..4usize {
                    let post_ref = ObjectRef {
                        key: format!("{prefix}/packed-centroids/{}/{p}", cdir_idx * 32 + c_idx),
                        sha256: "b".repeat(64),
                        bytes: 256,
                    };
                    page_refs.push(post_ref);
                }
                clusters.push(crate::checkpoint::centroid_blocks::Cluster {
                    center: vec![1.0, (c_idx as f64) * 0.01, 0.0, 0.0],
                    pages: page_refs,
                    encoding: None,
                    rerank_pages: Vec::new(),
                    filter_terms: None,
                    filter_hints: None,
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                });
            }
            let cchunk = crate::checkpoint::tree_manifest::CentroidDirChunk { clusters };
            let cchunk_bytes = Bytes::from(serde_json::to_vec(&cchunk).unwrap());
            let cchunk_ref = blobs
                .put(&format!("{prefix}/centroid-dir/{cdir_idx}"), cchunk_bytes)
                .await
                .unwrap();
            centroid_dir.push(cchunk_ref);
        }

        let root = Checkpoint {
            format_version: crate::checkpoint::TREE_MANIFEST_VERSION,
            index: shard_id.clone(),
            schema: schema.clone(),
            indexed_through: 1,
            records_pages: Vec::new(),
            record_page_ranges: None,
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: None,
            lexical_pack: None,
            record_directory: Some(record_dir),
            centroid_directory: Some(centroid_dir),
            lexical_packs: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
        };
        let root_bytes = Bytes::from(serde_json::to_vec(&root).unwrap());
        assert!(
            root_bytes.len() < 4 * 1024,
            "root manifest should be small (<4 KiB)"
        );
        let root_ref = blobs
            .put(&format!("{prefix}/manifest"), root_bytes.clone())
            .await
            .unwrap();

        let manifest_ref = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 1,
            object: root_ref.clone(),
        };
        metadata
            .seed_bulk_manifest(crate::metadata::SeedBulkManifestRequest {
                id: &shard_id,
                writer: &writer,
                manifest: &manifest_ref,
            })
            .await
            .unwrap();
        let snapshot = metadata.snapshot(&shard_id).await.unwrap();

        // 16 KiB comfortably fits the <4 KiB root manifest (even 4x), but rejects aggregate
        // record+centroid directory chunk hydration (>50 KiB).
        let tight_dir_budget = decoded_wal_batch_budget(
            (root_bytes.len() as u64).saturating_mul(10).max(16 * 1024),
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let err = match read_manifest_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            1,
            &root_ref,
            true,
            &tight_dir_budget,
        )
        .await
        {
            Ok(_) => {
                panic!("expected Error::Capacity when tree directory hydration exceeds budget")
            }
            Err(err) => err,
        };
        assert!(matches!(err, Error::Capacity(_)), "got {err:?}");
        assert_eq!(tight_dir_budget.reserved_bytes(), 0);

        let snap_err = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &tight_dir_budget,
        )
        .await
        .unwrap_err();
        assert!(matches!(snap_err, Error::Capacity(_)), "got {snap_err:?}");
        assert_eq!(tight_dir_budget.reserved_bytes(), 0);

        let ample_budget =
            decoded_wal_batch_budget(4 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (hydrated, res) = read_manifest_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            1,
            &root_ref,
            true,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(hydrated.records_pages.len(), 64);
        assert_eq!(hydrated.centroids.as_ref().unwrap().len(), 64);
        assert!(res.bytes() > 16 * 1024);
        drop(res);
        assert_eq!(ample_budget.reserved_bytes(), 0);

        let (reps, snap_res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(reps.len(), MAX_SAMPLES_PER_SHARD);
        assert_eq!(snap_res.bytes(), vecs_retained_bytes(&reps));
        drop(snap_res);
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m16_03_record_page_sampling_enforces_decoded_workspace_for_canonical_and_packed_pages()
    {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let tenant = "tenant-m16-03";
        let principal = Principal::local(tenant.into()).unwrap();
        let dim = 4usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let canon_shard = IndexId {
            tenant: tenant.into(),
            index: "m1603-canon".into(),
        };
        metadata.create_index(&canon_shard, &schema).await.unwrap();
        let w_canon = engine
            .claim_writer(&principal, &canon_shard, "m1603-w")
            .await
            .unwrap();

        let doc_count = 128usize;
        let mut mutations = Vec::with_capacity(doc_count);
        let mut versioned_docs = Vec::with_capacity(doc_count);
        for i in 0..doc_count {
            let mut meta = BTreeMap::new();
            for m in 0..s3v_format::MAX_METADATA_FIELDS {
                meta.insert(format!("m{m:02}"), serde_json::json!(i as i64));
            }
            let mut vec = vec![0.0_f32; dim];
            vec[i % dim] = 1.0;
            let doc = Document {
                key: format!("doc-{i:03}"),
                vector: vec,
                metadata: meta,
                text: Some("x".into()),
            };
            versioned_docs.push(crate::model::VersionedDocument {
                sequence: (i + 1) as u64,
                document: doc.clone(),
            });
            mutations.push(Mutation::Upsert { document: doc });
        }
        engine
            .apply(&principal, &canon_shard, &w_canon, "m1603-wal", mutations)
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &canon_shard, &w_canon, 0)
            .await
            .unwrap();
        let canon_snap = metadata.snapshot(&canon_shard).await.unwrap();
        let canon_manifest_ref = canon_snap.manifest.as_ref().unwrap();
        let canon_cp = read_manifest(
            blobs.as_ref(),
            &canon_shard,
            &schema,
            canon_manifest_ref.indexed_through,
            &canon_manifest_ref.object,
        )
        .await
        .unwrap();
        assert_eq!(canon_cp.records_pages.len(), 1);
        let canon_page_bytes = canon_cp.records_pages[0].bytes;

        // Wire-only budget fits manifest + page wire payload x 2, but rejects full decoded BTreeMap
        // + VersionedDocument record workspace.
        let tight_canon_budget = decoded_wal_batch_budget(
            canon_manifest_ref.object.bytes * 4 + canon_page_bytes * 2 + 4096,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let canon_err = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &canon_shard,
            0,
            &schema,
            &canon_snap,
            None,
            &tight_canon_budget,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(canon_err, Error::Capacity(_)),
            "canonical record page sampling must reject under wire-only budget: {canon_err:?}"
        );
        assert_eq!(tight_canon_budget.reserved_bytes(), 0);

        let ample_budget =
            decoded_wal_batch_budget(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (canon_reps, canon_res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &canon_shard,
            0,
            &schema,
            &canon_snap,
            None,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(canon_reps.len(), MAX_SAMPLES_PER_SHARD);
        assert_eq!(canon_res.bytes(), vecs_retained_bytes(&canon_reps));
        drop(canon_res);
        assert_eq!(ample_budget.reserved_bytes(), 0);

        // Packed record-page fixture with identical metadata-heavy documents.
        let packed_shard = IndexId {
            tenant: tenant.into(),
            index: "m1603-packed".into(),
        };
        metadata.create_index(&packed_shard, &schema).await.unwrap();
        let w_packed = metadata
            .claim_writer(&packed_shard, "m1603-pw")
            .await
            .unwrap();
        let packed_ckpt_id = "00000000-0000-4000-8000-000000000163";
        let packed_prefix = format!(
            "v1/tenants/{tenant}/indexes/{}/checkpoints/{packed_ckpt_id}",
            packed_shard.index
        );
        let encoded_packed = crate::checkpoint::packed_vectors::encode_pages_with_limit(
            &packed_shard,
            &schema,
            doc_count as u64,
            &versioned_docs,
            MAX_BATCH_BYTES,
        )
        .unwrap();
        assert_eq!(encoded_packed.len(), 1);
        let (packed_body, packed_range) = encoded_packed.into_iter().next().unwrap();
        let packed_page_ref = blobs
            .put(&format!("{packed_prefix}/packed-records/0"), packed_body)
            .await
            .unwrap();
        let packed_cp = Checkpoint {
            format_version: crate::checkpoint::FILTERED_PACKED_MANIFEST_VERSION,
            index: packed_shard.clone(),
            schema: schema.clone(),
            indexed_through: doc_count as u64,
            records_pages: vec![packed_page_ref.clone()],
            record_page_ranges: Some(vec![packed_range]),
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: Some(vec![doc_count as u64]),
            lexical_pack: None,
            record_directory: None,
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
        };
        let packed_cp_ref = blobs
            .put(
                &format!("{packed_prefix}/manifest"),
                Bytes::from(serde_json::to_vec(&packed_cp).unwrap()),
            )
            .await
            .unwrap();
        metadata
            .seed_bulk_manifest(crate::metadata::SeedBulkManifestRequest {
                id: &packed_shard,
                writer: &w_packed,
                manifest: &crate::model::ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: doc_count as u64,
                    object: packed_cp_ref.clone(),
                },
            })
            .await
            .unwrap();
        let packed_snap = metadata.snapshot(&packed_shard).await.unwrap();

        let tight_packed_budget = decoded_wal_batch_budget(
            packed_cp_ref.bytes * 4 + packed_page_ref.bytes * 2 + 4096,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let packed_err = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &packed_shard,
            0,
            &schema,
            &packed_snap,
            None,
            &tight_packed_budget,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(packed_err, Error::Capacity(_)),
            "packed record page sampling must reject under wire-only budget: {packed_err:?}"
        );
        assert_eq!(tight_packed_budget.reserved_bytes(), 0);

        let (packed_reps, packed_res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &packed_shard,
            0,
            &schema,
            &packed_snap,
            None,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(packed_reps.len(), MAX_SAMPLES_PER_SHARD);
        assert_eq!(packed_res.bytes(), vecs_retained_bytes(&packed_reps));
        drop(packed_res);
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }

    #[test]
    fn l16_01_json_token_limiter_and_frame_reader_enforce_numeric_and_string_boundaries() {
        struct ChunkedBytesReader<'a> {
            bytes: &'a [u8],
            pos: usize,
            chunk_size: usize,
        }

        impl Read for ChunkedBytesReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.bytes.len() {
                    return Ok(0);
                }
                let take = (self.bytes.len() - self.pos)
                    .min(self.chunk_size)
                    .min(buf.len());
                buf[..take].copy_from_slice(&self.bytes[self.pos..self.pos + take]);
                self.pos += take;
                Ok(take)
            }
        }

        // 1. Exact 64-byte numeric token accepted; 65-byte rejected.
        let num_64 = "9".repeat(64);
        let ok_64 = format!("{{\"a\":{num_64}}}");
        assert_eq!(scan_max_json_token_bytes(ok_64.as_bytes()).unwrap(), 64);

        let num_65 = "9".repeat(65);
        let err_65 = format!("{{\"a\":{num_65}}}");
        assert!(matches!(
            scan_max_json_token_bytes(err_65.as_bytes()),
            Err(Error::Corrupt(_))
        ));

        // 2. Decimal & exponent characters (-, +, ., e, E) at 64 accepted, 65 rejected.
        let dec_exp_64 = format!("-1.{}e+0", "2".repeat(58));
        assert_eq!(dec_exp_64.len(), 64);
        assert_eq!(
            scan_max_json_token_bytes(format!("{{\"n\":{dec_exp_64}}}").as_bytes()).unwrap(),
            64
        );
        let dec_exp_65 = format!("-1.{}e+0", "2".repeat(59));
        assert_eq!(dec_exp_65.len(), 65);
        assert!(matches!(
            scan_max_json_token_bytes(format!("{{\"n\":{dec_exp_65}}}").as_bytes()),
            Err(Error::Corrupt(_))
        ));

        // 3. Numeric-looking content inside quoted strings uses the 8 KiB string bound, not 64.
        let quoted_digits = "9".repeat(100);
        let quoted_json = format!("{{\"s\":\"{quoted_digits}\"}}");
        assert_eq!(
            scan_max_json_token_bytes(quoted_json.as_bytes()).unwrap(),
            100
        );

        // 4. Numeric run split across ManifestFrameReader::read chunks (17 B per read).
        let mut reader_64 = ManifestFrameReader::new(
            ChunkedBytesReader {
                bytes: ok_64.as_bytes(),
                pos: 0,
                chunk_size: 17,
            },
            ok_64.len(),
        );
        let mut drained = Vec::new();
        reader_64.read_to_end(&mut drained).unwrap();
        assert_eq!(drained, ok_64.as_bytes());

        let mut reader_65 = ManifestFrameReader::new(
            ChunkedBytesReader {
                bytes: err_65.as_bytes(),
                pos: 0,
                chunk_size: 17,
            },
            err_65.len(),
        );
        let mut tmp = Vec::new();
        let split_err = reader_65.read_to_end(&mut tmp).unwrap_err();
        assert_eq!(split_err.kind(), io::ErrorKind::InvalidData);

        // 5. Numeric scratch accounting with no longer string token present.
        let small_num_json = br#"{"a":12345678901234567890}"#;
        let max_tok = scan_max_json_token_bytes(small_num_json).unwrap();
        assert_eq!(max_tok, 20);
        assert_eq!(json_token_scratch_bound(max_tok), 64);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m17_01_rebalanced_scaled_flat_tree_checkpoint_hydrates_and_validates() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let tenant = "tenant-m17-01";
        let dim = 4usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: tenant.into(),
            index: "m1701-s0".into(),
        };
        metadata.create_index(&shard_id, &schema).await.unwrap();
        let writer = metadata.claim_writer(&shard_id, "m1701-w").await.unwrap();

        let ckpt_id = "00000000-0000-4000-8000-000000000171";
        let prefix = format!(
            "v1/tenants/{tenant}/indexes/{}/checkpoints/{ckpt_id}",
            shard_id.index
        );

        let docs: Vec<crate::model::VersionedDocument> = (0..8usize)
            .map(|i| {
                let mut vec = vec![0.0_f32; dim];
                vec[i % dim] = 1.0;
                crate::model::VersionedDocument {
                    sequence: (i + 1) as u64,
                    document: Document {
                        key: format!("doc-{i:03}"),
                        vector: vec,
                        metadata: BTreeMap::new(),
                        text: Some("x".into()),
                    },
                }
            })
            .collect();
        let encoded_pages = crate::checkpoint::packed_vectors::encode_pages_with_limit(
            &shard_id,
            &schema,
            docs.len() as u64,
            &docs,
            MAX_BATCH_BYTES,
        )
        .unwrap();
        assert_eq!(encoded_pages.len(), 1);
        let (page_body, page_range) = encoded_pages.into_iter().next().unwrap();
        let page_ref = blobs
            .put(&format!("{prefix}/packed-records/0"), page_body)
            .await
            .unwrap();
        let rec_first = page_range.first().to_string();
        let rec_last = page_range.last().to_string();
        let rec_plain = page_range.plaintext_bytes();
        let rec_chunk = crate::checkpoint::tree_manifest::RecordDirChunk {
            pages: vec![page_ref],
            ranges: vec![page_range],
            watermarks: vec![docs.len() as u64],
        };
        let rec_chunk_ref = blobs
            .put(
                &format!("{prefix}/record-dir/0"),
                Bytes::from(serde_json::to_vec(&rec_chunk).unwrap()),
            )
            .await
            .unwrap();

        let center_bytes: Vec<u8> = [1.0_f32, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let center_ref = blobs
            .put(
                &format!("{prefix}/scaled-centers/0"),
                Bytes::from(center_bytes),
            )
            .await
            .unwrap();
        let posting_ref = blobs
            .put(
                &format!("{prefix}/scaled-postings/0/0"),
                Bytes::from_static(b"posting-payload"),
            )
            .await
            .unwrap();
        let cchunk = crate::checkpoint::tree_manifest::CentroidDirChunk {
            clusters: vec![crate::checkpoint::centroid_blocks::Cluster {
                center: Vec::new(),
                pages: vec![posting_ref],
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            }],
        };
        let cchunk_ref = blobs
            .put(
                &format!("{prefix}/centroid-dir/0"),
                Bytes::from(serde_json::to_vec(&cchunk).unwrap()),
            )
            .await
            .unwrap();

        let scaled_flat_json = serde_json::json!({
            "recipe": 1,
            "training": {
                "target_posting_bytes": 1024,
                "samples_per_centroid": 4,
                "max_distance_coordinates": 1024,
                "seed": 1
            },
            "centers": [center_ref],
            "center_f32": true
        });
        let scaled_flat = serde_json::from_value(scaled_flat_json).unwrap();

        let root = Checkpoint {
            format_version: crate::checkpoint::TREE_MANIFEST_VERSION,
            index: shard_id.clone(),
            schema: schema.clone(),
            indexed_through: docs.len() as u64,
            records_pages: Vec::new(),
            record_page_ranges: None,
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: Some(scaled_flat),
            page_watermarks: None,
            lexical_pack: None,
            record_directory: Some(vec![crate::checkpoint::tree_manifest::RecordDirChunkRef {
                object: rec_chunk_ref,
                page_count: 1,
                first_key: rec_first,
                last_key: rec_last,
                plaintext_bytes: rec_plain,
            }]),
            centroid_directory: Some(vec![cchunk_ref]),
            lexical_packs: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
        };
        let root_ref = blobs
            .put(
                &format!("{prefix}/manifest"),
                Bytes::from(serde_json::to_vec(&root).unwrap()),
            )
            .await
            .unwrap();
        metadata
            .seed_bulk_manifest(crate::metadata::SeedBulkManifestRequest {
                id: &shard_id,
                writer: &writer,
                manifest: &crate::model::ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: docs.len() as u64,
                    object: root_ref.clone(),
                },
            })
            .await
            .unwrap();
        let snapshot = metadata.snapshot(&shard_id).await.unwrap();

        let v1_map =
            s3v_format::VirtualPartitionMap::uniform(2, 4, s3v_format::ShardRouting::default())
                .unwrap();
        let v2_map = v1_map.plan_expand(4).unwrap().next_map().clone();
        assert_eq!(v2_map.map_version(), 2);

        let budget =
            decoded_wal_batch_budget(8 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();

        // Even when the caller requests hydrate_centroids = false, a scaled-flat tree
        // manifest must hydrate its centroid directory before full validation.
        let (hydrated, res) = read_manifest_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            docs.len() as u64,
            &root_ref,
            false,
            &budget,
        )
        .await
        .unwrap();
        assert_eq!(hydrated.centroids.as_ref().unwrap().len(), 1);
        drop(res);
        assert_eq!(budget.reserved_bytes(), 0);

        let (reps, sample_res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            Some(&v2_map),
            &budget,
        )
        .await
        .unwrap();
        assert!(!reps.is_empty());
        assert_eq!(sample_res.bytes(), vecs_retained_bytes(&reps));
        drop(sample_res);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m17_02_manifest_validation_reserves_page_uniqueness_workspace() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let tenant = "tenant-m17-02";
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: tenant.into(),
            index: "m1702-s0".into(),
        };
        let ckpt_id = "00000000-0000-4000-8000-000000000172";
        let prefix = format!(
            "v1/tenants/{tenant}/indexes/{}/checkpoints/{ckpt_id}",
            shard_id.index
        );

        let chunk_count = 128usize;
        let pages_per_chunk = 16usize;
        let total_pages = chunk_count * pages_per_chunk;
        let mut record_dir = Vec::with_capacity(chunk_count);
        let mut key_seq = 0usize;
        for dir_idx in 0..chunk_count {
            let mut pages = Vec::with_capacity(pages_per_chunk);
            let mut ranges = Vec::with_capacity(pages_per_chunk);
            let mut watermarks = Vec::with_capacity(pages_per_chunk);
            for page_idx in 0..pages_per_chunk {
                let first_k = format!("k-{key_seq:06}");
                key_seq += 1;
                let last_k = format!("k-{key_seq:06}");
                key_seq += 1;
                pages.push(ObjectRef {
                    key: format!(
                        "{prefix}/packed-records/{}",
                        dir_idx * pages_per_chunk + page_idx
                    ),
                    sha256: "a".repeat(64),
                    bytes: 1024,
                });
                ranges.push(s3v_format::checkpoint::RecordPageRange::new(
                    first_k, last_k, 1024,
                ));
                watermarks.push(1);
            }
            let first_key = ranges.first().unwrap().first().to_string();
            let last_key = ranges.last().unwrap().last().to_string();
            let chunk = crate::checkpoint::tree_manifest::RecordDirChunk {
                pages,
                ranges,
                watermarks,
            };
            let chunk_ref = blobs
                .put(
                    &format!("{prefix}/record-dir/{dir_idx}"),
                    Bytes::from(serde_json::to_vec(&chunk).unwrap()),
                )
                .await
                .unwrap();
            record_dir.push(crate::checkpoint::tree_manifest::RecordDirChunkRef {
                object: chunk_ref,
                page_count: pages_per_chunk,
                first_key,
                last_key,
                plaintext_bytes: (pages_per_chunk as u64) * 1024,
            });
        }

        let root = Checkpoint {
            format_version: crate::checkpoint::TREE_MANIFEST_VERSION,
            index: shard_id.clone(),
            schema: schema.clone(),
            indexed_through: 1,
            records_pages: Vec::new(),
            record_page_ranges: None,
            text_files: Vec::new(),
            centroids: None,
            scaled_flat: None,
            page_watermarks: None,
            lexical_pack: None,
            record_directory: Some(record_dir),
            centroid_directory: None,
            lexical_packs: None,
            hierarchical_ivf: None,
            delta_segments: None,
            l0_centers_cache: None,
        };
        let root_ref = blobs
            .put(
                &format!("{prefix}/manifest"),
                Bytes::from(serde_json::to_vec(&root).unwrap()),
            )
            .await
            .unwrap();

        let ample_budget =
            decoded_wal_batch_budget(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (hydrated, ample_res) = read_manifest_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            1,
            &root_ref,
            false,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(hydrated.records_pages.len(), total_pages);
        let retained_bytes = ample_res.bytes();
        drop(ample_res);
        assert_eq!(ample_budget.reserved_bytes(), 0);

        let validation_workspace = (total_pages as u64) * 64;
        // Headroom fits retained directory and per-chunk decode window, but not retained + BTreeSet workspace.
        let tight_budget = decoded_wal_batch_budget(
            retained_bytes + validation_workspace / 2,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let mut hydration_probe: Checkpoint = decode(&blobs.get(&root_ref).await.unwrap()).unwrap();
        let dir_probe_res = crate::checkpoint::tree_manifest::hydrate_checkpoint_budgeted(
            blobs.as_ref(),
            &mut hydration_probe,
            false,
            &tight_budget,
        )
        .await
        .unwrap();
        drop(dir_probe_res);
        assert_eq!(tight_budget.reserved_bytes(), 0);

        let err = match read_manifest_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            1,
            &root_ref,
            false,
            &tight_budget,
        )
        .await
        {
            Ok(_) => panic!("expected Error::Capacity when validation workspace exceeds budget"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Capacity(_)), "got {err:?}");
        assert_eq!(tight_budget.reserved_bytes(), 0);

        let exact_budget = decoded_wal_batch_budget(
            retained_bytes + validation_workspace,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let (ok_hydrated, ok_res) = read_manifest_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            1,
            &root_ref,
            false,
            &exact_budget,
        )
        .await
        .unwrap();
        assert_eq!(ok_hydrated.records_pages.len(), total_pages);
        assert_eq!(ok_res.bytes(), retained_bytes);
        drop(ok_res);
        assert_eq!(exact_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m17_03_canonical_late_escape_long_string_reserves_scratch_and_owned() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let metadata = Arc::new(MemoryMetadata::default());
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let tenant = "tenant-m17-03";
        let principal = Principal::local(tenant.into()).unwrap();
        let dim = 4usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: tenant.into(),
            index: "m1703-canon".into(),
        };
        metadata.create_index(&shard_id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &shard_id, "m1703-w")
            .await
            .unwrap();

        let mut text = "a".repeat(s3v_format::MAX_TEXT_BYTES - 1);
        text.push('\n');
        assert_eq!(text.len(), s3v_format::MAX_TEXT_BYTES);
        let doc = Document {
            key: "late-escape-doc".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: Some(text),
        };
        engine
            .apply(
                &principal,
                &shard_id,
                &writer,
                "m1703-wal",
                vec![Mutation::Upsert { document: doc }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &shard_id, &writer, 0)
            .await
            .unwrap();
        let snapshot = metadata.snapshot(&shard_id).await.unwrap();
        let manifest_ref = snapshot.manifest.as_ref().unwrap();
        let cp = read_manifest(
            blobs.as_ref(),
            &shard_id,
            &schema,
            manifest_ref.indexed_through,
            &manifest_ref.object,
        )
        .await
        .unwrap();
        assert_eq!(cp.records_pages.len(), 1);
        let page_ref = &cp.records_pages[0];
        let page_bytes = blobs.get(page_ref).await.unwrap();

        let (colons, commas, quoted_bytes, max_quoted_len) =
            crate::checkpoint::scan_json_structural_and_quoted_bytes(&page_bytes);
        assert!(
            max_quoted_len > s3v_format::MAX_TEXT_BYTES,
            "expected escaped text raw JSON length > MAX_TEXT_BYTES, got {max_quoted_len}"
        );
        let scratch_bytes = (max_quoted_len as u64).checked_next_power_of_two().unwrap();
        assert_eq!(scratch_bytes, 128 * 1024);

        let record_count = 1usize;
        let structs = (record_count as u64).saturating_mul(
            (size_of::<crate::model::VersionedDocument>()
                + size_of::<String>()
                + size_of::<u64>()
                + 96) as u64,
        );
        let vectors = (record_count as u64)
            .saturating_mul(dim.max(4).next_power_of_two() as u64)
            .saturating_mul(size_of::<f32>() as u64);
        let max_meta_entries = record_count
            .saturating_mul(s3v_format::MAX_METADATA_FIELDS)
            .min(colons);
        let meta_overhead = (max_meta_entries as u64)
            .saturating_mul((size_of::<String>() + size_of::<serde_json::Value>() + 64) as u64);
        let extra_array_elements = (commas.saturating_sub(record_count.saturating_mul(dim)) as u64)
            .saturating_mul((size_of::<serde_json::Value>() + 16) as u64);
        let prior_decode_estimate = structs
            .saturating_add(vectors)
            .saturating_add(meta_overhead)
            .saturating_add(extra_array_elements)
            .saturating_add((quoted_bytes as u64).saturating_mul(2))
            .saturating_add((record_count as u64).saturating_mul(64));

        // Exceeds wire payload + prior estimate, but sits below the scratch-inclusive reservation.
        let retained_manifest_approx = manifest_ref.object.bytes * 4 + 4096;
        let tight_budget = decoded_wal_batch_budget(
            retained_manifest_approx + page_ref.bytes + prior_decode_estimate + 32 * 1024,
            Arc::new(Metrics::default()),
        )
        .unwrap();
        let err = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &tight_budget,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Error::Capacity when canonical late-escape scratch exceeds budget: {err:?}"
        );
        assert_eq!(tight_budget.reserved_bytes(), 0);

        let ample_budget =
            decoded_wal_batch_budget(4 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (reps, res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            None,
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(reps.len(), 1);
        assert_eq!(res.bytes(), vecs_retained_bytes(&reps));
        drop(res);
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m18_01_rebalanced_sampling_applies_checkpoint_delta_segments_under_wal_precedence() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let tenant = "tenant-m18-01";
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let shard_id = IndexId {
            tenant: tenant.into(),
            index: "m1801-s0".into(),
        };

        let v1_map =
            s3v_format::VirtualPartitionMap::uniform(2, 4, s3v_format::ShardRouting::default())
                .unwrap();
        let v2_map = v1_map.plan_expand(4).unwrap().next_map().clone();
        assert_eq!(v2_map.map_version(), 2);

        // Select keys owned by shard 0 under the rebalanced v2 map.
        let mut owned_keys = Vec::new();
        for i in 0..500usize {
            let key = format!("k-{i:04}");
            if v2_map.shard_for_key(&key) == 0 {
                owned_keys.push(key);
                if owned_keys.len() == 6 {
                    break;
                }
            }
        }
        assert_eq!(owned_keys.len(), 6);
        let k_keep = owned_keys[0].clone();
        let k_delta_replace = owned_keys[1].clone();
        let k_delta_delete = owned_keys[2].clone();
        let k_wal_overrides_delta_del = owned_keys[3].clone();
        let k_wal_overrides_delta_ups = owned_keys[4].clone();
        let k_delta_insert = owned_keys[5].clone();

        let mut other_key = None;
        for i in 0..500usize {
            let key = format!("x-{i:04}");
            if v2_map.shard_for_key(&key) != 0 {
                other_key = Some(key);
                break;
            }
        }
        let k_other_shard = other_key.expect("key owned by another shard");

        // Distinct marker vectors so assertions verify exact sampled set.
        let v_keep = vec![1.0, 0.0, 0.0, 0.0];
        let v_old_replace = vec![2.0, 0.0, 0.0, 0.0];
        let v_new_replace = vec![3.0, 0.0, 0.0, 0.0];
        let v_old_del = vec![4.0, 0.0, 0.0, 0.0];
        let v_old_wal_del = vec![5.0, 0.0, 0.0, 0.0];
        let v_wal_revived = vec![6.0, 0.0, 0.0, 0.0];
        let v_old_wal_ups = vec![7.0, 0.0, 0.0, 0.0];
        let v_delta_wal_ups = vec![8.0, 0.0, 0.0, 0.0];
        let v_wal_final_ups = vec![9.0, 0.0, 0.0, 0.0];
        let v_delta_insert = vec![10.0, 0.0, 0.0, 0.0];
        let v_other_delta = vec![99.0, 0.0, 0.0, 0.0];

        let mut base_records = BTreeMap::new();
        for (i, (key, vec)) in [
            (&k_keep, &v_keep),
            (&k_delta_replace, &v_old_replace),
            (&k_delta_delete, &v_old_del),
            (&k_wal_overrides_delta_del, &v_old_wal_del),
            (&k_wal_overrides_delta_ups, &v_old_wal_ups),
        ]
        .into_iter()
        .enumerate()
        {
            base_records.insert(
                key.clone(),
                crate::model::VersionedDocument {
                    sequence: (i + 1) as u64,
                    document: Document {
                        key: key.clone(),
                        vector: vec.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            );
        }

        // Add filler keys so hierarchical L2 training has enough vectors.
        for i in 0..48usize {
            let key = format!("z-fill-{i:03}");
            if v2_map.shard_for_key(&key) == 0 {
                continue;
            }
            base_records.insert(
                key.clone(),
                crate::model::VersionedDocument {
                    sequence: 10 + i as u64,
                    document: Document {
                        key,
                        vector: vec![0.0, 1.0, (i as f32) * 0.01, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            );
        }

        let page_budget =
            BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let train_budget =
            BuildCentroidTrainingBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default()))
                .unwrap();
        let make_centroids = || CentroidBuild {
            cpu: Arc::new(tokio::sync::Semaphore::new(2)),
            training_budget: train_budget.clone(),
            encoding: Some(CompactEncoding::RaBitQ),
            local_rerank: true,
            bundle_profile: None,
            scaled: None,
            hierarchical_ivf: Some(HierarchicalBuildConfig {
                options: s3v_index::HierarchicalTrainingOptions {
                    l0_clusters: 2,
                    l1_per_l0: 2,
                    samples_per_centroid: 4,
                    ..Default::default()
                },
                spill_dir: None,
                max_l1_delta_segments: 2,
                columnar_rerank: None,
            }),
        };

        let cp1_ref = crate::checkpoint::save_vector_checkpoint_with_options(
            blobs.as_ref(),
            &shard_id,
            &Snapshot {
                cursor: 100,
                schema: schema.clone(),
                wal_floor: 0,
                slot_cut: None,
                manifest: None,
                wal: Vec::new(),
            },
            &BTreeSet::new(),
            base_records,
            &page_budget,
            Some(make_centroids()),
            true,
        )
        .await
        .unwrap()
        .expect("base hierarchical checkpoint");

        let d0_changed = BTreeSet::from([
            k_delta_replace.clone(),
            k_delta_delete.clone(),
            k_wal_overrides_delta_del.clone(),
            k_wal_overrides_delta_ups.clone(),
            k_delta_insert.clone(),
            k_other_shard.clone(),
        ]);
        let d0_upserts = BTreeMap::from([
            (
                k_delta_replace.clone(),
                crate::model::VersionedDocument {
                    sequence: 101,
                    document: Document {
                        key: k_delta_replace.clone(),
                        vector: v_new_replace.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ),
            (
                k_wal_overrides_delta_ups.clone(),
                crate::model::VersionedDocument {
                    sequence: 102,
                    document: Document {
                        key: k_wal_overrides_delta_ups.clone(),
                        vector: v_delta_wal_ups.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ),
            (
                k_delta_insert.clone(),
                crate::model::VersionedDocument {
                    sequence: 103,
                    document: Document {
                        key: k_delta_insert.clone(),
                        vector: v_delta_insert.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ),
            (
                k_other_shard.clone(),
                crate::model::VersionedDocument {
                    sequence: 104,
                    document: Document {
                        key: k_other_shard.clone(),
                        vector: v_other_delta.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ),
        ]);
        let cp2_ref = crate::checkpoint::save_vector_checkpoint_with_options(
            blobs.as_ref(),
            &shard_id,
            &Snapshot {
                cursor: 110,
                schema: schema.clone(),
                wal_floor: 0,
                slot_cut: None,
                manifest: Some(crate::model::ManifestRef {
                    format_version: crate::checkpoint::TREE_MANIFEST_VERSION,
                    generation: 1,
                    indexed_through: 100,
                    object: cp1_ref,
                }),
                wal: Vec::new(),
            },
            &d0_changed,
            d0_upserts,
            &page_budget,
            Some(make_centroids()),
            true,
        )
        .await
        .unwrap()
        .expect("delta hierarchical checkpoint");

        let cp2_raw: Checkpoint = decode(&blobs.get(&cp2_ref).await.unwrap()).unwrap();
        assert_eq!(cp2_raw.delta_segments.as_ref().unwrap().len(), 1);

        let manifest_ref = crate::model::ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 2,
            indexed_through: 110,
            object: cp2_ref.clone(),
        };

        // Append newer WAL mutations overriding both a delta delete and a delta upsert.
        let wal_batch = crate::model::WalBatch {
            format_version: FORMAT_VERSION,
            index: shard_id.clone(),
            schema_version: schema.version,
            request_id: "m1801-wal".into(),
            mutations: vec![
                Mutation::Upsert {
                    document: Document {
                        key: k_wal_overrides_delta_del.clone(),
                        vector: v_wal_revived.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
                Mutation::Upsert {
                    document: Document {
                        key: k_wal_overrides_delta_ups.clone(),
                        vector: v_wal_final_ups.clone(),
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            ],
        };
        let wal_payload = Bytes::from(serde_json::to_vec(&wal_batch).unwrap());
        let wal_digest = crate::storage::checksum(&wal_payload);
        let wal_obj = blobs
            .put(
                &format!("v1/tenants/{tenant}/indexes/{}/wal/111-112", shard_id.index),
                wal_payload,
            )
            .await
            .unwrap();
        let snapshot = Snapshot {
            cursor: 112,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(manifest_ref),
            wal: vec![WalRef {
                token: crate::model::CommitToken {
                    first_sequence: 111,
                    last_sequence: 112,
                },
                object: wal_obj,
                request_id: "m1801-wal".into(),
                digest: wal_digest,
                slot: None,
            }],
        };

        let ample_budget =
            decoded_wal_batch_budget(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (reps, res) = sample_shard_representatives_from_snapshot(
            blobs.as_ref(),
            &shard_id,
            0,
            &schema,
            &snapshot,
            Some(&v2_map),
            &ample_budget,
        )
        .await
        .unwrap();
        assert_eq!(res.bytes(), vecs_retained_bytes(&reps));
        drop(res);
        assert_eq!(ample_budget.reserved_bytes(), 0);

        let mut got_x: Vec<i32> = reps.iter().map(|v| v[0].round() as i32).collect();
        got_x.sort();
        // Expect: keep (1), delta replace (3), wal overrides delta del (6),
        // wal overrides delta ups (9), delta insert (10).
        // Must exclude: old replace (2), delta delete (4), old wal del (5),
        // old wal ups (7), delta wal ups (8), other shard (99).
        assert_eq!(got_x, vec![1, 3, 6, 9, 10]);

        // Verify tight budget fails with Error::Capacity when delta decode exceeds budget.
        let delta_seg = &cp2_raw.delta_segments.as_ref().unwrap()[0];
        let delta_page_ref = &delta_seg.records_pages[0];
        let delta_payload = blobs.get(delta_page_ref).await.unwrap();
        let delta_stats = crate::checkpoint::packed_vectors::inspect_packed_records(
            &delta_payload,
            &shard_id,
            &schema,
            delta_seg.through,
        )
        .unwrap();
        let delta_decode_bytes = crate::checkpoint::record_page_decode_workspace_bytes(
            &delta_payload,
            delta_stats.record_count,
            schema.dimension,
            Some(delta_stats.header_bytes),
        );
        let tight_budget =
            decoded_wal_batch_budget(delta_decode_bytes / 2, Arc::new(Metrics::default())).unwrap();
        let err = match load_delta_vectors_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            0,
            cp2_raw.delta_segments.as_deref().unwrap(),
            Some(&v2_map),
            &BTreeMap::new(),
            &BTreeSet::new(),
            &tight_budget,
        )
        .await
        {
            Ok(_) => panic!("expected Error::Capacity when delta decode exceeds budget"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Capacity(_)), "got {err:?}");
        assert_eq!(tight_budget.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn m19_01_delta_tombstone_short_keys_reserve_vec_capacity_and_strings() {
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let shard_id = IndexId {
            tenant: "t".into(),
            index: "i".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let key_count = 2049usize;
        let mut keys = Vec::with_capacity(key_count);
        for idx in 0..key_count {
            let hi_idx = idx / 62;
            let hi = if hi_idx < 26 {
                char::from_u32(u32::from(b'a') + (hi_idx as u32)).unwrap()
            } else {
                char::from_u32(u32::from(b'A') + ((hi_idx - 26) as u32)).unwrap()
            };
            let lo_idx = idx % 62;
            let lo = if lo_idx < 10 {
                char::from_u32(u32::from(b'0') + (lo_idx as u32)).unwrap()
            } else if lo_idx < 36 {
                char::from_u32(u32::from(b'a') + ((lo_idx - 10) as u32)).unwrap()
            } else {
                char::from_u32(u32::from(b'A') + ((lo_idx - 36) as u32)).unwrap()
            };
            keys.push(format!("{hi}{lo}"));
        }
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), key_count);
        assert!(keys.iter().all(|k| k.len() == 2));

        let payload_json = serde_json::json!({
            "index": shard_id,
            "segment": 0,
            "base_through": 1,
            "through": 2,
            "keys": keys,
        });
        let tomb_bytes = Bytes::from(serde_json::to_vec(&payload_json).unwrap());
        let actual_len = tomb_bytes.len() as u64;
        // 2,049 2-char keys fit under ~10.4 KiB JSON, so 8x payload is smaller than Vec<String> cap=4096.
        assert!(actual_len * 8 < 4096 * (size_of::<String>() as u64));

        let tomb_ref = blobs
            .put(
                "v1/tenants/t/indexes/i/checkpoints/c1/l1-deltas/0/tombstones",
                tomb_bytes,
            )
            .await
            .unwrap();
        let seg = crate::checkpoint::delta_segments::DeltaSegmentRef {
            segment: 0,
            base_through: 1,
            through: 2,
            records_pages: Vec::new(),
            record_page_ranges: Vec::new(),
            tombstones: Some(tomb_ref),
            record_count: 0,
            tombstone_count: key_count as u64,
        };

        let skip_all_deletes: BTreeSet<String> = keys.into_iter().collect();
        let tight_budget =
            decoded_wal_batch_budget(actual_len * 8, Arc::new(Metrics::default())).unwrap();
        let err = match load_delta_vectors_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            0,
            std::slice::from_ref(&seg),
            None,
            &BTreeMap::new(),
            &skip_all_deletes,
            &tight_budget,
        )
        .await
        {
            Ok(_) => panic!("expected Error::Capacity when tombstone Vec<String> exceeds budget"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Capacity(_)), "got {err:?}");
        assert_eq!(tight_budget.reserved_bytes(), 0);

        let ample_budget =
            decoded_wal_batch_budget(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
        let (delta_upserts, delta_deletes, delta_res) = load_delta_vectors_budgeted(
            blobs.as_ref(),
            &shard_id,
            &schema,
            0,
            std::slice::from_ref(&seg),
            None,
            &BTreeMap::new(),
            &BTreeSet::new(),
            &ample_budget,
        )
        .await
        .unwrap();
        assert!(delta_upserts.is_empty());
        assert_eq!(delta_deletes.len(), key_count);
        assert_eq!(
            delta_res.bytes(),
            overlay_retained_bytes(&delta_upserts, &delta_deletes)
        );
        drop(delta_res);
        assert_eq!(ample_budget.reserved_bytes(), 0);
    }
}
