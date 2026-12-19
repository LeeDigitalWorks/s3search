use super::{
    GLOBAL_READ_TREE_FORMAT_VERSION, GlobalReadTreeHead, GlobalReadTreeManifest,
    MAX_GLOBAL_READ_TREE_L0_CLUSTERS, MAX_SAMPLES_PER_SHARD,
};
use crate::{
    Error, Result,
    checkpoint::{
        MAX_BATCH_BYTES, adjust_wal_reservation as adjust_reservation, checked_reference, corrupt,
        fetch_refs_bounded,
    },
    model::{IndexId, IndexSchema, Mutation, ObjectRef, WalRef},
    query::snapshot::{SharedWalBatchBudget, WalBatchReservation},
    storage::BlobStore,
};
use bytes::Bytes;
use s3v_format::{
    MAX_LOGICAL_SHARDS,
    layout::{
        MAX_GLOBAL_TREE_SHARD_REP_OBJECTS, MAX_HIERARCHICAL_L0_CENTER_OBJECTS,
        MAX_SCALED_FLAT_DIMENSION,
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
};

pub(super) const GLOBAL_TREE_MANIFEST_ZSTD_MAGIC: &[u8; 5] = b"S3GM\x01";
const GLOBAL_TREE_MANIFEST_ZSTD_HEADER_BYTES: usize =
    GLOBAL_TREE_MANIFEST_ZSTD_MAGIC.len() + size_of::<u32>();
pub(super) const MAX_GLOBAL_TREE_MANIFEST_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;
pub(super) const GLOBAL_TREE_MANIFEST_ZSTD_LEVEL: i32 = 3;
pub(super) const GLOBAL_TREE_MANIFEST_ZSTD_WINDOW_LOG: u32 = 21;
const ZSTD_MANIFEST_COMPRESS_WORKSPACE_BYTES: u64 = 4 * 1024 * 1024;
// Explicit 2 MiB window (log 21) plus 1 MiB covering ZSTD_DCtx tables, two 128 KiB output blocks,
// and a 128 KiB input block.
pub(super) const ZSTD_MANIFEST_DECOMPRESS_WORKSPACE_BYTES: u64 =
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

pub(super) fn scan_max_json_token_bytes(bytes: &[u8]) -> Result<usize> {
    scan_max_json_token_bytes_with_limits(
        bytes,
        MAX_MANIFEST_JSON_STRING_BYTES,
        MAX_MANIFEST_JSON_NUMBER_BYTES,
    )
}

pub(super) fn json_token_scratch_bound(max_token_bytes: usize) -> u64 {
    if max_token_bytes == 0 {
        0
    } else {
        (max_token_bytes.max(4).next_power_of_two() * 2) as u64
    }
}

pub(super) struct ManifestFrameReader<R> {
    inner: R,
    expected_len: usize,
    read_bytes: usize,
    checked_prefix: bool,
    token_limiter: JsonTokenLenLimiter,
}

impl<R> ManifestFrameReader<R> {
    pub(super) fn new(inner: R, expected_len: usize) -> Self {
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

pub(super) fn encode_global_tree_manifest_budgeted(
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
pub(super) fn encode_global_tree_manifest(manifest: &GlobalReadTreeManifest) -> Result<Bytes> {
    encode_global_tree_manifest_budgeted(manifest, None).map(|(bytes, _)| bytes)
}

pub(super) fn encode_global_tree_head_budgeted(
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

pub(super) fn global_tree_manifest_retained_bytes(manifest: &GlobalReadTreeManifest) -> u64 {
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

pub(super) fn decode_wal_payload_budgeted(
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

pub(super) fn decode_global_tree_manifest_budgeted(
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

pub(super) fn decode_global_tree_manifest(bytes: &[u8]) -> Result<GlobalReadTreeManifest> {
    decode_global_tree_manifest_budgeted(bytes, None).map(|(manifest, _)| manifest)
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

pub(super) fn encode_centers_f32(centers: &[Vec<f64>], dimension: usize) -> Result<Vec<u8>> {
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

pub(super) struct ShardRepChunkDecoder<'a> {
    dimension: usize,
    counts: &'a [u32],
    out: Vec<(String, Vec<Vec<f32>>)>,
    shard_idx: usize,
    current_vec: Vec<f32>,
    pending_f32: [u8; 4],
    pending_len: usize,
}

impl<'a> ShardRepChunkDecoder<'a> {
    pub(super) fn new(manifest: &'a GlobalReadTreeManifest, dimension: usize) -> Self {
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

    pub(super) fn push_chunk(&mut self, payload: &[u8]) -> Result<()> {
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

    pub(super) fn finish(self) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
        if self.pending_len != 0
            || !self.current_vec.is_empty()
            || self.shard_idx != self.counts.len()
        {
            return Err(corrupt("global read tree truncated shard rep"));
        }
        Ok(self.out)
    }
}

pub(super) async fn fetch_and_decode_global_centers(
    blobs: &dyn BlobStore,
    refs: &[ObjectRef],
    count: usize,
) -> Result<Vec<Vec<f64>>> {
    let (centers, _) = fetch_and_decode_global_centers_budgeted(blobs, refs, count, None).await?;
    Ok(centers)
}

pub(super) async fn fetch_and_decode_global_centers_budgeted(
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

#[allow(clippy::ptr_arg)]
pub(super) fn coarse_routing_retained_bytes(routing: &Vec<Vec<usize>>) -> u64 {
    let inner: usize = routing.iter().map(Vec::capacity).sum();
    (routing
        .capacity()
        .saturating_mul(size_of::<Vec<usize>>())
        .saturating_add(inner.saturating_mul(size_of::<usize>()))) as u64
}

pub(super) fn validate_tree_manifest(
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
