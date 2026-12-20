#![forbid(unsafe_code)]
//! Versioned, strictly fail-closed long-idle snapshot freshness verification
//! structures for sharded logical indexes.
//!
//! Two complementary immutable formats are provided:
//! - [`ChangedShardBitmap`]: a single compact index-level object covering
//!   `0..shard_count` (magic `S3SB\x01` + LE `u32` uncompressed length +
//!   single-frame zstd).
//! - [`GroupGenerationRef`]: `G` compact per-group objects covering contiguous
//!   shard ranges of up to [`MAX_GROUP_GEN_REF_GROUP_SIZE`] shards (default 64,
//!   magic `S3GR\x01` + LE `u32` uncompressed length + single-frame zstd).
//!
//! Safety invariant: [`ChangedShardBitmap::verify_member_unchanged`] and
//! [`GroupGenerationRef::verify_member_unchanged`] return
//! [`FreshnessVerdict::VerifiedUnchanged`] ONLY when the format version and
//! full binding match, the encoded publication epoch matches the caller's
//! authoritative `expected_epoch` (and for [`GroupGenerationRef`], `group_id`
//! and `shard_start` match the caller's expected group identity and range),
//! the shard ordinal is in bounds, the active-writer bit for the shard is
//! clear, a cached [`MemberCutState`] is supplied, its generation and cursor
//! exactly match the recorded `(generation, covered_wal_position)`, and
//! `has_newer_wal` is `false`. Every other state returns
//! [`FreshnessVerdict::MustFetchAuthoritative`].

use super::{
    MAX_BATCH_BYTES, corrupt, group_directory::MemberCutState, virtual_partition_map_digest,
};
use crate::{Error, Result, model::ObjectRef, storage::BlobStore};
use bytes::Bytes;
use lru::LruCache;
use parking_lot::Mutex;
use s3v_format::{
    ShardBitSet, VirtualPartitionMap,
    sharding::{MAX_LOGICAL_SHARDS, validate_logical_shard_count},
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::{self, Cursor, Read, Write};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use tokio::sync::OnceCell;

/// Current format version shared by [`ChangedShardBitmap`] and [`GroupGenerationRef`].
pub const SNAPSHOT_FRESHNESS_FORMAT_VERSION: u32 = 1;

/// Current format version for authoritative [`FreshnessHead`] control objects.
pub const FRESHNESS_HEAD_FORMAT_VERSION: u32 = 1;

/// Maximum JSON payload size accepted when decoding a [`FreshnessHead`] (64 KiB).
pub const MAX_FRESHNESS_HEAD_BYTES: usize = 64 * 1024;

/// Default bounded CAS retry limit for writer/publisher updates to [`FreshnessHead`].
pub const DEFAULT_FRESHNESS_CAS_RETRIES: usize = 16;

/// Default maximum number of logical indexes retained by [`IndexFreshnessCache`].
pub const DEFAULT_FRESHNESS_CACHE_CAPACITY: usize = 256;

const MAX_TRACKED_INVALIDATION_KEYS: usize = 4096;

/// Opaque conditional-write version token (ETag) returned by `BlobStore::read_cas_bytes`.
pub type ObjectVersion = Option<String>;

/// Framing magic for single-frame zstd-compressed [`ChangedShardBitmap`] objects (`S3SB\x01`).
pub const CHANGED_SHARD_BITMAP_ZSTD_MAGIC: &[u8; 5] = b"S3SB\x01";

/// Framing magic for single-frame zstd-compressed [`GroupGenerationRef`] objects (`S3GR\x01`).
pub const GROUP_GENERATION_REF_ZSTD_MAGIC: &[u8; 5] = b"S3GR\x01";

/// Default number of contiguous shards covered by a single [`GroupGenerationRef`].
pub const DEFAULT_GROUP_GEN_REF_GROUP_SIZE: usize = 64;

/// Maximum number of contiguous shards permitted in a single [`GroupGenerationRef`].
pub const MAX_GROUP_GEN_REF_GROUP_SIZE: usize = 64;

/// Zstd compression level used for framed freshness objects.
pub const SNAPSHOT_FRESHNESS_ZSTD_LEVEL: i32 = 3;

/// Maximum zstd window log permitted when encoding or decoding freshness objects (512 KiB).
pub const SNAPSHOT_FRESHNESS_ZSTD_WINDOW_LOG: u32 = 19;

/// Maximum uncompressed payload size accepted for a [`ChangedShardBitmap`] (256 KiB).
pub const MAX_SNAPSHOT_BITMAP_UNCOMPRESSED_BYTES: usize = 256 * 1024;

/// Maximum uncompressed payload size accepted for a [`GroupGenerationRef`] (64 KiB).
pub const MAX_GROUP_GEN_REF_UNCOMPRESSED_BYTES: usize = 64 * 1024;

const FRAME_HEADER_BYTES: usize = 5 + size_of::<u32>();
const MAX_BINDING_STRING_BYTES: usize = 4 * 1024;
const DECODE_CHUNK_BYTES: usize = 16 * 1024;

/// Immutable topology binding fencing freshness objects to one logical index layout.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreshnessBinding {
    pub tenant: String,
    pub logical_index: String,
    pub shard_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_map_version: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_map_digest: Option<String>,
}

impl FreshnessBinding {
    /// Creates an explicit freshness binding.
    pub fn new(
        tenant: impl Into<String>,
        logical_index: impl Into<String>,
        shard_count: usize,
        partition_map_version: Option<u64>,
        partition_map_digest: Option<String>,
    ) -> Self {
        Self {
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count,
            partition_map_version,
            partition_map_digest,
        }
    }

    /// Creates a binding from a [`VirtualPartitionMap`], reusing
    /// [`virtual_partition_map_digest`] for deterministic topology fencing.
    pub fn from_partition_map(
        tenant: impl Into<String>,
        logical_index: impl Into<String>,
        map: &VirtualPartitionMap,
    ) -> Self {
        Self {
            tenant: tenant.into(),
            logical_index: logical_index.into(),
            shard_count: map.shard_count(),
            partition_map_version: Some(map.map_version()),
            partition_map_digest: Some(virtual_partition_map_digest(map)),
        }
    }

    /// Validates that required binding fields are present, non-empty, and bounded.
    pub fn validate(&self) -> Result<()> {
        validate_binding_str(&self.tenant, "tenant")?;
        validate_binding_str(&self.logical_index, "logical_index")?;
        validate_logical_shard_count(self.shard_count).map_err(|msg| corrupt(&msg))?;
        if let Some(digest) = &self.partition_map_digest {
            validate_binding_str(digest, "partition_map_digest")?;
        }
        Ok(())
    }

    fn heap_bytes(&self) -> usize {
        self.tenant
            .capacity()
            .saturating_add(self.logical_index.capacity())
            .saturating_add(
                self.partition_map_digest
                    .as_ref()
                    .map_or(0, String::capacity),
            )
    }
}

fn validate_binding_str(value: &str, field: &str) -> Result<()> {
    if value.is_empty() {
        return Err(corrupt(&format!(
            "snapshot freshness {field} must be non-empty"
        )));
    }
    if value.len() > MAX_BINDING_STRING_BYTES {
        return Err(corrupt(&format!(
            "snapshot freshness {field} exceeds maximum length"
        )));
    }
    Ok(())
}

/// Typed reason a cached shard snapshot could not be proven unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FreshnessFallbackReason {
    BindingMismatch,
    UnsupportedVersion,
    EpochMismatch,
    GroupMismatch,
    Corrupt,
    MissingShard,
    ActiveWriter,
    MissingCachedCut,
    GenerationMismatch,
    WalPositionMismatch,
    PendingWalOverlay,
}

/// Fail-closed verdict returned by `verify_member_unchanged`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FreshnessVerdict {
    VerifiedUnchanged,
    MustFetchAuthoritative(FreshnessFallbackReason),
}

impl FreshnessVerdict {
    /// Returns `true` only when the member shard is proven unchanged.
    #[inline]
    pub const fn is_verified_unchanged(self) -> bool {
        matches!(self, Self::VerifiedUnchanged)
    }
}

fn verify_cut_against_expected(
    cached_cut: Option<MemberCutState>,
    expected_generation: u64,
    expected_covered_wal: u64,
) -> FreshnessVerdict {
    let Some(cut) = cached_cut else {
        return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingCachedCut);
    };
    if cut.generation != expected_generation {
        return FreshnessVerdict::MustFetchAuthoritative(
            FreshnessFallbackReason::GenerationMismatch,
        );
    }
    if cut.cursor != expected_covered_wal {
        return FreshnessVerdict::MustFetchAuthoritative(
            FreshnessFallbackReason::WalPositionMismatch,
        );
    }
    if cut.has_newer_wal {
        return FreshnessVerdict::MustFetchAuthoritative(
            FreshnessFallbackReason::PendingWalOverlay,
        );
    }
    FreshnessVerdict::VerifiedUnchanged
}

/// Single compact index-level freshness summary covering shards `0..shard_count`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangedShardBitmap {
    format_version: u32,
    binding: FreshnessBinding,
    epoch: u64,
    active_writer_mask: ShardBitSet,
    shard_generations: Vec<u64>,
    covered_wal_positions: Vec<u64>,
}

impl ChangedShardBitmap {
    /// Constructs and validates a new [`ChangedShardBitmap`].
    pub fn new(
        binding: FreshnessBinding,
        epoch: u64,
        active_writer_mask: ShardBitSet,
        shard_generations: Vec<u64>,
        covered_wal_positions: Vec<u64>,
    ) -> Result<Self> {
        let bitmap = Self {
            format_version: SNAPSHOT_FRESHNESS_FORMAT_VERSION,
            binding,
            epoch,
            active_writer_mask,
            shard_generations,
            covered_wal_positions,
        };
        bitmap.validate()?;
        Ok(bitmap)
    }

    /// Validates all structural invariants of this bitmap.
    pub fn validate(&self) -> Result<()> {
        if self.format_version != SNAPSHOT_FRESHNESS_FORMAT_VERSION {
            return Err(corrupt("unsupported changed shard bitmap format_version"));
        }
        if self.epoch == 0 {
            return Err(corrupt("changed shard bitmap epoch must be positive"));
        }
        self.binding.validate()?;
        let n = self.binding.shard_count;
        if self.active_writer_mask.len() != n {
            return Err(corrupt(
                "changed shard bitmap active_writer_mask length mismatch",
            ));
        }
        if self.shard_generations.len() != n {
            return Err(corrupt(
                "changed shard bitmap shard_generations length mismatch",
            ));
        }
        if self.covered_wal_positions.len() != n {
            return Err(corrupt(
                "changed shard bitmap covered_wal_positions length mismatch",
            ));
        }
        Ok(())
    }

    /// Returns the encoded format version.
    #[inline]
    pub fn format_version(&self) -> u32 {
        self.format_version
    }

    /// Returns the topology binding encoded inside this bitmap.
    #[inline]
    pub fn binding(&self) -> &FreshnessBinding {
        &self.binding
    }

    /// Returns the monotonic epoch associated with this bitmap snapshot.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the bitset marking shards with an active writer.
    #[inline]
    pub fn active_writer_mask(&self) -> &ShardBitSet {
        &self.active_writer_mask
    }

    /// Returns recorded shard generations indexed by shard ordinal.
    #[inline]
    pub fn shard_generations(&self) -> &[u64] {
        &self.shard_generations
    }

    /// Returns recorded covered WAL positions indexed by shard ordinal.
    #[inline]
    pub fn covered_wal_positions(&self) -> &[u64] {
        &self.covered_wal_positions
    }

    /// Conservative resident heap byte estimate for cache accounting.
    pub fn heap_bytes(&self) -> usize {
        let mask_heap = if self.active_writer_mask.is_inline() {
            0
        } else {
            self.active_writer_mask
                .len()
                .div_ceil(64)
                .saturating_mul(size_of::<u64>())
        };
        size_of::<Self>()
            .saturating_add(self.binding.heap_bytes())
            .saturating_add(mask_heap)
            .saturating_add(
                self.shard_generations
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(
                self.covered_wal_positions
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
    }

    /// Encodes this validated bitmap with `S3SB\x01` + LE `u32` length + single-frame zstd.
    pub fn encode(&self) -> Result<Bytes> {
        self.validate()?;
        let mut payload =
            Vec::with_capacity(64usize.saturating_add(self.binding.shard_count.saturating_mul(17)));
        payload.extend_from_slice(&self.format_version.to_le_bytes());
        write_binding(&mut payload, &self.binding)?;
        payload.extend_from_slice(&self.epoch.to_le_bytes());
        write_shard_bitset(&mut payload, &self.active_writer_mask)?;
        write_u64_slice(&mut payload, &self.shard_generations);
        write_u64_slice(&mut payload, &self.covered_wal_positions);
        if payload.len() > MAX_SNAPSHOT_BITMAP_UNCOMPRESSED_BYTES {
            return Err(Error::Capacity(
                "changed shard bitmap exceeds maximum uncompressed size".into(),
            ));
        }
        encode_framed(
            CHANGED_SHARD_BITMAP_ZSTD_MAGIC,
            &payload,
            MAX_SNAPSHOT_BITMAP_UNCOMPRESSED_BYTES,
            "changed shard bitmap",
        )
    }

    /// Decodes and validates a `S3SB\x01`-framed [`ChangedShardBitmap`].
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (bitmap, consumed) = Self::decode_at(bytes, 0)?;
        if consumed != bytes.len() {
            return Err(corrupt("trailing bytes after changed shard bitmap frame"));
        }
        Ok(bitmap)
    }

    /// Decodes a `S3SB\x01`-framed [`ChangedShardBitmap`] starting at `offset`,
    /// returning the validated bitmap and the exclusive end offset consumed.
    fn decode_at(bytes: &[u8], offset: usize) -> Result<(Self, usize)> {
        let (payload, end_offset) = decode_framed_at(
            bytes,
            offset,
            CHANGED_SHARD_BITMAP_ZSTD_MAGIC,
            MAX_SNAPSHOT_BITMAP_UNCOMPRESSED_BYTES,
            "changed shard bitmap",
        )?;
        let mut cursor = ByteCursor::new(&payload, 0);
        let format_version = cursor.read_u32("changed shard bitmap format_version")?;
        if format_version != SNAPSHOT_FRESHNESS_FORMAT_VERSION {
            return Err(corrupt("unsupported changed shard bitmap format_version"));
        }
        let binding = read_binding(&mut cursor, "changed shard bitmap")?;
        let epoch = cursor.read_u64("changed shard bitmap epoch")?;
        let active_writer_mask =
            read_shard_bitset(&mut cursor, binding.shard_count, "changed shard bitmap")?;
        let shard_generations = read_u64_vec(
            &mut cursor,
            binding.shard_count,
            "changed shard bitmap shard_generations",
        )?;
        let covered_wal_positions = read_u64_vec(
            &mut cursor,
            binding.shard_count,
            "changed shard bitmap covered_wal_positions",
        )?;
        cursor.finish("changed shard bitmap")?;
        let bitmap = Self {
            format_version,
            binding,
            epoch,
            active_writer_mask,
            shard_generations,
            covered_wal_positions,
        };
        bitmap.validate()?;
        Ok((bitmap, end_offset))
    }

    /// Strictly fail-closed check proving whether `shard` is unchanged relative to `cached_cut`.
    ///
    /// Callers must obtain `expected_epoch` from an authoritative source or a
    /// verified publication identity before relying on
    /// [`FreshnessVerdict::VerifiedUnchanged`] to skip any storage read.
    pub fn verify_member_unchanged(
        &self,
        binding: &FreshnessBinding,
        expected_epoch: u64,
        shard: usize,
        cached_cut: Option<MemberCutState>,
    ) -> FreshnessVerdict {
        if self.format_version != SNAPSHOT_FRESHNESS_FORMAT_VERSION {
            return FreshnessVerdict::MustFetchAuthoritative(
                FreshnessFallbackReason::UnsupportedVersion,
            );
        }
        if self.binding != *binding {
            return FreshnessVerdict::MustFetchAuthoritative(
                FreshnessFallbackReason::BindingMismatch,
            );
        }
        if self.epoch != expected_epoch {
            return FreshnessVerdict::MustFetchAuthoritative(
                FreshnessFallbackReason::EpochMismatch,
            );
        }
        let n = self.binding.shard_count;
        if self.active_writer_mask.len() != n
            || self.shard_generations.len() != n
            || self.covered_wal_positions.len() != n
        {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::Corrupt);
        }
        if shard >= n {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingShard);
        }
        if self.active_writer_mask.contains(shard) {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::ActiveWriter);
        }
        let (Some(&expected_gen), Some(&expected_wal)) = (
            self.shard_generations.get(shard),
            self.covered_wal_positions.get(shard),
        ) else {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::Corrupt);
        };
        verify_cut_against_expected(cached_cut, expected_gen, expected_wal)
    }
}

/// Compact per-group freshness object covering a contiguous range of up to 64 shards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupGenerationRef {
    format_version: u32,
    binding: FreshnessBinding,
    group_id: u32,
    shard_start: usize,
    shard_count_in_group: usize,
    epoch: u64,
    active_writer_mask_bits: u64,
    shard_generations: Vec<u64>,
    covered_wal_positions: Vec<u64>,
}

impl GroupGenerationRef {
    /// Constructs and validates a new [`GroupGenerationRef`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        binding: FreshnessBinding,
        group_id: u32,
        shard_start: usize,
        shard_count_in_group: usize,
        epoch: u64,
        active_writer_mask_bits: u64,
        shard_generations: Vec<u64>,
        covered_wal_positions: Vec<u64>,
    ) -> Result<Self> {
        let group = Self {
            format_version: SNAPSHOT_FRESHNESS_FORMAT_VERSION,
            binding,
            group_id,
            shard_start,
            shard_count_in_group,
            epoch,
            active_writer_mask_bits,
            shard_generations,
            covered_wal_positions,
        };
        group.validate()?;
        Ok(group)
    }

    /// Validates all structural and bitmask-padding invariants of this group reference.
    pub fn validate(&self) -> Result<()> {
        if self.format_version != SNAPSHOT_FRESHNESS_FORMAT_VERSION {
            return Err(corrupt("unsupported group generation ref format_version"));
        }
        self.binding.validate()?;
        if !(1..=MAX_GROUP_GEN_REF_GROUP_SIZE).contains(&self.shard_count_in_group) {
            return Err(corrupt(&format!(
                "group generation ref shard_count_in_group must be 1..={MAX_GROUP_GEN_REF_GROUP_SIZE}"
            )));
        }
        let end = self
            .shard_start
            .checked_add(self.shard_count_in_group)
            .ok_or_else(|| corrupt("group generation ref shard range overflow"))?;
        if end > self.binding.shard_count {
            return Err(corrupt(
                "group generation ref shard range exceeds binding shard_count",
            ));
        }
        if self.shard_generations.len() != self.shard_count_in_group {
            return Err(corrupt(
                "group generation ref shard_generations length mismatch",
            ));
        }
        if self.covered_wal_positions.len() != self.shard_count_in_group {
            return Err(corrupt(
                "group generation ref covered_wal_positions length mismatch",
            ));
        }
        let valid_mask = group_valid_bitmask(self.shard_count_in_group);
        if (self.active_writer_mask_bits & !valid_mask) != 0 {
            return Err(corrupt(
                "group generation ref active_writer_mask_bits has non-zero unused bits",
            ));
        }
        Ok(())
    }

    /// Returns the encoded format version.
    #[inline]
    pub fn format_version(&self) -> u32 {
        self.format_version
    }

    /// Returns the topology binding encoded inside this group reference.
    #[inline]
    pub fn binding(&self) -> &FreshnessBinding {
        &self.binding
    }

    /// Returns the group identifier.
    #[inline]
    pub fn group_id(&self) -> u32 {
        self.group_id
    }

    /// Returns the first shard ordinal covered by this group.
    #[inline]
    pub fn shard_start(&self) -> usize {
        self.shard_start
    }

    /// Returns the number of contiguous shards covered by this group.
    #[inline]
    pub fn shard_count_in_group(&self) -> usize {
        self.shard_count_in_group
    }

    /// Returns the monotonic epoch associated with this group reference.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the bitmask of active writers relative to `shard_start`.
    #[inline]
    pub fn active_writer_mask_bits(&self) -> u64 {
        self.active_writer_mask_bits
    }

    /// Returns recorded shard generations relative to `shard_start`.
    #[inline]
    pub fn shard_generations(&self) -> &[u64] {
        &self.shard_generations
    }

    /// Returns recorded covered WAL positions relative to `shard_start`.
    #[inline]
    pub fn covered_wal_positions(&self) -> &[u64] {
        &self.covered_wal_positions
    }

    /// Returns `true` if `shard` falls within this group's contiguous range.
    #[inline]
    pub fn covers_shard(&self, shard: usize) -> bool {
        shard
            .checked_sub(self.shard_start)
            .is_some_and(|local| local < self.shard_count_in_group)
    }

    /// Returns whether `shard` has its active-writer bit set, or `None` if out of range.
    #[inline]
    pub fn is_active_writer(&self, shard: usize) -> Option<bool> {
        let local = shard.checked_sub(self.shard_start)?;
        if local >= self.shard_count_in_group {
            return None;
        }
        Some((self.active_writer_mask_bits & (1u64 << local)) != 0)
    }

    /// Conservative resident heap byte estimate for cache accounting.
    pub fn heap_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.binding.heap_bytes())
            .saturating_add(
                self.shard_generations
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(
                self.covered_wal_positions
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
    }

    /// Encodes this validated group reference with `S3GR\x01` + LE `u32` length + single-frame zstd.
    pub fn encode(&self) -> Result<Bytes> {
        self.validate()?;
        let shard_start_u32 = u32::try_from(self.shard_start)
            .map_err(|_| corrupt("group generation ref shard_start overflow"))?;
        let count_u32 = u32::try_from(self.shard_count_in_group)
            .map_err(|_| corrupt("group generation ref shard_count_in_group overflow"))?;

        let mut payload = Vec::with_capacity(
            96usize.saturating_add(self.shard_count_in_group.saturating_mul(16)),
        );
        payload.extend_from_slice(&self.format_version.to_le_bytes());
        write_binding(&mut payload, &self.binding)?;
        payload.extend_from_slice(&self.group_id.to_le_bytes());
        payload.extend_from_slice(&shard_start_u32.to_le_bytes());
        payload.extend_from_slice(&count_u32.to_le_bytes());
        payload.extend_from_slice(&self.epoch.to_le_bytes());
        payload.extend_from_slice(&self.active_writer_mask_bits.to_le_bytes());
        write_u64_slice(&mut payload, &self.shard_generations);
        write_u64_slice(&mut payload, &self.covered_wal_positions);
        if payload.len() > MAX_GROUP_GEN_REF_UNCOMPRESSED_BYTES {
            return Err(Error::Capacity(
                "group generation ref exceeds maximum uncompressed size".into(),
            ));
        }
        encode_framed(
            GROUP_GENERATION_REF_ZSTD_MAGIC,
            &payload,
            MAX_GROUP_GEN_REF_UNCOMPRESSED_BYTES,
            "group generation ref",
        )
    }

    /// Decodes and validates a `S3GR\x01`-framed [`GroupGenerationRef`].
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (group, consumed) = Self::decode_at(bytes, 0)?;
        if consumed != bytes.len() {
            return Err(corrupt("trailing bytes after group generation ref frame"));
        }
        Ok(group)
    }

    /// Decodes a `S3GR\x01`-framed [`GroupGenerationRef`] starting at `offset`,
    /// returning the validated struct and the exclusive end offset consumed.
    fn decode_at(bytes: &[u8], offset: usize) -> Result<(Self, usize)> {
        let (payload, end_offset) = decode_framed_at(
            bytes,
            offset,
            GROUP_GENERATION_REF_ZSTD_MAGIC,
            MAX_GROUP_GEN_REF_UNCOMPRESSED_BYTES,
            "group generation ref",
        )?;
        let mut cursor = ByteCursor::new(&payload, 0);
        let format_version = cursor.read_u32("group generation ref format_version")?;
        if format_version != SNAPSHOT_FRESHNESS_FORMAT_VERSION {
            return Err(corrupt("unsupported group generation ref format_version"));
        }
        let binding = read_binding(&mut cursor, "group generation ref")?;
        let group_id = cursor.read_u32("group generation ref group_id")?;
        let shard_start = cursor.read_u32("group generation ref shard_start")? as usize;
        let shard_count_in_group =
            cursor.read_u32("group generation ref shard_count_in_group")? as usize;
        if !(1..=MAX_GROUP_GEN_REF_GROUP_SIZE).contains(&shard_count_in_group) {
            return Err(corrupt(&format!(
                "group generation ref shard_count_in_group must be 1..={MAX_GROUP_GEN_REF_GROUP_SIZE}"
            )));
        }
        let end = shard_start
            .checked_add(shard_count_in_group)
            .ok_or_else(|| corrupt("group generation ref shard range overflow"))?;
        if end > binding.shard_count {
            return Err(corrupt(
                "group generation ref shard range exceeds binding shard_count",
            ));
        }
        let epoch = cursor.read_u64("group generation ref epoch")?;
        let active_writer_mask_bits =
            cursor.read_u64("group generation ref active_writer_mask_bits")?;
        let shard_generations = read_u64_vec(
            &mut cursor,
            shard_count_in_group,
            "group generation ref shard_generations",
        )?;
        let covered_wal_positions = read_u64_vec(
            &mut cursor,
            shard_count_in_group,
            "group generation ref covered_wal_positions",
        )?;
        cursor.finish("group generation ref")?;
        let group = Self {
            format_version,
            binding,
            group_id,
            shard_start,
            shard_count_in_group,
            epoch,
            active_writer_mask_bits,
            shard_generations,
            covered_wal_positions,
        };
        group.validate()?;
        Ok((group, end_offset))
    }

    /// Strictly fail-closed check proving whether `shard` is unchanged relative to `cached_cut`.
    ///
    /// Callers must obtain `expected_epoch`, `expected_group_id`, and
    /// `expected_shard_start` from an authoritative source or a verified
    /// publication identity before relying on
    /// [`FreshnessVerdict::VerifiedUnchanged`] to skip any storage read.
    pub fn verify_member_unchanged(
        &self,
        binding: &FreshnessBinding,
        expected_epoch: u64,
        expected_group_id: u32,
        expected_shard_start: usize,
        shard: usize,
        cached_cut: Option<MemberCutState>,
    ) -> FreshnessVerdict {
        if self.format_version != SNAPSHOT_FRESHNESS_FORMAT_VERSION {
            return FreshnessVerdict::MustFetchAuthoritative(
                FreshnessFallbackReason::UnsupportedVersion,
            );
        }
        if self.binding != *binding {
            return FreshnessVerdict::MustFetchAuthoritative(
                FreshnessFallbackReason::BindingMismatch,
            );
        }
        if self.epoch != expected_epoch {
            return FreshnessVerdict::MustFetchAuthoritative(
                FreshnessFallbackReason::EpochMismatch,
            );
        }
        if self.group_id != expected_group_id || self.shard_start != expected_shard_start {
            return FreshnessVerdict::MustFetchAuthoritative(
                FreshnessFallbackReason::GroupMismatch,
            );
        }
        if !(1..=MAX_GROUP_GEN_REF_GROUP_SIZE).contains(&self.shard_count_in_group)
            || self
                .shard_start
                .checked_add(self.shard_count_in_group)
                .is_none_or(|end| end > self.binding.shard_count)
            || self.shard_generations.len() != self.shard_count_in_group
            || self.covered_wal_positions.len() != self.shard_count_in_group
            || (self.active_writer_mask_bits & !group_valid_bitmask(self.shard_count_in_group)) != 0
        {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::Corrupt);
        }
        if shard >= self.binding.shard_count {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingShard);
        }
        let Some(local) = shard.checked_sub(self.shard_start) else {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingShard);
        };
        if local >= self.shard_count_in_group {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingShard);
        }
        if (self.active_writer_mask_bits & (1u64 << local)) != 0 {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::ActiveWriter);
        }
        let (Some(&expected_gen), Some(&expected_wal)) = (
            self.shard_generations.get(local),
            self.covered_wal_positions.get(local),
        ) else {
            return FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::Corrupt);
        };
        verify_cut_against_expected(cached_cut, expected_gen, expected_wal)
    }
}

/// Partitions `0..binding.shard_count` into contiguous [`GroupGenerationRef`] objects
/// of at most `group_size` shards (`1..=64`).
pub fn build_group_generation_refs(
    binding: &FreshnessBinding,
    epoch: u64,
    group_size: usize,
    active_writer_mask: &ShardBitSet,
    shard_generations: &[u64],
    covered_wal_positions: &[u64],
) -> Result<Vec<GroupGenerationRef>> {
    binding.validate()?;
    if !(1..=MAX_GROUP_GEN_REF_GROUP_SIZE).contains(&group_size) {
        return Err(corrupt(&format!(
            "group generation ref group_size must be 1..={MAX_GROUP_GEN_REF_GROUP_SIZE}"
        )));
    }
    let n = binding.shard_count;
    if active_writer_mask.len() != n
        || shard_generations.len() != n
        || covered_wal_positions.len() != n
    {
        return Err(corrupt(
            "group generation ref builder input lengths must equal shard_count",
        ));
    }
    let group_count = n.div_ceil(group_size);
    let mut groups = Vec::with_capacity(group_count);
    for group_idx in 0..group_count {
        let group_id =
            u32::try_from(group_idx).map_err(|_| corrupt("group generation ref id overflow"))?;
        let start = group_idx
            .checked_mul(group_size)
            .ok_or_else(|| corrupt("group generation ref start overflow"))?;
        let count = (n - start).min(group_size);
        let mut mask_bits = 0u64;
        for local in 0..count {
            if active_writer_mask.contains(start + local) {
                mask_bits |= 1u64 << local;
            }
        }
        groups.push(GroupGenerationRef::new(
            binding.clone(),
            group_id,
            start,
            count,
            epoch,
            mask_bits,
            shard_generations[start..start + count].to_vec(),
            covered_wal_positions[start..start + count].to_vec(),
        )?);
    }
    Ok(groups)
}

#[inline]
const fn group_valid_bitmask(count: usize) -> u64 {
    if count >= 64 {
        u64::MAX
    } else {
        (1u64 << count) - 1
    }
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8], offset: usize) -> Self {
        Self { buf, pos: offset }
    }

    fn take(&mut self, len: usize, label: &str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| corrupt(&format!("{label} length overflow")))?;
        if end > self.buf.len() {
            return Err(corrupt(&format!("{label} truncated")));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self, label: &str) -> Result<u8> {
        Ok(self.take(1, label)?[0])
    }

    fn read_u16(&mut self, label: &str) -> Result<u16> {
        let bytes: [u8; 2] = self
            .take(2, label)?
            .try_into()
            .map_err(|_| corrupt(&format!("{label} truncated")))?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn read_u32(&mut self, label: &str) -> Result<u32> {
        let bytes: [u8; 4] = self
            .take(4, label)?
            .try_into()
            .map_err(|_| corrupt(&format!("{label} truncated")))?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_u64(&mut self, label: &str) -> Result<u64> {
        let bytes: [u8; 8] = self
            .take(8, label)?
            .try_into()
            .map_err(|_| corrupt(&format!("{label} truncated")))?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn finish(&self, label: &str) -> Result<()> {
        if self.pos != self.buf.len() {
            return Err(corrupt(&format!("trailing bytes in {label} payload")));
        }
        Ok(())
    }
}

fn write_len_prefixed_str(out: &mut Vec<u8>, value: &str, field: &str) -> Result<()> {
    validate_binding_str(value, field)?;
    let len = u16::try_from(value.len())
        .map_err(|_| corrupt(&format!("snapshot freshness {field} length overflow")))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(value.as_bytes());
    Ok(())
}

fn read_len_prefixed_str(cursor: &mut ByteCursor<'_>, field: &str) -> Result<String> {
    let len = cursor.read_u16(field)? as usize;
    if len == 0 || len > MAX_BINDING_STRING_BYTES {
        return Err(corrupt(&format!(
            "snapshot freshness {field} length invalid"
        )));
    }
    let bytes = cursor.take(len, field)?;
    let text = std::str::from_utf8(bytes)
        .map_err(|_| corrupt(&format!("snapshot freshness {field} invalid UTF-8")))?;
    Ok(text.to_owned())
}

fn write_binding(out: &mut Vec<u8>, binding: &FreshnessBinding) -> Result<()> {
    let shard_count = u32::try_from(binding.shard_count)
        .map_err(|_| corrupt("snapshot freshness shard_count overflow"))?;
    write_len_prefixed_str(out, &binding.tenant, "tenant")?;
    write_len_prefixed_str(out, &binding.logical_index, "logical_index")?;
    out.extend_from_slice(&shard_count.to_le_bytes());
    match binding.partition_map_version {
        None => out.push(0),
        Some(version) => {
            out.push(1);
            out.extend_from_slice(&version.to_le_bytes());
        }
    }
    match &binding.partition_map_digest {
        None => out.push(0),
        Some(digest) => {
            out.push(1);
            write_len_prefixed_str(out, digest, "partition_map_digest")?;
        }
    }
    Ok(())
}

fn read_binding(cursor: &mut ByteCursor<'_>, label: &str) -> Result<FreshnessBinding> {
    let tenant = read_len_prefixed_str(cursor, "tenant")?;
    let logical_index = read_len_prefixed_str(cursor, "logical_index")?;
    let shard_count = cursor.read_u32(&format!("{label} shard_count"))? as usize;
    validate_logical_shard_count(shard_count).map_err(|msg| corrupt(&msg))?;
    let pm_version_tag = cursor.read_u8(&format!("{label} partition_map_version tag"))?;
    let partition_map_version = match pm_version_tag {
        0 => None,
        1 => Some(cursor.read_u64(&format!("{label} partition_map_version"))?),
        _ => {
            return Err(corrupt(&format!(
                "{label} invalid partition_map_version tag"
            )));
        }
    };
    let pm_digest_tag = cursor.read_u8(&format!("{label} partition_map_digest tag"))?;
    let partition_map_digest = match pm_digest_tag {
        0 => None,
        1 => Some(read_len_prefixed_str(cursor, "partition_map_digest")?),
        _ => {
            return Err(corrupt(&format!(
                "{label} invalid partition_map_digest tag"
            )));
        }
    };
    Ok(FreshnessBinding {
        tenant,
        logical_index,
        shard_count,
        partition_map_version,
        partition_map_digest,
    })
}

fn write_shard_bitset(out: &mut Vec<u8>, bits: &ShardBitSet) -> Result<()> {
    let word_count = bits.len().div_ceil(64);
    let word_count_u32 = u32::try_from(word_count)
        .map_err(|_| corrupt("changed shard bitmap word_count overflow"))?;
    out.extend_from_slice(&word_count_u32.to_le_bytes());
    let mut words = vec![0u64; word_count];
    for shard in bits.iter_ones() {
        words[shard >> 6] |= 1u64 << (shard & 63);
    }
    write_u64_slice(out, &words);
    Ok(())
}

fn read_shard_bitset(
    cursor: &mut ByteCursor<'_>,
    shard_count: usize,
    label: &str,
) -> Result<ShardBitSet> {
    let expected_words = shard_count.div_ceil(64);
    let encoded_words = cursor.read_u32(&format!("{label} bitset word_count"))? as usize;
    if encoded_words != expected_words {
        return Err(corrupt(&format!("{label} bitset word_count mismatch")));
    }
    let words = read_u64_vec(cursor, expected_words, &format!("{label} bitset words"))?;
    let mut bits = ShardBitSet::new(shard_count);
    for (word_idx, mut word) in words.into_iter().enumerate() {
        if word_idx + 1 == expected_words {
            let rem = shard_count & 63;
            if rem != 0 {
                let valid_mask = (1u64 << rem) - 1;
                if (word & !valid_mask) != 0 {
                    return Err(corrupt(&format!(
                        "{label} bitset has non-zero unused padding bits"
                    )));
                }
            }
        }
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            let shard = (word_idx << 6) | bit;
            if !bits.insert(shard) {
                return Err(corrupt(&format!("{label} bitset shard index invalid")));
            }
            word &= word - 1;
        }
    }
    Ok(bits)
}

fn write_u64_slice(out: &mut Vec<u8>, values: &[u64]) {
    for &value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn read_u64_vec(cursor: &mut ByteCursor<'_>, count: usize, label: &str) -> Result<Vec<u64>> {
    if count > MAX_LOGICAL_SHARDS {
        return Err(corrupt(&format!("{label} count exceeds limit")));
    }
    let byte_len = count
        .checked_mul(size_of::<u64>())
        .ok_or_else(|| corrupt(&format!("{label} byte length overflow")))?;
    let raw = cursor.take(byte_len, label)?;
    let mut values = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(size_of::<u64>()) {
        let arr: [u8; 8] = chunk
            .try_into()
            .map_err(|_| corrupt(&format!("{label} truncated")))?;
        values.push(u64::from_le_bytes(arr));
    }
    Ok(values)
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

fn encode_framed(
    magic: &[u8; 5],
    payload: &[u8],
    max_uncompressed: usize,
    label: &str,
) -> Result<Bytes> {
    if payload.is_empty() || payload.len() > max_uncompressed {
        return Err(Error::Capacity(format!(
            "{label} uncompressed length outside permitted bounds"
        )));
    }
    let uncompressed_len = u32::try_from(payload.len())
        .map_err(|_| Error::Capacity(format!("{label} framing length overflow")))?;
    let mut out = BoundedVecWriter {
        buf: Vec::with_capacity(FRAME_HEADER_BYTES.saturating_add(payload.len().min(4096))),
        limit: MAX_BATCH_BYTES,
    };
    out.buf.extend_from_slice(magic);
    out.buf.extend_from_slice(&uncompressed_len.to_le_bytes());

    let mut encoder = zstd::stream::write::Encoder::new(out, SNAPSHOT_FRESHNESS_ZSTD_LEVEL)
        .map_err(|_| corrupt(&format!("{label} zstd encoder init failed")))?;
    encoder
        .set_pledged_src_size(Some(payload.len() as u64))
        .map_err(|_| corrupt(&format!("{label} zstd encoder size init failed")))?;
    encoder
        .window_log(SNAPSHOT_FRESHNESS_ZSTD_WINDOW_LOG)
        .map_err(|_| corrupt(&format!("{label} zstd encoder window init failed")))?;
    match encoder.write_all(payload) {
        Ok(()) => {}
        Err(err) if err.kind() == io::ErrorKind::WriteZero => {
            return Err(Error::Capacity(format!(
                "{label} exceeds 1 MiB object limit"
            )));
        }
        Err(_) => return Err(corrupt(&format!("{label} compression failed"))),
    }
    let finished = match encoder.finish() {
        Ok(writer) => writer,
        Err(err) if err.kind() == io::ErrorKind::WriteZero => {
            return Err(Error::Capacity(format!(
                "{label} exceeds 1 MiB object limit"
            )));
        }
        Err(_) => return Err(corrupt(&format!("{label} compression finish failed"))),
    };
    Ok(Bytes::from(finished.buf))
}

fn decode_framed_at(
    bytes: &[u8],
    offset: usize,
    magic: &[u8; 5],
    max_uncompressed: usize,
    label: &str,
) -> Result<(Vec<u8>, usize)> {
    let header_end = offset
        .checked_add(FRAME_HEADER_BYTES)
        .ok_or_else(|| corrupt(&format!("{label} framing offset overflow")))?;
    if header_end >= bytes.len() {
        return Err(corrupt(&format!("{label} truncated framing header")));
    }
    let available = bytes.len() - offset;
    if available > MAX_BATCH_BYTES {
        return Err(corrupt(&format!("{label} payload exceeds maximum size")));
    }
    let frame = &bytes[offset..];
    if &frame[..magic.len()] != magic {
        return Err(corrupt(&format!("{label} invalid framing magic")));
    }
    let len_bytes: [u8; 4] = frame[magic.len()..FRAME_HEADER_BYTES]
        .try_into()
        .map_err(|_| corrupt(&format!("{label} invalid framing length")))?;
    let uncompressed_len = u32::from_le_bytes(len_bytes) as usize;
    if uncompressed_len == 0 || uncompressed_len > max_uncompressed {
        return Err(corrupt(&format!("{label} uncompressed length invalid")));
    }
    let compressed = &frame[FRAME_HEADER_BYTES..];
    let mut decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(compressed))
        .map_err(|_| corrupt(&format!("{label} invalid zstd stream")))?;
    decoder
        .window_log_max(SNAPSHOT_FRESHNESS_ZSTD_WINDOW_LOG)
        .map_err(|_| corrupt(&format!("{label} zstd decoder window init failed")))?;
    let mut decoder = decoder.single_frame();

    let mut payload = Vec::with_capacity(uncompressed_len.min(DECODE_CHUNK_BYTES));
    let mut chunk = [0u8; DECODE_CHUNK_BYTES];
    loop {
        let n = decoder
            .read(&mut chunk)
            .map_err(|_| corrupt(&format!("{label} corrupt zstd payload")))?;
        if n == 0 {
            break;
        }
        let next_len = payload
            .len()
            .checked_add(n)
            .filter(|&total| total <= uncompressed_len)
            .ok_or_else(|| {
                corrupt(&format!(
                    "{label} decompressed length exceeded header claim"
                ))
            })?;
        payload.extend_from_slice(&chunk[..n]);
        debug_assert_eq!(payload.len(), next_len);
    }
    if payload.len() != uncompressed_len {
        return Err(corrupt(&format!("{label} decompressed length mismatch")));
    }
    let cursor = decoder.finish();
    let consumed = usize::try_from(cursor.position())
        .ok()
        .and_then(|pos| header_end.checked_add(pos))
        .ok_or_else(|| corrupt(&format!("{label} consumed length overflow")))?;
    Ok((payload, consumed))
}

/// Authoritative mutable head pointer fencing snapshot freshness reads and writes
/// for one logical index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreshnessHead {
    pub format_version: u32,
    pub binding: FreshnessBinding,
    pub index_incarnation: String,
    pub epoch: u64,
    pub bitmap_ref: ObjectRef,
    pub updated_at_ms: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub publish_fencing: bool,
}

impl FreshnessHead {
    /// Validates version, binding, incarnation, and immutable bitmap reference scope.
    pub fn validate(&self) -> Result<()> {
        if self.format_version != FRESHNESS_HEAD_FORMAT_VERSION {
            return Err(corrupt("unsupported freshness head format_version"));
        }
        self.binding.validate()?;
        validate_binding_str(&self.index_incarnation, "index_incarnation")?;
        validate_freshness_bitmap_ref(&self.binding, self.epoch, &self.bitmap_ref)?;
        Ok(())
    }

    /// Serializes this validated head to bounded JSON.
    pub fn encode_json(&self) -> Result<Bytes> {
        self.validate()?;
        let encoded =
            serde_json::to_vec(self).map_err(|_| corrupt("failed to serialize freshness head"))?;
        if encoded.len() > MAX_FRESHNESS_HEAD_BYTES {
            return Err(Error::Capacity(
                "freshness head exceeds maximum JSON size".into(),
            ));
        }
        Ok(Bytes::from(encoded))
    }

    /// Decodes and validates a bounded JSON [`FreshnessHead`] payload, rejecting
    /// trailing bytes, unknown fields, and unsupported format versions.
    pub fn decode_json(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() || bytes.len() > MAX_FRESHNESS_HEAD_BYTES {
            return Err(corrupt("freshness head payload size invalid"));
        }
        let mut de = serde_json::Deserializer::from_slice(bytes);
        let head = FreshnessHead::deserialize(&mut de)
            .map_err(|_| corrupt("invalid freshness head JSON encoding"))?;
        de.end()
            .map_err(|_| corrupt("trailing bytes in freshness head JSON"))?;
        head.validate()?;
        Ok(head)
    }
}

/// Returns the authoritative CAS head key for one logical index:
/// `v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/head`.
pub fn freshness_head_key(tenant: &str, logical_index: &str) -> Result<String> {
    s3v_format::layout::validate_resource_id(tenant).map_err(Error::from)?;
    s3v_format::layout::validate_resource_id(logical_index).map_err(Error::from)?;
    let key = format!("v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/head");
    s3v_format::layout::checked_path(&key).map_err(Error::from)?;
    Ok(key)
}

/// Returns the immutable bitmap object key for one publication epoch:
/// `v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps/{epoch:020}/{uuid}`.
pub fn freshness_bitmap_key(
    tenant: &str,
    logical_index: &str,
    epoch: u64,
    uuid: uuid::Uuid,
) -> Result<String> {
    if epoch == 0 {
        return Err(Error::Invalid(
            "freshness bitmap epoch must be positive".into(),
        ));
    }
    s3v_format::layout::validate_resource_id(tenant).map_err(Error::from)?;
    s3v_format::layout::validate_resource_id(logical_index).map_err(Error::from)?;
    let key = format!(
        "v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps/{epoch:020}/{uuid}"
    );
    s3v_format::layout::checked_path(&key).map_err(Error::from)?;
    Ok(key)
}

fn validate_freshness_bitmap_ref(
    binding: &FreshnessBinding,
    epoch: u64,
    bitmap_ref: &ObjectRef,
) -> Result<()> {
    if epoch == 0 {
        return Err(corrupt("freshness bitmap_ref epoch must be positive"));
    }
    if bitmap_ref.bytes == 0 {
        return Err(corrupt("freshness bitmap_ref bytes must be non-zero"));
    }
    if bitmap_ref.sha256.len() != 64
        || !bitmap_ref
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(corrupt(
            "freshness bitmap_ref sha256 must be 64 lowercase hex characters",
        ));
    }
    let expected_prefix = format!(
        "v1/tenants/{}/indexes/{}/snapshot-freshness/bitmaps/{epoch:020}/",
        binding.tenant, binding.logical_index
    );
    let Some(suffix) = bitmap_ref.key.strip_prefix(&expected_prefix) else {
        return Err(corrupt(
            "freshness bitmap_ref key does not match tenant, index, or epoch",
        ));
    };
    uuid::Uuid::parse_str(suffix)
        .ok()
        .filter(|parsed| parsed.to_string() == suffix)
        .ok_or_else(|| corrupt("freshness bitmap_ref UUID suffix invalid"))?;
    s3v_format::layout::checked_path(&bitmap_ref.key).map_err(Error::from)?;
    Ok(())
}

fn require_head_etag(version: &ObjectVersion) -> Result<&str> {
    version
        .as_deref()
        .filter(|tag| !tag.is_empty())
        .ok_or_else(|| corrupt("freshness head missing ETag for CAS update"))
}

fn validate_head_authority(
    head: &FreshnessHead,
    binding: &FreshnessBinding,
    incarnation: &str,
) -> Result<()> {
    if head.binding != *binding || head.index_incarnation != incarnation {
        return Err(Error::Fenced);
    }
    Ok(())
}

/// Loads and validates the authoritative [`FreshnessHead`] for `(tenant, logical_index)`.
///
/// Returns `Ok(None)` only when the object does not exist (`NotFound`). Dependency,
/// transport, corruption, scope mismatch, and unsupported-version errors fail closed.
pub async fn load_freshness_head(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
) -> Result<Option<(FreshnessHead, ObjectVersion)>> {
    let head_key = freshness_head_key(tenant, logical_index)?;
    let Some((raw, version)) = blobs.read_cas_bytes(&head_key).await? else {
        return Ok(None);
    };
    let head = FreshnessHead::decode_json(&raw)?;
    if head.binding.tenant != tenant || head.binding.logical_index != logical_index {
        return Err(corrupt("freshness head scope mismatch"));
    }
    Ok(Some((head, version)))
}

/// Fetches, integrity-checks, decodes, and validates an immutable [`ChangedShardBitmap`].
///
/// Fails closed if the object checksum/length check fails in `BlobStore::get`, if the
/// key scope does not match `(expected_binding, expected_epoch)`, or if the decoded
/// bitmap binding or epoch disagrees with the caller's expectations.
pub async fn load_freshness_bitmap(
    blobs: &dyn BlobStore,
    expected_binding: &FreshnessBinding,
    expected_epoch: u64,
    bitmap_ref: &ObjectRef,
) -> Result<ChangedShardBitmap> {
    expected_binding.validate()?;
    validate_freshness_bitmap_ref(expected_binding, expected_epoch, bitmap_ref)?;
    let raw = blobs.get(bitmap_ref).await?;
    let bitmap = ChangedShardBitmap::decode(&raw)?;
    if bitmap.binding() != expected_binding {
        return Err(corrupt("freshness bitmap binding mismatch"));
    }
    if bitmap.epoch() != expected_epoch {
        return Err(corrupt("freshness bitmap epoch mismatch"));
    }
    Ok(bitmap)
}

async fn upload_bitmap_object(
    blobs: &dyn BlobStore,
    binding: &FreshnessBinding,
    epoch: u64,
    bitmap: &ChangedShardBitmap,
) -> Result<ObjectRef> {
    let encoded = bitmap.encode()?;
    let key = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        epoch,
        uuid::Uuid::new_v4(),
    )?;
    blobs.put(&key, encoded).await
}

/// Marks `dirty_shards` as having active writers in the authoritative [`FreshnessHead`]
/// using compare-and-swap with bounded retries.
///
/// - Returns `Ok(None)` when no [`FreshnessHead`] exists yet (opt-in / zero overhead).
/// - Fails closed with [`Error::Fenced`] if the head's binding or `index_incarnation`
///   mismatches.
/// - Returns `Ok(Some(head.epoch))` with **0 PUTs** when every shard in `dirty_shards`
///   already has its active-writer bit set.
/// - Otherwise merges `dirty_shards` into `active_writer_mask` without clearing any
///   other writer's bit, uploads a new immutable bitmap at `epoch + 1`, and CAS-swaps
///   the head.
pub async fn cas_mark_shards_active(
    blobs: &dyn BlobStore,
    binding: &FreshnessBinding,
    incarnation: &str,
    dirty_shards: &[usize],
    now_ms: u64,
) -> Result<Option<u64>> {
    binding.validate()?;
    validate_binding_str(incarnation, "index_incarnation")?;
    for &shard in dirty_shards {
        if shard >= binding.shard_count {
            return Err(corrupt("dirty shard ordinal out of bounds"));
        }
    }
    let head_key = freshness_head_key(&binding.tenant, &binding.logical_index)?;

    for _ in 0..DEFAULT_FRESHNESS_CAS_RETRIES {
        let Some((head, version)) =
            load_freshness_head(blobs, &binding.tenant, &binding.logical_index).await?
        else {
            return Ok(None);
        };
        validate_head_authority(&head, binding, incarnation)?;
        if dirty_shards.is_empty() && !head.publish_fencing {
            return Ok(Some(head.epoch));
        }

        let current = load_freshness_bitmap(blobs, binding, head.epoch, &head.bitmap_ref).await?;
        if !head.publish_fencing
            && dirty_shards
                .iter()
                .all(|&shard| current.active_writer_mask().contains(shard))
        {
            return Ok(Some(head.epoch));
        }

        let etag = require_head_etag(&version)?;
        let next_epoch = head
            .epoch
            .checked_add(1)
            .ok_or_else(|| corrupt("freshness epoch overflow"))?;
        let mut next_mask = current.active_writer_mask().clone();
        for &shard in dirty_shards {
            next_mask.insert(shard);
        }
        let next_bitmap = ChangedShardBitmap::new(
            binding.clone(),
            next_epoch,
            next_mask,
            current.shard_generations().to_vec(),
            current.covered_wal_positions().to_vec(),
        )?;
        let bitmap_ref = upload_bitmap_object(blobs, binding, next_epoch, &next_bitmap).await?;
        let next_head = FreshnessHead {
            format_version: FRESHNESS_HEAD_FORMAT_VERSION,
            binding: binding.clone(),
            index_incarnation: incarnation.to_owned(),
            epoch: next_epoch,
            bitmap_ref,
            updated_at_ms: now_ms,
            publish_fencing: false,
        };
        match blobs
            .cas_put_bytes(&head_key, next_head.encode_json()?, Some(etag))
            .await
        {
            Ok(()) => return Ok(Some(next_epoch)),
            Err(Error::GenerationConflict) => continue,
            Err(err) => return Err(err),
        }
    }
    Err(Error::GenerationConflict)
}

/// Publishes settled `(shard, generation, covered_wal_position)` cuts and clears
/// `active_writer_mask` ONLY for the listed shards against an explicit pre-scan
/// `(expected_epoch, expected_etag)`.
///
/// Fails closed with [`Error::GenerationConflict`] if any concurrent writer or
/// publisher updated the head after the caller captured `(expected_epoch, expected_etag)`
/// (no silent reload-and-reapply of stale cuts).
///
/// Returns `Ok(None)` when no [`FreshnessHead`] exists yet, and `Ok(Some(head.epoch))`
/// with **0 PUTs** when every update already matches the published bitmap.
#[allow(clippy::too_many_arguments)]
pub async fn cas_publish_clean_shards(
    blobs: &dyn BlobStore,
    binding: &FreshnessBinding,
    incarnation: &str,
    expected_epoch: u64,
    expected_etag: &str,
    updates: &[(usize, u64, u64)],
    now_ms: u64,
) -> Result<Option<u64>> {
    binding.validate()?;
    validate_binding_str(incarnation, "index_incarnation")?;
    if expected_etag.is_empty() {
        return Err(corrupt("freshness head missing ETag for CAS update"));
    }
    let mut cleared = HashSet::with_capacity(updates.len());
    for &(shard, _, _) in updates {
        if shard >= binding.shard_count {
            return Err(corrupt("clean shard ordinal out of bounds"));
        }
        cleared.insert(shard);
    }
    let head_key = freshness_head_key(&binding.tenant, &binding.logical_index)?;

    let Some((head, version)) =
        load_freshness_head(blobs, &binding.tenant, &binding.logical_index).await?
    else {
        return Ok(None);
    };
    validate_head_authority(&head, binding, incarnation)?;
    let current_etag = require_head_etag(&version)?;
    if head.epoch != expected_epoch || current_etag != expected_etag {
        return Err(Error::GenerationConflict);
    }
    if updates.is_empty() && !head.publish_fencing {
        return Ok(Some(head.epoch));
    }

    let current = load_freshness_bitmap(blobs, binding, head.epoch, &head.bitmap_ref).await?;
    let mut next_gens = current.shard_generations().to_vec();
    let mut next_wals = current.covered_wal_positions().to_vec();
    let mut changed = false;

    for &(shard, generation, covered_wal) in updates {
        if current.active_writer_mask().contains(shard) {
            changed = true;
        }
        if next_gens[shard] != generation {
            next_gens[shard] = generation;
            changed = true;
        }
        if next_wals[shard] != covered_wal {
            next_wals[shard] = covered_wal;
            changed = true;
        }
    }
    if !changed && !head.publish_fencing {
        return Ok(Some(head.epoch));
    }

    let next_epoch = head
        .epoch
        .checked_add(1)
        .ok_or_else(|| corrupt("freshness epoch overflow"))?;
    let mut next_mask = ShardBitSet::new(binding.shard_count);
    for active_shard in current.active_writer_mask().iter_ones() {
        if !cleared.contains(&active_shard) {
            next_mask.insert(active_shard);
        }
    }
    let next_bitmap =
        ChangedShardBitmap::new(binding.clone(), next_epoch, next_mask, next_gens, next_wals)?;
    let bitmap_ref = upload_bitmap_object(blobs, binding, next_epoch, &next_bitmap).await?;
    let next_head = FreshnessHead {
        format_version: FRESHNESS_HEAD_FORMAT_VERSION,
        binding: binding.clone(),
        index_incarnation: incarnation.to_owned(),
        epoch: next_epoch,
        bitmap_ref,
        updated_at_ms: now_ms,
        publish_fencing: false,
    };
    blobs
        .cas_put_bytes(&head_key, next_head.encode_json()?, Some(expected_etag))
        .await?;
    Ok(Some(next_epoch))
}

fn build_all_active_bitmap(
    binding: &FreshnessBinding,
    epoch: u64,
    shard_generations: Vec<u64>,
    covered_wal_positions: Vec<u64>,
) -> Result<ChangedShardBitmap> {
    let mut mask = ShardBitSet::new(binding.shard_count);
    for shard in 0..binding.shard_count {
        mask.insert(shard);
    }
    ChangedShardBitmap::new(
        binding.clone(),
        epoch,
        mask,
        shard_generations,
        covered_wal_positions,
    )
}

/// Strictly create-only publication of an initial authoritative [`FreshnessHead`]
/// and [`ChangedShardBitmap`] at epoch `1`.
///
/// Fails closed with [`Error::GenerationConflict`] if any head already exists.
/// Each entry in `shard_cuts` is `(generation, covered_wal_position, active_or_dirty)`.
pub async fn publish_initial_freshness_authority(
    blobs: &dyn BlobStore,
    binding: &FreshnessBinding,
    incarnation: &str,
    shard_cuts: &[(u64, u64, bool)],
    now_ms: u64,
) -> Result<FreshnessHead> {
    binding.validate()?;
    validate_binding_str(incarnation, "index_incarnation")?;
    if shard_cuts.len() != binding.shard_count {
        return Err(corrupt(
            "freshness shard_cuts length must equal binding shard_count",
        ));
    }

    let head_key = freshness_head_key(&binding.tenant, &binding.logical_index)?;
    if load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
        .await?
        .is_some()
    {
        return Err(Error::GenerationConflict);
    }

    let next_epoch = 1u64;
    let mut mask = ShardBitSet::new(binding.shard_count);
    let mut gens = Vec::with_capacity(binding.shard_count);
    let mut wals = Vec::with_capacity(binding.shard_count);
    for (shard, &(generation, covered_wal, active_or_dirty)) in shard_cuts.iter().enumerate() {
        if active_or_dirty {
            mask.insert(shard);
        }
        gens.push(generation);
        wals.push(covered_wal);
    }

    let bitmap = ChangedShardBitmap::new(binding.clone(), next_epoch, mask, gens, wals)?;
    let bitmap_ref = upload_bitmap_object(blobs, binding, next_epoch, &bitmap).await?;
    let head = FreshnessHead {
        format_version: FRESHNESS_HEAD_FORMAT_VERSION,
        binding: binding.clone(),
        index_incarnation: incarnation.to_owned(),
        epoch: next_epoch,
        bitmap_ref,
        updated_at_ms: now_ms,
        publish_fencing: false,
    };
    blobs
        .cas_put_bytes(&head_key, head.encode_json()?, None)
        .await?;
    Ok(head)
}

/// Transitions an existing [`FreshnessHead`] from `expected_old_binding` to
/// `new_binding` for the same `incarnation`, installing a conservative all-active
/// barrier bitmap at `head.epoch + 1`.
///
/// - Returns `Ok(None)` when no head exists.
/// - Returns `Ok(Some(head))` with **0 PUTs** if already transitioned to `(new_binding, incarnation)`.
/// - Fails closed with [`Error::Fenced`] if the current head matches neither
///   `(expected_old_binding, incarnation)` nor `(new_binding, incarnation)`.
pub async fn transition_freshness_authority_for_topology(
    blobs: &dyn BlobStore,
    expected_old_binding: &FreshnessBinding,
    new_binding: &FreshnessBinding,
    incarnation: &str,
    now_ms: u64,
) -> Result<Option<FreshnessHead>> {
    expected_old_binding.validate()?;
    new_binding.validate()?;
    validate_binding_str(incarnation, "index_incarnation")?;
    if expected_old_binding.tenant != new_binding.tenant
        || expected_old_binding.logical_index != new_binding.logical_index
    {
        return Err(corrupt(
            "freshness topology transition cannot change tenant or logical_index",
        ));
    }

    let head_key = freshness_head_key(&new_binding.tenant, &new_binding.logical_index)?;
    for _ in 0..DEFAULT_FRESHNESS_CAS_RETRIES {
        let Some((head, version)) =
            load_freshness_head(blobs, &new_binding.tenant, &new_binding.logical_index).await?
        else {
            return Ok(None);
        };
        if head.binding == *new_binding && head.index_incarnation == incarnation {
            return Ok(Some(head));
        }
        validate_head_authority(&head, expected_old_binding, incarnation)?;

        let etag = require_head_etag(&version)?;
        let next_epoch = head
            .epoch
            .checked_add(1)
            .ok_or_else(|| corrupt("freshness epoch overflow"))?;
        let next_bitmap = build_all_active_bitmap(
            new_binding,
            next_epoch,
            vec![0u64; new_binding.shard_count],
            vec![0u64; new_binding.shard_count],
        )?;
        let bitmap_ref = upload_bitmap_object(blobs, new_binding, next_epoch, &next_bitmap).await?;
        let next_head = FreshnessHead {
            format_version: FRESHNESS_HEAD_FORMAT_VERSION,
            binding: new_binding.clone(),
            index_incarnation: incarnation.to_owned(),
            epoch: next_epoch,
            bitmap_ref,
            updated_at_ms: now_ms,
            publish_fencing: false,
        };
        match blobs
            .cas_put_bytes(&head_key, next_head.encode_json()?, Some(etag))
            .await
        {
            Ok(()) => return Ok(Some(next_head)),
            Err(Error::GenerationConflict) => continue,
            Err(err) => return Err(err),
        }
    }
    Err(Error::GenerationConflict)
}

/// CAS-replaces an older incarnation's [`FreshnessHead`] with a conservative
/// all-active barrier head for `(new_binding, new_incarnation)` at `expected_old_epoch + 1`.
pub async fn reset_freshness_authority_for_new_incarnation(
    blobs: &dyn BlobStore,
    expected_old_epoch: u64,
    expected_old_etag: &str,
    new_binding: &FreshnessBinding,
    new_incarnation: &str,
    now_ms: u64,
) -> Result<FreshnessHead> {
    new_binding.validate()?;
    validate_binding_str(new_incarnation, "index_incarnation")?;
    if expected_old_etag.is_empty() {
        return Err(corrupt("freshness head missing ETag for incarnation reset"));
    }

    let head_key = freshness_head_key(&new_binding.tenant, &new_binding.logical_index)?;
    let next_epoch = expected_old_epoch
        .checked_add(1)
        .ok_or_else(|| corrupt("freshness epoch overflow"))?;
    let next_bitmap = build_all_active_bitmap(
        new_binding,
        next_epoch,
        vec![0u64; new_binding.shard_count],
        vec![0u64; new_binding.shard_count],
    )?;
    let bitmap_ref = upload_bitmap_object(blobs, new_binding, next_epoch, &next_bitmap).await?;
    let next_head = FreshnessHead {
        format_version: FRESHNESS_HEAD_FORMAT_VERSION,
        binding: new_binding.clone(),
        index_incarnation: new_incarnation.to_owned(),
        epoch: next_epoch,
        bitmap_ref,
        updated_at_ms: now_ms,
        publish_fencing: false,
    };
    blobs
        .cas_put_bytes(&head_key, next_head.encode_json()?, Some(expected_old_etag))
        .await?;
    Ok(next_head)
}

/// Marks every shard in the current [`FreshnessHead`] active using bounded CAS retries.
///
/// - Returns `Ok(None)` when no head exists.
/// - Returns `Ok(Some(head.epoch))` with **0 PUTs** when all shards are already active.
/// - Otherwise marks all `head.binding.shard_count` shards active at `head.epoch + 1`.
pub async fn cas_mark_all_shards_active(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
) -> Result<Option<u64>> {
    let head_key = freshness_head_key(tenant, logical_index)?;

    for _ in 0..DEFAULT_FRESHNESS_CAS_RETRIES {
        let Some((head, version)) = load_freshness_head(blobs, tenant, logical_index).await? else {
            return Ok(None);
        };
        let current =
            load_freshness_bitmap(blobs, &head.binding, head.epoch, &head.bitmap_ref).await?;
        if !head.publish_fencing
            && (0..head.binding.shard_count).all(|s| current.active_writer_mask().contains(s))
        {
            return Ok(Some(head.epoch));
        }

        let etag = require_head_etag(&version)?;
        let next_epoch = head
            .epoch
            .checked_add(1)
            .ok_or_else(|| corrupt("freshness epoch overflow"))?;
        let next_bitmap = build_all_active_bitmap(
            &head.binding,
            next_epoch,
            current.shard_generations().to_vec(),
            current.covered_wal_positions().to_vec(),
        )?;
        let bitmap_ref =
            upload_bitmap_object(blobs, &head.binding, next_epoch, &next_bitmap).await?;
        let next_head = FreshnessHead {
            format_version: FRESHNESS_HEAD_FORMAT_VERSION,
            binding: head.binding.clone(),
            index_incarnation: head.index_incarnation.clone(),
            epoch: next_epoch,
            bitmap_ref,
            updated_at_ms: now_ms,
            publish_fencing: false,
        };
        match blobs
            .cas_put_bytes(&head_key, next_head.encode_json()?, Some(etag))
            .await
        {
            Ok(()) => return Ok(Some(next_epoch)),
            Err(Error::GenerationConflict) => continue,
            Err(err) => return Err(err),
        }
    }
    Err(Error::GenerationConflict)
}

/// Summary of one bounded [`gc_unreferenced_freshness_bitmaps`] pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FreshnessGcReport {
    pub scanned: usize,
    pub deleted: usize,
    pub skipped_live: usize,
    pub skipped_recent_epoch: usize,
    pub skipped_grace: usize,
    pub skipped_malformed: usize,
}

const MAX_FRESHNESS_GC_SCAN: usize = 4096;
const FRESHNESS_GC_PAGE_SIZE: usize = 256;

fn parse_freshness_bitmap_epoch(tenant: &str, logical_index: &str, key: &str) -> Option<u64> {
    let prefix = format!("v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps/");
    let rest = key.strip_prefix(&prefix)?;
    let (epoch_str, uuid_str) = rest.split_once('/')?;
    if uuid_str.contains('/')
        || epoch_str.len() != 20
        || !epoch_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let epoch = epoch_str.parse::<u64>().ok()?;
    if epoch == 0 || format!("{epoch:020}") != epoch_str {
        return None;
    }
    uuid::Uuid::parse_str(uuid_str)
        .ok()
        .filter(|parsed| parsed.to_string() == uuid_str)?;
    Some(epoch)
}

/// Reclaims aged, unreferenced snapshot freshness bitmaps for `(tenant, logical_index)`.
///
/// Lists candidate bitmaps (bounded), reads the authoritative [`FreshnessHead`]
/// **after** listing, and strictly preserves:
/// - `cur_head.bitmap_ref.key` (`skipped_live`),
/// - any bitmap with `epoch >= cur_head.epoch` (`skipped_recent_epoch`),
/// - any object younger than `grace_ms` (`skipped_grace`).
///
/// Deletes at most `max_deletes` confirmed-obsolete bitmaps.
pub async fn gc_unreferenced_freshness_bitmaps(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
    now_ms: u64,
    grace_ms: u64,
    max_deletes: usize,
) -> Result<FreshnessGcReport> {
    s3v_format::layout::validate_resource_id(tenant).map_err(Error::from)?;
    s3v_format::layout::validate_resource_id(logical_index).map_err(Error::from)?;
    if max_deletes == 0 {
        return Ok(FreshnessGcReport::default());
    }

    let list_prefix =
        format!("v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps");
    let exact_prefix = format!("{list_prefix}/");

    let mut candidates = Vec::new();
    let mut after: Option<String> = None;
    while candidates.len() < MAX_FRESHNESS_GC_SCAN {
        let page_limit = (MAX_FRESHNESS_GC_SCAN - candidates.len()).min(FRESHNESS_GC_PAGE_SIZE);
        let page = blobs
            .list_freshness_bitmaps(&list_prefix, after.as_deref(), page_limit)
            .await?;
        if page.entries.is_empty() {
            break;
        }
        after = page.entries.last().map(|meta| meta.location.to_string());
        candidates.extend(page.entries);
        if !page.has_more {
            break;
        }
    }
    if candidates.is_empty() {
        return Ok(FreshnessGcReport::default());
    }

    // Read authoritative head AFTER listing so any bitmap published before/during
    // listing is visible before we classify any object as obsolete.
    let Some((cur_head, _)) = load_freshness_head(blobs, tenant, logical_index).await? else {
        return Ok(FreshnessGcReport {
            scanned: candidates.len(),
            ..FreshnessGcReport::default()
        });
    };

    let mut report = FreshnessGcReport::default();
    for meta in candidates {
        let key = meta.location.to_string();
        if !key.starts_with(&exact_prefix) {
            continue;
        }
        report.scanned += 1;
        if key == cur_head.bitmap_ref.key {
            report.skipped_live += 1;
            continue;
        }
        let Some(epoch) = parse_freshness_bitmap_epoch(tenant, logical_index, &key) else {
            report.skipped_malformed += 1;
            continue;
        };
        if epoch >= cur_head.epoch {
            report.skipped_recent_epoch += 1;
            continue;
        }
        let Ok(last_modified_ms) = u64::try_from(meta.last_modified.timestamp_millis()) else {
            report.skipped_grace += 1;
            continue;
        };
        if now_ms < last_modified_ms || now_ms - last_modified_ms < grace_ms {
            report.skipped_grace += 1;
            continue;
        }
        if report.deleted >= max_deletes {
            break;
        }
        blobs
            .delete_freshness_bitmap_orphan(tenant, logical_index, &key, now_ms, last_modified_ms)
            .await?;
        report.deleted += 1;
    }

    Ok(report)
}

/// Replaces an existing [`FreshnessHead`] and [`ChangedShardBitmap`] using strict
/// ETag compare-and-swap against a pre-scan `(expected_epoch, expected_etag)`.
///
/// Fails closed with [`Error::GenerationConflict`] if any concurrent writer or
/// publisher updated the head after the caller captured `(expected_epoch, expected_etag)`.
pub async fn cas_replace_freshness_authority(
    blobs: &dyn BlobStore,
    binding: &FreshnessBinding,
    incarnation: &str,
    expected_epoch: u64,
    expected_etag: &str,
    shard_cuts: &[(u64, u64, bool)],
    now_ms: u64,
) -> Result<FreshnessHead> {
    binding.validate()?;
    validate_binding_str(incarnation, "index_incarnation")?;
    if expected_etag.is_empty() {
        return Err(corrupt("freshness head missing ETag for CAS replace"));
    }
    if shard_cuts.len() != binding.shard_count {
        return Err(corrupt(
            "freshness shard_cuts length must equal binding shard_count",
        ));
    }

    let head_key = freshness_head_key(&binding.tenant, &binding.logical_index)?;
    let next_epoch = expected_epoch
        .checked_add(1)
        .ok_or_else(|| corrupt("freshness epoch overflow"))?;

    let mut mask = ShardBitSet::new(binding.shard_count);
    let mut gens = Vec::with_capacity(binding.shard_count);
    let mut wals = Vec::with_capacity(binding.shard_count);
    for (shard, &(generation, covered_wal, active_or_dirty)) in shard_cuts.iter().enumerate() {
        if active_or_dirty {
            mask.insert(shard);
        }
        gens.push(generation);
        wals.push(covered_wal);
    }

    let bitmap = ChangedShardBitmap::new(binding.clone(), next_epoch, mask, gens, wals)?;
    let bitmap_ref = upload_bitmap_object(blobs, binding, next_epoch, &bitmap).await?;
    let head = FreshnessHead {
        format_version: FRESHNESS_HEAD_FORMAT_VERSION,
        binding: binding.clone(),
        index_incarnation: incarnation.to_owned(),
        epoch: next_epoch,
        bitmap_ref,
        updated_at_ms: now_ms,
        publish_fencing: false,
    };
    blobs
        .cas_put_bytes(&head_key, head.encode_json()?, Some(expected_etag))
        .await?;
    Ok(head)
}

/// Marks the authoritative [`FreshnessHead`] as entering a two-phase publish fence
/// by advancing `epoch` to `expected_epoch + 1` with `publish_fencing = true`.
///
/// While `publish_fencing` is set, writers cannot take the 0-PUT active-mark fast
/// path and must CAS-advance the head (clearing `publish_fencing`), which causes
/// any concurrent publisher's final CAS to fail with [`Error::GenerationConflict`].
pub async fn cas_begin_freshness_publish_fence(
    blobs: &dyn BlobStore,
    binding: &FreshnessBinding,
    incarnation: &str,
    expected_epoch: u64,
    expected_etag: &str,
    current_bitmap: &ChangedShardBitmap,
    now_ms: u64,
) -> Result<(FreshnessHead, String)> {
    binding.validate()?;
    validate_binding_str(incarnation, "index_incarnation")?;
    if expected_etag.is_empty() {
        return Err(corrupt("freshness head missing ETag for publish fence"));
    }
    if current_bitmap.binding() != binding || current_bitmap.epoch() != expected_epoch {
        return Err(corrupt("freshness publish fence bitmap mismatch"));
    }

    let head_key = freshness_head_key(&binding.tenant, &binding.logical_index)?;
    let next_epoch = expected_epoch
        .checked_add(1)
        .ok_or_else(|| corrupt("freshness epoch overflow"))?;
    let next_bitmap = ChangedShardBitmap::new(
        binding.clone(),
        next_epoch,
        current_bitmap.active_writer_mask().clone(),
        current_bitmap.shard_generations().to_vec(),
        current_bitmap.covered_wal_positions().to_vec(),
    )?;
    let bitmap_ref = upload_bitmap_object(blobs, binding, next_epoch, &next_bitmap).await?;
    let next_head = FreshnessHead {
        format_version: FRESHNESS_HEAD_FORMAT_VERSION,
        binding: binding.clone(),
        index_incarnation: incarnation.to_owned(),
        epoch: next_epoch,
        bitmap_ref,
        updated_at_ms: now_ms,
        publish_fencing: true,
    };
    blobs
        .cas_put_bytes(&head_key, next_head.encode_json()?, Some(expected_etag))
        .await?;
    let (reloaded, reloaded_ver) =
        load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
            .await?
            .ok_or(Error::GenerationConflict)?;
    if reloaded.epoch != next_epoch
        || !reloaded.publish_fencing
        || reloaded.binding != *binding
        || reloaded.index_incarnation != incarnation
    {
        return Err(Error::GenerationConflict);
    }
    let fenced_etag = require_head_etag(&reloaded_ver)?.to_owned();
    Ok((reloaded, fenced_etag))
}

/// Cache key identifying one logical index in [`IndexFreshnessCache`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndexFreshnessCacheKey {
    pub tenant: String,
    pub logical_index: String,
}

impl IndexFreshnessCacheKey {
    pub fn new(tenant: impl Into<String>, logical_index: impl Into<String>) -> Self {
        Self {
            tenant: tenant.into(),
            logical_index: logical_index.into(),
        }
    }
}

/// Verified snapshot freshness proof anchored to the monotonic timestamp captured
/// **before** issuing the authoritative `FreshnessHead` GET.
#[derive(Clone, Debug)]
pub struct VerifiedIndexFreshnessProof {
    pub verified_at: Instant,
    pub binding: FreshnessBinding,
    pub incarnation: String,
    pub epoch: u64,
    pub bitmap_ref: ObjectRef,
    pub bitmap: Arc<ChangedShardBitmap>,
}

/// Outcome of one [`IndexFreshnessCache::get_or_refresh_with_stats`] call.
///
/// Distinguishes an authoritative absence (`NotFound`) from a concurrent cache
/// invalidation race so callers only negative-cache true absence.
#[derive(Clone, Debug)]
pub enum FreshnessCacheOutcome {
    Proof(Arc<VerifiedIndexFreshnessProof>),
    Absent,
    Invalidated,
}

/// Observable fetch statistics for one [`IndexFreshnessCache::get_or_refresh`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexFreshnessFetchStats {
    pub head_gets: u64,
    pub bitmap_gets: u64,
    pub reused_bitmap: bool,
    pub singleflight_join: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FlightKey {
    cache_key: IndexFreshnessCacheKey,
    binding: FreshnessBinding,
    incarnation: String,
}

#[derive(Clone, Debug)]
enum FlightErrorKind {
    Invalid(String),
    NotFound,
    AlreadyExists,
    Unauthorized,
    Unsupported(&'static str),
    Fenced,
    IdempotencyConflict,
    GenerationConflict,
    LeaseExpired,
    QuotaExceeded(&'static str),
    PolicyDenied,
    RecoveryProtected,
    Capacity(String),
    Corrupt(String),
    Dependency(String),
    UnknownOutcome,
    Other(String),
}

impl FlightErrorKind {
    fn from_error(err: &Error) -> Self {
        match err {
            Error::Invalid(m) => Self::Invalid(m.clone()),
            Error::NotFound => Self::NotFound,
            Error::AlreadyExists => Self::AlreadyExists,
            Error::Unauthorized => Self::Unauthorized,
            Error::Unsupported(m) => Self::Unsupported(m),
            Error::Fenced => Self::Fenced,
            Error::IdempotencyConflict => Self::IdempotencyConflict,
            Error::GenerationConflict => Self::GenerationConflict,
            Error::LeaseExpired => Self::LeaseExpired,
            Error::QuotaExceeded(m) => Self::QuotaExceeded(m),
            Error::PolicyDenied => Self::PolicyDenied,
            Error::RecoveryProtected => Self::RecoveryProtected,
            Error::Capacity(m) => Self::Capacity(m.clone()),
            Error::Corrupt(m) => Self::Corrupt(m.clone()),
            Error::Dependency(m) => Self::Dependency(m.clone()),
            Error::UnknownOutcome => Self::UnknownOutcome,
            other => Self::Other(other.to_string()),
        }
    }

    fn into_error(self) -> Error {
        match self {
            Self::Invalid(m) => Error::Invalid(m),
            Self::NotFound => Error::NotFound,
            Self::AlreadyExists => Error::AlreadyExists,
            Self::Unauthorized => Error::Unauthorized,
            Self::Unsupported(m) => Error::Unsupported(m),
            Self::Fenced => Error::Fenced,
            Self::IdempotencyConflict => Error::IdempotencyConflict,
            Self::GenerationConflict => Error::GenerationConflict,
            Self::LeaseExpired => Error::LeaseExpired,
            Self::QuotaExceeded(m) => Error::QuotaExceeded(m),
            Self::PolicyDenied => Error::PolicyDenied,
            Self::RecoveryProtected => Error::RecoveryProtected,
            Self::Capacity(m) => Error::Capacity(m),
            Self::Corrupt(m) => Error::Corrupt(m),
            Self::Dependency(m) => Error::Dependency(m),
            Self::UnknownOutcome => Error::UnknownOutcome,
            Self::Other(m) => Error::Dependency(m),
        }
    }
}

#[derive(Clone)]
struct FlightOutcome {
    proof: Arc<VerifiedIndexFreshnessProof>,
    reused_bitmap: bool,
}

enum FlightCellOutcome {
    Proof(FlightOutcome),
    Absent,
    Invalidated,
    Failed(FlightErrorKind),
}

struct RefreshFlight {
    key: FlightKey,
    inv_epoch: u64,
    prior: Option<Arc<VerifiedIndexFreshnessProof>>,
    waiters: AtomicUsize,
    cell: OnceCell<FlightCellOutcome>,
    state: Weak<Mutex<FreshnessCacheState>>,
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for RefreshFlight {
    fn drop(&mut self) {
        if let Some(state_arc) = self.state.upgrade() {
            let mut state = state_arc.lock();
            if let Some(existing) = state.flights.get(&self.key)
                && existing.strong_count() == 0
            {
                state.flights.remove(&self.key);
            }
        }
    }
}

struct FreshnessCacheState {
    max_entries: NonZeroUsize,
    next_inv_epoch: u64,
    floor_inv_epoch: u64,
    inv_epochs: LruCache<IndexFreshnessCacheKey, u64>,
    entries: LruCache<IndexFreshnessCacheKey, Arc<VerifiedIndexFreshnessProof>>,
    flights: HashMap<FlightKey, Weak<RefreshFlight>>,
}

impl FreshnessCacheState {
    fn new(max_entries: NonZeroUsize) -> Self {
        Self {
            max_entries,
            next_inv_epoch: 1,
            floor_inv_epoch: 0,
            inv_epochs: LruCache::new(
                NonZeroUsize::new(MAX_TRACKED_INVALIDATION_KEYS)
                    .expect("MAX_TRACKED_INVALIDATION_KEYS > 0"),
            ),
            entries: LruCache::unbounded(),
            flights: HashMap::new(),
        }
    }

    fn current_inv_epoch(&self, key: &IndexFreshnessCacheKey) -> u64 {
        if let Some(&epoch) = self.inv_epochs.peek(key) {
            return epoch;
        }
        self.floor_inv_epoch
    }

    fn bump_inv_epoch(&mut self, key: IndexFreshnessCacheKey) -> u64 {
        let epoch = self.next_inv_epoch;
        self.next_inv_epoch = self.next_inv_epoch.saturating_add(1);
        if let Some((dropped_key, dropped_epoch)) = self.inv_epochs.push(key, epoch)
            && !self.inv_epochs.contains(&dropped_key)
        {
            self.floor_inv_epoch = self.floor_inv_epoch.max(dropped_epoch.saturating_add(1));
        }
        epoch
    }

    fn insert_proof_if_fresh(
        &mut self,
        key: IndexFreshnessCacheKey,
        captured_inv_epoch: u64,
        proof: Arc<VerifiedIndexFreshnessProof>,
    ) -> bool {
        if self.current_inv_epoch(&key) != captured_inv_epoch {
            return false;
        }
        if let Some(existing) = self.entries.peek(&key)
            && (existing.epoch > proof.epoch
                || (existing.epoch == proof.epoch && existing.verified_at > proof.verified_at))
        {
            return true;
        }
        if !self.entries.contains(&key) {
            while self.entries.len() >= self.max_entries.get() {
                let Some((evicted_key, _)) = self.entries.pop_lru() else {
                    break;
                };
                self.flights.retain(|fk, _| fk.cache_key != evicted_key);
                self.bump_inv_epoch(evicted_key);
            }
        }
        if self.current_inv_epoch(&key) != captured_inv_epoch {
            return false;
        }
        self.entries.put(key, proof);
        true
    }

    fn remove_entry_if_epoch_matches(
        &mut self,
        key: &IndexFreshnessCacheKey,
        captured_inv_epoch: u64,
    ) {
        if self.current_inv_epoch(key) == captured_inv_epoch {
            self.entries.pop(key);
        }
    }

    fn remove_flight_if_same(&mut self, flight: &Arc<RefreshFlight>) {
        if let Some(existing) = self.flights.get(&flight.key)
            && std::ptr::eq(existing.as_ptr(), Arc::as_ptr(flight))
        {
            self.flights.remove(&flight.key);
        }
    }
}

/// Bounded LRU cache of verified [`VerifiedIndexFreshnessProof`] entries with
/// per-key `OnceCell` singleflight coalescing and invalidation-epoch fencing.
///
/// - When `max_staleness > Duration::ZERO` and a cached proof is still within
///   `max_staleness`, returns it with 0 GETs.
/// - On TTL expiry, concurrent callers for the same `(tenant, logical_index,
///   binding, incarnation)` coalesce onto a single authoritative `FreshnessHead`
///   GET (and reuse `Arc<ChangedShardBitmap>` when `bitmap_ref` and `epoch` are
///   unchanged).
/// - When `max_staleness == Duration::ZERO`, strong reads bypass both cached
///   proofs and any pre-existing in-flight refresh.
/// - Any error, corruption, incarnation/binding mismatch, or future version fails
///   closed without extending any cached proof.
pub struct IndexFreshnessCache {
    state: Arc<Mutex<FreshnessCacheState>>,
}

impl Default for IndexFreshnessCache {
    fn default() -> Self {
        Self::new(DEFAULT_FRESHNESS_CACHE_CAPACITY)
    }
}

impl IndexFreshnessCache {
    /// Creates an empty cache bounded to `max_entries` indexes (clamped to `>= 1`).
    pub fn new(max_entries: usize) -> Self {
        let cap = NonZeroUsize::new(max_entries.max(1)).expect("cap >= 1");
        Self {
            state: Arc::new(Mutex::new(FreshnessCacheState::new(cap))),
        }
    }

    /// Returns the configured maximum number of cached indexes.
    pub fn max_entries(&self) -> usize {
        self.state.lock().max_entries.get()
    }

    /// Returns the number of currently cached index proofs.
    pub fn len(&self) -> usize {
        self.state.lock().entries.len()
    }

    /// Returns `true` when no index proofs are currently cached.
    pub fn is_empty(&self) -> bool {
        self.state.lock().entries.is_empty()
    }

    /// Returns the number of currently registered singleflight refreshes.
    pub fn active_flights(&self) -> usize {
        self.state.lock().flights.len()
    }

    /// Returns the total number of live callers attached to active singleflight
    /// refreshes for `(tenant, logical_index)`.
    pub fn flight_waiters(&self, tenant: &str, logical_index: &str) -> usize {
        let state = self.state.lock();
        state
            .flights
            .iter()
            .filter(|(fk, _)| {
                fk.cache_key.tenant == tenant && fk.cache_key.logical_index == logical_index
            })
            .filter_map(|(_, weak)| weak.upgrade())
            .map(|flight| flight.waiters.load(Ordering::Acquire))
            .sum()
    }

    /// Peeks at the cached proof for `(tenant, logical_index)` without updating LRU order.
    pub fn peek(
        &self,
        tenant: &str,
        logical_index: &str,
    ) -> Option<Arc<VerifiedIndexFreshnessProof>> {
        let key = IndexFreshnessCacheKey::new(tenant, logical_index);
        self.state.lock().entries.peek(&key).cloned()
    }

    /// Evicts `(tenant, logical_index)`, cancels coalescing on prior flights, and
    /// advances the invalidation epoch so older in-flight refreshes cannot republish.
    pub fn invalidate_index(&self, tenant: &str, logical_index: &str) {
        let key = IndexFreshnessCacheKey::new(tenant, logical_index);
        let mut state = self.state.lock();
        state.entries.pop(&key);
        state.flights.retain(|fk, _| fk.cache_key != key);
        state.bump_inv_epoch(key);
    }

    /// Evicts all entries belonging to `tenant`, detaches prior flights for `tenant`,
    /// and advances the floor invalidation epoch so in-flight refreshes captured
    /// earlier cannot republish any entry for that tenant.
    pub fn invalidate_tenant(&self, tenant: &str) {
        let mut state = self.state.lock();
        let doomed_entries: Vec<IndexFreshnessCacheKey> = state
            .entries
            .iter()
            .filter(|(k, _)| k.tenant == tenant)
            .map(|(k, _)| k.clone())
            .collect();
        for key in doomed_entries {
            state.entries.pop(&key);
            state.bump_inv_epoch(key);
        }
        let doomed_epochs: Vec<IndexFreshnessCacheKey> = state
            .inv_epochs
            .iter()
            .filter(|(k, _)| k.tenant == tenant)
            .map(|(k, _)| k.clone())
            .collect();
        for key in doomed_epochs {
            state.bump_inv_epoch(key);
        }
        state.flights.retain(|fk, _| fk.cache_key.tenant != tenant);
        let floor = state.next_inv_epoch;
        state.next_inv_epoch = state.next_inv_epoch.saturating_add(1);
        state.floor_inv_epoch = state.floor_inv_epoch.max(floor);
    }

    /// Returns a verified freshness proof for `(expected_binding, expected_incarnation)`
    /// together with exact fetch statistics for `Proof`, `Absent`, and `Err` outcomes.
    ///
    /// Pass `max_staleness == Duration::ZERO` for strong reads that must bypass both
    /// cached proofs and any pre-existing in-flight refresh.
    pub async fn get_or_refresh_with_stats(
        &self,
        blobs: &dyn BlobStore,
        expected_binding: &FreshnessBinding,
        expected_incarnation: &str,
        max_staleness: Duration,
    ) -> (Result<FreshnessCacheOutcome>, IndexFreshnessFetchStats) {
        if let Err(err) = expected_binding.validate() {
            return (Err(err), IndexFreshnessFetchStats::default());
        }
        if let Err(err) = validate_binding_str(expected_incarnation, "index_incarnation") {
            return (Err(err), IndexFreshnessFetchStats::default());
        }
        let cache_key = IndexFreshnessCacheKey::new(
            expected_binding.tenant.clone(),
            expected_binding.logical_index.clone(),
        );

        // Strong consistency bypass: never serve a cached proof or join an older flight.
        if max_staleness.is_zero() {
            let (inv_epoch, prior) = {
                let state = self.state.lock();
                let inv_epoch = state.current_inv_epoch(&cache_key);
                let prior = state
                    .entries
                    .peek(&cache_key)
                    .filter(|p| {
                        p.binding == *expected_binding && p.incarnation == expected_incarnation
                    })
                    .cloned();
                (inv_epoch, prior)
            };
            let fetched = fetch_and_verify_proof(
                blobs,
                expected_binding,
                expected_incarnation,
                prior.as_deref(),
            )
            .await;
            return self.finalize_fetch(&cache_key, inv_epoch, None, fetched, false);
        }

        let flight = {
            let mut state = self.state.lock();
            if let Some(cached) = state.entries.get(&cache_key).cloned()
                && cached.binding == *expected_binding
                && cached.incarnation == expected_incarnation
                && cached.verified_at.elapsed() <= max_staleness
            {
                return (
                    Ok(FreshnessCacheOutcome::Proof(cached)),
                    IndexFreshnessFetchStats::default(),
                );
            }

            let flight_key = FlightKey {
                cache_key: cache_key.clone(),
                binding: expected_binding.clone(),
                incarnation: expected_incarnation.to_owned(),
            };
            let flight =
                if let Some(existing) = state.flights.get(&flight_key).and_then(Weak::upgrade) {
                    existing
                } else {
                    let inv_epoch = state.current_inv_epoch(&cache_key);
                    let prior = state
                        .entries
                        .peek(&cache_key)
                        .filter(|p| {
                            p.binding == *expected_binding && p.incarnation == expected_incarnation
                        })
                        .cloned();
                    let created = Arc::new(RefreshFlight {
                        key: flight_key.clone(),
                        inv_epoch,
                        prior,
                        waiters: AtomicUsize::new(0),
                        cell: OnceCell::new(),
                        state: Arc::downgrade(&self.state),
                    });
                    state.flights.insert(flight_key, Arc::downgrade(&created));
                    created
                };
            flight.waiters.fetch_add(1, Ordering::AcqRel);
            flight
        };

        let _waiter_guard = WaiterGuard(&flight.waiters);

        let mut is_leader = false;
        let mut leader_outcome: Option<(Result<FreshnessCacheOutcome>, IndexFreshnessFetchStats)> =
            None;
        let flight_ref = Arc::clone(&flight);
        let cell_outcome = flight
            .cell
            .get_or_init(|| {
                let is_leader_ref = &mut is_leader;
                let leader_outcome_ref = &mut leader_outcome;
                async move {
                    *is_leader_ref = true;
                    let fetched = fetch_and_verify_proof(
                        blobs,
                        &flight_ref.key.binding,
                        &flight_ref.key.incarnation,
                        flight_ref.prior.as_deref(),
                    )
                    .await;
                    let (res, stats) = self.finalize_fetch(
                        &flight_ref.key.cache_key,
                        flight_ref.inv_epoch,
                        Some(&flight_ref),
                        fetched,
                        false,
                    );
                    let cell_val = match &res {
                        Ok(FreshnessCacheOutcome::Proof(proof)) => {
                            FlightCellOutcome::Proof(FlightOutcome {
                                proof: Arc::clone(proof),
                                reused_bitmap: stats.reused_bitmap,
                            })
                        }
                        Ok(FreshnessCacheOutcome::Absent) => FlightCellOutcome::Absent,
                        Ok(FreshnessCacheOutcome::Invalidated) => FlightCellOutcome::Invalidated,
                        Err(err) => FlightCellOutcome::Failed(FlightErrorKind::from_error(err)),
                    };
                    *leader_outcome_ref = Some((res, stats));
                    cell_val
                }
            })
            .await;

        if is_leader {
            return leader_outcome.expect("leader always populates outcome");
        }

        match cell_outcome {
            FlightCellOutcome::Proof(outcome) => {
                let still_fresh =
                    self.state.lock().current_inv_epoch(&cache_key) == flight.inv_epoch;
                let stats = IndexFreshnessFetchStats {
                    head_gets: 0,
                    bitmap_gets: 0,
                    reused_bitmap: outcome.reused_bitmap,
                    singleflight_join: true,
                };
                if still_fresh {
                    (
                        Ok(FreshnessCacheOutcome::Proof(Arc::clone(&outcome.proof))),
                        stats,
                    )
                } else {
                    (Ok(FreshnessCacheOutcome::Invalidated), stats)
                }
            }
            FlightCellOutcome::Absent => {
                let still_fresh =
                    self.state.lock().current_inv_epoch(&cache_key) == flight.inv_epoch;
                let stats = IndexFreshnessFetchStats {
                    head_gets: 0,
                    bitmap_gets: 0,
                    reused_bitmap: false,
                    singleflight_join: true,
                };
                if still_fresh {
                    (Ok(FreshnessCacheOutcome::Absent), stats)
                } else {
                    (Ok(FreshnessCacheOutcome::Invalidated), stats)
                }
            }
            FlightCellOutcome::Invalidated => (
                Ok(FreshnessCacheOutcome::Invalidated),
                IndexFreshnessFetchStats {
                    head_gets: 0,
                    bitmap_gets: 0,
                    reused_bitmap: false,
                    singleflight_join: true,
                },
            ),
            FlightCellOutcome::Failed(err_kind) => (
                Err(err_kind.clone().into_error()),
                IndexFreshnessFetchStats {
                    head_gets: 0,
                    bitmap_gets: 0,
                    reused_bitmap: false,
                    singleflight_join: true,
                },
            ),
        }
    }

    /// Returns a verified freshness proof for `(expected_binding, expected_incarnation)`,
    /// reusing a cached proof within `max_staleness` or performing a singleflight
    /// authoritative verification.
    ///
    /// Pass `max_staleness == Duration::ZERO` for strong reads that must bypass both
    /// cached proofs and any pre-existing in-flight refresh.
    pub async fn get_or_refresh(
        &self,
        blobs: &dyn BlobStore,
        expected_binding: &FreshnessBinding,
        expected_incarnation: &str,
        max_staleness: Duration,
    ) -> Result<Option<(Arc<VerifiedIndexFreshnessProof>, IndexFreshnessFetchStats)>> {
        let (res, stats) = self
            .get_or_refresh_with_stats(blobs, expected_binding, expected_incarnation, max_staleness)
            .await;
        match res? {
            FreshnessCacheOutcome::Proof(proof) => Ok(Some((proof, stats))),
            FreshnessCacheOutcome::Absent | FreshnessCacheOutcome::Invalidated => Ok(None),
        }
    }

    fn finalize_fetch(
        &self,
        cache_key: &IndexFreshnessCacheKey,
        inv_epoch: u64,
        flight: Option<&Arc<RefreshFlight>>,
        fetched: RawFetchResult,
        singleflight_join: bool,
    ) -> (Result<FreshnessCacheOutcome>, IndexFreshnessFetchStats) {
        let RawFetchResult {
            result,
            head_gets,
            bitmap_gets,
        } = fetched;
        match result {
            Ok(Some((proof, reused_bitmap))) => {
                let stats = IndexFreshnessFetchStats {
                    head_gets,
                    bitmap_gets,
                    reused_bitmap,
                    singleflight_join,
                };
                let mut state = self.state.lock();
                if let Some(f) = flight {
                    state.remove_flight_if_same(f);
                }
                if state.current_inv_epoch(cache_key) != inv_epoch {
                    return (Ok(FreshnessCacheOutcome::Invalidated), stats);
                }
                let inserted =
                    state.insert_proof_if_fresh(cache_key.clone(), inv_epoch, Arc::clone(&proof));
                if !inserted {
                    return (Ok(FreshnessCacheOutcome::Invalidated), stats);
                }
                (Ok(FreshnessCacheOutcome::Proof(proof)), stats)
            }
            Ok(None) => {
                let mut state = self.state.lock();
                if let Some(f) = flight {
                    state.remove_flight_if_same(f);
                }
                let stats = IndexFreshnessFetchStats {
                    head_gets,
                    bitmap_gets,
                    reused_bitmap: false,
                    singleflight_join,
                };
                if state.current_inv_epoch(cache_key) != inv_epoch {
                    return (Ok(FreshnessCacheOutcome::Invalidated), stats);
                }
                state.remove_entry_if_epoch_matches(cache_key, inv_epoch);
                (Ok(FreshnessCacheOutcome::Absent), stats)
            }
            Err(err) => {
                let mut state = self.state.lock();
                if matches!(err, Error::Fenced | Error::Corrupt(_)) {
                    state.remove_entry_if_epoch_matches(cache_key, inv_epoch);
                }
                if let Some(f) = flight {
                    state.remove_flight_if_same(f);
                }
                (
                    Err(err),
                    IndexFreshnessFetchStats {
                        head_gets,
                        bitmap_gets,
                        reused_bitmap: false,
                        singleflight_join,
                    },
                )
            }
        }
    }
}

struct RawFetchResult {
    result: Result<Option<(Arc<VerifiedIndexFreshnessProof>, bool)>>,
    head_gets: u64,
    bitmap_gets: u64,
}

async fn fetch_and_verify_proof(
    blobs: &dyn BlobStore,
    expected_binding: &FreshnessBinding,
    expected_incarnation: &str,
    prior: Option<&VerifiedIndexFreshnessProof>,
) -> RawFetchResult {
    // Anchor verified_at BEFORE issuing the GET on FreshnessHead so slow network
    // verification never extends the staleness window.
    let verified_at = Instant::now();
    let head_opt = match load_freshness_head(
        blobs,
        &expected_binding.tenant,
        &expected_binding.logical_index,
    )
    .await
    {
        Ok(opt) => opt,
        Err(err) => {
            return RawFetchResult {
                result: Err(err),
                head_gets: 1,
                bitmap_gets: 0,
            };
        }
    };
    let Some((head, _version)) = head_opt else {
        return RawFetchResult {
            result: Ok(None),
            head_gets: 1,
            bitmap_gets: 0,
        };
    };
    if let Err(err) = validate_head_authority(&head, expected_binding, expected_incarnation) {
        return RawFetchResult {
            result: Err(err),
            head_gets: 1,
            bitmap_gets: 0,
        };
    }

    let (bitmap, reused_bitmap, bitmap_gets) = if let Some(cached) = prior
        && head.bitmap_ref == cached.bitmap_ref
        && head.epoch == cached.epoch
    {
        (Arc::clone(&cached.bitmap), true, 0u64)
    } else {
        match load_freshness_bitmap(blobs, expected_binding, head.epoch, &head.bitmap_ref).await {
            Ok(loaded) => (Arc::new(loaded), false, 1u64),
            Err(err) => {
                return RawFetchResult {
                    result: Err(err),
                    head_gets: 1,
                    bitmap_gets: 1,
                };
            }
        }
    };

    RawFetchResult {
        result: Ok(Some((
            Arc::new(VerifiedIndexFreshnessProof {
                verified_at,
                binding: head.binding,
                incarnation: head.index_incarnation,
                epoch: head.epoch,
                bitmap_ref: head.bitmap_ref,
                bitmap,
            }),
            reused_bitmap,
        ))),
        head_gets: 1,
        bitmap_gets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_binding(shard_count: usize) -> FreshnessBinding {
        FreshnessBinding::new(
            "tenant-alpha",
            "docs-idx",
            shard_count,
            Some(7),
            Some("deadbeef01234567".into()),
        )
    }

    fn build_sample_bitmap(shard_count: usize) -> ChangedShardBitmap {
        let mut mask = ShardBitSet::new(shard_count);
        if shard_count > 1 {
            mask.insert(1);
        }
        if shard_count > 1024 {
            mask.insert(1024);
        }
        let gens: Vec<u64> = (0..shard_count as u64).map(|i| 100 + i).collect();
        let wals: Vec<u64> = (0..shard_count as u64).map(|i| 500 + i * 3).collect();
        ChangedShardBitmap::new(sample_binding(shard_count), 42, mask, gens, wals)
            .expect("valid bitmap")
    }

    fn encode_raw_frame(magic: &[u8; 5], claimed_len: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(magic);
        out.extend_from_slice(&claimed_len.to_le_bytes());
        let mut encoder = zstd::stream::write::Encoder::new(&mut out, 3).expect("encoder");
        encoder.write_all(payload).expect("write");
        encoder.finish().expect("finish");
        out
    }

    #[test]
    fn changed_shard_bitmap_round_trip_and_boundaries() {
        for shard_count in [1, 63, 64, 65, 512, 1024, 1025, 2048, 4096] {
            let bitmap = build_sample_bitmap(shard_count);
            assert_eq!(bitmap.active_writer_mask().is_inline(), shard_count <= 1024);
            let encoded = bitmap.encode().expect("encode bitmap");
            assert!(encoded.starts_with(CHANGED_SHARD_BITMAP_ZSTD_MAGIC));
            let decoded = ChangedShardBitmap::decode(&encoded).expect("decode bitmap");
            assert_eq!(decoded, bitmap);
            assert_eq!(decoded.epoch(), 42);
            assert_eq!(decoded.format_version(), SNAPSHOT_FRESHNESS_FORMAT_VERSION);
            assert!(decoded.heap_bytes() > 0);
        }
    }

    #[test]
    fn group_generation_ref_round_trip_and_boundaries() {
        for shard_count in [1, 63, 64, 65, 512, 1024, 1025, 2048, 4096] {
            let binding = sample_binding(shard_count);
            let mut mask = ShardBitSet::new(shard_count);
            mask.insert(0);
            if shard_count > 1024 {
                mask.insert(1024);
            }
            let gens: Vec<u64> = (0..shard_count as u64).map(|i| 10 + i).collect();
            let wals: Vec<u64> = (0..shard_count as u64).map(|i| 200 + i).collect();
            let groups = build_group_generation_refs(
                &binding,
                9,
                DEFAULT_GROUP_GEN_REF_GROUP_SIZE,
                &mask,
                &gens,
                &wals,
            )
            .expect("build groups");
            assert_eq!(
                groups.len(),
                shard_count.div_ceil(DEFAULT_GROUP_GEN_REF_GROUP_SIZE)
            );
            for (idx, group) in groups.iter().enumerate() {
                assert_eq!(group.group_id(), idx as u32);
                let encoded = group.encode().expect("encode group");
                assert!(encoded.starts_with(GROUP_GENERATION_REF_ZSTD_MAGIC));
                let decoded = GroupGenerationRef::decode(&encoded).expect("decode group");
                assert_eq!(&decoded, group);
                assert!(decoded.heap_bytes() > 0);
            }
            assert_eq!(groups[0].is_active_writer(0), Some(true));
            if shard_count > 1 {
                assert_eq!(groups[0].is_active_writer(1), Some(false));
            }
            assert_eq!(groups[0].is_active_writer(shard_count), None);
        }
    }

    #[test]
    fn changed_shard_bitmap_verify_fail_closed() {
        let binding = sample_binding(1025);
        let bitmap = build_sample_bitmap(1025);
        let epoch = bitmap.epoch();
        let matching_cut = |s: usize| MemberCutState {
            generation: 100 + s as u64,
            cursor: 500 + s as u64 * 3,
            has_newer_wal: false,
        };

        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 0, Some(matching_cut(0))),
            FreshnessVerdict::VerifiedUnchanged
        );
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 1023, Some(matching_cut(1023))),
            FreshnessVerdict::VerifiedUnchanged
        );
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch - 1, 0, Some(matching_cut(0))),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::EpochMismatch)
        );
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch + 1, 0, Some(matching_cut(0))),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::EpochMismatch)
        );
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 1024, Some(matching_cut(1024))),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::ActiveWriter)
        );
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 1, Some(matching_cut(1))),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::ActiveWriter)
        );
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 1025, Some(matching_cut(0))),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingShard)
        );
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 0, None),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingCachedCut)
        );

        let wrong_gen = MemberCutState {
            generation: 99,
            ..matching_cut(0)
        };
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 0, Some(wrong_gen)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::GenerationMismatch)
        );

        let wal_behind = MemberCutState {
            cursor: 499,
            ..matching_cut(0)
        };
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 0, Some(wal_behind)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::WalPositionMismatch)
        );

        let wal_ahead = MemberCutState {
            cursor: 501,
            ..matching_cut(0)
        };
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 0, Some(wal_ahead)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::WalPositionMismatch)
        );

        let pending_wal = MemberCutState {
            has_newer_wal: true,
            ..matching_cut(0)
        };
        assert_eq!(
            bitmap.verify_member_unchanged(&binding, epoch, 0, Some(pending_wal)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::PendingWalOverlay)
        );

        let cases = [
            (
                "tenant",
                FreshnessBinding::new(
                    "other-tenant",
                    "docs-idx",
                    1025,
                    Some(7),
                    Some("deadbeef01234567".into()),
                ),
            ),
            (
                "index",
                FreshnessBinding::new(
                    "tenant-alpha",
                    "other-idx",
                    1025,
                    Some(7),
                    Some("deadbeef01234567".into()),
                ),
            ),
            (
                "shard_count",
                FreshnessBinding::new(
                    "tenant-alpha",
                    "docs-idx",
                    1024,
                    Some(7),
                    Some("deadbeef01234567".into()),
                ),
            ),
            (
                "pm_version",
                FreshnessBinding::new(
                    "tenant-alpha",
                    "docs-idx",
                    1025,
                    Some(8),
                    Some("deadbeef01234567".into()),
                ),
            ),
            (
                "pm_digest",
                FreshnessBinding::new(
                    "tenant-alpha",
                    "docs-idx",
                    1025,
                    Some(7),
                    Some("cafebabe".into()),
                ),
            ),
        ];
        for (name, wrong_binding) in cases {
            assert_eq!(
                bitmap.verify_member_unchanged(&wrong_binding, epoch, 0, Some(matching_cut(0))),
                FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::BindingMismatch),
                "case {name}"
            );
        }
    }

    #[test]
    fn group_generation_ref_verify_fail_closed() {
        let binding = sample_binding(128);
        let group = GroupGenerationRef::new(
            binding.clone(),
            1,
            64,
            64,
            11,
            1u64 << 3,
            vec![20; 64],
            vec![900; 64],
        )
        .expect("valid group");
        let ok_cut = MemberCutState {
            generation: 20,
            cursor: 900,
            has_newer_wal: false,
        };
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 1, 64, 64, Some(ok_cut)),
            FreshnessVerdict::VerifiedUnchanged
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 1, 64, 127, Some(ok_cut)),
            FreshnessVerdict::VerifiedUnchanged
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 10, 1, 64, 64, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::EpochMismatch)
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 12, 1, 64, 64, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::EpochMismatch)
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 0, 64, 64, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::GroupMismatch)
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 1, 0, 64, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::GroupMismatch)
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 2, 128, 64, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::GroupMismatch)
        );
        // Epoch mismatch takes precedence over group mismatch.
        assert_eq!(
            group.verify_member_unchanged(&binding, 12, 0, 0, 64, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::EpochMismatch)
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 1, 64, 67, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::ActiveWriter)
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 1, 64, 63, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingShard)
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 1, 64, 128, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingShard)
        );
        assert_eq!(
            group.verify_member_unchanged(&binding, 11, 1, 64, 64, None),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::MissingCachedCut)
        );
        assert_eq!(
            group.verify_member_unchanged(
                &binding,
                11,
                1,
                64,
                64,
                Some(MemberCutState {
                    generation: 21,
                    ..ok_cut
                })
            ),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::GenerationMismatch)
        );
        assert_eq!(
            group.verify_member_unchanged(
                &binding,
                11,
                1,
                64,
                64,
                Some(MemberCutState {
                    cursor: 899,
                    ..ok_cut
                })
            ),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::WalPositionMismatch)
        );
        assert_eq!(
            group.verify_member_unchanged(
                &binding,
                11,
                1,
                64,
                64,
                Some(MemberCutState {
                    has_newer_wal: true,
                    ..ok_cut
                })
            ),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::PendingWalOverlay)
        );
        let wrong_binding = FreshnessBinding::new(
            "other-tenant",
            "docs-idx",
            128,
            Some(7),
            Some("deadbeef01234567".into()),
        );
        assert_eq!(
            group.verify_member_unchanged(&wrong_binding, 11, 1, 64, 64, Some(ok_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::BindingMismatch)
        );
    }

    #[test]
    fn stale_epoch_and_mixed_group_epochs_fail_closed() {
        let binding = sample_binding(192);
        let old_gens = vec![50u64; 192];
        let old_wals = vec![1000u64; 192];
        let old_cut = MemberCutState {
            generation: 50,
            cursor: 1000,
            has_newer_wal: false,
        };
        let empty_mask = ShardBitSet::new(192);

        // Stale epoch-10 bitmap is structurally valid and matches old_cut,
        // but must fail closed when authoritative publication epoch is 11.
        let stale_bitmap = ChangedShardBitmap::new(
            binding.clone(),
            10,
            empty_mask.clone(),
            old_gens.clone(),
            old_wals.clone(),
        )
        .expect("valid stale bitmap");
        let decoded_stale =
            ChangedShardBitmap::decode(&stale_bitmap.encode().expect("encode")).expect("decode");
        assert_eq!(
            decoded_stale.verify_member_unchanged(&binding, 11, 0, Some(old_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::EpochMismatch)
        );

        // Mixed epochs across groups: group 0 at epoch 11, group 1 stale at epoch 10,
        // group 2 at epoch 11 with writer activation on shard 130.
        let groups_v10 =
            build_group_generation_refs(&binding, 10, 64, &empty_mask, &old_gens, &old_wals)
                .expect("groups v10");
        let mut active_v11 = ShardBitSet::new(192);
        active_v11.insert(130);
        let groups_v11 =
            build_group_generation_refs(&binding, 11, 64, &active_v11, &old_gens, &old_wals)
                .expect("groups v11");

        assert_eq!(
            groups_v11[0].verify_member_unchanged(&binding, 11, 0, 0, 0, Some(old_cut)),
            FreshnessVerdict::VerifiedUnchanged
        );
        assert_eq!(
            groups_v10[1].verify_member_unchanged(&binding, 11, 1, 64, 64, Some(old_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::EpochMismatch)
        );
        assert_eq!(
            groups_v11[2].verify_member_unchanged(&binding, 11, 2, 128, 128, Some(old_cut)),
            FreshnessVerdict::VerifiedUnchanged
        );
        assert_eq!(
            groups_v11[2].verify_member_unchanged(&binding, 11, 2, 128, 130, Some(old_cut)),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::ActiveWriter)
        );
    }

    #[test]
    fn malformed_framed_inputs_rejected() {
        let valid_bitmap = build_sample_bitmap(64).encode().expect("encode");
        let valid_group =
            GroupGenerationRef::new(sample_binding(64), 0, 0, 64, 1, 0, vec![1; 64], vec![2; 64])
                .expect("group")
                .encode()
                .expect("encode");

        let mut bad_magic = valid_bitmap.to_vec();
        bad_magic[0] = b'X';
        assert!(ChangedShardBitmap::decode(&bad_magic).is_err());

        let mut swapped_magic = valid_bitmap.to_vec();
        swapped_magic[..5].copy_from_slice(GROUP_GENERATION_REF_ZSTD_MAGIC);
        assert!(ChangedShardBitmap::decode(&swapped_magic).is_err());
        assert!(GroupGenerationRef::decode(&valid_bitmap).is_err());

        let mut trailing_after_frame = valid_bitmap.to_vec();
        trailing_after_frame.push(0xAA);
        assert!(ChangedShardBitmap::decode(&trailing_after_frame).is_err());

        let mut trailing_after_group = valid_group.to_vec();
        trailing_after_group.push(0xBB);
        assert!(GroupGenerationRef::decode(&trailing_after_group).is_err());

        // Truncated headers and payloads.
        assert!(ChangedShardBitmap::decode(&[]).is_err());
        assert!(ChangedShardBitmap::decode(&valid_bitmap[..FRAME_HEADER_BYTES]).is_err());
        assert!(ChangedShardBitmap::decode(&valid_bitmap[..valid_bitmap.len() - 1]).is_err());
        assert!(GroupGenerationRef::decode(&valid_group[..FRAME_HEADER_BYTES]).is_err());
        assert!(GroupGenerationRef::decode(&valid_group[..valid_group.len() - 1]).is_err());

        // Oversized claimed uncompressed length and zero claimed length.
        let oversized = encode_raw_frame(
            CHANGED_SHARD_BITMAP_ZSTD_MAGIC,
            (MAX_SNAPSHOT_BITMAP_UNCOMPRESSED_BYTES as u32) + 1,
            b"abc",
        );
        assert!(ChangedShardBitmap::decode(&oversized).is_err());

        let zero_len = encode_raw_frame(CHANGED_SHARD_BITMAP_ZSTD_MAGIC, 0, b"abc");
        assert!(ChangedShardBitmap::decode(&zero_len).is_err());

        // Bomb: actual payload larger than claimed header length.
        let bomb = encode_raw_frame(CHANGED_SHARD_BITMAP_ZSTD_MAGIC, 4, &[0u8; 64]);
        assert!(ChangedShardBitmap::decode(&bomb).is_err());

        // Claimed length larger than actual payload.
        let short_payload = encode_raw_frame(CHANGED_SHARD_BITMAP_ZSTD_MAGIC, 64, &[0u8; 16]);
        assert!(ChangedShardBitmap::decode(&short_payload).is_err());

        // Oversized outer object (> MAX_BATCH_BYTES).
        let huge = vec![0u8; MAX_BATCH_BYTES + 1];
        assert!(ChangedShardBitmap::decode(&huge).is_err());
        assert!(GroupGenerationRef::decode(&huge).is_err());
    }

    #[test]
    fn nonzero_offset_and_overflow_guards() {
        let bitmap = build_sample_bitmap(64);
        let encoded_bitmap = bitmap.encode().expect("encode bitmap");
        let group = GroupGenerationRef::new(
            sample_binding(64),
            0,
            0,
            64,
            7,
            0b101,
            vec![3; 64],
            vec![9; 64],
        )
        .expect("group");
        let encoded_group = group.encode().expect("encode group");

        // Concatenate with prefix padding and verify exact non-zero offset decoding.
        let mut combined = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let bitmap_offset = combined.len();
        combined.extend_from_slice(&encoded_bitmap);
        let group_offset = combined.len();
        combined.extend_from_slice(&encoded_group);
        combined.push(0xFF);

        let (dec_bm, end_bm) =
            ChangedShardBitmap::decode_at(&combined, bitmap_offset).expect("bitmap at offset");
        assert_eq!(dec_bm, bitmap);
        assert_eq!(end_bm, group_offset);

        let (dec_gr, end_gr) =
            GroupGenerationRef::decode_at(&combined, group_offset).expect("group at offset");
        assert_eq!(dec_gr, group);
        assert_eq!(end_gr, combined.len() - 1);

        // Overflow offsets must fail cleanly without panicking.
        assert!(ChangedShardBitmap::decode_at(&combined, usize::MAX - 2).is_err());
        assert!(GroupGenerationRef::decode_at(&combined, usize::MAX - 2).is_err());

        // Header-plus-payload gap inside uncompressed ByteCursor.
        let mut cursor = ByteCursor::new(&[0u8; 10], 4);
        assert!(cursor.take(8, "gap").is_err());
        let mut overflow_cursor = ByteCursor::new(&[0u8; 16], 8);
        assert!(overflow_cursor.take(usize::MAX, "overflow").is_err());

        // Non-zero unused padding bits in bitmask must be rejected on decode.
        let mut bad_payload = Vec::new();
        bad_payload.extend_from_slice(&SNAPSHOT_FRESHNESS_FORMAT_VERSION.to_le_bytes());
        write_binding(&mut bad_payload, &sample_binding(3)).expect("binding");
        bad_payload.extend_from_slice(&1u64.to_le_bytes());
        bad_payload.extend_from_slice(&1u32.to_le_bytes());
        bad_payload.extend_from_slice(&(1u64 << 5).to_le_bytes()); // invalid for shard_count=3
        write_u64_slice(&mut bad_payload, &[1, 2, 3]);
        write_u64_slice(&mut bad_payload, &[4, 5, 6]);
        let bad_frame = encode_raw_frame(
            CHANGED_SHARD_BITMAP_ZSTD_MAGIC,
            bad_payload.len() as u32,
            &bad_payload,
        );
        assert!(ChangedShardBitmap::decode(&bad_frame).is_err());

        // Non-zero unused bits in GroupGenerationRef rejected both in constructor and decode.
        assert!(
            GroupGenerationRef::new(
                sample_binding(8),
                0,
                0,
                8,
                1,
                1u64 << 9,
                vec![1; 8],
                vec![2; 8],
            )
            .is_err()
        );
        // Trailing bytes inside uncompressed payload must be rejected.
        bad_payload.push(0x00);
        let trailing_inner = encode_raw_frame(
            CHANGED_SHARD_BITMAP_ZSTD_MAGIC,
            bad_payload.len() as u32,
            &bad_payload,
        );
        assert!(ChangedShardBitmap::decode(&trailing_inner).is_err());
    }

    #[test]
    fn validation_rejects_invalid_shard_counts_and_ranges() {
        assert!(
            FreshnessBinding::new("t", "i", 0, None, None)
                .validate()
                .is_err()
        );
        assert!(
            FreshnessBinding::new("t", "i", MAX_LOGICAL_SHARDS + 1, None, None)
                .validate()
                .is_err()
        );
        assert!(
            FreshnessBinding::new("", "i", 4, None, None)
                .validate()
                .is_err()
        );
        assert!(
            FreshnessBinding::new("t", "", 4, None, None)
                .validate()
                .is_err()
        );
        assert!(
            FreshnessBinding::new("t", "i", 4, Some(1), Some(String::new()))
                .validate()
                .is_err()
        );
        assert!(
            GroupGenerationRef::new(
                sample_binding(64),
                0,
                usize::MAX - 1,
                4,
                1,
                0,
                vec![1; 4],
                vec![2; 4],
            )
            .is_err()
        );
    }

    #[test]
    fn freshness_bitmap_key_and_parser_reject_zero_epoch() {
        let uuid = uuid::Uuid::new_v4();
        assert!(freshness_bitmap_key("tenant-a", "idx-a", 0, uuid).is_err());
        let valid = freshness_bitmap_key("tenant-a", "idx-a", 1, uuid).unwrap();
        assert_eq!(
            parse_freshness_bitmap_epoch("tenant-a", "idx-a", &valid),
            Some(1)
        );
        let zero_key = format!(
            "v1/tenants/tenant-a/indexes/idx-a/snapshot-freshness/bitmaps/{:020}/{uuid}",
            0u64
        );
        assert_eq!(
            parse_freshness_bitmap_epoch("tenant-a", "idx-a", &zero_key),
            None
        );
    }

    #[test]
    fn finalize_fetch_distinguishes_invalidation_race_from_authoritative_absence() {
        let cache = IndexFreshnessCache::default();
        let binding = sample_binding(8);
        let cache_key =
            IndexFreshnessCacheKey::new(binding.tenant.clone(), binding.logical_index.clone());
        let inv_epoch = cache.state.lock().current_inv_epoch(&cache_key);
        let bitmap = Arc::new(
            ChangedShardBitmap::new(
                binding.clone(),
                1,
                ShardBitSet::new(8),
                vec![1; 8],
                vec![0; 8],
            )
            .unwrap(),
        );
        let proof = Arc::new(VerifiedIndexFreshnessProof {
            verified_at: Instant::now(),
            binding,
            incarnation: "idx:1".into(),
            epoch: 1,
            bitmap_ref: ObjectRef {
                key: "v1/tenants/t/indexes/idx/snapshot-freshness/bitmaps/00000000000000000001/00000000-0000-0000-0000-000000000001".into(),
                bytes: 64,
                sha256: "a".repeat(64),
            },
            bitmap,
        });

        // Simulate concurrent invalidation between fetch start and finalize.
        cache.invalidate_index(&cache_key.tenant, &cache_key.logical_index);
        let (raced, _) = cache.finalize_fetch(
            &cache_key,
            inv_epoch,
            None,
            RawFetchResult {
                result: Ok(Some((proof, false))),
                head_gets: 1,
                bitmap_gets: 1,
            },
            false,
        );
        assert!(
            matches!(raced.unwrap(), FreshnessCacheOutcome::Invalidated),
            "invalidation race during proof fetch must return Invalidated, not Absent"
        );

        let cur_epoch = cache.state.lock().current_inv_epoch(&cache_key);
        let (absent, _) = cache.finalize_fetch(
            &cache_key,
            cur_epoch,
            None,
            RawFetchResult {
                result: Ok(None),
                head_gets: 1,
                bitmap_gets: 0,
            },
            false,
        );
        assert!(
            matches!(absent.unwrap(), FreshnessCacheOutcome::Absent),
            "authoritative NotFound must return Absent"
        );

        // Concurrent invalidation during an Absent (NotFound) fetch must return Invalidated.
        let raced_absent_epoch = cache.state.lock().current_inv_epoch(&cache_key);
        cache.invalidate_index(&cache_key.tenant, &cache_key.logical_index);
        let (raced_absent, _) = cache.finalize_fetch(
            &cache_key,
            raced_absent_epoch,
            None,
            RawFetchResult {
                result: Ok(None),
                head_gets: 1,
                bitmap_gets: 0,
            },
            false,
        );
        assert!(
            matches!(raced_absent.unwrap(), FreshnessCacheOutcome::Invalidated),
            "invalidation race during NotFound fetch must return Invalidated, not Absent"
        );
    }

    #[test]
    fn head_and_bitmap_validation_reject_zero_epoch() {
        let binding = sample_binding(8);
        let err = ChangedShardBitmap::new(
            binding.clone(),
            0,
            ShardBitSet::new(8),
            vec![1; 8],
            vec![0; 8],
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(_)),
            "expected Corrupt, got {err:?}"
        );

        let zero_head = FreshnessHead {
            format_version: FRESHNESS_HEAD_FORMAT_VERSION,
            binding: binding.clone(),
            index_incarnation: "idx:1".into(),
            epoch: 0,
            bitmap_ref: ObjectRef {
                key: "v1/tenants/tenant-alpha/indexes/docs-idx/snapshot-freshness/bitmaps/00000000000000000000/00000000-0000-0000-0000-000000000001".into(),
                bytes: 64,
                sha256: "a".repeat(64),
            },
            updated_at_ms: 1_000,
            publish_fencing: false,
        };
        assert!(
            matches!(zero_head.validate(), Err(Error::Corrupt(_))),
            "zero-epoch FreshnessHead must fail validation"
        );
        let encoded = serde_json::to_vec(&zero_head).unwrap();
        assert!(
            matches!(FreshnessHead::decode_json(&encoded), Err(Error::Corrupt(_))),
            "zero-epoch FreshnessHead JSON decode must fail validation"
        );

        let valid_head = FreshnessHead {
            format_version: FRESHNESS_HEAD_FORMAT_VERSION,
            binding,
            index_incarnation: "idx:1".into(),
            epoch: 1,
            bitmap_ref: ObjectRef {
                key: "v1/tenants/tenant-alpha/indexes/docs-idx/snapshot-freshness/bitmaps/00000000000000000001/00000000-0000-0000-0000-000000000001".into(),
                bytes: 64,
                sha256: "a".repeat(64),
            },
            updated_at_ms: 1_000,
            publish_fencing: false,
        };
        valid_head
            .validate()
            .expect("positive-epoch FreshnessHead with matching binding must validate");
        let valid_json = valid_head.encode_json().expect("encode valid head");
        let decoded = FreshnessHead::decode_json(&valid_json).expect("decode valid head");
        assert_eq!(decoded, valid_head);
        assert!(
            !String::from_utf8_lossy(&valid_json).contains("publish_fencing"),
            "steady-state FreshnessHead JSON must omit publish_fencing when false"
        );
    }

    #[tokio::test]
    async fn publish_fencing_blocks_zero_put_skip_and_clears_on_active_mark() {
        let store = crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
            object_store::memory::InMemory::new(),
        ));
        let binding = sample_binding(4);
        let incarnation = "idx:1";
        let all_active = vec![(0u64, 0u64, true); 4];
        let head1 =
            publish_initial_freshness_authority(&store, &binding, incarnation, &all_active, 100)
                .await
                .expect("publish initial head");
        let (_, ver1) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("head1 exists");
        let etag1 = ver1.expect("head1 etag");
        let bitmap1 = load_freshness_bitmap(&store, &binding, head1.epoch, &head1.bitmap_ref)
            .await
            .unwrap();

        let (fenced1, fenced_etag1) = cas_begin_freshness_publish_fence(
            &store,
            &binding,
            incarnation,
            head1.epoch,
            &etag1,
            &bitmap1,
            200,
        )
        .await
        .expect("begin publish fence 1");
        assert_eq!(fenced1.epoch, 2);
        assert!(fenced1.publish_fencing);
        assert!(!fenced_etag1.is_empty());
        let fenced_json = fenced1.encode_json().unwrap();
        assert!(
            FreshnessHead::decode_json(&fenced_json)
                .unwrap()
                .publish_fencing
        );

        // Even though all shards are already active, cas_mark_shards_active must NOT skip.
        let epoch_after_shard = cas_mark_shards_active(&store, &binding, incarnation, &[1], 300)
            .await
            .unwrap()
            .expect("head exists");
        assert_eq!(epoch_after_shard, 3);
        let (head3, ver3) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("head3 exists");
        assert!(!head3.publish_fencing);
        let etag3 = ver3.expect("head3 etag");
        let bitmap3 = load_freshness_bitmap(&store, &binding, head3.epoch, &head3.bitmap_ref)
            .await
            .unwrap();

        // Re-arm publish fence and verify cas_mark_all_shards_active also clears it and bumps epoch.
        let (fenced2, _) = cas_begin_freshness_publish_fence(
            &store,
            &binding,
            incarnation,
            head3.epoch,
            &etag3,
            &bitmap3,
            400,
        )
        .await
        .expect("begin publish fence 2");
        assert_eq!(fenced2.epoch, 4);
        assert!(fenced2.publish_fencing);

        let epoch_after_all =
            cas_mark_all_shards_active(&store, &binding.tenant, &binding.logical_index, 500)
                .await
                .unwrap()
                .expect("head exists");
        assert_eq!(epoch_after_all, 5);
        let (head5, ver5) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("head5 exists");
        assert!(!head5.publish_fencing);

        // Verify cas_publish_clean_shards with empty updates does NOT skip when publish_fencing is set.
        let etag5 = ver5.expect("head5 etag");
        let bitmap5 = load_freshness_bitmap(&store, &binding, head5.epoch, &head5.bitmap_ref)
            .await
            .unwrap();
        let (fenced3, fenced_etag3) = cas_begin_freshness_publish_fence(
            &store,
            &binding,
            incarnation,
            head5.epoch,
            &etag5,
            &bitmap5,
            600,
        )
        .await
        .expect("begin publish fence 3");
        assert_eq!(fenced3.epoch, 6);
        assert!(fenced3.publish_fencing);
        let epoch_after_empty = cas_publish_clean_shards(
            &store,
            &binding,
            incarnation,
            fenced3.epoch,
            &fenced_etag3,
            &[],
            700,
        )
        .await
        .unwrap()
        .expect("head exists");
        assert_eq!(epoch_after_empty, 7);
        let (head7, ver7) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("head7 exists");
        assert!(!head7.publish_fencing);

        // Verify cas_publish_clean_shards with an unchanged clean cut does NOT skip when publish_fencing is set.
        let etag7 = ver7.expect("head7 etag");
        let clean_cut = [(0usize, 1u64, 2u64)];
        let epoch_clean = cas_publish_clean_shards(
            &store,
            &binding,
            incarnation,
            head7.epoch,
            &etag7,
            &clean_cut,
            800,
        )
        .await
        .unwrap()
        .expect("head exists");
        assert_eq!(epoch_clean, 8);
        let (head8, ver8) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("head8 exists");
        assert!(!head8.publish_fencing);
        let etag8 = ver8.expect("head8 etag");
        let bitmap8 = load_freshness_bitmap(&store, &binding, head8.epoch, &head8.bitmap_ref)
            .await
            .unwrap();
        let (fenced4, fenced_etag4) = cas_begin_freshness_publish_fence(
            &store,
            &binding,
            incarnation,
            head8.epoch,
            &etag8,
            &bitmap8,
            900,
        )
        .await
        .expect("begin publish fence 4");
        assert_eq!(fenced4.epoch, 9);
        assert!(fenced4.publish_fencing);
        let epoch_after_unchanged = cas_publish_clean_shards(
            &store,
            &binding,
            incarnation,
            fenced4.epoch,
            &fenced_etag4,
            &clean_cut,
            1_000,
        )
        .await
        .unwrap()
        .expect("head exists");
        assert_eq!(epoch_after_unchanged, 10);
        let (head10, _) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("head10 exists");
        assert!(!head10.publish_fencing);
    }
}
