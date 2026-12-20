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
use crate::{Error, Result};
use bytes::Bytes;
use s3v_format::{
    ShardBitSet, VirtualPartitionMap,
    sharding::{MAX_LOGICAL_SHARDS, validate_logical_shard_count},
};
use serde::{Deserialize, Serialize};
use std::io::{self, Cursor, Read, Write};

/// Current format version shared by [`ChangedShardBitmap`] and [`GroupGenerationRef`].
pub const SNAPSHOT_FRESHNESS_FORMAT_VERSION: u32 = 1;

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
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
}
