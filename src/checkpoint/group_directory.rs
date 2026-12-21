#![forbid(unsafe_code)]
//! Versioned group directory summarizing disjoint shard groups above individual
//! shard checkpoints for bounded-memory, fail-closed negative filter pruning.
//!
//! Safety invariant: a group may be excluded ONLY when the directory binding
//! matches the active `(tenant, logical_index, shard_count,
//! partition_map_version, partition_map_digest)`, the group summary is valid,
//! complete, and free of delta overlays, every member passes the caller's
//! freshness/WAL-coverage check, and the query filter is proven empty against
//! the conservative aggregate Bloom filter or merged filter hints. Any missing,
//! stale, truncated, incomplete, digest-mismatched, or corrupt state fails
//! closed (keeping every affected shard eligible).

use super::{MAX_BATCH_BYTES, corrupt, virtual_partition_map_digest};
use crate::{Error, Result, model::ObjectRef, storage::BlobStore};
use bytes::Bytes;
use lru::LruCache;
use s3v_filter::Filter;
use s3v_format::{
    ShardBitSet, VirtualPartitionMap,
    checkpoint::{CompiledPageFilter, PageFilter},
    sharding::{MAX_LOGICAL_SHARDS, validate_logical_shard_count},
};
use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints, MAX_FILTER_HINT_FIELDS};
use serde::{
    Deserialize, Serialize,
    de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor},
};
use std::{
    cell::Cell,
    collections::BTreeMap,
    fmt,
    io::{self, BufReader, Cursor, Read, Write},
    marker::PhantomData,
    num::NonZeroUsize,
    sync::Arc,
};

/// Current on-object format version for [`GroupDirectoryManifest`] and [`GroupDirectoryHead`].
pub const GROUP_DIRECTORY_FORMAT_VERSION: u32 = 1;

/// Default number of contiguous shard ordinals summarized by one [`GroupSummary`].
pub const DEFAULT_GROUP_DIRECTORY_GROUP_SIZE: usize = 64;

/// Framing magic distinguishing zstd-compressed group directory manifests (`S3GD\x01`).
pub const GROUP_DIRECTORY_ZSTD_MAGIC: &[u8; 5] = b"S3GD\x01";

const GROUP_DIRECTORY_ZSTD_HEADER_BYTES: usize =
    GROUP_DIRECTORY_ZSTD_MAGIC.len() + size_of::<u32>();

/// Zstd compression level used for framed group directory manifests.
pub const GROUP_DIRECTORY_ZSTD_LEVEL: i32 = 3;

/// Maximum zstd window log permitted when encoding/decoding framed manifests (2 MiB window).
pub const GROUP_DIRECTORY_ZSTD_WINDOW_LOG: u32 = 21;

/// Upper bound on uncompressed JSON size for a single group directory manifest (16 MiB).
pub const MAX_GROUP_DIRECTORY_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// Default per-reader heap budget across cached group directories (16 MiB).
pub const MAX_GROUP_DIRECTORY_BYTES: usize = 16 * 1024 * 1024;

const DECODE_READ_BUFFER_BYTES: usize = 64 * 1024;
const MAX_TRACKED_EPOCH_KEYS: usize = 4096;

/// Atomic head pointer referencing the active immutable [`GroupDirectoryManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupDirectoryHead {
    pub directory_uuid: String,
    pub manifest: ObjectRef,
    pub format_version: u32,
    pub shard_count: usize,
    pub group_count: usize,
    pub updated_at_ms: u64,
}

/// Conservative summary over one disjoint group of physical shards.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GroupSummary {
    pub group_id: u32,
    pub shards: Vec<u16>,
    pub shard_generations: Vec<u64>,
    pub covered_wal_positions: Vec<u64>,
    pub has_delta_overlay: bool,
    pub complete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregate_page_filter: Option<PageFilter>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merged_hints: Option<ClusterFilterHints>,
}

impl GroupSummary {
    /// Conservative resident heap byte estimate for cache accounting.
    pub fn heap_bytes(&self) -> usize {
        let vec_bytes = self
            .shards
            .capacity()
            .saturating_mul(size_of::<u16>())
            .saturating_add(
                self.shard_generations
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(
                self.covered_wal_positions
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            );
        let hints_bytes = self
            .merged_hints
            .as_ref()
            .map_or(0, ClusterFilterHints::heap_bytes);
        vec_bytes.saturating_add(hints_bytes)
    }

    fn is_structurally_valid(&self, shard_count: usize, group_size: usize) -> bool {
        if self.shards.is_empty() || self.shards.len() > group_size {
            return false;
        }
        if self.shard_generations.len() != self.shards.len()
            || self.covered_wal_positions.len() != self.shards.len()
        {
            return false;
        }
        if self.shards.windows(2).any(|w| w[0] >= w[1]) {
            return false;
        }
        if self.shards.iter().any(|&s| usize::from(s) >= shard_count) {
            return false;
        }
        if self.complete && self.has_delta_overlay {
            return false;
        }
        if let Some(hints) = &self.merged_hints
            && !hints.is_valid()
        {
            return false;
        }
        if self.complete {
            if self.aggregate_page_filter.is_none() {
                return false;
            }
            if !self
                .merged_hints
                .as_ref()
                .is_none_or(|h| !h.fields_truncated)
            {
                return false;
            }
        }
        true
    }

    /// Returns `false` only when this group is complete, overlay-free, valid,
    /// and the filter is proven empty against its aggregate Bloom filter or
    /// (when present and untruncated) merged filter hints.
    pub fn may_match(&self, compiled: &CompiledPageFilter, filter: &Filter) -> bool {
        if !self.complete || self.has_delta_overlay {
            return true;
        }
        let Some(agg) = &self.aggregate_page_filter else {
            return true;
        };
        if let Some(hints) = &self.merged_hints
            && (!hints.is_valid() || hints.fields_truncated)
        {
            return true;
        }
        if !compiled.is_always_true() && !compiled.may_match(agg) {
            return false;
        }
        if let Some(hints) = &self.merged_hints
            && !hints.may_match_filter(filter)
        {
            return false;
        }
        true
    }

    fn may_match_validated(&self, compiled: &CompiledPageFilter, filter: &Filter) -> bool {
        if !self.complete || self.has_delta_overlay {
            return true;
        }
        let Some(agg) = &self.aggregate_page_filter else {
            return true;
        };
        if let Some(hints) = &self.merged_hints
            && hints.fields_truncated
        {
            return true;
        }
        if !compiled.is_always_true() && !compiled.may_match(agg) {
            return false;
        }
        if let Some(hints) = &self.merged_hints
            && !hints.may_match_filter(filter)
        {
            return false;
        }
        true
    }
}

/// Versioned manifest describing a complete disjoint group partition over `0..shard_count`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GroupDirectoryManifest {
    pub format_version: u32,
    pub tenant: String,
    pub logical_index: String,
    pub shard_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_map_version: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_map_digest: Option<String>,
    pub group_size: usize,
    pub groups: Vec<GroupSummary>,
    pub created_at_ms: u64,
}

struct ManifestSeqBudgets {
    groups: Cell<usize>,
    shards: Cell<usize>,
    shard_generations: Cell<usize>,
    covered_wal_positions: Cell<usize>,
}

impl Default for ManifestSeqBudgets {
    fn default() -> Self {
        Self {
            groups: Cell::new(MAX_LOGICAL_SHARDS),
            shards: Cell::new(MAX_LOGICAL_SHARDS),
            shard_generations: Cell::new(MAX_LOGICAL_SHARDS),
            covered_wal_positions: Cell::new(MAX_LOGICAL_SHARDS),
        }
    }
}

struct BoundedBudgetVecSeed<'a, T> {
    budget: &'a Cell<usize>,
    label: &'static str,
    _marker: PhantomData<T>,
}

impl<'de, T: Deserialize<'de>> DeserializeSeed<'de> for BoundedBudgetVecSeed<'_, T> {
    type Value = Vec<T>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct SeqVisitor<'a, T> {
            budget: &'a Cell<usize>,
            label: &'static str,
            _marker: PhantomData<T>,
        }

        impl<'de, T: Deserialize<'de>> Visitor<'de> for SeqVisitor<'_, T> {
            type Value = Vec<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a sequence for {} within remaining budget {}",
                    self.label,
                    self.budget.get()
                )
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut remaining = self.budget.get();
                let reserve = seq.size_hint().unwrap_or(0).min(remaining);
                let mut items = Vec::with_capacity(reserve);
                loop {
                    if remaining == 0 {
                        if seq.next_element::<IgnoredAny>()?.is_some() {
                            return Err(de::Error::custom(format!(
                                "group directory {} exceeds maximum length {MAX_LOGICAL_SHARDS}",
                                self.label
                            )));
                        }
                        break;
                    }
                    match seq.next_element::<T>()? {
                        Some(item) => {
                            remaining -= 1;
                            self.budget.set(remaining);
                            items.push(item);
                        }
                        None => break,
                    }
                }
                Ok(items)
            }
        }

        deserializer.deserialize_seq(SeqVisitor {
            budget: self.budget,
            label: self.label,
            _marker: PhantomData,
        })
    }
}

fn deserialize_bounded_hint_fields<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, ClusterFieldHint>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct BoundedFieldsVisitor;

    impl<'de> Visitor<'de> for BoundedFieldsVisitor {
        type Value = BTreeMap<String, ClusterFieldHint>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "a map of at most {MAX_FILTER_HINT_FIELDS} field hints")
        }

        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut fields = BTreeMap::new();
            let mut seen_entries = 0usize;
            loop {
                if seen_entries >= MAX_FILTER_HINT_FIELDS {
                    if map.next_key::<IgnoredAny>()?.is_some() {
                        return Err(de::Error::custom(format!(
                            "filter hints exceed maximum field count {MAX_FILTER_HINT_FIELDS}"
                        )));
                    }
                    break;
                }
                let Some(key) = map.next_key::<String>()? else {
                    break;
                };
                if fields.contains_key(&key) {
                    return Err(de::Error::custom("duplicate field in filter hints"));
                }
                let value = map.next_value::<ClusterFieldHint>()?;
                fields.insert(key, value);
                seen_entries += 1;
            }
            Ok(fields)
        }
    }

    deserializer.deserialize_map(BoundedFieldsVisitor)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BoundedClusterFilterHints {
    row_count: u64,
    #[serde(default, deserialize_with = "deserialize_bounded_hint_fields")]
    fields: BTreeMap<String, ClusterFieldHint>,
    #[serde(default)]
    fields_truncated: bool,
}

impl From<BoundedClusterFilterHints> for ClusterFilterHints {
    fn from(bounded: BoundedClusterFilterHints) -> Self {
        Self {
            row_count: bounded.row_count,
            fields: bounded.fields,
            fields_truncated: bounded.fields_truncated,
        }
    }
}

pub(super) struct BoundedOptionalClusterFilterHintsSeed;

impl<'de> DeserializeSeed<'de> for BoundedOptionalClusterFilterHintsSeed {
    type Value = Option<ClusterFilterHints>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        Option::<BoundedClusterFilterHints>::deserialize(deserializer)
            .map(|opt| opt.map(ClusterFilterHints::from))
    }
}

fn deserialize_bounded_merged_hints<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<ClusterFilterHints>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    BoundedOptionalClusterFilterHintsSeed.deserialize(deserializer)
}

struct BoundedMergedHints(Option<ClusterFilterHints>);

impl<'de> Deserialize<'de> for BoundedMergedHints {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        deserialize_bounded_merged_hints(deserializer).map(Self)
    }
}

struct GroupSummarySeed<'a>(&'a ManifestSeqBudgets);

impl<'de> DeserializeSeed<'de> for GroupSummarySeed<'_> {
    type Value = GroupSummary;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            GroupId,
            Shards,
            ShardGenerations,
            CoveredWalPositions,
            HasDeltaOverlay,
            Complete,
            AggregatePageFilter,
            MergedHints,
        }

        const FIELDS: &[&str] = &[
            "group_id",
            "shards",
            "shard_generations",
            "covered_wal_positions",
            "has_delta_overlay",
            "complete",
            "aggregate_page_filter",
            "merged_hints",
        ];

        struct GroupSummaryVisitor<'a>(&'a ManifestSeqBudgets);

        impl<'de> Visitor<'de> for GroupSummaryVisitor<'_> {
            type Value = GroupSummary;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("struct GroupSummary")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut group_id = None;
                let mut shards = None;
                let mut shard_generations = None;
                let mut covered_wal_positions = None;
                let mut has_delta_overlay = None;
                let mut complete = None;
                let mut aggregate_page_filter = None;
                let mut merged_hints = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::GroupId => {
                            if group_id.is_some() {
                                return Err(de::Error::duplicate_field("group_id"));
                            }
                            group_id = Some(map.next_value::<u32>()?);
                        }
                        Field::Shards => {
                            if shards.is_some() {
                                return Err(de::Error::duplicate_field("shards"));
                            }
                            shards = Some(map.next_value_seed(BoundedBudgetVecSeed::<u16> {
                                budget: &self.0.shards,
                                label: "shards",
                                _marker: PhantomData,
                            })?);
                        }
                        Field::ShardGenerations => {
                            if shard_generations.is_some() {
                                return Err(de::Error::duplicate_field("shard_generations"));
                            }
                            shard_generations =
                                Some(map.next_value_seed(BoundedBudgetVecSeed::<u64> {
                                    budget: &self.0.shard_generations,
                                    label: "shard_generations",
                                    _marker: PhantomData,
                                })?);
                        }
                        Field::CoveredWalPositions => {
                            if covered_wal_positions.is_some() {
                                return Err(de::Error::duplicate_field("covered_wal_positions"));
                            }
                            covered_wal_positions =
                                Some(map.next_value_seed(BoundedBudgetVecSeed::<u64> {
                                    budget: &self.0.covered_wal_positions,
                                    label: "covered_wal_positions",
                                    _marker: PhantomData,
                                })?);
                        }
                        Field::HasDeltaOverlay => {
                            if has_delta_overlay.is_some() {
                                return Err(de::Error::duplicate_field("has_delta_overlay"));
                            }
                            has_delta_overlay = Some(map.next_value::<bool>()?);
                        }
                        Field::Complete => {
                            if complete.is_some() {
                                return Err(de::Error::duplicate_field("complete"));
                            }
                            complete = Some(map.next_value::<bool>()?);
                        }
                        Field::AggregatePageFilter => {
                            if aggregate_page_filter.is_some() {
                                return Err(de::Error::duplicate_field("aggregate_page_filter"));
                            }
                            aggregate_page_filter = Some(map.next_value::<Option<PageFilter>>()?);
                        }
                        Field::MergedHints => {
                            if merged_hints.is_some() {
                                return Err(de::Error::duplicate_field("merged_hints"));
                            }
                            merged_hints = Some(map.next_value::<BoundedMergedHints>()?.0);
                        }
                    }
                }

                Ok(GroupSummary {
                    group_id: group_id.ok_or_else(|| de::Error::missing_field("group_id"))?,
                    shards: shards.ok_or_else(|| de::Error::missing_field("shards"))?,
                    shard_generations: shard_generations
                        .ok_or_else(|| de::Error::missing_field("shard_generations"))?,
                    covered_wal_positions: covered_wal_positions
                        .ok_or_else(|| de::Error::missing_field("covered_wal_positions"))?,
                    has_delta_overlay: has_delta_overlay
                        .ok_or_else(|| de::Error::missing_field("has_delta_overlay"))?,
                    complete: complete.ok_or_else(|| de::Error::missing_field("complete"))?,
                    aggregate_page_filter: aggregate_page_filter.flatten(),
                    merged_hints: merged_hints.flatten(),
                })
            }
        }

        deserializer.deserialize_struct("GroupSummary", FIELDS, GroupSummaryVisitor(self.0))
    }
}

struct BoundedGroupsVecSeed<'a>(&'a ManifestSeqBudgets);

impl<'de> DeserializeSeed<'de> for BoundedGroupsVecSeed<'_> {
    type Value = Vec<GroupSummary>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct SeqVisitor<'a>(&'a ManifestSeqBudgets);

        impl<'de> Visitor<'de> for SeqVisitor<'_> {
            type Value = Vec<GroupSummary>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a sequence of at most {MAX_LOGICAL_SHARDS} groups")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut remaining = self.0.groups.get();
                let reserve = seq.size_hint().unwrap_or(0).min(remaining);
                let mut items = Vec::with_capacity(reserve);
                loop {
                    if remaining == 0 {
                        if seq.next_element::<IgnoredAny>()?.is_some() {
                            return Err(de::Error::custom(format!(
                                "group directory groups exceeds maximum length {MAX_LOGICAL_SHARDS}"
                            )));
                        }
                        break;
                    }
                    match seq.next_element_seed(GroupSummarySeed(self.0))? {
                        Some(item) => {
                            remaining -= 1;
                            self.0.groups.set(remaining);
                            items.push(item);
                        }
                        None => break,
                    }
                }
                Ok(items)
            }
        }

        deserializer.deserialize_seq(SeqVisitor(self.0))
    }
}

struct GroupDirectoryManifestSeed<'a>(&'a ManifestSeqBudgets);

impl<'de> DeserializeSeed<'de> for GroupDirectoryManifestSeed<'_> {
    type Value = GroupDirectoryManifest;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            FormatVersion,
            Tenant,
            LogicalIndex,
            ShardCount,
            PartitionMapVersion,
            PartitionMapDigest,
            GroupSize,
            Groups,
            CreatedAtMs,
        }

        const FIELDS: &[&str] = &[
            "format_version",
            "tenant",
            "logical_index",
            "shard_count",
            "partition_map_version",
            "partition_map_digest",
            "group_size",
            "groups",
            "created_at_ms",
        ];

        struct ManifestVisitor<'a>(&'a ManifestSeqBudgets);

        impl<'de> Visitor<'de> for ManifestVisitor<'_> {
            type Value = GroupDirectoryManifest;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("struct GroupDirectoryManifest")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut format_version = None;
                let mut tenant = None;
                let mut logical_index = None;
                let mut shard_count = None;
                let mut partition_map_version = None;
                let mut partition_map_digest = None;
                let mut group_size = None;
                let mut groups = None;
                let mut created_at_ms = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::FormatVersion => {
                            if format_version.is_some() {
                                return Err(de::Error::duplicate_field("format_version"));
                            }
                            format_version = Some(map.next_value::<u32>()?);
                        }
                        Field::Tenant => {
                            if tenant.is_some() {
                                return Err(de::Error::duplicate_field("tenant"));
                            }
                            tenant = Some(map.next_value::<String>()?);
                        }
                        Field::LogicalIndex => {
                            if logical_index.is_some() {
                                return Err(de::Error::duplicate_field("logical_index"));
                            }
                            logical_index = Some(map.next_value::<String>()?);
                        }
                        Field::ShardCount => {
                            if shard_count.is_some() {
                                return Err(de::Error::duplicate_field("shard_count"));
                            }
                            shard_count = Some(map.next_value::<usize>()?);
                        }
                        Field::PartitionMapVersion => {
                            if partition_map_version.is_some() {
                                return Err(de::Error::duplicate_field("partition_map_version"));
                            }
                            partition_map_version = Some(map.next_value::<Option<u64>>()?);
                        }
                        Field::PartitionMapDigest => {
                            if partition_map_digest.is_some() {
                                return Err(de::Error::duplicate_field("partition_map_digest"));
                            }
                            partition_map_digest = Some(map.next_value::<Option<String>>()?);
                        }
                        Field::GroupSize => {
                            if group_size.is_some() {
                                return Err(de::Error::duplicate_field("group_size"));
                            }
                            let value = map.next_value::<usize>()?;
                            validate_group_size(value).map_err(|_| {
                                de::Error::custom(format!(
                                    "group directory group_size must be 1..={MAX_LOGICAL_SHARDS}"
                                ))
                            })?;
                            group_size = Some(value);
                        }
                        Field::Groups => {
                            if groups.is_some() {
                                return Err(de::Error::duplicate_field("groups"));
                            }
                            groups = Some(map.next_value_seed(BoundedGroupsVecSeed(self.0))?);
                        }
                        Field::CreatedAtMs => {
                            if created_at_ms.is_some() {
                                return Err(de::Error::duplicate_field("created_at_ms"));
                            }
                            created_at_ms = Some(map.next_value::<u64>()?);
                        }
                    }
                }

                Ok(GroupDirectoryManifest {
                    format_version: format_version
                        .ok_or_else(|| de::Error::missing_field("format_version"))?,
                    tenant: tenant.ok_or_else(|| de::Error::missing_field("tenant"))?,
                    logical_index: logical_index
                        .ok_or_else(|| de::Error::missing_field("logical_index"))?,
                    shard_count: shard_count
                        .ok_or_else(|| de::Error::missing_field("shard_count"))?,
                    partition_map_version: partition_map_version.flatten(),
                    partition_map_digest: partition_map_digest.flatten(),
                    group_size: group_size.ok_or_else(|| de::Error::missing_field("group_size"))?,
                    groups: groups.ok_or_else(|| de::Error::missing_field("groups"))?,
                    created_at_ms: created_at_ms
                        .ok_or_else(|| de::Error::missing_field("created_at_ms"))?,
                })
            }
        }

        deserializer.deserialize_struct("GroupDirectoryManifest", FIELDS, ManifestVisitor(self.0))
    }
}

impl<'de> Deserialize<'de> for GroupSummary {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let budgets = ManifestSeqBudgets::default();
        GroupSummarySeed(&budgets).deserialize(deserializer)
    }
}

impl<'de> Deserialize<'de> for GroupDirectoryManifest {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let budgets = ManifestSeqBudgets::default();
        GroupDirectoryManifestSeed(&budgets).deserialize(deserializer)
    }
}

/// Identity and topology binding that a [`GroupDirectory`] must match before any
/// group may be excluded on the read path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupDirectoryBinding {
    pub tenant: String,
    pub logical_index: String,
    pub shard_count: usize,
    pub partition_map_version: Option<u64>,
    pub partition_map_digest: Option<String>,
}

impl GroupDirectoryBinding {
    /// Creates an explicit binding.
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
}

/// Per-shard summary input supplied when building or incrementally refreshing a
/// [`GroupDirectory`].
#[derive(Clone, Debug, PartialEq)]
pub struct MemberShardSummaryInput {
    pub shard: u16,
    pub generation: u64,
    pub covered_wal_position: u64,
    pub has_delta_overlay: bool,
    pub page_filter: Option<PageFilter>,
    pub filter_hints: Option<ClusterFilterHints>,
}

/// Authoritative per-member freshness evidence supplied by a reader at query time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberCutState {
    pub generation: u64,
    pub cursor: u64,
    pub has_newer_wal: bool,
}

/// Freshness policy for read-path group eligibility evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupFreshnessMode {
    /// Every member must present a verified cut matching its generation with
    /// `cursor <= covered_wal_positions[i]` and `!has_newer_wal`.
    Strong,
    /// Allows exclusion when `now_ms >= verified_at_ms` and
    /// `now_ms - verified_at_ms <= max_staleness_ms`; any supplied member cut
    /// must still match generation and WAL coverage.
    Eventual {
        max_staleness_ms: u64,
        now_ms: u64,
        verified_at_ms: u64,
    },
}

/// Explicit reason a group remained eligible instead of being skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupFallbackReason {
    BindingMismatch,
    CorruptOrInvalid,
    IncompleteGroup,
    HasDeltaOverlay,
    StaleOrUnverifiedMember,
    TtlExpired,
    MissingSummary,
    FilterMayMatch,
}

/// Per-group decision produced by [`evaluate_group_eligibility`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupEligibilityVerdict {
    ProvenEmpty,
    Eligible(GroupFallbackReason),
}

/// Aggregate result of evaluating all groups in a [`GroupDirectory`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupEligibilityResult {
    pub eligible_bits: ShardBitSet,
    pub verdicts: Vec<GroupEligibilityVerdict>,
    pub excluded_groups: usize,
    pub excluded_shards: usize,
}

/// Per-group freshness certificate captured from resident snapshot cuts under a
/// single read lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupFreshnessCert {
    pub verified: bool,
    pub oldest_fetched_at: Option<std::time::Instant>,
}

impl GroupFreshnessCert {
    /// Fail-closed unverified certificate used when any member is missing,
    /// stale, WAL-dirty, generation-mismatched, or the group is incomplete.
    pub const UNVERIFIED: Self = Self {
        verified: false,
        oldest_fetched_at: None,
    };

    #[inline]
    pub fn is_fresh_at(&self, max_age: std::time::Duration, now: std::time::Instant) -> bool {
        self.verified
            && self
                .oldest_fetched_at
                .is_some_and(|oldest| now.saturating_duration_since(oldest) <= max_age)
    }
}

/// Precomputed immutable flags summarizing whether a
/// [`VerifiedGroupDirectoryView`] can ever need a background upgrade check.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupDirectoryUpgradeSummary {
    pub groups_len_mismatch: bool,
    pub has_delta_groups: bool,
    pub has_unverified_complete_groups: bool,
    pub has_incomplete_groups: bool,
    pub hintless_complete_group_indices: Arc<[usize]>,
}

impl GroupDirectoryUpgradeSummary {
    /// Computes upgrade-check summary flags once from validated directory groups
    /// and their corresponding freshness certificates.
    pub fn from_view(directory: &GroupDirectory, group_certs: &[GroupFreshnessCert]) -> Self {
        let groups = directory.groups();
        let groups_len_mismatch = groups.len() != group_certs.len();
        let mut has_delta_groups = false;
        let mut has_unverified_complete_groups = false;
        let mut has_incomplete_groups = false;
        let mut hintless_complete = Vec::new();
        for (idx, g) in groups.iter().enumerate() {
            if g.has_delta_overlay {
                has_delta_groups = true;
                continue;
            }
            if g.complete {
                let verified = group_certs.get(idx).is_some_and(|c| c.verified);
                if !verified {
                    has_unverified_complete_groups = true;
                }
                if g.merged_hints.is_none() {
                    hintless_complete.push(idx);
                }
            } else {
                has_incomplete_groups = true;
            }
        }
        Self {
            groups_len_mismatch,
            has_delta_groups,
            has_unverified_complete_groups,
            has_incomplete_groups,
            hintless_complete_group_indices: Arc::from(hintless_complete.into_boxed_slice()),
        }
    }

    #[inline]
    pub fn is_fully_upgraded_and_verified(&self) -> bool {
        !self.groups_len_mismatch
            && !self.has_delta_groups
            && !self.has_unverified_complete_groups
            && !self.has_incomplete_groups
            && self.hintless_complete_group_indices.is_empty()
    }
}

/// Immutable snapshot of a validated [`GroupDirectory`] paired with its
/// publication/content/eviction fences and per-group freshness certificates.
#[derive(Clone, Debug)]
pub struct VerifiedGroupDirectoryView {
    pub binding: GroupDirectoryBinding,
    pub publish_seq: u64,
    pub content_epoch: u64,
    pub eviction_epoch: u64,
    pub directory: Arc<GroupDirectory>,
    pub group_certs: Arc<[GroupFreshnessCert]>,
    pub oldest_verified_at: Option<std::time::Instant>,
    pub upgrade_summary: GroupDirectoryUpgradeSummary,
}

/// Validated immutable group directory held behind `Arc` in caches and readers.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupDirectory {
    manifest: GroupDirectoryManifest,
    heap_bytes: usize,
    validated: bool,
}

impl GroupDirectory {
    /// Validates `manifest` and constructs an immutable [`GroupDirectory`].
    pub fn new(manifest: GroupDirectoryManifest) -> Result<Self> {
        validate_group_directory_manifest(&manifest)?;
        let heap_bytes = manifest_heap_bytes(&manifest);
        Ok(Self {
            manifest,
            heap_bytes,
            validated: true,
        })
    }

    /// Decodes and validates a manifest payload (plain JSON or `S3GD\x01` zstd).
    pub fn from_manifest_bytes(bytes: &[u8]) -> Result<Self> {
        let manifest = decode_group_directory_manifest(bytes)?;
        let heap_bytes = manifest_heap_bytes(&manifest);
        Ok(Self {
            manifest,
            heap_bytes,
            validated: true,
        })
    }

    /// Returns `true` when this directory's encoded binding matches `binding`.
    pub fn matches_binding(&self, binding: &GroupDirectoryBinding) -> bool {
        self.manifest.tenant == binding.tenant
            && self.manifest.logical_index == binding.logical_index
            && self.manifest.shard_count == binding.shard_count
            && self.manifest.partition_map_version == binding.partition_map_version
            && self.manifest.partition_map_digest == binding.partition_map_digest
    }

    /// Returns the underlying validated manifest.
    pub fn manifest(&self) -> &GroupDirectoryManifest {
        &self.manifest
    }

    /// Returns the binding encoded inside this directory.
    pub fn binding(&self) -> GroupDirectoryBinding {
        GroupDirectoryBinding {
            tenant: self.manifest.tenant.clone(),
            logical_index: self.manifest.logical_index.clone(),
            shard_count: self.manifest.shard_count,
            partition_map_version: self.manifest.partition_map_version,
            partition_map_digest: self.manifest.partition_map_digest.clone(),
        }
    }

    /// Returns all disjoint group summaries.
    pub fn groups(&self) -> &[GroupSummary] {
        &self.manifest.groups
    }

    /// Returns the total logical shard count covered by this directory.
    pub fn shard_count(&self) -> usize {
        self.manifest.shard_count
    }

    /// Returns the target group size configured when building this directory.
    pub fn group_size(&self) -> usize {
        self.manifest.group_size
    }

    /// Returns the conservative resident heap byte estimate used for cache accounting.
    pub fn heap_bytes(&self) -> usize {
        self.heap_bytes
    }

    /// Builds a [`GroupDirectoryHead`] referencing `manifest_ref`.
    pub fn head(
        &self,
        directory_uuid: impl Into<String>,
        manifest_ref: ObjectRef,
        updated_at_ms: u64,
    ) -> GroupDirectoryHead {
        GroupDirectoryHead {
            directory_uuid: directory_uuid.into(),
            manifest: manifest_ref,
            format_version: self.manifest.format_version,
            shard_count: self.manifest.shard_count,
            group_count: self.manifest.groups.len(),
            updated_at_ms,
        }
    }
}

/// Result returned by [`refresh_group_directory_incremental`].
#[derive(Clone, Debug)]
pub struct IncrementalRefreshResult {
    pub directory: Arc<GroupDirectory>,
    pub rebuilt_groups: usize,
}

fn manifest_heap_bytes(manifest: &GroupDirectoryManifest) -> usize {
    let digest_bytes = manifest
        .partition_map_digest
        .as_ref()
        .map_or(0, String::capacity);
    let groups_vec = manifest
        .groups
        .capacity()
        .saturating_mul(size_of::<GroupSummary>());
    let groups_inner = manifest
        .groups
        .iter()
        .fold(0usize, |acc, g| acc.saturating_add(g.heap_bytes()));
    size_of::<GroupDirectoryManifest>()
        .saturating_add(manifest.tenant.capacity())
        .saturating_add(manifest.logical_index.capacity())
        .saturating_add(digest_bytes)
        .saturating_add(groups_vec)
        .saturating_add(groups_inner)
}

fn validate_binding(binding: &GroupDirectoryBinding) -> Result<()> {
    if binding.tenant.is_empty() {
        return Err(corrupt("group directory tenant must be non-empty"));
    }
    if binding.logical_index.is_empty() {
        return Err(corrupt("group directory logical_index must be non-empty"));
    }
    validate_logical_shard_count(binding.shard_count).map_err(|msg| corrupt(&msg))?;
    if let Some(digest) = &binding.partition_map_digest
        && digest.is_empty()
    {
        return Err(corrupt(
            "group directory partition_map_digest must be non-empty when present",
        ));
    }
    Ok(())
}

fn index_members(
    shard_count: usize,
    members: &[MemberShardSummaryInput],
) -> Result<Vec<&MemberShardSummaryInput>> {
    if members.len() != shard_count {
        return Err(corrupt(
            "group directory member input count must equal shard_count",
        ));
    }
    let mut indexed: Vec<Option<&MemberShardSummaryInput>> = vec![None; shard_count];
    for member in members {
        let ordinal = usize::from(member.shard);
        if ordinal >= shard_count {
            return Err(corrupt("group directory member shard ordinal out of range"));
        }
        if indexed[ordinal].is_some() {
            return Err(corrupt("group directory contains duplicate member shard"));
        }
        indexed[ordinal] = Some(member);
    }
    indexed
        .into_iter()
        .map(|slot| slot.ok_or_else(|| corrupt("group directory missing member shard")))
        .collect()
}

fn merge_group_summary(group_id: u32, members: &[&MemberShardSummaryInput]) -> GroupSummary {
    let mut shards = Vec::with_capacity(members.len());
    let mut shard_generations = Vec::with_capacity(members.len());
    let mut covered_wal_positions = Vec::with_capacity(members.len());
    let mut has_delta_overlay = false;

    for member in members {
        shards.push(member.shard);
        shard_generations.push(member.generation);
        covered_wal_positions.push(member.covered_wal_position);
        has_delta_overlay |= member.has_delta_overlay;
    }

    if has_delta_overlay {
        return GroupSummary {
            group_id,
            shards,
            shard_generations,
            covered_wal_positions,
            has_delta_overlay: true,
            complete: false,
            aggregate_page_filter: None,
            merged_hints: None,
        };
    }

    let mut aggregate_page_filter = Some(PageFilter::default());
    for member in members {
        match (aggregate_page_filter.as_mut(), member.page_filter.as_ref()) {
            (Some(agg), Some(pf)) => agg.union_assign(pf),
            _ => {
                aggregate_page_filter = None;
                break;
            }
        }
    }

    let merged_hints =
        ClusterFilterHints::merge_from_hints(members.iter().map(|m| m.filter_hints.as_ref()));

    let (complete, aggregate_page_filter, merged_hints) =
        match (aggregate_page_filter, merged_hints) {
            (Some(agg), Some(hints)) => (true, Some(agg), Some(hints)),
            (Some(agg), None) => (true, Some(agg), None),
            (None, _) => (false, None, None),
        };

    GroupSummary {
        group_id,
        shards,
        shard_generations,
        covered_wal_positions,
        has_delta_overlay: false,
        complete,
        aggregate_page_filter,
        merged_hints,
    }
}

fn validate_group_size(group_size: usize) -> Result<()> {
    if !(1..=MAX_LOGICAL_SHARDS).contains(&group_size) {
        return Err(corrupt(&format!(
            "group directory group_size must be 1..={MAX_LOGICAL_SHARDS}"
        )));
    }
    Ok(())
}

/// Validates every structural and fail-closed invariant of a [`GroupDirectoryManifest`].
pub fn validate_group_directory_manifest(manifest: &GroupDirectoryManifest) -> Result<()> {
    if manifest.format_version != GROUP_DIRECTORY_FORMAT_VERSION {
        return Err(corrupt("unsupported group directory format_version"));
    }
    if manifest.tenant.is_empty() {
        return Err(corrupt("group directory tenant must be non-empty"));
    }
    if manifest.logical_index.is_empty() {
        return Err(corrupt("group directory logical_index must be non-empty"));
    }
    validate_logical_shard_count(manifest.shard_count).map_err(|msg| corrupt(&msg))?;
    validate_group_size(manifest.group_size)?;
    if let Some(digest) = &manifest.partition_map_digest
        && digest.is_empty()
    {
        return Err(corrupt(
            "group directory partition_map_digest must be non-empty when present",
        ));
    }

    let expected_groups = manifest.shard_count.div_ceil(manifest.group_size);
    if manifest.groups.len() != expected_groups {
        return Err(corrupt(
            "group directory group count does not match shard_count and group_size",
        ));
    }

    let mut seen = ShardBitSet::new(manifest.shard_count);
    for (idx, group) in manifest.groups.iter().enumerate() {
        let expected_id =
            u32::try_from(idx).map_err(|_| corrupt("group directory group_id overflow"))?;
        if group.group_id != expected_id {
            return Err(corrupt("group directory group_id out of sequence"));
        }
        if !group.is_structurally_valid(manifest.shard_count, manifest.group_size) {
            return Err(corrupt("group directory contains invalid group summary"));
        }
        for &shard in &group.shards {
            if !seen.insert(usize::from(shard)) {
                return Err(corrupt(
                    "group directory shard ordinals do not form a disjoint partition",
                ));
            }
        }
    }

    if seen.count_ones() != manifest.shard_count {
        return Err(corrupt(
            "group directory shard ordinals do not cover 0..shard_count",
        ));
    }
    Ok(())
}

/// Builds an immutable [`GroupDirectory`] partitioning `0..binding.shard_count`
/// into disjoint contiguous groups of `group_size`.
pub fn build_group_directory(
    binding: GroupDirectoryBinding,
    group_size: usize,
    members: &[MemberShardSummaryInput],
    created_at_ms: u64,
) -> Result<Arc<GroupDirectory>> {
    validate_binding(&binding)?;
    validate_group_size(group_size)?;
    let indexed = index_members(binding.shard_count, members)?;

    let group_count = binding.shard_count.div_ceil(group_size);
    let mut groups = Vec::with_capacity(group_count);
    for (group_idx, chunk) in indexed.chunks(group_size).enumerate() {
        let group_id =
            u32::try_from(group_idx).map_err(|_| corrupt("group directory group_id overflow"))?;
        groups.push(merge_group_summary(group_id, chunk));
    }

    let manifest = GroupDirectoryManifest {
        format_version: GROUP_DIRECTORY_FORMAT_VERSION,
        tenant: binding.tenant,
        logical_index: binding.logical_index,
        shard_count: binding.shard_count,
        partition_map_version: binding.partition_map_version,
        partition_map_digest: binding.partition_map_digest,
        group_size,
        groups,
        created_at_ms,
    };
    Ok(Arc::new(GroupDirectory::new(manifest)?))
}

fn group_is_dirty(group: &GroupSummary, indexed: &[&MemberShardSummaryInput]) -> bool {
    let mut any_delta = false;
    for (pos, &shard) in group.shards.iter().enumerate() {
        let member = indexed[usize::from(shard)];
        if member.generation != group.shard_generations[pos]
            || member.covered_wal_position != group.covered_wal_positions[pos]
        {
            return true;
        }
        any_delta |= member.has_delta_overlay;
    }
    any_delta != group.has_delta_overlay
}

/// Incrementally refreshes `current`, rebuilding only groups whose member
/// `(generation, covered_wal_position, has_delta_overlay)` changed (or all
/// groups if `partition_map_version` / `partition_map_digest` changed).
pub fn refresh_group_directory_incremental(
    current: &GroupDirectory,
    binding: &GroupDirectoryBinding,
    members: &[MemberShardSummaryInput],
    updated_at_ms: u64,
) -> Result<IncrementalRefreshResult> {
    validate_binding(binding)?;
    validate_group_size(current.manifest.group_size)?;
    if current.manifest.tenant != binding.tenant
        || current.manifest.logical_index != binding.logical_index
        || current.manifest.shard_count != binding.shard_count
    {
        return Err(corrupt(
            "group directory binding mismatch for incremental refresh",
        ));
    }
    let indexed = index_members(binding.shard_count, members)?;
    let topology_changed = current.manifest.partition_map_version != binding.partition_map_version
        || current.manifest.partition_map_digest != binding.partition_map_digest;

    let mut groups = Vec::with_capacity(current.manifest.groups.len());
    let mut rebuilt_groups = 0usize;
    let mut chunk_members =
        Vec::with_capacity(current.manifest.group_size.min(binding.shard_count));

    for existing in &current.manifest.groups {
        if topology_changed || group_is_dirty(existing, &indexed) {
            chunk_members.clear();
            for &shard in &existing.shards {
                chunk_members.push(indexed[usize::from(shard)]);
            }
            groups.push(merge_group_summary(existing.group_id, &chunk_members));
            rebuilt_groups = rebuilt_groups.saturating_add(1);
        } else {
            groups.push(existing.clone());
        }
    }

    let manifest = GroupDirectoryManifest {
        format_version: GROUP_DIRECTORY_FORMAT_VERSION,
        tenant: binding.tenant.clone(),
        logical_index: binding.logical_index.clone(),
        shard_count: binding.shard_count,
        partition_map_version: binding.partition_map_version,
        partition_map_digest: binding.partition_map_digest.clone(),
        group_size: current.manifest.group_size,
        groups,
        created_at_ms: updated_at_ms,
    };
    let directory = Arc::new(GroupDirectory::new(manifest)?);
    Ok(IncrementalRefreshResult {
        directory,
        rebuilt_groups,
    })
}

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

struct BoundedFrameReader<R> {
    inner: R,
    expected_len: usize,
    read_bytes: usize,
    checked_prefix: bool,
}

impl<R: Read> Read for BoundedFrameReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n == 0 {
            return Ok(0);
        }
        if !self.checked_prefix {
            self.checked_prefix = true;
            if buf[0] != b'{' {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "group directory manifest missing JSON object prefix",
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
                    "group directory manifest decompressed length exceeded header claim",
                )
            })?;
        self.read_bytes = next;
        Ok(n)
    }
}

/// Encodes a validated [`GroupDirectoryManifest`] as plain JSON when it fits
/// within `MAX_BATCH_BYTES` (1 MiB), or as `S3GD\x01` + little-endian `u32`
/// uncompressed length + single-frame zstd otherwise.
pub fn encode_group_directory_manifest(manifest: &GroupDirectoryManifest) -> Result<Bytes> {
    validate_group_directory_manifest(manifest)?;
    let mut counter = BoundedCountingWriter {
        written: 0,
        limit: MAX_GROUP_DIRECTORY_UNCOMPRESSED_BYTES,
    };
    match serde_json::to_writer(&mut counter, manifest) {
        Ok(()) => {}
        Err(err) if err.io_error_kind() == Some(io::ErrorKind::WriteZero) => {
            return Err(Error::Capacity(
                "group directory manifest exceeds maximum uncompressed size".into(),
            ));
        }
        Err(err) => return Err(err.into()),
    }
    let exact_json_bytes = counter.written;

    if exact_json_bytes <= MAX_BATCH_BYTES {
        let mut encoded = Vec::with_capacity(exact_json_bytes);
        serde_json::to_writer(&mut encoded, manifest)?;
        return Ok(Bytes::from(encoded));
    }

    let uncompressed_len = u32::try_from(exact_json_bytes).map_err(|_| {
        Error::Capacity("group directory manifest exceeds maximum framing length".into())
    })?;
    let mut out = BoundedVecWriter {
        buf: Vec::with_capacity(GROUP_DIRECTORY_ZSTD_HEADER_BYTES.saturating_add(64 * 1024)),
        limit: MAX_BATCH_BYTES,
    };
    out.buf.extend_from_slice(GROUP_DIRECTORY_ZSTD_MAGIC);
    out.buf.extend_from_slice(&uncompressed_len.to_le_bytes());

    let mut encoder = zstd::stream::write::Encoder::new(out, GROUP_DIRECTORY_ZSTD_LEVEL)
        .map_err(|_| corrupt("group directory manifest encoder init failed"))?;
    encoder
        .set_pledged_src_size(Some(exact_json_bytes as u64))
        .map_err(|_| corrupt("group directory manifest encoder size init failed"))?;
    encoder
        .window_log(GROUP_DIRECTORY_ZSTD_WINDOW_LOG)
        .map_err(|_| corrupt("group directory manifest encoder window init failed"))?;
    match serde_json::to_writer(&mut encoder, manifest) {
        Ok(()) => {}
        Err(err) if err.io_error_kind() == Some(io::ErrorKind::WriteZero) => {
            return Err(Error::Capacity(
                "group directory manifest exceeds 1 MiB object limit".into(),
            ));
        }
        Err(err) => return Err(err.into()),
    }
    let finished = match encoder.finish() {
        Ok(writer) => writer,
        Err(err) if err.kind() == io::ErrorKind::WriteZero => {
            return Err(Error::Capacity(
                "group directory manifest exceeds 1 MiB object limit".into(),
            ));
        }
        Err(_) => return Err(corrupt("group directory manifest compression failed")),
    };
    Ok(Bytes::from(finished.buf))
}

/// Decodes and validates a [`GroupDirectoryManifest`] encoded as plain JSON or
/// `S3GD\x01`-framed single-frame zstd with strict length and framing checks.
pub fn decode_group_directory_manifest(bytes: &[u8]) -> Result<GroupDirectoryManifest> {
    if bytes.is_empty() || bytes.len() > MAX_BATCH_BYTES {
        return Err(corrupt("group directory manifest payload size invalid"));
    }

    let manifest: GroupDirectoryManifest = if bytes.starts_with(b"{") {
        let mut de = serde_json::Deserializer::from_slice(bytes);
        let parsed = GroupDirectoryManifest::deserialize(&mut de)
            .map_err(|_| corrupt("invalid group directory manifest JSON encoding"))?;
        de.end()
            .map_err(|_| corrupt("trailing bytes in group directory manifest JSON"))?;
        parsed
    } else if bytes.starts_with(GROUP_DIRECTORY_ZSTD_MAGIC) {
        if bytes.len() <= GROUP_DIRECTORY_ZSTD_HEADER_BYTES {
            return Err(corrupt("truncated group directory manifest framing header"));
        }
        let len_bytes: [u8; 4] = bytes
            [GROUP_DIRECTORY_ZSTD_MAGIC.len()..GROUP_DIRECTORY_ZSTD_HEADER_BYTES]
            .try_into()
            .map_err(|_| corrupt("invalid group directory manifest framing length"))?;
        let uncompressed_len = u32::from_le_bytes(len_bytes) as usize;
        if uncompressed_len == 0 || uncompressed_len > MAX_GROUP_DIRECTORY_UNCOMPRESSED_BYTES {
            return Err(corrupt(
                "group directory manifest uncompressed length invalid",
            ));
        }
        let compressed = &bytes[GROUP_DIRECTORY_ZSTD_HEADER_BYTES..];
        let mut decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(compressed))
            .map_err(|_| corrupt("invalid group directory manifest zstd stream"))?;
        decoder
            .window_log_max(GROUP_DIRECTORY_ZSTD_WINDOW_LOG)
            .map_err(|_| corrupt("group directory manifest decoder window init failed"))?;
        let decoder = decoder.single_frame();
        let mut buf_reader = BufReader::with_capacity(
            DECODE_READ_BUFFER_BYTES,
            BoundedFrameReader {
                inner: decoder,
                expected_len: uncompressed_len,
                read_bytes: 0,
                checked_prefix: false,
            },
        );
        let mut de = serde_json::Deserializer::from_reader(&mut buf_reader);
        let parsed = GroupDirectoryManifest::deserialize(&mut de)
            .map_err(|_| corrupt("invalid group directory manifest JSON encoding"))?;
        de.end()
            .map_err(|_| corrupt("trailing bytes inside group directory manifest JSON stream"))?;
        drop(de);
        let mut tail = [0u8; 256];
        loop {
            let n = buf_reader
                .read(&mut tail)
                .map_err(|_| corrupt("corrupt group directory manifest zstd payload"))?;
            if n == 0 {
                break;
            }
            if !tail[..n].iter().all(u8::is_ascii_whitespace) {
                return Err(corrupt(
                    "trailing bytes inside group directory manifest zstd payload",
                ));
            }
        }
        let frame_reader = buf_reader.into_inner();
        if frame_reader.read_bytes != uncompressed_len {
            return Err(corrupt(
                "group directory manifest decompressed length mismatch",
            ));
        }
        let mut raw = frame_reader.inner.finish();
        let mut trailing = [0u8; 1];
        if raw
            .read(&mut trailing)
            .map_err(|_| corrupt("invalid trailing group directory manifest zstd bytes"))?
            != 0
        {
            return Err(corrupt(
                "trailing bytes after group directory manifest zstd frame",
            ));
        }
        parsed
    } else {
        return Err(corrupt("invalid group directory manifest framing"));
    };

    validate_group_directory_manifest(&manifest)?;
    Ok(manifest)
}

/// Cache key scoping one resident [`GroupDirectory`] per logical index.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GroupDirectoryCacheKey {
    pub tenant: String,
    pub logical_index: String,
}

impl GroupDirectoryCacheKey {
    pub fn new(tenant: impl Into<String>, logical_index: impl Into<String>) -> Self {
        Self {
            tenant: tenant.into(),
            logical_index: logical_index.into(),
        }
    }
}

struct CachedGroupDirectory {
    directory: Arc<GroupDirectory>,
    eviction_epoch: u64,
    charged_bytes: usize,
}

fn cache_key_overhead_bytes(key: &GroupDirectoryCacheKey) -> usize {
    size_of::<GroupDirectoryCacheKey>()
        .saturating_add(size_of::<CachedGroupDirectory>())
        .saturating_add(key.tenant.capacity())
        .saturating_add(key.logical_index.capacity())
}

/// Bounded LRU cache of immutable [`GroupDirectory`] instances charged by
/// `heap_bytes()` with per-key eviction-epoch fencing so stale async fills
/// cannot resurrect or overwrite evicted entries.
pub struct GroupDirectoryCache {
    max_bytes: usize,
    used_bytes: usize,
    next_epoch: u64,
    floor_epoch: u64,
    epochs: LruCache<GroupDirectoryCacheKey, u64>,
    entries: LruCache<GroupDirectoryCacheKey, CachedGroupDirectory>,
    evictions: u64,
    rejected_stale_inserts: u64,
}

impl Default for GroupDirectoryCache {
    fn default() -> Self {
        Self::new(MAX_GROUP_DIRECTORY_BYTES)
    }
}

impl GroupDirectoryCache {
    /// Creates an empty cache bounded by `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            next_epoch: 1,
            floor_epoch: 0,
            epochs: LruCache::new(
                NonZeroUsize::new(MAX_TRACKED_EPOCH_KEYS).expect("MAX_TRACKED_EPOCH_KEYS > 0"),
            ),
            entries: LruCache::unbounded(),
            evictions: 0,
            rejected_stale_inserts: 0,
        }
    }

    /// Returns the configured byte ceiling.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns currently charged bytes across all resident entries.
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Returns the number of resident entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries are resident.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the cumulative number of evicted or oversized-dropped entries.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Returns the cumulative number of stale fenced inserts rejected.
    pub fn rejected_stale_inserts(&self) -> u64 {
        self.rejected_stale_inserts
    }

    /// Returns the current eviction epoch to capture before an async load.
    pub fn current_epoch(&self, key: &GroupDirectoryCacheKey) -> u64 {
        if let Some(&epoch) = self.epochs.peek(key) {
            return epoch;
        }
        if let Some(entry) = self.entries.peek(key) {
            return entry.eviction_epoch;
        }
        self.floor_epoch
    }

    fn bump_key_epoch(&mut self, key: GroupDirectoryCacheKey) -> u64 {
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        if let Some((dropped_key, dropped_epoch)) = self.epochs.push(key, epoch)
            && !self.epochs.contains(&dropped_key)
        {
            self.floor_epoch = self.floor_epoch.max(dropped_epoch.saturating_add(1));
        }
        epoch
    }

    /// Removes `key` if resident and advances its eviction epoch so in-flight
    /// fills captured earlier are rejected.
    pub fn invalidate(&mut self, key: &GroupDirectoryCacheKey) -> u64 {
        if let Some(removed) = self.entries.pop(key) {
            self.used_bytes = self.used_bytes.saturating_sub(removed.charged_bytes);
            self.evictions = self.evictions.saturating_add(1);
        }
        self.bump_key_epoch(key.clone())
    }

    /// Removes all resident entries belonging to `tenant` and advances eviction
    /// epochs so in-flight fills captured earlier cannot resurrect entries.
    pub fn invalidate_tenant(&mut self, tenant: &str) -> u64 {
        let doomed_entries: Vec<GroupDirectoryCacheKey> = self
            .entries
            .iter()
            .filter(|(k, _)| k.tenant == tenant)
            .map(|(k, _)| k.clone())
            .collect();
        let mut evicted = 0u64;
        for key in doomed_entries {
            if let Some(removed) = self.entries.pop(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.charged_bytes);
                self.evictions = self.evictions.saturating_add(1);
                evicted = evicted.saturating_add(1);
            }
            self.bump_key_epoch(key);
        }
        let doomed_epochs: Vec<GroupDirectoryCacheKey> = self
            .epochs
            .iter()
            .filter(|(k, _)| k.tenant == tenant)
            .map(|(k, _)| k.clone())
            .collect();
        for key in doomed_epochs {
            self.bump_key_epoch(key);
        }
        // Advance the global floor epoch so in-flight fills for tenant keys that
        // were not yet inserted or tracked in `epochs` are also rejected.
        let floor = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        self.floor_epoch = self.floor_epoch.max(floor);
        evicted
    }

    /// Clears all resident entries and advances the global floor epoch.
    pub fn invalidate_all(&mut self) -> u64 {
        let evicted = self.entries.len() as u64;
        self.entries.clear();
        self.used_bytes = 0;
        self.evictions = self.evictions.saturating_add(evicted);
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        self.floor_epoch = epoch;
        self.epochs.clear();
        epoch
    }

    /// Looks up `key`, promoting it to MRU when its stored epoch matches `expected_epoch`.
    pub fn get(
        &mut self,
        key: &GroupDirectoryCacheKey,
        expected_epoch: u64,
    ) -> Option<Arc<GroupDirectory>> {
        let entry = self.entries.get(key)?;
        if entry.eviction_epoch == expected_epoch {
            Some(Arc::clone(&entry.directory))
        } else {
            None
        }
    }

    /// Looks up `key` at its current epoch, promoting it to MRU.
    pub fn get_current(
        &mut self,
        key: &GroupDirectoryCacheKey,
    ) -> Option<(Arc<GroupDirectory>, u64)> {
        let current = self.current_epoch(key);
        let dir = self.get(key, current)?;
        Some((dir, current))
    }

    /// Reads `key` at its current epoch without mutating LRU order.
    pub fn peek_current(&self, key: &GroupDirectoryCacheKey) -> Option<(Arc<GroupDirectory>, u64)> {
        let current = self.current_epoch(key);
        let entry = self.entries.peek(key)?;
        (entry.eviction_epoch == current).then(|| (Arc::clone(&entry.directory), current))
    }

    /// Inserts `directory` for `key` iff `expected_epoch` still matches the
    /// key's current eviction epoch and the entry fits within `max_bytes`.
    /// Evicts LRU entries (and advances their eviction epochs) to stay within budget.
    pub fn insert(
        &mut self,
        key: GroupDirectoryCacheKey,
        directory: Arc<GroupDirectory>,
        expected_epoch: u64,
    ) -> bool {
        if !directory.validated {
            return false;
        }
        if self.current_epoch(&key) != expected_epoch {
            self.rejected_stale_inserts = self.rejected_stale_inserts.saturating_add(1);
            return false;
        }
        let charged_bytes = directory
            .heap_bytes()
            .saturating_add(cache_key_overhead_bytes(&key));
        if charged_bytes > self.max_bytes {
            if let Some(removed) = self.entries.pop(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.charged_bytes);
                self.evictions = self.evictions.saturating_add(1);
                self.bump_key_epoch(key);
            } else {
                self.evictions = self.evictions.saturating_add(1);
            }
            return false;
        }

        if let Some(existing) = self.entries.pop(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(existing.charged_bytes);
        }

        while self.used_bytes.saturating_add(charged_bytes) > self.max_bytes {
            let Some((evicted_key, evicted)) = self.entries.pop_lru() else {
                break;
            };
            self.used_bytes = self.used_bytes.saturating_sub(evicted.charged_bytes);
            self.evictions = self.evictions.saturating_add(1);
            self.bump_key_epoch(evicted_key);
        }

        self.entries.put(
            key,
            CachedGroupDirectory {
                directory,
                eviction_epoch: expected_epoch,
                charged_bytes,
            },
        );
        self.used_bytes = self.used_bytes.saturating_add(charged_bytes);
        true
    }
}

/// Checks strong cut coverage for a single member shard against its summary fence.
pub fn check_member_cut(
    cut: Option<MemberCutState>,
    expected_generation: u64,
    covered_wal_position: u64,
) -> bool {
    let Some(cut) = cut else {
        return false;
    };
    cut.generation == expected_generation
        && cut.cursor <= covered_wal_position
        && !cut.has_newer_wal
}

fn all_eligible_result(
    binding_shard_count: usize,
    group_count: usize,
    reason: GroupFallbackReason,
) -> GroupEligibilityResult {
    let mut eligible_bits = ShardBitSet::new(binding_shard_count);
    for shard in 0..binding_shard_count {
        eligible_bits.insert(shard);
    }
    GroupEligibilityResult {
        eligible_bits,
        verdicts: vec![GroupEligibilityVerdict::Eligible(reason); group_count],
        excluded_groups: 0,
        excluded_shards: 0,
    }
}

fn evaluate_group_eligibility_inner<F>(
    dir: &GroupDirectory,
    binding: &GroupDirectoryBinding,
    filter: &Filter,
    mut fresh_check: F,
    ttl_expired: bool,
) -> GroupEligibilityResult
where
    F: FnMut(u16, u64, u64) -> bool,
{
    if !dir.matches_binding(binding) {
        return all_eligible_result(
            binding.shard_count,
            dir.manifest.groups.len(),
            GroupFallbackReason::BindingMismatch,
        );
    }

    if !dir.validated && validate_group_directory_manifest(&dir.manifest).is_err() {
        return all_eligible_result(
            binding.shard_count,
            dir.manifest.groups.len(),
            GroupFallbackReason::CorruptOrInvalid,
        );
    }

    let compiled = CompiledPageFilter::compile(filter);
    let mut eligible_bits = ShardBitSet::new(binding.shard_count);
    let mut verdicts = Vec::with_capacity(dir.manifest.groups.len());
    let mut excluded_groups = 0usize;
    let mut excluded_shards = 0usize;

    for group in &dir.manifest.groups {
        let verdict = if !dir.validated
            && !group.is_structurally_valid(dir.manifest.shard_count, dir.manifest.group_size)
        {
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::CorruptOrInvalid)
        } else if group.has_delta_overlay {
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::HasDeltaOverlay)
        } else if !group.complete {
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::IncompleteGroup)
        } else if dir.validated {
            if ttl_expired {
                GroupEligibilityVerdict::Eligible(GroupFallbackReason::TtlExpired)
            } else {
                let all_fresh = group.shards.iter().enumerate().all(|(pos, &shard)| {
                    fresh_check(
                        shard,
                        group.shard_generations[pos],
                        group.covered_wal_positions[pos],
                    )
                });
                if !all_fresh {
                    GroupEligibilityVerdict::Eligible(GroupFallbackReason::StaleOrUnverifiedMember)
                } else if !group.may_match_validated(&compiled, filter) {
                    GroupEligibilityVerdict::ProvenEmpty
                } else {
                    GroupEligibilityVerdict::Eligible(GroupFallbackReason::FilterMayMatch)
                }
            }
        } else {
            match (&group.aggregate_page_filter, &group.merged_hints) {
                (None, _) => GroupEligibilityVerdict::Eligible(GroupFallbackReason::MissingSummary),
                (Some(_), Some(hints)) if !hints.is_valid() => {
                    GroupEligibilityVerdict::Eligible(GroupFallbackReason::CorruptOrInvalid)
                }
                (Some(_), Some(hints)) if hints.fields_truncated => {
                    GroupEligibilityVerdict::Eligible(GroupFallbackReason::IncompleteGroup)
                }
                (Some(_), None | Some(_)) if ttl_expired => {
                    GroupEligibilityVerdict::Eligible(GroupFallbackReason::TtlExpired)
                }
                (Some(_), None | Some(_)) => {
                    let all_fresh = group.shards.iter().enumerate().all(|(pos, &shard)| {
                        fresh_check(
                            shard,
                            group.shard_generations[pos],
                            group.covered_wal_positions[pos],
                        )
                    });
                    if !all_fresh {
                        GroupEligibilityVerdict::Eligible(
                            GroupFallbackReason::StaleOrUnverifiedMember,
                        )
                    } else if !group.may_match(&compiled, filter) {
                        GroupEligibilityVerdict::ProvenEmpty
                    } else {
                        GroupEligibilityVerdict::Eligible(GroupFallbackReason::FilterMayMatch)
                    }
                }
            }
        };

        if verdict == GroupEligibilityVerdict::ProvenEmpty {
            excluded_groups = excluded_groups.saturating_add(1);
            excluded_shards = excluded_shards.saturating_add(group.shards.len());
        } else {
            for &shard in &group.shards {
                eligible_bits.insert(usize::from(shard));
            }
        }
        verdicts.push(verdict);
    }

    GroupEligibilityResult {
        eligible_bits,
        verdicts,
        excluded_groups,
        excluded_shards,
    }
}

/// Fail-closed read-path evaluator.
///
/// `fresh_check(shard, expected_generation, covered_wal_position)` must return
/// `true` only when the member shard is verified fresh/covered (no newer WAL
/// past `covered_wal_position` at the same generation, or within eventual TTL).
pub fn evaluate_group_eligibility<F>(
    dir: &GroupDirectory,
    binding: &GroupDirectoryBinding,
    filter: &Filter,
    fresh_check: F,
) -> GroupEligibilityResult
where
    F: FnMut(u16, u64, u64) -> bool,
{
    evaluate_group_eligibility_inner(dir, binding, filter, fresh_check, false)
}

/// Evaluates group eligibility in `O(groups)` using precomputed per-group
/// freshness certificates, performing zero per-member callbacks on verified
/// fresh groups.
pub fn evaluate_group_eligibility_with_certs(
    view: &VerifiedGroupDirectoryView,
    filter: &Filter,
    max_age: std::time::Duration,
    now: std::time::Instant,
) -> GroupEligibilityResult {
    let dir = view.directory.as_ref();
    if !dir.matches_binding(&view.binding) {
        return all_eligible_result(
            view.binding.shard_count,
            dir.manifest.groups.len(),
            GroupFallbackReason::BindingMismatch,
        );
    }
    if !dir.validated && validate_group_directory_manifest(&dir.manifest).is_err() {
        return all_eligible_result(
            view.binding.shard_count,
            dir.manifest.groups.len(),
            GroupFallbackReason::CorruptOrInvalid,
        );
    }
    if view.group_certs.len() != dir.manifest.groups.len() {
        return all_eligible_result(
            view.binding.shard_count,
            dir.manifest.groups.len(),
            GroupFallbackReason::StaleOrUnverifiedMember,
        );
    }

    let compiled = CompiledPageFilter::compile(filter);
    let mut eligible_bits = ShardBitSet::new(view.binding.shard_count);
    let mut verdicts = Vec::with_capacity(dir.manifest.groups.len());
    let mut excluded_groups = 0usize;
    let mut excluded_shards = 0usize;

    for (group, cert) in dir.manifest.groups.iter().zip(view.group_certs.iter()) {
        let verdict = if !dir.validated
            && !group.is_structurally_valid(dir.manifest.shard_count, dir.manifest.group_size)
        {
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::CorruptOrInvalid)
        } else if group.has_delta_overlay {
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::HasDeltaOverlay)
        } else if !group.complete {
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::IncompleteGroup)
        } else if !cert.verified {
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::StaleOrUnverifiedMember)
        } else if let Some(oldest) = cert.oldest_fetched_at {
            if now.saturating_duration_since(oldest) > max_age {
                GroupEligibilityVerdict::Eligible(GroupFallbackReason::TtlExpired)
            } else if dir.validated {
                if !group.may_match_validated(&compiled, filter) {
                    GroupEligibilityVerdict::ProvenEmpty
                } else {
                    GroupEligibilityVerdict::Eligible(GroupFallbackReason::FilterMayMatch)
                }
            } else {
                match (&group.aggregate_page_filter, &group.merged_hints) {
                    (None, _) => {
                        GroupEligibilityVerdict::Eligible(GroupFallbackReason::MissingSummary)
                    }
                    (Some(_), Some(hints)) if !hints.is_valid() => {
                        GroupEligibilityVerdict::Eligible(GroupFallbackReason::CorruptOrInvalid)
                    }
                    (Some(_), Some(hints)) if hints.fields_truncated => {
                        GroupEligibilityVerdict::Eligible(GroupFallbackReason::IncompleteGroup)
                    }
                    (Some(_), None | Some(_)) if !group.may_match(&compiled, filter) => {
                        GroupEligibilityVerdict::ProvenEmpty
                    }
                    (Some(_), None | Some(_)) => {
                        GroupEligibilityVerdict::Eligible(GroupFallbackReason::FilterMayMatch)
                    }
                }
            }
        } else {
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::StaleOrUnverifiedMember)
        };

        if verdict == GroupEligibilityVerdict::ProvenEmpty {
            excluded_groups = excluded_groups.saturating_add(1);
            excluded_shards = excluded_shards.saturating_add(group.shards.len());
        } else {
            for &shard in &group.shards {
                eligible_bits.insert(usize::from(shard));
            }
        }
        verdicts.push(verdict);
    }

    GroupEligibilityResult {
        eligible_bits,
        verdicts,
        excluded_groups,
        excluded_shards,
    }
}

/// Convenience wrapper applying [`GroupFreshnessMode`] with optional per-member
/// authoritative cut evidence, distinguishing [`GroupFallbackReason::TtlExpired`]
/// from [`GroupFallbackReason::StaleOrUnverifiedMember`].
pub fn evaluate_group_eligibility_with_mode<F>(
    dir: &GroupDirectory,
    binding: &GroupDirectoryBinding,
    filter: &Filter,
    mode: GroupFreshnessMode,
    mut member_cut: F,
) -> GroupEligibilityResult
where
    F: FnMut(u16) -> Option<MemberCutState>,
{
    let ttl_expired = match mode {
        GroupFreshnessMode::Strong => false,
        GroupFreshnessMode::Eventual {
            max_staleness_ms,
            now_ms,
            verified_at_ms,
        } => now_ms
            .checked_sub(verified_at_ms)
            .is_none_or(|elapsed| elapsed > max_staleness_ms),
    };
    evaluate_group_eligibility_inner(
        dir,
        binding,
        filter,
        |shard, expected_gen, covered_wal| match mode {
            GroupFreshnessMode::Strong => {
                check_member_cut(member_cut(shard), expected_gen, covered_wal)
            }
            GroupFreshnessMode::Eventual { .. } => match member_cut(shard) {
                Some(cut) => check_member_cut(Some(cut), expected_gen, covered_wal),
                None => true,
            },
        },
        ttl_expired,
    )
}

/// Loaded persisted group directory together with its head pointer and ETag
/// for optional CAS successor fencing.
#[derive(Clone, Debug)]
pub struct LoadedGroupDirectory {
    pub head: GroupDirectoryHead,
    pub head_etag: Option<String>,
    pub directory: Arc<GroupDirectory>,
}

fn decode_group_directory_head(bytes: &[u8]) -> Result<GroupDirectoryHead> {
    if bytes.is_empty() || bytes.len() > MAX_BATCH_BYTES {
        return Err(corrupt("group directory head payload size invalid"));
    }
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let head = GroupDirectoryHead::deserialize(&mut de)
        .map_err(|_| corrupt("invalid group directory head JSON encoding"))?;
    de.end()
        .map_err(|_| corrupt("trailing bytes in group directory head JSON"))?;
    Ok(head)
}

fn validate_group_directory_head(
    head: &GroupDirectoryHead,
    tenant: &str,
    logical_index: &str,
    head_etag: Option<&str>,
    require_etag: bool,
) -> Result<()> {
    if head.format_version != GROUP_DIRECTORY_FORMAT_VERSION {
        return Err(corrupt("unsupported group directory head format_version"));
    }
    let directory_uuid = uuid::Uuid::parse_str(&head.directory_uuid)
        .ok()
        .filter(|parsed| parsed.to_string() == head.directory_uuid)
        .ok_or_else(|| corrupt("group directory head UUID invalid"))?;
    let expected_manifest_key =
        s3v_format::layout::group_directory_manifest_key(tenant, logical_index, directory_uuid)
            .map_err(Error::from)?;
    if head.manifest.key != expected_manifest_key {
        return Err(corrupt("group directory head manifest key mismatch"));
    }
    if require_etag && head_etag.is_none_or(str::is_empty) {
        return Err(corrupt(
            "group directory head missing ETag for successor CAS",
        ));
    }
    Ok(())
}

/// Loads and validates an optional persisted [`GroupDirectory`] under
/// `v1/tenants/{tenant}/group-directories/{logical_index}/`.
///
/// Returns `Ok(None)` when no head pointer has been published yet.
pub async fn load_group_directory(
    blobs: &dyn BlobStore,
    tenant: &str,
    logical_index: &str,
) -> Result<Option<LoadedGroupDirectory>> {
    let head_key =
        s3v_format::layout::group_directory_head_key(tenant, logical_index).map_err(Error::from)?;
    let Some((head_bytes, head_etag)) = blobs.read_cas_bytes(&head_key).await? else {
        return Ok(None);
    };
    let head = decode_group_directory_head(&head_bytes)?;
    validate_group_directory_head(&head, tenant, logical_index, head_etag.as_deref(), false)?;
    let manifest_bytes = blobs.get(&head.manifest).await?;
    let manifest = decode_group_directory_manifest(&manifest_bytes)?;
    if manifest.tenant != tenant || manifest.logical_index != logical_index {
        return Err(corrupt("group directory manifest scope mismatch"));
    }
    if manifest.shard_count != head.shard_count || manifest.groups.len() != head.group_count {
        return Err(corrupt("group directory head counts do not match manifest"));
    }
    Ok(Some(LoadedGroupDirectory {
        head,
        head_etag,
        directory: Arc::new(GroupDirectory::new(manifest)?),
    }))
}

/// Opt-in persisted publisher storing an immutable encoded manifest and
/// atomically swapping `head` under predecessor-UUID + ETag CAS fencing.
///
/// Pass `expected_predecessor_uuid = None` only when creating the initial head.
pub async fn publish_group_directory(
    blobs: &dyn BlobStore,
    directory: &GroupDirectory,
    expected_predecessor_uuid: Option<&str>,
    updated_at_ms: u64,
) -> Result<GroupDirectoryHead> {
    let manifest = directory.manifest();
    validate_group_directory_manifest(manifest)?;
    let head_key =
        s3v_format::layout::group_directory_head_key(&manifest.tenant, &manifest.logical_index)
            .map_err(Error::from)?;
    let prior = blobs.read_cas_bytes(&head_key).await?;
    let prior_etag = match (expected_predecessor_uuid, prior) {
        (None, None) => None,
        (None, Some(_)) => return Err(Error::Fenced),
        (Some(_), None) => return Err(Error::Fenced),
        (Some(expected), Some((head_bytes, etag))) => {
            let current = decode_group_directory_head(&head_bytes)?;
            validate_group_directory_head(
                &current,
                &manifest.tenant,
                &manifest.logical_index,
                etag.as_deref(),
                true,
            )?;
            if current.directory_uuid != expected {
                return Err(Error::Fenced);
            }
            etag
        }
    };

    let directory_uuid = uuid::Uuid::new_v4();
    let manifest_key = s3v_format::layout::group_directory_manifest_key(
        &manifest.tenant,
        &manifest.logical_index,
        directory_uuid,
    )
    .map_err(Error::from)?;
    let encoded_manifest = encode_group_directory_manifest(manifest)?;
    let manifest_ref = blobs.put(&manifest_key, encoded_manifest).await?;
    let head = directory.head(directory_uuid.to_string(), manifest_ref, updated_at_ms);
    let head_bytes = Bytes::from(serde_json::to_vec(&head)?);
    blobs
        .cas_put_bytes(&head_key, head_bytes, prior_etag.as_deref())
        .await?;
    Ok(head)
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_format::{ShardRouting, VirtualPartitionMap};
    use s3v_proto::{Document, IndexId, VersionedDocument};
    use serde_json::{Number, Value, json};

    fn make_doc(id: &str, metadata: BTreeMap<String, Value>) -> VersionedDocument {
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: id.to_string(),
                vector: vec![0.0; 2],
                text: None,
                metadata,
            },
        }
    }

    fn member_from_docs(
        shard: u16,
        generation: u64,
        covered_wal_position: u64,
        docs: &[VersionedDocument],
    ) -> MemberShardSummaryInput {
        let pf = PageFilter::from_records(docs.iter());
        let mut hints = ClusterFilterHints::default();
        for doc in docs {
            hints.observe_metadata(&doc.document.metadata);
        }
        MemberShardSummaryInput {
            shard,
            generation,
            covered_wal_position,
            has_delta_overlay: false,
            page_filter: Some(pf),
            filter_hints: Some(hints),
        }
    }

    fn exhaustive_eligible_shards(
        shard_docs: &[Vec<VersionedDocument>],
        filter: &Filter,
    ) -> ShardBitSet {
        let mut bits = ShardBitSet::new(shard_docs.len());
        for (shard, docs) in shard_docs.iter().enumerate() {
            let matches = docs
                .iter()
                .any(|doc| s3v_filter::matches(filter, &doc.document.metadata));
            if matches {
                bits.insert(shard);
            }
        }
        bits
    }

    fn make_binding(shard_count: usize) -> GroupDirectoryBinding {
        GroupDirectoryBinding::new(
            "tenant-a",
            "idx-a",
            shard_count,
            Some(3),
            Some("digest-v3".to_string()),
        )
    }

    fn sample_docs_for_shard(shard: usize) -> Vec<VersionedDocument> {
        let cluster = (shard / 64) % 8;
        let tenant_tag = if shard.is_multiple_of(13) {
            "hot"
        } else {
            "cold"
        };
        let mut m1 = BTreeMap::new();
        m1.insert("cluster".into(), json!(cluster));
        m1.insert("score".into(), json!((cluster as i64) * 10 + 1));
        m1.insert("tag".into(), json!(tenant_tag));
        let mut m2 = BTreeMap::new();
        m2.insert("cluster".into(), json!(cluster));
        m2.insert("score".into(), json!((cluster as i64) * 10 + 5));
        m2.insert("tag".into(), json!("shared"));
        vec![
            make_doc(&format!("d-{shard}-0"), m1),
            make_doc(&format!("d-{shard}-1"), m2),
        ]
    }

    fn build_fixture(
        shard_count: usize,
        group_size: usize,
    ) -> (
        GroupDirectoryBinding,
        Vec<Vec<VersionedDocument>>,
        Vec<MemberShardSummaryInput>,
        Arc<GroupDirectory>,
    ) {
        let binding = make_binding(shard_count);
        let shard_docs: Vec<Vec<VersionedDocument>> =
            (0..shard_count).map(sample_docs_for_shard).collect();
        let members: Vec<MemberShardSummaryInput> = shard_docs
            .iter()
            .enumerate()
            .map(|(s, docs)| member_from_docs(s as u16, 10, 500 + s as u64, docs))
            .collect();
        let dir = build_group_directory(binding.clone(), group_size, &members, 1_000).unwrap();
        (binding, shard_docs, members, dir)
    }

    // Acceptance Case 1: Zero false exclusions vs exhaustive per-shard eligibility
    // at 512 / 1,024 / 2,048 / 4,096 shards.
    #[test]
    fn zero_false_exclusions_against_exhaustive_eligibility_at_scale() {
        let filters: Vec<(&str, Filter)> = vec![
            (
                "eq-cluster-2",
                Filter::Eq {
                    field: "cluster".into(),
                    value: json!(2),
                },
            ),
            (
                "eq-absent-cluster-99",
                Filter::Eq {
                    field: "cluster".into(),
                    value: json!(99),
                },
            ),
            (
                "numeric-range-score-gte-60",
                Filter::Gte {
                    field: "score".into(),
                    value: Number::from(60),
                },
            ),
            (
                "numeric-range-score-lt-20",
                Filter::Lt {
                    field: "score".into(),
                    value: Number::from(20),
                },
            ),
            (
                "and-tag-hot-cluster-3",
                Filter::And {
                    filters: vec![
                        Filter::Eq {
                            field: "tag".into(),
                            value: json!("hot"),
                        },
                        Filter::Eq {
                            field: "cluster".into(),
                            value: json!(3),
                        },
                    ],
                },
            ),
            (
                "or-cluster-0-or-7",
                Filter::Or {
                    filters: vec![
                        Filter::Eq {
                            field: "cluster".into(),
                            value: json!(0),
                        },
                        Filter::Eq {
                            field: "cluster".into(),
                            value: json!(7),
                        },
                    ],
                },
            ),
            (
                "in-empty",
                Filter::In {
                    field: "cluster".into(),
                    values: vec![],
                },
            ),
            (
                "exists-missing-field",
                Filter::Exists {
                    field: "nonexistent".into(),
                    exists: true,
                },
            ),
        ];

        for shard_count in [512usize, 1_024, 2_048, 4_096] {
            let (binding, shard_docs, members, dir) =
                build_fixture(shard_count, DEFAULT_GROUP_DIRECTORY_GROUP_SIZE);
            assert_eq!(dir.groups().len(), shard_count.div_ceil(64));

            // Round-trip codec at every scale before evaluating.
            let encoded = encode_group_directory_manifest(dir.manifest()).unwrap();
            let decoded = GroupDirectory::from_manifest_bytes(&encoded).unwrap();
            assert_eq!(decoded.manifest(), dir.manifest());

            for (name, filter) in &filters {
                let exhaustive = exhaustive_eligible_shards(&shard_docs, filter);
                let result = evaluate_group_eligibility(
                    &decoded,
                    &binding,
                    filter,
                    |shard, expected_gen, covered_wal| {
                        let m = &members[usize::from(shard)];
                        check_member_cut(
                            Some(MemberCutState {
                                generation: m.generation,
                                cursor: m.covered_wal_position,
                                has_newer_wal: false,
                            }),
                            expected_gen,
                            covered_wal,
                        )
                    },
                );
                assert_eq!(
                    result.eligible_bits.count_ones() + result.excluded_shards,
                    shard_count,
                    "scale={shard_count} filter={name}: partition conservation violated"
                );
                for shard in exhaustive.iter_ones() {
                    assert!(
                        result.eligible_bits.contains(shard),
                        "scale={shard_count} filter={name}: FALSE EXCLUSION of shard {shard}"
                    );
                }
                if *name == "eq-absent-cluster-99" || *name == "in-empty" {
                    assert_eq!(
                        result.excluded_shards, shard_count,
                        "scale={shard_count} filter={name}: expected full pruning"
                    );
                }
                if *name == "eq-cluster-2" {
                    assert!(
                        result.excluded_shards > 0,
                        "scale={shard_count} filter={name}: expected non-trivial group pruning"
                    );
                }
            }
        }
    }

    // Acceptance Case 2: Late WAL insert past covered_wal_positions (same generation)
    // keeps the affected group eligible while leaving other groups prunable.
    #[test]
    fn late_wal_insert_past_covered_position_prevents_exclusion() {
        let (binding, _shard_docs, members, dir) = build_fixture(256, 64);
        let filter = Filter::Eq {
            field: "cluster".into(),
            value: json!(99),
        };
        let cases = [
            (
                "cursor-past-covered-same-gen",
                70u16,
                MemberCutState {
                    generation: 10,
                    cursor: members[70].covered_wal_position + 1,
                    has_newer_wal: false,
                },
            ),
            (
                "has-newer-wal-flag-same-gen",
                71u16,
                MemberCutState {
                    generation: 10,
                    cursor: members[71].covered_wal_position,
                    has_newer_wal: true,
                },
            ),
            (
                "generation-mismatch",
                72u16,
                MemberCutState {
                    generation: 11,
                    cursor: members[72].covered_wal_position,
                    has_newer_wal: false,
                },
            ),
        ];

        for (case_name, dirty_shard, dirty_cut) in cases {
            let result = evaluate_group_eligibility_with_mode(
                &dir,
                &binding,
                &filter,
                GroupFreshnessMode::Strong,
                |shard| {
                    if shard == dirty_shard {
                        Some(dirty_cut)
                    } else {
                        let m = &members[usize::from(shard)];
                        Some(MemberCutState {
                            generation: m.generation,
                            cursor: m.covered_wal_position,
                            has_newer_wal: false,
                        })
                    }
                },
            );
            assert_eq!(
                result.verdicts[1],
                GroupEligibilityVerdict::Eligible(GroupFallbackReason::StaleOrUnverifiedMember),
                "case={case_name}: group 1 must stay eligible"
            );
            assert_eq!(
                result.verdicts[0],
                GroupEligibilityVerdict::ProvenEmpty,
                "case={case_name}: clean group 0 remains prunable"
            );
            assert!(
                result.eligible_bits.contains(usize::from(dirty_shard)),
                "case={case_name}: dirty shard must remain eligible"
            );
            assert_eq!(result.excluded_groups, 3, "case={case_name}");
        }
    }

    // Acceptance Case 3: Deletes/overwrites/has_delta_overlay = true disables exclusion
    // for the affected group only.
    #[test]
    fn delta_overlay_disables_exclusion_for_affected_group_only() {
        let (binding, _shard_docs, mut members, _) = build_fixture(256, 64);
        members[130].has_delta_overlay = true;
        let dir = build_group_directory(binding.clone(), 64, &members, 2_000).unwrap();

        assert!(dir.groups()[2].has_delta_overlay);
        assert!(!dir.groups()[2].complete);
        assert!(dir.groups()[2].aggregate_page_filter.is_none());
        assert!(dir.groups()[2].merged_hints.is_none());

        let filter = Filter::Eq {
            field: "cluster".into(),
            value: json!(99),
        };
        let result = evaluate_group_eligibility(&dir, &binding, &filter, |_, _, _| true);
        assert_eq!(
            result.verdicts,
            vec![
                GroupEligibilityVerdict::ProvenEmpty,
                GroupEligibilityVerdict::ProvenEmpty,
                GroupEligibilityVerdict::Eligible(GroupFallbackReason::HasDeltaOverlay),
                GroupEligibilityVerdict::ProvenEmpty,
            ]
        );
        assert_eq!(result.excluded_groups, 3);
        assert_eq!(result.excluded_shards, 192);
        assert_eq!(result.eligible_bits.count_ones(), 64);
        assert!(result.eligible_bits.contains(130));
    }

    // Acceptance Case 4: Eventual TTL expiry prevents stale skips past max_staleness_ms
    // and fails closed on backward clock jumps.
    #[test]
    fn eventual_ttl_expiry_and_clock_rollback_fail_closed() {
        let (binding, _shard_docs, _members, dir) = build_fixture(128, 64);
        let filter = Filter::Eq {
            field: "cluster".into(),
            value: json!(99),
        };
        let cases = [
            (
                "within-ttl",
                GroupFreshnessMode::Eventual {
                    max_staleness_ms: 5_000,
                    now_ms: 14_999,
                    verified_at_ms: 10_000,
                },
                GroupEligibilityVerdict::ProvenEmpty,
                128usize,
            ),
            (
                "at-ttl-boundary",
                GroupFreshnessMode::Eventual {
                    max_staleness_ms: 5_000,
                    now_ms: 15_000,
                    verified_at_ms: 10_000,
                },
                GroupEligibilityVerdict::ProvenEmpty,
                128usize,
            ),
            (
                "past-ttl-boundary",
                GroupFreshnessMode::Eventual {
                    max_staleness_ms: 5_000,
                    now_ms: 15_001,
                    verified_at_ms: 10_000,
                },
                GroupEligibilityVerdict::Eligible(GroupFallbackReason::TtlExpired),
                0usize,
            ),
            (
                "backward-clock-jump",
                GroupFreshnessMode::Eventual {
                    max_staleness_ms: 5_000,
                    now_ms: 9_999,
                    verified_at_ms: 10_000,
                },
                GroupEligibilityVerdict::Eligible(GroupFallbackReason::TtlExpired),
                0usize,
            ),
        ];

        for (case_name, mode, expected_verdict, expected_excluded) in cases {
            let result =
                evaluate_group_eligibility_with_mode(&dir, &binding, &filter, mode, |_| None);
            assert_eq!(result.verdicts[0], expected_verdict, "case={case_name}");
            assert_eq!(result.verdicts[1], expected_verdict, "case={case_name}");
            assert_eq!(
                result.excluded_shards, expected_excluded,
                "case={case_name}"
            );
        }
    }

    // Acceptance Case 5: Split/rebalance cutover rejects entire directory fail-closed.
    #[test]
    fn partition_map_binding_mismatch_rejects_entire_directory() {
        let map_v1 = VirtualPartitionMap::uniform(64, 256, ShardRouting::KeyHash).unwrap();
        let mut owners_v2 = map_v1.owners().to_vec();
        owners_v2.swap(0, 1);
        let map_v2_same_ver_diff_digest =
            VirtualPartitionMap::from_parts(1, 64, 64, ShardRouting::KeyHash, owners_v2).unwrap();
        let map_v2_diff_ver = VirtualPartitionMap::from_parts(
            2,
            64,
            64,
            ShardRouting::KeyHash,
            map_v1.owners().to_vec(),
        )
        .unwrap();
        let map_split_128 = VirtualPartitionMap::uniform(128, 256, ShardRouting::KeyHash).unwrap();

        let binding_v1 = GroupDirectoryBinding::from_partition_map("tenant-a", "idx-a", &map_v1);
        let members: Vec<MemberShardSummaryInput> = (0..64)
            .map(|s| member_from_docs(s as u16, 1, 10, &sample_docs_for_shard(s)))
            .collect();
        let dir = build_group_directory(binding_v1.clone(), 16, &members, 100).unwrap();
        let filter = Filter::Eq {
            field: "cluster".into(),
            value: json!(99),
        };

        let mismatch_cases = [
            (
                "version-mismatch",
                GroupDirectoryBinding::from_partition_map("tenant-a", "idx-a", &map_v2_diff_ver),
                64usize,
            ),
            (
                "digest-mismatch-same-version",
                GroupDirectoryBinding::from_partition_map(
                    "tenant-a",
                    "idx-a",
                    &map_v2_same_ver_diff_digest,
                ),
                64usize,
            ),
            (
                "shard-count-split",
                GroupDirectoryBinding::from_partition_map("tenant-a", "idx-a", &map_split_128),
                128usize,
            ),
            (
                "tenant-mismatch",
                GroupDirectoryBinding::from_partition_map("tenant-b", "idx-a", &map_v1),
                64usize,
            ),
            (
                "index-mismatch",
                GroupDirectoryBinding::from_partition_map("tenant-a", "idx-b", &map_v1),
                64usize,
            ),
        ];

        for (case_name, active_binding, expected_eligible) in mismatch_cases {
            let result = evaluate_group_eligibility(&dir, &active_binding, &filter, |_, _, _| true);
            assert_eq!(result.excluded_groups, 0, "case={case_name}");
            assert_eq!(result.excluded_shards, 0, "case={case_name}");
            assert_eq!(
                result.eligible_bits.count_ones(),
                expected_eligible,
                "case={case_name}"
            );
            assert!(
                result.verdicts.iter().all(|v| *v
                    == GroupEligibilityVerdict::Eligible(GroupFallbackReason::BindingMismatch)),
                "case={case_name}"
            );
        }
    }

    // Acceptance Case 6: Missing/truncated/overflowed/corrupt hints and malformed
    // manifest codec fail closed with zero panics.
    #[test]
    fn bloom_only_and_degraded_hints_zero_false_exclusions_both_evaluators() {
        let shard_count = 512usize;
        let group_size = 64usize;
        let (binding, shard_docs, mut members, _) = build_fixture(shard_count, group_size);

        // Group 0: missing hints on one member
        members[5].filter_hints = None;
        // Group 1: truncated hints on one member
        members[group_size + 1]
            .filter_hints
            .as_mut()
            .unwrap()
            .fields_truncated = true;
        // Group 2: overflowed row_count across members
        members[group_size * 2]
            .filter_hints
            .as_mut()
            .unwrap()
            .row_count = u64::MAX - 1;
        // Group 3: > MAX_FILTER_HINT_FIELDS across merged members
        let mut h0 = ClusterFilterHints {
            row_count: 1,
            ..Default::default()
        };
        let mut h1 = ClusterFilterHints {
            row_count: 1,
            ..Default::default()
        };
        for i in 0..MAX_FILTER_HINT_FIELDS {
            h0.fields.insert(
                format!("f{i}"),
                ClusterFieldHint {
                    present_count: 1,
                    ..Default::default()
                },
            );
        }
        h1.fields.insert(
            "overflow_field".into(),
            ClusterFieldHint {
                present_count: 1,
                ..Default::default()
            },
        );
        members[group_size * 3].filter_hints = Some(h0);
        members[group_size * 3 + 1].filter_hints = Some(h1);

        let dir = build_group_directory(binding.clone(), group_size, &members, 1).unwrap();
        let encoded = encode_group_directory_manifest(dir.manifest()).unwrap();
        let decoded = GroupDirectory::from_manifest_bytes(&encoded).unwrap();
        assert_eq!(decoded.manifest(), dir.manifest());
        for g in 0..4 {
            assert!(decoded.groups()[g].complete, "group={g} must be complete");
            assert!(
                decoded.groups()[g].aggregate_page_filter.is_some(),
                "group={g} must retain aggregate_page_filter"
            );
            assert!(
                decoded.groups()[g].merged_hints.is_none(),
                "group={g} must discard degraded hints"
            );
        }
        for g in 4..8 {
            assert!(decoded.groups()[g].complete && decoded.groups()[g].merged_hints.is_some());
        }

        let now = std::time::Instant::now();
        let certs: Arc<[GroupFreshnessCert]> = Arc::from(
            vec![
                GroupFreshnessCert {
                    verified: true,
                    oldest_fetched_at: Some(now),
                };
                decoded.groups().len()
            ]
            .into_boxed_slice(),
        );
        let dir_arc = Arc::new(decoded.clone());
        let upgrade_summary = GroupDirectoryUpgradeSummary::from_view(&dir_arc, &certs);
        let view = VerifiedGroupDirectoryView {
            binding: binding.clone(),
            publish_seq: 1,
            content_epoch: 1,
            eviction_epoch: 0,
            directory: dir_arc,
            group_certs: certs,
            oldest_verified_at: Some(now),
            upgrade_summary,
        };

        let filters: Vec<(&str, Filter)> = vec![
            (
                "eq-match",
                Filter::Eq {
                    field: "cluster".into(),
                    value: json!(2),
                },
            ),
            (
                "eq-absent",
                Filter::Eq {
                    field: "cluster".into(),
                    value: json!(99),
                },
            ),
            (
                "in-mixed",
                Filter::In {
                    field: "cluster".into(),
                    values: vec![json!(2), json!(99)],
                },
            ),
            (
                "in-absent",
                Filter::In {
                    field: "cluster".into(),
                    values: vec![json!(98), json!(99)],
                },
            ),
            (
                "and-match",
                Filter::And {
                    filters: vec![
                        Filter::Eq {
                            field: "tag".into(),
                            value: json!("hot"),
                        },
                        Filter::Eq {
                            field: "cluster".into(),
                            value: json!(3),
                        },
                    ],
                },
            ),
            (
                "or-match",
                Filter::Or {
                    filters: vec![
                        Filter::Eq {
                            field: "cluster".into(),
                            value: json!(0),
                        },
                        Filter::Eq {
                            field: "cluster".into(),
                            value: json!(99),
                        },
                    ],
                },
            ),
            (
                "exists-missing-field",
                Filter::Exists {
                    field: "nonexistent".into(),
                    exists: true,
                },
            ),
            (
                "range-gt-match",
                Filter::Gt {
                    field: "score".into(),
                    value: Number::from(10),
                },
            ),
            (
                "range-gte-absent",
                Filter::Gte {
                    field: "score".into(),
                    value: Number::from(999),
                },
            ),
            (
                "range-lt-absent",
                Filter::Lt {
                    field: "score".into(),
                    value: Number::from(-10),
                },
            ),
        ];

        for (name, filter) in &filters {
            let exhaustive = exhaustive_eligible_shards(&shard_docs, filter);
            let res_direct = evaluate_group_eligibility(&decoded, &binding, filter, |_, _, _| true);
            let res_certs = evaluate_group_eligibility_with_certs(
                &view,
                filter,
                std::time::Duration::from_secs(60),
                now,
            );
            assert_eq!(res_direct.verdicts, res_certs.verdicts, "filter={name}");
            assert_eq!(
                res_direct.eligible_bits.count_ones() + res_direct.excluded_shards,
                shard_count,
                "filter={name}"
            );
            assert_eq!(
                res_certs.eligible_bits.count_ones() + res_certs.excluded_shards,
                shard_count,
                "filter={name}"
            );
            for shard in exhaustive.iter_ones() {
                assert!(
                    res_direct.eligible_bits.contains(shard),
                    "direct false exclusion filter={name} shard={shard}"
                );
                assert!(
                    res_certs.eligible_bits.contains(shard),
                    "certs false exclusion filter={name} shard={shard}"
                );
            }
            if *name == "eq-absent" || *name == "in-absent" {
                assert_eq!(
                    res_direct.excluded_shards, shard_count,
                    "Bloom-only groups must still exclude absent {name}"
                );
            }
            if *name == "range-gte-absent"
                || *name == "range-lt-absent"
                || *name == "exists-missing-field"
            {
                for g in 0..4 {
                    assert_eq!(
                        res_direct.verdicts[g],
                        GroupEligibilityVerdict::Eligible(GroupFallbackReason::FilterMayMatch),
                        "Bloom-only group={g} must fall back conservatively for {name}"
                    );
                }
                for g in 4..8 {
                    assert_eq!(
                        res_direct.verdicts[g],
                        GroupEligibilityVerdict::ProvenEmpty,
                        "hinted group={g} must prove empty for {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn missing_truncated_overflowed_hints_fail_closed() {
        let filter = Filter::Eq {
            field: "cluster".into(),
            value: json!(99),
        };

        // Case A: missing hints on one member keeps aggregate Bloom-only completeness
        // (proving absent Eq values empty while falling back conservatively on range filters).
        {
            let (binding, _docs, mut members, _) = build_fixture(64, 32);
            members[5].filter_hints = None;
            let dir = build_group_directory(binding.clone(), 32, &members, 1).unwrap();
            assert!(dir.groups()[0].complete);
            assert!(dir.groups()[0].merged_hints.is_none());
            assert!(dir.groups()[0].aggregate_page_filter.is_some());
            assert!(dir.groups()[1].complete);
            assert!(dir.groups()[1].merged_hints.is_some());
            let res = evaluate_group_eligibility(&dir, &binding, &filter, |_, _, _| true);
            assert_eq!(res.verdicts[0], GroupEligibilityVerdict::ProvenEmpty);
            assert_eq!(res.verdicts[1], GroupEligibilityVerdict::ProvenEmpty);
            let range_filter = Filter::Gt {
                field: "score".into(),
                value: Number::from(999),
            };
            let range_res =
                evaluate_group_eligibility(&dir, &binding, &range_filter, |_, _, _| true);
            assert_eq!(
                range_res.verdicts[0],
                GroupEligibilityVerdict::Eligible(GroupFallbackReason::FilterMayMatch)
            );
            assert_eq!(range_res.verdicts[1], GroupEligibilityVerdict::ProvenEmpty);

            let encoded = encode_group_directory_manifest(dir.manifest()).unwrap();
            let decoded = decode_group_directory_manifest(&encoded).unwrap();
            assert_eq!(decoded, *dir.manifest());
            assert!(decoded.groups[0].complete);
            assert!(decoded.groups[0].aggregate_page_filter.is_some());
            assert!(decoded.groups[0].merged_hints.is_none());
        }

        // Case B: missing page_filter on one member stays incomplete
        {
            let (binding, _docs, mut members, _) = build_fixture(64, 32);
            members[3].page_filter = None;
            let dir = build_group_directory(binding.clone(), 32, &members, 1).unwrap();
            assert!(!dir.groups()[0].complete);
            assert!(dir.groups()[0].aggregate_page_filter.is_none());
            assert!(dir.groups()[0].merged_hints.is_none());
        }

        // Case C: truncated hints on one member drops hints while keeping Bloom-only completeness
        {
            let (binding, _docs, mut members, _) = build_fixture(64, 32);
            members[1].filter_hints.as_mut().unwrap().fields_truncated = true;
            let dir = build_group_directory(binding.clone(), 32, &members, 1).unwrap();
            assert!(dir.groups()[0].complete);
            assert!(dir.groups()[0].aggregate_page_filter.is_some());
            assert!(dir.groups()[0].merged_hints.is_none());
        }

        // Case D: overflowed row_count across members drops hints while keeping Bloom-only completeness
        {
            let (binding, _docs, mut members, _) = build_fixture(64, 32);
            members[0].filter_hints.as_mut().unwrap().row_count = u64::MAX - 1;
            let dir = build_group_directory(binding.clone(), 32, &members, 1).unwrap();
            assert!(dir.groups()[0].complete);
            assert!(dir.groups()[0].aggregate_page_filter.is_some());
            assert!(dir.groups()[0].merged_hints.is_none());
        }

        // Case E: > MAX_FILTER_HINT_FIELDS across merged members
        {
            let (binding, _docs, mut members, _) = build_fixture(64, 32);
            let mut h0 = ClusterFilterHints {
                row_count: 1,
                ..Default::default()
            };
            let mut h1 = ClusterFilterHints {
                row_count: 1,
                ..Default::default()
            };
            for i in 0..MAX_FILTER_HINT_FIELDS {
                h0.fields.insert(
                    format!("f{i}"),
                    ClusterFieldHint {
                        present_count: 1,
                        ..Default::default()
                    },
                );
            }
            h1.fields.insert(
                "overflow_field".into(),
                ClusterFieldHint {
                    present_count: 1,
                    ..Default::default()
                },
            );
            members[0].filter_hints = Some(h0);
            members[1].filter_hints = Some(h1);
            let dir = build_group_directory(binding.clone(), 32, &members, 1).unwrap();
            assert!(dir.groups()[0].complete);
            assert!(dir.groups()[0].aggregate_page_filter.is_some());
            assert!(dir.groups()[0].merged_hints.is_none());
        }

        // Case F: direct evaluation against a corrupted unvalidated GroupDirectory fails closed
        {
            let (binding, _docs, _members, dir) = build_fixture(64, 32);
            let mut corrupt_manifest = dir.manifest().clone();
            corrupt_manifest.groups[0]
                .merged_hints
                .as_mut()
                .unwrap()
                .fields_truncated = true;
            let corrupt_dir = GroupDirectory {
                manifest: corrupt_manifest,
                heap_bytes: 0,
                validated: false,
            };
            let res = evaluate_group_eligibility(&corrupt_dir, &binding, &filter, |_, _, _| true);
            assert_eq!(res.excluded_shards, 0);
            assert_eq!(res.eligible_bits.count_ones(), 64);
            assert!(
                res.verdicts.iter().all(|v| *v
                    == GroupEligibilityVerdict::Eligible(GroupFallbackReason::CorruptOrInvalid))
            );
        }
    }

    #[test]
    fn malformed_manifests_and_zstd_framing_rejected() {
        let (_binding, _docs, _members, dir) = build_fixture(64, 32);
        let valid = dir.manifest();

        // Structural validation errors
        let mut unknown_ver = valid.clone();
        unknown_ver.format_version = 99;
        assert!(validate_group_directory_manifest(&unknown_ver).is_err());

        let mut dup_shard = valid.clone();
        dup_shard.groups[1].shards[0] = dup_shard.groups[0].shards[0];
        assert!(validate_group_directory_manifest(&dup_shard).is_err());

        let mut missing_group = valid.clone();
        missing_group.groups.pop();
        assert!(validate_group_directory_manifest(&missing_group).is_err());

        let mut out_of_range = valid.clone();
        out_of_range.groups[1].shards[31] = 64;
        assert!(validate_group_directory_manifest(&out_of_range).is_err());

        let mut len_mismatch = valid.clone();
        len_mismatch.groups[0].shard_generations.pop();
        assert!(validate_group_directory_manifest(&len_mismatch).is_err());

        let mut complete_with_overlay = valid.clone();
        complete_with_overlay.groups[0].has_delta_overlay = true;
        complete_with_overlay.groups[0].complete = true;
        assert!(validate_group_directory_manifest(&complete_with_overlay).is_err());

        let mut invalid_hints = valid.clone();
        let h = invalid_hints.groups[0].merged_hints.as_mut().unwrap();
        h.fields.insert(
            "bad".into(),
            ClusterFieldHint {
                present_count: h.row_count + 1,
                ..Default::default()
            },
        );
        assert!(validate_group_directory_manifest(&invalid_hints).is_err());

        // Codec framing errors
        let valid_json = serde_json::to_vec(valid).unwrap();
        let valid_zstd = zstd::bulk::compress(&valid_json, GROUP_DIRECTORY_ZSTD_LEVEL).unwrap();
        let mut valid_framed = Vec::new();
        valid_framed.extend_from_slice(GROUP_DIRECTORY_ZSTD_MAGIC);
        valid_framed.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        valid_framed.extend_from_slice(&valid_zstd);
        assert_eq!(
            decode_group_directory_manifest(&valid_framed).unwrap(),
            *valid
        );

        let mut bad_claimed_len = Vec::new();
        bad_claimed_len.extend_from_slice(GROUP_DIRECTORY_ZSTD_MAGIC);
        bad_claimed_len.extend_from_slice(&((valid_json.len() + 10) as u32).to_le_bytes());
        bad_claimed_len.extend_from_slice(&valid_zstd);

        let mut bomb_small_claim = Vec::new();
        bomb_small_claim.extend_from_slice(GROUP_DIRECTORY_ZSTD_MAGIC);
        bomb_small_claim.extend_from_slice(&16u32.to_le_bytes());
        bomb_small_claim.extend_from_slice(&valid_zstd);

        let mut zero_len = Vec::new();
        zero_len.extend_from_slice(GROUP_DIRECTORY_ZSTD_MAGIC);
        zero_len.extend_from_slice(&0u32.to_le_bytes());
        zero_len.extend_from_slice(&valid_zstd);

        let mut trailing_frame = valid_framed.clone();
        trailing_frame.extend_from_slice(&zstd::bulk::compress(&[], 3).unwrap());

        let mut corrupt_zstd = Vec::new();
        corrupt_zstd.extend_from_slice(GROUP_DIRECTORY_ZSTD_MAGIC);
        corrupt_zstd.extend_from_slice(&(valid_json.len() as u32).to_le_bytes());
        corrupt_zstd.extend_from_slice(b"\xde\xad\xbe\xef");

        let mut trailing_json = valid_json.clone();
        trailing_json.extend_from_slice(b"{}");

        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("empty", vec![]),
            ("bad-magic", b"S3XX\x01\x01\x00\x00\x00{}".to_vec()),
            ("truncated-header", b"S3GD\x01\x00\x00".to_vec()),
            ("zero-uncompressed-len", zero_len),
            ("claimed-len-mismatch", bad_claimed_len),
            ("bomb-small-claim", bomb_small_claim),
            ("trailing-zstd-frame", trailing_frame),
            ("corrupt-zstd", corrupt_zstd),
            ("trailing-json", trailing_json),
        ];
        for (name, payload) in cases {
            assert!(
                decode_group_directory_manifest(&payload).is_err(),
                "case={name} must be rejected"
            );
        }

        // Also ensure unknown fields fail serde(deny_unknown_fields)
        let mut with_extra: Value = serde_json::from_slice(&valid_json).unwrap();
        with_extra
            .as_object_mut()
            .unwrap()
            .insert("unknown_field".into(), json!(true));
        let extra_bytes = serde_json::to_vec(&with_extra).unwrap();
        assert!(decode_group_directory_manifest(&extra_bytes).is_err());

        // Exercise the real encode -> S3GD\x01 zstd -> decode path above MAX_BATCH_BYTES.
        let large_manifest = {
            let binding = make_binding(64);
            let members: Vec<MemberShardSummaryInput> = (0..64usize)
                .map(|s| {
                    let mut hints = ClusterFilterHints {
                        row_count: 1,
                        ..Default::default()
                    };
                    for f in 0..40usize {
                        let field = format!("g{s:02}_f{f:02}_{}", "x".repeat(420));
                        hints.fields.insert(
                            field,
                            ClusterFieldHint {
                                present_count: 1,
                                ..Default::default()
                            },
                        );
                    }
                    MemberShardSummaryInput {
                        shard: s as u16,
                        generation: 1,
                        covered_wal_position: s as u64,
                        has_delta_overlay: false,
                        page_filter: Some(PageFilter::default()),
                        filter_hints: Some(hints),
                    }
                })
                .collect();
            build_group_directory(binding, 1, &members, 9_999)
                .unwrap()
                .manifest()
                .clone()
        };
        let raw_large_len = serde_json::to_vec(&large_manifest).unwrap().len();
        assert!(
            raw_large_len > MAX_BATCH_BYTES,
            "test fixture ({raw_large_len} B) must exceed MAX_BATCH_BYTES ({MAX_BATCH_BYTES} B)"
        );
        let zstd_encoded = encode_group_directory_manifest(&large_manifest).unwrap();
        assert!(zstd_encoded.starts_with(GROUP_DIRECTORY_ZSTD_MAGIC));
        assert!(zstd_encoded.len() <= MAX_BATCH_BYTES);
        let zstd_decoded = decode_group_directory_manifest(&zstd_encoded).unwrap();
        assert_eq!(zstd_decoded, large_manifest);

        // Exercise GroupDirectoryHead serde round-trip
        let head = dir.head(
            "dir-uuid-1",
            ObjectRef {
                key: "v1/tenants/tenant-a/group-dir/manifest".into(),
                sha256: "abc".into(),
                bytes: valid_json.len() as u64,
            },
            1234,
        );
        let head_json = serde_json::to_vec(&head).unwrap();
        let decoded_head: GroupDirectoryHead = serde_json::from_slice(&head_json).unwrap();
        assert_eq!(decoded_head, head);

        // Compile-time check that IndexId is compatible for callers (sanity)
        let _ = std::any::type_name::<IndexId>();
    }

    // Acceptance Case 7: Incremental refresh rebuilds only dirty group(s) while
    // preserving clean groups verbatim.
    #[test]
    fn incremental_refresh_rebuilds_only_dirty_groups() {
        let (binding, _shard_docs, mut members, dir) = build_fixture(256, 64);

        // No-op refresh rebuilds zero groups.
        let noop = refresh_group_directory_incremental(&dir, &binding, &members, 2_000).unwrap();
        assert_eq!(noop.rebuilt_groups, 0);
        assert_eq!(noop.directory.groups(), dir.groups());

        // Advance one member's WAL position in group 2 only.
        members[140].covered_wal_position += 10;
        let one_dirty =
            refresh_group_directory_incremental(&noop.directory, &binding, &members, 3_000)
                .unwrap();
        assert_eq!(one_dirty.rebuilt_groups, 1);
        assert_eq!(one_dirty.directory.groups()[0], dir.groups()[0]);
        assert_eq!(one_dirty.directory.groups()[1], dir.groups()[1]);
        assert_eq!(one_dirty.directory.groups()[3], dir.groups()[3]);
        assert_eq!(
            one_dirty.directory.groups()[2].covered_wal_positions[140 - 128],
            members[140].covered_wal_position
        );

        // Flip delta overlay in group 0 only.
        members[3].has_delta_overlay = true;
        let delta_dirty =
            refresh_group_directory_incremental(&one_dirty.directory, &binding, &members, 4_000)
                .unwrap();
        assert_eq!(delta_dirty.rebuilt_groups, 1);
        assert!(delta_dirty.directory.groups()[0].has_delta_overlay);
        assert!(!delta_dirty.directory.groups()[0].complete);
        assert_eq!(
            delta_dirty.directory.groups()[2],
            one_dirty.directory.groups()[2]
        );

        // Partition map cutover forces full rebuild of all groups.
        let mut new_binding = binding.clone();
        new_binding.partition_map_version = Some(4);
        new_binding.partition_map_digest = Some("digest-v4".into());
        let cutover = refresh_group_directory_incremental(
            &delta_dirty.directory,
            &new_binding,
            &members,
            5_000,
        )
        .unwrap();
        assert_eq!(cutover.rebuilt_groups, 4);
        assert_eq!(cutover.directory.binding(), new_binding);
    }

    // Acceptance Case 8: Bounded GroupDirectoryCache LRU eviction & eviction-epoch fencing.
    #[test]
    fn group_directory_cache_lru_eviction_and_epoch_fencing() {
        let (_binding, _docs, _members, dir_a) = build_fixture(64, 32);
        let dir_b = Arc::new((*dir_a).clone());
        let dir_c = Arc::new((*dir_a).clone());

        let key_a = GroupDirectoryCacheKey::new("t", "idx-a");
        let key_b = GroupDirectoryCacheKey::new("t", "idx-b");
        let key_c = GroupDirectoryCacheKey::new("t", "idx-c");

        let single_charge = dir_a
            .heap_bytes()
            .saturating_add(cache_key_overhead_bytes(&key_a));
        let mut cache = GroupDirectoryCache::new(single_charge * 2);

        let ep_a = cache.current_epoch(&key_a);
        let ep_b = cache.current_epoch(&key_b);
        let ep_c = cache.current_epoch(&key_c);

        assert!(cache.insert(key_a.clone(), Arc::clone(&dir_a), ep_a));
        assert!(cache.insert(key_b.clone(), Arc::clone(&dir_b), ep_b));
        assert_eq!(cache.len(), 2);
        assert!(cache.used_bytes() <= cache.max_bytes());

        // Touch key_a so key_b becomes LRU.
        assert!(cache.get(&key_a, ep_a).is_some());

        // Inserting key_c evicts key_b and advances key_b's epoch.
        assert!(cache.insert(key_c.clone(), Arc::clone(&dir_c), ep_c));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&key_a, ep_a).is_some());
        assert!(cache.get(&key_c, ep_c).is_some());
        assert!(cache.get(&key_b, ep_b).is_none());
        assert_eq!(cache.evictions(), 1);
        assert!(cache.current_epoch(&key_b) > ep_b);

        // Stale async fill captured before eviction is rejected.
        assert!(!cache.insert(key_b.clone(), Arc::clone(&dir_b), ep_b));
        assert_eq!(cache.rejected_stale_inserts(), 1);

        // Explicit invalidation fences stale fills and allows fresh fill.
        let new_ep_a = cache.invalidate(&key_a);
        assert!(new_ep_a > ep_a);
        assert!(cache.get(&key_a, ep_a).is_none());
        assert!(!cache.insert(key_a.clone(), Arc::clone(&dir_a), ep_a));
        assert!(cache.insert(key_a.clone(), Arc::clone(&dir_a), new_ep_a));
        assert!(cache.get(&key_a, new_ep_a).is_some());

        // invalidate_all clears entries and fences all old epochs.
        let floor = cache.invalidate_all();
        assert!(cache.is_empty());
        assert_eq!(cache.used_bytes(), 0);
        assert!(!cache.insert(key_c.clone(), Arc::clone(&dir_c), ep_c));
        assert_eq!(cache.current_epoch(&key_c), floor);
        assert!(cache.insert(key_c.clone(), Arc::clone(&dir_c), floor));

        // Oversized entry is rejected without exceeding max_bytes.
        let mut tiny = GroupDirectoryCache::new(16);
        let tiny_ep = tiny.current_epoch(&key_a);
        assert!(!tiny.insert(key_a, dir_a, tiny_ep));
        assert!(tiny.is_empty());
        assert_eq!(tiny.used_bytes(), 0);
    }

    #[test]
    fn group_directory_cache_invalidate_tenant_fences_only_target_and_unseen_keys() {
        let (_, _, _, dir_a) = build_fixture(128, 64);
        let dir_b = Arc::new((*dir_a).clone());
        let dir_other = Arc::new((*dir_a).clone());

        let key_t1_a = GroupDirectoryCacheKey::new("t1", "idx-a");
        let key_t1_unseen = GroupDirectoryCacheKey::new("t1", "idx-unseen");
        let key_t2 = GroupDirectoryCacheKey::new("t2", "idx-other");

        let mut cache = GroupDirectoryCache::new(MAX_GROUP_DIRECTORY_BYTES);
        let ep_t1_a = cache.current_epoch(&key_t1_a);
        let ep_t1_unseen = cache.current_epoch(&key_t1_unseen);
        let ep_t2 = cache.current_epoch(&key_t2);

        assert!(cache.insert(key_t1_a.clone(), Arc::clone(&dir_a), ep_t1_a));
        assert!(cache.insert(key_t2.clone(), Arc::clone(&dir_other), ep_t2));

        let evicted = cache.invalidate_tenant("t1");
        assert_eq!(evicted, 1);
        assert!(cache.get(&key_t1_a, ep_t1_a).is_none());
        assert!(!cache.insert(key_t1_a.clone(), Arc::clone(&dir_b), ep_t1_a));
        assert!(!cache.insert(key_t1_unseen.clone(), Arc::clone(&dir_b), ep_t1_unseen));
        // Resident entry for other tenant remains intact at its epoch.
        assert!(cache.get(&key_t2, ep_t2).is_some());

        let fresh_ep = cache.current_epoch(&key_t1_a);
        assert!(fresh_ep > ep_t1_a);
        assert!(cache.insert(key_t1_a.clone(), dir_a, fresh_ep));
        assert!(cache.get(&key_t1_a, fresh_ep).is_some());
    }

    #[tokio::test]
    async fn load_and_publish_group_directory_enforces_cas_predecessor_and_validation() {
        let store = Arc::new(object_store::memory::InMemory::new());
        let blobs = crate::storage::ObjectStoreBlob::with_limits(
            store,
            16,
            std::time::Duration::from_secs(5),
        )
        .expect("blob store");
        let (_, _, _, dir_v1) = build_fixture(128, 64);

        assert!(
            load_group_directory(&blobs, "tenant-a", "idx-a")
                .await
                .unwrap()
                .is_none()
        );

        let head1 = publish_group_directory(&blobs, &dir_v1, None, 1_000)
            .await
            .expect("initial publish");
        assert_eq!(head1.shard_count, 128);
        assert_eq!(head1.group_count, 2);

        // Creating again with None predecessor is fenced.
        let err = publish_group_directory(&blobs, &dir_v1, None, 1_001)
            .await
            .expect_err("duplicate initial publish must fail closed");
        assert!(matches!(err, Error::Fenced));

        // Stale predecessor UUID is fenced.
        let err = publish_group_directory(
            &blobs,
            &dir_v1,
            Some("00000000-0000-0000-0000-000000000000"),
            1_002,
        )
        .await
        .expect_err("stale predecessor must fail closed");
        assert!(matches!(err, Error::Fenced));

        let loaded1 = load_group_directory(&blobs, "tenant-a", "idx-a")
            .await
            .unwrap()
            .expect("head present");
        assert_eq!(loaded1.head.directory_uuid, head1.directory_uuid);
        assert_eq!(loaded1.directory.manifest(), dir_v1.manifest());

        // Advancing with matching predecessor succeeds.
        let mut m2 = dir_v1.manifest().clone();
        m2.created_at_ms = 2_000;
        let dir_v2 = GroupDirectory::new(m2).unwrap();
        let head2 = publish_group_directory(&blobs, &dir_v2, Some(&head1.directory_uuid), 2_000)
            .await
            .expect("successor publish");
        assert_ne!(head2.directory_uuid, head1.directory_uuid);

        let loaded2 = load_group_directory(&blobs, "tenant-a", "idx-a")
            .await
            .unwrap()
            .expect("updated head present");
        assert_eq!(loaded2.head.directory_uuid, head2.directory_uuid);
        assert_eq!(loaded2.directory.manifest(), dir_v2.manifest());

        // Corrupt head fails closed.
        let head_key = s3v_format::layout::group_directory_head_key("tenant-a", "idx-a").unwrap();
        blobs
            .cas_put_bytes(
                &head_key,
                Bytes::from_static(b"{not-json"),
                loaded2.head_etag.as_deref(),
            )
            .await
            .unwrap();
        assert!(matches!(
            load_group_directory(&blobs, "tenant-a", "idx-a").await,
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn group_size_bounds_enforced_and_group_size_above_shard_count_allowed() {
        let small_binding = make_binding(4);
        let small_members: Vec<MemberShardSummaryInput> = (0..4usize)
            .map(|s| member_from_docs(s as u16, 1, s as u64, &sample_docs_for_shard(s)))
            .collect();

        // Valid: group_size > shard_count (within MAX_LOGICAL_SHARDS) works everywhere.
        let oversized_group =
            build_group_directory(small_binding.clone(), 64, &small_members, 1_000)
                .expect("group_size > shard_count within MAX_LOGICAL_SHARDS must be valid");
        assert_eq!(oversized_group.group_size(), 64);
        assert_eq!(oversized_group.groups().len(), 1);
        assert_eq!(oversized_group.groups()[0].shards, vec![0, 1, 2, 3]);
        let encoded = encode_group_directory_manifest(oversized_group.manifest()).unwrap();
        let decoded = decode_group_directory_manifest(&encoded).unwrap();
        assert_eq!(decoded, *oversized_group.manifest());
        let refreshed = refresh_group_directory_incremental(
            &oversized_group,
            &small_binding,
            &small_members,
            2_000,
        )
        .unwrap();
        assert_eq!(refreshed.rebuilt_groups, 0);
        assert_eq!(refreshed.directory.groups(), oversized_group.groups());

        // Invalid: 0, MAX_LOGICAL_SHARDS + 1, usize::MAX rejected across entry points.
        for bad_group_size in [0usize, MAX_LOGICAL_SHARDS + 1, usize::MAX] {
            assert!(
                build_group_directory(small_binding.clone(), bad_group_size, &small_members, 1_000)
                    .is_err(),
                "build must reject group_size={bad_group_size}"
            );

            let mut manifest = oversized_group.manifest().clone();
            manifest.group_size = bad_group_size;
            assert!(
                validate_group_directory_manifest(&manifest).is_err(),
                "validate must reject group_size={bad_group_size}"
            );

            let json = serde_json::to_vec(&manifest).unwrap();
            assert!(
                decode_group_directory_manifest(&json).is_err(),
                "decode must reject group_size={bad_group_size}"
            );

            let unvalidated = GroupDirectory {
                manifest,
                heap_bytes: 0,
                validated: false,
            };
            assert!(
                refresh_group_directory_incremental(
                    &unvalidated,
                    &small_binding,
                    &small_members,
                    2_000
                )
                .is_err(),
                "incremental refresh must reject group_size={bad_group_size}"
            );
        }
    }

    #[test]
    fn bounded_manifest_decoding_rejects_excess_collections_and_hint_fields() {
        let frame_zstd = |json: &[u8]| -> Vec<u8> {
            let compressed = zstd::bulk::compress(json, GROUP_DIRECTORY_ZSTD_LEVEL).unwrap();
            let mut framed =
                Vec::with_capacity(GROUP_DIRECTORY_ZSTD_HEADER_BYTES + compressed.len());
            framed.extend_from_slice(GROUP_DIRECTORY_ZSTD_MAGIC);
            framed.extend_from_slice(&(json.len() as u32).to_le_bytes());
            framed.extend_from_slice(&compressed);
            framed
        };

        // 1. Oversized `groups` array (MAX_LOGICAL_SHARDS + 1) using structurally valid
        // group objects so the collection budget itself is exercised.
        let excessive_groups: Vec<Value> = (0..=MAX_LOGICAL_SHARDS)
            .map(|i| {
                json!({
                    "group_id": i as u32,
                    "shards": [],
                    "shard_generations": [],
                    "covered_wal_positions": [],
                    "has_delta_overlay": false,
                    "complete": false
                })
            })
            .collect();
        let groups_json = serde_json::to_vec(&json!({
            "format_version": GROUP_DIRECTORY_FORMAT_VERSION,
            "tenant": "tenant-a",
            "logical_index": "idx-a",
            "shard_count": 4,
            "group_size": 4,
            "groups": excessive_groups,
            "created_at_ms": 1
        }))
        .unwrap();
        // Both raw and framed manifest decoders reject the oversized array, and direct
        // seed decoding confirms the `groups` collection limit itself triggered.
        assert!(decode_group_directory_manifest(&groups_json).is_err());
        assert!(decode_group_directory_manifest(&frame_zstd(&groups_json)).is_err());
        let direct_budgets = ManifestSeqBudgets::default();
        let mut direct_de = serde_json::Deserializer::from_slice(&groups_json);
        let direct_err = GroupDirectoryManifestSeed(&direct_budgets)
            .deserialize(&mut direct_de)
            .unwrap_err()
            .to_string();
        assert!(
            direct_err.contains("group directory groups exceeds maximum length"),
            "unexpected direct oversized groups error: {direct_err}"
        );

        // 2. Oversized compressible `shards` / `shard_generations` / `covered_wal_positions`
        // inside a zstd frame (fits easily inside MAX_BATCH_BYTES).
        let huge_zeros = vec![0u64; 100_000];
        for field in ["shards", "shard_generations", "covered_wal_positions"] {
            let mut group = json!({
                "group_id": 0,
                "shards": [0],
                "shard_generations": [1],
                "covered_wal_positions": [1],
                "has_delta_overlay": false,
                "complete": false
            });
            group
                .as_object_mut()
                .unwrap()
                .insert(field.into(), json!(huge_zeros));
            let payload = serde_json::to_vec(&json!({
                "format_version": GROUP_DIRECTORY_FORMAT_VERSION,
                "tenant": "tenant-a",
                "logical_index": "idx-a",
                "shard_count": 4,
                "group_size": 4,
                "groups": [group],
                "created_at_ms": 1
            }))
            .unwrap();
            let framed = frame_zstd(&payload);
            assert!(
                framed.len() < MAX_BATCH_BYTES,
                "zstd payload for {field} must stay under object cap"
            );
            assert!(
                decode_group_directory_manifest(&framed).is_err(),
                "excessive {field} array must be rejected"
            );
        }

        // 3. Cross-group sum exceeding MAX_LOGICAL_SHARDS rejected immediately.
        let half_plus_one: Vec<u16> = (0..(MAX_LOGICAL_SHARDS / 2 + 1))
            .map(|i| i as u16)
            .collect();
        let cross_group_json = serde_json::to_vec(&json!({
            "format_version": GROUP_DIRECTORY_FORMAT_VERSION,
            "tenant": "tenant-a",
            "logical_index": "idx-a",
            "shard_count": MAX_LOGICAL_SHARDS,
            "group_size": MAX_LOGICAL_SHARDS,
            "groups": [
                {
                    "group_id": 0,
                    "shards": half_plus_one,
                    "shard_generations": [],
                    "covered_wal_positions": [],
                    "has_delta_overlay": false,
                    "complete": false
                },
                {
                    "group_id": 1,
                    "shards": half_plus_one,
                    "shard_generations": [],
                    "covered_wal_positions": [],
                    "has_delta_overlay": false,
                    "complete": false
                }
            ],
            "created_at_ms": 1
        }))
        .unwrap();
        assert!(decode_group_directory_manifest(&cross_group_json).is_err());

        // 4. Oversized `merged_hints.fields` map (> MAX_FILTER_HINT_FIELDS) and duplicate key.
        let mut too_many_fields = serde_json::Map::new();
        for i in 0..=MAX_FILTER_HINT_FIELDS {
            too_many_fields.insert(
                format!("f{i}"),
                json!({ "present_count": 1, "numeric_count": 0 }),
            );
        }
        let excess_hints_json = serde_json::to_vec(&json!({
            "format_version": GROUP_DIRECTORY_FORMAT_VERSION,
            "tenant": "tenant-a",
            "logical_index": "idx-a",
            "shard_count": 1,
            "group_size": 1,
            "groups": [{
                "group_id": 0,
                "shards": [0],
                "shard_generations": [1],
                "covered_wal_positions": [1],
                "has_delta_overlay": false,
                "complete": false,
                "merged_hints": {
                    "row_count": 1,
                    "fields": too_many_fields
                }
            }],
            "created_at_ms": 1
        }))
        .unwrap();
        assert!(decode_group_directory_manifest(&excess_hints_json).is_err());

        let dup_hint_key_json = br#"{"format_version":1,"tenant":"tenant-a","logical_index":"idx-a","shard_count":1,"group_size":1,"groups":[{"group_id":0,"shards":[0],"shard_generations":[1],"covered_wal_positions":[1],"has_delta_overlay":false,"complete":false,"merged_hints":{"row_count":1,"fields":{"a":{"present_count":1},"a":{"present_count":1}}}}],"created_at_ms":1}"#;
        assert!(decode_group_directory_manifest(dup_hint_key_json).is_err());

        // 5. Exact MAX_FILTER_HINT_FIELDS boundary succeeds.
        let mut exact_fields = serde_json::Map::new();
        for i in 0..MAX_FILTER_HINT_FIELDS {
            exact_fields.insert(
                format!("f{i}"),
                json!({ "present_count": 1, "numeric_count": 0 }),
            );
        }
        let exact_hints_json = serde_json::to_vec(&json!({
            "format_version": GROUP_DIRECTORY_FORMAT_VERSION,
            "tenant": "tenant-a",
            "logical_index": "idx-a",
            "shard_count": 1,
            "group_size": 1,
            "groups": [{
                "group_id": 0,
                "shards": [0],
                "shard_generations": [1],
                "covered_wal_positions": [1],
                "has_delta_overlay": false,
                "complete": false,
                "merged_hints": {
                    "row_count": 1,
                    "fields": exact_fields
                }
            }],
            "created_at_ms": 1
        }))
        .unwrap();
        let exact_decoded = decode_group_directory_manifest(&exact_hints_json).unwrap();
        assert_eq!(
            exact_decoded.groups[0]
                .merged_hints
                .as_ref()
                .unwrap()
                .fields
                .len(),
            MAX_FILTER_HINT_FIELDS
        );
    }

    #[tokio::test]
    async fn publish_group_directory_rejects_unsupported_head_version_invalid_head_and_missing_etag()
     {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct RecordingBlobStore {
            inner: crate::storage::ObjectStoreBlob,
            override_etag: std::sync::Mutex<Option<Option<String>>>,
            puts: AtomicUsize,
            cas_puts: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl BlobStore for RecordingBlobStore {
            async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
                self.puts.fetch_add(1, Ordering::SeqCst);
                self.inner.put(key, bytes).await
            }
            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                self.inner.get(reference).await
            }
            async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
                let res = self.inner.read_cas_bytes(key).await?;
                Ok(res.map(|(bytes, etag)| {
                    let etag = self.override_etag.lock().unwrap().clone().unwrap_or(etag);
                    (bytes, etag)
                }))
            }
            async fn cas_put_bytes(
                &self,
                key: &str,
                bytes: Bytes,
                expected_etag: Option<&str>,
            ) -> Result<()> {
                self.cas_puts.fetch_add(1, Ordering::SeqCst);
                self.inner.cas_put_bytes(key, bytes, expected_etag).await
            }
        }

        let store = Arc::new(object_store::memory::InMemory::new());
        let inner = crate::storage::ObjectStoreBlob::with_limits(
            store,
            16,
            std::time::Duration::from_secs(5),
        )
        .unwrap();
        let blobs = RecordingBlobStore {
            inner,
            override_etag: std::sync::Mutex::new(None),
            puts: AtomicUsize::new(0),
            cas_puts: AtomicUsize::new(0),
        };
        let (_, _, _, dir) = build_fixture(16, 8);
        let head_key = s3v_format::layout::group_directory_head_key("tenant-a", "idx-a").unwrap();

        let head1 = publish_group_directory(&blobs, &dir, None, 1_000)
            .await
            .expect("initial publish");
        let (_, etag1) = blobs
            .inner
            .read_cas_bytes(&head_key)
            .await
            .unwrap()
            .unwrap();

        // 1. Missing ETag on successor publish fails before any put or CAS write.
        for bad_etag in [None, Some(String::new())] {
            *blobs.override_etag.lock().unwrap() = Some(bad_etag);
            let puts_before = blobs.puts.load(Ordering::SeqCst);
            let cas_before = blobs.cas_puts.load(Ordering::SeqCst);
            let err = publish_group_directory(&blobs, &dir, Some(&head1.directory_uuid), 1_500)
                .await
                .expect_err("missing/empty ETag must fail closed");
            assert!(matches!(err, Error::Corrupt(_)));
            assert_eq!(blobs.puts.load(Ordering::SeqCst), puts_before);
            assert_eq!(blobs.cas_puts.load(Ordering::SeqCst), cas_before);
        }
        *blobs.override_etag.lock().unwrap() = None;

        // 2. Future format_version head cannot be overwritten even with matching UUID.
        let mut future_head = head1.clone();
        future_head.format_version = GROUP_DIRECTORY_FORMAT_VERSION + 1;
        blobs
            .inner
            .cas_put_bytes(
                &head_key,
                Bytes::from(serde_json::to_vec(&future_head).unwrap()),
                etag1.as_deref(),
            )
            .await
            .unwrap();
        let (_, etag_future) = blobs
            .inner
            .read_cas_bytes(&head_key)
            .await
            .unwrap()
            .unwrap();
        let puts_before = blobs.puts.load(Ordering::SeqCst);
        let cas_before = blobs.cas_puts.load(Ordering::SeqCst);
        let err = publish_group_directory(&blobs, &dir, Some(&future_head.directory_uuid), 2_000)
            .await
            .expect_err("unsupported head version must fail closed");
        assert!(matches!(err, Error::Corrupt(_)));
        assert_eq!(blobs.puts.load(Ordering::SeqCst), puts_before);
        assert_eq!(blobs.cas_puts.load(Ordering::SeqCst), cas_before);
        // Confirm future head stayed untouched.
        let (still_bytes, _) = blobs
            .inner
            .read_cas_bytes(&head_key)
            .await
            .unwrap()
            .unwrap();
        let still_head = decode_group_directory_head(&still_bytes).unwrap();
        assert_eq!(
            still_head.format_version,
            GROUP_DIRECTORY_FORMAT_VERSION + 1
        );

        // 3. Non-canonical UUID and wrong manifest key fail closed before writes.
        let mut bad_uuid_head = head1.clone();
        bad_uuid_head.directory_uuid = head1.directory_uuid.to_uppercase();
        blobs
            .inner
            .cas_put_bytes(
                &head_key,
                Bytes::from(serde_json::to_vec(&bad_uuid_head).unwrap()),
                etag_future.as_deref(),
            )
            .await
            .unwrap();
        let (_, etag_bad_uuid) = blobs
            .inner
            .read_cas_bytes(&head_key)
            .await
            .unwrap()
            .unwrap();
        let puts_before = blobs.puts.load(Ordering::SeqCst);
        let cas_before = blobs.cas_puts.load(Ordering::SeqCst);
        assert!(matches!(
            publish_group_directory(&blobs, &dir, Some(&bad_uuid_head.directory_uuid), 2_100).await,
            Err(Error::Corrupt(_))
        ));
        assert_eq!(blobs.puts.load(Ordering::SeqCst), puts_before);
        assert_eq!(blobs.cas_puts.load(Ordering::SeqCst), cas_before);

        let mut wrong_key_head = head1.clone();
        wrong_key_head.manifest.key = "v1/tenants/other/group-directories/idx/manifest".into();
        blobs
            .inner
            .cas_put_bytes(
                &head_key,
                Bytes::from(serde_json::to_vec(&wrong_key_head).unwrap()),
                etag_bad_uuid.as_deref(),
            )
            .await
            .unwrap();
        let (_, etag_wrong_key) = blobs
            .inner
            .read_cas_bytes(&head_key)
            .await
            .unwrap()
            .unwrap();
        let puts_before = blobs.puts.load(Ordering::SeqCst);
        let cas_before = blobs.cas_puts.load(Ordering::SeqCst);
        assert!(matches!(
            publish_group_directory(&blobs, &dir, Some(&wrong_key_head.directory_uuid), 2_200)
                .await,
            Err(Error::Corrupt(_))
        ));
        assert_eq!(blobs.puts.load(Ordering::SeqCst), puts_before);
        assert_eq!(blobs.cas_puts.load(Ordering::SeqCst), cas_before);

        // 4. Restoring valid v1 head allows successor publish again.
        blobs
            .inner
            .cas_put_bytes(
                &head_key,
                Bytes::from(serde_json::to_vec(&head1).unwrap()),
                etag_wrong_key.as_deref(),
            )
            .await
            .unwrap();
        let head2 = publish_group_directory(&blobs, &dir, Some(&head1.directory_uuid), 2_300)
            .await
            .expect("valid v1 head successor publish should succeed");
        assert_ne!(head2.directory_uuid, head1.directory_uuid);
    }

    #[test]
    fn group_directory_cache_rejects_unvalidated_directory() {
        let (_, _, _, valid_dir) = build_fixture(16, 8);
        let unvalidated = Arc::new(GroupDirectory {
            manifest: valid_dir.manifest().clone(),
            heap_bytes: valid_dir.heap_bytes(),
            validated: false,
        });
        let key = GroupDirectoryCacheKey::new("tenant-a", "idx-a");
        let mut cache = GroupDirectoryCache::new(MAX_GROUP_DIRECTORY_BYTES);
        let epoch = cache.current_epoch(&key);
        assert!(!cache.insert(key.clone(), unvalidated, epoch));
        assert!(cache.is_empty());
        assert!(cache.insert(key, valid_dir, epoch));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn evaluate_group_eligibility_with_certs_enforces_freshness_and_fences() {
        let (binding, _, _, dir) = build_fixture(16, 4);
        let now = std::time::Instant::now();
        let fresh = GroupFreshnessCert {
            verified: true,
            oldest_fetched_at: Some(now - std::time::Duration::from_secs(2)),
        };
        let expired = GroupFreshnessCert {
            verified: true,
            oldest_fetched_at: Some(now - std::time::Duration::from_secs(45)),
        };
        let missing_ts = GroupFreshnessCert {
            verified: true,
            oldest_fetched_at: None,
        };
        let group_certs: Arc<[GroupFreshnessCert]> = Arc::from(vec![
            fresh,
            expired,
            GroupFreshnessCert::UNVERIFIED,
            missing_ts,
        ]);
        let upgrade_summary = GroupDirectoryUpgradeSummary::from_view(&dir, &group_certs);
        let view = VerifiedGroupDirectoryView {
            binding: binding.clone(),
            publish_seq: 1,
            content_epoch: 1,
            eviction_epoch: 0,
            directory: dir,
            group_certs,
            oldest_verified_at: expired.oldest_fetched_at,
            upgrade_summary,
        };
        let no_match_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("never-present"),
        };
        let res = evaluate_group_eligibility_with_certs(
            &view,
            &no_match_filter,
            std::time::Duration::from_secs(30),
            now,
        );
        assert_eq!(res.verdicts[0], GroupEligibilityVerdict::ProvenEmpty);
        assert_eq!(
            res.verdicts[1],
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::TtlExpired)
        );
        assert_eq!(
            res.verdicts[2],
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::StaleOrUnverifiedMember)
        );
        assert_eq!(
            res.verdicts[3],
            GroupEligibilityVerdict::Eligible(GroupFallbackReason::StaleOrUnverifiedMember)
        );
        assert_eq!(res.excluded_groups, 1);
        assert_eq!(res.excluded_shards, 4);

        // Wrong binding fails closed across all groups.
        let mut bad_view = view.clone();
        bad_view.binding = GroupDirectoryBinding::new("other", "idx", 16, None, None);
        let bad_res = evaluate_group_eligibility_with_certs(
            &bad_view,
            &no_match_filter,
            std::time::Duration::from_secs(30),
            now,
        );
        assert_eq!(bad_res.excluded_groups, 0);
        assert!(bad_res.verdicts.iter().all(|&v| {
            v == GroupEligibilityVerdict::Eligible(GroupFallbackReason::BindingMismatch)
        }));
    }
}
