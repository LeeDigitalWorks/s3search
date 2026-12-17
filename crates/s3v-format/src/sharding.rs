#![forbid(unsafe_code)]
//! Deterministic logical-index shard hashing and bucket-striping helpers.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Maximum number of physical shards permitted for one sharded logical index.
pub const MAX_LOGICAL_SHARDS: usize = 4096;

/// Maximum shard capacity stored inline inside [`ShardBitSet`] without heap allocation.
pub const INLINE_SHARD_BITSET_BITS: usize = 1024;

const INLINE_SHARD_BITSET_WORDS: usize = INLINE_SHARD_BITSET_BITS / 64;
const _: () = assert!(INLINE_SHARD_BITSET_WORDS * 64 == INLINE_SHARD_BITSET_BITS);

/// Maximum number of virtual partitions supported by a [`VirtualPartitionMap`].
pub const MAX_VIRTUAL_PARTITIONS: usize = 16_384;

/// Default number of virtual partitions used for newly created partition maps.
pub const DEFAULT_VIRTUAL_PARTITIONS: usize = 4_096;

/// Tenant catalog resource ceiling across buckets and shards for scale layout analysis.
pub const TENANT_CATALOG_RESOURCE_LIMIT: usize = 12_288;

/// Canonical static validation message for out-of-range logical shard counts.
pub const INVALID_LOGICAL_SHARD_COUNT_MESSAGE: &str = "shard_count must be 1..=4096";
const _: () = assert!(MAX_LOGICAL_SHARDS == 4096);

/// Validates that `count` lies within `1..=MAX_LOGICAL_SHARDS`, returning `Ok(count)`
/// or a canonical range error message.
pub fn validate_logical_shard_count(count: usize) -> std::result::Result<usize, String> {
    if (1..=MAX_LOGICAL_SHARDS).contains(&count) {
        Ok(count)
    } else {
        Err(format!("shard_count must be 1..={MAX_LOGICAL_SHARDS}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ShardBitSetStorage {
    Inline([u64; INLINE_SHARD_BITSET_WORDS]),
    Heap(Vec<u64>),
}

/// Compact bitset over shard ordinals `0..shard_count`.
///
/// Stores up to [`INLINE_SHARD_BITSET_BITS`] (`1_024`) shards inline in a fixed
/// `[u64; 16]` array and spills to a `Vec<u64>` only when `shard_count > 1_024`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardBitSet {
    storage: ShardBitSetStorage,
    shard_count: usize,
}

impl ShardBitSet {
    /// Creates an empty bitset covering shard ordinals `0..shard_count`.
    pub fn new(shard_count: usize) -> Self {
        let storage = if shard_count <= INLINE_SHARD_BITSET_BITS {
            ShardBitSetStorage::Inline([0u64; INLINE_SHARD_BITSET_WORDS])
        } else {
            ShardBitSetStorage::Heap(vec![0u64; shard_count.div_ceil(64)])
        };
        Self {
            storage,
            shard_count,
        }
    }

    /// Returns the shard ordinal capacity (`shard_count`) of this bitset.
    #[inline]
    pub fn len(&self) -> usize {
        self.shard_count
    }

    /// Returns `true` when `shard_count == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.shard_count == 0
    }

    /// Returns `true` when the bitset uses inline stack storage without heap allocation.
    #[inline]
    pub fn is_inline(&self) -> bool {
        matches!(self.storage, ShardBitSetStorage::Inline(_))
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match &self.storage {
            ShardBitSetStorage::Inline(buf) => buf,
            ShardBitSetStorage::Heap(vec) => vec,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match &mut self.storage {
            ShardBitSetStorage::Inline(buf) => buf,
            ShardBitSetStorage::Heap(vec) => vec,
        }
    }

    /// Marks `shard_idx` as present, returning `true` if it was newly inserted.
    ///
    /// Out-of-bounds indices (`shard_idx >= self.len()`) are ignored and return `false`.
    #[inline]
    pub fn insert(&mut self, shard_idx: usize) -> bool {
        if shard_idx >= self.shard_count {
            return false;
        }
        let word_idx = shard_idx >> 6;
        let bit = 1u64 << (shard_idx & 63);
        let Some(slot) = self.words_mut().get_mut(word_idx) else {
            return false;
        };
        let fresh = (*slot & bit) == 0;
        *slot |= bit;
        fresh
    }

    /// Returns `true` if `shard_idx` is in bounds and marked present.
    #[inline]
    pub fn contains(&self, shard_idx: usize) -> bool {
        if shard_idx >= self.shard_count {
            return false;
        }
        let word_idx = shard_idx >> 6;
        let bit = 1u64 << (shard_idx & 63);
        self.words()
            .get(word_idx)
            .is_some_and(|word| (*word & bit) != 0)
    }

    /// Returns the number of set shard bits across active words.
    pub fn count_ones(&self) -> usize {
        let active_words = self.shard_count.div_ceil(64);
        self.words()[..active_words]
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Iterates over set shard ordinals in ascending order.
    pub fn iter_ones(&self) -> ShardBitSetOnes<'_> {
        let active_words = self.shard_count.div_ceil(64);
        let words = &self.words()[..active_words];
        let current_word = words.first().copied().unwrap_or(0);
        ShardBitSetOnes {
            words,
            word_idx: 0,
            current_word,
        }
    }
}

/// Ascending iterator over set shard ordinals in a [`ShardBitSet`].
#[derive(Clone, Debug)]
pub struct ShardBitSetOnes<'a> {
    words: &'a [u64],
    word_idx: usize,
    current_word: u64,
}

impl Iterator for ShardBitSetOnes<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.current_word == 0 {
            let next_idx = self.word_idx.checked_add(1)?;
            if next_idx >= self.words.len() {
                self.word_idx = self.words.len();
                return None;
            }
            self.word_idx = next_idx;
            self.current_word = self.words[next_idx];
        }
        let bit_offset = self.current_word.trailing_zeros() as usize;
        self.current_word &= self.current_word - 1;
        Some((self.word_idx << 6) | bit_offset)
    }
}

impl std::iter::FusedIterator for ShardBitSetOnes<'_> {}

/// Key-to-shard routing strategy for sharded logical indexes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardRouting {
    /// Uniform SHA-256 hash over the entire document key.
    #[default]
    KeyHash,
    /// Prefix-delimited hash-tag affinity (`ht_<tag>__<key>`) or direct shard ordinal
    /// (`s<N>__<key>`), falling back to `KeyHash`.
    HashTag,
}

impl ShardRouting {
    /// Returns true when the default uniform `KeyHash` routing strategy is configured.
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::KeyHash)
    }
}

fn sha256_prefix_u64(input: &[u8]) -> u64 {
    let digest = Sha256::digest(input);
    u64::from_le_bytes(digest[..8].try_into().expect("sha256 has 32 bytes"))
}

fn sha256_prefix_mod(input: &[u8], count: usize) -> usize {
    if count <= 1 {
        return 0;
    }
    (sha256_prefix_u64(input) % (count as u64)) as usize
}

fn parse_direct_shard_pin(key: &str, shard_count: usize) -> Option<usize> {
    let (prefix, rest) = key.split_once("__")?;
    if rest.is_empty() {
        return None;
    }
    let num = prefix.strip_prefix('s')?;
    if num.is_empty()
        || !num.bytes().all(|b| b.is_ascii_digit())
        || (num != "0" && num.starts_with('0'))
    {
        return None;
    }
    let ord = num.parse::<usize>().ok()?;
    (ord < shard_count).then_some(ord)
}

fn hash_key_bytes_for_routing(key: &str, routing: ShardRouting) -> &[u8] {
    if routing == ShardRouting::HashTag
        && let Some((prefix, rest)) = key.split_once("__")
        && !rest.is_empty()
        && let Some(tag) = prefix.strip_prefix("ht_")
        && !tag.is_empty()
    {
        return tag.as_bytes();
    }
    key.as_bytes()
}

/// Deterministically maps a document `key` to a shard ordinal in `0..shard_count`.
pub fn shard_for_key(key: &str, shard_count: usize) -> usize {
    sha256_prefix_mod(key.as_bytes(), shard_count)
}

/// Deterministically maps raw `key` bytes to a shard ordinal in `0..shard_count`.
pub fn shard_for_key_bytes(key: &[u8], shard_count: usize) -> usize {
    sha256_prefix_mod(key, shard_count)
}

/// Deterministically maps `key` to a shard ordinal in `0..shard_count` using `routing`.
pub fn shard_for_key_with_routing(key: &str, shard_count: usize, routing: ShardRouting) -> usize {
    if shard_count <= 1 {
        return 0;
    }
    if routing == ShardRouting::HashTag
        && let Some(ord) = parse_direct_shard_pin(key, shard_count)
    {
        return ord;
    }
    sha256_prefix_mod(hash_key_bytes_for_routing(key, routing), shard_count)
}

/// Derives a bounded 64-char hex idempotency token for per-shard conditional writes.
pub fn shard_idempotency_token(write_id: &str, shard_index: usize) -> String {
    let digest =
        Sha256::digest(format!("s3search-shard-write:{write_id}:{shard_index}").as_bytes());
    crate::encode_hex_lower(&digest)
}

/// Deterministically maps a physical `index_id` to a striped bucket ordinal in `0..bucket_count`.
pub fn bucket_index_for_index(index_id: &str, bucket_count: usize) -> usize {
    sha256_prefix_mod(index_id.as_bytes(), bucket_count)
}

/// Versioned indirection table mapping power-of-two virtual partitions to physical shards.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VirtualPartitionMap {
    map_version: u64,
    shard_count: usize,
    pin_shard_count: usize,
    routing: ShardRouting,
    owners: Vec<u16>,
}

impl<'de> serde::Deserialize<'de> for VirtualPartitionMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            MapVersion,
            ShardCount,
            PinShardCount,
            Routing,
            Owners,
            #[serde(other)]
            Ignore,
        }

        struct BoundedOwnersSeed;

        impl<'de> serde::de::DeserializeSeed<'de> for BoundedOwnersSeed {
            type Value = Vec<u16>;

            fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct OwnersVisitor;

                impl<'de> serde::de::Visitor<'de> for OwnersVisitor {
                    type Value = Vec<u16>;

                    fn expecting(
                        &self,
                        formatter: &mut std::fmt::Formatter<'_>,
                    ) -> std::fmt::Result {
                        write!(
                            formatter,
                            "a sequence of at most {MAX_VIRTUAL_PARTITIONS} virtual partition owners"
                        )
                    }

                    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
                    where
                        A: serde::de::SeqAccess<'de>,
                    {
                        let capacity = seq
                            .size_hint()
                            .map_or(0, |hint| hint.min(MAX_VIRTUAL_PARTITIONS));
                        let mut owners = Vec::with_capacity(capacity);
                        while let Some(owner) = seq.next_element::<u16>()? {
                            if owners.len() >= MAX_VIRTUAL_PARTITIONS {
                                return Err(serde::de::Error::custom(format!(
                                    "virtual_partitions exceeds maximum {MAX_VIRTUAL_PARTITIONS}"
                                )));
                            }
                            owners.push(owner);
                        }
                        Ok(owners)
                    }
                }

                deserializer.deserialize_seq(OwnersVisitor)
            }
        }

        struct VirtualPartitionMapVisitor;

        impl<'de> serde::de::Visitor<'de> for VirtualPartitionMapVisitor {
            type Value = VirtualPartitionMap;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("struct VirtualPartitionMap")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let map_version = seq
                    .next_element::<u64>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let shard_count = seq
                    .next_element::<usize>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                validate_logical_shard_count(shard_count).map_err(serde::de::Error::custom)?;
                let pin_shard_count = seq
                    .next_element::<usize>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                let routing = seq
                    .next_element::<ShardRouting>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(3, &self))?;
                let owners = seq
                    .next_element_seed(BoundedOwnersSeed)?
                    .ok_or_else(|| serde::de::Error::invalid_length(4, &self))?;
                VirtualPartitionMap::from_parts(
                    map_version,
                    shard_count,
                    pin_shard_count,
                    routing,
                    owners,
                )
                .map_err(serde::de::Error::custom)
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut map_version = None;
                let mut shard_count = None;
                let mut pin_shard_count = None;
                let mut routing = None;
                let mut owners = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::MapVersion => {
                            if map_version.is_some() {
                                return Err(serde::de::Error::duplicate_field("map_version"));
                            }
                            map_version = Some(map.next_value()?);
                        }
                        Field::ShardCount => {
                            if shard_count.is_some() {
                                return Err(serde::de::Error::duplicate_field("shard_count"));
                            }
                            let value = map.next_value()?;
                            validate_logical_shard_count(value)
                                .map_err(serde::de::Error::custom)?;
                            shard_count = Some(value);
                        }
                        Field::PinShardCount => {
                            if pin_shard_count.is_some() {
                                return Err(serde::de::Error::duplicate_field("pin_shard_count"));
                            }
                            pin_shard_count = Some(map.next_value()?);
                        }
                        Field::Routing => {
                            if routing.is_some() {
                                return Err(serde::de::Error::duplicate_field("routing"));
                            }
                            routing = Some(map.next_value()?);
                        }
                        Field::Owners => {
                            if owners.is_some() {
                                return Err(serde::de::Error::duplicate_field("owners"));
                            }
                            owners = Some(map.next_value_seed(BoundedOwnersSeed)?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }

                let map_version =
                    map_version.ok_or_else(|| serde::de::Error::missing_field("map_version"))?;
                let shard_count =
                    shard_count.ok_or_else(|| serde::de::Error::missing_field("shard_count"))?;
                let pin_shard_count = pin_shard_count
                    .ok_or_else(|| serde::de::Error::missing_field("pin_shard_count"))?;
                let routing = routing.ok_or_else(|| serde::de::Error::missing_field("routing"))?;
                let owners = owners.ok_or_else(|| serde::de::Error::missing_field("owners"))?;

                VirtualPartitionMap::from_parts(
                    map_version,
                    shard_count,
                    pin_shard_count,
                    routing,
                    owners,
                )
                .map_err(serde::de::Error::custom)
            }
        }

        const FIELDS: &[&str] = &[
            "map_version",
            "shard_count",
            "pin_shard_count",
            "routing",
            "owners",
        ];
        deserializer.deserialize_struct("VirtualPartitionMap", FIELDS, VirtualPartitionMapVisitor)
    }
}

/// Single virtual-partition ownership reassignment in a rebalance plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionMove {
    pub virtual_partition: u16,
    pub from_shard: u16,
    pub to_shard: u16,
}

/// Target partition map and explicit partition moves produced by a rebalance planner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RebalancePlan {
    next_map: VirtualPartitionMap,
    moves: Vec<PartitionMove>,
}

impl<'de> serde::Deserialize<'de> for RebalancePlan {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            NextMap,
            Moves,
            #[serde(other)]
            Ignore,
        }

        struct BoundedMovesSeed;

        impl<'de> serde::de::DeserializeSeed<'de> for BoundedMovesSeed {
            type Value = Vec<PartitionMove>;

            fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct MovesVisitor;

                impl<'de> serde::de::Visitor<'de> for MovesVisitor {
                    type Value = Vec<PartitionMove>;

                    fn expecting(
                        &self,
                        formatter: &mut std::fmt::Formatter<'_>,
                    ) -> std::fmt::Result {
                        write!(
                            formatter,
                            "a sequence of at most {MAX_VIRTUAL_PARTITIONS} partition moves"
                        )
                    }

                    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
                    where
                        A: serde::de::SeqAccess<'de>,
                    {
                        let capacity = seq
                            .size_hint()
                            .map_or(0, |hint| hint.min(MAX_VIRTUAL_PARTITIONS));
                        let mut moves = Vec::with_capacity(capacity);
                        while let Some(mv) = seq.next_element::<PartitionMove>()? {
                            if moves.len() >= MAX_VIRTUAL_PARTITIONS {
                                return Err(serde::de::Error::custom(format!(
                                    "rebalance plan moves exceed maximum {MAX_VIRTUAL_PARTITIONS}"
                                )));
                            }
                            moves.push(mv);
                        }
                        Ok(moves)
                    }
                }

                deserializer.deserialize_seq(MovesVisitor)
            }
        }

        struct RebalancePlanVisitor;

        impl<'de> serde::de::Visitor<'de> for RebalancePlanVisitor {
            type Value = RebalancePlan;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("struct RebalancePlan")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let next_map = seq
                    .next_element::<VirtualPartitionMap>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let moves = seq
                    .next_element_seed(BoundedMovesSeed)?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                RebalancePlan::from_parts(next_map, moves).map_err(serde::de::Error::custom)
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut next_map = None;
                let mut moves = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::NextMap => {
                            if next_map.is_some() {
                                return Err(serde::de::Error::duplicate_field("next_map"));
                            }
                            next_map = Some(map.next_value()?);
                        }
                        Field::Moves => {
                            if moves.is_some() {
                                return Err(serde::de::Error::duplicate_field("moves"));
                            }
                            moves = Some(map.next_value_seed(BoundedMovesSeed)?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }

                let next_map =
                    next_map.ok_or_else(|| serde::de::Error::missing_field("next_map"))?;
                let moves = moves.ok_or_else(|| serde::de::Error::missing_field("moves"))?;

                RebalancePlan::from_parts(next_map, moves).map_err(serde::de::Error::custom)
            }
        }

        const FIELDS: &[&str] = &["next_map", "moves"];
        deserializer.deserialize_struct("RebalancePlan", FIELDS, RebalancePlanVisitor)
    }
}

fn validate_rebalance_plan_parts(
    next_map: &VirtualPartitionMap,
    moves: &[PartitionMove],
) -> Result<(), String> {
    next_map.validate()?;
    let vp_count = next_map.owners().len();
    if moves.len() > vp_count {
        return Err(format!(
            "rebalance plan move count ({}) exceeds virtual partition count ({vp_count})",
            moves.len()
        ));
    }

    let mut seen = vec![false; vp_count];
    for &mv in moves {
        let vp = usize::from(mv.virtual_partition);
        if vp >= vp_count {
            return Err(format!(
                "partition move virtual_partition {vp} out of range 0..{vp_count}"
            ));
        }
        if seen[vp] {
            return Err(format!(
                "duplicate partition move for virtual_partition {vp}"
            ));
        }
        seen[vp] = true;

        if mv.from_shard == mv.to_shard {
            return Err(format!(
                "partition move for virtual_partition {vp} has identical from_shard and to_shard ({})",
                mv.from_shard
            ));
        }
        if usize::from(mv.from_shard) >= MAX_LOGICAL_SHARDS {
            return Err(format!(
                "partition move virtual_partition {vp} from_shard {} exceeds MAX_LOGICAL_SHARDS ({MAX_LOGICAL_SHARDS})",
                mv.from_shard
            ));
        }
        if usize::from(mv.to_shard) >= next_map.shard_count() {
            return Err(format!(
                "partition move virtual_partition {vp} to_shard {} exceeds next_map shard_count ({})",
                mv.to_shard,
                next_map.shard_count()
            ));
        }
        if next_map.owners()[vp] != mv.to_shard {
            return Err(format!(
                "partition move virtual_partition {vp} to_shard {} disagrees with next_map owner {}",
                mv.to_shard,
                next_map.owners()[vp]
            ));
        }
    }
    Ok(())
}

impl RebalancePlan {
    /// Validates and constructs a [`RebalancePlan`] from its target map and move list.
    pub fn from_parts(
        next_map: VirtualPartitionMap,
        moves: Vec<PartitionMove>,
    ) -> Result<Self, String> {
        validate_rebalance_plan_parts(&next_map, &moves)?;
        Ok(Self { next_map, moves })
    }

    /// Returns the target virtual partition map after applying this rebalance plan.
    pub fn next_map(&self) -> &VirtualPartitionMap {
        &self.next_map
    }

    /// Returns the explicit virtual-partition ownership transitions in this plan.
    pub fn moves(&self) -> &[PartitionMove] {
        &self.moves
    }

    /// Validates internal invariants of `next_map` and `moves`.
    pub fn validate(&self) -> Result<(), String> {
        validate_rebalance_plan_parts(&self.next_map, &self.moves)
    }

    /// Validates this plan and verifies that `moves` matches `source.diff(&self.next_map)`.
    pub fn validate_against(&self, source: &VirtualPartitionMap) -> Result<(), String> {
        self.validate()?;
        let expected_moves = source.diff(&self.next_map)?;
        if self.moves != expected_moves {
            return Err(format!(
                "rebalance plan moves do not match source-to-next diff (plan has {} move(s), diff has {} move(s))",
                self.moves.len(),
                expected_moves.len()
            ));
        }
        Ok(())
    }
}

fn validate_virtual_partition_count(virtual_partitions: usize) -> Result<(), String> {
    if virtual_partitions.is_power_of_two()
        && (1..=MAX_VIRTUAL_PARTITIONS).contains(&virtual_partitions)
    {
        Ok(())
    } else {
        Err(format!(
            "virtual_partitions must be a power of two in 1..={MAX_VIRTUAL_PARTITIONS}"
        ))
    }
}

fn validate_parts(
    map_version: u64,
    shard_count: usize,
    pin_shard_count: usize,
    owners: &[u16],
) -> Result<(), String> {
    if map_version == 0 {
        return Err("virtual partition map_version must be >= 1".into());
    }
    validate_logical_shard_count(shard_count)?;
    if !(1..=shard_count).contains(&pin_shard_count) {
        return Err(format!(
            "virtual partition pin_shard_count ({pin_shard_count}) must be 1..={shard_count}"
        ));
    }
    validate_virtual_partition_count(owners.len())?;
    for (vp, &owner) in owners.iter().enumerate() {
        if usize::from(owner) >= shard_count {
            return Err(format!(
                "virtual partition {vp} owner {owner} exceeds shard_count {shard_count}"
            ));
        }
    }
    Ok(())
}

impl VirtualPartitionMap {
    /// Builds an initial version-1 map assigning virtual partitions round-robin across shards.
    pub fn uniform(
        shard_count: usize,
        virtual_partitions: usize,
        routing: ShardRouting,
    ) -> Result<Self, String> {
        validate_logical_shard_count(shard_count)?;
        validate_virtual_partition_count(virtual_partitions)?;
        let owners = (0..virtual_partitions)
            .map(|vp| (vp % shard_count) as u16)
            .collect();
        Ok(Self {
            map_version: 1,
            shard_count,
            pin_shard_count: shard_count,
            routing,
            owners,
        })
    }

    /// Validates all bounds and invariants before constructing a [`VirtualPartitionMap`].
    pub fn from_parts(
        map_version: u64,
        shard_count: usize,
        pin_shard_count: usize,
        routing: ShardRouting,
        owners: Vec<u16>,
    ) -> Result<Self, String> {
        validate_parts(map_version, shard_count, pin_shard_count, &owners)?;
        Ok(Self {
            map_version,
            shard_count,
            pin_shard_count,
            routing,
            owners,
        })
    }

    /// Returns the monotonic version of this virtual partition map.
    pub const fn map_version(&self) -> u64 {
        self.map_version
    }

    /// Returns the physical shard count covered by this map.
    pub const fn shard_count(&self) -> usize {
        self.shard_count
    }

    /// Returns the direct-pin shard ceiling (`s<N>__` with `N < pin_shard_count`).
    pub const fn pin_shard_count(&self) -> usize {
        self.pin_shard_count
    }

    /// Returns the key-to-partition routing strategy.
    pub const fn routing(&self) -> ShardRouting {
        self.routing
    }

    /// Returns the slice mapping each virtual partition ordinal to its physical shard.
    pub fn owners(&self) -> &[u16] {
        &self.owners
    }

    /// Validates version, shard count, pin shard count, power-of-two partition table size,
    /// and owner bounds.
    pub fn validate(&self) -> Result<(), String> {
        validate_parts(
            self.map_version,
            self.shard_count,
            self.pin_shard_count,
            &self.owners,
        )
    }

    /// Deterministically maps `key` to its virtual partition ordinal using SHA-256 bitmasking.
    pub fn virtual_partition_for_key(&self, key: &str) -> usize {
        if self.owners.len() <= 1 {
            return 0;
        }
        let prefix = sha256_prefix_u64(hash_key_bytes_for_routing(key, self.routing));
        (prefix & ((self.owners.len() as u64) - 1)) as usize
    }

    /// Maps `key` to a physical shard ordinal, honoring explicit `s<N>__` pins under `HashTag`
    /// only when `N < self.pin_shard_count`.
    pub fn shard_for_key(&self, key: &str) -> usize {
        if self.shard_count <= 1 {
            return 0;
        }
        if self.routing == ShardRouting::HashTag
            && let Some(ord) = parse_direct_shard_pin(key, self.pin_shard_count)
        {
            return ord;
        }
        usize::from(self.owners[self.virtual_partition_for_key(key)])
    }

    fn shard_partition_counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.shard_count];
        for &owner in &self.owners {
            counts[usize::from(owner)] += 1;
        }
        counts
    }

    fn build_rebalance_plan(
        &self,
        target_shard_count: usize,
        target_counts: &[usize],
    ) -> Result<RebalancePlan, String> {
        let next_version = self
            .map_version
            .checked_add(1)
            .ok_or_else(|| "virtual partition map_version overflow".to_string())?;

        let mut next_owners = self.owners.clone();
        let mut assigned_counts = vec![0usize; target_shard_count];
        let mut donated_vps = Vec::new();
        for (vp, &owner) in self.owners.iter().enumerate() {
            let shard = usize::from(owner);
            if shard < target_shard_count && assigned_counts[shard] < target_counts[shard] {
                assigned_counts[shard] += 1;
            } else {
                donated_vps.push(vp);
            }
        }

        let mut receiver_cursor = 0usize;
        let mut moves = Vec::with_capacity(donated_vps.len());
        for vp in donated_vps {
            while assigned_counts[receiver_cursor] >= target_counts[receiver_cursor] {
                receiver_cursor += 1;
            }
            let from_shard = self.owners[vp];
            let to_shard = receiver_cursor as u16;
            next_owners[vp] = to_shard;
            assigned_counts[receiver_cursor] += 1;
            moves.push(PartitionMove {
                virtual_partition: vp as u16,
                from_shard,
                to_shard,
            });
        }

        RebalancePlan::from_parts(
            VirtualPartitionMap {
                map_version: next_version,
                shard_count: target_shard_count,
                pin_shard_count: self.pin_shard_count,
                routing: self.routing,
                owners: next_owners,
            },
            moves,
        )
    }

    /// Plans an expansion to `target_shard_count`, moving partitions only from existing shards
    /// onto newly added shards `self.shard_count..target_shard_count`.
    ///
    /// Returns an error if post-split skew on the current map prevents zero-churn expansion
    /// from reaching `max_load - min_load <= 1`; callers should use [`Self::plan_rebalance_balanced`]
    /// in that case.
    pub fn plan_expand(&self, target_shard_count: usize) -> Result<RebalancePlan, String> {
        self.validate()?;
        if target_shard_count <= self.shard_count || target_shard_count > MAX_LOGICAL_SHARDS {
            return Err(format!(
                "target_shard_count must be {}..={MAX_LOGICAL_SHARDS}",
                self.shard_count + 1
            ));
        }

        let total_vps = self.owners.len();
        let cur_counts = self.shard_partition_counts();

        // Water-fill targets across 0..target_shard_count while capping existing shards at their
        // current count so zero partitions move between existing shards.
        let mut target_counts = vec![0usize; target_shard_count];
        let mut assigned = 0usize;
        while assigned < total_vps {
            for (shard, target_count) in target_counts.iter_mut().enumerate() {
                if assigned == total_vps {
                    break;
                }
                if shard < self.shard_count && *target_count >= cur_counts[shard] {
                    continue;
                }
                *target_count += 1;
                assigned += 1;
            }
        }

        let min_load = *target_counts.iter().min().unwrap_or(&0);
        let max_load = *target_counts.iter().max().unwrap_or(&0);
        if max_load - min_load > 1 {
            return Err(format!(
                "zero-churn plan_expand to {target_shard_count} shards cannot balance post-split partition skew (min_load={min_load}, max_load={max_load}); use plan_rebalance_balanced instead"
            ));
        }

        self.build_rebalance_plan(target_shard_count, &target_counts)
    }

    /// Plans a balanced rebalance to `target_shard_count`, permitting bounded existing-shard
    /// donations so `max_load - min_load <= 1` across all target shards while minimizing moved
    /// virtual partitions.
    pub fn plan_rebalance_balanced(
        &self,
        target_shard_count: usize,
    ) -> Result<RebalancePlan, String> {
        self.validate()?;
        validate_logical_shard_count(target_shard_count)?;
        if target_shard_count < self.pin_shard_count {
            return Err(format!(
                "target_shard_count ({target_shard_count}) must be >= pin_shard_count ({})",
                self.pin_shard_count
            ));
        }

        let cur_counts = self.shard_partition_counts();
        let total_vps = self.owners.len();
        let base = total_vps / target_shard_count;
        let extra = total_vps % target_shard_count;

        let mut target_counts = vec![base; target_shard_count];
        let mut remaining_extra = extra;

        // First award `base + 1` to existing shards holding at least `base + 1` partitions so
        // they keep one more existing partition and minimize total moves.
        for shard in 0..self.shard_count.min(target_shard_count) {
            if remaining_extra == 0 {
                break;
            }
            if cur_counts[shard] > base {
                target_counts[shard] += 1;
                remaining_extra -= 1;
            }
        }
        for target_count in &mut target_counts {
            if remaining_extra == 0 {
                break;
            }
            if *target_count == base {
                *target_count += 1;
                remaining_extra -= 1;
            }
        }

        self.build_rebalance_plan(target_shard_count, &target_counts)
    }

    /// Plans a targeted split of `hot_shard` onto one new shard (`self.shard_count`), moving
    /// half of `hot_shard`'s partitions and leaving all other shards untouched.
    pub fn plan_hot_shard_split(
        &self,
        hot_shard: usize,
        new_shard_count: usize,
    ) -> Result<RebalancePlan, String> {
        self.validate()?;
        if hot_shard >= self.shard_count {
            return Err(format!(
                "hot_shard {hot_shard} out of range for shard_count {}",
                self.shard_count
            ));
        }
        if new_shard_count != self.shard_count + 1 || new_shard_count > MAX_LOGICAL_SHARDS {
            return Err(format!(
                "new_shard_count must equal {} and be <= {MAX_LOGICAL_SHARDS}",
                self.shard_count + 1
            ));
        }
        let next_version = self
            .map_version
            .checked_add(1)
            .ok_or_else(|| "virtual partition map_version overflow".to_string())?;

        let hot_partitions: Vec<usize> = self
            .owners
            .iter()
            .enumerate()
            .filter_map(|(vp, &owner)| (usize::from(owner) == hot_shard).then_some(vp))
            .collect();
        if hot_partitions.len() < 2 {
            return Err(format!(
                "hot_shard {hot_shard} owns {} virtual partition(s); at least 2 required to split",
                hot_partitions.len()
            ));
        }

        let move_count = hot_partitions.len() / 2;
        let to_shard = self.shard_count as u16;
        let from_shard = hot_shard as u16;
        let mut next_owners = self.owners.clone();
        let mut moves = Vec::with_capacity(move_count);
        for &vp in &hot_partitions[hot_partitions.len() - move_count..] {
            next_owners[vp] = to_shard;
            moves.push(PartitionMove {
                virtual_partition: vp as u16,
                from_shard,
                to_shard,
            });
        }

        RebalancePlan::from_parts(
            VirtualPartitionMap {
                map_version: next_version,
                shard_count: new_shard_count,
                pin_shard_count: self.pin_shard_count,
                routing: self.routing,
                owners: next_owners,
            },
            moves,
        )
    }

    /// Returns the sorted list of partition ownership changes from `self` to `next`.
    pub fn diff(&self, next: &VirtualPartitionMap) -> Result<Vec<PartitionMove>, String> {
        self.validate()?;
        next.validate()?;
        if self.routing != next.routing {
            return Err(format!(
                "routing strategy mismatch: {:?} vs {:?}",
                self.routing, next.routing
            ));
        }
        if self.pin_shard_count != next.pin_shard_count {
            return Err(format!(
                "pin_shard_count mismatch: {} vs {}",
                self.pin_shard_count, next.pin_shard_count
            ));
        }
        if self.owners.len() != next.owners.len() {
            return Err(format!(
                "virtual partition count mismatch: {} vs {}",
                self.owners.len(),
                next.owners.len()
            ));
        }
        if next.map_version <= self.map_version {
            return Err(format!(
                "next map_version ({}) must be > current map_version ({})",
                next.map_version, self.map_version
            ));
        }
        let moves = self
            .owners
            .iter()
            .zip(&next.owners)
            .enumerate()
            .filter_map(|(vp, (&from_shard, &to_shard))| {
                (from_shard != to_shard).then_some(PartitionMove {
                    virtual_partition: vp as u16,
                    from_shard,
                    to_shard,
                })
            })
            .collect();
        Ok(moves)
    }
}

/// Analytical scale-layout parameters for estimating shard footprints and catalog budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaleLayoutSpec {
    pub total_vectors: u64,
    pub dimension: usize,
    pub shard_count: usize,
    pub reader_ram_bytes: u64,
    pub rerank_precision_bytes: usize,
    pub rabitq_bits: usize,
    pub average_metadata_bytes_per_vector: u64,
}

/// Analytical shard memory, storage footprint, and catalog limit evaluation output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleLayoutEstimate {
    pub vectors_per_shard: u64,
    pub padded_dimension: usize,
    pub compact_code_bytes_per_shard: u64,
    pub rerank_bytes_per_shard: u64,
    pub total_shard_bytes: u64,
    pub total_corpus_bytes: u64,
    pub warm_cache_fraction_per_reader: f64,
    pub catalog_entries_with_single_bucket: usize,
    pub exceeds_current_oss_shard_limit: bool,
    pub exceeds_tenant_catalog_budget: bool,
}

/// Fixed binary header size for 1-bit RaBitQ residual codes (`norm: f32` + `inner_corr: f32`).
pub const RABITQ_1BIT_CODE_HEADER_BYTES: usize = 2 * size_of::<f32>();

/// Fixed binary header size for 2-bit and 4-bit ExRaBitQ residual codes
/// (`version: u8` + `bits: u8` + `reserved: u16` + `norm: f32` + `dot_scale: f32`).
pub const EXRABITQ_CODE_HEADER_BYTES: usize = 12;

fn validate_supported_dimension(dimension: usize) -> Result<(), String> {
    if dimension == 0 || dimension > crate::MAX_DIMENSION {
        return Err(format!(
            "dimension must be 1..={} (got {dimension})",
            crate::MAX_DIMENSION
        ));
    }
    Ok(())
}

/// Returns the exact serialized compact residual code byte length per vector used by
/// `s3v-index` (`dim.next_power_of_two()` padded bit-planes plus the 8-byte 1-bit RaBitQ
/// header or 12-byte 2/4-bit ExRaBitQ header).
///
/// Supported dimensions follow `s3v-index::rabitq::padded_dimension` (`1..=MAX_DIMENSION`,
/// see [`crate::MAX_DIMENSION`]).
pub fn compact_vector_code_bytes(dimension: usize, code_bits: u8) -> Result<usize, String> {
    validate_supported_dimension(dimension)?;
    let header_bytes = match code_bits {
        1 => RABITQ_1BIT_CODE_HEADER_BYTES,
        2 | 4 => EXRABITQ_CODE_HEADER_BYTES,
        _ => return Err("rabitq_bits must be 1, 2, or 4".into()),
    };
    let padded_dimension = dimension
        .checked_next_power_of_two()
        .ok_or_else(|| "padded_dimension overflow".to_string())?;
    let plane_bytes = padded_dimension.div_ceil(8);
    let payload_bytes = plane_bytes
        .checked_mul(usize::from(code_bits))
        .ok_or_else(|| "compact_code_bytes_per_vector overflow".to_string())?;
    header_bytes
        .checked_add(payload_bytes)
        .ok_or_else(|| "compact_code_bytes_per_vector overflow".to_string())
}

/// Estimates per-shard and total corpus sizes alongside OSS shard and tenant catalog limits.
///
/// Supported dimensions are `1..=MAX_DIMENSION` (see [`crate::MAX_DIMENSION`], matching
/// [`compact_vector_code_bytes`] and `s3v-index::rabitq::padded_dimension`). Compact candidate
/// code footprints use the exact serialized per-vector code size from
/// [`compact_vector_code_bytes`] (`dimension.next_power_of_two()` padded bit-planes plus the
/// 8-byte 1-bit RaBitQ header or 12-byte 2/4-bit ExRaBitQ header, excluding page-level framing
/// and key/identity overhead). Full-precision rerank footprints include
/// `average_metadata_bytes_per_vector`.
pub fn estimate_scale_layout(spec: &ScaleLayoutSpec) -> Result<ScaleLayoutEstimate, String> {
    if spec.total_vectors == 0 {
        return Err("total_vectors must be >= 1".into());
    }
    validate_supported_dimension(spec.dimension)?;
    if spec.shard_count == 0 {
        return Err("shard_count must be >= 1".into());
    }
    if !matches!(spec.rerank_precision_bytes, 2 | 4) {
        return Err("rerank_precision_bytes must be 2 (F16) or 4 (F32)".into());
    }
    let code_bits =
        u8::try_from(spec.rabitq_bits).map_err(|_| "rabitq_bits must be 1, 2, or 4".to_string())?;
    let compact_code_bytes_per_vector =
        compact_vector_code_bytes(spec.dimension, code_bits)? as u128;
    let padded_dimension = spec
        .dimension
        .checked_next_power_of_two()
        .ok_or_else(|| "padded_dimension overflow".to_string())?;
    let vectors_per_shard = spec.total_vectors.div_ceil(spec.shard_count as u64);

    let rerank_bytes_per_vector = (spec.dimension as u128)
        .checked_mul(spec.rerank_precision_bytes as u128)
        .and_then(|bytes| bytes.checked_add(spec.average_metadata_bytes_per_vector as u128))
        .ok_or_else(|| "rerank_bytes_per_vector overflow".to_string())?;

    let compact_code_bytes_per_shard_u128 = (vectors_per_shard as u128)
        .checked_mul(compact_code_bytes_per_vector)
        .ok_or_else(|| "compact_code_bytes_per_shard overflow".to_string())?;
    let rerank_bytes_per_shard_u128 = (vectors_per_shard as u128)
        .checked_mul(rerank_bytes_per_vector)
        .ok_or_else(|| "rerank_bytes_per_shard overflow".to_string())?;
    let total_shard_bytes_u128 = compact_code_bytes_per_shard_u128
        .checked_add(rerank_bytes_per_shard_u128)
        .ok_or_else(|| "total_shard_bytes overflow".to_string())?;
    let total_corpus_bytes_u128 = compact_code_bytes_per_vector
        .checked_add(rerank_bytes_per_vector)
        .and_then(|per_vec| (spec.total_vectors as u128).checked_mul(per_vec))
        .ok_or_else(|| "total_corpus_bytes overflow".to_string())?;

    let compact_code_bytes_per_shard = u64::try_from(compact_code_bytes_per_shard_u128)
        .map_err(|_| "compact_code_bytes_per_shard exceeds u64".to_string())?;
    let rerank_bytes_per_shard = u64::try_from(rerank_bytes_per_shard_u128)
        .map_err(|_| "rerank_bytes_per_shard exceeds u64".to_string())?;
    let total_shard_bytes = u64::try_from(total_shard_bytes_u128)
        .map_err(|_| "total_shard_bytes exceeds u64".to_string())?;
    let total_corpus_bytes = u64::try_from(total_corpus_bytes_u128)
        .map_err(|_| "total_corpus_bytes exceeds u64".to_string())?;

    let warm_cache_fraction_per_reader =
        (spec.reader_ram_bytes as f64 / total_corpus_bytes as f64).min(1.0);
    let catalog_entries_with_single_bucket = spec
        .shard_count
        .checked_add(1)
        .ok_or_else(|| "catalog_entries_with_single_bucket overflow".to_string())?;

    Ok(ScaleLayoutEstimate {
        vectors_per_shard,
        padded_dimension,
        compact_code_bytes_per_shard,
        rerank_bytes_per_shard,
        total_shard_bytes,
        total_corpus_bytes,
        warm_cache_fraction_per_reader,
        catalog_entries_with_single_bucket,
        exceeds_current_oss_shard_limit: spec.shard_count > MAX_LOGICAL_SHARDS,
        exceeds_tenant_catalog_budget: catalog_entries_with_single_bucket
            > TENANT_CATALOG_RESOURCE_LIMIT,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_logical_shards_matches_contract() {
        assert_eq!(MAX_LOGICAL_SHARDS, 4096);
    }

    #[test]
    fn validate_logical_shard_count_enforces_exact_boundaries() {
        let expected_err = format!("shard_count must be 1..={MAX_LOGICAL_SHARDS}");
        assert_eq!(expected_err, INVALID_LOGICAL_SHARD_COUNT_MESSAGE);
        for invalid in [0usize, 4097, usize::MAX] {
            let err = validate_logical_shard_count(invalid).unwrap_err();
            assert_eq!(err, expected_err, "invalid shard_count={invalid}");
        }
        for valid in [
            1usize, 511, 512, 513, 768, 1023, 1024, 1025, 2048, 4095, 4096,
        ] {
            assert_eq!(
                validate_logical_shard_count(valid).unwrap(),
                valid,
                "valid shard_count={valid}"
            );
        }
    }

    #[test]
    fn shard_for_key_is_deterministic_handles_unit_and_distributes_across_shards() {
        assert_eq!(shard_for_key("doc-alpha", 0), 0);
        assert_eq!(shard_for_key("doc-alpha", 1), 0);
        assert_eq!(
            shard_for_key("doc-alpha", 16),
            shard_for_key("doc-alpha", 16)
        );

        for shard_count in [8_usize, 16, MAX_LOGICAL_SHARDS] {
            let mut counts = vec![0_usize; shard_count];
            let total_keys = shard_count * 64;
            for i in 0..total_keys {
                let key = format!("synthetic-key-{i:06}");
                let shard = shard_for_key(&key, shard_count);
                assert!(shard < shard_count);
                counts[shard] += 1;
            }
            for (shard, &count) in counts.iter().enumerate() {
                assert!(
                    count > 0,
                    "shard {shard}/{shard_count} received 0 keys out of {total_keys}"
                );
            }
        }
    }

    #[test]
    fn shard_idempotency_token_is_deterministic_valid_hex_and_distinct() {
        let tok0 = shard_idempotency_token("req-1234", 0);
        let tok1 = shard_idempotency_token("req-1234", 1);
        let other = shard_idempotency_token("req-1235", 0);
        assert_eq!(tok0, shard_idempotency_token("req-1234", 0));
        assert_ne!(tok0, tok1);
        assert_ne!(tok0, other);
        for tok in [&tok0, &tok1, &other] {
            assert_eq!(tok.len(), 64);
            assert!(
                tok.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "token must be lowercase hex: {tok}"
            );
        }
    }

    #[test]
    fn bucket_index_for_index_is_deterministic_and_bounded() {
        assert_eq!(bucket_index_for_index("idx-001", 0), 0);
        assert_eq!(bucket_index_for_index("idx-001", 1), 0);
        let idx = "11111111111141118111111111111111";
        assert_eq!(
            bucket_index_for_index(idx, 8),
            bucket_index_for_index(idx, 8)
        );
        let mut hit = vec![false; 8];
        for i in 0..256 {
            let b = bucket_index_for_index(&format!("idx-{i:04}"), 8);
            assert!(b < 8);
            hit[b] = true;
        }
        assert!(hit.into_iter().all(|seen| seen));
    }

    #[test]
    fn shard_routing_hash_tag_handles_direct_ordinals_tags_and_fallbacks() {
        for valid_key in [
            "s0__doc",
            "s511__bulk-00000000000007ea-000000000000",
            "s1023__bulk-00000000000007ea-000000000000",
            "ht_cluster-42__alpha",
        ] {
            s3v_filter::validate_key(valid_key).expect("delimiter keys pass validate_key");
        }
        assert_eq!(
            shard_for_key_with_routing("s0__doc", 1, ShardRouting::HashTag),
            0
        );
        assert_eq!(
            shard_for_key_with_routing("s0__doc", 512, ShardRouting::HashTag),
            0
        );
        assert_eq!(
            shard_for_key_with_routing("s511__doc", 512, ShardRouting::HashTag),
            511
        );
        assert_eq!(
            shard_for_key_with_routing("s512__doc", 512, ShardRouting::HashTag),
            shard_for_key("s512__doc", 512)
        );
        assert_eq!(
            shard_for_key_with_routing("s512__doc", 1024, ShardRouting::HashTag),
            512
        );
        assert_eq!(
            shard_for_key_with_routing("s1023__doc", 1024, ShardRouting::HashTag),
            1023
        );
        assert_eq!(
            shard_for_key_with_routing("s1024__doc", 1024, ShardRouting::HashTag),
            shard_for_key("s1024__doc", 1024)
        );
        assert_eq!(
            shard_for_key_with_routing("s01__doc", 512, ShardRouting::HashTag),
            shard_for_key("s01__doc", 512)
        );
        assert_eq!(
            shard_for_key_with_routing("s0__", 512, ShardRouting::HashTag),
            shard_for_key("s0__", 512)
        );
        assert_eq!(
            shard_for_key_with_routing("ht_cluster-42__alpha", 64, ShardRouting::HashTag),
            shard_for_key_with_routing("ht_cluster-42__beta", 64, ShardRouting::HashTag)
        );
        assert_eq!(
            shard_for_key_with_routing("ht_cluster-42__alpha", 64, ShardRouting::HashTag),
            shard_for_key("cluster-42", 64)
        );
        assert_eq!(
            shard_for_key_with_routing("ht___untagged", 64, ShardRouting::HashTag),
            shard_for_key("ht___untagged", 64)
        );
        assert_eq!(
            shard_for_key_with_routing("ht_tag__", 64, ShardRouting::HashTag),
            shard_for_key("ht_tag__", 64)
        );
        assert_eq!(
            shard_for_key_with_routing("plain-key", 64, ShardRouting::HashTag),
            shard_for_key("plain-key", 64)
        );
        assert_eq!(
            shard_for_key_with_routing("s12__doc", 64, ShardRouting::KeyHash),
            shard_for_key("s12__doc", 64)
        );
        assert_eq!(
            shard_for_key_bytes(b"doc-bytes", 32),
            shard_for_key("doc-bytes", 32)
        );
        assert_eq!(
            serde_json::to_string(&ShardRouting::HashTag).unwrap(),
            "\"hash_tag\""
        );
        assert_eq!(
            serde_json::from_str::<ShardRouting>("\"key_hash\"").unwrap(),
            ShardRouting::KeyHash
        );
    }

    #[test]
    fn pre_existing_256_and_512_shard_mappings_remain_unchanged() {
        for (key, s256, s512, s1024) in [
            ("doc-alpha", 16usize, 272usize, 272usize),
            ("doc-beta", 134, 134, 646),
            ("user-42", 109, 365, 365),
            ("cluster-99", 55, 55, 567),
        ] {
            assert_eq!(shard_for_key(key, 256), s256, "key={key} shards=256");
            assert_eq!(shard_for_key(key, 512), s512, "key={key} shards=512");
            assert_eq!(shard_for_key(key, 1024), s1024, "key={key} shards=1024");
            assert_eq!(
                shard_for_key_with_routing(key, 256, ShardRouting::KeyHash),
                s256
            );
            assert_eq!(
                shard_for_key_with_routing(key, 512, ShardRouting::HashTag),
                s512
            );
        }
        assert_eq!(
            shard_for_key_with_routing("ht_cluster-99__a", 256, ShardRouting::HashTag),
            55
        );
        assert_eq!(
            shard_for_key_with_routing("ht_cluster-99__a", 512, ShardRouting::HashTag),
            55
        );
        assert_eq!(
            shard_for_key_with_routing("ht_cluster-99__a", 1024, ShardRouting::HashTag),
            567
        );
    }

    #[test]
    fn virtual_partition_map_validation_enforces_exact_bounds() {
        assert_eq!(MAX_VIRTUAL_PARTITIONS, 16_384);
        assert_eq!(DEFAULT_VIRTUAL_PARTITIONS, 4_096);
        assert_eq!(TENANT_CATALOG_RESOURCE_LIMIT, 12_288);

        let valid_min = VirtualPartitionMap::uniform(1, 1, ShardRouting::KeyHash).unwrap();
        valid_min.validate().unwrap();
        assert_eq!(valid_min.map_version(), 1);
        assert_eq!(valid_min.shard_count(), 1);
        assert_eq!(valid_min.pin_shard_count(), 1);
        assert_eq!(valid_min.routing(), ShardRouting::KeyHash);
        assert_eq!(valid_min.owners(), &[0]);

        let valid_max = VirtualPartitionMap::uniform(
            MAX_LOGICAL_SHARDS,
            MAX_VIRTUAL_PARTITIONS,
            ShardRouting::HashTag,
        )
        .unwrap();
        valid_max.validate().unwrap();
        assert_eq!(valid_max.shard_count(), MAX_LOGICAL_SHARDS);
        assert_eq!(valid_max.pin_shard_count(), MAX_LOGICAL_SHARDS);
        assert_eq!(valid_max.routing(), ShardRouting::HashTag);
        assert_eq!(valid_max.owners().len(), MAX_VIRTUAL_PARTITIONS);

        assert!(VirtualPartitionMap::uniform(0, 16, ShardRouting::KeyHash).is_err());
        assert!(VirtualPartitionMap::uniform(4097, 16, ShardRouting::KeyHash).is_err());
        assert!(VirtualPartitionMap::uniform(4, 0, ShardRouting::KeyHash).is_err());
        assert!(VirtualPartitionMap::uniform(4, 3, ShardRouting::KeyHash).is_err());
        assert!(VirtualPartitionMap::uniform(4, 6, ShardRouting::KeyHash).is_err());
        assert!(
            VirtualPartitionMap::uniform(4, MAX_VIRTUAL_PARTITIONS * 2, ShardRouting::KeyHash)
                .is_err()
        );

        let constructed = VirtualPartitionMap::from_parts(
            7,
            4,
            3,
            ShardRouting::HashTag,
            vec![0, 1, 2, 3, 0, 1, 2, 3],
        )
        .unwrap();
        assert_eq!(constructed.map_version(), 7);
        assert_eq!(constructed.shard_count(), 4);
        assert_eq!(constructed.pin_shard_count(), 3);
        assert_eq!(constructed.routing(), ShardRouting::HashTag);
        assert_eq!(constructed.owners(), &[0, 1, 2, 3, 0, 1, 2, 3]);

        assert!(
            VirtualPartitionMap::from_parts(0, 4, 4, ShardRouting::KeyHash, vec![0, 1, 2, 3])
                .is_err()
        );
        assert!(
            VirtualPartitionMap::from_parts(1, 0, 1, ShardRouting::KeyHash, vec![0, 0, 0, 0])
                .is_err()
        );
        assert!(
            VirtualPartitionMap::from_parts(1, 4097, 4, ShardRouting::KeyHash, vec![0, 1, 2, 3])
                .is_err()
        );
        assert!(
            VirtualPartitionMap::from_parts(1, 4, 0, ShardRouting::KeyHash, vec![0, 1, 2, 3])
                .is_err()
        );
        assert!(
            VirtualPartitionMap::from_parts(1, 4, 5, ShardRouting::KeyHash, vec![0, 1, 2, 3])
                .is_err()
        );
        assert!(
            VirtualPartitionMap::from_parts(1, 4, 4, ShardRouting::KeyHash, vec![0, 1, 2]).is_err()
        );
        assert!(
            VirtualPartitionMap::from_parts(1, 4, 4, ShardRouting::KeyHash, vec![0, 1, 2, 4])
                .is_err()
        );
        assert!(
            VirtualPartitionMap::from_parts(
                1,
                4,
                4,
                ShardRouting::KeyHash,
                vec![0; MAX_VIRTUAL_PARTITIONS * 2],
            )
            .is_err()
        );

        let json = serde_json::to_string(&valid_min).unwrap();
        let decoded: VirtualPartitionMap = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, valid_min);

        let seq_json = "[2,4,3,\"hash_tag\",[0,1,2,3]]";
        let decoded_seq: VirtualPartitionMap = serde_json::from_str(seq_json).unwrap();
        assert_eq!(decoded_seq.map_version(), 2);
        assert_eq!(decoded_seq.shard_count(), 4);
        assert_eq!(decoded_seq.pin_shard_count(), 3);
        assert_eq!(decoded_seq.routing(), ShardRouting::HashTag);
        assert_eq!(decoded_seq.owners(), &[0, 1, 2, 3]);

        // Bounded Deserialize rejects > MAX_VIRTUAL_PARTITIONS owners before accepting oversized maps.
        let oversized_owners = vec![0u16; MAX_VIRTUAL_PARTITIONS + 1];
        let oversized_json = serde_json::json!({
            "map_version": 1,
            "shard_count": 4,
            "pin_shard_count": 4,
            "routing": "key_hash",
            "owners": oversized_owners,
        })
        .to_string();
        let err = serde_json::from_str::<VirtualPartitionMap>(&oversized_json).unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("exceeds maximum {MAX_VIRTUAL_PARTITIONS}")),
            "unexpected error: {err}"
        );

        let oversized_seq_json =
            serde_json::json!([1, 4, 4, "key_hash", vec![0u16; MAX_VIRTUAL_PARTITIONS + 1]])
                .to_string();
        assert!(serde_json::from_str::<VirtualPartitionMap>(&oversized_seq_json).is_err());

        for bad_json in [
            r#"{"map_version":0,"shard_count":4,"pin_shard_count":4,"routing":"key_hash","owners":[0,1,2,3]}"#,
            r#"{"map_version":1,"shard_count":0,"pin_shard_count":1,"routing":"key_hash","owners":[0]}"#,
            r#"{"map_version":1,"shard_count":4097,"pin_shard_count":4,"routing":"key_hash","owners":[0,1,2,3]}"#,
            r#"{"map_version":1,"shard_count":4,"pin_shard_count":0,"routing":"key_hash","owners":[0,1,2,3]}"#,
            r#"{"map_version":1,"shard_count":4,"pin_shard_count":5,"routing":"key_hash","owners":[0,1,2,3]}"#,
            r#"{"map_version":1,"shard_count":4,"pin_shard_count":4,"routing":"key_hash","owners":[0,1,2]}"#,
            r#"{"map_version":1,"shard_count":4,"pin_shard_count":4,"routing":"key_hash","owners":[0,1,2,4]}"#,
            r#"{"map_version":1,"shard_count":4,"routing":"key_hash","owners":[0,1,2,3]}"#,
            r#"{"map_version":1,"shard_count":4,"shard_count":4,"pin_shard_count":4,"routing":"key_hash","owners":[0,1,2,3]}"#,
        ] {
            assert!(
                serde_json::from_str::<VirtualPartitionMap>(bad_json).is_err(),
                "expected deserialization error for {bad_json}"
            );
        }
    }

    #[test]
    fn virtual_partition_expand_512_to_1024_eliminates_existing_shard_churn() {
        let map_512 =
            VirtualPartitionMap::uniform(512, DEFAULT_VIRTUAL_PARTITIONS, ShardRouting::KeyHash)
                .unwrap();
        let plan = map_512.plan_expand(1024).unwrap();
        plan.validate_against(&map_512).unwrap();
        assert_eq!(plan.next_map().map_version(), 2);
        assert_eq!(plan.next_map().shard_count(), 1024);

        let mut counts = vec![0usize; 1024];
        for &owner in plan.next_map().owners() {
            counts[usize::from(owner)] += 1;
        }
        let min_count = *counts.iter().min().unwrap();
        let max_count = *counts.iter().max().unwrap();
        assert!(max_count - min_count <= 1);
        assert_eq!((min_count, max_count), (4, 4));

        assert_eq!(plan.moves().len(), DEFAULT_VIRTUAL_PARTITIONS / 2);
        for mv in plan.moves() {
            assert!(usize::from(mv.from_shard) < 512);
            assert!((512..1024).contains(&usize::from(mv.to_shard)));
        }
        assert_eq!(plan.moves(), map_512.diff(plan.next_map()).unwrap());

        let total_keys = 20_000usize;
        let mut modulo_moved = 0usize;
        let mut vpm_moved = 0usize;
        let mut vpm_existing_to_existing = 0usize;
        for i in 0..total_keys {
            let key = format!("expand-key-{i:06}");
            if shard_for_key(&key, 512) != shard_for_key(&key, 1024) {
                modulo_moved += 1;
            }
            let before = map_512.shard_for_key(&key);
            let after = plan.next_map().shard_for_key(&key);
            if before != after {
                vpm_moved += 1;
                if after < 512 {
                    vpm_existing_to_existing += 1;
                }
                assert!((512..1024).contains(&after));
            }
        }
        assert_eq!(vpm_existing_to_existing, 0);
        // Modulo 512 -> 1024 keeps high bit == 0 on 50% of keys; VPM also moves ~50% ONLY to new shards.
        assert!((9_500..=10_500).contains(&modulo_moved));
        assert!((9_500..=10_500).contains(&vpm_moved));

        // Also check non-power-of-two target shard count (512 -> 768) balances within 1.
        let plan_768 = map_512.plan_expand(768).unwrap();
        plan_768.validate_against(&map_512).unwrap();
        let mut counts_768 = vec![0usize; 768];
        for &owner in plan_768.next_map().owners() {
            counts_768[usize::from(owner)] += 1;
        }
        let min_768 = *counts_768.iter().min().unwrap();
        let max_768 = *counts_768.iter().max().unwrap();
        assert!(max_768 - min_768 <= 1);
        assert!(
            plan_768
                .moves()
                .iter()
                .all(|mv| usize::from(mv.to_shard) >= 512)
        );
        assert_eq!(plan_768.moves(), map_512.diff(plan_768.next_map()).unwrap());

        assert!(map_512.plan_expand(512).is_err());
        assert!(map_512.plan_expand(4097).is_err());
        assert!(plan.next_map().diff(&map_512).is_err());
    }

    #[test]
    fn virtual_partition_hot_shard_split_isolates_moves_to_hot_shard() {
        let map_512 =
            VirtualPartitionMap::uniform(512, DEFAULT_VIRTUAL_PARTITIONS, ShardRouting::KeyHash)
                .unwrap();
        let hot_shard = 17usize;
        let plan = map_512.plan_hot_shard_split(hot_shard, 513).unwrap();
        plan.validate_against(&map_512).unwrap();
        assert_eq!(plan.next_map().map_version(), 2);
        assert_eq!(plan.next_map().shard_count(), 513);

        // Initial uniform 4096 / 512 = 8 partitions per shard; hot shard splits 8 -> 4 + 4.
        let mut counts = vec![0usize; 513];
        for &owner in plan.next_map().owners() {
            counts[usize::from(owner)] += 1;
        }
        assert_eq!(counts[hot_shard], 4);
        assert_eq!(counts[512], 4);
        for (shard, &count) in counts.iter().enumerate().take(512) {
            if shard != hot_shard {
                assert_eq!(count, 8, "cold shard {shard} changed partition count");
            }
        }

        assert_eq!(plan.moves().len(), 4);
        for mv in plan.moves() {
            assert_eq!(usize::from(mv.from_shard), hot_shard);
            assert_eq!(usize::from(mv.to_shard), 512);
        }
        assert_eq!(plan.moves(), map_512.diff(plan.next_map()).unwrap());

        let total_keys = 100_000usize;
        let mut moved_from_hot = 0usize;
        let mut moved_from_cold = 0usize;
        for i in 0..total_keys {
            let key = format!("hot-split-key-{i:06}");
            let before = map_512.shard_for_key(&key);
            let after = plan.next_map().shard_for_key(&key);
            if before != after {
                if before == hot_shard && after == 512 {
                    moved_from_hot += 1;
                } else {
                    moved_from_cold += 1;
                }
            }
        }
        assert_eq!(moved_from_cold, 0);
        // ~1/1024 of keys (~0.1% of corpus) move from hot_shard -> 512.
        assert!((50..=160).contains(&moved_from_hot));

        assert!(map_512.plan_hot_shard_split(512, 513).is_err());
        assert!(map_512.plan_hot_shard_split(0, 514).is_err());

        let single_vp_per_shard =
            VirtualPartitionMap::uniform(4, 4, ShardRouting::KeyHash).unwrap();
        assert!(single_vp_per_shard.plan_hot_shard_split(0, 5).is_err());

        let max_shards = VirtualPartitionMap::uniform(
            MAX_LOGICAL_SHARDS,
            DEFAULT_VIRTUAL_PARTITIONS,
            ShardRouting::KeyHash,
        )
        .unwrap();
        assert!(
            max_shards
                .plan_hot_shard_split(0, MAX_LOGICAL_SHARDS + 1)
                .is_err()
        );
    }

    #[test]
    fn virtual_partition_map_preserves_hashtag_colocation_and_explicit_pins() {
        let v1 =
            VirtualPartitionMap::uniform(512, DEFAULT_VIRTUAL_PARTITIONS, ShardRouting::HashTag)
                .unwrap();
        let split_plan = v1.plan_hot_shard_split(7, 513).unwrap();
        let expand_plan = split_plan.next_map().plan_expand(1024).unwrap();

        for map in [&v1, split_plan.next_map(), expand_plan.next_map()] {
            assert_eq!(map.shard_for_key("s0__doc"), 0);
            assert_eq!(map.shard_for_key("s7__doc"), 7);
            assert_eq!(map.shard_for_key("s511__doc"), 511);

            let vp_a = map.virtual_partition_for_key("ht_tenant-99__alpha");
            let vp_b = map.virtual_partition_for_key("ht_tenant-99__beta");
            assert_eq!(vp_a, vp_b);
            assert_eq!(
                map.shard_for_key("ht_tenant-99__alpha"),
                map.shard_for_key("ht_tenant-99__beta")
            );
        }

        // pin_shard_count remains 512 across splits and expansions, so keys >= 512 continue
        // routing via virtual partitions instead of jumping outside diff()/moves.
        assert_eq!(split_plan.next_map().pin_shard_count(), 512);
        assert_eq!(expand_plan.next_map().pin_shard_count(), 512);
        assert_eq!(
            split_plan.next_map().shard_for_key("s512__doc"),
            v1.shard_for_key("s512__doc")
        );
        assert_eq!(
            split_plan.next_map().shard_for_key("s512__doc"),
            usize::from(
                split_plan.next_map().owners()
                    [split_plan.next_map().virtual_partition_for_key("s512__doc")]
            )
        );
        assert_eq!(
            expand_plan.next_map().shard_for_key("s1023__doc"),
            usize::from(
                expand_plan.next_map().owners()[expand_plan
                    .next_map()
                    .virtual_partition_for_key("s1023__doc")]
            )
        );
    }

    #[test]
    fn hot_shard_split_512_to_513_prevents_s512_pin_bypass() {
        let v1 =
            VirtualPartitionMap::uniform(512, DEFAULT_VIRTUAL_PARTITIONS, ShardRouting::HashTag)
                .unwrap();
        assert_eq!(v1.pin_shard_count(), 512);
        let pre_split_shard = v1.shard_for_key("s512__doc");
        assert_eq!(pre_split_shard, 88);

        let hot_shard = 7usize;
        let split_plan = v1.plan_hot_shard_split(hot_shard, 513).unwrap();
        assert_eq!(split_plan.next_map().shard_count(), 513);
        assert_eq!(split_plan.next_map().pin_shard_count(), 512);
        assert_eq!(split_plan.next_map().shard_for_key("s512__doc"), 88);

        let moved_vps: Vec<usize> = split_plan
            .moves()
            .iter()
            .map(|mv| usize::from(mv.virtual_partition))
            .collect();
        for i in 0..2_000 {
            let key = format!("s512__item-{i:04}");
            let vp = v1.virtual_partition_for_key(&key);
            let before = v1.shard_for_key(&key);
            let after = split_plan.next_map().shard_for_key(&key);
            if before != after {
                assert!(
                    moved_vps.contains(&vp),
                    "key {key} jumped {before}->{after} without a recorded move for vp {vp}"
                );
            }
        }
    }

    #[test]
    fn post_split_skew_plan_expand_rejects_and_plan_rebalance_balanced_balances() {
        // [16, 16, 16, 16] -> hot split shard 0 -> [8, 16, 16, 16, 8]
        let v1 = VirtualPartitionMap::uniform(4, 64, ShardRouting::KeyHash).unwrap();
        let split = v1.plan_hot_shard_split(0, 5).unwrap();
        split.validate_against(&v1).unwrap();
        assert_eq!(split.next_map().pin_shard_count(), 4);

        let mut post_split_counts = vec![0usize; 5];
        for &owner in split.next_map().owners() {
            post_split_counts[usize::from(owner)] += 1;
        }
        assert_eq!(post_split_counts, vec![8, 16, 16, 16, 8]);

        let expand_err = split.next_map().plan_expand(6).unwrap_err();
        assert!(
            expand_err.contains("plan_rebalance_balanced"),
            "expected guidance toward plan_rebalance_balanced, got: {expand_err}"
        );

        let rebalanced = split.next_map().plan_rebalance_balanced(6).unwrap();
        rebalanced.validate_against(split.next_map()).unwrap();
        assert_eq!(rebalanced.next_map().map_version(), 3);
        assert_eq!(rebalanced.next_map().shard_count(), 6);
        assert_eq!(rebalanced.next_map().pin_shard_count(), 4);

        let mut balanced_counts = [0usize; 6];
        for &owner in rebalanced.next_map().owners() {
            balanced_counts[usize::from(owner)] += 1;
        }
        let min_load = *balanced_counts.iter().min().unwrap();
        let max_load = *balanced_counts.iter().max().unwrap();
        assert_eq!((min_load, max_load), (10, 11));
        assert!(balanced_counts.iter().all(|&c| (10..=11).contains(&c)));
        // Shards 1, 2, 3 must donate at least 16 - 11 = 5 each = 15 total; minimum is achieved.
        assert_eq!(rebalanced.moves().len(), 15);
        assert_eq!(
            rebalanced.moves(),
            split.next_map().diff(rebalanced.next_map()).unwrap()
        );

        // Same-shard-count rebalance also resolves skew with minimum moves.
        let same_count_rebalance = split.next_map().plan_rebalance_balanced(5).unwrap();
        same_count_rebalance
            .validate_against(split.next_map())
            .unwrap();
        let mut same_counts = [0usize; 5];
        for &owner in same_count_rebalance.next_map().owners() {
            same_counts[usize::from(owner)] += 1;
        }
        assert_eq!(*same_counts.iter().min().unwrap(), 12);
        assert_eq!(*same_counts.iter().max().unwrap(), 13);
        assert_eq!(same_count_rebalance.moves().len(), 9);
        assert_eq!(
            same_count_rebalance.moves(),
            split
                .next_map()
                .diff(same_count_rebalance.next_map())
                .unwrap()
        );

        assert!(split.next_map().plan_rebalance_balanced(0).is_err());
        assert!(split.next_map().plan_rebalance_balanced(3).is_err());
        assert!(split.next_map().plan_rebalance_balanced(4097).is_err());
    }

    #[test]
    fn diff_rejects_routing_and_pin_shard_count_mismatches() {
        let base = VirtualPartitionMap::uniform(4, 16, ShardRouting::KeyHash).unwrap();
        let routing_changed =
            VirtualPartitionMap::from_parts(2, 4, 4, ShardRouting::HashTag, base.owners().to_vec())
                .unwrap();
        let routing_err = base.diff(&routing_changed).unwrap_err();
        assert!(
            routing_err.contains("routing strategy mismatch"),
            "unexpected routing error: {routing_err}"
        );

        let routing_changed_rev = VirtualPartitionMap::from_parts(
            2,
            4,
            4,
            ShardRouting::KeyHash,
            routing_changed.owners().to_vec(),
        )
        .unwrap();
        let base_ht = VirtualPartitionMap::uniform(4, 16, ShardRouting::HashTag).unwrap();
        assert!(base_ht.diff(&routing_changed_rev).is_err());

        let expanded = VirtualPartitionMap::from_parts(
            2,
            5,
            5,
            ShardRouting::HashTag,
            base_ht.owners().to_vec(),
        )
        .unwrap();
        let pin_err = base_ht.diff(&expanded).unwrap_err();
        assert!(
            pin_err.contains("pin_shard_count mismatch"),
            "unexpected pin_shard_count error: {pin_err}"
        );
    }

    #[test]
    fn rebalance_plan_deserialization_and_validate_against_enforce_bounds_and_consistency() {
        let v1 = VirtualPartitionMap::uniform(4, 16, ShardRouting::KeyHash).unwrap();
        let plan = v1.plan_expand(8).unwrap();
        plan.validate().unwrap();
        plan.validate_against(&v1).unwrap();

        let json = serde_json::to_string(&plan).unwrap();
        let decoded: RebalancePlan = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, plan);
        decoded.validate_against(&v1).unwrap();

        let seq_json = serde_json::to_string(&(plan.next_map(), plan.moves())).unwrap();
        let decoded_seq: RebalancePlan = serde_json::from_str(&seq_json).unwrap();
        assert_eq!(decoded_seq, plan);

        // Reject > MAX_VIRTUAL_PARTITIONS moves during deserialization (both map and seq forms).
        let oversized_moves = vec![
            PartitionMove {
                virtual_partition: 0,
                from_shard: 0,
                to_shard: 0,
            };
            MAX_VIRTUAL_PARTITIONS + 1
        ];
        let oversized_map_json = serde_json::json!({
            "next_map": plan.next_map(),
            "moves": oversized_moves,
        })
        .to_string();
        let err = serde_json::from_str::<RebalancePlan>(&oversized_map_json).unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("exceed maximum {MAX_VIRTUAL_PARTITIONS}")),
            "unexpected oversized moves error: {err}"
        );
        let oversized_seq_json = serde_json::json!([plan.next_map(), oversized_moves]).to_string();
        assert!(serde_json::from_str::<RebalancePlan>(&oversized_seq_json).is_err());

        // Reject out-of-range virtual_partition (65535 and owners.len()).
        let next_map_4vp =
            VirtualPartitionMap::from_parts(2, 4, 4, ShardRouting::KeyHash, vec![0, 1, 2, 3])
                .unwrap();
        for bad_vp in [u16::MAX, 4u16] {
            let bad_json = serde_json::json!({
                "next_map": next_map_4vp,
                "moves": [{
                    "virtual_partition": bad_vp,
                    "from_shard": 0,
                    "to_shard": 1,
                }]
            })
            .to_string();
            assert!(
                serde_json::from_str::<RebalancePlan>(&bad_json).is_err(),
                "expected out-of-range vp {bad_vp} to fail"
            );
        }

        // Reject duplicate virtual_partition entries in moves.
        let dup_json = serde_json::json!({
            "next_map": next_map_4vp,
            "moves": [
                {"virtual_partition": 1, "from_shard": 0, "to_shard": 1},
                {"virtual_partition": 1, "from_shard": 0, "to_shard": 1},
            ]
        })
        .to_string();
        let dup_err = serde_json::from_str::<RebalancePlan>(&dup_json).unwrap_err();
        assert!(
            dup_err.to_string().contains("duplicate partition move"),
            "unexpected duplicate error: {dup_err}"
        );

        // Reject from_shard == to_shard.
        let same_shard_json = serde_json::json!({
            "next_map": next_map_4vp,
            "moves": [{"virtual_partition": 1, "from_shard": 1, "to_shard": 1}]
        })
        .to_string();
        assert!(serde_json::from_str::<RebalancePlan>(&same_shard_json).is_err());

        // Reject move whose to_shard disagrees with next_map.owners(), or exceeds shard_count().
        let wrong_owner_json = serde_json::json!({
            "next_map": next_map_4vp,
            "moves": [{"virtual_partition": 1, "from_shard": 0, "to_shard": 2}]
        })
        .to_string();
        assert!(serde_json::from_str::<RebalancePlan>(&wrong_owner_json).is_err());

        let oob_to_shard_json = serde_json::json!({
            "next_map": next_map_4vp,
            "moves": [{"virtual_partition": 1, "from_shard": 0, "to_shard": 4}]
        })
        .to_string();
        assert!(serde_json::from_str::<RebalancePlan>(&oob_to_shard_json).is_err());

        // Reject from_shard >= MAX_LOGICAL_SHARDS.
        let oob_from_shard_json = serde_json::json!({
            "next_map": next_map_4vp,
            "moves": [{"virtual_partition": 1, "from_shard": 4096, "to_shard": 1}]
        })
        .to_string();
        assert!(serde_json::from_str::<RebalancePlan>(&oob_from_shard_json).is_err());

        // validate_against rejects missing moves, wrong from_shard, and mismatched source maps.
        let partial_plan =
            RebalancePlan::from_parts(plan.next_map().clone(), plan.moves()[1..].to_vec()).unwrap();
        assert!(partial_plan.validate_against(&v1).is_err());

        let wrong_from_plan = RebalancePlan::from_parts(
            next_map_4vp.clone(),
            vec![PartitionMove {
                virtual_partition: 1,
                from_shard: 3,
                to_shard: 1,
            }],
        )
        .unwrap();
        let src_4vp =
            VirtualPartitionMap::from_parts(1, 4, 4, ShardRouting::KeyHash, vec![0, 0, 2, 3])
                .unwrap();
        assert!(wrong_from_plan.validate_against(&src_4vp).is_err());

        let matching_4vp = RebalancePlan::from_parts(
            next_map_4vp,
            vec![PartitionMove {
                virtual_partition: 1,
                from_shard: 0,
                to_shard: 1,
            }],
        )
        .unwrap();
        matching_4vp.validate_against(&src_4vp).unwrap();
        assert!(matching_4vp.validate_against(plan.next_map()).is_err());
    }

    #[test]
    fn compact_vector_code_bytes_matches_s3v_index_encoding_layout() {
        assert_eq!(RABITQ_1BIT_CODE_HEADER_BYTES, 8);
        assert_eq!(EXRABITQ_CODE_HEADER_BYTES, 12);

        for (dim, bits, expected) in [
            (1usize, 1u8, 9usize),
            (1, 2, 14),
            (1, 4, 16),
            (8, 1, 9),
            (700, 1, 136),
            (700, 2, 268),
            (700, 4, 524),
            (768, 1, 136),
            (768, 2, 268),
            (768, 4, 524),
            (1024, 1, 136),
            (4096, 1, 520),
            (4096, 2, 1036),
            (4096, 4, 2060),
        ] {
            assert_eq!(
                compact_vector_code_bytes(dim, bits).unwrap(),
                expected,
                "dim={dim} bits={bits}"
            );
        }

        assert!(compact_vector_code_bytes(0, 1).is_err());
        assert!(compact_vector_code_bytes(768, 0).is_err());
        assert!(compact_vector_code_bytes(768, 3).is_err());
        assert!(compact_vector_code_bytes(768, 8).is_err());
    }

    #[test]
    fn estimate_scale_layout_evaluates_2b_and_4b_deployments_and_limits() {
        let gib = 1024_u64 * 1024 * 1024;
        let reader_ram = 256 * gib;

        // 2B x 768d (1-bit RaBitQ): padded = 1024, compact = 1024*1/8 + 8 = 136 B/vec,
        // rerank = 768*2 + 64 = 1600 B/vec.
        let est_2b_768_512 = estimate_scale_layout(&ScaleLayoutSpec {
            total_vectors: 2_000_000_000,
            dimension: 768,
            shard_count: 512,
            reader_ram_bytes: reader_ram,
            rerank_precision_bytes: 2,
            rabitq_bits: 1,
            average_metadata_bytes_per_vector: 64,
        })
        .unwrap();
        assert_eq!(est_2b_768_512.padded_dimension, 1_024);
        assert_eq!(est_2b_768_512.vectors_per_shard, 3_906_250);
        assert_eq!(est_2b_768_512.compact_code_bytes_per_shard, 531_250_000);
        assert_eq!(est_2b_768_512.rerank_bytes_per_shard, 6_250_000_000);
        assert_eq!(est_2b_768_512.total_shard_bytes, 6_781_250_000);
        assert_eq!(est_2b_768_512.total_corpus_bytes, 3_472_000_000_000);
        assert_eq!(est_2b_768_512.catalog_entries_with_single_bucket, 513);
        assert!(!est_2b_768_512.exceeds_current_oss_shard_limit);
        assert!(!est_2b_768_512.exceeds_tenant_catalog_budget);

        let est_2b_768_1024 = estimate_scale_layout(&ScaleLayoutSpec {
            total_vectors: 2_000_000_000,
            dimension: 768,
            shard_count: 1_024,
            reader_ram_bytes: reader_ram,
            rerank_precision_bytes: 2,
            rabitq_bits: 1,
            average_metadata_bytes_per_vector: 64,
        })
        .unwrap();
        assert_eq!(est_2b_768_1024.padded_dimension, 1_024);
        assert_eq!(est_2b_768_1024.vectors_per_shard, 1_953_125);
        assert_eq!(est_2b_768_1024.total_shard_bytes, 3_390_625_000);
        assert_eq!(est_2b_768_1024.total_corpus_bytes, 3_472_000_000_000);
        assert!(!est_2b_768_1024.exceeds_current_oss_shard_limit);
        assert!(!est_2b_768_1024.exceeds_tenant_catalog_budget);

        // 4B x 768d across 512, 1024, 2048, and 4096 shards.
        for (shards, expected_vps, exceeds_oss, exceeds_catalog) in [
            (512usize, 7_812_500_u64, false, false),
            (1_024, 3_906_250, false, false),
            (2_048, 1_953_125, false, false),
            (4_096, 976_563, false, false),
        ] {
            let est = estimate_scale_layout(&ScaleLayoutSpec {
                total_vectors: 4_000_000_000,
                dimension: 768,
                shard_count: shards,
                reader_ram_bytes: reader_ram,
                rerank_precision_bytes: 2,
                rabitq_bits: 1,
                average_metadata_bytes_per_vector: 64,
            })
            .unwrap();
            assert_eq!(est.padded_dimension, 1_024);
            assert_eq!(est.vectors_per_shard, expected_vps);
            assert_eq!(est.compact_code_bytes_per_shard, expected_vps * 136);
            assert_eq!(est.rerank_bytes_per_shard, expected_vps * 1_600);
            assert_eq!(est.total_corpus_bytes, 6_944_000_000_000);
            assert_eq!(est.catalog_entries_with_single_bucket, shards + 1);
            assert_eq!(est.exceeds_current_oss_shard_limit, exceeds_oss);
            assert_eq!(est.exceeds_tenant_catalog_budget, exceeds_catalog);
            assert!((0.0..=1.0).contains(&est.warm_cache_fraction_per_reader));
        }

        // 2B x 4096d (4-bit ExRaBitQ, F32 rerank): compact = 4096*4/8 + 12 = 2060,
        // rerank = 4096*4 + 64 = 16448.
        for (shards, expected_vps, exceeds_oss) in [
            (512usize, 3_906_250_u64, false),
            (1_024, 1_953_125, false),
            (2_048, 976_563, false),
        ] {
            let est = estimate_scale_layout(&ScaleLayoutSpec {
                total_vectors: 2_000_000_000,
                dimension: 4_096,
                shard_count: shards,
                reader_ram_bytes: reader_ram,
                rerank_precision_bytes: 4,
                rabitq_bits: 4,
                average_metadata_bytes_per_vector: 64,
            })
            .unwrap();
            assert_eq!(est.padded_dimension, 4_096);
            assert_eq!(est.vectors_per_shard, expected_vps);
            assert_eq!(est.compact_code_bytes_per_shard, expected_vps * 2_060);
            assert_eq!(est.rerank_bytes_per_shard, expected_vps * 16_448);
            assert_eq!(est.total_corpus_bytes, 37_016_000_000_000);
            assert_eq!(est.exceeds_current_oss_shard_limit, exceeds_oss);
            assert!(!est.exceeds_tenant_catalog_budget);
        }

        // 4B x 4096d (4-bit ExRaBitQ, F32 rerank) across 512, 1024, 2048, and 4096 shards.
        for (shards, expected_vps, exceeds_oss, exceeds_catalog) in [
            (512usize, 7_812_500_u64, false, false),
            (1_024, 3_906_250, false, false),
            (2_048, 1_953_125, false, false),
            (4_096, 976_563, false, false),
        ] {
            let est = estimate_scale_layout(&ScaleLayoutSpec {
                total_vectors: 4_000_000_000,
                dimension: 4_096,
                shard_count: shards,
                reader_ram_bytes: reader_ram,
                rerank_precision_bytes: 4,
                rabitq_bits: 4,
                average_metadata_bytes_per_vector: 64,
            })
            .unwrap();
            assert_eq!(est.padded_dimension, 4_096);
            assert_eq!(est.vectors_per_shard, expected_vps);
            assert_eq!(est.compact_code_bytes_per_shard, expected_vps * 2_060);
            assert_eq!(est.rerank_bytes_per_shard, expected_vps * 16_448);
            assert_eq!(est.total_shard_bytes, expected_vps * 18_508);
            assert_eq!(est.total_corpus_bytes, 74_032_000_000_000);
            assert_eq!(est.catalog_entries_with_single_bucket, shards + 1);
            assert_eq!(est.exceeds_current_oss_shard_limit, exceeds_oss);
            assert_eq!(est.exceeds_tenant_catalog_budget, exceeds_catalog);
            assert!((0.0..=1.0).contains(&est.warm_cache_fraction_per_reader));
        }

        // Non-power-of-two dimension (700d, 2-bit ExRaBitQ) pads to next_power_of_two() = 1024,
        // giving 1024*2/8 + 12 = 268 B/vec.
        let est_padded = estimate_scale_layout(&ScaleLayoutSpec {
            total_vectors: 1_000,
            dimension: 700,
            shard_count: 1,
            reader_ram_bytes: 1_000_000_000,
            rerank_precision_bytes: 2,
            rabitq_bits: 2,
            average_metadata_bytes_per_vector: 0,
        })
        .unwrap();
        assert_eq!(est_padded.padded_dimension, 1_024);
        assert_eq!(est_padded.compact_code_bytes_per_shard, 1_000 * 268);
        assert_eq!(est_padded.rerank_bytes_per_shard, 1_000 * (700 * 2));
        assert_eq!(est_padded.warm_cache_fraction_per_reader, 1.0);

        // Validation failures.
        let base = ScaleLayoutSpec {
            total_vectors: 100,
            dimension: 768,
            shard_count: 1,
            reader_ram_bytes: 0,
            rerank_precision_bytes: 2,
            rabitq_bits: 1,
            average_metadata_bytes_per_vector: 0,
        };
        assert!(
            estimate_scale_layout(&ScaleLayoutSpec {
                total_vectors: 0,
                ..base
            })
            .is_err()
        );
        assert!(
            estimate_scale_layout(&ScaleLayoutSpec {
                dimension: 0,
                ..base
            })
            .is_err()
        );
        assert!(
            estimate_scale_layout(&ScaleLayoutSpec {
                shard_count: 0,
                ..base
            })
            .is_err()
        );
        assert!(
            estimate_scale_layout(&ScaleLayoutSpec {
                rerank_precision_bytes: 1,
                ..base
            })
            .is_err()
        );
        assert!(
            estimate_scale_layout(&ScaleLayoutSpec {
                rabitq_bits: 3,
                ..base
            })
            .is_err()
        );
    }

    #[test]
    fn compact_vector_code_bytes_and_scale_estimator_enforce_max_dimension_across_bit_widths() {
        let max_dim = crate::MAX_DIMENSION;
        let over_dim = crate::MAX_DIMENSION + 1;
        let expected_range = format!("1..={max_dim}");

        for (code_bits, expected_bytes_per_vector) in
            [(1u8, 520usize), (2u8, 1036usize), (4u8, 2060usize)]
        {
            assert_eq!(
                compact_vector_code_bytes(max_dim, code_bits).unwrap(),
                expected_bytes_per_vector,
                "compact_vector_code_bytes should accept MAX_DIMENSION for {code_bits}-bit"
            );

            let err_zero = compact_vector_code_bytes(0, code_bits).unwrap_err();
            assert!(
                err_zero.contains(&expected_range),
                "expected {expected_range} in zero-dim error for {code_bits}-bit, got: {err_zero}"
            );

            let err_over = compact_vector_code_bytes(over_dim, code_bits).unwrap_err();
            assert!(
                err_over.contains(&expected_range),
                "expected {expected_range} in over-max error for {code_bits}-bit, got: {err_over}"
            );

            let total_vectors = 1_000_u64;
            let base = ScaleLayoutSpec {
                total_vectors,
                dimension: max_dim,
                shard_count: 1,
                reader_ram_bytes: 0,
                rerank_precision_bytes: 2,
                rabitq_bits: usize::from(code_bits),
                average_metadata_bytes_per_vector: 0,
            };
            let est_max = estimate_scale_layout(&base).unwrap();
            assert_eq!(est_max.padded_dimension, max_dim);
            assert_eq!(
                est_max.compact_code_bytes_per_shard,
                total_vectors * expected_bytes_per_vector as u64
            );
            assert_eq!(
                est_max.rerank_bytes_per_shard,
                total_vectors * (max_dim as u64 * 2)
            );

            let est_err_zero = estimate_scale_layout(&ScaleLayoutSpec {
                dimension: 0,
                ..base
            })
            .unwrap_err();
            assert!(
                est_err_zero.contains(&expected_range),
                "expected {expected_range} in scale estimator zero-dim error for {code_bits}-bit, got: {est_err_zero}"
            );

            let est_err_over = estimate_scale_layout(&ScaleLayoutSpec {
                dimension: over_dim,
                ..base
            })
            .unwrap_err();
            assert!(
                est_err_over.contains(&expected_range),
                "expected {expected_range} in scale estimator over-max error for {code_bits}-bit, got: {est_err_over}"
            );
        }
    }

    #[test]
    fn shard_bitset_inline_heap_boundaries_and_oob() {
        assert_eq!(INLINE_SHARD_BITSET_BITS, 1_024);

        let mut empty = ShardBitSet::new(0);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert!(empty.is_inline());
        assert!(!empty.insert(0));
        assert!(!empty.insert(usize::MAX));
        assert!(!empty.contains(0));
        assert!(!empty.contains(usize::MAX));
        assert_eq!(empty.count_ones(), 0);
        assert!(empty.iter_ones().next().is_none());

        for count in [1usize, 64, 511, 512, 513, 1_024] {
            let mut set = ShardBitSet::new(count);
            assert_eq!(set.len(), count);
            assert!(!set.is_empty());
            assert!(set.is_inline(), "count={count} must stay inline");

            let probes = [0usize, 1, 63, 64, 511, 512, 513, count - 1];
            let mut expected = Vec::new();
            for ord in probes {
                if ord < count {
                    let was_new = !expected.contains(&ord);
                    assert_eq!(set.insert(ord), was_new, "count={count}, ord={ord}");
                    assert!(set.contains(ord), "count={count}, ord={ord}");
                    if was_new {
                        expected.push(ord);
                    }
                }
            }
            expected.sort_unstable();

            assert!(!set.insert(count), "OOB count={count} insert must be false");
            assert!(!set.insert(usize::MAX), "usize::MAX insert must be false");
            assert!(
                !set.contains(count),
                "OOB count={count} contains must be false"
            );
            assert!(
                !set.contains(usize::MAX),
                "usize::MAX contains must be false"
            );

            assert_eq!(set.count_ones(), expected.len());
            assert_eq!(set.iter_ones().collect::<Vec<_>>(), expected);
        }

        for count in [1_025usize, 2_048, 4_096] {
            let mut set = ShardBitSet::new(count);
            assert_eq!(set.len(), count);
            assert!(!set.is_empty());
            assert!(!set.is_inline(), "count={count} must spill to heap");

            let mut seen_probes = std::collections::BTreeSet::new();
            for ord in [0usize, 63, 64, 512, 1_023, 1_024, count - 1] {
                let is_new = seen_probes.insert(ord);
                assert_eq!(set.insert(ord), is_new, "count={count}, ord={ord}");
                assert!(
                    !set.insert(ord),
                    "duplicate insert count={count}, ord={ord}"
                );
                assert!(set.contains(ord), "count={count}, ord={ord}");
            }
            assert!(!set.insert(count));
            assert!(!set.insert(usize::MAX));
            assert!(!set.contains(count));
            assert!(!set.contains(usize::MAX));

            let naive: Vec<usize> = (0..set.len()).filter(|&i| set.contains(i)).collect();
            assert_eq!(set.count_ones(), naive.len());
            assert_eq!(set.iter_ones().collect::<Vec<_>>(), naive);
        }
    }

    #[test]
    fn shard_bitset_iter_ones_matches_naive_scan_across_patterns() {
        for count in [1usize, 63, 64, 65, 511, 512, 513, 1_024, 1_025, 2_048] {
            // Sparse pattern across word boundaries and tail.
            let mut sparse = ShardBitSet::new(count);
            for idx in (0..count).step_by(37) {
                assert!(sparse.insert(idx));
            }
            assert!(sparse.insert(count - 1) || (count - 1).is_multiple_of(37));
            let naive_sparse: Vec<usize> = (0..count).filter(|&i| sparse.contains(i)).collect();
            let iter_sparse: Vec<usize> = sparse.iter_ones().collect();
            assert_eq!(iter_sparse, naive_sparse, "sparse count={count}");
            assert_eq!(sparse.count_ones(), naive_sparse.len());

            // Dense pattern with every bit set except word boundaries.
            let mut dense = ShardBitSet::new(count);
            for idx in 0..count {
                if idx % 64 != 0 {
                    assert!(dense.insert(idx));
                }
            }
            let naive_dense: Vec<usize> = (0..count).filter(|&i| dense.contains(i)).collect();
            let mut ones = dense.iter_ones();
            let collected: Vec<usize> = ones.by_ref().collect();
            assert_eq!(collected, naive_dense, "dense count={count}");
            assert_eq!(dense.count_ones(), naive_dense.len());
            // Fused after exhaustion.
            assert_eq!(ones.next(), None);
        }
    }
}
