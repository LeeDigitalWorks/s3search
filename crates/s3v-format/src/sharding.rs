#![forbid(unsafe_code)]
//! Deterministic logical-index shard hashing and bucket-striping helpers.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Maximum number of physical shards permitted for one sharded logical index.
pub const MAX_LOGICAL_SHARDS: usize = 1024;

/// Maximum number of virtual partitions supported by a [`VirtualPartitionMap`].
pub const MAX_VIRTUAL_PARTITIONS: usize = 16_384;

/// Default number of virtual partitions used for newly created partition maps.
pub const DEFAULT_VIRTUAL_PARTITIONS: usize = 4_096;

/// Tenant catalog resource ceiling across buckets and shards for scale layout analysis.
pub const TENANT_CATALOG_RESOURCE_LIMIT: usize = 4_096;

/// Canonical static validation message for out-of-range logical shard counts.
pub const INVALID_LOGICAL_SHARD_COUNT_MESSAGE: &str = "shard_count must be 1..=1024";
const _: () = assert!(MAX_LOGICAL_SHARDS == 1024);

/// Validates that `count` lies within `1..=MAX_LOGICAL_SHARDS`, returning `Ok(count)`
/// or a canonical range error message.
pub fn validate_logical_shard_count(count: usize) -> std::result::Result<usize, String> {
    if (1..=MAX_LOGICAL_SHARDS).contains(&count) {
        Ok(count)
    } else {
        Err(format!("shard_count must be 1..={MAX_LOGICAL_SHARDS}"))
    }
}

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
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualPartitionMap {
    pub map_version: u64,
    pub shard_count: usize,
    pub routing: ShardRouting,
    pub owners: Vec<u16>,
}

/// Single virtual-partition ownership reassignment in a rebalance plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionMove {
    pub virtual_partition: u16,
    pub from_shard: u16,
    pub to_shard: u16,
}

/// Target partition map and explicit partition moves produced by a rebalance planner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebalancePlan {
    pub next_map: VirtualPartitionMap,
    pub moves: Vec<PartitionMove>,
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
            routing,
            owners,
        })
    }

    /// Validates version, shard count, power-of-two partition table size, and owner bounds.
    pub fn validate(&self) -> Result<(), String> {
        if self.map_version == 0 {
            return Err("virtual partition map_version must be >= 1".into());
        }
        validate_logical_shard_count(self.shard_count)?;
        validate_virtual_partition_count(self.owners.len())?;
        for (vp, &owner) in self.owners.iter().enumerate() {
            if usize::from(owner) >= self.shard_count {
                return Err(format!(
                    "virtual partition {vp} owner {owner} exceeds shard_count {}",
                    self.shard_count
                ));
            }
        }
        Ok(())
    }

    /// Deterministically maps `key` to its virtual partition ordinal using SHA-256 bitmasking.
    pub fn virtual_partition_for_key(&self, key: &str) -> usize {
        if self.owners.len() <= 1 {
            return 0;
        }
        let prefix = sha256_prefix_u64(hash_key_bytes_for_routing(key, self.routing));
        (prefix & ((self.owners.len() as u64) - 1)) as usize
    }

    /// Maps `key` to a physical shard ordinal, honoring explicit `s<N>__` pins under `HashTag`.
    pub fn shard_for_key(&self, key: &str) -> usize {
        if self.shard_count <= 1 {
            return 0;
        }
        if self.routing == ShardRouting::HashTag
            && let Some(ord) = parse_direct_shard_pin(key, self.shard_count)
        {
            return ord;
        }
        usize::from(self.owners[self.virtual_partition_for_key(key)])
    }

    /// Plans an expansion to `target_shard_count`, moving partitions only from existing shards
    /// onto newly added shards `self.shard_count..target_shard_count`.
    pub fn plan_expand(&self, target_shard_count: usize) -> Result<RebalancePlan, String> {
        self.validate()?;
        if target_shard_count <= self.shard_count || target_shard_count > MAX_LOGICAL_SHARDS {
            return Err(format!(
                "target_shard_count must be {}..={MAX_LOGICAL_SHARDS}",
                self.shard_count + 1
            ));
        }
        let next_version = self
            .map_version
            .checked_add(1)
            .ok_or_else(|| "virtual partition map_version overflow".to_string())?;

        let total_vps = self.owners.len();
        let mut cur_counts = vec![0usize; self.shard_count];
        for &owner in &self.owners {
            cur_counts[usize::from(owner)] += 1;
        }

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

        let mut next_owners = self.owners.clone();
        let mut kept_counts = vec![0usize; self.shard_count];
        let mut donated_vps = Vec::new();
        for (vp, &owner) in self.owners.iter().enumerate() {
            let shard = usize::from(owner);
            if kept_counts[shard] < target_counts[shard] {
                kept_counts[shard] += 1;
            } else {
                donated_vps.push(vp);
            }
        }

        let mut new_shard_cursor = self.shard_count;
        let mut assigned_to_new = vec![0usize; target_shard_count - self.shard_count];
        let mut moves = Vec::with_capacity(donated_vps.len());
        for vp in donated_vps {
            while assigned_to_new[new_shard_cursor - self.shard_count]
                >= target_counts[new_shard_cursor]
            {
                new_shard_cursor += 1;
            }
            let from_shard = self.owners[vp];
            let to_shard = new_shard_cursor as u16;
            next_owners[vp] = to_shard;
            assigned_to_new[new_shard_cursor - self.shard_count] += 1;
            moves.push(PartitionMove {
                virtual_partition: vp as u16,
                from_shard,
                to_shard,
            });
        }

        Ok(RebalancePlan {
            next_map: VirtualPartitionMap {
                map_version: next_version,
                shard_count: target_shard_count,
                routing: self.routing,
                owners: next_owners,
            },
            moves,
        })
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

        Ok(RebalancePlan {
            next_map: VirtualPartitionMap {
                map_version: next_version,
                shard_count: new_shard_count,
                routing: self.routing,
                owners: next_owners,
            },
            moves,
        })
    }

    /// Returns the sorted list of partition ownership changes from `self` to `next`.
    pub fn diff(&self, next: &VirtualPartitionMap) -> Result<Vec<PartitionMove>, String> {
        self.validate()?;
        next.validate()?;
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

/// Estimates per-shard and total corpus sizes alongside OSS shard and tenant catalog limits.
pub fn estimate_scale_layout(spec: &ScaleLayoutSpec) -> Result<ScaleLayoutEstimate, String> {
    if spec.total_vectors == 0 {
        return Err("total_vectors must be >= 1".into());
    }
    if spec.dimension == 0 {
        return Err("dimension must be >= 1".into());
    }
    if spec.shard_count == 0 {
        return Err("shard_count must be >= 1".into());
    }
    if !matches!(spec.rerank_precision_bytes, 2 | 4) {
        return Err("rerank_precision_bytes must be 2 (F16) or 4 (F32)".into());
    }
    if !matches!(spec.rabitq_bits, 1 | 2 | 4) {
        return Err("rabitq_bits must be 1, 2, or 4".into());
    }

    let padded_dimension = spec
        .dimension
        .div_ceil(64)
        .checked_mul(64)
        .ok_or_else(|| "padded_dimension overflow".to_string())?;
    let vectors_per_shard = spec.total_vectors.div_ceil(spec.shard_count as u64);

    let compact_code_bytes_per_vector = (padded_dimension as u128)
        .checked_mul(spec.rabitq_bits as u128)
        .map(|bits| bits / 8)
        .and_then(|bytes| bytes.checked_add(16))
        .ok_or_else(|| "compact_code_bytes_per_vector overflow".to_string())?;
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
        assert_eq!(MAX_LOGICAL_SHARDS, 1024);
    }

    #[test]
    fn validate_logical_shard_count_enforces_exact_boundaries() {
        let expected_err = format!("shard_count must be 1..={MAX_LOGICAL_SHARDS}");
        assert_eq!(expected_err, INVALID_LOGICAL_SHARD_COUNT_MESSAGE);
        for invalid in [0usize, 1025, usize::MAX] {
            let err = validate_logical_shard_count(invalid).unwrap_err();
            assert_eq!(err, expected_err, "invalid shard_count={invalid}");
        }
        for valid in [1usize, 511, 512, 513, 768, 1023, 1024] {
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
        assert_eq!(TENANT_CATALOG_RESOURCE_LIMIT, 4_096);

        let valid_min = VirtualPartitionMap::uniform(1, 1, ShardRouting::KeyHash).unwrap();
        valid_min.validate().unwrap();
        assert_eq!(valid_min.map_version, 1);

        let valid_max = VirtualPartitionMap::uniform(
            MAX_LOGICAL_SHARDS,
            MAX_VIRTUAL_PARTITIONS,
            ShardRouting::HashTag,
        )
        .unwrap();
        valid_max.validate().unwrap();

        assert!(VirtualPartitionMap::uniform(0, 16, ShardRouting::KeyHash).is_err());
        assert!(VirtualPartitionMap::uniform(1025, 16, ShardRouting::KeyHash).is_err());
        assert!(VirtualPartitionMap::uniform(4, 0, ShardRouting::KeyHash).is_err());
        assert!(VirtualPartitionMap::uniform(4, 3, ShardRouting::KeyHash).is_err());
        assert!(VirtualPartitionMap::uniform(4, 6, ShardRouting::KeyHash).is_err());
        assert!(
            VirtualPartitionMap::uniform(4, MAX_VIRTUAL_PARTITIONS * 2, ShardRouting::KeyHash)
                .is_err()
        );

        let mut bad_version = VirtualPartitionMap::uniform(4, 16, ShardRouting::KeyHash).unwrap();
        bad_version.map_version = 0;
        assert!(bad_version.validate().is_err());

        let mut non_pow2 = VirtualPartitionMap::uniform(4, 16, ShardRouting::KeyHash).unwrap();
        non_pow2.owners.pop();
        assert!(non_pow2.validate().is_err());

        let mut bad_shard = VirtualPartitionMap::uniform(4, 16, ShardRouting::KeyHash).unwrap();
        bad_shard.shard_count = 0;
        assert!(bad_shard.validate().is_err());

        let mut out_of_range_owner =
            VirtualPartitionMap::uniform(4, 16, ShardRouting::KeyHash).unwrap();
        out_of_range_owner.owners[15] = 4;
        assert!(out_of_range_owner.validate().is_err());

        let json = serde_json::to_string(&valid_min).unwrap();
        let decoded: VirtualPartitionMap = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, valid_min);
    }

    #[test]
    fn virtual_partition_expand_512_to_1024_eliminates_existing_shard_churn() {
        let map_512 =
            VirtualPartitionMap::uniform(512, DEFAULT_VIRTUAL_PARTITIONS, ShardRouting::KeyHash)
                .unwrap();
        let plan = map_512.plan_expand(1024).unwrap();
        plan.next_map.validate().unwrap();
        assert_eq!(plan.next_map.map_version, 2);
        assert_eq!(plan.next_map.shard_count, 1024);

        let mut counts = vec![0usize; 1024];
        for &owner in &plan.next_map.owners {
            counts[usize::from(owner)] += 1;
        }
        let min_count = *counts.iter().min().unwrap();
        let max_count = *counts.iter().max().unwrap();
        assert!(max_count - min_count <= 1);
        assert_eq!((min_count, max_count), (4, 4));

        assert_eq!(plan.moves.len(), DEFAULT_VIRTUAL_PARTITIONS / 2);
        for mv in &plan.moves {
            assert!(usize::from(mv.from_shard) < 512);
            assert!((512..1024).contains(&usize::from(mv.to_shard)));
        }
        assert_eq!(plan.moves, map_512.diff(&plan.next_map).unwrap());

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
            let after = plan.next_map.shard_for_key(&key);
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
        let mut counts_768 = vec![0usize; 768];
        for &owner in &plan_768.next_map.owners {
            counts_768[usize::from(owner)] += 1;
        }
        let min_768 = *counts_768.iter().min().unwrap();
        let max_768 = *counts_768.iter().max().unwrap();
        assert!(max_768 - min_768 <= 1);
        assert!(
            plan_768
                .moves
                .iter()
                .all(|mv| usize::from(mv.to_shard) >= 512)
        );
        assert_eq!(plan_768.moves, map_512.diff(&plan_768.next_map).unwrap());

        assert!(map_512.plan_expand(512).is_err());
        assert!(map_512.plan_expand(1025).is_err());
        assert!(plan.next_map.diff(&map_512).is_err());
    }

    #[test]
    fn virtual_partition_hot_shard_split_isolates_moves_to_hot_shard() {
        let map_512 =
            VirtualPartitionMap::uniform(512, DEFAULT_VIRTUAL_PARTITIONS, ShardRouting::KeyHash)
                .unwrap();
        let hot_shard = 17usize;
        let plan = map_512.plan_hot_shard_split(hot_shard, 513).unwrap();
        plan.next_map.validate().unwrap();
        assert_eq!(plan.next_map.map_version, 2);
        assert_eq!(plan.next_map.shard_count, 513);

        // Initial uniform 4096 / 512 = 8 partitions per shard; hot shard splits 8 -> 4 + 4.
        let mut counts = vec![0usize; 513];
        for &owner in &plan.next_map.owners {
            counts[usize::from(owner)] += 1;
        }
        assert_eq!(counts[hot_shard], 4);
        assert_eq!(counts[512], 4);
        for (shard, &count) in counts.iter().enumerate().take(512) {
            if shard != hot_shard {
                assert_eq!(count, 8, "cold shard {shard} changed partition count");
            }
        }

        assert_eq!(plan.moves.len(), 4);
        for mv in &plan.moves {
            assert_eq!(usize::from(mv.from_shard), hot_shard);
            assert_eq!(usize::from(mv.to_shard), 512);
        }
        assert_eq!(plan.moves, map_512.diff(&plan.next_map).unwrap());

        let total_keys = 100_000usize;
        let mut moved_from_hot = 0usize;
        let mut moved_from_cold = 0usize;
        for i in 0..total_keys {
            let key = format!("hot-split-key-{i:06}");
            let before = map_512.shard_for_key(&key);
            let after = plan.next_map.shard_for_key(&key);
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
        let expand_plan = split_plan.next_map.plan_expand(1024).unwrap();

        for map in [&v1, &split_plan.next_map, &expand_plan.next_map] {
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

        // s512__doc falls back to hash on 512 shards, then becomes direct pin 512 on 513 and 1024.
        assert_eq!(split_plan.next_map.shard_for_key("s512__doc"), 512);
        assert_eq!(expand_plan.next_map.shard_for_key("s512__doc"), 512);
        assert_eq!(expand_plan.next_map.shard_for_key("s1023__doc"), 1023);
    }

    #[test]
    fn estimate_scale_layout_evaluates_2b_and_4b_deployments_and_limits() {
        let gib = 1024_u64 * 1024 * 1024;
        let reader_ram = 256 * gib;

        // 2B x 768d: compact = 768*1/8 + 16 = 112 B/vec, rerank = 768*2 + 64 = 1600 B/vec.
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
        assert_eq!(est_2b_768_512.padded_dimension, 768);
        assert_eq!(est_2b_768_512.vectors_per_shard, 3_906_250);
        assert_eq!(est_2b_768_512.compact_code_bytes_per_shard, 437_500_000);
        assert_eq!(est_2b_768_512.rerank_bytes_per_shard, 6_250_000_000);
        assert_eq!(est_2b_768_512.total_shard_bytes, 6_687_500_000);
        assert_eq!(est_2b_768_512.total_corpus_bytes, 3_424_000_000_000);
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
        assert_eq!(est_2b_768_1024.vectors_per_shard, 1_953_125);
        assert_eq!(est_2b_768_1024.total_shard_bytes, 3_343_750_000);
        assert_eq!(est_2b_768_1024.total_corpus_bytes, 3_424_000_000_000);
        assert!(!est_2b_768_1024.exceeds_current_oss_shard_limit);
        assert!(!est_2b_768_1024.exceeds_tenant_catalog_budget);

        // 4B x 768d across 512, 1024, 2048, and 4096 shards.
        for (shards, expected_vps, exceeds_oss, exceeds_catalog) in [
            (512usize, 7_812_500_u64, false, false),
            (1_024, 3_906_250, false, false),
            (2_048, 1_953_125, true, false),
            (4_096, 976_563, true, true),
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
            assert_eq!(est.vectors_per_shard, expected_vps);
            assert_eq!(est.compact_code_bytes_per_shard, expected_vps * 112);
            assert_eq!(est.rerank_bytes_per_shard, expected_vps * 1_600);
            assert_eq!(est.total_corpus_bytes, 6_848_000_000_000);
            assert_eq!(est.catalog_entries_with_single_bucket, shards + 1);
            assert_eq!(est.exceeds_current_oss_shard_limit, exceeds_oss);
            assert_eq!(est.exceeds_tenant_catalog_budget, exceeds_catalog);
            assert!((0.0..=1.0).contains(&est.warm_cache_fraction_per_reader));
        }

        // 2B x 4096d (4-bit RaBitQ, F32 rerank): compact = 4096*4/8 + 16 = 2064, rerank = 4096*4 + 64 = 16448.
        for (shards, expected_vps, exceeds_oss) in [
            (512usize, 3_906_250_u64, false),
            (1_024, 1_953_125, false),
            (2_048, 976_563, true),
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
            assert_eq!(est.compact_code_bytes_per_shard, expected_vps * 2_064);
            assert_eq!(est.rerank_bytes_per_shard, expected_vps * 16_448);
            assert_eq!(est.total_corpus_bytes, 37_024_000_000_000);
            assert_eq!(est.exceeds_current_oss_shard_limit, exceeds_oss);
            assert!(!est.exceeds_tenant_catalog_budget);
        }

        // Non-multiple-of-64 dimension pads up to next 64-element boundary.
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
        assert_eq!(est_padded.padded_dimension, 704);
        assert_eq!(
            est_padded.compact_code_bytes_per_shard,
            1_000 * (704 * 2 / 8 + 16)
        );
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
}
