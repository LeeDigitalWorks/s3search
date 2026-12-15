#![forbid(unsafe_code)]
//! Deterministic logical-index shard hashing and bucket-striping helpers.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Maximum number of physical shards permitted for one sharded logical index.
pub const MAX_LOGICAL_SHARDS: usize = 1024;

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

fn sha256_prefix_mod(input: &[u8], count: usize) -> usize {
    if count <= 1 {
        return 0;
    }
    let digest = Sha256::digest(input);
    let prefix = u64::from_le_bytes(digest[..8].try_into().expect("sha256 has 32 bytes"));
    (prefix % (count as u64)) as usize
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
    match routing {
        ShardRouting::KeyHash => shard_for_key(key, shard_count),
        ShardRouting::HashTag => {
            if let Some((prefix, rest)) = key.split_once("__")
                && !rest.is_empty()
            {
                if let Some(num) = prefix.strip_prefix('s')
                    && !num.is_empty()
                    && num.bytes().all(|b| b.is_ascii_digit())
                    && (num == "0" || !num.starts_with('0'))
                    && let Ok(ord) = num.parse::<usize>()
                    && ord < shard_count
                {
                    return ord;
                }
                if let Some(tag) = prefix.strip_prefix("ht_")
                    && !tag.is_empty()
                {
                    return sha256_prefix_mod(tag.as_bytes(), shard_count);
                }
            }
            shard_for_key(key, shard_count)
        }
    }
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
}
