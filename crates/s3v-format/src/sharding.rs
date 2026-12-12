#![forbid(unsafe_code)]
//! Deterministic logical-index shard hashing and bucket-striping helpers.

use sha2::{Digest, Sha256};

/// Maximum number of physical shards permitted for one sharded logical index.
pub const MAX_LOGICAL_SHARDS: usize = 512;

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
        assert_eq!(MAX_LOGICAL_SHARDS, 512);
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
}
