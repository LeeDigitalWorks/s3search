//! Shared deterministic SplitMix64 PRNG and full-jitter backoff helpers.

use std::{
    collections::hash_map::RandomState,
    hash::{BuildHasher, Hasher},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const SPLITMIX_MUL1: u64 = 0xbf58_476d_1ce4_e5b9;
const SPLITMIX_MUL2: u64 = 0x94d0_49bb_1331_11eb;

/// Deterministic 64-bit SplitMix64 PRNG for jitter and reproducible sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Creates a generator initialized with the given 64-bit seed state.
    pub const fn from_seed(seed: u64) -> Self {
        Self(seed)
    }

    /// Applies the SplitMix64 mixing finalizer to a 64-bit state word.
    pub const fn step(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(SPLITMIX_MUL1);
        x = (x ^ (x >> 27)).wrapping_mul(SPLITMIX_MUL2);
        x ^ (x >> 31)
    }

    /// Advances the generator state and returns the next mixed 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(SPLITMIX_GAMMA);
        Self::step(self.0)
    }

    /// Returns a pseudorandom index in `0..upper`.
    ///
    /// # Panics
    ///
    /// Panics if `upper` is zero.
    pub fn gen_range(&mut self, upper: usize) -> usize {
        assert!(
            upper > 0,
            "SplitMix64::gen_range upper bound must be non-zero"
        );
        (self.next_u64() % (upper as u64)) as usize
    }
}

/// Returns a non-cryptographic jitter word backed by a per-process OS-seeded SplitMix64 counter.
pub fn next_jitter_u64() -> u64 {
    static JITTER_STATE: OnceLock<AtomicU64> = OnceLock::new();
    let state = JITTER_STATE.get_or_init(|| {
        let seed = RandomState::new().build_hasher().finish() ^ SPLITMIX_GAMMA;
        AtomicU64::new(seed)
    });
    let x = state.fetch_add(SPLITMIX_GAMMA, Ordering::Relaxed);
    SplitMix64::step(x)
}

/// Returns a full-jitter backoff duration uniformly sampled in `[0, cap)`.
///
/// Returns [`Duration::ZERO`] when `cap` is zero.
pub fn full_jitter_duration(cap: Duration) -> Duration {
    let cap_ns = u64::try_from(cap.as_nanos()).unwrap_or(u64::MAX);
    if cap_ns == 0 {
        return Duration::ZERO;
    }
    let delay_ns = ((u128::from(next_jitter_u64()) * u128::from(cap_ns)) >> 64) as u64;
    Duration::from_nanos(delay_ns)
}

#[cfg(test)]
mod tests {
    use super::{SplitMix64, full_jitter_duration, next_jitter_u64};
    use std::{collections::BTreeSet, time::Duration};

    #[test]
    fn splitmix64_matches_reference_sequence_and_bounds_gen_range() {
        let mut prng = SplitMix64::from_seed(0);
        // Standard SplitMix64 first three outputs from seed 0.
        assert_eq!(prng.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(prng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(prng.next_u64(), 0x06c4_5d18_8009_454f);
        assert_eq!(
            SplitMix64::step(0x9e37_79b9_7f4a_7c15),
            0xe220_a839_7b1d_cdaf
        );

        let mut ranged = SplitMix64::from_seed(42);
        let mut seen = BTreeSet::new();
        for _ in 0..64 {
            let v = ranged.gen_range(8);
            assert!(v < 8);
            seen.insert(v);
        }
        assert!(seen.len() > 1);
    }

    #[test]
    fn next_jitter_u64_and_full_jitter_duration_respect_bounds() {
        assert_eq!(full_jitter_duration(Duration::ZERO), Duration::ZERO);
        assert_eq!(
            full_jitter_duration(Duration::from_nanos(1)),
            Duration::ZERO
        );

        let mut words = BTreeSet::new();
        for _ in 0..16 {
            words.insert(next_jitter_u64());
        }
        assert_eq!(words.len(), 16);

        for cap in [
            Duration::from_micros(100),
            Duration::from_millis(1),
            Duration::from_millis(25),
            Duration::from_secs(2),
        ] {
            let mut seen = BTreeSet::new();
            for _ in 0..64 {
                let delay = full_jitter_duration(cap);
                assert!(
                    delay < cap,
                    "delay {delay:?} must be strictly below {cap:?}"
                );
                seen.insert(delay);
            }
            assert!(seen.len() > 1, "cap {cap:?} should produce varying delays");
        }
    }
}
