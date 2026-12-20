#![forbid(unsafe_code)]

use async_trait::async_trait;
use bytes::Bytes;
use parking_lot::Mutex;
use s3search::{
    Error, Result,
    checkpoint::{
        ChangedShardBitmap, DEFAULT_GROUP_GEN_REF_GROUP_SIZE, FreshnessBinding,
        FreshnessFallbackReason, FreshnessVerdict, GroupGenerationRef,
        MAX_GROUP_GEN_REF_UNCOMPRESSED_BYTES, MAX_SNAPSHOT_BITMAP_UNCOMPRESSED_BYTES,
        MemberCutState, build_group_generation_refs,
        snapshot_freshness::{
            FRESHNESS_HEAD_FORMAT_VERSION, IndexFreshnessCache, MAX_FRESHNESS_HEAD_BYTES,
            cas_mark_all_shards_active, cas_mark_shards_active, cas_publish_clean_shards,
            cas_replace_freshness_authority, freshness_bitmap_key, freshness_head_key,
            gc_unreferenced_freshness_bitmaps, load_freshness_bitmap, load_freshness_head,
            publish_initial_freshness_authority, reset_freshness_authority_for_new_incarnation,
            transition_freshness_authority_for_topology,
        },
    },
    model::ObjectRef,
    storage::{BlobStore, PrefixListingPage, checksum},
};
use s3v_format::ShardBitSet;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;
use tokio::sync::{Barrier, Notify};

const SHARD_COUNTS: &[usize] = &[512, 1024, 2048, 4096];
const DIRTY_RATES_PCT: &[usize] = &[0, 1, 10];
const GROUP_SIZE: usize = DEFAULT_GROUP_GEN_REF_GROUP_SIZE;
const BASE_RTT_US: u64 = 10_000; // 10.0 ms
const JITTER_RANGE_US: u64 = 2_000; // 0.0..2.0 ms deterministic tail
const CONCURRENCY: usize = 64;
const CONTROL_OBJECT_BYTES: usize = 1024;
const WAL_OBJECT_CLEAN_BYTES: usize = 256;
const WAL_OBJECT_DIRTY_BYTES: usize = 2048;
const VACANT_PCT: usize = 25;
const MAX_STALENESS_MS: u64 = 5_000;
const LONG_IDLE_MS: u64 = 60_000;
const TRIALS: usize = 20;

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_rtt_us(&mut self) -> u64 {
        BASE_RTT_US + (self.next_u64() % JITTER_RANGE_US)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadConsistency {
    Strong,
    Eventual { max_staleness_ms: u64, idle_ms: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Strategy {
    BaselinePerShard,
    VacantSkipStaggeredBg,
    ChangedShardBitmap,
    GroupGenerationRef,
}

impl Strategy {
    const ALL: [Self; 4] = [
        Self::BaselinePerShard,
        Self::VacantSkipStaggeredBg,
        Self::ChangedShardBitmap,
        Self::GroupGenerationRef,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::BaselinePerShard => "baseline_2get",
            Self::VacantSkipStaggeredBg => "vacant_skip+bg",
            Self::ChangedShardBitmap => "changed_bitmap",
            Self::GroupGenerationRef => "group_gen_ref",
        }
    }
}

struct WorldState {
    binding: FreshnessBinding,
    expected_epoch: u64,
    cached_cuts: Vec<Option<MemberCutState>>,
    auth_generations: Vec<u64>,
    auth_wal_positions: Vec<u64>,
    active_writers: ShardBitSet,
    vacant: ShardBitSet,
    dirty_or_active: ShardBitSet,
    bitmap_bytes: Vec<u8>,
    group_ref_bytes: Vec<Vec<u8>>,
}

impl WorldState {
    fn build(shard_count: usize, dirty_pct: usize, seed: u64) -> Self {
        let mut rng = SplitMix64(seed);
        let binding = FreshnessBinding::new(
            "tenant-replay",
            "docs-replay",
            shard_count,
            Some(12),
            Some("0123456789abcdef".into()),
        );
        let mut cached_cuts = Vec::with_capacity(shard_count);
        let mut auth_generations = Vec::with_capacity(shard_count);
        let mut auth_wal_positions = Vec::with_capacity(shard_count);
        let mut active_writers = ShardBitSet::new(shard_count);
        let mut vacant = ShardBitSet::new(shard_count);
        let mut dirty_or_active = ShardBitSet::new(shard_count);

        // Select vacant shards deterministically.
        for s in 0..shard_count {
            if (s * 37 + 13) % 100 < VACANT_PCT {
                vacant.insert(s);
            }
            let base_gen = 100;
            let base_wal = if vacant.contains(s) {
                0
            } else {
                500 + s as u64
            };
            cached_cuts.push(Some(MemberCutState {
                generation: base_gen,
                cursor: base_wal,
                has_newer_wal: false,
            }));
            auth_generations.push(base_gen);
            auth_wal_positions.push(base_wal);
        }

        // Deterministically pick `ceil(N * dirty_pct / 100)` distinct mutated/active shards.
        let target_dirty = (shard_count * dirty_pct).div_ceil(100);
        let mut order: Vec<usize> = (0..shard_count).collect();
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        for (rank, &shard) in order.iter().take(target_dirty).enumerate() {
            dirty_or_active.insert(shard);
            match rank % 3 {
                0 => {
                    // Generation bump.
                    auth_generations[shard] += 1;
                }
                1 => {
                    // WAL position advance.
                    auth_wal_positions[shard] += 4;
                }
                _ => {
                    // Active writer lease present.
                    active_writers.insert(shard);
                }
            }
        }

        let bitmap = ChangedShardBitmap::new(
            binding.clone(),
            55,
            active_writers.clone(),
            auth_generations.clone(),
            auth_wal_positions.clone(),
        )
        .expect("valid bitmap");
        let bitmap_bytes = bitmap.encode().expect("encode bitmap").to_vec();

        let group_refs = build_group_generation_refs(
            &binding,
            55,
            GROUP_SIZE,
            &active_writers,
            &auth_generations,
            &auth_wal_positions,
        )
        .expect("build group refs");
        let group_ref_bytes = group_refs
            .iter()
            .map(|g| g.encode().expect("encode group ref").to_vec())
            .collect();

        Self {
            binding,
            expected_epoch: 55,
            cached_cuts,
            auth_generations,
            auth_wal_positions,
            active_writers,
            vacant,
            dirty_or_active,
            bitmap_bytes,
            group_ref_bytes,
        }
    }

    fn is_shard_stale_or_active(&self, shard: usize) -> bool {
        if self.active_writers.contains(shard) {
            return true;
        }
        match self.cached_cuts[shard] {
            None => true,
            Some(cut) => {
                cut.has_newer_wal
                    || cut.generation != self.auth_generations[shard]
                    || cut.cursor != self.auth_wal_positions[shard]
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct RunMetrics {
    fg_gets: usize,
    bg_gets: usize,
    bytes: usize,
    latency_us: u64,
    stale_skips: usize,
}

impl RunMetrics {
    fn total_gets(self) -> usize {
        self.fg_gets + self.bg_gets
    }
}

fn simulate_wave_us(start_us: u64, req_count: usize, rng: &mut SplitMix64) -> u64 {
    if req_count == 0 {
        return start_us;
    }
    let workers = CONCURRENCY.min(req_count);
    let mut heap: BinaryHeap<Reverse<u64>> = BinaryHeap::with_capacity(workers);
    for _ in 0..workers {
        heap.push(Reverse(start_us + rng.next_rtt_us()));
    }
    for _ in workers..req_count {
        let Reverse(done) = heap.pop().expect("non-empty heap");
        heap.push(Reverse(done + rng.next_rtt_us()));
    }
    let mut max_done = start_us;
    while let Some(Reverse(done)) = heap.pop() {
        if done > max_done {
            max_done = done;
        }
    }
    max_done
}

fn run_refresh(
    world: &WorldState,
    strategy: Strategy,
    consistency: ReadConsistency,
    query_binding: &FreshnessBinding,
    seed: u64,
) -> RunMetrics {
    let n = world.binding.shard_count;
    let mut rng = SplitMix64(seed);

    // Eventual reads within max_staleness_ms skip refresh completely.
    if let ReadConsistency::Eventual {
        max_staleness_ms,
        idle_ms,
    } = consistency
        && idle_ms <= max_staleness_ms
    {
        return RunMetrics::default();
    }

    // Strong reads always perform authoritative per-shard checks regardless of strategy.
    let effective_strategy = match consistency {
        ReadConsistency::Strong => Strategy::BaselinePerShard,
        ReadConsistency::Eventual { .. } => strategy,
    };

    let wal_bytes = |s: usize| {
        if world.dirty_or_active.contains(s) {
            WAL_OBJECT_DIRTY_BYTES
        } else {
            WAL_OBJECT_CLEAN_BYTES
        }
    };

    match effective_strategy {
        Strategy::BaselinePerShard => {
            let fg_gets = n * 2;
            let bytes: usize = (0..n).map(|s| CONTROL_OBJECT_BYTES + wal_bytes(s)).sum();
            let latency_us = simulate_wave_us(0, fg_gets, &mut rng);
            RunMetrics {
                fg_gets,
                bg_gets: 0,
                bytes,
                latency_us,
                stale_skips: 0,
            }
        }
        Strategy::VacantSkipStaggeredBg => {
            // Foreground skips speculative WAL GET on vacant shards unless control reveals change.
            // Staggered background refresh still verifies the WAL object for those vacant shards,
            // so total GETs and bytes count BOTH foreground and background together.
            let mut fg_gets = 0usize;
            let mut bg_gets = 0usize;
            let mut bytes = 0usize;
            let stale_skips = 0usize;

            for s in 0..n {
                fg_gets += 1; // control GET
                bytes += CONTROL_OBJECT_BYTES;
                let changed = world.is_shard_stale_or_active(s);
                if world.vacant.contains(s) && !changed {
                    // Vacant and control matches: skip speculative WAL in foreground, verify in BG.
                    bg_gets += 1;
                    bytes += wal_bytes(s);
                } else {
                    // Non-vacant or changed vacant shard: fetch WAL in foreground.
                    fg_gets += 1;
                    bytes += wal_bytes(s);
                }
            }
            let fg_done = simulate_wave_us(0, fg_gets, &mut rng);
            let total_done = simulate_wave_us(fg_done, bg_gets, &mut rng);
            RunMetrics {
                fg_gets,
                bg_gets,
                bytes,
                latency_us: total_done,
                stale_skips,
            }
        }
        Strategy::ChangedShardBitmap => {
            let mut fg_gets = 1usize;
            let mut bytes = world.bitmap_bytes.len();
            let r1_done = simulate_wave_us(0, 1, &mut rng);

            let mut to_fetch = 0usize;
            let mut stale_skips = 0usize;
            let decoded = ChangedShardBitmap::decode(&world.bitmap_bytes).ok();
            for s in 0..n {
                let verdict = decoded.as_ref().map_or(
                    FreshnessVerdict::MustFetchAuthoritative(
                        s3search::checkpoint::FreshnessFallbackReason::Corrupt,
                    ),
                    |bm| {
                        bm.verify_member_unchanged(
                            query_binding,
                            world.expected_epoch,
                            s,
                            world.cached_cuts[s],
                        )
                    },
                );
                if verdict.is_verified_unchanged() {
                    if world.is_shard_stale_or_active(s) {
                        stale_skips += 1;
                    }
                } else {
                    to_fetch += 1;
                    bytes += CONTROL_OBJECT_BYTES + wal_bytes(s);
                }
            }
            fg_gets += to_fetch * 2;
            let latency_us = simulate_wave_us(r1_done, to_fetch * 2, &mut rng);
            RunMetrics {
                fg_gets,
                bg_gets: 0,
                bytes,
                latency_us,
                stale_skips,
            }
        }
        Strategy::GroupGenerationRef => {
            let g_count = world.group_ref_bytes.len();
            let mut fg_gets = g_count;
            let mut bytes: usize = world.group_ref_bytes.iter().map(Vec::len).sum();
            let r1_done = simulate_wave_us(0, g_count, &mut rng);

            let decoded: Vec<Option<GroupGenerationRef>> = world
                .group_ref_bytes
                .iter()
                .map(|raw| GroupGenerationRef::decode(raw).ok())
                .collect();

            let mut to_fetch = 0usize;
            let mut stale_skips = 0usize;
            for s in 0..n {
                let group_idx = s / GROUP_SIZE;
                let expected_group_id = u32::try_from(group_idx).expect("group id fits u32");
                let expected_shard_start = group_idx * GROUP_SIZE;
                let verdict = decoded.get(group_idx).and_then(Option::as_ref).map_or(
                    FreshnessVerdict::MustFetchAuthoritative(
                        s3search::checkpoint::FreshnessFallbackReason::Corrupt,
                    ),
                    |gr| {
                        gr.verify_member_unchanged(
                            query_binding,
                            world.expected_epoch,
                            expected_group_id,
                            expected_shard_start,
                            s,
                            world.cached_cuts[s],
                        )
                    },
                );
                if verdict.is_verified_unchanged() {
                    if world.is_shard_stale_or_active(s) {
                        stale_skips += 1;
                    }
                } else {
                    to_fetch += 1;
                    bytes += CONTROL_OBJECT_BYTES + wal_bytes(s);
                }
            }
            fg_gets += to_fetch * 2;
            let latency_us = simulate_wave_us(r1_done, to_fetch * 2, &mut rng);
            RunMetrics {
                fg_gets,
                bg_gets: 0,
                bytes,
                latency_us,
                stale_skips,
            }
        }
    }
}

fn percentile_ms(samples_us: &mut [u64], pct: usize) -> f64 {
    samples_us.sort_unstable();
    let idx = ((samples_us.len() - 1) * pct) / 100;
    samples_us[idx] as f64 / 1000.0
}

#[test]
fn strong_reads_always_bypass_idle_freshness_skip() {
    let world = WorldState::build(512, 0, 0x101);
    for strategy in Strategy::ALL {
        let m = run_refresh(&world, strategy, ReadConsistency::Strong, &world.binding, 7);
        assert_eq!(m.total_gets(), 1024, "strategy {}", strategy.label());
        assert_eq!(m.stale_skips, 0, "strategy {}", strategy.label());
    }
}

#[test]
fn eventual_freshness_window_respected_and_long_idle_triggers_refresh() {
    let world = WorldState::build(512, 0, 0x202);
    let fresh = ReadConsistency::Eventual {
        max_staleness_ms: MAX_STALENESS_MS,
        idle_ms: MAX_STALENESS_MS,
    };
    let idle = ReadConsistency::Eventual {
        max_staleness_ms: MAX_STALENESS_MS,
        idle_ms: LONG_IDLE_MS,
    };
    for strategy in Strategy::ALL {
        let m_fresh = run_refresh(&world, strategy, fresh, &world.binding, 11);
        assert_eq!(m_fresh.total_gets(), 0, "within staleness window");
        assert_eq!(m_fresh.stale_skips, 0);

        let m_idle = run_refresh(&world, strategy, idle, &world.binding, 11);
        assert!(m_idle.total_gets() > 0, "long idle must refresh");
        assert_eq!(m_idle.stale_skips, 0);
    }
    let bm = run_refresh(
        &world,
        Strategy::ChangedShardBitmap,
        idle,
        &world.binding,
        11,
    );
    assert_eq!(bm.total_gets(), 1);
    let gr = run_refresh(
        &world,
        Strategy::GroupGenerationRef,
        idle,
        &world.binding,
        11,
    );
    assert_eq!(gr.total_gets(), 512usize.div_ceil(GROUP_SIZE));
}

#[test]
fn zero_stale_skips_for_mutations_and_active_writers() {
    let idle = ReadConsistency::Eventual {
        max_staleness_ms: MAX_STALENESS_MS,
        idle_ms: LONG_IDLE_MS,
    };
    for &n in &[512, 1024, 1025] {
        for &dirty_pct in DIRTY_RATES_PCT {
            let mut world = WorldState::build(n, dirty_pct, 0x303 + n as u64 + dirty_pct as u64);
            // Also inject a pending WAL overlay and a missing cached cut.
            world.cached_cuts[0] = Some(MemberCutState {
                generation: world.auth_generations[0],
                cursor: world.auth_wal_positions[0],
                has_newer_wal: true,
            });
            world.cached_cuts[1] = None;
            let expected_dirty = (0..n)
                .filter(|&s| world.is_shard_stale_or_active(s))
                .count();

            for strategy in Strategy::ALL {
                let m = run_refresh(&world, strategy, idle, &world.binding, 19);
                assert_eq!(
                    m.stale_skips,
                    0,
                    "n={n} dirty={dirty_pct}% strategy={}",
                    strategy.label()
                );
                match strategy {
                    Strategy::ChangedShardBitmap => {
                        assert_eq!(m.total_gets(), 1 + expected_dirty * 2);
                    }
                    Strategy::GroupGenerationRef => {
                        assert_eq!(m.total_gets(), n.div_ceil(GROUP_SIZE) + expected_dirty * 2);
                    }
                    _ => {
                        assert_eq!(m.total_gets(), n * 2);
                    }
                }
            }
        }
    }
}

#[test]
fn corrupt_or_mismatched_metadata_fails_closed_to_full_refresh() {
    let idle = ReadConsistency::Eventual {
        max_staleness_ms: MAX_STALENESS_MS,
        idle_ms: LONG_IDLE_MS,
    };
    let mut world = WorldState::build(256, 0, 0x404);
    let wrong_binding = FreshnessBinding::new(
        "other-tenant",
        "docs-replay",
        256,
        Some(12),
        Some("0123456789abcdef".into()),
    );

    // Binding mismatch must fetch every shard authoritatively.
    let bm_mismatch = run_refresh(
        &world,
        Strategy::ChangedShardBitmap,
        idle,
        &wrong_binding,
        1,
    );
    assert_eq!(bm_mismatch.total_gets(), 1 + 256 * 2);
    let gr_mismatch = run_refresh(
        &world,
        Strategy::GroupGenerationRef,
        idle,
        &wrong_binding,
        1,
    );
    assert_eq!(gr_mismatch.total_gets(), 4 + 256 * 2);

    // Corrupt payloads must fail closed to fetching every shard authoritatively.
    world.bitmap_bytes[0] = b'X';
    world.group_ref_bytes[1][0] = b'X';
    let bm_corrupt = run_refresh(
        &world,
        Strategy::ChangedShardBitmap,
        idle,
        &world.binding,
        1,
    );
    assert_eq!(bm_corrupt.total_gets(), 1 + 256 * 2);
    let gr_corrupt = run_refresh(
        &world,
        Strategy::GroupGenerationRef,
        idle,
        &world.binding,
        1,
    );
    assert_eq!(gr_corrupt.total_gets(), 4 + 64 * 2);
}

#[test]
fn stale_epoch_and_group_mismatch_fail_closed_with_zero_stale_skips() {
    let idle = ReadConsistency::Eventual {
        max_staleness_ms: MAX_STALENESS_MS,
        idle_ms: LONG_IDLE_MS,
    };

    // Case 1: structurally valid stale-epoch bitmap and group refs matching older cached cuts
    // while authoritative state advanced with an intervening mutation and writer activation.
    let mut world = WorldState::build(256, 0, 0x606);
    world.expected_epoch = 56;
    world.auth_generations[12] += 1;
    world.auth_wal_positions[77] += 8;
    world.active_writers.insert(195);

    let bm_stale = run_refresh(
        &world,
        Strategy::ChangedShardBitmap,
        idle,
        &world.binding,
        1,
    );
    assert_eq!(bm_stale.stale_skips, 0);
    assert_eq!(bm_stale.total_gets(), 1 + 256 * 2);

    let gr_stale = run_refresh(
        &world,
        Strategy::GroupGenerationRef,
        idle,
        &world.binding,
        1,
    );
    assert_eq!(gr_stale.stale_skips, 0);
    assert_eq!(gr_stale.total_gets(), 4 + 256 * 2);

    // Case 2: mixed publication epochs across groups.
    // Groups 0 and 2 are fresh at epoch 56; groups 1 and 3 stay at stale epoch 55,
    // and group 3 also hides an intervening mutation and writer activation.
    let mut mixed_world = WorldState::build(256, 0, 0x707);
    let old_group_bytes = mixed_world.group_ref_bytes.clone();
    mixed_world.expected_epoch = 56;
    let new_gens = mixed_world.auth_generations.clone();
    let new_wals = mixed_world.auth_wal_positions.clone();
    let new_active = mixed_world.active_writers.clone();
    let fresh_groups = build_group_generation_refs(
        &mixed_world.binding,
        56,
        GROUP_SIZE,
        &new_active,
        &new_gens,
        &new_wals,
    )
    .expect("build fresh group refs");
    mixed_world.group_ref_bytes = vec![
        fresh_groups[0].encode().expect("encode g0").to_vec(),
        old_group_bytes[1].clone(),
        fresh_groups[2].encode().expect("encode g2").to_vec(),
        old_group_bytes[3].clone(),
    ];
    // Inject epoch-56 mutation and writer activation inside stale group 3.
    mixed_world.auth_generations[200] += 1;
    mixed_world.active_writers.insert(210);

    let gr_mixed = run_refresh(
        &mixed_world,
        Strategy::GroupGenerationRef,
        idle,
        &mixed_world.binding,
        2,
    );
    assert_eq!(gr_mixed.stale_skips, 0);
    assert_eq!(gr_mixed.total_gets(), 4 + (64 + 64) * 2);

    // Case 3: swapped group objects both carrying the authoritative epoch 56
    // must fail closed on group_id / shard_start mismatch.
    let mut swapped_world = WorldState::build(256, 0, 0x808);
    swapped_world.expected_epoch = 56;
    let fresh_groups = build_group_generation_refs(
        &swapped_world.binding,
        56,
        GROUP_SIZE,
        &swapped_world.active_writers,
        &swapped_world.auth_generations,
        &swapped_world.auth_wal_positions,
    )
    .expect("build fresh groups");
    swapped_world.group_ref_bytes = fresh_groups
        .iter()
        .map(|g| g.encode().expect("encode").to_vec())
        .collect();
    swapped_world.group_ref_bytes.swap(0, 1);

    let gr_swapped = run_refresh(
        &swapped_world,
        Strategy::GroupGenerationRef,
        idle,
        &swapped_world.binding,
        3,
    );
    assert_eq!(gr_swapped.stale_skips, 0);
    assert_eq!(gr_swapped.total_gets(), 4 + (64 + 64) * 2);

    // Also confirm direct fallback reason for mismatched group_id and shard_start.
    let group_1 = &fresh_groups[1];
    assert_eq!(
        group_1.verify_member_unchanged(
            &swapped_world.binding,
            56,
            0,
            64,
            64,
            swapped_world.cached_cuts[64],
        ),
        FreshnessVerdict::MustFetchAuthoritative(
            s3search::checkpoint::FreshnessFallbackReason::GroupMismatch,
        )
    );
    assert_eq!(
        group_1.verify_member_unchanged(
            &swapped_world.binding,
            56,
            1,
            0,
            64,
            swapped_world.cached_cuts[64],
        ),
        FreshnessVerdict::MustFetchAuthoritative(
            s3search::checkpoint::FreshnessFallbackReason::GroupMismatch,
        )
    );
}

#[test]
fn encoded_sizes_bounded_across_shard_counts() {
    for &n in &[512, 1024, 1025, 2048, 4096] {
        let world = WorldState::build(n, 1, 0x505 + n as u64);
        assert!(
            world.bitmap_bytes.len() <= MAX_SNAPSHOT_BITMAP_UNCOMPRESSED_BYTES,
            "bitmap size exceeded for n={n}"
        );
        assert_eq!(world.group_ref_bytes.len(), n.div_ceil(GROUP_SIZE));
        for gr in &world.group_ref_bytes {
            assert!(
                gr.len() <= MAX_GROUP_GEN_REF_UNCOMPRESSED_BYTES,
                "group ref size exceeded for n={n}"
            );
        }
    }
}

#[test]
#[ignore = "long-idle replay across 512..=4096 shards; run with --release -- --ignored --nocapture"]
fn replay_refresh_strategies_long_idle() {
    let idle = ReadConsistency::Eventual {
        max_staleness_ms: MAX_STALENESS_MS,
        idle_ms: LONG_IDLE_MS,
    };
    println!(
        "Long-idle snapshot refresh replay (idle={}ms > max_staleness={}ms, RTT={}ms, jitter=0..{}ms, concurrency={}, vacant={}%, group_size={}, trials={})",
        LONG_IDLE_MS,
        MAX_STALENESS_MS,
        BASE_RTT_US / 1000,
        JITTER_RANGE_US / 1000,
        CONCURRENCY,
        VACANT_PCT,
        GROUP_SIZE,
        TRIALS
    );
    println!(
        "{:>6} {:>6} {:>16} {:>8} {:>8} {:>10} {:>10} {:>9} {:>9} {:>6}",
        "shards",
        "dirty%",
        "strategy",
        "fg_gets",
        "bg_gets",
        "total_gets",
        "bytes",
        "p50_ms",
        "p99_ms",
        "stale"
    );
    for &n in SHARD_COUNTS {
        for &dirty_pct in DIRTY_RATES_PCT {
            for strategy in Strategy::ALL {
                let mut lat_samples = Vec::with_capacity(TRIALS);
                let mut last = RunMetrics::default();
                let mut total_stale = 0usize;
                for trial in 0..TRIALS {
                    let seed = 0xfeed_0000
                        ^ ((n as u64) << 20)
                        ^ ((dirty_pct as u64) << 12)
                        ^ (trial as u64);
                    let world = WorldState::build(n, dirty_pct, seed);
                    let m = run_refresh(&world, strategy, idle, &world.binding, seed ^ 0xbeef);
                    total_stale += m.stale_skips;
                    lat_samples.push(m.latency_us);
                    last = m;
                }
                assert_eq!(total_stale, 0, "stale skip detected");
                let p50 = percentile_ms(&mut lat_samples, 50);
                let p99 = percentile_ms(&mut lat_samples, 99);
                println!(
                    "{:>6} {:>5}% {:>16} {:>8} {:>8} {:>10} {:>10} {:>9.2} {:>9.2} {:>6}",
                    n,
                    dirty_pct,
                    strategy.label(),
                    last.fg_gets,
                    last.bg_gets,
                    last.total_gets(),
                    last.bytes,
                    p50,
                    p99,
                    total_stale
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Authoritative FreshnessHead CAS protocol & singleflight cache invariants
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct StoredCasEntry {
    bytes: Bytes,
    etag: String,
}

#[derive(Default)]
struct HeadGetHook {
    entered: Arc<Notify>,
    release: Arc<Notify>,
    remaining: usize,
}

struct MockCasBlobStore {
    immutable: Mutex<HashMap<String, Bytes>>,
    immutable_modified_ms: Mutex<HashMap<String, i64>>,
    deleted_keys: Mutex<Vec<String>>,
    cas_objects: Mutex<HashMap<String, StoredCasEntry>>,
    next_etag: AtomicU64,
    head_gets: AtomicU64,
    bitmap_gets: AtomicU64,
    head_puts: AtomicU64,
    bitmap_puts: AtomicU64,
    cas_conflicts: AtomicU64,
    head_get_errors: Mutex<VecDeque<Error>>,
    bitmap_get_errors: Mutex<VecDeque<Error>>,
    head_put_errors: Mutex<VecDeque<Error>>,
    head_get_hook: Mutex<Option<HeadGetHook>>,
}

impl Default for MockCasBlobStore {
    fn default() -> Self {
        Self {
            immutable: Mutex::new(HashMap::new()),
            immutable_modified_ms: Mutex::new(HashMap::new()),
            deleted_keys: Mutex::new(Vec::new()),
            cas_objects: Mutex::new(HashMap::new()),
            next_etag: AtomicU64::new(1),
            head_gets: AtomicU64::new(0),
            bitmap_gets: AtomicU64::new(0),
            head_puts: AtomicU64::new(0),
            bitmap_puts: AtomicU64::new(0),
            cas_conflicts: AtomicU64::new(0),
            head_get_errors: Mutex::new(VecDeque::new()),
            bitmap_get_errors: Mutex::new(VecDeque::new()),
            head_put_errors: Mutex::new(VecDeque::new()),
            head_get_hook: Mutex::new(None),
        }
    }
}

impl MockCasBlobStore {
    fn reset_counts(&self) {
        self.head_gets.store(0, Ordering::SeqCst);
        self.bitmap_gets.store(0, Ordering::SeqCst);
        self.head_puts.store(0, Ordering::SeqCst);
        self.bitmap_puts.store(0, Ordering::SeqCst);
        self.cas_conflicts.store(0, Ordering::SeqCst);
    }

    fn set_raw_head(&self, key: &str, bytes: Bytes) -> String {
        let etag = format!("etag-{}", self.next_etag.fetch_add(1, Ordering::SeqCst));
        self.cas_objects.lock().insert(
            key.to_owned(),
            StoredCasEntry {
                bytes,
                etag: etag.clone(),
            },
        );
        etag
    }

    fn push_head_get_error(&self, err: Error) {
        self.head_get_errors.lock().push_back(err);
    }

    fn push_bitmap_get_error(&self, err: Error) {
        self.bitmap_get_errors.lock().push_back(err);
    }

    fn push_head_put_error(&self, err: Error) {
        self.head_put_errors.lock().push_back(err);
    }

    fn set_immutable_modified_ms(&self, key: &str, ts_ms: i64) {
        self.immutable_modified_ms
            .lock()
            .insert(key.to_owned(), ts_ms);
    }

    fn has_immutable(&self, key: &str) -> bool {
        self.immutable.lock().contains_key(key)
    }

    fn install_head_get_gate(&self, count: usize) -> (Arc<Notify>, Arc<Notify>) {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        *self.head_get_hook.lock() = Some(HeadGetHook {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            remaining: count,
        });
        (entered, release)
    }

    fn put_raw_immutable(&self, key: &str, bytes: Bytes) -> ObjectRef {
        let sha256 = checksum(&bytes);
        let len = bytes.len() as u64;
        self.immutable.lock().insert(key.to_owned(), bytes);
        ObjectRef {
            key: key.to_owned(),
            sha256,
            bytes: len,
        }
    }
}

#[async_trait]
impl BlobStore for MockCasBlobStore {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.bitmap_puts.fetch_add(1, Ordering::SeqCst);
        Ok(self.put_raw_immutable(key, bytes))
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.bitmap_gets.fetch_add(1, Ordering::SeqCst);
        if let Some(err) = self.bitmap_get_errors.lock().pop_front() {
            return Err(err);
        }
        let bytes = self
            .immutable
            .lock()
            .get(&reference.key)
            .cloned()
            .ok_or_else(|| Error::NotFound)?;
        if bytes.len() as u64 != reference.bytes || checksum(&bytes) != reference.sha256 {
            return Err(Error::Corrupt("immutable object integrity mismatch".into()));
        }
        Ok(bytes)
    }

    async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        self.head_gets.fetch_add(1, Ordering::SeqCst);
        let gate = {
            let mut hook_guard = self.head_get_hook.lock();
            if let Some(hook) = hook_guard.as_mut() {
                if hook.remaining > 0 {
                    hook.remaining -= 1;
                    Some((Arc::clone(&hook.entered), Arc::clone(&hook.release)))
                } else {
                    *hook_guard = None;
                    None
                }
            } else {
                None
            }
        };
        if let Some((entered, release)) = gate {
            entered.notify_waiters();
            release.notified().await;
        }
        if let Some(err) = self.head_get_errors.lock().pop_front() {
            return Err(err);
        }
        let entry = self.cas_objects.lock().get(key).cloned();
        Ok(entry.map(|e| (e.bytes, Some(e.etag))))
    }

    async fn cas_put_bytes(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<()> {
        self.head_puts.fetch_add(1, Ordering::SeqCst);
        if let Some(err) = self.head_put_errors.lock().pop_front() {
            return Err(err);
        }
        let mut map = self.cas_objects.lock();
        match (expected_etag, map.get(key)) {
            (None, Some(_)) => {
                self.cas_conflicts.fetch_add(1, Ordering::SeqCst);
                Err(Error::GenerationConflict)
            }
            (Some(want), Some(cur)) if cur.etag != want => {
                self.cas_conflicts.fetch_add(1, Ordering::SeqCst);
                Err(Error::GenerationConflict)
            }
            (Some(_), None) => {
                self.cas_conflicts.fetch_add(1, Ordering::SeqCst);
                Err(Error::GenerationConflict)
            }
            _ => {
                let etag = format!("etag-{}", self.next_etag.fetch_add(1, Ordering::SeqCst));
                map.insert(key.to_owned(), StoredCasEntry { bytes, etag });
                Ok(())
            }
        }
    }

    async fn list_freshness_bitmaps(
        &self,
        prefix: &str,
        after: Option<&str>,
        max_entries: usize,
    ) -> Result<PrefixListingPage> {
        let exact_prefix = if prefix.ends_with('/') {
            prefix.to_owned()
        } else {
            format!("{prefix}/")
        };
        let mut keys: Vec<String> = self
            .immutable
            .lock()
            .keys()
            .filter(|k| k.starts_with(&exact_prefix))
            .filter(|k| after.is_none_or(|a| k.as_str() > a))
            .cloned()
            .collect();
        keys.sort();
        let has_more = keys.len() > max_entries;
        keys.truncate(max_entries);
        let modified = self.immutable_modified_ms.lock();
        let immutable = self.immutable.lock();
        let entries = keys
            .into_iter()
            .map(|k| {
                let ts_ms = modified.get(&k).copied().unwrap_or(0);
                let size = immutable.get(&k).map_or(0, |b| b.len() as u64);
                object_store::ObjectMeta {
                    location: object_store::path::Path::parse(&k).expect("valid mock path"),
                    last_modified: (std::time::UNIX_EPOCH
                        + Duration::from_millis(u64::try_from(ts_ms).expect("non-negative ts")))
                    .into(),
                    size,
                    e_tag: None,
                    version: None,
                }
            })
            .collect();
        Ok(PrefixListingPage { entries, has_more })
    }

    async fn delete_freshness_bitmap_orphan(
        &self,
        tenant: &str,
        logical_index: &str,
        key: &str,
        now_ms: u64,
        last_modified_ms: u64,
    ) -> Result<()> {
        let expected_prefix =
            format!("v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps/");
        if !key.starts_with(&expected_prefix) || key.ends_with("/head") {
            return Err(Error::Invalid("invalid freshness bitmap orphan key".into()));
        }
        if now_ms < last_modified_ms {
            return Err(Error::Invalid("negative object age".into()));
        }
        self.immutable.lock().remove(key);
        self.deleted_keys.lock().push(key.to_owned());
        Ok(())
    }
}

fn test_binding(tenant: &str, index: &str, shard_count: usize, pm_ver: u64) -> FreshnessBinding {
    FreshnessBinding::new(
        tenant,
        index,
        shard_count,
        Some(pm_ver),
        Some(format!("digest-{pm_ver:08x}")),
    )
}

fn clean_cuts(shard_count: usize) -> Vec<(u64, u64, bool)> {
    (0..shard_count as u64)
        .map(|s| (10 + s, 100 + s * 2, false))
        .collect()
}

fn cut_for(shard: usize) -> MemberCutState {
    MemberCutState {
        generation: 10 + shard as u64,
        cursor: 100 + shard as u64 * 2,
        has_newer_wal: false,
    }
}

#[tokio::test]
async fn uninitialized_index_returns_none_with_zero_puts_and_preserves_dep_errors() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-uninit", 8, 1);

    assert!(
        load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .expect("not found is Ok(None)")
            .is_none()
    );
    assert_eq!(
        cas_mark_shards_active(&store, &binding, "inc-1", &[0, 3], 1_000)
            .await
            .expect("opt-in mark returns Ok(None)"),
        None
    );
    assert_eq!(
        cas_publish_clean_shards(
            &store,
            &binding,
            "inc-1",
            1,
            "etag-0",
            &[(0, 11, 102)],
            1_000
        )
        .await
        .expect("opt-in clean returns Ok(None)"),
        None
    );
    assert_eq!(store.head_puts.load(Ordering::SeqCst), 0);
    assert_eq!(store.bitmap_puts.load(Ordering::SeqCst), 0);

    // Dependency error must be distinguished from NotFound.
    store.push_head_get_error(Error::Dependency("s3 timeout".into()));
    let err = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
        .await
        .expect_err("transport error must not map to Ok(None)");
    assert!(matches!(err, Error::Dependency(_)));
}

#[tokio::test]
async fn unchanged_bitmap_after_ttl_reuses_arc_with_single_head_get() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-reuse", 64, 1);
    let cuts = clean_cuts(64);
    let head = publish_initial_freshness_authority(&store, &binding, "inc-1", &cuts, 1_000)
        .await
        .expect("publish initial");
    assert_eq!(head.epoch, 1);

    let cache = IndexFreshnessCache::new(16);
    store.reset_counts();
    let (proof1, stats1) = cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::from_secs(5))
        .await
        .expect("initial load")
        .expect("head present");
    assert_eq!(stats1.head_gets, 1);
    assert_eq!(stats1.bitmap_gets, 1);
    assert!(!stats1.reused_bitmap);
    assert!(!stats1.singleflight_join);
    assert_eq!(store.head_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.bitmap_gets.load(Ordering::SeqCst), 1);

    // Within TTL: 0 GETs.
    store.reset_counts();
    let (proof_hit, stats_hit) = cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::from_secs(60))
        .await
        .expect("cache hit")
        .expect("head present");
    assert!(Arc::ptr_eq(&proof1.bitmap, &proof_hit.bitmap));
    assert_eq!(stats_hit.head_gets, 0);
    assert_eq!(stats_hit.bitmap_gets, 0);
    assert_eq!(store.head_gets.load(Ordering::SeqCst), 0);
    assert_eq!(store.bitmap_gets.load(Ordering::SeqCst), 0);

    // Force TTL expiry deterministically using a tiny max_staleness after advancing via pause.
    tokio::time::sleep(Duration::from_millis(5)).await;
    store.reset_counts();
    let (proof2, stats2) = cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::from_millis(1))
        .await
        .expect("refresh unchanged")
        .expect("head present");
    assert_eq!(store.head_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.bitmap_gets.load(Ordering::SeqCst), 0);
    assert_eq!(stats2.head_gets, 1);
    assert_eq!(stats2.bitmap_gets, 0);
    assert!(stats2.reused_bitmap);
    assert!(Arc::ptr_eq(&proof1.bitmap, &proof2.bitmap));
    assert!(proof2.verified_at > proof1.verified_at);
}

#[tokio::test]
async fn changed_shard_becomes_match_with_zero_false_exclusion() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-changed", 32, 3);
    publish_initial_freshness_authority(&store, &binding, "inc-1", &clean_cuts(32), 1_000)
        .await
        .expect("publish");

    let cache = IndexFreshnessCache::new(16);
    let (p1, _) = cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::from_secs(60))
        .await
        .expect("load p1")
        .expect("head");
    assert_eq!(
        p1.bitmap
            .verify_member_unchanged(&binding, p1.epoch, 7, Some(cut_for(7))),
        FreshnessVerdict::VerifiedUnchanged
    );

    // Advance shard 7's WAL cut using explicit pre-scan (epoch, etag).
    let (h1, v1) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
        .await
        .expect("load head")
        .expect("head existed");
    let e2 = cas_publish_clean_shards(
        &store,
        &binding,
        "inc-1",
        h1.epoch,
        v1.as_deref().expect("etag"),
        &[(7, 17, 118)],
        2_000,
    )
    .await
    .expect("publish clean")
    .expect("head existed");
    assert_eq!(e2, 2);

    store.reset_counts();
    let (p2, stats2) = cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::ZERO)
        .await
        .expect("strong refresh")
        .expect("head");
    assert_eq!(p2.epoch, 2);
    assert_eq!(stats2.head_gets, 1);
    assert_eq!(stats2.bitmap_gets, 1);
    assert!(!stats2.reused_bitmap);

    // Changed shard 7 must fetch authoritatively; untouched shard 6 stays verified unchanged.
    assert_eq!(
        p2.bitmap
            .verify_member_unchanged(&binding, p2.epoch, 7, Some(cut_for(7))),
        FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::WalPositionMismatch)
    );
    assert_eq!(
        p2.bitmap
            .verify_member_unchanged(&binding, p2.epoch, 6, Some(cut_for(6))),
        FreshnessVerdict::VerifiedUnchanged
    );
    // Updated cached cut now verifies unchanged again.
    let updated_cut = MemberCutState {
        generation: 17,
        cursor: 118,
        has_newer_wal: false,
    };
    assert_eq!(
        p2.bitmap
            .verify_member_unchanged(&binding, p2.epoch, 7, Some(updated_cut)),
        FreshnessVerdict::VerifiedUnchanged
    );
}

#[tokio::test]
async fn active_writer_without_wal_and_crash_stay_conservative_until_reconciled() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-active", 16, 1);
    publish_initial_freshness_authority(&store, &binding, "inc-1", &clean_cuts(16), 1_000)
        .await
        .expect("publish");

    // Mark shard 5 active before any WAL object is completed.
    let e2 = cas_mark_shards_active(&store, &binding, "inc-1", &[5], 1_500)
        .await
        .expect("mark active")
        .expect("head");
    assert_eq!(e2, 2);

    // Repeat mark on already-active shard must perform 0 PUTs!
    store.reset_counts();
    let e2_repeat = cas_mark_shards_active(&store, &binding, "inc-1", &[5], 1_600)
        .await
        .expect("repeat mark")
        .expect("head");
    assert_eq!(e2_repeat, 2);
    assert_eq!(store.head_puts.load(Ordering::SeqCst), 0);
    assert_eq!(store.bitmap_puts.load(Ordering::SeqCst), 0);

    // Simulate writer crash after dirty publication: repeated refreshes stay conservative.
    let cache = IndexFreshnessCache::new(8);
    for _ in 0..3 {
        let (proof, _) = cache
            .get_or_refresh(&store, &binding, "inc-1", Duration::ZERO)
            .await
            .expect("refresh")
            .expect("head");
        assert_eq!(
            proof
                .bitmap
                .verify_member_unchanged(&binding, proof.epoch, 5, Some(cut_for(5))),
            FreshnessVerdict::MustFetchAuthoritative(FreshnessFallbackReason::ActiveWriter)
        );
        assert_eq!(
            proof
                .bitmap
                .verify_member_unchanged(&binding, proof.epoch, 4, Some(cut_for(4))),
            FreshnessVerdict::VerifiedUnchanged
        );
    }

    // Reconcile shard 5 (crash recovery) via explicit CAS replace.
    let (h2, v2) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
        .await
        .expect("load h2")
        .expect("head existed");
    let mut reconciled = clean_cuts(16);
    reconciled[5] = (16, 114, false);
    let head3 = cas_replace_freshness_authority(
        &store,
        &binding,
        "inc-1",
        h2.epoch,
        v2.as_deref().expect("etag"),
        &reconciled,
        3_000,
    )
    .await
    .expect("reconcile");
    assert_eq!(head3.epoch, 3);
    let (proof3, _) = cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::ZERO)
        .await
        .expect("refresh after reconcile")
        .expect("head");
    assert_eq!(
        proof3.bitmap.verify_member_unchanged(
            &binding,
            proof3.epoch,
            5,
            Some(MemberCutState {
                generation: 16,
                cursor: 114,
                has_newer_wal: false,
            })
        ),
        FreshnessVerdict::VerifiedUnchanged
    );
}

#[tokio::test]
async fn unknown_publication_outcome_fails_closed_without_extending_cached_proof() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-unknown", 16, 1);
    publish_initial_freshness_authority(&store, &binding, "inc-1", &clean_cuts(16), 1_000)
        .await
        .expect("publish");

    let cache = IndexFreshnessCache::new(8);
    let (initial, _) = cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::from_secs(60))
        .await
        .expect("initial")
        .expect("head");
    let orig_verified_at = initial.verified_at;

    // Writer sees UnknownOutcome on head CAS put; must fail closed.
    store.push_head_put_error(Error::UnknownOutcome);
    let err = cas_mark_shards_active(&store, &binding, "inc-1", &[2], 2_000)
        .await
        .expect_err("unknown outcome must propagate");
    assert!(matches!(err, Error::UnknownOutcome));

    // Reader sees UnknownOutcome on head GET; must fail closed and never extend verified_at.
    tokio::time::sleep(Duration::from_millis(5)).await;
    store.push_head_get_error(Error::UnknownOutcome);
    let err = cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::from_millis(1))
        .await
        .expect_err("unknown outcome on GET must fail closed");
    assert!(matches!(err, Error::UnknownOutcome));
    let retained = cache.peek(&binding.tenant, &binding.logical_index);
    if let Some(proof) = retained {
        assert_eq!(proof.verified_at, orig_verified_at);
    }
}

#[tokio::test]
async fn stale_immutable_bitmap_vs_newer_head_rejected_by_expected_epoch() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-stale-bm", 16, 1);
    let head1 =
        publish_initial_freshness_authority(&store, &binding, "inc-1", &clean_cuts(16), 1_000)
            .await
            .expect("publish v1");
    let e2 = cas_mark_shards_active(&store, &binding, "inc-1", &[1], 2_000)
        .await
        .expect("mark v2")
        .expect("head");
    assert_eq!(e2, 2);

    // Passing epoch-1 bitmap_ref when expecting epoch 2 must fail closed.
    let err = load_freshness_bitmap(&store, &binding, 2, &head1.bitmap_ref)
        .await
        .expect_err("stale bitmap_ref key epoch mismatch rejected");
    assert!(matches!(err, Error::Corrupt(_)));

    // Even if stored under an epoch-2 key path, encoded bitmap.epoch == 1 must fail closed.
    let old_bytes = store
        .get(&head1.bitmap_ref)
        .await
        .expect("fetch old bitmap bytes");
    let forged_key = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        2,
        uuid::Uuid::new_v4(),
    )
    .expect("forged key");
    let forged_ref = store.put_raw_immutable(&forged_key, old_bytes);
    let err = load_freshness_bitmap(&store, &binding, 2, &forged_ref)
        .await
        .expect_err("forged bitmap inner epoch mismatch rejected");
    assert!(matches!(err, Error::Corrupt(_)));
}

#[tokio::test]
async fn concurrent_writers_on_different_shards_cas_merge_without_lost_bits() {
    let store = Arc::new(MockCasBlobStore::default());
    let binding = test_binding("tenant-a", "idx-cas-merge", 64, 1);
    publish_initial_freshness_authority(store.as_ref(), &binding, "inc-1", &clean_cuts(64), 1_000)
        .await
        .expect("publish");

    // First verify deterministic conflict-and-retry merge using an explicit barrier.
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::new();
    for shard in 0..16 {
        let store = Arc::clone(&store);
        let binding = binding.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            barrier.wait().await;
            cas_mark_shards_active(store.as_ref(), &binding, "inc-1", &[shard], 2_000).await
        }));
    }
    for handle in handles {
        let res = handle.await.expect("join").expect("cas mark ok");
        assert!(res.is_some());
    }

    // Every single one of shards 0..16 must have active_writer_mask set.
    let (head, _) = load_freshness_head(store.as_ref(), &binding.tenant, &binding.logical_index)
        .await
        .expect("load head")
        .expect("head exists");
    let bm = load_freshness_bitmap(store.as_ref(), &binding, head.epoch, &head.bitmap_ref)
        .await
        .expect("load bitmap");
    for shard in 0..16 {
        assert!(
            bm.active_writer_mask().contains(shard),
            "lost active writer bit for shard {shard}"
        );
    }
    for shard in 16..64 {
        assert!(!bm.active_writer_mask().contains(shard));
    }

    // Concurrent clean publication sharing one stale (expected_epoch, expected_etag)
    // must allow at most one winner and reject rivals with GenerationConflict (no silent reapply).
    let (snap_head, snap_ver) =
        load_freshness_head(store.as_ref(), &binding.tenant, &binding.logical_index)
            .await
            .expect("load snapshot head")
            .expect("head exists");
    let snap_etag = snap_ver.expect("etag");
    let clean_barrier = Arc::new(Barrier::new(8));
    let mut clean_handles = Vec::new();
    for k in 0..8 {
        let shard = k * 2;
        let store = Arc::clone(&store);
        let binding = binding.clone();
        let barrier = Arc::clone(&clean_barrier);
        let etag = snap_etag.clone();
        clean_handles.push(tokio::spawn(async move {
            barrier.wait().await;
            cas_publish_clean_shards(
                store.as_ref(),
                &binding,
                "inc-1",
                snap_head.epoch,
                &etag,
                &[(shard, 50 + shard as u64, 900 + shard as u64)],
                3_000,
            )
            .await
        }));
    }
    let mut winners = 0usize;
    let mut conflicts = 0usize;
    for handle in clean_handles {
        match handle.await.expect("join") {
            Ok(Some(_)) => winners += 1,
            Err(Error::GenerationConflict) => conflicts += 1,
            other => panic!("unexpected concurrent clean result: {other:?}"),
        }
    }
    assert_eq!(winners, 1);
    assert_eq!(conflicts, 7);

    // Sequential clean publication with fresh (epoch, etag) clears all even shards
    // while preserving every odd shard's active bit.
    for k in 0..8 {
        let shard = k * 2;
        let (cur_h, cur_v) =
            load_freshness_head(store.as_ref(), &binding.tenant, &binding.logical_index)
                .await
                .expect("load cur")
                .expect("head");
        cas_publish_clean_shards(
            store.as_ref(),
            &binding,
            "inc-1",
            cur_h.epoch,
            cur_v.as_deref().expect("etag"),
            &[(shard, 50 + shard as u64, 900 + shard as u64)],
            3_100 + k as u64,
        )
        .await
        .expect("fresh cas clean ok");
    }

    let (head2, _) = load_freshness_head(store.as_ref(), &binding.tenant, &binding.logical_index)
        .await
        .expect("load head2")
        .expect("head2 exists");
    let bm2 = load_freshness_bitmap(store.as_ref(), &binding, head2.epoch, &head2.bitmap_ref)
        .await
        .expect("load bitmap2");
    for k in 0..8 {
        let even = k * 2;
        let odd = k * 2 + 1;
        assert!(
            !bm2.active_writer_mask().contains(even),
            "even shard {even} should be clean"
        );
        assert_eq!(bm2.shard_generations()[even], 50 + even as u64);
        assert_eq!(bm2.covered_wal_positions()[even], 900 + even as u64);
        assert!(
            bm2.active_writer_mask().contains(odd),
            "odd shard {odd} dirty bit must be preserved"
        );
    }

    // Force an explicit GenerationConflict error on the first CAS put and verify retry succeeds.
    store.push_head_put_error(Error::GenerationConflict);
    let retried_epoch = cas_mark_shards_active(store.as_ref(), &binding, "inc-1", &[40], 4_000)
        .await
        .expect("retry after conflict succeeds")
        .expect("epoch");
    assert_eq!(retried_epoch, head2.epoch + 1);
    let (head3, _) = load_freshness_head(store.as_ref(), &binding.tenant, &binding.logical_index)
        .await
        .expect("load head3")
        .expect("head3");
    let bm3 = load_freshness_bitmap(store.as_ref(), &binding, head3.epoch, &head3.bitmap_ref)
        .await
        .expect("load bm3");
    assert!(bm3.active_writer_mask().contains(40));
    assert!(bm3.active_writer_mask().contains(1));
}

#[tokio::test]
async fn recreated_index_and_partition_map_change_fenced_by_incarnation_and_binding() {
    let store = MockCasBlobStore::default();
    let binding_v1 = test_binding("tenant-a", "idx-recreate", 16, 1);
    publish_initial_freshness_authority(&store, &binding_v1, "inc-old", &clean_cuts(16), 1_000)
        .await
        .expect("publish old");

    let cache = IndexFreshnessCache::new(8);
    cache
        .get_or_refresh(&store, &binding_v1, "inc-old", Duration::from_secs(60))
        .await
        .expect("cache old")
        .expect("head");

    // Recreate index with new incarnation and new partition map version via explicit reset.
    let (old_head, old_ver) =
        load_freshness_head(&store, &binding_v1.tenant, &binding_v1.logical_index)
            .await
            .expect("load old head")
            .expect("head");
    let binding_v2 = test_binding("tenant-a", "idx-recreate", 16, 2);
    let new_head = reset_freshness_authority_for_new_incarnation(
        &store,
        old_head.epoch,
        old_ver.as_deref().expect("etag"),
        &binding_v2,
        "inc-new",
        2_000,
    )
    .await
    .expect("reset new incarnation");
    assert_eq!(new_head.epoch, 2);
    let (_, new_ver) = load_freshness_head(&store, &binding_v2.tenant, &binding_v2.logical_index)
        .await
        .expect("load new head")
        .expect("head");

    // Old writer with old incarnation or old binding is fenced.
    assert!(matches!(
        cas_mark_shards_active(&store, &binding_v1, "inc-old", &[0], 2_500).await,
        Err(Error::Fenced)
    ));
    assert!(matches!(
        cas_mark_shards_active(&store, &binding_v2, "inc-old", &[0], 2_500).await,
        Err(Error::Fenced)
    ));
    assert!(matches!(
        cas_publish_clean_shards(
            &store,
            &binding_v2,
            "inc-old",
            new_head.epoch,
            new_ver.as_deref().expect("etag"),
            &[(0, 99, 999)],
            2_500,
        )
        .await,
        Err(Error::Fenced)
    ));

    // Reader holding stale incarnation fails closed and evicts cached entry.
    assert!(matches!(
        cache
            .get_or_refresh(&store, &binding_v2, "inc-old", Duration::from_secs(60))
            .await,
        Err(Error::Fenced)
    ));
    assert!(
        cache
            .peek(&binding_v2.tenant, &binding_v2.logical_index)
            .is_none()
    );

    // Reader with new binding & incarnation succeeds.
    let (proof, _) = cache
        .get_or_refresh(&store, &binding_v2, "inc-new", Duration::from_secs(60))
        .await
        .expect("load new")
        .expect("head");
    assert_eq!(proof.incarnation, "inc-new");
    assert_eq!(proof.binding, binding_v2);
}

#[tokio::test]
async fn eviction_during_refresh_prevents_older_refresh_from_republishing() {
    let store = Arc::new(MockCasBlobStore::default());
    let binding = test_binding("tenant-a", "idx-evict", 16, 1);
    publish_initial_freshness_authority(store.as_ref(), &binding, "inc-1", &clean_cuts(16), 1_000)
        .await
        .expect("publish");

    let cache = Arc::new(IndexFreshnessCache::new(2));
    let (entered, release) = store.install_head_get_gate(1);

    let store_task = Arc::clone(&store);
    let cache_task = Arc::clone(&cache);
    let binding_task = binding.clone();
    let inflight = tokio::spawn(async move {
        cache_task
            .get_or_refresh(
                store_task.as_ref(),
                &binding_task,
                "inc-1",
                Duration::from_secs(60),
            )
            .await
    });

    // Wait deterministically until the refresh is paused inside read_cas_bytes.
    entered.notified().await;
    // Invalidate while refresh is in flight.
    cache.invalidate_index(&binding.tenant, &binding.logical_index);
    release.notify_waiters();

    let inflight_res = inflight.await.expect("join").expect("refresh returns ok");
    assert!(
        inflight_res.is_none(),
        "invalidated in-flight refresh must return Ok(None) to caller"
    );
    assert!(
        cache
            .peek(&binding.tenant, &binding.logical_index)
            .is_none(),
        "older refresh must not republish invalidated index"
    );

    // Repeat test for invalidate_tenant.
    let (entered2, release2) = store.install_head_get_gate(1);
    let store_task2 = Arc::clone(&store);
    let cache_task2 = Arc::clone(&cache);
    let binding_task2 = binding.clone();
    let inflight2 = tokio::spawn(async move {
        cache_task2
            .get_or_refresh(
                store_task2.as_ref(),
                &binding_task2,
                "inc-1",
                Duration::from_secs(60),
            )
            .await
    });
    entered2.notified().await;
    cache.invalidate_tenant(&binding.tenant);
    release2.notify_waiters();
    let inflight2_res = inflight2.await.expect("join").expect("refresh returns ok");
    assert!(
        inflight2_res.is_none(),
        "tenant-invalidated in-flight refresh must return Ok(None) to caller"
    );
    assert!(
        cache
            .peek(&binding.tenant, &binding.logical_index)
            .is_none(),
        "older refresh must not republish invalidated tenant"
    );

    // Repeat test for LRU capacity eviction while refresh is in flight (with a joined waiter).
    let b_other1 = test_binding("tenant-b", "idx-1", 8, 1);
    let b_other2 = test_binding("tenant-b", "idx-2", 8, 1);
    publish_initial_freshness_authority(store.as_ref(), &b_other1, "inc-b", &clean_cuts(8), 1_000)
        .await
        .expect("b1");
    publish_initial_freshness_authority(store.as_ref(), &b_other2, "inc-b", &clean_cuts(8), 1_000)
        .await
        .expect("b2");
    cache
        .get_or_refresh(store.as_ref(), &binding, "inc-1", Duration::from_secs(60))
        .await
        .expect("seed a");
    cache
        .get_or_refresh(store.as_ref(), &b_other1, "inc-b", Duration::from_secs(60))
        .await
        .expect("seed b1");
    tokio::time::sleep(Duration::from_millis(5)).await;
    let (entered3, release3) = store.install_head_get_gate(1);
    let store_task3 = Arc::clone(&store);
    let cache_task3 = Arc::clone(&cache);
    let binding_task3 = binding.clone();
    let inflight3 = tokio::spawn(async move {
        cache_task3
            .get_or_refresh(
                store_task3.as_ref(),
                &binding_task3,
                "inc-1",
                Duration::from_millis(1),
            )
            .await
    });
    entered3.notified().await;
    let store_waiter = Arc::clone(&store);
    let cache_waiter = Arc::clone(&cache);
    let binding_waiter = binding.clone();
    let waiter = tokio::spawn(async move {
        cache_waiter
            .get_or_refresh(
                store_waiter.as_ref(),
                &binding_waiter,
                "inc-1",
                Duration::from_millis(1),
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        while cache.flight_waiters(&binding.tenant, &binding.logical_index) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("waiter joined before eviction");

    // Touch b_other1 so `binding` is strictly the LRU entry before inserting b_other2.
    cache
        .get_or_refresh(store.as_ref(), &b_other1, "inc-b", Duration::from_secs(60))
        .await
        .expect("touch b1 as MRU");
    // Inserting b_other2 into cap=2 cache evicts `binding` (LRU) and detaches its flight.
    cache
        .get_or_refresh(store.as_ref(), &b_other2, "inc-b", Duration::from_secs(60))
        .await
        .expect("seed b2");
    assert!(
        cache
            .peek(&binding.tenant, &binding.logical_index)
            .is_none()
    );
    assert_eq!(cache.active_flights(), 0);
    release3.notify_waiters();
    assert!(
        inflight3
            .await
            .expect("join")
            .expect("refresh returns ok")
            .is_none(),
        "LRU-evicted in-flight leader must return Ok(None)"
    );
    assert!(
        waiter
            .await
            .expect("join waiter")
            .expect("waiter returns ok")
            .is_none(),
        "LRU-evicted in-flight waiter must return Ok(None)"
    );
    assert!(
        cache
            .peek(&binding.tenant, &binding.logical_index)
            .is_none(),
        "LRU-evicted index must not be resurrected by older in-flight refresh"
    );
    assert_eq!(cache.len(), 2);

    // Repeat test for strong bypass (max_staleness == Duration::ZERO) invalidated in flight.
    let (entered4, release4) = store.install_head_get_gate(1);
    let store_task4 = Arc::clone(&store);
    let cache_task4 = Arc::clone(&cache);
    let binding_task4 = b_other2.clone();
    let inflight4 = tokio::spawn(async move {
        cache_task4
            .get_or_refresh(
                store_task4.as_ref(),
                &binding_task4,
                "inc-b",
                Duration::ZERO,
            )
            .await
    });
    entered4.notified().await;
    cache.invalidate_index(&b_other2.tenant, &b_other2.logical_index);
    release4.notify_waiters();
    assert!(
        inflight4
            .await
            .expect("join strong")
            .expect("strong ok")
            .is_none(),
        "invalidated strong bypass must return Ok(None)"
    );
}

#[tokio::test]
async fn corrupt_and_future_version_authority_fails_closed() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-corrupt", 16, 1);
    let head =
        publish_initial_freshness_authority(&store, &binding, "inc-1", &clean_cuts(16), 1_000)
            .await
            .expect("publish");
    let head_key = freshness_head_key(&binding.tenant, &binding.logical_index).expect("head key");

    let cache = IndexFreshnessCache::new(8);
    cache
        .get_or_refresh(&store, &binding, "inc-1", Duration::from_secs(60))
        .await
        .expect("valid")
        .expect("head");

    // 1. Future format_version.
    let mut future = head.clone();
    future.format_version = FRESHNESS_HEAD_FORMAT_VERSION + 1;
    store.set_raw_head(
        &head_key,
        Bytes::from(serde_json::to_vec(&future).expect("serialize future")),
    );
    assert!(matches!(
        cache
            .get_or_refresh(&store, &binding, "inc-1", Duration::ZERO)
            .await,
        Err(Error::Corrupt(_))
    ));
    assert!(
        cache
            .peek(&binding.tenant, &binding.logical_index)
            .is_none()
    );

    // 2. Trailing bytes / malformed JSON / unknown field / oversized payload.
    let valid_json = head.encode_json().expect("encode valid");
    let mut with_trailing = valid_json.to_vec();
    with_trailing.push(b'!');
    let unknown_field = format!(
        r#"{{"format_version":1,"binding":{},"index_incarnation":"inc-1","epoch":1,"bitmap_ref":{},"updated_at_ms":1000,"extra":true}}"#,
        serde_json::to_string(&binding).expect("binding json"),
        serde_json::to_string(&head.bitmap_ref).expect("ref json"),
    );
    let oversized = vec![b' '; MAX_FRESHNESS_HEAD_BYTES + 1];

    for (label, payload) in [
        ("truncated", Bytes::from_static(b"{")),
        ("trailing", Bytes::from(with_trailing)),
        ("unknown_field", Bytes::from(unknown_field)),
        ("oversized", Bytes::from(oversized)),
    ] {
        store.set_raw_head(&head_key, payload);
        let err = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .expect_err(&format!("{label} head must fail closed"));
        assert!(
            matches!(err, Error::Corrupt(_)),
            "{label} expected Corrupt, got {err:?}"
        );
    }

    // Also verify corrupt bitmap payload behind a valid head fails closed.
    let bad_bm_key = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        1,
        uuid::Uuid::new_v4(),
    )
    .expect("bad bm key");
    let bad_bm_ref = store.put_raw_immutable(&bad_bm_key, Bytes::from_static(b"not-a-bitmap"));
    let mut bad_head = head;
    bad_head.bitmap_ref = bad_bm_ref;
    store.set_raw_head(&head_key, bad_head.encode_json().expect("encode bad head"));
    assert!(matches!(
        cache
            .get_or_refresh(&store, &binding, "inc-1", Duration::ZERO)
            .await,
        Err(Error::Corrupt(_))
    ));
}

#[tokio::test]
async fn concurrent_expiry_storm_coalesces_to_single_head_get() {
    const TASKS: usize = 16;
    let store = Arc::new(MockCasBlobStore::default());
    let binding = test_binding("tenant-a", "idx-storm", 64, 1);
    publish_initial_freshness_authority(store.as_ref(), &binding, "inc-1", &clean_cuts(64), 1_000)
        .await
        .expect("publish");

    let cache = Arc::new(IndexFreshnessCache::new(16));
    let (initial, _) = cache
        .get_or_refresh(store.as_ref(), &binding, "inc-1", Duration::from_secs(60))
        .await
        .expect("seed")
        .expect("head");

    tokio::time::sleep(Duration::from_millis(5)).await;
    store.reset_counts();
    let (entered, release) = store.install_head_get_gate(1);
    let barrier = Arc::new(Barrier::new(TASKS));

    let mut handles = Vec::with_capacity(TASKS);
    for _ in 0..TASKS {
        let store = Arc::clone(&store);
        let cache = Arc::clone(&cache);
        let binding = binding.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            barrier.wait().await;
            cache
                .get_or_refresh(store.as_ref(), &binding, "inc-1", Duration::from_millis(1))
                .await
        }));
    }

    entered.notified().await;
    // Wait deterministically until all TASKS have attached to the singleflight OnceCell.
    tokio::time::timeout(Duration::from_secs(5), async {
        while cache.flight_waiters(&binding.tenant, &binding.logical_index) < TASKS {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("all tasks attached to singleflight within deadline");
    assert_eq!(cache.active_flights(), 1);
    release.notify_waiters();

    let mut leaders = 0usize;
    let mut joins = 0usize;
    let mut total_head_gets = 0u64;
    let mut total_bitmap_gets = 0u64;
    for handle in handles {
        let (proof, stats) = handle.await.expect("join").expect("ok").expect("head");
        assert!(Arc::ptr_eq(&proof.bitmap, &initial.bitmap));
        if stats.singleflight_join {
            joins += 1;
        } else {
            leaders += 1;
        }
        total_head_gets += stats.head_gets;
        total_bitmap_gets += stats.bitmap_gets;
    }
    assert_eq!(leaders, 1);
    assert_eq!(joins, TASKS - 1);
    assert_eq!(total_head_gets, 1);
    assert_eq!(total_bitmap_gets, 0);
    assert_eq!(store.head_gets.load(Ordering::SeqCst), 1);
    assert_eq!(store.bitmap_gets.load(Ordering::SeqCst), 0);
    assert_eq!(cache.active_flights(), 0);
}

#[tokio::test]
async fn strong_consistency_bypasses_cache_and_older_inflight_refresh() {
    let store = Arc::new(MockCasBlobStore::default());
    let binding = test_binding("tenant-a", "idx-strong", 16, 1);
    publish_initial_freshness_authority(store.as_ref(), &binding, "inc-1", &clean_cuts(16), 1_000)
        .await
        .expect("publish");

    let cache = Arc::new(IndexFreshnessCache::new(16));
    let (p1, _) = cache
        .get_or_refresh(store.as_ref(), &binding, "inc-1", Duration::from_secs(60))
        .await
        .expect("seed")
        .expect("head");
    assert_eq!(p1.epoch, 1);

    // Pause an eventual refresh that started BEFORE the write commits.
    tokio::time::sleep(Duration::from_millis(5)).await;
    let (entered, release) = store.install_head_get_gate(1);
    let store_bg = Arc::clone(&store);
    let cache_bg = Arc::clone(&cache);
    let binding_bg = binding.clone();
    let bg = tokio::spawn(async move {
        cache_bg
            .get_or_refresh(
                store_bg.as_ref(),
                &binding_bg,
                "inc-1",
                Duration::from_millis(1),
            )
            .await
    });
    entered.notified().await;

    // Commit a write to epoch 2 while the eventual flight is still paused.
    let e2 = cas_mark_shards_active(store.as_ref(), &binding, "inc-1", &[3], 2_000)
        .await
        .expect("mark shard 3")
        .expect("epoch");
    assert_eq!(e2, 2);

    // Strong read (max_staleness == Duration::ZERO) MUST bypass cache AND paused flight!
    let (strong, strong_stats) = cache
        .get_or_refresh(store.as_ref(), &binding, "inc-1", Duration::ZERO)
        .await
        .expect("strong read")
        .expect("head");
    assert_eq!(strong.epoch, 2);
    assert!(!strong_stats.singleflight_join);
    assert_eq!(strong_stats.head_gets, 1);
    assert!(strong.bitmap.active_writer_mask().contains(3));

    // Release the older eventual flight; it must NOT downgrade the cached epoch-2 proof!
    release.notify_waiters();
    let _ = bg.await.expect("join").expect("bg ok");
    let retained = cache
        .peek(&binding.tenant, &binding.logical_index)
        .expect("retained");
    assert_eq!(retained.epoch, 2);
}

#[tokio::test]
async fn cancellation_safety_never_wedges_singleflight_map() {
    let store = Arc::new(MockCasBlobStore::default());
    let binding = test_binding("tenant-a", "idx-cancel", 16, 1);
    publish_initial_freshness_authority(store.as_ref(), &binding, "inc-1", &clean_cuts(16), 1_000)
        .await
        .expect("publish");

    let cache = Arc::new(IndexFreshnessCache::new(16));

    // Case 1: Drop the leader while a waiter is still alive; waiter takes over cleanly.
    let (entered, release) = store.install_head_get_gate(1);
    let store_l = Arc::clone(&store);
    let cache_l = Arc::clone(&cache);
    let binding_l = binding.clone();
    let leader = tokio::spawn(async move {
        cache_l
            .get_or_refresh(
                store_l.as_ref(),
                &binding_l,
                "inc-1",
                Duration::from_secs(60),
            )
            .await
    });
    entered.notified().await;

    let store_w = Arc::clone(&store);
    let cache_w = Arc::clone(&cache);
    let binding_w = binding.clone();
    let waiter = tokio::spawn(async move {
        cache_w
            .get_or_refresh(
                store_w.as_ref(),
                &binding_w,
                "inc-1",
                Duration::from_secs(60),
            )
            .await
    });
    // Wait until waiter joins the same singleflight entry.
    tokio::time::timeout(Duration::from_secs(5), async {
        while cache.flight_waiters(&binding.tenant, &binding.logical_index) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("waiter joined singleflight within deadline");
    assert_eq!(cache.active_flights(), 1);

    leader.abort();
    let _ = leader.await;
    release.notify_waiters();

    let (waiter_proof, _) = waiter
        .await
        .expect("waiter join")
        .expect("waiter succeeds after leader drop")
        .expect("head");
    assert_eq!(waiter_proof.epoch, 1);
    assert_eq!(cache.active_flights(), 0);

    // Case 2: Drop ALL callers (leader + waiter) mid-flight; map cleans up and next call succeeds.
    cache.invalidate_index(&binding.tenant, &binding.logical_index);
    let (entered2, release2) = store.install_head_get_gate(1);
    let store_a = Arc::clone(&store);
    let cache_a = Arc::clone(&cache);
    let binding_a = binding.clone();
    let only_caller = tokio::spawn(async move {
        cache_a
            .get_or_refresh(
                store_a.as_ref(),
                &binding_a,
                "inc-1",
                Duration::from_secs(60),
            )
            .await
    });
    entered2.notified().await;
    assert_eq!(cache.active_flights(), 1);

    only_caller.abort();
    let _ = only_caller.await;
    assert_eq!(cache.active_flights(), 0);
    release2.notify_waiters();

    let (recovered, _) = cache
        .get_or_refresh(store.as_ref(), &binding, "inc-1", Duration::from_secs(60))
        .await
        .expect("post-cancel refresh succeeds")
        .expect("head");
    assert_eq!(recovered.epoch, 1);
    assert_eq!(cache.active_flights(), 0);
}

#[tokio::test]
async fn create_only_initial_authority_and_fenced_clean_publish() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-create-only", 8, 1);
    let head1 = publish_initial_freshness_authority(&store, &binding, "inc-1", &clean_cuts(8), 100)
        .await
        .expect("initial create succeeds");
    assert_eq!(head1.epoch, 1);

    // Repeat create must fail closed with GenerationConflict without mutating epoch.
    store.reset_counts();
    let err = publish_initial_freshness_authority(&store, &binding, "inc-1", &clean_cuts(8), 200)
        .await
        .expect_err("second create must conflict");
    assert!(matches!(err, Error::GenerationConflict));
    assert_eq!(store.head_puts.load(Ordering::SeqCst), 0);
    assert_eq!(store.bitmap_puts.load(Ordering::SeqCst), 0);

    // Mismatched expected_epoch or expected_etag fails closed on cas_publish_clean_shards.
    let (cur, ver) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
        .await
        .expect("load head")
        .expect("head");
    let etag = ver.expect("etag");
    assert!(matches!(
        cas_publish_clean_shards(
            &store,
            &binding,
            "inc-1",
            cur.epoch + 1,
            &etag,
            &[(0, 99, 999)],
            300,
        )
        .await,
        Err(Error::GenerationConflict)
    ));
    assert!(matches!(
        cas_publish_clean_shards(
            &store,
            &binding,
            "inc-1",
            cur.epoch,
            "stale-etag",
            &[(0, 99, 999)],
            300,
        )
        .await,
        Err(Error::GenerationConflict)
    ));
    assert_eq!(store.head_puts.load(Ordering::SeqCst), 0);

    // Matching epoch+etag succeeds; conflict during PUT propagates without retrying.
    store.push_head_put_error(Error::GenerationConflict);
    assert!(matches!(
        cas_publish_clean_shards(
            &store,
            &binding,
            "inc-1",
            cur.epoch,
            &etag,
            &[(0, 99, 999)],
            300,
        )
        .await,
        Err(Error::GenerationConflict)
    ));
    let e2 = cas_publish_clean_shards(
        &store,
        &binding,
        "inc-1",
        cur.epoch,
        &etag,
        &[(0, 99, 999)],
        350,
    )
    .await
    .expect("fresh clean succeeds")
    .expect("head");
    assert_eq!(e2, 2);
}

#[tokio::test]
async fn topology_transition_reset_and_mark_all_active_contracts() {
    let store = MockCasBlobStore::default();
    let old_b = test_binding("tenant-a", "idx-topo", 8, 1);
    let new_b = test_binding("tenant-a", "idx-topo", 16, 2);
    let wrong_b = test_binding("tenant-a", "idx-topo", 12, 9);

    // Absent head returns Ok(None) with 0 PUTs.
    assert!(
        transition_freshness_authority_for_topology(&store, &old_b, &new_b, "inc-1", 100)
            .await
            .expect("absent ok")
            .is_none()
    );
    assert!(
        cas_mark_all_shards_active(&store, &old_b.tenant, &old_b.logical_index, 100)
            .await
            .expect("absent mark all ok")
            .is_none()
    );
    assert_eq!(store.head_puts.load(Ordering::SeqCst), 0);

    // Initialize and test mismatch -> Error::Fenced.
    publish_initial_freshness_authority(&store, &old_b, "inc-1", &clean_cuts(8), 100)
        .await
        .expect("init");
    assert!(matches!(
        transition_freshness_authority_for_topology(&store, &wrong_b, &new_b, "inc-1", 200).await,
        Err(Error::Fenced)
    ));
    assert!(matches!(
        transition_freshness_authority_for_topology(&store, &old_b, &new_b, "inc-wrong", 200).await,
        Err(Error::Fenced)
    ));

    // Valid transition installs conservative all-active barrier head at epoch + 1.
    let transitioned =
        transition_freshness_authority_for_topology(&store, &old_b, &new_b, "inc-1", 300)
            .await
            .expect("transition ok")
            .expect("head present");
    assert_eq!(transitioned.epoch, 2);
    assert_eq!(transitioned.binding, new_b);
    let bm = load_freshness_bitmap(&store, &new_b, transitioned.epoch, &transitioned.bitmap_ref)
        .await
        .expect("load barrier bitmap");
    assert!((0..16).all(|s| bm.active_writer_mask().contains(s)));

    // Repeat transition is idempotent with 0 PUTs.
    store.reset_counts();
    let again = transition_freshness_authority_for_topology(&store, &old_b, &new_b, "inc-1", 400)
        .await
        .expect("idempotent ok")
        .expect("head present");
    assert_eq!(again, transitioned);
    assert_eq!(store.head_puts.load(Ordering::SeqCst), 0);
    assert_eq!(store.bitmap_puts.load(Ordering::SeqCst), 0);

    // cas_mark_all_shards_active on already-all-active head performs 0 PUTs.
    store.reset_counts();
    let still_e2 = cas_mark_all_shards_active(&store, &new_b.tenant, &new_b.logical_index, 450)
        .await
        .expect("already all active")
        .expect("epoch");
    assert_eq!(still_e2, 2);
    assert_eq!(store.head_puts.load(Ordering::SeqCst), 0);

    // Clear one shard then verify cas_mark_all_shards_active restores all active bits.
    let (_, v2) = load_freshness_head(&store, &new_b.tenant, &new_b.logical_index)
        .await
        .expect("load v2")
        .expect("head");
    let e3 = cas_publish_clean_shards(
        &store,
        &new_b,
        "inc-1",
        2,
        v2.as_deref().expect("etag"),
        &[(3, 44, 555)],
        500,
    )
    .await
    .expect("clean shard 3")
    .expect("epoch");
    assert_eq!(e3, 3);
    let e4 = cas_mark_all_shards_active(&store, &new_b.tenant, &new_b.logical_index, 600)
        .await
        .expect("mark all active")
        .expect("epoch");
    assert_eq!(e4, 4);
    let (h4, v4) = load_freshness_head(&store, &new_b.tenant, &new_b.logical_index)
        .await
        .expect("load h4")
        .expect("head");
    let bm4 = load_freshness_bitmap(&store, &new_b, h4.epoch, &h4.bitmap_ref)
        .await
        .expect("bm4");
    assert!((0..16).all(|s| bm4.active_writer_mask().contains(s)));

    // reset_freshness_authority_for_new_incarnation replaces head with all-active barrier.
    let b_v3 = test_binding("tenant-a", "idx-topo", 4, 3);
    let h5 = reset_freshness_authority_for_new_incarnation(
        &store,
        h4.epoch,
        v4.as_deref().expect("etag"),
        &b_v3,
        "inc-2",
        700,
    )
    .await
    .expect("reset incarnation");
    assert_eq!(h5.epoch, 5);
    assert_eq!(h5.index_incarnation, "inc-2");
    let bm5 = load_freshness_bitmap(&store, &b_v3, h5.epoch, &h5.bitmap_ref)
        .await
        .expect("bm5");
    assert!((0..4).all(|s| bm5.active_writer_mask().contains(s)));
}

#[tokio::test]
async fn failed_and_absent_singleflight_coalesces_across_waiters_with_exact_stats() {
    const WAITERS: usize = 8;
    let store = Arc::new(MockCasBlobStore::default());
    let binding = test_binding("tenant-a", "idx-fail-coalesce", 16, 1);
    let cache = Arc::new(IndexFreshnessCache::new(16));

    // 1. Head GET error coalesces across all 8 callers with exactly 1 backend GET.
    store.push_head_get_error(Error::Dependency("injected head timeout".into()));
    let (entered, release) = store.install_head_get_gate(1);
    let barrier = Arc::new(Barrier::new(WAITERS));
    let mut handles = Vec::with_capacity(WAITERS);
    for _ in 0..WAITERS {
        let store = Arc::clone(&store);
        let cache = Arc::clone(&cache);
        let binding = binding.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            barrier.wait().await;
            cache
                .get_or_refresh_with_stats(
                    store.as_ref(),
                    &binding,
                    "inc-1",
                    Duration::from_secs(60),
                )
                .await
        }));
    }
    entered.notified().await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while cache.flight_waiters(&binding.tenant, &binding.logical_index) < WAITERS {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("all waiters joined failing flight");
    release.notify_waiters();

    let mut leaders = 0usize;
    let mut joins = 0usize;
    for h in handles {
        let (res, stats) = h.await.expect("join");
        assert!(matches!(res, Err(Error::Dependency(_))));
        if stats.singleflight_join {
            joins += 1;
            assert_eq!(stats.head_gets, 0);
            assert_eq!(stats.bitmap_gets, 0);
        } else {
            leaders += 1;
            assert_eq!(stats.head_gets, 1);
            assert_eq!(stats.bitmap_gets, 0);
        }
    }
    assert_eq!(leaders, 1);
    assert_eq!(joins, WAITERS - 1);
    assert_eq!(store.head_gets.load(Ordering::SeqCst), 1);
    assert_eq!(cache.active_flights(), 0);

    // 2. Absent head coalesces across all 8 callers with exact stats.
    store.reset_counts();
    let (entered_abs, release_abs) = store.install_head_get_gate(1);
    let barrier_abs = Arc::new(Barrier::new(WAITERS));
    let mut abs_handles = Vec::with_capacity(WAITERS);
    for _ in 0..WAITERS {
        let store = Arc::clone(&store);
        let cache = Arc::clone(&cache);
        let binding = binding.clone();
        let barrier = Arc::clone(&barrier_abs);
        abs_handles.push(tokio::spawn(async move {
            barrier.wait().await;
            cache
                .get_or_refresh_with_stats(
                    store.as_ref(),
                    &binding,
                    "inc-1",
                    Duration::from_secs(60),
                )
                .await
        }));
    }
    entered_abs.notified().await;
    tokio::time::timeout(Duration::from_secs(5), async {
        while cache.flight_waiters(&binding.tenant, &binding.logical_index) < WAITERS {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("all waiters joined absent flight");
    release_abs.notify_waiters();

    let mut abs_leaders = 0usize;
    let mut abs_joins = 0usize;
    for h in abs_handles {
        let (res, stats) = h.await.expect("join");
        assert!(matches!(
            res.expect("absent is ok"),
            s3search::checkpoint::snapshot_freshness::FreshnessCacheOutcome::Absent
        ));
        if stats.singleflight_join {
            abs_joins += 1;
            assert_eq!(stats.head_gets, 0);
            assert_eq!(stats.bitmap_gets, 0);
        } else {
            abs_leaders += 1;
            assert_eq!(stats.head_gets, 1);
            assert_eq!(stats.bitmap_gets, 0);
        }
    }
    assert_eq!(abs_leaders, 1);
    assert_eq!(abs_joins, WAITERS - 1);
    assert_eq!(store.head_gets.load(Ordering::SeqCst), 1);

    // 3. Bitmap GET failure reports head_gets=1, bitmap_gets=1 for leader and retries cleanly.
    publish_initial_freshness_authority(store.as_ref(), &binding, "inc-1", &clean_cuts(16), 1_000)
        .await
        .expect("publish");
    store.reset_counts();
    store.push_bitmap_get_error(Error::Dependency("bitmap fetch failed".into()));
    let (res, bm_err_stats) = cache
        .get_or_refresh_with_stats(store.as_ref(), &binding, "inc-1", Duration::from_secs(60))
        .await;
    assert!(matches!(res, Err(Error::Dependency(_))));
    assert_eq!(bm_err_stats.head_gets, 1);
    assert_eq!(bm_err_stats.bitmap_gets, 1);
    assert!(!bm_err_stats.singleflight_join);

    // Next call retries and succeeds cleanly.
    let (ok_res, ok_stats) = cache
        .get_or_refresh_with_stats(store.as_ref(), &binding, "inc-1", Duration::from_secs(60))
        .await;
    assert!(matches!(
        ok_res.expect("retry succeeds"),
        s3search::checkpoint::snapshot_freshness::FreshnessCacheOutcome::Proof(_)
    ));
    assert_eq!(ok_stats.head_gets, 1);
    assert_eq!(ok_stats.bitmap_gets, 1);
}

#[tokio::test]
async fn gc_unreferenced_freshness_bitmaps_preserves_live_recent_and_young_with_bound() {
    let store = MockCasBlobStore::default();
    let binding = test_binding("tenant-a", "idx-gc", 8, 1);
    let grace_ms = 10_000u64;
    let now_ms = 50_000u64;
    let aged_ts = 10_000i64;
    let young_ts = 45_000i64;

    // Absent head must delete nothing.
    let k_orphan_no_head = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        1,
        uuid::Uuid::new_v4(),
    )
    .expect("key");
    store.put_raw_immutable(&k_orphan_no_head, Bytes::from_static(b"bm"));
    store.set_immutable_modified_ms(&k_orphan_no_head, aged_ts);
    let no_head_report = gc_unreferenced_freshness_bitmaps(
        &store,
        &binding.tenant,
        &binding.logical_index,
        now_ms,
        grace_ms,
        10,
    )
    .await
    .expect("no head gc ok");
    assert_eq!(no_head_report.deleted, 0);
    assert!(store.has_immutable(&k_orphan_no_head));

    // Create head at epoch 5 with a known live bitmap ref.
    let h1 = publish_initial_freshness_authority(&store, &binding, "inc-1", &clean_cuts(8), 100)
        .await
        .expect("init");
    let mut cur_epoch = h1.epoch;
    let mut live_key = h1.bitmap_ref.key.clone();
    while cur_epoch < 5 {
        let (_, v) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .expect("load")
            .expect("head");
        let next = cas_publish_clean_shards(
            &store,
            &binding,
            "inc-1",
            cur_epoch,
            v.as_deref().expect("etag"),
            &[(0, 10 + cur_epoch, 200 + cur_epoch)],
            200 + cur_epoch,
        )
        .await
        .expect("advance")
        .expect("epoch");
        let (h, _) = load_freshness_head(&store, &binding.tenant, &binding.logical_index)
            .await
            .expect("load")
            .expect("head");
        live_key = h.bitmap_ref.key;
        cur_epoch = next;
    }
    assert_eq!(cur_epoch, 5);

    // Clear auto-generated bitmaps < epoch 5 so we control the exact candidate set.
    let to_clear: Vec<String> = store
        .immutable
        .lock()
        .keys()
        .filter(|k| k.as_str() != live_key)
        .cloned()
        .collect();
    for k in to_clear {
        store.immutable.lock().remove(&k);
    }
    store.set_immutable_modified_ms(&live_key, aged_ts);

    let aged_e1 = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        1,
        uuid::Uuid::new_v4(),
    )
    .expect("k");
    let aged_e2 = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        2,
        uuid::Uuid::new_v4(),
    )
    .expect("k");
    let young_e2 = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        2,
        uuid::Uuid::new_v4(),
    )
    .expect("k");
    let aged_e3 = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        3,
        uuid::Uuid::new_v4(),
    )
    .expect("k");
    let same_epoch_e5 = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        5,
        uuid::Uuid::new_v4(),
    )
    .expect("k");
    let future_e6 = freshness_bitmap_key(
        &binding.tenant,
        &binding.logical_index,
        6,
        uuid::Uuid::new_v4(),
    )
    .expect("k");

    for (k, ts) in [
        (&aged_e1, aged_ts),
        (&aged_e2, aged_ts),
        (&young_e2, young_ts),
        (&aged_e3, aged_ts),
        (&same_epoch_e5, aged_ts),
        (&future_e6, aged_ts),
    ] {
        store.put_raw_immutable(k, Bytes::from_static(b"bm"));
        store.set_immutable_modified_ms(k, ts);
    }

    // First pass bounded to max_deletes = 2 deletes aged_e1 and aged_e2 only.
    let r1 = gc_unreferenced_freshness_bitmaps(
        &store,
        &binding.tenant,
        &binding.logical_index,
        now_ms,
        grace_ms,
        2,
    )
    .await
    .expect("gc pass 1");
    assert_eq!(r1.deleted, 2);
    assert_eq!(r1.skipped_grace, 1);
    assert!(!store.has_immutable(&aged_e1));
    assert!(!store.has_immutable(&aged_e2));
    assert!(store.has_immutable(&live_key));
    assert!(store.has_immutable(&young_e2));
    assert!(store.has_immutable(&same_epoch_e5));
    assert!(store.has_immutable(&future_e6));

    // Second pass deletes the remaining aged_e3 and preserves live, recent, and young.
    let r2 = gc_unreferenced_freshness_bitmaps(
        &store,
        &binding.tenant,
        &binding.logical_index,
        now_ms,
        grace_ms,
        10,
    )
    .await
    .expect("gc pass 2");
    assert_eq!(r2.deleted, 1);
    assert_eq!(r2.skipped_live, 1);
    assert_eq!(r2.skipped_recent_epoch, 2);
    assert_eq!(r2.skipped_grace, 1);
    assert!(!store.has_immutable(&aged_e3));
    assert!(store.has_immutable(&live_key));
    assert!(store.has_immutable(&young_e2));
    assert!(store.has_immutable(&same_epoch_e5));
    assert!(store.has_immutable(&future_e6));
}

struct RacingTransitionStore {
    inner: MockCasBlobStore,
    injected: std::sync::atomic::AtomicBool,
    replacement: s3search::checkpoint::snapshot_freshness::FreshnessHead,
}

#[async_trait]
impl BlobStore for RacingTransitionStore {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.inner.get(reference).await
    }

    async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        self.inner.read_cas_bytes(key).await
    }

    async fn cas_put_bytes(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<()> {
        if !self.injected.swap(true, Ordering::SeqCst) {
            self.inner
                .set_raw_head(key, self.replacement.encode_json().expect("encode head"));
            return Err(Error::GenerationConflict);
        }
        self.inner.cas_put_bytes(key, bytes, expected_etag).await
    }
}

#[tokio::test]
async fn topology_transition_retries_cas_conflict_and_fences_incompatible_winner() {
    let old_b = test_binding("tenant-a", "idx-topo-race", 8, 1);
    let new_b = test_binding("tenant-a", "idx-topo-race", 8, 2);

    // Case 1: Concurrent writer already installed (new_binding, inc-1) before CAS.
    let winner_ok = MockCasBlobStore::default();
    publish_initial_freshness_authority(&winner_ok, &old_b, "inc-1", &clean_cuts(8), 100)
        .await
        .expect("init");
    let expected_head =
        transition_freshness_authority_for_topology(&winner_ok, &old_b, &new_b, "inc-1", 200)
            .await
            .expect("winner transition")
            .expect("head present");

    let base_ok = MockCasBlobStore::default();
    publish_initial_freshness_authority(&base_ok, &old_b, "inc-1", &clean_cuts(8), 100)
        .await
        .expect("init base");
    let racing_ok = RacingTransitionStore {
        inner: base_ok,
        injected: std::sync::atomic::AtomicBool::new(false),
        replacement: expected_head.clone(),
    };
    let got = transition_freshness_authority_for_topology(&racing_ok, &old_b, &new_b, "inc-1", 300)
        .await
        .expect("retry sees already-current head")
        .expect("head present");
    assert_eq!(got, expected_head);
    assert!(racing_ok.injected.load(Ordering::SeqCst));

    // Case 2: Concurrent writer installed an incompatible incarnation before CAS -> Error::Fenced.
    let winner_bad = MockCasBlobStore::default();
    publish_initial_freshness_authority(&winner_bad, &old_b, "inc-other", &clean_cuts(8), 100)
        .await
        .expect("init bad");
    let (bad_head, _) = load_freshness_head(&winner_bad, &old_b.tenant, &old_b.logical_index)
        .await
        .expect("load bad")
        .expect("head present");

    let base_bad = MockCasBlobStore::default();
    publish_initial_freshness_authority(&base_bad, &old_b, "inc-1", &clean_cuts(8), 100)
        .await
        .expect("init base bad");
    let racing_bad = RacingTransitionStore {
        inner: base_bad,
        injected: std::sync::atomic::AtomicBool::new(false),
        replacement: bad_head,
    };
    assert!(matches!(
        transition_freshness_authority_for_topology(&racing_bad, &old_b, &new_b, "inc-1", 300)
            .await,
        Err(Error::Fenced)
    ));
}
