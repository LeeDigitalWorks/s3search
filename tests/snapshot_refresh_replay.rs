#![forbid(unsafe_code)]

use s3search::checkpoint::{
    ChangedShardBitmap, DEFAULT_GROUP_GEN_REF_GROUP_SIZE, FreshnessBinding, FreshnessVerdict,
    GroupGenerationRef, MAX_GROUP_GEN_REF_UNCOMPRESSED_BYTES,
    MAX_SNAPSHOT_BITMAP_UNCOMPRESSED_BYTES, MemberCutState, build_group_generation_refs,
};
use s3v_format::ShardBitSet;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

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
