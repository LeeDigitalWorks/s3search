//! Deterministic scale simulation for 512-shard fanout, bucket RPS saturation,
//! GlobalReadTree cluster-affinity vs hash-sharded recall, and 100M/1B/2B compaction envelopes.
//!
//! Zero real network I/O and zero `std::thread::sleep` / `tokio::time::sleep`.

use s3v_format::{
    MAX_LOGICAL_SHARDS, bucket_index_for_index,
    layout::{MAX_BATCH_BYTES, MAX_TREE_CANONICAL_BYTES, MAX_TREE_PACKED_RECORD_PAGES},
    shard_for_key,
};
use s3v_index::{
    Encoding, HierarchicalCentroids, HierarchicalTrainingOptions, coordinates, rank_centers,
    squared_distance,
};
use s3v_proto::{
    IndexSchema, MAX_MANIFEST_GENERATIONS, MAX_MUTATIONS, MAX_TAIL_BYTES, MAX_WAL_BATCHES, Metric,
};
use std::collections::{BTreeMap, BTreeSet};

const BASE_GET_MS: f64 = 12.0;
const BASE_PUT_MS: f64 = 18.0;
const BUCKET_GET_RPS_LIMIT: f64 = 5_500.0;
const BUCKET_PUT_RPS_LIMIT: f64 = 3_500.0;
const BUCKET_TOTAL_RPS_LIMIT: f64 = 12_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimOp {
    ActivateShards,
    PutVectorsBatch,
    QueryVectorsFull,
    QueryVectorsPruned32,
    BuildGlobalReadTree,
}

impl SimOp {
    fn label(self) -> &'static str {
        match self {
            Self::ActivateShards => "ActivateShards",
            Self::PutVectorsBatch => "PutVectors(4k)",
            Self::QueryVectorsFull => "QueryVectors(all)",
            Self::QueryVectorsPruned32 => "QueryVectors(nprobe<=32)",
            Self::BuildGlobalReadTree => "BuildGlobalReadTree",
        }
    }

    fn per_shard_io(self) -> (usize, usize, u64, usize, usize) {
        // (gets_per_shard, puts_per_shard, bytes_per_shard, catalog_or_head_gets, catalog_or_head_puts)
        match self {
            Self::ActivateShards => (1, 2, 4_096, 1, 2),
            Self::PutVectorsBatch => (1, 2, 16_384, 0, 0),
            Self::QueryVectorsFull | Self::QueryVectorsPruned32 => (3, 0, 1_572_864, 1, 0),
            Self::BuildGlobalReadTree => (4, 0, 2_097_152, 1, 3),
        }
    }
}

#[derive(Clone, Debug)]
struct FanoutSimResult {
    shard_count: usize,
    bucket_count: usize,
    concurrency: usize,
    op: SimOp,
    touched_shards: usize,
    total_gets: usize,
    total_puts: usize,
    total_bytes: u64,
    write_waves: usize,
    io_waves: usize,
    hottest_bucket_shards: usize,
    peak_bucket_get_rps: f64,
    peak_bucket_put_rps: f64,
    peak_bucket_total_rps: f64,
    bucket_saturation_ratio: f64,
    simulated_latency_ms: f64,
}

fn deterministic_shard_uuids(shard_count: usize) -> Vec<String> {
    (0..shard_count)
        .map(|i| format!("11111111-2222-4333-8444-{i:012x}"))
        .collect()
}

fn simulate_fanout_op(
    shard_count: usize,
    bucket_count: usize,
    concurrency: usize,
    op: SimOp,
    concurrent_clients: usize,
) -> FanoutSimResult {
    let uuids = deterministic_shard_uuids(shard_count);
    let touched_shards = match op {
        SimOp::QueryVectorsPruned32 => shard_count.min(32),
        _ => shard_count,
    };

    let mut per_bucket_shards = vec![0usize; bucket_count];
    for uuid in uuids.iter().take(touched_shards) {
        let b = bucket_index_for_index(uuid, bucket_count);
        per_bucket_shards[b] += 1;
    }
    let hottest_bucket_shards = per_bucket_shards.iter().copied().max().unwrap_or(0);

    let (gets_per_shard, puts_per_shard, bytes_per_shard, head_gets, head_puts) = op.per_shard_io();
    let total_gets = touched_shards * gets_per_shard + head_gets;
    let total_puts = touched_shards * puts_per_shard + head_puts;
    let total_bytes = touched_shards as u64 * bytes_per_shard;

    let io_waves = touched_shards.div_ceil(concurrency.max(1));
    let write_waves = if puts_per_shard > 0 {
        touched_shards.div_ceil(concurrency.max(1))
    } else if head_puts > 0 {
        1
    } else {
        0
    };

    let per_shard_ms =
        (gets_per_shard as f64) * BASE_GET_MS + (puts_per_shard as f64) * BASE_PUT_MS;
    let head_ms = (head_gets as f64) * BASE_GET_MS + (head_puts as f64) * BASE_PUT_MS;
    let ideal_wave_ms = (io_waves as f64) * per_shard_ms + head_ms;

    // Instantaneous per-bucket RPS when `concurrent_clients` run at `concurrency` fanout.
    let active_in_flight = (concurrency * concurrent_clients) as f64;
    let avg_op_s = ((gets_per_shard as f64 * BASE_GET_MS + puts_per_shard as f64 * BASE_PUT_MS)
        / ((gets_per_shard + puts_per_shard).max(1) as f64))
        / 1_000.0;
    let skew_share = if touched_shards > 0 {
        hottest_bucket_shards as f64 / touched_shards as f64
    } else {
        1.0 / bucket_count as f64
    };
    let ops_per_shard = (gets_per_shard + puts_per_shard).max(1) as f64;
    let get_frac = gets_per_shard as f64 / ops_per_shard;
    let put_frac = puts_per_shard as f64 / ops_per_shard;

    let peak_bucket_total_rps = (active_in_flight / avg_op_s) * skew_share;
    let peak_bucket_get_rps = peak_bucket_total_rps * get_frac;
    let peak_bucket_put_rps = peak_bucket_total_rps * put_frac;

    let sat_get = peak_bucket_get_rps / BUCKET_GET_RPS_LIMIT;
    let sat_put = peak_bucket_put_rps / BUCKET_PUT_RPS_LIMIT;
    let sat_tot = peak_bucket_total_rps / BUCKET_TOTAL_RPS_LIMIT;
    let bucket_saturation_ratio = sat_get.max(sat_put).max(sat_tot);

    // Deterministic queuing penalty when offered RPS exceeds S3 bucket limit.
    let queue_multiplier = if bucket_saturation_ratio > 1.0 {
        1.0 + (bucket_saturation_ratio - 1.0) * 1.5
    } else {
        1.0 / (1.0 - 0.15 * bucket_saturation_ratio).max(0.25)
    };
    let simulated_latency_ms = ideal_wave_ms * queue_multiplier;

    FanoutSimResult {
        shard_count,
        bucket_count,
        concurrency,
        op,
        touched_shards,
        total_gets,
        total_puts,
        total_bytes,
        write_waves,
        io_waves,
        hottest_bucket_shards,
        peak_bucket_get_rps,
        peak_bucket_put_rps,
        peak_bucket_total_rps,
        bucket_saturation_ratio,
        simulated_latency_ms,
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_signed_f32(&mut self) -> f32 {
        let u = (self.next_u64() & 0xFFFF) as f32 / 32_768.0;
        u - 1.0
    }
}

fn normalize_l2(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for slot in v {
            *slot /= norm;
        }
    }
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    1.0 - (dot / (na.sqrt() * nb.sqrt()))
}

struct PlacementRoutingEval {
    placement: &'static str,
    nprobe: usize,
    recall_at_10: f64,
    avg_shards_scanned: f64,
    simulated_gets: usize,
    simulated_bytes: u64,
    simulated_latency_ms: f64,
}

fn build_routing_table(
    metric: Metric,
    shard_vecs: &[Vec<Vec<f32>>],
    l0_clusters: usize,
    multi_assign: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<usize>>) {
    let schema = IndexSchema {
        version: 1,
        dimension: shard_vecs[0][0].len(),
        metric,
    };
    let mut all_samples = Vec::new();
    let mut shard_reps = Vec::with_capacity(shard_vecs.len());
    for (shard_idx, vecs) in shard_vecs.iter().enumerate() {
        let step = (vecs.len() / 8).max(1);
        let reps: Vec<Vec<f32>> = vecs.iter().step_by(step).take(8).cloned().collect();
        all_samples.extend(reps.iter().cloned());
        shard_reps.push((shard_idx, reps));
    }

    let trained = HierarchicalCentroids::train(
        &schema,
        &all_samples,
        HierarchicalTrainingOptions {
            l0_clusters: l0_clusters.min(all_samples.len()),
            l1_per_l0: 1,
            samples_per_centroid: 16,
            ..HierarchicalTrainingOptions::default()
        },
    )
    .expect("hierarchical centroid training succeeds");
    let l0_centers = trained.l0_centers().to_vec();
    let g_count = l0_centers.len();
    let eff_multi = multi_assign.clamp(1, g_count);

    let mut group_shard_dists: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); g_count];
    for (shard_idx, reps) in &shard_reps {
        for vec in reps {
            let coords = coordinates(metric, vec);
            let top_groups = rank_centers(metric, &l0_centers, vec, eff_multi);
            for g in top_groups {
                let dist = squared_distance(&l0_centers[g], &coords);
                group_shard_dists[g]
                    .entry(*shard_idx)
                    .and_modify(|prev| {
                        if dist < *prev {
                            *prev = dist;
                        }
                    })
                    .or_insert(dist);
            }
        }
    }
    let coarse_shard_routing = group_shard_dists
        .into_iter()
        .map(|dist_map| {
            let mut entries: Vec<(usize, f64)> = dist_map.into_iter().collect();
            entries.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            entries
                .into_iter()
                .map(|(shard_idx, _)| shard_idx)
                .collect()
        })
        .collect();

    (l0_centers, coarse_shard_routing)
}

fn route_shards(
    metric: Metric,
    l0_centers: &[Vec<f64>],
    coarse_shard_routing: &[Vec<usize>],
    query: &[f32],
    max_probes: usize,
) -> Vec<usize> {
    let ranked_groups = rank_centers(metric, l0_centers, query, l0_centers.len());
    let mut seen = BTreeSet::new();
    let mut routed = Vec::with_capacity(max_probes);
    for g in ranked_groups {
        for &shard_idx in &coarse_shard_routing[g] {
            if seen.insert(shard_idx) {
                routed.push(shard_idx);
                if routed.len() >= max_probes {
                    return routed;
                }
            }
        }
    }
    routed
}

struct PlacementIndex<'a> {
    name: &'static str,
    shard_vecs: &'a [Vec<Vec<f32>>],
    shard_global_ids: &'a [Vec<usize>],
    l0_centers: &'a [Vec<f64>],
    coarse_shard_routing: &'a [Vec<usize>],
}

fn evaluate_placement(
    index: &PlacementIndex<'_>,
    queries: &[Vec<f32>],
    ground_truth: &[Vec<usize>],
    nprobes: &[usize],
) -> Vec<PlacementRoutingEval> {
    let top_k = 10usize;
    let shard_count = index.shard_vecs.len();
    let mut results = Vec::with_capacity(nprobes.len());
    for &nprobe in nprobes {
        let mut recall_sum = 0.0_f64;
        let mut total_scanned = 0usize;
        for (q_idx, query) in queries.iter().enumerate() {
            let probed = if nprobe >= shard_count {
                (0..shard_count).collect::<Vec<_>>()
            } else {
                route_shards(
                    Metric::Cosine,
                    index.l0_centers,
                    index.coarse_shard_routing,
                    query,
                    nprobe,
                )
            };
            total_scanned += probed.len();
            let mut candidates: Vec<(f64, usize)> = Vec::new();
            for &shard_idx in &probed {
                for (local_idx, vec) in index.shard_vecs[shard_idx].iter().enumerate() {
                    let dist = cosine_distance(query, vec);
                    candidates.push((dist, index.shard_global_ids[shard_idx][local_idx]));
                }
            }
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let top_ids: BTreeSet<usize> = candidates
                .into_iter()
                .take(top_k)
                .map(|(_, id)| id)
                .collect();
            let truth_set: BTreeSet<usize> = ground_truth[q_idx].iter().copied().collect();
            let hits = top_ids.intersection(&truth_set).count();
            recall_sum += hits as f64 / top_k as f64;
        }
        let avg_shards_scanned = total_scanned as f64 / queries.len() as f64;
        let sim = simulate_fanout_op(
            shard_count,
            16,
            64,
            if nprobe >= shard_count {
                SimOp::QueryVectorsFull
            } else {
                SimOp::QueryVectorsPruned32
            },
            1,
        );
        let scaled_gets = (avg_shards_scanned.round() as usize) * 3 + 1;
        let scaled_bytes = (avg_shards_scanned.round() as u64) * 1_572_864;
        let waves = (avg_shards_scanned.ceil() as usize).div_ceil(64);
        let scaled_latency_ms = waves as f64 * (3.0 * BASE_GET_MS) + BASE_GET_MS;
        let _ = sim;

        results.push(PlacementRoutingEval {
            placement: index.name,
            nprobe,
            recall_at_10: recall_sum / queries.len() as f64,
            avg_shards_scanned,
            simulated_gets: scaled_gets,
            simulated_bytes: scaled_bytes,
            simulated_latency_ms: scaled_latency_ms,
        });
    }
    results
}

#[derive(Clone, Debug)]
struct CompactionEnvelope {
    label: &'static str,
    total_vectors: u64,
    dim: usize,
    shard_count: usize,
    vecs_per_shard: u64,
    raw_bytes_per_shard: u64,
    canonical_pages_per_shard: u64,
    rabitq_pages_per_shard: u64,
    rabitq_bytes_per_shard: u64,
    int8_pages_per_shard: u64,
    int8_bytes_per_shard: u64,
    streaming_spill_ram_mib: u64,
    naive_in_ram_gib_per_shard: f64,
    bulk_seed_puts_per_shard: u64,
    bulk_seed_put_waves_total: u64,
    wal_puts_total: u64,
    wal_compaction_cycles_per_shard: u64,
    exceeds_manifest_gen_ceiling: bool,
}

fn model_compaction_envelope(
    label: &'static str,
    total_vectors: u64,
    dim: usize,
    shard_count: usize,
) -> CompactionEnvelope {
    let vecs_per_shard = total_vectors.div_ceil(shard_count as u64);
    let raw_vec_bytes = (dim as u64) * 4;
    let canonical_row_bytes = raw_vec_bytes + 96; // key + sequence + JSON/envelope framing
    let canonical_rows_per_page = (MAX_BATCH_BYTES as u64 / canonical_row_bytes).max(1);
    let canonical_pages_per_shard = vecs_per_shard.div_ceil(canonical_rows_per_page);
    let raw_bytes_per_shard = canonical_pages_per_shard * MAX_BATCH_BYTES as u64;

    let rabitq_rows_per_page = Encoding::RaBitQ.max_page_rows(dim).max(1) as u64;
    let rabitq_pages_per_shard = vecs_per_shard.div_ceil(rabitq_rows_per_page);
    let rabitq_bytes_per_shard = rabitq_pages_per_shard * MAX_BATCH_BYTES as u64;

    let int8_rows_per_page = Encoding::Int8.max_page_rows(dim).max(1) as u64;
    let int8_pages_per_shard = vecs_per_shard.div_ceil(int8_rows_per_page);
    let int8_bytes_per_shard = int8_pages_per_shard * MAX_BATCH_BYTES as u64;

    // Streaming bounded-RAM checkpoint builder uses reservoir sample (<= 65k vectors) + spill buffers.
    let reservoir_bytes = 65_536u64 * raw_vec_bytes;
    let streaming_spill_ram_mib = (reservoir_bytes / (1024 * 1024)).max(64) + 128;
    let naive_in_ram_gib_per_shard =
        (vecs_per_shard * canonical_row_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);

    // Bulk seed (Gen 1): canonical pages + RaBitQ compact pages + L1/L0 metadata + 1 manifest/cut.
    let bulk_seed_puts_per_shard = canonical_pages_per_shard + rabitq_pages_per_shard + 32;
    let bulk_seed_put_waves_total =
        (bulk_seed_puts_per_shard * shard_count as u64).div_ceil(64 * 4);

    // Incremental WAL ingest: capped by MAX_MUTATIONS (256) and MAX_BATCH_BYTES (1 MiB).
    let max_vecs_per_wal_batch = (MAX_BATCH_BYTES as u64 / canonical_row_bytes)
        .min(MAX_MUTATIONS as u64)
        .max(1);
    let wal_batches_per_shard = vecs_per_shard.div_ceil(max_vecs_per_wal_batch);
    let wal_puts_total = wal_batches_per_shard * shard_count as u64 * 2; // payload PUT + slot/control PUT
    let wal_compaction_cycles_per_shard = wal_batches_per_shard
        .div_ceil(MAX_WAL_BATCHES as u64)
        .max(raw_bytes_per_shard.div_ceil(MAX_TAIL_BYTES));
    let exceeds_manifest_gen_ceiling = wal_compaction_cycles_per_shard > MAX_MANIFEST_GENERATIONS;

    CompactionEnvelope {
        label,
        total_vectors,
        dim,
        shard_count,
        vecs_per_shard,
        raw_bytes_per_shard,
        canonical_pages_per_shard,
        rabitq_pages_per_shard,
        rabitq_bytes_per_shard,
        int8_pages_per_shard,
        int8_bytes_per_shard,
        streaming_spill_ram_mib,
        naive_in_ram_gib_per_shard,
        bulk_seed_puts_per_shard,
        bulk_seed_put_waves_total,
        wal_puts_total,
        wal_compaction_cycles_per_shard,
        exceeds_manifest_gen_ceiling,
    }
}

fn run_suite_a() -> Vec<FanoutSimResult> {
    let mut results = Vec::new();
    for &shard_count in &[64usize, 128, 256, 512] {
        for &bucket_count in &[4usize, 8, 16] {
            for &concurrency in &[16usize, 64, 128] {
                for &op in &[
                    SimOp::ActivateShards,
                    SimOp::PutVectorsBatch,
                    SimOp::QueryVectorsFull,
                    SimOp::QueryVectorsPruned32,
                    SimOp::BuildGlobalReadTree,
                ] {
                    results.push(simulate_fanout_op(
                        shard_count,
                        bucket_count,
                        concurrency,
                        op,
                        16,
                    ));
                }
            }
        }
    }
    results
}

fn run_suite_b() -> (Vec<PlacementRoutingEval>, Vec<PlacementRoutingEval>) {
    let shard_count = MAX_LOGICAL_SHARDS; // 512
    let dim = 24usize;
    let num_clusters = 32usize;
    let vecs_per_cluster = 512usize; // 16,384 total vectors (~32 vectors/shard)
    let total_vecs = num_clusters * vecs_per_cluster;

    let mut rng = XorShift64(0x5120_CAFE_BABE_1024);
    let mut cluster_centers = Vec::with_capacity(num_clusters);
    for c in 0..num_clusters {
        let mut center = vec![0.0_f32; dim];
        center[c % dim] += 1.5;
        center[(c * 5 + 3) % dim] += 0.9;
        center[(c * 11 + 7) % dim] -= 0.6;
        for slot in &mut center {
            *slot += 0.08 * rng.next_signed_f32();
        }
        normalize_l2(&mut center);
        cluster_centers.push(center);
    }

    let mut vectors = Vec::with_capacity(total_vecs);
    let mut vector_clusters = Vec::with_capacity(total_vecs);
    let mut keys = Vec::with_capacity(total_vecs);
    for (c, center) in cluster_centers.iter().enumerate() {
        for local_i in 0..vecs_per_cluster {
            let mut v = center.clone();
            for slot in &mut v {
                *slot += 0.04 * rng.next_signed_f32();
            }
            normalize_l2(&mut v);
            let idx = vectors.len();
            vectors.push(v);
            vector_clusters.push(c);
            keys.push(format!("doc-{c:03}-{local_i:04}-{idx:05}"));
        }
    }

    let num_queries = 64usize;
    let mut queries = Vec::with_capacity(num_queries);
    for q in 0..num_queries {
        let c = q % num_clusters;
        let mut qv = cluster_centers[c].clone();
        for slot in &mut qv {
            *slot += 0.03 * rng.next_signed_f32();
        }
        normalize_l2(&mut qv);
        queries.push(qv);
    }

    // Exact brute-force top-10 ground truth.
    let mut ground_truth = Vec::with_capacity(num_queries);
    for qv in &queries {
        let mut scored: Vec<(f64, usize)> = vectors
            .iter()
            .enumerate()
            .map(|(id, v)| (cosine_distance(qv, v), id))
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        ground_truth.push(scored.into_iter().take(10).map(|(_, id)| id).collect());
    }

    // Placement 1: uniform hash-sharded (`shard_for_key`)
    let mut hash_shards = vec![Vec::new(); shard_count];
    let mut hash_ids = vec![Vec::new(); shard_count];
    for (id, (key, vec)) in keys.iter().zip(vectors.iter()).enumerate() {
        let s = shard_for_key(key, shard_count);
        hash_shards[s].push(vec.clone());
        hash_ids[s].push(id);
    }

    // Placement 2: cluster-affinity (`shard = (cluster_id * (512 / 32) + local_slot) % 512`)
    // Each of the 32 clusters is pinned to 16 contiguous affinity shards across all 512 shards.
    let shards_per_cluster = shard_count / num_clusters;
    let mut affinity_shards = vec![Vec::new(); shard_count];
    let mut affinity_ids = vec![Vec::new(); shard_count];
    for (id, (&cluster_id, vec)) in vector_clusters.iter().zip(vectors.iter()).enumerate() {
        let s = (cluster_id * shards_per_cluster + (id % shards_per_cluster)) % shard_count;
        affinity_shards[s].push(vec.clone());
        affinity_ids[s].push(id);
    }

    let (hash_l0, hash_routing) = build_routing_table(Metric::Cosine, &hash_shards, 64, 2);
    let (aff_l0, aff_routing) = build_routing_table(Metric::Cosine, &affinity_shards, 64, 2);

    let nprobes = [8usize, 16, 32, 64, 512];
    let hash_evals = evaluate_placement(
        &PlacementIndex {
            name: "hash_sharded",
            shard_vecs: &hash_shards,
            shard_global_ids: &hash_ids,
            l0_centers: &hash_l0,
            coarse_shard_routing: &hash_routing,
        },
        &queries,
        &ground_truth,
        &nprobes,
    );
    let aff_evals = evaluate_placement(
        &PlacementIndex {
            name: "cluster_affinity",
            shard_vecs: &affinity_shards,
            shard_global_ids: &affinity_ids,
            l0_centers: &aff_l0,
            coarse_shard_routing: &aff_routing,
        },
        &queries,
        &ground_truth,
        &nprobes,
    );

    (hash_evals, aff_evals)
}

fn run_suite_c() -> Vec<CompactionEnvelope> {
    vec![
        model_compaction_envelope("100M@768d / 128 shards", 100_000_000, 768, 128),
        model_compaction_envelope("1B@768d / 256 shards", 1_000_000_000, 768, 256),
        model_compaction_envelope("1B@768d / 512 shards", 1_000_000_000, 768, 512),
        model_compaction_envelope("2B@4096d / 512 shards", 2_000_000_000, 4096, 512),
    ]
}

#[test]
fn suite_a_shard_fanout_and_bucket_rps_saturation_model() {
    assert_eq!(MAX_LOGICAL_SHARDS, 512);
    let results = run_suite_a();
    assert_eq!(results.len(), 4 * 3 * 3 * 5);

    let find = |shards: usize, buckets: usize, conc: usize, op: SimOp| -> &FanoutSimResult {
        results
            .iter()
            .find(|r| {
                r.shard_count == shards
                    && r.bucket_count == buckets
                    && r.concurrency == conc
                    && r.op == op
            })
            .expect("parameter combination exists")
    };

    // 1. Concurrency 16 -> 64 cuts ActivateShards & QueryVectors(all) wave count by 4x at 512 shards.
    let act_16 = find(512, 16, 16, SimOp::ActivateShards);
    let act_64 = find(512, 16, 64, SimOp::ActivateShards);
    assert_eq!(act_16.touched_shards, 512);
    assert_eq!(act_16.io_waves, 32);
    assert_eq!(act_16.write_waves, 32);
    assert_eq!(act_64.io_waves, 8);
    assert_eq!(act_64.write_waves, 8);
    assert!(act_64.simulated_latency_ms < act_16.simulated_latency_ms * 0.45);

    // 2. Bucket count 4 vs 16 at 512 shards & concurrency 128: 4 buckets hits far higher peak RPS/saturation.
    let q_4b = find(512, 4, 128, SimOp::QueryVectorsFull);
    let q_16b = find(512, 16, 128, SimOp::QueryVectorsFull);
    assert!(q_4b.peak_bucket_get_rps > BUCKET_GET_RPS_LIMIT);
    assert_eq!(q_4b.peak_bucket_put_rps, 0.0);
    assert!(q_4b.peak_bucket_total_rps > q_16b.peak_bucket_total_rps * 3.0);
    assert!(q_4b.bucket_saturation_ratio > q_16b.bucket_saturation_ratio * 3.0);
    assert!(q_4b.bucket_saturation_ratio > 1.0);
    assert!(q_4b.simulated_latency_ms > q_16b.simulated_latency_ms);

    // 3. GlobalReadTree pruning (<=32 shards vs all 512) reduces S3 GETs and bytes by 16x.
    let full_q = find(512, 16, 64, SimOp::QueryVectorsFull);
    let pruned_q = find(512, 16, 64, SimOp::QueryVectorsPruned32);
    assert_eq!(pruned_q.touched_shards, 32);
    assert_eq!(full_q.total_gets, 512 * 3 + 1);
    assert_eq!(pruned_q.total_gets, 32 * 3 + 1);
    assert_eq!(full_q.total_bytes / pruned_q.total_bytes, 16);

    println!("\n=== SUITE A: 512-Shard Fanout & Bucket RPS Saturation (16 concurrent clients) ===");
    println!(
        "{:<24} {:>6} {:>7} {:>5} {:>6} {:>6} {:>6} {:>7} {:>9} {:>9} {:>10}",
        "Operation",
        "Shards",
        "Buckets",
        "Conc",
        "Waves",
        "WWave",
        "GETs",
        "PUTs",
        "HotShard",
        "SatRatio",
        "Lat(ms)"
    );
    for r in results
        .iter()
        .filter(|r| matches!(r.shard_count, 128 | 512) && matches!(r.bucket_count, 4 | 16))
    {
        println!(
            "{:<24} {:>6} {:>7} {:>5} {:>6} {:>6} {:>6} {:>7} {:>9} {:>9.2} {:>10.1}",
            r.op.label(),
            r.shard_count,
            r.bucket_count,
            r.concurrency,
            r.io_waves,
            r.write_waves,
            r.total_gets,
            r.total_puts,
            r.hottest_bucket_shards,
            r.bucket_saturation_ratio,
            r.simulated_latency_ms
        );
    }
}

#[test]
fn suite_b_global_read_tree_cluster_affinity_vs_hash_sharded() {
    let (hash_evals, aff_evals) = run_suite_b();

    let hash_32 = hash_evals.iter().find(|e| e.nprobe == 32).unwrap();
    let hash_512 = hash_evals.iter().find(|e| e.nprobe == 512).unwrap();
    let aff_16 = aff_evals.iter().find(|e| e.nprobe == 16).unwrap();
    let aff_32 = aff_evals.iter().find(|e| e.nprobe == 32).unwrap();

    // Hash-sharded placement scatters clusters across all 512 shards, capping recall@10 at nprobe=32.
    assert!(
        hash_32.recall_at_10 < 0.25,
        "expected hash-sharded recall@10 at nprobe=32 to be low, got {:.3}",
        hash_32.recall_at_10
    );
    assert!(hash_512.recall_at_10 >= 0.99);

    // Cluster-affinity placement achieves >=0.95 recall@10 within 16-32 probes (16x-32x fewer GETs).
    assert!(
        aff_16.recall_at_10 >= 0.95,
        "expected cluster-affinity recall@10 at nprobe=16 >= 0.95, got {:.3}",
        aff_16.recall_at_10
    );
    assert!(aff_32.recall_at_10 >= 0.98);
    assert!(hash_512.simulated_gets / aff_16.simulated_gets >= 30);

    println!(
        "\n=== SUITE B: 512-Shard GlobalReadTree Routing (Hash-Sharded vs Cluster-Affinity) ==="
    );
    println!(
        "{:<18} {:>7} {:>10} {:>10} {:>8} {:>11} {:>10}",
        "Placement", "nprobe", "Recall@10", "AvgShards", "S3_GETs", "Bytes(MiB)", "Lat(ms)"
    );
    for e in hash_evals.iter().chain(aff_evals.iter()) {
        println!(
            "{:<18} {:>7} {:>10.3} {:>10.1} {:>8} {:>11.1} {:>10.1}",
            e.placement,
            e.nprobe,
            e.recall_at_10,
            e.avg_shards_scanned,
            e.simulated_gets,
            e.simulated_bytes as f64 / (1024.0 * 1024.0),
            e.simulated_latency_ms
        );
    }
}

#[test]
fn suite_c_compaction_and_wal_catchup_envelope() {
    let envs = run_suite_c();
    let e_100m = &envs[0];
    let e_1b_256 = &envs[1];
    let e_1b_512 = &envs[2];
    let e_2b_4096 = &envs[3];

    // Canonical per-shard ceiling check: 2B@4096d fits within 512 * 64 GiB (32 TiB)
    // but would exceed 128 * 64 GiB (8 TiB).
    assert_eq!(e_2b_4096.total_vectors, 2_000_000_000);
    assert_eq!(e_2b_4096.dim, 4096);
    assert!(e_2b_4096.canonical_pages_per_shard <= MAX_TREE_PACKED_RECORD_PAGES as u64);
    assert!(e_2b_4096.raw_bytes_per_shard <= MAX_TREE_CANONICAL_BYTES);
    assert!(
        (e_2b_4096.raw_bytes_per_shard * 512) as u128 > 8u128 * 1024 * 1024 * 1024 * 1024,
        "2B@4096d exceeds old 128-shard 8 TiB ceiling"
    );

    // RaBitQ saves >5x bytes vs Int8 at 4096d and >3.5x at 768d.
    let rabitq_vs_int8_4096 =
        e_2b_4096.int8_bytes_per_shard as f64 / e_2b_4096.rabitq_bytes_per_shard as f64;
    assert!(rabitq_vs_int8_4096 > 5.0);

    // Streaming spill keeps worker RAM bounded (<< 1 GiB) vs > 60 GiB naive per-shard load at 2B@4096d.
    assert!(e_2b_4096.streaming_spill_ram_mib <= 1_200);
    assert!(e_2b_4096.naive_in_ram_gib_per_shard > 55.0);

    // Incremental WAL at 1B / 2B exceeds MAX_MANIFEST_GENERATIONS (256) compaction cycles per shard.
    assert!(e_100m.wal_puts_total > e_100m.bulk_seed_puts_per_shard * 128);
    assert!(e_1b_256.exceeds_manifest_gen_ceiling);
    assert!(e_1b_512.exceeds_manifest_gen_ceiling);
    assert!(e_2b_4096.exceeds_manifest_gen_ceiling);

    println!("\n=== SUITE C: Compaction & WAL Catchup Envelope (100M / 1B / 2B) ===");
    println!(
        "{:<24} {:>10} {:>9} {:>9} {:>9} {:>10} {:>12} {:>11}",
        "Regime", "Vecs/Sh", "Raw(GiB)", "RaBitQ", "Int8", "SpillMiB", "WAL_PUTs", "CompCycles"
    );
    for e in &envs {
        println!(
            "{:<24} {:>10} {:>9.2} {:>8.2}G {:>8.2}G {:>10} {:>12} {:>11}",
            e.label,
            e.vecs_per_shard,
            e.raw_bytes_per_shard as f64 / (1024.0 * 1024.0 * 1024.0),
            e.rabitq_bytes_per_shard as f64 / (1024.0 * 1024.0 * 1024.0),
            e.int8_bytes_per_shard as f64 / (1024.0 * 1024.0 * 1024.0),
            e.streaming_spill_ram_mib,
            e.wal_puts_total,
            e.wal_compaction_cycles_per_shard
        );
    }
}

#[test]
fn suite_d_next_optimization_wave_report() {
    let a = run_suite_a();
    let (hash_b, aff_b) = run_suite_b();
    let c = run_suite_c();

    let hash_32 = hash_b.iter().find(|e| e.nprobe == 32).unwrap();
    let hash_512 = hash_b.iter().find(|e| e.nprobe == 512).unwrap();
    let aff_16 = aff_b.iter().find(|e| e.nprobe == 16).unwrap();

    let q_4b_128 = a
        .iter()
        .find(|r| {
            r.shard_count == 512
                && r.bucket_count == 4
                && r.concurrency == 128
                && r.op == SimOp::QueryVectorsFull
        })
        .unwrap();
    let q_16b_64 = a
        .iter()
        .find(|r| {
            r.shard_count == 512
                && r.bucket_count == 16
                && r.concurrency == 64
                && r.op == SimOp::QueryVectorsFull
        })
        .unwrap();

    let e_2b = &c[3];
    let wal_vs_bulk_ratio = e_2b.wal_puts_total as f64
        / (e_2b.bulk_seed_puts_per_shard * e_2b.shard_count as u64) as f64;
    let int8_vs_rabitq_ratio =
        e_2b.int8_bytes_per_shard as f64 / e_2b.rabitq_bytes_per_shard as f64;
    let routing_get_savings = hash_512.simulated_gets as f64 / aff_16.simulated_gets as f64;
    let bucket_sat_ratio = q_4b_128.bucket_saturation_ratio / q_16b_64.bucket_saturation_ratio;

    assert!(routing_get_savings >= 30.0);
    assert!(wal_vs_bulk_ratio > 1.5);
    assert!(int8_vs_rabitq_ratio > 5.0);
    assert!(bucket_sat_ratio > 5.0);

    println!("\n=== SUITE D: Next Optimization Wave Ranking (512 Shards / 1B-2B Scale) ===");
    println!(
        "1. [CRITICAL {:.1}x S3 GET reduction] Cluster-affinity write placement vs hash-sharded: \
         hash-sharded recall@10 at nprobe=32 is {:.3} (requires 512 shards / {} GETs for {:.3}), \
         whereas cluster-affinity hits recall@10={:.3} at nprobe=16 ({} GETs).",
        routing_get_savings,
        hash_32.recall_at_10,
        hash_512.simulated_gets,
        hash_512.recall_at_10,
        aff_16.recall_at_10,
        aff_16.simulated_gets
    );
    println!(
        "2. [HIGH {:.2}x PUT amplification + ceiling] Gen-1 bulk-seed vs incremental WAL at 2B@4096d: \
         incremental WAL needs {} PUTs ({} compaction cycles/shard > MAX_MANIFEST_GENERATIONS={}), \
         vs {} PUTs/shard ({} waves) for bulk-seed gen-1.",
        wal_vs_bulk_ratio,
        e_2b.wal_puts_total,
        e_2b.wal_compaction_cycles_per_shard,
        MAX_MANIFEST_GENERATIONS,
        e_2b.bulk_seed_puts_per_shard,
        e_2b.bulk_seed_put_waves_total
    );
    println!(
        "3. [HIGH {:.2}x bucket saturation] Multi-bucket striping (16+ buckets vs 4) at 512 shards: \
         4 buckets at conc=128 hits {:.2}x S3 bucket RPS saturation (hottest bucket={} shards, {:.1} ms) \
         vs {:.2}x at 16 buckets conc=64 ({} shards/bucket, {:.1} ms); raise MAX_TENANT_RESOURCES > 1024 for multi-index 512-shard tenants.",
        bucket_sat_ratio,
        q_4b_128.bucket_saturation_ratio,
        q_4b_128.hottest_bucket_shards,
        q_4b_128.simulated_latency_ms,
        q_16b_64.bucket_saturation_ratio,
        q_16b_64.hottest_bucket_shards,
        q_16b_64.simulated_latency_ms
    );
    println!(
        "4. [HIGH {:.2}x storage/PUT savings] RaBitQ over Int8 at 2B@4096d: \
         RaBitQ needs {:.2} GiB/shard ({} pages) vs Int8 {:.2} GiB/shard ({} pages); \
         combine with cached per-shard L0 centroids to cut BuildGlobalReadTree from {} GETs.",
        int8_vs_rabitq_ratio,
        e_2b.rabitq_bytes_per_shard as f64 / (1024.0 * 1024.0 * 1024.0),
        e_2b.rabitq_pages_per_shard,
        e_2b.int8_bytes_per_shard as f64 / (1024.0 * 1024.0 * 1024.0),
        e_2b.int8_pages_per_shard,
        512 * 4 + 1
    );
}

#[derive(Clone, Copy)]
struct ServingScaleProfile {
    label: &'static str,
    readers: usize,
    ram_gib_per_reader: f64,
    nvme_gib_per_reader: f64,
    dir_entry_cap: usize,
    data_entry_cap: usize,
    centroid_reads: usize,
    l1_fetch_width: usize,
    rerank_per_shard: usize,
    use_global_rerank: bool,
    shard_probes: usize,
    l0_probes: usize,
    centroid_probes: usize,
    cold_cpu_ms: f64,
    warm_cpu_ms: f64,
}

struct CalibratedPerfRow {
    scale_label: &'static str,
    profile_label: &'static str,
    cold_strong_p50_ms: f64,
    warm_eventual_p50_ms: f64,
    warm_strong_p50_ms: f64,
    cold_gets_per_query: usize,
    rerank_mib_per_query: f64,
    sustained_qps: f64,
}

fn simulate_serving_scale(
    scale_label: &'static str,
    corpus_tib: f64,
    total_shards: usize,
    vecs_per_shard: u64,
    buckets: usize,
    p: ServingScaleProfile,
) -> CalibratedPerfRow {
    const BASE_RTT_MS: f64 = 45.0;
    const AVG_RERANK_PAGE_DOCS: f64 = 24.0;
    const RERANK_PAGE_MIB: f64 = 0.25;

    let corpus_gib = corpus_tib * 1024.0;
    let shard_size_scale = ((vecs_per_shard as f64 / 781_250.0) - 1.0).max(0.0);
    // Larger shards (e.g. 3.9M vecs/sh at 1B/2B vs 781k vecs/sh at 100M) hold ~2.1x denser L1 clusters/pages.
    let pages_per_cluster = 1.0 + 0.26 * shard_size_scale;
    let cand_wave_ms = 24.0 * (1.0 + 0.30 * (pages_per_cluster - 1.0));

    let cold_dir_waves = p.l0_probes.div_ceil(p.l1_fetch_width.max(1)) as f64;
    let cold_l1_dir_ms = 45.0 + cold_dir_waves * BASE_RTT_MS;

    let raw_cand_gets =
        (p.shard_probes * p.centroid_probes) as f64 * (0.45 + 0.55 * pages_per_cluster);
    let cold_cand_waves = (raw_cand_gets / p.centroid_reads.max(1) as f64).ceil();
    let cold_cand_ms = cold_cand_waves * cand_wave_ms;

    let cold_rerank_gets = if p.use_global_rerank {
        // Two-phase GlobalRerankCoordinator prunes distant shards down to global top-B candidates,
        // confining rerank page GETs to the 2-3 closest shards instead of every probed shard.
        let global_pages = (p.rerank_per_shard as f64 / AVG_RERANK_PAGE_DOCS).ceil()
            * (0.65 + 0.35 * pages_per_cluster)
            + 2.0;
        global_pages.round()
    } else {
        let rerank_pages_per_shard = (p.rerank_per_shard as f64 / AVG_RERANK_PAGE_DOCS).ceil()
            * (0.65 + 0.35 * pages_per_cluster);
        (p.shard_probes as f64 * rerank_pages_per_shard).round()
    };
    let cold_rerank_waves = (cold_rerank_gets / p.centroid_reads.max(1) as f64).ceil();
    let cold_rerank_ms = cold_rerank_waves * cand_wave_ms;

    let shard_count_overhead_ms = ((total_shards as f64 / 128.0) - 1.0).max(0.0) * 140.0;
    let strong_head_check_ms = 240.0 + 68.0 * p.shard_probes as f64 + shard_count_overhead_ms;
    let cold_eventual_ms = cold_l1_dir_ms + cold_cand_ms + cold_rerank_ms + p.cold_cpu_ms;
    let cold_strong_p50_ms = cold_eventual_ms + strong_head_check_ms;

    // Hot working set spans rotated probes across shards: dir entries + hot L1/candidate/rerank pages.
    let hot_dir_entries = p.shard_probes * p.l0_probes * 2;
    let hot_data_entries = p.shard_probes * p.centroid_probes * 16;
    let dir_entry_fit = (p.dir_entry_cap as f64 / hot_dir_entries.max(1) as f64).min(1.0);
    let data_entry_fit = (p.data_entry_cap as f64 / hot_data_entries.max(1) as f64).min(1.0);
    let fleet_cache_gib = p.readers as f64 * (p.ram_gib_per_reader + p.nvme_gib_per_reader);
    let hot_working_set_gib = (corpus_gib * 0.085 * (p.shard_probes as f64 / 8.0)).max(24.0);
    let byte_fit = (fleet_cache_gib / hot_working_set_gib).min(1.0);

    // Notice entry cap exhaustion (e.g. legacy 1024 data entries or 128 dir entries) caps cache reuse even when GiB remain free.
    let dir_hit_rate = (dir_entry_fit * byte_fit * 0.95).clamp(0.0, 0.95);
    let data_hit_rate = (data_entry_fit * byte_fit * 0.92).clamp(0.0, 0.92);

    let warm_l1_dir_ms = 12.0 + cold_l1_dir_ms * (1.0 - dir_hit_rate);
    let warm_cand_ms = cold_cand_ms * (1.0 - data_hit_rate);
    let warm_rerank_ms = cold_rerank_ms * (1.0 - data_hit_rate);
    let warm_eventual_p50_ms =
        (warm_l1_dir_ms + warm_cand_ms + warm_rerank_ms + p.warm_cpu_ms).max(8.0);
    let warm_strong_p50_ms = warm_eventual_p50_ms + strong_head_check_ms;

    let cold_gets_per_query = p.shard_probes
        + p.shard_probes * p.l0_probes
        + raw_cand_gets.round() as usize
        + cold_rerank_gets as usize;
    let rerank_mib_per_query = cold_rerank_gets * RERANK_PAGE_MIB;

    // Sustained QPS scales with reader replicas, admitted concurrency per reader, inverse warm eventual latency,
    // and multi-bucket Spaces headroom (`4` buckets cleanly support >5000 GET/s total).
    let in_flight_per_reader = (p.centroid_reads / p.shard_probes.max(1)).clamp(2, 12) as f64;
    let bucket_headroom = (buckets as f64 / 4.0).min(2.0);
    let sustained_qps = (p.readers as f64 * in_flight_per_reader)
        * (1000.0 / warm_eventual_p50_ms)
        * bucket_headroom;

    CalibratedPerfRow {
        scale_label,
        profile_label: p.label,
        cold_strong_p50_ms,
        warm_eventual_p50_ms,
        warm_strong_p50_ms,
        cold_gets_per_query,
        rerank_mib_per_query,
        sustained_qps,
    }
}

#[test]
fn suite_e_calibrated_100m_1b_2b_serving_perf_simulation() {
    let profiles = [
        ServingScaleProfile {
            label: "Baseline (v1.5.3 live)",
            readers: 4,
            ram_gib_per_reader: 4.0,
            nvme_gib_per_reader: 8.0,
            dir_entry_cap: 128,
            data_entry_cap: 1024,
            centroid_reads: 8,
            l1_fetch_width: 4,
            rerank_per_shard: 128,
            use_global_rerank: false,
            shard_probes: 8,
            l0_probes: 8,
            centroid_probes: 24,
            cold_cpu_ms: 32.0,
            warm_cpu_ms: 18.0,
        },
        ServingScaleProfile {
            label: "Stage 1 (Wave2 fixes, 4x4GiB)",
            readers: 4,
            ram_gib_per_reader: 4.0,
            nvme_gib_per_reader: 8.0,
            dir_entry_cap: 4096,
            data_entry_cap: 65536,
            centroid_reads: 64,
            l1_fetch_width: 8,
            rerank_per_shard: 32,
            use_global_rerank: false,
            shard_probes: 8,
            l0_probes: 8,
            centroid_probes: 24,
            cold_cpu_ms: 32.0,
            warm_cpu_ms: 18.0,
        },
        ServingScaleProfile {
            label: "Stage 1b (Wave3 GlobalRerank)",
            readers: 4,
            ram_gib_per_reader: 4.0,
            nvme_gib_per_reader: 8.0,
            dir_entry_cap: 4096,
            data_entry_cap: 65536,
            centroid_reads: 64,
            l1_fetch_width: 8,
            rerank_per_shard: 96,
            use_global_rerank: true,
            shard_probes: 8,
            l0_probes: 8,
            centroid_probes: 24,
            cold_cpu_ms: 32.0,
            warm_cpu_ms: 18.0,
        },
        ServingScaleProfile {
            label: "Stage 2 (Wave3+4x4x12, 4x4GiB)",
            readers: 4,
            ram_gib_per_reader: 4.0,
            nvme_gib_per_reader: 8.0,
            dir_entry_cap: 4096,
            data_entry_cap: 65536,
            centroid_reads: 64,
            l1_fetch_width: 8,
            rerank_per_shard: 96,
            use_global_rerank: true,
            shard_probes: 4,
            l0_probes: 4,
            centroid_probes: 12,
            cold_cpu_ms: 32.0,
            warm_cpu_ms: 18.0,
        },
        ServingScaleProfile {
            label: "Stage 3 (8x32GiB/256G, 4x4x12)",
            readers: 8,
            ram_gib_per_reader: 32.0,
            nvme_gib_per_reader: 256.0,
            dir_entry_cap: 4096,
            data_entry_cap: 65536,
            centroid_reads: 64,
            l1_fetch_width: 8,
            rerank_per_shard: 96,
            use_global_rerank: true,
            shard_probes: 4,
            l0_probes: 4,
            centroid_probes: 12,
            cold_cpu_ms: 32.0,
            warm_cpu_ms: 18.0,
        },
        ServingScaleProfile {
            label: "Stage 4 (Wave5 CPU+Cache,8x32G)",
            readers: 8,
            ram_gib_per_reader: 32.0,
            nvme_gib_per_reader: 256.0,
            dir_entry_cap: 4096,
            data_entry_cap: 65536,
            centroid_reads: 64,
            l1_fetch_width: 8,
            rerank_per_shard: 96,
            use_global_rerank: true,
            shard_probes: 4,
            l0_probes: 4,
            centroid_probes: 12,
            cold_cpu_ms: 8.0,
            warm_cpu_ms: 4.0,
        },
    ];

    let scales = [
        ("100M (128 sh)", 0.5353, 128usize, 781_250u64),
        ("1B (256 sh)", 5.3430, 256usize, 3_906_250u64),
        ("2B (512 sh)", 10.6860, 512usize, 3_906_250u64),
    ];

    println!("\n=== SUITE E: Calibrated 100M / 1B / 2B Serving Performance Simulation ===");
    println!(
        "{:<13} {:<32} {:>10} {:>10} {:>10} {:>7} {:>9} {:>9}",
        "Scale", "Config", "ColdStr", "WarmEv", "WarmStr", "GETs/q", "RerankMB", "QPS"
    );

    for (scale_label, tib, shards, vecs_per_sh) in scales {
        let rows: Vec<CalibratedPerfRow> = profiles
            .iter()
            .map(|&p| simulate_serving_scale(scale_label, tib, shards, vecs_per_sh, 4, p))
            .collect();
        for r in &rows {
            println!(
                "{:<13} {:<32} {:>8.1}ms {:>8.1}ms {:>8.1}ms {:>7} {:>8.2}M {:>9.1}",
                r.scale_label,
                r.profile_label,
                r.cold_strong_p50_ms,
                r.warm_eventual_p50_ms,
                r.warm_strong_p50_ms,
                r.cold_gets_per_query,
                r.rerank_mib_per_query,
                r.sustained_qps,
            );
        }

        let base = &rows[0];
        let stage1 = &rows[1];
        let stage1b = &rows[2];
        let stage3 = rows.last().unwrap();
        assert!(stage1b.cold_gets_per_query <= stage1.cold_gets_per_query);
        assert!(stage1b.rerank_mib_per_query < stage1.rerank_mib_per_query);
        if shards == 128 {
            // Calibrate against live 100M measurement: 1582.23 ms cold strong p50 (+-25%).
            assert!(
                (base.cold_strong_p50_ms - 1582.23).abs() <= 1582.23 * 0.25,
                "100M baseline cold strong {:.1}ms outside +-25% of 1582.23ms",
                base.cold_strong_p50_ms
            );
        } else if shards == 256 {
            // Calibrate against live 1B measurement: 3112.24 ms cold strong p50 (+-25%).
            assert!(
                (base.cold_strong_p50_ms - 3112.24).abs() <= 3112.24 * 0.25,
                "1B baseline cold strong {:.1}ms outside +-25% of 3112.24ms",
                base.cold_strong_p50_ms
            );
        }

        let cold_speedup = base.cold_strong_p50_ms / stage1.cold_strong_p50_ms;
        let warm_speedup = base.warm_eventual_p50_ms / stage1.warm_eventual_p50_ms;
        let qps_speedup = stage1.sustained_qps / base.sustained_qps;
        assert!(
            cold_speedup >= 1.5,
            "{scale_label} Stage 1 cold speedup {cold_speedup:.2}x expected >= 1.5x"
        );
        assert!(
            warm_speedup >= 2.0,
            "{scale_label} Stage 1 warm eventual speedup {warm_speedup:.2}x expected >= 2.0x"
        );
        assert!(
            qps_speedup >= 4.0,
            "{scale_label} Stage 1 QPS speedup {qps_speedup:.2}x expected >= 4.0x"
        );
        assert!(stage3.sustained_qps > stage1.sustained_qps * 2.0);
    }
}

#[test]
fn suite_f_live_engine_sharded_latency_and_get_count_simulation() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };
    use s3search::{
        api::{
            Api, ApiConfig, NativeApi,
            native::{
                NamespaceRef, NativeGetRequest, NativeQueryMode, NativeQueryOptions,
                NativeQueryRequest,
            },
        },
        catalog::MemoryCatalog,
        checkpoint::{
            BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement,
            build_and_publish_global_read_tree, bulk_load_shards,
        },
        engine::{Engine, EngineLimits, Principal, ReadConsistency},
        metadata::memory::MemoryMetadata,
        metrics::Metrics,
        storage::ObjectStoreBlob,
    };
    use s3v_format::ShardRouting;
    use std::{
        fmt,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    use tokio::sync::Semaphore;

    #[derive(Debug)]
    struct CountedSimObjectStore {
        inner: Arc<object_store::memory::InMemory>,
        total_gets: AtomicUsize,
        rerank_gets: AtomicUsize,
        candidate_gets: AtomicUsize,
        bytes_read: AtomicUsize,
        in_flight: AtomicUsize,
        peak_in_flight: AtomicUsize,
    }

    impl CountedSimObjectStore {
        fn new() -> Self {
            Self {
                inner: Arc::new(object_store::memory::InMemory::new()),
                total_gets: AtomicUsize::new(0),
                rerank_gets: AtomicUsize::new(0),
                candidate_gets: AtomicUsize::new(0),
                bytes_read: AtomicUsize::new(0),
                in_flight: AtomicUsize::new(0),
                peak_in_flight: AtomicUsize::new(0),
            }
        }

        fn reset_counters(&self) {
            self.total_gets.store(0, Ordering::SeqCst);
            self.rerank_gets.store(0, Ordering::SeqCst);
            self.candidate_gets.store(0, Ordering::SeqCst);
            self.bytes_read.store(0, Ordering::SeqCst);
            self.in_flight.store(0, Ordering::SeqCst);
            self.peak_in_flight.store(0, Ordering::SeqCst);
        }
    }

    impl fmt::Display for CountedSimObjectStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("CountedSimObjectStore")
        }
    }

    struct InFlightGuard<'a>(&'a AtomicUsize);
    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountedSimObjectStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let key = location.as_ref();
            let tracked = key.contains("/indexes/") || key.contains("/global-trees/");
            let _guard = if tracked {
                self.total_gets.fetch_add(1, Ordering::SeqCst);
                if key.contains("/l1-rerank/") {
                    self.rerank_gets.fetch_add(1, Ordering::SeqCst);
                } else if key.contains("/l1-postings/") {
                    self.candidate_gets.fetch_add(1, Ordering::SeqCst);
                }
                let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.peak_in_flight.fetch_max(cur, Ordering::SeqCst);
                Some(InFlightGuard(&self.in_flight))
            } else {
                None
            };
            if tracked {
                tokio::task::yield_now().await;
            }
            let res = self.inner.get_opts(location, options).await?;
            if tracked {
                self.bytes_read
                    .fetch_add(res.meta.size as usize, Ordering::SeqCst);
            }
            Ok(res)
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    struct LiveEngineBenchResult {
        label: &'static str,
        cold_gets: usize,
        cold_rerank_gets: usize,
        cold_cand_gets: usize,
        cold_bytes: usize,
        warm_gets: usize,
        warm_rerank_gets: usize,
        w16_gets: usize,
        w16_rerank_gets: usize,
        w16_peak_inflight: usize,
        w16_ok: usize,
        w16_429: usize,
        self_hit_at_10: f64,
        projected_cold_ms: f64,
        projected_w16_qps: f64,
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async {
        let store = Arc::new(CountedSimObjectStore::new());
        let blobs = Arc::new(
            ObjectStoreBlob::with_limits(store.clone(), 256, std::time::Duration::from_secs(30))
                .unwrap(),
        );
        let metadata = Arc::new(MemoryMetadata::default());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));

        let setup_engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true),
        );
        let setup_api = Arc::new(
            Api::new(
                setup_engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "sim-writer".into(),
                },
            )
            .unwrap(),
        );
        let setup_native = NativeApi::new(setup_api);
        let principal = Principal::local("sim-tenant".into()).unwrap();
        let ns = NamespaceRef {
            namespace: "sim-16sh".into(),
            index: "default".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 128,
            metric: Metric::Cosine,
        };
        let record = setup_native
            .create_namespace_with_options(
                &principal,
                &ns,
                &schema,
                Vec::new(),
                Some(16),
                ShardRouting::HashTag,
            )
            .await
            .unwrap();

        let seed = 42u64;
        let hier_opts = HierarchicalTrainingOptions {
            target_posting_bytes: 8_192,
            l0_clusters: 4,
            l1_per_l0: 8,
            samples_per_centroid: 32,
            seed,
            ..HierarchicalTrainingOptions::default()
        };
        let bulk_cfg = BulkLoadConfig {
            encoding: BulkEncoding::RaBitQ,
            placement: BulkPlacement::ClusterAffinity,
            local_rerank: true,
            seed,
            writer_owner: "sim-writer".into(),
            hierarchical_options: hier_opts,
            ..BulkLoadConfig::default()
        };
        let bulk_report = bulk_load_shards(
            blobs.as_ref(),
            metadata.as_ref(),
            &record,
            0,
            16,
            &BulkInputSource::Synthetic { count: 8_192 },
            &bulk_cfg,
            Arc::new(Semaphore::new(4)),
            Arc::new(Metrics::default()),
        )
        .await
        .unwrap();
        assert_eq!(bulk_report.total_records_loaded, 8_192);

        let tree_head = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            principal.tenant(),
            &record.id.index,
            &record.schema,
            record.effective_shards(),
            16,
            2,
        )
        .await
        .unwrap();
        assert_eq!(tree_head.shard_count, 16);

        let probe_keys: Vec<String> = (0..16)
            .map(|s| format!("s{s}__bulk-{seed:016x}-{:012}", 0))
            .collect();
        let fetched_docs = setup_native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: probe_keys.clone(),
                    include_vector: true,
                    include_metadata: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(fetched_docs.len(), 16);

        let mut rng = XorShift64(2026);
        let probes: Vec<(String, Vec<f32>)> = fetched_docs
            .into_iter()
            .map(|doc| {
                let mut v = doc.vector;
                for slot in &mut v {
                    *slot += rng.next_signed_f32() * 0.015;
                }
                normalize_l2(&mut v);
                (doc.key, v)
            })
            .collect();

        #[allow(clippy::too_many_arguments)]
        async fn run_profile(
            label: &'static str,
            ann_reads: usize,
            compact_rerank: Option<usize>,
            store: &CountedSimObjectStore,
            blobs: Arc<ObjectStoreBlob>,
            metadata: Arc<MemoryMetadata>,
            catalog: Arc<MemoryCatalog>,
            principal: &Principal,
            ns: &NamespaceRef,
            probes: &[(String, Vec<f32>)],
        ) -> LiveEngineBenchResult {
            let engine = Arc::new(
                Engine::with_limits(
                    metadata,
                    blobs,
                    EngineLimits {
                        operations: 512,
                        cpu_tasks: 64,
                        background_operations: 8,
                    },
                )
                .unwrap()
                .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache(32 * 1024 * 1024)
                    .with_shared_checkpoint_loads(true)
                    .with_centroid_probes(24)
                    .with_hierarchical_l0_probes(8)
                    .unwrap()
                    .with_compact_rerank(compact_rerank)
                    .with_protected_ann_reads(ann_reads),
            );
            let api = Arc::new(
                Api::new(
                    engine,
                    catalog,
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "sim-reader".into(),
                    },
                )
                .unwrap(),
            );
            let native = NativeApi::new(api.clone());
            let strong_opts = NativeQueryOptions {
                consistency: ReadConsistency::Strong,
                ..NativeQueryOptions::default()
            };
            let ev_opts = NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                ..NativeQueryOptions::default()
            };

            // Warm GlobalReadTree cache once, then measure cold strong sequential queries.
            let _ = native
                .query_with_options(
                    principal,
                    NativeQueryRequest {
                        namespace: ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(probes[0].1.clone()),
                        text_query: None,
                        top_k: 10,
                        filter: None,
                        fusion: Default::default(),
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                    strong_opts.clone(),
                )
                .await
                .unwrap();
            api.evict_tenant_cache(principal.tenant());

            store.reset_counters();
            let mut hits10 = 0usize;
            for (anchor, qvec) in probes {
                let resp = native
                    .query_with_options(
                        principal,
                        NativeQueryRequest {
                            namespace: ns.clone(),
                            mode: NativeQueryMode::Vector,
                            vector: Some(qvec.clone()),
                            text_query: None,
                            top_k: 10,
                            filter: None,
                            fusion: Default::default(),
                            include_vector: false,
                            include_metadata: false,
                            include_text: false,
                        },
                        strong_opts.clone(),
                    )
                    .await
                    .unwrap();
                if resp.hits.iter().any(|h| &h.key == anchor) {
                    hits10 += 1;
                }
            }
            let cold_gets = store.total_gets.load(Ordering::SeqCst);
            let cold_rerank_gets = store.rerank_gets.load(Ordering::SeqCst);
            let cold_cand_gets = store.candidate_gets.load(Ordering::SeqCst);
            let cold_bytes = store.bytes_read.load(Ordering::SeqCst);
            let cold_peak = store.peak_in_flight.load(Ordering::SeqCst).max(1);

            // Re-run probes sequentially with warm RAM cache + Eventual read consistency.
            store.reset_counters();
            for (_, qvec) in probes {
                let _ = native
                    .query_with_options(
                        principal,
                        NativeQueryRequest {
                            namespace: ns.clone(),
                            mode: NativeQueryMode::Vector,
                            vector: Some(qvec.clone()),
                            text_query: None,
                            top_k: 10,
                            filter: None,
                            fusion: Default::default(),
                            include_vector: false,
                            include_metadata: false,
                            include_text: false,
                        },
                        ev_opts.clone(),
                    )
                    .await
                    .unwrap();
            }
            let warm_gets = store.total_gets.load(Ordering::SeqCst);
            let warm_rerank_gets = store.rerank_gets.load(Ordering::SeqCst);

            // Evict once more so the w=16 concurrent eventual wave exercises semaphore contention over uncached blocks.
            api.evict_tenant_cache(principal.tenant());
            store.reset_counters();
            let futs = probes.iter().map(|(_, qvec)| {
                native.query_with_options(
                    principal,
                    NativeQueryRequest {
                        namespace: ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(qvec.clone()),
                        text_query: None,
                        top_k: 10,
                        filter: None,
                        fusion: Default::default(),
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                    ev_opts.clone(),
                )
            });
            let w16_results = futures::future::join_all(futs).await;
            let mut w16_ok = 0usize;
            let mut w16_429 = 0usize;
            for res in w16_results {
                match res {
                    Ok(_) => w16_ok += 1,
                    Err(s3search::Error::Capacity(_)) => w16_429 += 1,
                    Err(other) => panic!("unexpected w=16 query failure: {other}"),
                }
            }
            let w16_gets = store.total_gets.load(Ordering::SeqCst);
            let w16_rerank_gets = store.rerank_gets.load(Ordering::SeqCst);
            let w16_peak_inflight = store.peak_in_flight.load(Ordering::SeqCst).max(1);

            let rtt_ms = 45.0;
            let avg_cold_gets = cold_gets as f64 / probes.len() as f64;
            let projected_cold_ms = (avg_cold_gets / cold_peak as f64) * rtt_ms;
            let w16_waves = w16_gets as f64 / w16_peak_inflight as f64;
            let w16_wall_s = (w16_waves * rtt_ms) / 1000.0;
            let projected_w16_qps = w16_ok as f64 / w16_wall_s.max(1e-6);

            LiveEngineBenchResult {
                label,
                cold_gets,
                cold_rerank_gets,
                cold_cand_gets,
                cold_bytes,
                warm_gets,
                warm_rerank_gets,
                w16_gets,
                w16_rerank_gets,
                w16_peak_inflight,
                w16_ok,
                w16_429,
                self_hit_at_10: hits10 as f64 / probes.len() as f64,
                projected_cold_ms,
                projected_w16_qps,
            }
        }

        let legacy = run_profile(
            "Legacy (reads=8, global=1024)",
            8,
            Some(1024),
            &store,
            blobs.clone(),
            metadata.clone(),
            catalog.clone(),
            &principal,
            &ns,
            &probes,
        )
        .await;
        let optimized = run_profile(
            "Wave3 (reads=64, global=96)",
            64,
            None,
            &store,
            blobs,
            metadata,
            catalog,
            &principal,
            &ns,
            &probes,
        )
        .await;

        println!(
            "\n=== SUITE F: Live-Engine 16-Shard RaBitQ Simulation (16 cold + 16 warm + w=16 concurrent) ==="
        );
        for r in [&legacy, &optimized] {
            println!(
                "{:<32} cold_gets={:>4} (cand={:>4}, rerank={:>4}) bytes={:>8} warm_gets={:>3} (rr={:>2}) hit@10={:.3} | \
                 w16_gets={:>4} (rerank={:>4}) peak_inflight={:>3} ok={}/{} 429={} | proj_cold={:>6.1}ms proj_w16_qps={:>6.2}",
                r.label,
                r.cold_gets,
                r.cold_cand_gets,
                r.cold_rerank_gets,
                r.cold_bytes,
                r.warm_gets,
                r.warm_rerank_gets,
                r.self_hit_at_10,
                r.w16_gets,
                r.w16_rerank_gets,
                r.w16_peak_inflight,
                r.w16_ok,
                probes.len(),
                r.w16_429,
                r.projected_cold_ms,
                r.projected_w16_qps,
            );
        }

        assert_eq!(optimized.w16_429, 0, "expected zero 429s in Wave3 profile");
        assert_eq!(
            optimized.w16_ok,
            probes.len(),
            "expected all w=16 queries to succeed in Wave3 profile"
        );
        assert!(
            optimized.self_hit_at_10 >= 0.90,
            "Wave3 self_hit@10 {:.3} dropped below 0.90",
            optimized.self_hit_at_10
        );
        assert!(
            legacy.self_hit_at_10 - optimized.self_hit_at_10 <= 0.0625,
            "Wave3 recall {:.3} regressed vs legacy {:.3}",
            optimized.self_hit_at_10,
            legacy.self_hit_at_10
        );
        assert!(
            optimized.cold_rerank_gets < (legacy.cold_rerank_gets * 3) / 4,
            "expected >= 25% fewer rerank GETs: wave3={} legacy={}",
            optimized.cold_rerank_gets,
            legacy.cold_rerank_gets
        );
        assert!(
            optimized.warm_gets < optimized.cold_gets / 5,
            "expected >5x warm RAM cache GET reduction: warm={} cold={}",
            optimized.warm_gets,
            optimized.cold_gets
        );
        assert!(
            optimized.w16_peak_inflight > legacy.w16_peak_inflight,
            "expected higher peak concurrency with protected_ann_reads=64: wave3={} legacy={}",
            optimized.w16_peak_inflight,
            legacy.w16_peak_inflight
        );
        assert!(
            optimized.projected_w16_qps > legacy.projected_w16_qps * 2.0,
            "expected >2x higher projected w=16 QPS: wave3={:.2} legacy={:.2}",
            optimized.projected_w16_qps,
            legacy.projected_w16_qps
        );
    });
}

#[test]
#[ignore = "Wave 14 multi-thread 768d RaBitQ H-IVF saturation & perf CPU profile benchmark"]
fn wave14_saturated_query_cpu_profile() {
    use s3search::{
        api::{
            Api, ApiConfig, NativeApi,
            native::{
                NamespaceRef, NativeGetRequest, NativeQueryMode, NativeQueryOptions,
                NativeQueryRequest,
            },
        },
        catalog::MemoryCatalog,
        checkpoint::{
            BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement,
            build_and_publish_global_read_tree, bulk_load_shards,
        },
        engine::{Engine, EngineLimits, Principal, ReadConsistency},
        metadata::memory::MemoryMetadata,
        metrics::Metrics,
        model::{IndexSchema, Metric},
        storage::ObjectStoreBlob,
    };
    use s3v_format::ShardRouting;
    use std::sync::Arc;
    use tokio::sync::Semaphore;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(8)
        .enable_all()
        .build()
        .expect("tokio multi_thread runtime");

    rt.block_on(async {
        let store = Arc::new(object_store::memory::InMemory::new());
        let blobs = Arc::new(
            ObjectStoreBlob::with_limits(store.clone(), 256, std::time::Duration::from_secs(30))
                .unwrap(),
        );
        let metadata = Arc::new(MemoryMetadata::default());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let setup_engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true),
        );
        let setup_api = Arc::new(
            Api::new(
                setup_engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "sim-writer".into(),
                },
            )
            .unwrap(),
        );
        let setup_native = NativeApi::new(setup_api);
        let principal = Principal::local("sim-tenant".into()).unwrap();
        let ns = NamespaceRef {
            namespace: "sim-w14-768d".into(),
            index: "default".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 768,
            metric: Metric::Cosine,
        };
        let record = setup_native
            .create_namespace_with_options(
                &principal,
                &ns,
                &schema,
                Vec::new(),
                Some(16),
                ShardRouting::HashTag,
            )
            .await
            .unwrap();

        let seed = 42u64;
        let hier_opts = HierarchicalTrainingOptions {
            target_posting_bytes: 32_768,
            l0_clusters: 4,
            l1_per_l0: 8,
            samples_per_centroid: 32,
            seed,
            ..HierarchicalTrainingOptions::default()
        };
        let bulk_cfg = BulkLoadConfig {
            encoding: BulkEncoding::RaBitQ,
            placement: BulkPlacement::ClusterAffinity,
            local_rerank: true,
            seed,
            writer_owner: "sim-writer".into(),
            hierarchical_options: hier_opts,
            ..BulkLoadConfig::default()
        };
        let bulk_report = bulk_load_shards(
            blobs.as_ref(),
            metadata.as_ref(),
            &record,
            0,
            16,
            &BulkInputSource::Synthetic { count: 8_192 },
            &bulk_cfg,
            Arc::new(Semaphore::new(8)),
            Arc::new(Metrics::default()),
        )
        .await
        .unwrap();
        assert_eq!(bulk_report.total_records_loaded, 8_192);

        let tree_head = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            principal.tenant(),
            &record.id.index,
            &record.schema,
            record.effective_shards(),
            16,
            4,
        )
        .await
        .unwrap();
        assert_eq!(tree_head.shard_count, 16);

        let probe_keys: Vec<String> = (0..16)
            .map(|s| format!("s{s}__bulk-{seed:016x}-{:012}", 0))
            .collect();
        let fetched_docs = setup_native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: probe_keys.clone(),
                    include_vector: true,
                    include_metadata: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        let mut rng = XorShift64(2026);
        let probes: Vec<Vec<f32>> = fetched_docs
            .into_iter()
            .map(|doc| {
                let mut v = doc.vector;
                for slot in &mut v {
                    *slot += rng.next_signed_f32() * 0.015;
                }
                normalize_l2(&mut v);
                v
            })
            .collect();

        let engine = Arc::new(
            Engine::with_limits(
                metadata,
                blobs,
                EngineLimits {
                    operations: 512,
                    cpu_tasks: 16,
                    background_operations: 8,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache(256 * 1024 * 1024)
            .with_shared_checkpoint_loads(true)
            .with_centroid_probes(12)
            .with_hierarchical_l0_probes(4)
            .unwrap()
            .with_centroid_scoring_cpu_wait(std::time::Duration::from_secs(5))
            .unwrap()
            .with_protected_posting_cpu_wait(std::time::Duration::from_secs(5))
            .unwrap()
            .with_protected_ann_reads(64),
        );
        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "sim-reader".into(),
                },
            )
            .unwrap()
            .with_operation_limit(256)
            .with_global_tree_shard_probes(8),
        );
        let native = Arc::new(NativeApi::new(api));
        let ev_opts = NativeQueryOptions {
            consistency: ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            },
            ..NativeQueryOptions::default()
        };

        // Warm all 16 shards across GlobalReadTree & SnapshotCache before profiling.
        for qvec in &probes {
            let _ = native
                .query_with_options(
                    &principal,
                    NativeQueryRequest {
                        namespace: ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(qvec.clone()),
                        text_query: None,
                        top_k: 10,
                        filter: None,
                        fusion: Default::default(),
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                    ev_opts.clone(),
                )
                .await
                .unwrap();
        }
        let tasks = 32usize;
        let per_task = 400usize;
        let total_queries = tasks * per_task;
        let t0 = std::time::Instant::now();
        let mut handles = Vec::with_capacity(tasks);
        for tid in 0..tasks {
            let native = Arc::clone(&native);
            let principal = principal.clone();
            let ns = ns.clone();
            let probes = probes.clone();
            let ev_opts = ev_opts.clone();
            handles.push(tokio::spawn(async move {
                let mut sum = 0usize;
                for i in 0..per_task {
                    let qvec = probes[(tid + i) % probes.len()].clone();
                    let res = native
                        .query_with_options(
                            &principal,
                            NativeQueryRequest {
                                namespace: ns.clone(),
                                mode: NativeQueryMode::Vector,
                                vector: Some(qvec),
                                text_query: None,
                                top_k: 10,
                                filter: None,
                                fusion: Default::default(),
                                include_vector: false,
                                include_metadata: false,
                                include_text: false,
                            },
                            ev_opts.clone(),
                        )
                        .await
                        .unwrap();
                    sum = sum.wrapping_add(res.hits.len());
                }
                sum
            }));
        }
        let mut total_hits = 0usize;
        for h in handles {
            total_hits = total_hits.wrapping_add(h.await.unwrap());
        }
        let dt = t0.elapsed();
        println!(
            "wave14_saturated_query_cpu_profile: {tasks} tasks x {per_task} = {total_queries} 768d RaBitQ H-IVF queries in {:.3}s => {:.2} QPS ({:.2} ms/q), total_hits={total_hits}",
            dt.as_secs_f64(),
            total_queries as f64 / dt.as_secs_f64(),
            dt.as_secs_f64() * 1000.0 / total_queries as f64,
        );
    });
}
