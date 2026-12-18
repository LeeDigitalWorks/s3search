//! Pure 2-level hierarchical e-means centroid training and deterministic routing.
use super::{closest_with_loss_flat, emeans, flat};
use crate::{
    Error, Result,
    centroids::{safe_query_coordinates, squared_distance},
};
use s3v_format::layout::{
    MAX_HIERARCHICAL_L0_CLUSTERS, MAX_HIERARCHICAL_L1_PER_L0, MAX_SCALED_FLAT_DIMENSION,
};
use s3v_proto::{IndexSchema, MAX_BATCH_BYTES, Metric};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

const MAX_SAMPLES_PER_CENTROID: usize = 256;
const TRAIN_DEADLINE: Duration = Duration::from_secs(180);

fn default_colocated_max_bytes() -> Option<usize> {
    Some(MAX_BATCH_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HierarchicalTrainingOptions {
    pub target_posting_bytes: usize,
    pub l0_clusters: usize,
    pub l1_per_l0: usize,
    pub samples_per_centroid: usize,
    pub max_distance_coordinates: u64,
    pub seed: u64,
    #[serde(default = "default_colocated_max_bytes")]
    pub colocated_max_bytes: Option<usize>,
}

impl Default for HierarchicalTrainingOptions {
    fn default() -> Self {
        Self {
            target_posting_bytes: 512 * 1024,
            l0_clusters: 256,
            l1_per_l0: 128,
            samples_per_centroid: 64,
            max_distance_coordinates: 100_000_000_000,
            seed: 2026,
            colocated_max_bytes: default_colocated_max_bytes(),
        }
    }
}

impl HierarchicalTrainingOptions {
    /// Compute effective `(l0_clusters, l1_per_l0)` scaled to `total_bytes` so
    /// small datasets avoid thousands of tiny posting objects while large
    /// corpora scale up cleanly to the configured `(l0_clusters, l1_per_l0)` caps.
    pub fn sized_for_bytes(self, total_bytes: u64) -> Self {
        let target = self.target_posting_bytes.max(1) as u64;
        let max_l0 = self.l0_clusters.max(1);
        let max_l1 = self.l1_per_l0.max(1);
        let max_clusters = max_l0.saturating_mul(max_l1) as u64;
        let desired = total_bytes.max(1).div_ceil(target).clamp(1, max_clusters) as usize;
        let mut eff_l0 = desired.isqrt().clamp(1, max_l0);
        let mut eff_l1 = desired.div_ceil(eff_l0).clamp(1, max_l1);
        if eff_l0.saturating_mul(eff_l1) < desired {
            eff_l0 = desired.div_ceil(eff_l1).clamp(1, max_l0);
            eff_l1 = desired.div_ceil(eff_l0).clamp(1, max_l1);
        }
        Self {
            l0_clusters: eff_l0,
            l1_per_l0: eff_l1,
            ..self
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_BATCH_BYTES).contains(&self.target_posting_bytes)
            || !(1..=MAX_HIERARCHICAL_L0_CLUSTERS).contains(&self.l0_clusters)
            || !(1..=MAX_HIERARCHICAL_L1_PER_L0).contains(&self.l1_per_l0)
            || !(1..=MAX_SAMPLES_PER_CENTROID).contains(&self.samples_per_centroid)
            || self.max_distance_coordinates == 0
            || self
                .colocated_max_bytes
                .is_some_and(|max| max == 0 || max > MAX_BATCH_BYTES)
        {
            return Err(Error::Invalid(
                "invalid hierarchical centroid training options".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalCentroids {
    dimension: usize,
    metric: Metric,
    l0_centers: Vec<Vec<f64>>,
    l1_centers: Vec<Vec<Vec<f64>>>,
}

struct L0TrainingStage {
    dimension: usize,
    metric: Metric,
    samples_flat: Vec<f64>,
    l0_flat: Vec<f64>,
    partitions: Vec<Vec<usize>>,
    deadline: Instant,
}

impl HierarchicalCentroids {
    pub fn train(
        schema: &IndexSchema,
        samples: &[Vec<f32>],
        options: HierarchicalTrainingOptions,
    ) -> Result<Self> {
        let L0TrainingStage {
            dimension,
            metric,
            samples_flat,
            l0_flat,
            partitions,
            deadline,
        } = Self::train_l0_stage(schema, samples, options)?;

        let mut l0_centers = Vec::new();
        let mut l1_centers = Vec::new();
        for (l0_idx, indices) in partitions.into_iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let raw_l0 = Self::checked_l0_center(&l0_flat, l0_idx, dimension)?;
            let part_count = indices.len();
            let mut part_flat = Vec::with_capacity(part_count * dimension);
            for row in indices {
                part_flat.extend_from_slice(&samples_flat[row * dimension..][..dimension]);
            }
            let k1 = options.l1_per_l0.min(part_count).max(1);
            let l1_seed = options.seed.wrapping_add((l0_idx as u64).wrapping_add(1));
            let l1_flat = train_level(
                metric, &part_flat, part_count, dimension, k1, l1_seed, deadline,
            )?;
            let sub_partitions = partition_indices(&l1_flat, dimension, &part_flat, part_count, k1);
            let mut non_empty_l1 = Vec::new();
            for (l1_idx, sub) in sub_partitions.into_iter().enumerate() {
                if sub.is_empty() {
                    continue;
                }
                let center = l1_flat[l1_idx * dimension..][..dimension].to_vec();
                if !center.iter().all(|v| v.is_finite()) {
                    return Err(Error::Invalid(
                        "non-finite hierarchical L1 center produced".into(),
                    ));
                }
                non_empty_l1.push(center);
            }
            if !non_empty_l1.is_empty() {
                l0_centers.push(raw_l0.to_vec());
                l1_centers.push(non_empty_l1);
            }
        }
        if l0_centers.is_empty() {
            return Err(Error::Invalid(
                "hierarchical centroid training produced zero partitions".into(),
            ));
        }
        Ok(Self {
            dimension,
            metric,
            l0_centers,
            l1_centers,
        })
    }

    /// Trains only the coarse L0 level without sub-partitioning samples for L1.
    pub fn train_l0_only(
        schema: &IndexSchema,
        samples: &[Vec<f32>],
        options: HierarchicalTrainingOptions,
    ) -> Result<Vec<Vec<f64>>> {
        let L0TrainingStage {
            dimension,
            metric: _,
            samples_flat,
            l0_flat,
            partitions,
            deadline: _,
        } = Self::train_l0_stage(schema, samples, options)?;
        drop(samples_flat);
        let mut l0_centers = Vec::new();
        for (l0_idx, indices) in partitions.into_iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let raw_l0 = Self::checked_l0_center(&l0_flat, l0_idx, dimension)?;
            l0_centers.push(raw_l0.to_vec());
        }
        if l0_centers.is_empty() {
            return Err(Error::Invalid(
                "hierarchical centroid training produced zero partitions".into(),
            ));
        }
        Ok(l0_centers)
    }

    /// Returns a conservative byte estimate of peak heap allocations retained inside
    /// `HierarchicalCentroids::train_l0_only` (excluding the input `samples` slice and the final
    /// `Vec<Vec<f64>>` output returned to the caller).
    pub fn l0_only_workspace_bytes(
        sample_count: usize,
        l0_clusters: usize,
        dimension: usize,
    ) -> u64 {
        if sample_count == 0 || dimension == 0 {
            return 0;
        }
        let k0 = l0_clusters.min(sample_count).max(1);
        let f64_bytes = std::mem::size_of::<f64>() as u64;
        let usize_bytes = std::mem::size_of::<usize>() as u64;
        let samples_flat = (sample_count as u64)
            .saturating_mul(dimension as u64)
            .saturating_mul(f64_bytes);
        let centers_flat = (k0 as u64)
            .saturating_mul(dimension as u64)
            .saturating_mul(f64_bytes);
        let seed_peak =
            centers_flat.saturating_add((sample_count as u64).saturating_mul(usize_bytes));
        let train_peak = if k0 == 1 {
            centers_flat.saturating_add((dimension as u64).saturating_mul(f64_bytes))
        } else if sample_count > k0 {
            centers_flat.saturating_add(emeans::train_rows_workspace_bytes(
                sample_count,
                k0,
                dimension,
            ))
        } else {
            centers_flat
        };
        let partition_peak = centers_flat
            .saturating_add((k0 as u64).saturating_mul(std::mem::size_of::<Vec<usize>>() as u64))
            .saturating_add(
                (sample_count as u64)
                    .saturating_mul(2)
                    .saturating_mul(usize_bytes),
            );
        samples_flat.saturating_add(seed_peak.max(train_peak).max(partition_peak))
    }

    fn checked_l0_center(l0_flat: &[f64], l0_idx: usize, dimension: usize) -> Result<&[f64]> {
        let raw_l0 = &l0_flat[l0_idx * dimension..][..dimension];
        if !raw_l0.iter().all(|v| v.is_finite()) {
            return Err(Error::Invalid(
                "non-finite hierarchical L0 center produced".into(),
            ));
        }
        Ok(raw_l0)
    }

    fn train_l0_stage(
        schema: &IndexSchema,
        samples: &[Vec<f32>],
        options: HierarchicalTrainingOptions,
    ) -> Result<L0TrainingStage> {
        options.validate()?;
        if !(1..=MAX_SCALED_FLAT_DIMENSION).contains(&schema.dimension) {
            return Err(Error::Invalid(
                "hierarchical training dimension out of bounds".into(),
            ));
        }
        if samples.is_empty() {
            return Err(Error::Invalid(
                "hierarchical centroid training requires non-empty samples".into(),
            ));
        }
        let dimension = schema.dimension;
        let metric = schema.metric;

        let mut samples_flat = Vec::new();
        samples_flat
            .try_reserve_exact(
                samples
                    .len()
                    .checked_mul(dimension)
                    .ok_or_else(|| Error::Capacity("hierarchical sample bytes overflow".into()))?,
            )
            .map_err(|_| Error::Capacity("hierarchical sample allocation".into()))?;
        for sample in samples {
            push_sample_coordinates(metric, dimension, sample, &mut samples_flat)?;
        }

        let k0 = options.l0_clusters.min(samples.len()).max(1);
        let l0_work = (samples.len() as u64)
            .checked_mul((emeans::PASSES as u64).saturating_add(1))
            .and_then(|w| w.checked_mul(k0 as u64))
            .and_then(|w| w.checked_mul(dimension as u64))
            .filter(|w| *w <= options.max_distance_coordinates);
        if l0_work.is_none() {
            return Err(Error::Capacity(
                "hierarchical centroid training distance budget exceeded".into(),
            ));
        }

        let deadline = Instant::now() + TRAIN_DEADLINE;
        let l0_flat = train_level(
            metric,
            &samples_flat,
            samples.len(),
            dimension,
            k0,
            options.seed,
            deadline,
        )?;
        let partitions = partition_indices(&l0_flat, dimension, &samples_flat, samples.len(), k0);
        Ok(L0TrainingStage {
            dimension,
            metric,
            samples_flat,
            l0_flat,
            partitions,
            deadline,
        })
    }

    pub fn l0_centers(&self) -> &[Vec<f64>] {
        &self.l0_centers
    }

    pub fn l1_centers(&self, l0: usize) -> &[Vec<f64>] {
        self.l1_centers.get(l0).map_or(&[], Vec::as_slice)
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn assign_l0(&self, vector: &[f32]) -> usize {
        rank_centers(self.metric, &self.l0_centers, vector, 1)
            .first()
            .copied()
            .unwrap_or(0)
    }

    pub fn assign_l1(&self, l0: usize, vector: &[f32]) -> usize {
        rank_centers(self.metric, self.l1_centers(l0), vector, 1)
            .first()
            .copied()
            .unwrap_or(0)
    }
}

/// Rank `centers` by ascending squared distance to `vector` (unit-normalized
/// coordinates for Cosine), breaking exact ties deterministically by ascending ordinal.
pub fn rank_centers(
    metric: Metric,
    centers: &[Vec<f64>],
    vector: &[f32],
    top_k: usize,
) -> Vec<usize> {
    rank_centers_with_distances(metric, centers, vector, top_k)
        .into_iter()
        .map(|(idx, _)| idx)
        .collect()
}

/// Rank `centers` against `vector`, returning `(ordinal, squared_distance)` pairs.
pub fn rank_centers_with_distances(
    metric: Metric,
    centers: &[Vec<f64>],
    vector: &[f32],
    top_k: usize,
) -> Vec<(usize, f64)> {
    if centers.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let dimension = centers[0].len();
    if dimension == 0 || vector.len() != dimension || vector.iter().any(|x| !x.is_finite()) {
        return (0..centers.len().min(top_k))
            .map(|idx| (idx, f64::INFINITY))
            .collect();
    }
    let query = safe_query_coordinates(metric, vector);
    let mut ranked: Vec<(usize, f64)> = centers
        .iter()
        .enumerate()
        .map(|(idx, center)| {
            let dist = if center.len() == dimension {
                squared_distance(center, &query)
            } else {
                f64::INFINITY
            };
            (idx, dist)
        })
        .collect();
    let keep = top_k.min(centers.len());
    if keep < ranked.len() {
        ranked.select_nth_unstable_by(keep, |a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(keep);
    }
    ranked.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}

fn push_sample_coordinates(
    metric: Metric,
    dimension: usize,
    vector: &[f32],
    out: &mut Vec<f64>,
) -> Result<()> {
    if vector.len() != dimension || vector.iter().any(|x| !x.is_finite()) {
        return Err(Error::Invalid(
            "hierarchical sample vector dimension or value invalid".into(),
        ));
    }
    match metric {
        Metric::Euclidean => {
            out.extend(vector.iter().copied().map(f64::from));
        }
        Metric::Cosine => {
            let norm = vector
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt();
            if norm <= 0.0 || !norm.is_finite() {
                return Err(Error::Invalid(
                    "cosine hierarchical sample vector must have positive finite norm".into(),
                ));
            }
            out.extend(vector.iter().map(|&x| f64::from(x) / norm));
        }
    }
    Ok(())
}

fn train_level(
    metric: Metric,
    samples_flat: &[f64],
    rows: usize,
    dimension: usize,
    k: usize,
    seed: u64,
    deadline: Instant,
) -> Result<Vec<f64>> {
    let mut order: Vec<usize> = (0..rows).collect();
    flat::shuffle(&mut order, seed);
    let mut centers_flat = Vec::with_capacity(k * dimension);
    for &row in order.iter().take(k) {
        centers_flat.extend_from_slice(&samples_flat[row * dimension..][..dimension]);
    }
    drop(order);
    if k == 1 {
        let mut mean = vec![0.0_f64; dimension];
        for chunk in samples_flat.chunks_exact(dimension) {
            for (acc, &val) in mean.iter_mut().zip(chunk) {
                *acc += val;
            }
        }
        let denom = match metric {
            Metric::Euclidean => rows as f64,
            Metric::Cosine => mean.iter().map(|x| x * x).sum::<f64>().sqrt(),
        };
        if denom > 0.0 && denom.is_finite() {
            for acc in &mut mean {
                *acc /= denom;
            }
            return Ok(mean);
        }
        return Ok(centers_flat);
    }
    if rows > k {
        emeans::train_rows(
            metric,
            rows,
            dimension,
            &mut centers_flat,
            Some((seed, deadline)),
            |row, scratch| {
                scratch.copy_from_slice(&samples_flat[row * dimension..][..dimension]);
            },
        )?;
    }
    Ok(centers_flat)
}

fn partition_indices(
    centers_flat: &[f64],
    dimension: usize,
    samples_flat: &[f64],
    rows: usize,
    k: usize,
) -> Vec<Vec<usize>> {
    let mut partitions = vec![Vec::new(); k];
    for row in 0..rows {
        let (cluster, _) = closest_with_loss_flat(
            centers_flat,
            dimension,
            &samples_flat[row * dimension..][..dimension],
        );
        partitions[cluster].push(row);
    }
    partitions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::centroids::coordinates;

    fn pseudo_unit(seed: u64, value_offset: usize, dimension: usize, noise: f32) -> Vec<f32> {
        let mut vec = Vec::with_capacity(dimension);
        for d in 0..dimension {
            let angle =
                ((seed as usize * 131 + value_offset * 17 + d * 37) % 1000) as f32 / 1000.0 - 0.5;
            vec.push(angle * noise);
        }
        vec
    }

    fn clustered_dataset(dimension: usize, clusters: usize, per_cluster: usize) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(clusters * per_cluster);
        for c in 0..clusters {
            let base_dim = (c * 3) % dimension;
            let alt_dim = (c * 3 + 1) % dimension;
            for i in 0..per_cluster {
                let mut v = pseudo_unit(c as u64 + 1, i, dimension, 0.08);
                v[base_dim] += 2.5;
                v[alt_dim] += if c % 2 == 0 { 1.5 } else { -1.5 };
                out.push(v);
            }
        }
        out
    }

    fn verify_hierarchical_recall(dimension: usize, metric: Metric) {
        let dataset = clustered_dataset(dimension, 16, 48);
        let schema = IndexSchema {
            version: 1,
            dimension,
            metric,
        };
        let options = HierarchicalTrainingOptions {
            target_posting_bytes: 64 * 1024,
            l0_clusters: 8,
            l1_per_l0: 4,
            samples_per_centroid: 32,
            max_distance_coordinates: 1_000_000_000,
            seed: 42,
            colocated_max_bytes: Some(MAX_BATCH_BYTES),
        };
        let trained = HierarchicalCentroids::train(&schema, &dataset, options).unwrap();
        assert!(!trained.l0_centers().is_empty());
        assert_eq!(trained.dimension(), dimension);
        assert_eq!(trained.metric(), metric);
        for (l0, center) in trained.l0_centers().iter().enumerate() {
            assert_eq!(center.len(), dimension);
            assert!(center.iter().all(|v| v.is_finite()));
            assert!(!trained.l1_centers(l0).is_empty());
            for sub in trained.l1_centers(l0) {
                assert_eq!(sub.len(), dimension);
                assert!(sub.iter().all(|v| v.is_finite()));
            }
        }

        // Assign dataset into L0/L1 buckets.
        let mut buckets: Vec<Vec<Vec<usize>>> = trained
            .l0_centers()
            .iter()
            .enumerate()
            .map(|(l0, _)| vec![Vec::new(); trained.l1_centers(l0).len()])
            .collect();
        for (doc_idx, vec) in dataset.iter().enumerate() {
            let l0 = trained.assign_l0(vec);
            let l1 = trained.assign_l1(l0, vec);
            buckets[l0][l1].push(doc_idx);
        }

        // Evaluate recall@10 across 16 near-cluster queries.
        let l0_probes = 3;
        let l1_probes_total = 10;
        let mut hits = 0usize;
        let queries = 16usize;
        for q_idx in 0..queries {
            let mut query = dataset[(q_idx * 48) + 3].clone();
            for (d, val) in query.iter_mut().enumerate() {
                *val += if d % 2 == 0 { 0.03 } else { -0.02 };
            }
            let q_coords = coordinates(metric, &query);
            let mut exact: Vec<(usize, f64)> = dataset
                .iter()
                .enumerate()
                .map(|(i, v)| (i, squared_distance(&coordinates(metric, v), &q_coords)))
                .collect();
            exact.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let truth: std::collections::BTreeSet<usize> =
                exact.iter().take(10).map(|(i, _)| *i).collect();

            let top_l0 = rank_centers(metric, trained.l0_centers(), &query, l0_probes);
            let mut l1_candidates = Vec::new();
            for &l0 in &top_l0 {
                let top_l1 = rank_centers(metric, trained.l1_centers(l0), &query, 4);
                for l1 in top_l1 {
                    let center = &trained.l1_centers(l0)[l1];
                    l1_candidates.push((l0, l1, squared_distance(center, &q_coords)));
                }
            }
            l1_candidates.sort_by(|a, b| a.2.total_cmp(&b.2));
            let mut scanned = Vec::new();
            for (l0, l1, _) in l1_candidates.into_iter().take(l1_probes_total) {
                for &doc_idx in &buckets[l0][l1] {
                    let dist = squared_distance(&coordinates(metric, &dataset[doc_idx]), &q_coords);
                    scanned.push((doc_idx, dist));
                }
            }
            scanned.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let found: std::collections::BTreeSet<usize> =
                scanned.iter().take(10).map(|(i, _)| *i).collect();
            hits += truth.intersection(&found).count();
        }
        let recall = hits as f64 / (queries * 10) as f64;
        assert!(
            recall >= 0.95,
            "expected recall@10 >= 0.95 for {dimension}d {metric:?}, got {recall:.3}"
        );
    }

    #[test]
    fn options_validate_rejects_invalid_and_accepts_defaults() {
        HierarchicalTrainingOptions::default().validate().unwrap();
        for bad in [
            HierarchicalTrainingOptions {
                target_posting_bytes: 0,
                ..Default::default()
            },
            HierarchicalTrainingOptions {
                l0_clusters: 0,
                ..Default::default()
            },
            HierarchicalTrainingOptions {
                l0_clusters: MAX_HIERARCHICAL_L0_CLUSTERS + 1,
                ..Default::default()
            },
            HierarchicalTrainingOptions {
                l1_per_l0: 0,
                ..Default::default()
            },
            HierarchicalTrainingOptions {
                l1_per_l0: MAX_HIERARCHICAL_L1_PER_L0 + 1,
                ..Default::default()
            },
            HierarchicalTrainingOptions {
                samples_per_centroid: 0,
                ..Default::default()
            },
            HierarchicalTrainingOptions {
                max_distance_coordinates: 0,
                ..Default::default()
            },
            HierarchicalTrainingOptions {
                colocated_max_bytes: Some(0),
                ..Default::default()
            },
            HierarchicalTrainingOptions {
                colocated_max_bytes: Some(MAX_BATCH_BYTES + 1),
                ..Default::default()
            },
        ] {
            assert!(bad.validate().is_err());
        }
        HierarchicalTrainingOptions {
            colocated_max_bytes: None,
            ..Default::default()
        }
        .validate()
        .unwrap();
        HierarchicalTrainingOptions {
            colocated_max_bytes: Some(MAX_BATCH_BYTES),
            ..Default::default()
        }
        .validate()
        .unwrap();

        let legacy_json = r#"{
            "target_posting_bytes": 524288,
            "l0_clusters": 256,
            "l1_per_l0": 128,
            "samples_per_centroid": 64,
            "max_distance_coordinates": 100000000000,
            "seed": 2026
        }"#;
        let parsed: HierarchicalTrainingOptions = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed, HierarchicalTrainingOptions::default());

        let disabled = HierarchicalTrainingOptions {
            colocated_max_bytes: None,
            ..Default::default()
        };
        let roundtrip: HierarchicalTrainingOptions =
            serde_json::from_str(&serde_json::to_string(&disabled).unwrap()).unwrap();
        assert_eq!(roundtrip.colocated_max_bytes, None);
    }

    #[test]
    fn hierarchical_training_is_deterministic_handles_duplicates_and_drops_empty_partitions() {
        let schema = IndexSchema {
            version: 1,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let samples = vec![vec![1.0, 0.0, 0.0, 0.0]; 12];
        let options = HierarchicalTrainingOptions {
            l0_clusters: 6,
            l1_per_l0: 4,
            ..Default::default()
        };
        let trained = HierarchicalCentroids::train(&schema, &samples, options).unwrap();
        assert_eq!(trained.l0_centers().len(), 1);
        assert_eq!(trained.l1_centers(0).len(), 1);
        assert_eq!(trained.assign_l0(&samples[0]), 0);
        assert_eq!(trained.assign_l1(0, &samples[0]), 0);

        let dataset = clustered_dataset(16, 8, 12);
        let a = HierarchicalCentroids::train(
            &IndexSchema {
                version: 1,
                dimension: 16,
                metric: Metric::Euclidean,
            },
            &dataset,
            options,
        )
        .unwrap();
        let b = HierarchicalCentroids::train(
            &IndexSchema {
                version: 1,
                dimension: 16,
                metric: Metric::Euclidean,
            },
            &dataset,
            options,
        )
        .unwrap();
        assert_eq!(a, b);

        // Deterministic ordinal tie-breaking on identical centers.
        let tied = vec![vec![1.0, 0.0], vec![1.0, 0.0], vec![1.0, 0.0]];
        assert_eq!(
            rank_centers(Metric::Euclidean, &tied, &[1.0, 0.0], 2),
            vec![0, 1]
        );
    }

    #[test]
    fn hierarchical_training_achieves_high_recall_on_64d_and_768d_cosine_and_euclidean() {
        verify_hierarchical_recall(64, Metric::Cosine);
        verify_hierarchical_recall(64, Metric::Euclidean);
        verify_hierarchical_recall(768, Metric::Cosine);
        verify_hierarchical_recall(768, Metric::Euclidean);
    }

    #[test]
    fn options_sized_for_bytes_scales_cleanly_from_small_to_ten_million_vectors() {
        let base = HierarchicalTrainingOptions::default();
        assert_eq!(base.target_posting_bytes, 512 * 1024);
        assert_eq!(base.l0_clusters, 256);
        assert_eq!(base.l1_per_l0, 128);

        // Tiny dataset (< 1 target posting): still produces at least 1x1=1 cluster.
        let tiny = base.sized_for_bytes(32 * 1024);
        assert_eq!((tiny.l0_clusters, tiny.l1_per_l0), (1, 1));

        // 25K x 768d float32 (~73 MiB): ~12 x 13 = ~156 clusters (never 4096+).
        let k25 = base.sized_for_bytes(25_000 * 768 * 4);
        assert_eq!((k25.l0_clusters, k25.l1_per_l0), (12, 13));

        // 400K x 768d float32 (~1.14 GiB): ~48 x 49 = 2,352 clusters.
        let k400 = base.sized_for_bytes(400_000 * 768 * 4);
        assert_eq!((k400.l0_clusters, k400.l1_per_l0), (48, 49));

        // 10M x 768d float32 (~28.6 GiB): scales cleanly to configured 256 x 128 cap.
        let m10 = base.sized_for_bytes(10_000_000 * 768 * 4);
        assert_eq!((m10.l0_clusters, m10.l1_per_l0), (256, 128));
    }

    #[test]
    fn train_l0_only_matches_full_train_l0_centers() {
        for metric in [Metric::Cosine, Metric::Euclidean] {
            let schema = IndexSchema {
                version: 1,
                dimension: 16,
                metric,
            };
            let dataset = clustered_dataset(16, 8, 12);
            let options = HierarchicalTrainingOptions {
                l0_clusters: 8,
                l1_per_l0: 1,
                seed: 77,
                ..Default::default()
            };
            let full = HierarchicalCentroids::train(&schema, &dataset, options).unwrap();
            let l0_only = HierarchicalCentroids::train_l0_only(&schema, &dataset, options).unwrap();
            assert_eq!(l0_only, full.l0_centers());
        }
    }

    #[test]
    fn l0_only_workspace_bytes_accounts_for_samples_and_four_center_arrays() {
        assert_eq!(
            HierarchicalCentroids::l0_only_workspace_bytes(0, 16, 256),
            0
        );
        assert_eq!(HierarchicalCentroids::l0_only_workspace_bytes(16, 4, 0), 0);
        let ws = HierarchicalCentroids::l0_only_workspace_bytes(576, 256, 4096);
        let samples_flat = 576 * 4096 * std::mem::size_of::<f64>() as u64;
        let four_center_arrays = 4 * 256 * 4096 * std::mem::size_of::<f64>() as u64;
        assert!(
            ws > samples_flat + four_center_arrays,
            "workspace {ws} must exceed samples_flat ({samples_flat}) + four center arrays ({four_center_arrays})"
        );
    }

    #[test]
    fn rank_centers_with_distances_is_deterministic_with_exact_capacity_at_257_and_512_centers() {
        for center_count in [257usize, 512usize] {
            let dim = 8usize;
            let mut centers = Vec::with_capacity(center_count);
            for idx in 0..center_count {
                let mut c = vec![0.0_f64; dim];
                // Create deliberate distance ties across distinct centers to exercise tie-breaking.
                c[idx % dim] = 1.0 + ((idx / (dim * 2)) as f64) * 0.25;
                centers.push(c);
            }
            let query = vec![1.0_f32, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            for metric in [Metric::Cosine, Metric::Euclidean] {
                for top_k in [1usize, 64usize, center_count] {
                    let ranked = rank_centers_with_distances(metric, &centers, &query, top_k);
                    assert_eq!(ranked.len(), top_k);
                    assert_eq!(
                        ranked.capacity(),
                        center_count,
                        "rank_centers_with_distances must not grow capacity beyond center_count"
                    );

                    let q_coords = super::safe_query_coordinates(metric, &query);
                    let mut reference: Vec<(usize, f64)> = centers
                        .iter()
                        .enumerate()
                        .map(|(idx, center)| (idx, super::squared_distance(center, &q_coords)))
                        .collect();
                    reference
                        .sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    reference.truncate(top_k);
                    assert_eq!(ranked, reference);

                    let expected_ordinals: Vec<usize> =
                        ranked.iter().map(|&(idx, _)| idx).collect();
                    assert_eq!(
                        rank_centers(metric, &centers, &query, top_k),
                        expected_ordinals
                    );
                }
            }
        }
    }
}
