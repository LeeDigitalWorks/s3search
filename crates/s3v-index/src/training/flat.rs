//! Bounded flat e-means for qualification on a fixed input population.
use super::{closest_with_loss_flat, closest_with_loss_norms, emeans};
use crate::centroids::flat_center_norms_sq;
use crate::{Error, Result};
use s3v_format::layout::MAX_SCALED_FLAT_CLUSTERS;
use s3v_proto::{IndexSchema, MAX_BATCH_BYTES, Metric};
use serde::{Deserialize, Serialize};
use std::time::Instant;

const MAX_SAMPLES_PER_CLUSTER: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlatTrainingOptions {
    pub target_posting_bytes: usize,
    pub samples_per_centroid: usize,
    pub max_distance_coordinates: u64,
    pub seed: u64,
}

impl FlatTrainingOptions {
    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_BATCH_BYTES).contains(&self.target_posting_bytes)
            || !(1..=MAX_SAMPLES_PER_CLUSTER).contains(&self.samples_per_centroid)
            || self.max_distance_coordinates == 0
        {
            return Err(Error::Invalid(
                "invalid flat centroid training options".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct FlatTrainingPlan {
    recipe_version: u32,
    options: FlatTrainingOptions,
    rows: usize,
    dimension: usize,
    encoded_row_bytes: u64,
    clusters: usize,
    sample_rows: usize,
    working_bytes: usize,
    distance_coordinates: u64,
}

impl FlatTrainingPlan {
    /// Size the flat layout from actual framed row bytes. Page headers, skew
    /// and real posting lengths must still be checked during assignment.
    pub fn new(
        rows: usize,
        dimension: usize,
        encoded_row_bytes: u64,
        options: FlatTrainingOptions,
    ) -> Result<Self> {
        options.validate()?;
        if rows < 2
            || encoded_row_bytes == 0
            || !(1..=s3v_format::MAX_DIMENSION).contains(&dimension)
        {
            return Err(Error::Invalid(
                "invalid flat centroid training population".into(),
            ));
        }
        let clusters = encoded_row_bytes
            .div_ceil(options.target_posting_bytes as u64)
            .clamp(2, rows as u64);
        if clusters > MAX_SCALED_FLAT_CLUSTERS as u64 {
            return Err(Error::Capacity("flat centroid count exceeds 2048".into()));
        }
        let clusters = clusters as usize;
        let sample_rows = rows.min(clusters * options.samples_per_centroid);
        let distance_coordinates = (rows as u64)
            .checked_add((sample_rows * emeans::PASSES) as u64)
            .and_then(|work| work.checked_mul(clusters as u64))
            .and_then(|work| work.checked_mul(dimension as u64))
            .filter(|work| *work <= options.max_distance_coordinates)
            .ok_or_else(|| Error::Capacity("flat centroid distance work".into()))?;
        // Compact sample, four f64 matrices and their row descriptors,
        // masses/counts, shuffling/revival indices, and reusable coordinates.
        let dims = dimension as u64;
        let k = clusters as u64;
        let coordinate_bytes = dims * size_of::<f64>() as u64;
        let sample_bytes =
            sample_rows as u64 * (dims * size_of::<f32>() as u64 + size_of::<usize>() as u64);
        let per_cluster_bytes = 4 * (coordinate_bytes + size_of::<Vec<f64>>() as u64)
            + size_of::<f64>() as u64
            + 2 * size_of::<i32>() as u64
            + size_of::<usize>() as u64;
        let working_bytes = sample_bytes + k * per_cluster_bytes + coordinate_bytes;
        let working_bytes = u32::try_from(working_bytes)
            .map_err(|_| Error::Capacity("flat centroid working bytes".into()))?
            as usize;
        Ok(Self {
            recipe_version: 1,
            options,
            rows,
            dimension,
            encoded_row_bytes,
            clusters,
            sample_rows,
            working_bytes,
            distance_coordinates,
        })
    }

    pub fn working_bytes(&self) -> usize {
        self.working_bytes
    }

    pub fn clusters(&self) -> usize {
        self.clusters
    }

    /// One seeded draw from each disjoint stratum in traversal order.
    pub fn sample_ordinal(&self, sample: usize) -> Option<usize> {
        if sample >= self.sample_rows {
            return None;
        }
        let boundary =
            |i: usize| (i as u128 * self.rows as u128 / self.sample_rows as u128) as usize;
        let first = boundary(sample);
        let width = boundary(sample + 1) - first;
        Some(
            first
                + (random_word(self.options.seed.wrapping_add(sample as u64)) % width as u64)
                    as usize,
        )
    }
}

pub struct FlatSample {
    plan: FlatTrainingPlan,
    values: Vec<f32>,
}

impl FlatSample {
    /// The caller owns the plan's working allowance before constructing the sample.
    pub fn new(plan: FlatTrainingPlan) -> Result<Self> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(plan.sample_rows * plan.dimension)
            .map_err(|_| Error::Capacity("flat centroid sample allocation".into()))?;
        Ok(Self { plan, values })
    }

    pub fn push(&mut self, vector: &[f32]) -> Result<()> {
        if vector.len() != self.plan.dimension
            || self.values.len() / self.plan.dimension >= self.plan.sample_rows
            || vector.iter().any(|x| !x.is_finite())
        {
            return Err(Error::Invalid("invalid flat centroid sample vector".into()));
        }
        self.values.extend_from_slice(vector);
        Ok(())
    }

    pub fn train(self, schema: &IndexSchema, deadline: Instant) -> Result<FlatCentroids> {
        let plan = self.plan;
        if schema.dimension != plan.dimension
            || self.values.len() != plan.sample_rows * plan.dimension
            || (schema.metric == Metric::Cosine
                && self
                    .values
                    .chunks_exact(plan.dimension)
                    .any(|row| row.iter().all(|x| *x == 0.0)))
        {
            return Err(Error::Invalid(
                "incomplete or invalid flat centroid sample".into(),
            ));
        }
        let load = |i: usize, output: &mut [f64]| {
            copy_coordinates(
                schema.metric,
                &self.values[i * plan.dimension..][..plan.dimension],
                output,
            )
        };
        // Seed from disjoint groups in the sample. Avoid a full sample scan for
        // each initial center, which would repeat scaled training work.
        let mut centers_flat = Vec::with_capacity(plan.clusters * plan.dimension);
        let mut scratch = vec![0.0; plan.dimension];
        for i in 0..plan.clusters {
            if Instant::now() >= deadline {
                return Err(Error::Capacity("flat centroid training deadline".into()));
            }
            let first = i * plan.sample_rows / plan.clusters;
            let end = (i + 1) * plan.sample_rows / plan.clusters;
            let chosen = first
                + (random_word(plan.options.seed ^ (i as u64).rotate_left(32))
                    % (end - first) as u64) as usize;
            load(chosen, &mut scratch);
            centers_flat.extend_from_slice(&scratch);
        }
        let passes = emeans::train_rows(
            schema.metric,
            plan.sample_rows,
            plan.dimension,
            &mut centers_flat,
            Some((plan.options.seed, deadline)),
            load,
        )?;
        rebalance_oversize_clusters(
            schema.metric,
            plan.sample_rows,
            plan.dimension,
            plan.clusters,
            &mut centers_flat,
            deadline,
            load,
        )?;
        let center_norm_sq = flat_center_norms_sq(&centers_flat, plan.dimension);
        Ok(FlatCentroids {
            dimension: plan.dimension,
            centers_flat,
            center_norm_sq,
            passes,
            metric: schema.metric,
        })
    }
}

fn rebalance_oversize_clusters(
    metric: Metric,
    rows: usize,
    dimension: usize,
    k: usize,
    centers_flat: &mut [f64],
    deadline: Instant,
    load: impl Fn(usize, &mut [f64]),
) -> Result<()> {
    if k < 2 || rows < 8 || dimension == 0 {
        return Ok(());
    }
    let mut scratch = vec![0.0_f64; dimension];
    let mut assignments = vec![0_usize; rows];
    let mut counts = vec![0_usize; k];
    for (row, assignment) in assignments.iter_mut().enumerate() {
        if Instant::now() >= deadline {
            return Err(Error::Capacity("flat centroid training deadline".into()));
        }
        load(row, &mut scratch);
        let (cluster, _) = closest_with_loss_flat(centers_flat, dimension, &scratch);
        *assignment = cluster;
        counts[cluster] += 1;
    }

    let mean = rows as f64 / k as f64;
    let max_allowed = (2.5 * mean).max(8.0);
    let low_allowed = (0.25 * mean).max(1.0);
    let mut overloaded: Vec<usize> = (0..k)
        .filter(|&c| (counts[c] as f64) > max_allowed)
        .collect();
    let mut underused: Vec<usize> = (0..k)
        .filter(|&c| (counts[c] as f64) < low_allowed)
        .collect();
    if overloaded.is_empty() || underused.is_empty() {
        return Ok(());
    }
    overloaded.sort_unstable_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
    underused.sort_unstable_by(|&a, &b| counts[a].cmp(&counts[b]).then_with(|| a.cmp(&b)));
    let swaps = overloaded.len().min(underused.len()).min((k / 4).max(1));

    let mut target_slot = vec![None::<usize>; k];
    for (slot_idx, (&heavy, &sparse)) in overloaded[..swaps]
        .iter()
        .zip(&underused[..swaps])
        .enumerate()
    {
        target_slot[heavy] = Some(slot_idx);
        let _ = sparse;
    }

    let mut sums = vec![0.0_f64; swaps * dimension];
    let mut sum_sqs = vec![0.0_f64; swaps * dimension];
    let mut slot_counts = vec![0_usize; swaps];
    for (row, &cluster) in assignments.iter().enumerate() {
        if let Some(slot) = target_slot[cluster] {
            load(row, &mut scratch);
            slot_counts[slot] += 1;
            let offset = slot * dimension;
            for ((s, ss), &v) in sums[offset..][..dimension]
                .iter_mut()
                .zip(&mut sum_sqs[offset..][..dimension])
                .zip(&scratch)
            {
                *s += v;
                *ss += v * v;
            }
        }
    }

    for (slot, (&heavy, &sparse)) in overloaded[..swaps]
        .iter()
        .zip(&underused[..swaps])
        .enumerate()
    {
        let count = slot_counts[slot];
        if count < 2 {
            continue;
        }
        let inv = 1.0 / count as f64;
        let offset = slot * dimension;
        let mut best_dim = 0_usize;
        let mut best_var = -1.0_f64;
        let mut mean_vec = vec![0.0_f64; dimension];
        for d in 0..dimension {
            let mu = sums[offset + d] * inv;
            mean_vec[d] = mu;
            let var = (sum_sqs[offset + d] * inv - mu * mu).max(0.0);
            if var > best_var {
                best_var = var;
                best_dim = d;
            }
        }
        let delta = (best_var.sqrt() * 0.5).max(1e-4);
        let mut left = mean_vec.clone();
        let mut right = mean_vec;
        left[best_dim] -= delta;
        right[best_dim] += delta;
        if metric == Metric::Cosine {
            normalize_f64(&mut left);
            normalize_f64(&mut right);
        }
        centers_flat[heavy * dimension..][..dimension].copy_from_slice(&left);
        centers_flat[sparse * dimension..][..dimension].copy_from_slice(&right);
    }

    // One exact closing pass settles the newly split pairs into optimal Voronoi cells.
    let mut closing_sums = vec![0.0_f64; k * dimension];
    let mut closing_counts = vec![0_usize; k];
    for row in 0..rows {
        if Instant::now() >= deadline {
            return Err(Error::Capacity("flat centroid training deadline".into()));
        }
        load(row, &mut scratch);
        let (cluster, _) = closest_with_loss_flat(centers_flat, dimension, &scratch);
        closing_counts[cluster] += 1;
        for (sum, &val) in closing_sums[cluster * dimension..][..dimension]
            .iter_mut()
            .zip(&scratch)
        {
            *sum += val;
        }
    }
    for (cluster, count) in closing_counts.into_iter().enumerate() {
        if count == 0 {
            continue;
        }
        let offset = cluster * dimension;
        let sum_slice = &closing_sums[offset..][..dimension];
        let denom = match metric {
            Metric::Euclidean => count as f64,
            Metric::Cosine => sum_slice.iter().map(|x| x * x).sum::<f64>().sqrt(),
        };
        if denom > 0.0 {
            for (c, &s) in centers_flat[offset..][..dimension]
                .iter_mut()
                .zip(sum_slice)
            {
                *c = s / denom;
            }
        }
    }
    Ok(())
}

fn normalize_f64(values: &mut [f64]) {
    let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 0.0 {
        for v in values {
            *v /= norm;
        }
    }
}

pub struct FlatCentroids {
    dimension: usize,
    centers_flat: Vec<f64>,
    center_norm_sq: Vec<f64>,
    passes: [emeans::TrainingPass; emeans::PASSES],
    metric: Metric,
}

impl FlatCentroids {
    pub fn into_parts(self) -> (Vec<Vec<f64>>, [emeans::TrainingPass; emeans::PASSES]) {
        let centers = if self.dimension == 0 {
            Vec::new()
        } else {
            self.centers_flat
                .chunks_exact(self.dimension)
                .map(<[f64]>::to_vec)
                .collect()
        };
        (centers, self.passes)
    }

    /// Re-score each live record against the final centers using one reusable row.
    pub fn assign(&self, vector: &[f32], scratch: &mut [f64]) -> Result<(usize, f64)> {
        if self.centers_flat.is_empty()
            || self.dimension != scratch.len()
            || vector.len() != scratch.len()
            || vector.iter().any(|x| !x.is_finite())
            || (self.metric == Metric::Cosine && vector.iter().all(|x| *x == 0.0))
        {
            return Err(Error::Invalid(
                "invalid flat centroid assignment vector".into(),
            ));
        }
        copy_coordinates(self.metric, vector, scratch);
        Ok(closest_with_loss_norms(
            &self.centers_flat,
            &self.center_norm_sq,
            self.dimension,
            scratch,
        ))
    }

    /// Use the original assignment metric and tie order with persisted centers.
    pub fn assign_to(
        centers: &[Vec<f64>],
        metric: Metric,
        vector: &[f32],
        scratch: &mut [f64],
    ) -> Result<(usize, f64)> {
        if centers
            .first()
            .is_none_or(|center| center.len() != scratch.len())
            || vector.len() != scratch.len()
            || vector.iter().any(|x| !x.is_finite())
            || (metric == Metric::Cosine && vector.iter().all(|x| *x == 0.0))
        {
            return Err(Error::Invalid(
                "invalid flat centroid assignment vector".into(),
            ));
        }
        copy_coordinates(metric, vector, scratch);
        let best = centers
            .iter()
            .enumerate()
            .map(|(i, center)| (i, crate::centroids::squared_distance(center, scratch)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("nonempty centroid index");
        Ok(best)
    }
}

fn copy_coordinates(metric: Metric, vector: &[f32], output: &mut [f64]) {
    let scale = match metric {
        Metric::Euclidean => 1.0,
        Metric::Cosine => vector
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt(),
    };
    for (coordinate, &value) in output.iter_mut().zip(vector) {
        *coordinate = f64::from(value) / scale;
    }
}

// SplitMix64 finalizer, with a separate stream position per draw.
fn random_word(mut word: u64) -> u64 {
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

pub(super) fn shuffle(rows: &mut [usize], seed: u64) {
    let mut counter = seed;
    for i in (1..rows.len()).rev() {
        counter = counter.wrapping_add(0x9e37_79b9_7f4a_7c15);
        rows.swap(i, (random_word(counter) % (i + 1) as u64) as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skewed_population_rebalances_oversize_super_clusters() {
        let dimension = 4;
        let clusters = 4;
        let rows = 128;
        let mut values = Vec::with_capacity(rows * dimension);
        for i in 0..rows {
            if i < 120 {
                // One dense super-cluster spread along axis 0.
                values.extend_from_slice(&[(i as f32 - 60.0) * 0.02, 0.0, 0.0, 0.0]);
            } else {
                // Far-away tiny tail points.
                values.extend_from_slice(&[50.0 + (i - 120) as f32, 0.0, 0.0, 0.0]);
            }
        }
        let mut centers = vec![
            0.0, 0.0, 0.0, 0.0, 51.0, 0.0, 0.0, 0.0, 54.0, 0.0, 0.0, 0.0, 57.0, 0.0, 0.0, 0.0,
        ];
        let count_max = |centers_flat: &[f64]| {
            let mut counts = vec![0usize; clusters];
            for row in 0..rows {
                let mut vec = vec![0.0_f64; dimension];
                copy_coordinates(
                    Metric::Euclidean,
                    &values[row * dimension..][..dimension],
                    &mut vec,
                );
                let (c, _) = closest_with_loss_flat(centers_flat, dimension, &vec);
                counts[c] += 1;
            }
            *counts.iter().max().unwrap()
        };
        let before_max = count_max(&centers);
        assert_eq!(before_max, 120);

        rebalance_oversize_clusters(
            Metric::Euclidean,
            rows,
            dimension,
            clusters,
            &mut centers,
            Instant::now() + std::time::Duration::from_secs(10),
            |row, out| {
                copy_coordinates(
                    Metric::Euclidean,
                    &values[row * dimension..][..dimension],
                    out,
                )
            },
        )
        .unwrap();
        assert_eq!(centers.len(), clusters * dimension);
        let after_max = count_max(&centers);
        assert!(
            after_max < before_max,
            "expected max cluster load < {before_max}, got {after_max}"
        );
    }

    #[test]
    fn norm_screened_assignment_matches_exact_squared_distance_on_near_ties() {
        let dimension = 128;
        let mut c0 = vec![100.0_f64; dimension];
        let mut c1 = vec![100.0_f64; dimension];
        c0[0] += 1e-4;
        c1[1] += 5e-5;
        let centers = [c0.clone(), c1.clone()];
        let centers_flat: Vec<f64> = c0.into_iter().chain(c1).collect();
        let center_norm_sq = flat_center_norms_sq(&centers_flat, dimension);
        let centroids = FlatCentroids {
            dimension,
            centers_flat,
            center_norm_sq,
            passes: [emeans::TrainingPass::default(); emeans::PASSES],
            metric: Metric::Euclidean,
        };
        let mut scratch_norm = vec![0.0_f64; dimension];
        let mut scratch_exact = vec![0.0_f64; dimension];
        for i in 0..16 {
            let mut query = vec![100.0_f32; dimension];
            query[0] += (i as f32) * 1e-5;
            query[1] += (15 - i) as f32 * 1e-5;
            let got = centroids.assign(&query, &mut scratch_norm).unwrap();
            let exact =
                FlatCentroids::assign_to(&centers, Metric::Euclidean, &query, &mut scratch_exact)
                    .unwrap();
            assert_eq!(got, exact, "near-tie divergence at row {i}");
        }
    }
}
