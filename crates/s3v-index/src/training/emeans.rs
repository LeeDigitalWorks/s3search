//! Flat e-means training with float64 accumulation and a reproducible sample order.
use super::{closest_with_loss_flat, flat::shuffle};
use crate::{Error, Result};
use s3v_proto::Metric;
use sha2::{Digest, Sha256};
use std::{f64::consts::PI, time::Instant};

pub const PASSES: usize = 3;
const SEED: u64 = 2026;
const INITIAL_MASS: f64 = 1.0 / 65536.0;
const SPLIT_OFFSET: f64 = 1e-4;

pub(super) fn train(
    metric: Metric,
    samples_flat: &[f64],
    dimension: usize,
    centers_flat: &mut [f64],
) -> Result<()> {
    if dimension == 0
        || !samples_flat.len().is_multiple_of(dimension)
        || !centers_flat.len().is_multiple_of(dimension)
        || samples_flat.iter().any(|value| !value.is_finite())
    {
        return Err(Error::Invalid("invalid e-means training vector".into()));
    }
    let rows = samples_flat.len() / dimension;
    train_rows(
        metric,
        rows,
        dimension,
        centers_flat,
        None,
        |row, scratch| {
            scratch.copy_from_slice(&samples_flat[row * dimension..][..dimension]);
        },
    )?;
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct TrainingPass {
    pub rows: usize,
    pub loss: f64,
    pub revivals: usize,
}

pub(super) fn train_rows_workspace_bytes(rows: usize, clusters: usize, dimension: usize) -> u64 {
    let f64_bytes = std::mem::size_of::<f64>() as u64;
    let usize_bytes = std::mem::size_of::<usize>() as u64;
    let center_f64_arrays = (clusters as u64)
        .saturating_mul(dimension as u64)
        .saturating_mul(3)
        .saturating_mul(f64_bytes);
    let cluster_meta =
        (clusters as u64).saturating_mul(f64_bytes.saturating_add(usize_bytes.saturating_mul(3)));
    let row_order = (rows as u64).saturating_mul(usize_bytes);
    let sample_scratch = (dimension as u64).saturating_mul(f64_bytes);
    center_f64_arrays
        .saturating_add(cluster_meta)
        .saturating_add(row_order)
        .saturating_add(sample_scratch)
}

pub(super) fn train_rows(
    metric: Metric,
    rows: usize,
    dimension: usize,
    centers_flat: &mut [f64],
    scaled: Option<(u64, Instant)>,
    load: impl Fn(usize, &mut [f64]),
) -> Result<[TrainingPass; PASSES]> {
    let k = centers_flat.len() / dimension;
    let (batch_size, initial_step) = recipe(rows, k, dimension);
    let steps = PASSES * rows.div_ceil(batch_size);
    let mut masses = vec![INITIAL_MASS; k];
    let mut sums: Vec<f64> = centers_flat
        .iter()
        .map(|value| INITIAL_MASS * value)
        .collect();
    let mut batch_sums = vec![0.0_f64; k * dimension];
    let mut batch_counts = vec![0; k];
    let mut closing_sums = vec![0.0_f64; k * dimension];
    let mut closing_counts = vec![0; k];
    let mut order: Vec<_> = (0..rows).collect();
    let mut sample = vec![0.0; dimension];
    let mut passes = [TrainingPass::default(); PASSES];
    let mut step = 0_usize;
    for (pass, stats) in passes.iter_mut().enumerate() {
        if let Some((seed, _)) = scaled {
            shuffle(&mut order, seed.wrapping_add(pass as u64));
        } else {
            // Preserve the original checkpoint recipe and its golden order.
            order.sort_by_cached_key(|&row| {
                let mut hash = Sha256::new();
                hash.update(SEED.to_le_bytes());
                hash.update((pass as u64).to_le_bytes());
                hash.update((row as u64).to_le_bytes());
                hash.finalize()
            });
        }
        for batch in order.chunks(batch_size) {
            batch_counts.fill(0);
            batch_sums.fill(0.0);
            for &row in batch {
                if scaled.is_some_and(|(_, deadline)| Instant::now() >= deadline) {
                    return Err(Error::Capacity("flat centroid training deadline".into()));
                }
                load(row, &mut sample);
                let (cluster, loss) = closest_with_loss_flat(centers_flat, dimension, &sample);
                stats.rows += 1;
                stats.loss += loss;
                batch_counts[cluster] += 1;
                for (sum, value) in batch_sums[cluster * dimension..][..dimension]
                    .iter_mut()
                    .zip(&sample)
                {
                    *sum += value;
                }
            }
            let alpha =
                initial_step * (0.1 + 0.45 * (1.0 + (PI * step as f64 / steps as f64).cos()));
            for cluster in 0..k {
                let offset = cluster * dimension;
                masses[cluster] =
                    (1.0 - alpha) * masses[cluster] + alpha * batch_counts[cluster] as f64;
                for (sum, batch_sum) in sums[offset..][..dimension]
                    .iter_mut()
                    .zip(&batch_sums[offset..][..dimension])
                {
                    *sum = (1.0 - alpha) * *sum + alpha * batch_sum;
                }
                update_center(
                    metric,
                    &mut centers_flat[offset..][..dimension],
                    &sums[offset..][..dimension],
                    masses[cluster],
                );
                if pass + 1 == PASSES {
                    closing_counts[cluster] += batch_counts[cluster];
                    for (sum, batch_sum) in closing_sums[offset..][..dimension]
                        .iter_mut()
                        .zip(&batch_sums[offset..][..dimension])
                    {
                        *sum += batch_sum;
                    }
                }
            }
            step += 1;
            if step.is_multiple_of(5) && dimension > 2 {
                stats.revivals += revive(metric, dimension, centers_flat, &mut sums, &mut masses);
            }
        }
    }
    for (cluster, &count) in closing_counts.iter().enumerate() {
        let offset = cluster * dimension;
        update_center(
            metric,
            &mut centers_flat[offset..][..dimension],
            &closing_sums[offset..][..dimension],
            count as f64,
        );
    }
    Ok(passes)
}

fn update_center(metric: Metric, center: &mut [f64], sum: &[f64], count: f64) {
    let denominator = match metric {
        Metric::Euclidean => count,
        Metric::Cosine => sum.iter().map(|x| x * x).sum::<f64>().sqrt(),
    };
    if denominator > 0.0 {
        for (coordinate, value) in center.iter_mut().zip(sum) {
            *coordinate = value / denominator;
        }
    }
}

fn recipe(rows: usize, clusters: usize, dimension: usize) -> (usize, f64) {
    // Batch and step fits from the Faiss 1.16.0 NumPy reference.
    let n = rows as f64;
    let k = clusters as f64;
    let passes = PASSES as f64;
    let coefficient = if dimension <= 16 {
        0.00439175
    } else {
        0.035134
    };
    let batch_estimate = coefficient * k.powf(0.134749) * n.powf(0.876473) * passes.powf(0.813344);
    let batch_cap = if dimension <= 16 {
        rows / 2
    } else {
        nearest_power_of_two(n / 2.0)
    };
    let batch = nearest_power_of_two(batch_estimate).min(batch_cap).max(1);
    let initial_step = 0.8244
        * k.powf(-0.4617)
        * (batch as f64).powf(0.9003)
        * n.powf(-0.4498)
        * passes.powf(-0.1057);
    (batch, initial_step.clamp(1e-4, 1.0))
}

fn nearest_power_of_two(value: f64) -> usize {
    2.0_f64.powf(value.max(1.0).log2().round()) as usize
}

fn revive(
    metric: Metric,
    dimension: usize,
    centers_flat: &mut [f64],
    sums_flat: &mut [f64],
    masses: &mut [f64],
) -> usize {
    let threshold = 0.1 * masses.iter().sum::<f64>() / masses.len() as f64;
    let mut partition: Vec<_> = (0..masses.len()).collect();
    // Order donors first and preserve ascending child order on each split.
    partition.sort_unstable_by_key(|&i| (masses[i] < threshold, i));
    let split = partition.partition_point(|&i| masses[i] >= threshold);
    let (donors, unused) = partition.split_at_mut(split);
    donors.sort_unstable_by(|&a, &b| masses[b].total_cmp(&masses[a]).then(a.cmp(&b)));
    let revivals = donors.len().min(unused.len());
    for (&donor, &child) in donors.iter().zip(unused.iter()) {
        let half_mass = 0.5 * masses[donor];
        masses[donor] = half_mass;
        masses[child] = half_mass;
        let (donor_sum, child_sum) = if donor < child {
            let (left, right) = sums_flat.split_at_mut(child * dimension);
            (
                &mut left[donor * dimension..][..dimension],
                &mut right[..dimension],
            )
        } else {
            let (left, right) = sums_flat.split_at_mut(donor * dimension);
            (
                &mut right[..dimension],
                &mut left[child * dimension..][..dimension],
            )
        };
        for (coordinate, (donor_value, child_value)) in
            donor_sum.iter_mut().zip(child_sum.iter_mut()).enumerate()
        {
            let offset = if coordinate % 2 == 0 {
                SPLIT_OFFSET
            } else {
                -SPLIT_OFFSET
            };
            let original_sum = *donor_value;
            *donor_value = 0.5 * original_sum * (1.0 - offset);
            *child_value = 0.5 * original_sum * (1.0 + offset);
        }
        update_center(
            metric,
            &mut centers_flat[donor * dimension..][..dimension],
            donor_sum,
            half_mass,
        );
        update_center(
            metric,
            &mut centers_flat[child * dimension..][..dimension],
            child_sum,
            half_mass,
        );
    }
    revivals
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_l2_workload_matches_faiss_1_16_closing_means() {
        let samples: Vec<_> = (0..300)
            .flat_map(|i| [f64::from(i % 23 - 11), f64::from(i * 11 % 29 - 14)])
            .collect();
        let mut centers: Vec<f64> = [0, 25, 150, 235]
            .into_iter()
            .flat_map(|row| samples[row * 2..][..2].iter().copied())
            .collect();
        train(Metric::Euclidean, &samples, 2, &mut centers).unwrap();
        // Faiss 1.16.0 NumpyEmeans, three epochs, the same initial centers and
        // per-epoch batch orders, with its default 2D revival policy.
        let expected = [
            [-6.070422649, -7.591549397],
            [-5.474999905, 7.074999809],
            [5.986486435, 6.891891956],
            [5.533333302, -7.453333378],
        ];
        for (actual, expected) in centers.chunks_exact(2).zip(expected) {
            for (actual, expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn scaled_orders_match_faiss_closing_centers_for_both_metrics() {
        // Regenerate with scripts/faiss_scaled_reference.py using Faiss 1.16.0.
        let cases = [
            (
                Metric::Euclidean,
                17,
                [
                    [-5.450000, -6.637500],
                    [-5.256667, 7.726666],
                    [6.123240, 8.021127],
                    [6.209459, -6.621622],
                ],
            ),
            (
                Metric::Euclidean,
                2026,
                [
                    [-5.947183, -6.922535],
                    [-5.033951, 7.648148],
                    [6.423913, 7.702899],
                    [5.705696, -6.727848],
                ],
            ),
            (
                Metric::Cosine,
                17,
                [
                    [-0.618111, -0.786091],
                    [-0.654086, 0.756420],
                    [0.609817, 0.792542],
                    [0.700473, -0.713679],
                ],
            ),
            (
                Metric::Cosine,
                2026,
                [
                    [-0.674483, -0.738290],
                    [-0.622388, 0.782709],
                    [0.639298, 0.768959],
                    [0.648735, -0.761014],
                ],
            ),
        ];
        for (metric, seed, expected) in cases {
            let rows: Vec<_> = (0..300)
                .map(|i| {
                    let x = f64::from(i % 23) - 10.75;
                    let y = f64::from(i * 11 % 29) - 13.5;
                    let divisor = match metric {
                        Metric::Euclidean => 1.0,
                        Metric::Cosine => x.hypot(y),
                    };
                    [x / divisor, y / divisor]
                })
                .collect();
            let mut centers: Vec<f64> = [0, 25, 150, 235]
                .into_iter()
                .flat_map(|i| rows[i])
                .collect();
            let deadline = Instant::now() + std::time::Duration::from_secs(30);
            train_rows(
                metric,
                rows.len(),
                2,
                &mut centers,
                Some((seed, deadline)),
                |i, scratch| scratch.copy_from_slice(&rows[i]),
            )
            .unwrap();
            for (center, reference) in centers.chunks_exact(2).zip(expected) {
                for (actual, expected) in center.iter().zip(reference) {
                    assert!(
                        (actual - expected).abs() < 1e-5,
                        "{metric:?} seed {seed}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn revival_splits_a_busy_cosine_cluster_into_two_unit_centers() {
        let direction = 1.0 / 3.0_f64.sqrt();
        let mut centers = vec![direction; 3];
        centers.extend([-direction; 3]);
        let mut masses = vec![10.0, 0.0];
        let mut sums = vec![10.0 * direction; 3];
        sums.extend([0.0; 3]);
        revive(Metric::Cosine, 3, &mut centers, &mut sums, &mut masses);
        assert_eq!(masses, [5.0, 5.0]);
        assert_ne!(&centers[..3], &centers[3..]);
        for center in centers.chunks_exact(3) {
            let norm = center.iter().map(|value| value * value).sum::<f64>();
            assert!((norm - 1.0).abs() < 1e-12);
            assert!(center.iter().all(|&value| value > 0.0));
        }
    }
}
