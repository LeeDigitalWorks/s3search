//! Centroid training and final checkpoint assignment.
mod emeans;
mod flat;
mod hierarchical;

pub use emeans::TrainingPass;
pub use flat::{FlatCentroids, FlatSample, FlatTrainingOptions, FlatTrainingPlan};
pub use hierarchical::{
    HierarchicalCentroids, HierarchicalTrainingOptions, rank_centers, rank_centers_with_distances,
};

use crate::{
    Centroids, Error, MAX_CLUSTERS, Result,
    centroids::{coordinates, squared_distance},
};
use s3v_proto::{IndexSchema, VersionedDocument};
use std::collections::BTreeMap;

const TRAINING_SAMPLES: usize = 1024;

/// Logical element-payload allowance for the explicitly named training arrays.
/// This is not an eligibility check, allocator measurement or total-build size.
pub fn training_charge(record_count: usize, dimension: usize) -> Result<usize> {
    TrainingLayout::new(record_count, dimension)?.working_bytes()
}

struct TrainingLayout {
    step: usize,
    samples: usize,
    clusters: usize,
    dimension: usize,
}

impl TrainingLayout {
    fn new(record_count: usize, dimension: usize) -> Result<Self> {
        if record_count == 0 {
            return Err(Error::Invalid("centroid training requires records".into()));
        }
        let step = (record_count / TRAINING_SAMPLES).max(1);
        let samples = record_count.div_ceil(step).min(TRAINING_SAMPLES);
        let clusters = record_count.div_ceil(256).clamp(2, MAX_CLUSTERS);
        Ok(Self {
            step,
            samples,
            clusters,
            dimension,
        })
    }

    fn sample_vectors_flat(
        &self,
        metric: s3v_proto::Metric,
        records: &BTreeMap<String, VersionedDocument>,
    ) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.samples * self.dimension);
        for record in records.values().step_by(self.step).take(self.samples) {
            flat.extend(coordinates(metric, &record.document.vector));
        }
        flat
    }

    fn working_bytes(&self) -> Result<usize> {
        // samples/centers/sums/batch_sums/closing_sums, nearest, masses and one
        // final-assignment coordinate; count vectors, ordering and one revival
        // partition allowance. Retained centers/keys and other allocations are
        // deliberately outside this planning-worker reservation.
        let matrix = self
            .clusters
            .checked_mul(self.dimension)
            .and_then(|elements| elements.checked_mul(4));
        let allowances = [
            (self.samples.checked_mul(self.dimension), size_of::<f64>()),
            (matrix, size_of::<f64>()),
            (Some(self.samples), size_of::<f64>()),
            (Some(self.clusters), size_of::<f64>()),
            (Some(self.dimension), size_of::<f64>()),
            (self.clusters.checked_mul(2), size_of::<i32>()),
            (Some(self.samples), size_of::<usize>()),
            (Some(self.clusters), size_of::<usize>()),
        ];
        allowances
            .into_iter()
            .try_fold(0_usize, |total, (elements, width)| {
                let charge = elements
                    .and_then(|elements| elements.checked_mul(width))
                    .and_then(|bytes| total.checked_add(bytes))
                    .ok_or_else(|| {
                        Error::Capacity("centroid training allocation estimate overflow".into())
                    })?;
                Ok(charge)
            })
    }
}

fn closest_with_loss_flat(centers_flat: &[f64], dimension: usize, vector: &[f64]) -> (usize, f64) {
    if dimension == 0 {
        return (0, 0.0);
    }
    centers_flat
        .chunks_exact(dimension)
        .enumerate()
        .map(|(i, center)| (i, squared_distance(center, vector)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("nonempty centroid index")
}

fn closest_with_loss_norms(
    centers_flat: &[f64],
    center_norm_sq: &[f64],
    dimension: usize,
    vector: &[f64],
) -> (usize, f64) {
    if dimension == 0 {
        return (0, 0.0);
    }
    let target_norm_sq = crate::centroids::dot_unrolled(vector, vector);
    let mut chunks = centers_flat
        .chunks_exact(dimension)
        .zip(center_norm_sq)
        .enumerate();
    let Some((mut best_idx, (first_center, _))) = chunks.next() else {
        panic!("nonempty centroid index");
    };
    let mut best_dist = squared_distance(first_center, vector);
    for (idx, (center, &norm_sq)) in chunks {
        let sum_sq = norm_sq + target_norm_sq;
        let approx = sum_sq - 2.0 * crate::centroids::dot_unrolled(center, vector);
        if !approx.is_finite()
            || !sum_sq.is_finite()
            || approx <= best_dist
            || (approx - best_dist) <= sum_sq * 1e-9
        {
            let exact = squared_distance(center, vector);
            if exact.total_cmp(&best_dist) == std::cmp::Ordering::Less {
                best_idx = idx;
                best_dist = exact;
            }
        }
    }
    (best_idx, best_dist)
}

fn farthest_point_seeds_flat(
    samples_flat: &[f64],
    sample_count: usize,
    dimension: usize,
    count: usize,
) -> Vec<f64> {
    let mut centers = Vec::with_capacity(count * dimension);
    centers.extend_from_slice(&samples_flat[..dimension]);
    let mut nearest = vec![f64::INFINITY; sample_count];
    while centers.len() / dimension < count {
        let last = &centers[centers.len() - dimension..];
        for (distance, sample) in nearest.iter_mut().zip(samples_flat.chunks_exact(dimension)) {
            *distance = distance.min(squared_distance(last, sample));
        }
        let (i, _) = nearest
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("nonempty training sample");
        centers.extend_from_slice(&samples_flat[i * dimension..][..dimension]);
    }
    centers
}

impl Centroids {
    pub fn build(
        schema: &IndexSchema,
        records: &BTreeMap<String, VersionedDocument>,
    ) -> Result<Self> {
        let layout = TrainingLayout::new(records.len(), schema.dimension)?;
        let count = layout.clusters;
        let samples_flat = layout.sample_vectors_flat(schema.metric, records);
        debug_assert_eq!(samples_flat.len(), layout.samples * layout.dimension);
        let mut centers_flat =
            farthest_point_seeds_flat(&samples_flat, layout.samples, layout.dimension, count);
        emeans::train(
            schema.metric,
            &samples_flat,
            layout.dimension,
            &mut centers_flat,
        )?;
        let mut keys = vec![Vec::new(); count];
        for (key, record) in records {
            let (i, _) = closest_with_loss_flat(
                &centers_flat,
                layout.dimension,
                &coordinates(schema.metric, &record.document.vector),
            );
            keys[i].push(key.clone());
        }
        Ok(Self::from_flat(layout.dimension, centers_flat, keys))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> BTreeMap<String, VersionedDocument> {
        (0..1025)
            .map(|ordinal| {
                let key = format!("key-{ordinal:04}");
                (
                    key.clone(),
                    VersionedDocument {
                        sequence: ordinal + 1,
                        document: s3v_proto::Document {
                            key,
                            vector: vec![
                                ordinal as f32,
                                ordinal as f32 * 0.25 + 0.25,
                                -(ordinal as f32 % 5.0),
                            ],
                            text: None,
                            metadata: BTreeMap::new(),
                        },
                    },
                )
            })
            .collect()
    }

    #[test]
    fn layout_boundaries_and_charge_arithmetic_are_checked() {
        for (records, step, samples, clusters) in [
            (1, 1, 1, 2),
            (1024, 1, 1024, 4),
            (1025, 1, 1024, 5),
            (2049, 2, 1024, 9),
            (16384, 16, 1024, 64),
        ] {
            let layout = TrainingLayout::new(records, 256).unwrap();
            assert_eq!(layout.step, step);
            assert_eq!(layout.samples, samples);
            assert_eq!(layout.clusters, clusters);
        }
        assert_eq!(training_charge(1024, 1).unwrap(), 24_808);
        assert_eq!(training_charge(16384, 256).unwrap(), 2_641_408);
        assert!(matches!(training_charge(0, 3), Err(Error::Invalid(_))));
        assert!(matches!(
            training_charge(usize::MAX, usize::MAX),
            Err(Error::Capacity(_))
        ));
    }

    fn training_fingerprint(trained: &Centroids) -> String {
        use sha2::{Digest, Sha256};

        let mut digest = Sha256::new();
        for center in trained.centers() {
            digest.update(center.len().to_le_bytes());
            for coordinate in center {
                digest.update(coordinate.to_bits().to_le_bytes());
            }
        }
        for keys in &trained.keys {
            digest.update(keys.len().to_le_bytes());
            for key in keys {
                digest.update(key.len().to_le_bytes());
                digest.update(key.as_bytes());
            }
        }
        s3v_format::encode_hex_lower(&digest.finalize())
    }

    #[test]
    fn layout_preserves_pinned_training_goldens() {
        let records = fixture();
        // These fingerprints cover every final center's f64 bit patterns and
        // every ordered key assignment. They were captured from the legacy
        // constructor after exact differential checks for both metrics.
        for (metric, expected) in [
            (
                s3v_proto::Metric::Euclidean,
                "74b720e39a2df6394c992ace60ba3458fdc2a7eee2ea245032d62fda702e6112",
            ),
            (
                s3v_proto::Metric::Cosine,
                "f68affe01306abb2ac079b491c37febfd2088796a593777e44e7e1a6b079822b",
            ),
        ] {
            let schema = IndexSchema {
                version: 1,
                dimension: 3,
                metric,
            };
            let trained = Centroids::build(&schema, &records).unwrap();
            assert_eq!(training_fingerprint(&trained), expected);
        }
    }
}
