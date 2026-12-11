//! Derived in-memory candidate index for an immutable checkpoint.
use s3v_proto::Metric;

pub const MIN_RECORDS: usize = 1024;

#[derive(Debug, Clone)]
pub struct Centroids {
    pub(crate) dimension: usize,
    pub(crate) centers_flat: Vec<f64>,
    pub(crate) center_norm_sq: Vec<f64>,
    pub(crate) keys: Vec<Vec<String>>,
}

fn unit_vector(vector: &[f32]) -> Vec<f64> {
    let norm = vector
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    vector.iter().map(|&x| f64::from(x) / norm).collect()
}

pub(crate) fn dot_unrolled(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        rem += x * y;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem
}

pub(crate) fn flat_center_norms_sq(centers_flat: &[f64], dimension: usize) -> Vec<f64> {
    if dimension == 0 {
        return Vec::new();
    }
    centers_flat
        .chunks_exact(dimension)
        .map(|center| dot_unrolled(center, center))
        .collect()
}

pub(crate) fn flat_squared_distance(
    center: &[f64],
    center_norm_sq: f64,
    target: &[f64],
    target_norm_sq: f64,
) -> f64 {
    let sum_sq = center_norm_sq + target_norm_sq;
    let approx = sum_sq - 2.0 * dot_unrolled(center, target);
    if approx.is_finite() && sum_sq.is_finite() && approx >= sum_sq * 1e-6 {
        approx
    } else {
        squared_distance(center, target)
    }
}

pub fn squared_distance(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        let d0 = ac[0] - bc[0];
        let d1 = ac[1] - bc[1];
        let d2 = ac[2] - bc[2];
        let d3 = ac[3] - bc[3];
        let d4 = ac[4] - bc[4];
        let d5 = ac[5] - bc[5];
        let d6 = ac[6] - bc[6];
        let d7 = ac[7] - bc[7];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        s4 += d4 * d4;
        s5 += d5 * d5;
        s6 += d6 * d6;
        s7 += d7 * d7;
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        let d = x - y;
        rem += d * d;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem
}

pub fn coordinates(metric: Metric, vector: &[f32]) -> Vec<f64> {
    match metric {
        Metric::Euclidean => vector.iter().copied().map(f64::from).collect(),
        Metric::Cosine => unit_vector(vector),
    }
}

impl Centroids {
    pub(crate) fn from_flat(
        dimension: usize,
        centers_flat: Vec<f64>,
        keys: Vec<Vec<String>>,
    ) -> Self {
        let center_norm_sq = flat_center_norms_sq(&centers_flat, dimension);
        Self {
            dimension,
            centers_flat,
            center_norm_sq,
            keys,
        }
    }

    /// Full-precision cluster centers as contiguous slices in deterministic training order.
    pub fn centers(&self) -> std::slice::ChunksExact<'_, f64> {
        if self.dimension == 0 {
            [].chunks_exact(1)
        } else {
            self.centers_flat.chunks_exact(self.dimension)
        }
    }

    /// Rank all cluster centers by squared Euclidean distance over the contiguous center matrix.
    pub fn rank(&self, coordinates: &[f64]) -> Vec<(usize, f64)> {
        if self.dimension == 0 {
            return (0..self.keys.len()).map(|i| (i, 0.0)).collect();
        }
        let target_norm_sq = dot_unrolled(coordinates, coordinates);
        let mut ranked: Vec<_> = self
            .centers_flat
            .chunks_exact(self.dimension)
            .zip(&self.center_norm_sq)
            .enumerate()
            .map(|(i, (center, &norm_sq))| {
                (
                    i,
                    flat_squared_distance(center, norm_sq, coordinates, target_norm_sq),
                )
            })
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        ranked
    }

    /// Canonically ordered record keys assigned to each center.
    pub fn keys(&self) -> &[Vec<String>] {
        &self.keys
    }

    /// Consume the index without changing center or key iteration order.
    pub fn into_parts(self) -> (Vec<Vec<f64>>, Vec<Vec<String>>) {
        let centers = if self.dimension == 0 {
            vec![Vec::new(); self.keys.len()]
        } else {
            self.centers_flat
                .chunks_exact(self.dimension)
                .map(<[f64]>::to_vec)
                .collect()
        };
        (centers, self.keys)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.centers_flat.capacity() * size_of::<f64>()
            + self.center_norm_sq.capacity() * size_of::<f64>()
            + self
                .keys
                .iter()
                .map(|keys| {
                    keys.capacity() * size_of::<String>()
                        + keys.iter().map(String::capacity).sum::<usize>()
                })
                .sum::<usize>()
            + 4096
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squared_distance_matches_scalar_reference_across_dimensions() {
        for dim in [0, 1, 3, 7, 8, 15, 16, 768, 1536] {
            let a: Vec<f64> = (0..dim).map(|i| ((i % 29) as f64) * 0.13 - 1.7).collect();
            let b: Vec<f64> = (0..dim).map(|i| ((i % 17) as f64) * 0.21 + 0.4).collect();
            let reference: f64 = a.iter().zip(&b).map(|(x, y)| (x - y).powi(2)).sum();
            let actual = squared_distance(&a, &b);
            if dim == 0 {
                assert_eq!(actual, 0.0, "dim={dim}");
            } else if dim < 8 {
                assert_eq!(actual.to_bits(), reference.to_bits(), "dim={dim}");
            } else {
                let rel = (actual - reference).abs() / reference.abs().max(1.0);
                assert!(
                    rel < 1e-11,
                    "dim={dim} actual={actual} reference={reference}"
                );
            }
        }
        assert_eq!(
            squared_distance(&[1.0, 4.0, 9.0], &[1.0, 1.0]),
            squared_distance(&[1.0, 4.0], &[1.0, 1.0])
        );
    }

    #[test]
    fn flat_centroids_rank_and_into_parts_preserve_exact_ordering() {
        for dim in [1usize, 9, 128, 1536] {
            let k = 8;
            let mut flat = Vec::with_capacity(k * dim);
            for cluster in 0..k {
                for d in 0..dim {
                    flat.push(((cluster * 7 + d * 3) % 19) as f64 * 0.25 - 1.5);
                }
            }
            let keys: Vec<Vec<String>> = (0..k).map(|i| vec![format!("k-{i}")]).collect();
            let centroids = Centroids::from_flat(dim, flat.clone(), keys);
            let target: Vec<f64> = (0..dim)
                .map(|d| ((d * 5) % 13) as f64 * 0.25 - 1.0)
                .collect();
            let ranked = centroids.rank(&target);
            let mut reference: Vec<(usize, f64)> = flat
                .chunks_exact(dim)
                .enumerate()
                .map(|(i, c)| (i, squared_distance(c, &target)))
                .collect();
            reference.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            assert_eq!(
                ranked.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
                reference.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
                "dim={dim} cluster rank order drifted"
            );
            for ((_, got), (_, exp)) in ranked.iter().zip(&reference) {
                let denom = exp.abs().max(1e-12);
                assert!((got - exp).abs() / denom < 1e-12);
            }
            let (rows, out_keys) = centroids.into_parts();
            assert_eq!(rows.len(), k);
            assert_eq!(out_keys.len(), k);
            for (c_idx, row) in rows.iter().enumerate() {
                assert_eq!(row.as_slice(), &flat[c_idx * dim..][..dim]);
            }
        }
    }
}
