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
    let mut acc0 = [0.0_f64; 4];
    let mut acc1 = [0.0_f64; 4];
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        for lane in 0..4 {
            acc0[lane] = ac[lane].mul_add(bc[lane], acc0[lane]);
            acc1[lane] = ac[lane + 4].mul_add(bc[lane + 4], acc1[lane]);
        }
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        rem += x * y;
    }
    let sum = [
        acc0[0] + acc1[0],
        acc0[1] + acc1[1],
        acc0[2] + acc1[2],
        acc0[3] + acc1[3],
    ];
    ((sum[0] + sum[1]) + (sum[2] + sum[3])) + rem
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
    let mut acc0 = [0.0_f64; 4];
    let mut acc1 = [0.0_f64; 4];
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        for lane in 0..4 {
            let d0 = ac[lane] - bc[lane];
            let d1 = ac[lane + 4] - bc[lane + 4];
            acc0[lane] = d0.mul_add(d0, acc0[lane]);
            acc1[lane] = d1.mul_add(d1, acc1[lane]);
        }
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        let d = x - y;
        rem += d * d;
    }
    let sum = [
        acc0[0] + acc1[0],
        acc0[1] + acc1[1],
        acc0[2] + acc1[2],
        acc0[3] + acc1[3],
    ];
    ((sum[0] + sum[1]) + (sum[2] + sum[3])) + rem
}

#[inline]
fn dot_f32_8(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0_f32; 8];
    let mut ac = a.chunks_exact(8);
    let mut bc = b.chunks_exact(8);
    for (x, y) in ac.by_ref().zip(bc.by_ref()) {
        for lane in 0..8 {
            acc[lane] = x[lane].mul_add(y[lane], acc[lane]);
        }
    }
    let mut rem = 0.0_f32;
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder()) {
        rem = x.mul_add(y, rem);
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + rem
}

#[inline]
fn dot_f32_4x8(c0: &[f32], c1: &[f32], c2: &[f32], c3: &[f32], q: &[f32]) -> [f32; 4] {
    let n = q.len();
    let (c0, c1, c2, c3, q) = (&c0[..n], &c1[..n], &c2[..n], &c3[..n], &q[..n]);
    let mut a0 = [0.0_f32; 8];
    let mut a1 = [0.0_f32; 8];
    let mut a2 = [0.0_f32; 8];
    let mut a3 = [0.0_f32; 8];
    let mut qc = q.chunks_exact(8);
    let mut c0c = c0.chunks_exact(8);
    let mut c1c = c1.chunks_exact(8);
    let mut c2c = c2.chunks_exact(8);
    let mut c3c = c3.chunks_exact(8);
    for ((((qv, v0), v1), v2), v3) in qc
        .by_ref()
        .zip(c0c.by_ref())
        .zip(c1c.by_ref())
        .zip(c2c.by_ref())
        .zip(c3c.by_ref())
    {
        for lane in 0..8 {
            let ql = qv[lane];
            a0[lane] = v0[lane].mul_add(ql, a0[lane]);
            a1[lane] = v1[lane].mul_add(ql, a1[lane]);
            a2[lane] = v2[lane].mul_add(ql, a2[lane]);
            a3[lane] = v3[lane].mul_add(ql, a3[lane]);
        }
    }
    let (mut r0, mut r1, mut r2, mut r3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for ((((&qv, &v0), &v1), &v2), &v3) in qc
        .remainder()
        .iter()
        .zip(c0c.remainder())
        .zip(c1c.remainder())
        .zip(c2c.remainder())
        .zip(c3c.remainder())
    {
        r0 = v0.mul_add(qv, r0);
        r1 = v1.mul_add(qv, r1);
        r2 = v2.mul_add(qv, r2);
        r3 = v3.mul_add(qv, r3);
    }
    let hsum = |acc: [f32; 8], rem: f32| -> f32 {
        ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + rem
    };
    [hsum(a0, r0), hsum(a1, r1), hsum(a2, r2), hsum(a3, r3)]
}

#[inline]
fn squared_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0_f32; 8];
    let mut ac = a.chunks_exact(8);
    let mut bc = b.chunks_exact(8);
    for (x, y) in ac.by_ref().zip(bc.by_ref()) {
        for lane in 0..8 {
            let d = x[lane] - y[lane];
            acc[lane] = d.mul_add(d, acc[lane]);
        }
    }
    let mut rem = 0.0_f32;
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder()) {
        let d = x - y;
        rem = d.mul_add(d, rem);
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + rem
}

/// Contiguous flat `f32` centroid matrix with precomputed squared norms for fast
/// SIMD-friendly 4-center batched ranking (`vmovups`/`vfmadd231ps %ymm`) and partial `top_k` selection.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatCentersF32 {
    dimension: usize,
    count: usize,
    centers_flat: Vec<f32>,
    center_norm_sq: Vec<f32>,
}

impl FlatCentersF32 {
    /// Builds a contiguous `f32` matrix from existing `f64` center rows, returning `None`
    /// if empty, jagged, or if any coordinate/norm overflows finite `f32`.
    pub fn from_f64_rows(rows: &[Vec<f64>]) -> Option<Self> {
        let count = rows.len();
        let dimension = rows.first()?.len();
        if count == 0 || dimension == 0 {
            return None;
        }
        let total = count.checked_mul(dimension)?;
        let mut centers_flat = Vec::with_capacity(total);
        let mut center_norm_sq = Vec::with_capacity(count);
        for row in rows {
            if row.len() != dimension {
                return None;
            }
            let start = centers_flat.len();
            for &v in row {
                let f = v as f32;
                if !v.is_finite() || !f.is_finite() {
                    return None;
                }
                centers_flat.push(f);
            }
            let norm_sq = dot_f32_8(&centers_flat[start..], &centers_flat[start..]);
            if !norm_sq.is_finite() {
                return None;
            }
            center_norm_sq.push(norm_sq);
        }
        Some(Self {
            dimension,
            count,
            centers_flat,
            center_norm_sq,
        })
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn estimated_bytes(&self) -> usize {
        self.centers_flat.capacity() * size_of::<f32>()
            + self.center_norm_sq.capacity() * size_of::<f32>()
    }

    /// Ranks centers against `vector`, returning up to `top_k` ordinals sorted by `(dist, ordinal)`.
    /// Returns `None` if `vector` length/values or any intermediate `f32` arithmetic overflows,
    /// allowing callers to fall back seamlessly to `f64` ranking.
    pub fn rank(&self, metric: Metric, vector: &[f32], top_k: usize) -> Option<Vec<usize>> {
        if self.count == 0 || top_k == 0 {
            return Some(Vec::new());
        }
        if vector.len() != self.dimension || vector.iter().any(|x| !x.is_finite()) {
            return None;
        }
        if metric == Metric::Cosine {
            let norm = vector
                .iter()
                .map(|&x| {
                    let d = f64::from(x);
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            if !norm.is_finite() || norm <= 0.0 {
                return None;
            }
            if self.dimension <= 1024 {
                let mut q_buf = [0.0_f32; 1024];
                for (dst, &x) in q_buf[..self.dimension].iter_mut().zip(vector) {
                    let v = (f64::from(x) / norm) as f32;
                    if !v.is_finite() {
                        return None;
                    }
                    *dst = v;
                }
                return self.rank_prepared(&q_buf[..self.dimension], top_k);
            }
            let mut q_vec = Vec::with_capacity(self.dimension);
            for &x in vector {
                let v = (f64::from(x) / norm) as f32;
                if !v.is_finite() {
                    return None;
                }
                q_vec.push(v);
            }
            return self.rank_prepared(&q_vec, top_k);
        }
        self.rank_prepared(vector, top_k)
    }

    fn rank_prepared(&self, q: &[f32], top_k: usize) -> Option<Vec<usize>> {
        let dim = self.dimension;
        let q_norm_sq = dot_f32_8(q, q);
        if !q_norm_sq.is_finite() {
            return None;
        }
        let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(self.count);
        let mut i = 0;
        while i + 4 <= self.count {
            let b0 = i * dim;
            let c0 = &self.centers_flat[b0..b0 + dim];
            let c1 = &self.centers_flat[b0 + dim..b0 + 2 * dim];
            let c2 = &self.centers_flat[b0 + 2 * dim..b0 + 3 * dim];
            let c3 = &self.centers_flat[b0 + 3 * dim..b0 + 4 * dim];
            let dots = dot_f32_4x8(c0, c1, c2, c3, q);
            let slices = [c0, c1, c2, c3];
            for (lane, &dot) in dots.iter().enumerate() {
                let idx = i + lane;
                let sum_sq = self.center_norm_sq[idx] + q_norm_sq;
                let approx = sum_sq - 2.0_f32 * dot;
                let dist = if approx.is_finite() && sum_sq.is_finite() && approx >= sum_sq * 1e-3 {
                    approx
                } else {
                    squared_distance_f32(slices[lane], q)
                };
                if !dist.is_finite() {
                    return None;
                }
                ranked.push((idx, dist));
            }
            i += 4;
        }
        while i < self.count {
            let center = &self.centers_flat[i * dim..(i + 1) * dim];
            let sum_sq = self.center_norm_sq[i] + q_norm_sq;
            let approx = sum_sq - 2.0_f32 * dot_f32_8(center, q);
            let dist = if approx.is_finite() && sum_sq.is_finite() && approx >= sum_sq * 1e-3 {
                approx
            } else {
                squared_distance_f32(center, q)
            };
            if !dist.is_finite() {
                return None;
            }
            ranked.push((i, dist));
            i += 1;
        }
        let keep = top_k.min(ranked.len());
        if keep < ranked.len() {
            ranked.select_nth_unstable_by(keep, |a, b| {
                a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
            });
            ranked.truncate(keep);
        }
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        Some(ranked.into_iter().map(|(idx, _)| idx).collect())
    }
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

    #[test]
    fn flat_centers_f32_rank_matches_f64_and_selects_top_k_deterministically() {
        for dim in [1_usize, 9, 128, 768] {
            let count = 32;
            let rows: Vec<Vec<f64>> = (0..count)
                .map(|c| {
                    (0..dim)
                        .map(|d| (((c * 17 + d * 11) % 37) as f64 - 18.0) * 0.05)
                        .collect()
                })
                .collect();
            let flat = FlatCentersF32::from_f64_rows(&rows).unwrap();
            let query: Vec<f32> = (0..dim)
                .map(|d| (((d * 7 + 3) % 29) as f32 - 14.0) * 0.07)
                .collect();
            for metric in [Metric::Euclidean, Metric::Cosine] {
                let q_coord = coordinates(metric, &query);
                let mut ref_ranked: Vec<(usize, f64)> = rows
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (i, squared_distance(c, &q_coord)))
                    .collect();
                ref_ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                let got = flat.rank(metric, &query, 4).unwrap();
                let exp: Vec<usize> = ref_ranked.into_iter().take(4).map(|(i, _)| i).collect();
                assert_eq!(got, exp, "dim={dim} metric={metric:?}");
            }
        }
    }
}
