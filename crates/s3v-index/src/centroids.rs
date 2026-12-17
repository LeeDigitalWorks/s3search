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

pub(crate) fn safe_query_coordinates(metric: Metric, vector: &[f32]) -> Vec<f64> {
    match metric {
        Metric::Euclidean => vector.iter().copied().map(f64::from).collect(),
        Metric::Cosine => {
            let norm = vector
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt();
            if norm > 0.0 && norm.is_finite() {
                vector.iter().map(|&x| f64::from(x) / norm).collect()
            } else {
                vec![0.0; vector.len()]
            }
        }
    }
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

#[inline]
fn squared_distance_into_f64<T: Copy + Into<f64>>(a: &[T], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc0 = [0.0_f64; 4];
    let mut acc1 = [0.0_f64; 4];
    let mut a_chunks = a.chunks_exact(8);
    let mut b_chunks = b.chunks_exact(8);
    for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        for lane in 0..4 {
            let d0 = ac[lane].into() - bc[lane];
            let d1 = ac[lane + 4].into() - bc[lane + 4];
            acc0[lane] = d0.mul_add(d0, acc0[lane]);
            acc1[lane] = d1.mul_add(d1, acc1[lane]);
        }
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        let d = x.into() - y;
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

pub fn squared_distance(a: &[f64], b: &[f64]) -> f64 {
    squared_distance_into_f64(a, b)
}

#[inline]
fn accum_f32_8(acc: &mut [f32; 8], x: &[f32; 8], y: &[f32; 8]) {
    for lane in 0..8 {
        acc[lane] = x[lane].mul_add(y[lane], acc[lane]);
    }
}

#[inline]
fn accum_sq_diff_f32_8(acc: &mut [f32; 8], x: &[f32; 8], y: &[f32; 8]) {
    for lane in 0..8 {
        let d = x[lane] - y[lane];
        acc[lane] = d.mul_add(d, acc[lane]);
    }
}

#[inline]
fn hsum_f32_8(acc: [f32; 8], rem: f32) -> f32 {
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7])) + rem
}

#[inline]
fn accum_tile_f32_8x2(
    acc0: &mut [f32; 8],
    acc1: &mut [f32; 8],
    c_tile: &[[f32; 8]],
    q_tile: &[[f32; 8]],
) {
    let (c_pairs, c_tail) = c_tile.as_chunks::<2>();
    let (q_pairs, q_tail) = q_tile.as_chunks::<2>();
    for ([c0, c1], [q0, q1]) in c_pairs.iter().zip(q_pairs) {
        accum_f32_8(acc0, c0, q0);
        accum_f32_8(acc1, c1, q1);
    }
    for (x, y) in c_tail.iter().zip(q_tail) {
        accum_f32_8(acc0, x, y);
    }
}

#[inline]
fn dot_f32_8(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, a_rem) = a[..n].as_chunks::<8>();
    let (bc, b_rem) = b[..n].as_chunks::<8>();
    let mut acc0 = [0.0_f32; 8];
    let mut acc1 = [0.0_f32; 8];
    accum_tile_f32_8x2(&mut acc0, &mut acc1, ac, bc);
    let mut rem = 0.0_f32;
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        rem = x.mul_add(y, rem);
    }
    let acc = core::array::from_fn(|lane| acc0[lane] + acc1[lane]);
    hsum_f32_8(acc, rem)
}

#[inline]
pub fn dot_f32_4x8(c0: &[f32], c1: &[f32], c2: &[f32], c3: &[f32], q: &[f32]) -> [f32; 4] {
    let n = q.len();
    let (qc, q_rem) = q[..n].as_chunks::<8>();
    let (c0c, c0_rem) = c0[..n].as_chunks::<8>();
    let (c1c, c1_rem) = c1[..n].as_chunks::<8>();
    let (c2c, c2_rem) = c2[..n].as_chunks::<8>();
    let (c3c, c3_rem) = c3[..n].as_chunks::<8>();
    // Tile across rows sequentially per L1-resident block of `q` with dual accumulators
    // per row so LLVM emits two independent 256-bit `%ymm` FMA chains per row.
    const TILE_CHUNKS: usize = 64; // 512 floats = 2 KiB of `q` pinned in L1d
    let (mut a00, mut a01) = ([0.0_f32; 8], [0.0_f32; 8]);
    let (mut a10, mut a11) = ([0.0_f32; 8], [0.0_f32; 8]);
    let (mut a20, mut a21) = ([0.0_f32; 8], [0.0_f32; 8]);
    let (mut a30, mut a31) = ([0.0_f32; 8], [0.0_f32; 8]);
    let mut start = 0usize;
    while start < qc.len() {
        let end = (start + TILE_CHUNKS).min(qc.len());
        let qt = &qc[start..end];
        accum_tile_f32_8x2(&mut a00, &mut a01, &c0c[start..end], qt);
        accum_tile_f32_8x2(&mut a10, &mut a11, &c1c[start..end], qt);
        accum_tile_f32_8x2(&mut a20, &mut a21, &c2c[start..end], qt);
        accum_tile_f32_8x2(&mut a30, &mut a31, &c3c[start..end], qt);
        start = end;
    }
    let (mut r0, mut r1, mut r2, mut r3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for ((((&qv, &v0), &v1), &v2), &v3) in
        q_rem.iter().zip(c0_rem).zip(c1_rem).zip(c2_rem).zip(c3_rem)
    {
        r0 = v0.mul_add(qv, r0);
        r1 = v1.mul_add(qv, r1);
        r2 = v2.mul_add(qv, r2);
        r3 = v3.mul_add(qv, r3);
    }
    [
        hsum_f32_8(core::array::from_fn(|l| a00[l] + a01[l]), r0),
        hsum_f32_8(core::array::from_fn(|l| a10[l] + a11[l]), r1),
        hsum_f32_8(core::array::from_fn(|l| a20[l] + a21[l]), r2),
        hsum_f32_8(core::array::from_fn(|l| a30[l] + a31[l]), r3),
    ]
}

#[inline]
fn squared_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, a_rem) = a[..n].as_chunks::<8>();
    let (bc, b_rem) = b[..n].as_chunks::<8>();
    let (ac_pairs, ac_tail) = ac.as_chunks::<2>();
    let (bc_pairs, bc_tail) = bc.as_chunks::<2>();
    let mut acc0 = [0.0_f32; 8];
    let mut acc1 = [0.0_f32; 8];
    for ([a0, a1], [b0, b1]) in ac_pairs.iter().zip(bc_pairs) {
        accum_sq_diff_f32_8(&mut acc0, a0, b0);
        accum_sq_diff_f32_8(&mut acc1, a1, b1);
    }
    for (x, y) in ac_tail.iter().zip(bc_tail) {
        accum_sq_diff_f32_8(&mut acc0, x, y);
    }
    let mut rem = 0.0_f32;
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        let d = x - y;
        rem = d.mul_add(d, rem);
    }
    let acc = core::array::from_fn(|lane| acc0[lane] + acc1[lane]);
    hsum_f32_8(acc, rem)
}

#[inline]
fn squared_dist_from_dot_f32(
    center: &[f32],
    center_norm_sq: f32,
    q: &[f32],
    q_norm_sq: f32,
    dot: f32,
) -> Option<f32> {
    let sum_sq = center_norm_sq + q_norm_sq;
    let approx = sum_sq - 2.0_f32 * dot;
    let dist = if approx.is_finite() && sum_sq.is_finite() && approx > sum_sq * 1e-4_f32 {
        approx.max(0.0_f32)
    } else {
        squared_distance_f32(center, q)
    };
    if !dist.is_finite() {
        return None;
    }
    Some(dist)
}

const STACK_RANK_CAP: usize = 64;

#[inline]
fn cmp_ranked_f32(a: &(usize, f32), b: &(usize, f32)) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn sift_down_max_ranked(heap: &mut [(usize, f32)], mut idx: usize) {
    let len = heap.len();
    loop {
        let left = 2 * idx + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut largest = left;
        if right < len && cmp_ranked_f32(&heap[right], &heap[left]) == std::cmp::Ordering::Greater {
            largest = right;
        }
        if cmp_ranked_f32(&heap[largest], &heap[idx]) != std::cmp::Ordering::Greater {
            break;
        }
        heap.swap(idx, largest);
        idx = largest;
    }
}

#[inline]
fn heapify_max_ranked(heap: &mut [(usize, f32)]) {
    for idx in (0..heap.len() / 2).rev() {
        sift_down_max_ranked(heap, idx);
    }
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
    fn from_f64_row_iter<'a, I>(mut rows: I) -> Option<Self>
    where
        I: ExactSizeIterator<Item = &'a [f64]>,
    {
        let count = rows.len();
        if count == 0 {
            return None;
        }
        let first = rows.next()?;
        let dimension = first.len();
        if dimension == 0 {
            return None;
        }
        let total = count.checked_mul(dimension)?;
        let mut centers_flat = Vec::with_capacity(total);
        let mut center_norm_sq = Vec::with_capacity(count);
        for row in std::iter::once(first).chain(rows) {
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

    /// Builds a contiguous `f32` matrix from existing `f64` center rows, returning `None`
    /// if empty, jagged, or if any coordinate/norm overflows finite `f32`.
    pub fn from_f64_rows(rows: &[Vec<f64>]) -> Option<Self> {
        Self::from_f64_row_iter(rows.iter().map(Vec::as_slice))
    }

    /// Builds a contiguous `f32` matrix from an exact-size iterator of `f64` center slices,
    /// returning `None` if empty, jagged, or if any coordinate/norm overflows finite `f32`.
    pub fn from_f64_slices<'a, I>(rows: I) -> Option<Self>
    where
        I: ExactSizeIterator<Item = &'a [f64]>,
    {
        Self::from_f64_row_iter(rows)
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn estimated_bytes(&self) -> usize {
        self.centers_flat
            .capacity()
            .saturating_mul(size_of::<f32>())
            .saturating_add(
                self.center_norm_sq
                    .capacity()
                    .saturating_mul(size_of::<f32>()),
            )
    }

    pub fn heap_bytes(&self) -> usize {
        self.estimated_bytes()
    }

    /// Deterministic `f64` fallback ranking returning `(ordinal, squared_distance)` pairs
    /// from stored `f32` centers when `f32` scoring overflows or inputs are degenerate.
    pub fn rank_f64_fallback_with_distances(
        &self,
        metric: Metric,
        vector: &[f32],
        top_k: usize,
    ) -> Vec<(usize, f64)> {
        if self.count == 0 || top_k == 0 {
            return Vec::new();
        }
        let keep = top_k.min(self.count);
        if self.dimension == 0
            || vector.len() != self.dimension
            || vector.iter().any(|x| !x.is_finite())
        {
            return (0..keep).map(|idx| (idx, f64::INFINITY)).collect();
        }
        let query = safe_query_coordinates(metric, vector);
        let mut ranked: Vec<(usize, f64)> = (0..self.count)
            .map(|idx| {
                let start = idx * self.dimension;
                let center = &self.centers_flat[start..start + self.dimension];
                (idx, squared_distance_into_f64(center, &query))
            })
            .collect();
        if keep < ranked.len() {
            ranked.select_nth_unstable_by(keep, |a, b| {
                a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
            });
            ranked.truncate(keep);
        }
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        ranked
    }

    /// Deterministic `f64` fallback ranking from stored `f32` centers when `f32` scoring
    /// overflows or a caller passes non-finite/degenerate coordinates.
    pub fn rank_f64_fallback(&self, metric: Metric, vector: &[f32], top_k: usize) -> Vec<usize> {
        self.rank_f64_fallback_with_distances(metric, vector, top_k)
            .into_iter()
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Ranks centers against `vector`, returning up to `top_k` ordinals sorted by `(dist, ordinal)`.
    /// Returns `None` if `vector` length/values or any intermediate `f32` arithmetic overflows,
    /// allowing callers to fall back seamlessly to `f64` ranking.
    pub fn rank(&self, metric: Metric, vector: &[f32], top_k: usize) -> Option<Vec<usize>> {
        if self.count == 0 || top_k == 0 {
            return Some(Vec::new());
        }
        self.with_normalized_query(metric, vector, |q| self.rank_prepared_indices(q, top_k))
    }

    /// Ranks centers using a pre-validated, metric-normalized `f32` query slice, skipping
    /// redundant validation and normalization.
    pub fn rank_prepared(&self, q: &[f32], top_k: usize) -> Option<Vec<usize>> {
        if self.count == 0 || top_k == 0 {
            return Some(Vec::new());
        }
        if q.len() != self.dimension {
            return None;
        }
        self.rank_prepared_indices(q, top_k)
    }

    /// Ranks centers against `vector`, returning up to `top_k` `(ordinal, squared_distance)`
    /// pairs sorted by ascending distance then ordinal.
    pub fn rank_with_distances(
        &self,
        metric: Metric,
        vector: &[f32],
        top_k: usize,
    ) -> Option<Vec<(usize, f32)>> {
        if self.count == 0 || top_k == 0 {
            return Some(Vec::new());
        }
        self.with_normalized_query(metric, vector, |q| self.rank_prepared_scored(q, top_k))
    }

    fn with_normalized_query<R>(
        &self,
        metric: Metric,
        vector: &[f32],
        f: impl FnOnce(&[f32]) -> Option<R>,
    ) -> Option<R> {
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
                return f(&q_buf[..self.dimension]);
            }
            let mut q_vec = Vec::with_capacity(self.dimension);
            for &x in vector {
                let v = (f64::from(x) / norm) as f32;
                if !v.is_finite() {
                    return None;
                }
                q_vec.push(v);
            }
            return f(&q_vec);
        }
        f(vector)
    }

    #[inline]
    fn visit_squared_distances<F>(&self, q: &[f32], mut on_score: F) -> Option<()>
    where
        F: FnMut(usize, f32),
    {
        let dim = self.dimension;
        let q_norm_sq = dot_f32_8(q, q);
        if !q_norm_sq.is_finite() {
            return None;
        }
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
                let dist = squared_dist_from_dot_f32(
                    slices[lane],
                    self.center_norm_sq[idx],
                    q,
                    q_norm_sq,
                    dot,
                )?;
                on_score(idx, dist);
            }
            i += 4;
        }
        while i < self.count {
            let center = &self.centers_flat[i * dim..(i + 1) * dim];
            let dot = dot_f32_8(center, q);
            let dist =
                squared_dist_from_dot_f32(center, self.center_norm_sq[i], q, q_norm_sq, dot)?;
            on_score(i, dist);
            i += 1;
        }
        Some(())
    }

    fn rank_prepared_indices(&self, q: &[f32], top_k: usize) -> Option<Vec<usize>> {
        let keep = top_k.min(self.count);
        if keep == 0 {
            return Some(Vec::new());
        }
        if keep <= STACK_RANK_CAP {
            let mut heap = [(0_usize, 0.0_f32); STACK_RANK_CAP];
            let mut len = 0_usize;
            self.visit_squared_distances(q, |idx, dist| {
                if len < keep {
                    heap[len] = (idx, dist);
                    len += 1;
                    if len == keep {
                        heapify_max_ranked(&mut heap[..keep]);
                    }
                } else if cmp_ranked_f32(&(idx, dist), &heap[0]) == std::cmp::Ordering::Less {
                    heap[0] = (idx, dist);
                    sift_down_max_ranked(&mut heap[..keep], 0);
                }
            })?;
            let top = &mut heap[..len];
            top.sort_by(cmp_ranked_f32);
            return Some(top.iter().map(|&(idx, _)| idx).collect());
        }
        self.rank_prepared_scored(q, keep)
            .map(|rows| rows.into_iter().map(|(idx, _)| idx).collect())
    }

    fn rank_prepared_scored(&self, q: &[f32], top_k: usize) -> Option<Vec<(usize, f32)>> {
        let keep = top_k.min(self.count);
        if keep == 0 {
            return Some(Vec::new());
        }
        let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(self.count);
        self.visit_squared_distances(q, |idx, dist| ranked.push((idx, dist)))?;
        if keep < ranked.len() {
            ranked.select_nth_unstable_by(keep - 1, cmp_ranked_f32);
            ranked.truncate(keep);
        }
        ranked.sort_by(cmp_ranked_f32);
        Some(ranked)
    }

    /// Computes squared Euclidean distances from `coords` to every stored center, returning `None`
    /// on dimension mismatch, non-finite inputs, or `f32` arithmetic overflow.
    pub fn squared_distances_for_coordinates(&self, coords: &[f64]) -> Option<Vec<f64>> {
        if coords.len() != self.dimension {
            return None;
        }
        if self.count == 0 {
            return Some(Vec::new());
        }
        self.with_f64_coords_as_f32(coords, |q| self.squared_distances_prepared(q))
    }

    /// Computes squared Euclidean distances from a pre-validated, metric-normalized `f32` query
    /// slice to the centers at `indices`, returning `None` on dimension mismatch, out-of-bounds
    /// index, or non-finite values.
    pub fn squared_distances_for_f32_subset(
        &self,
        q: &[f32],
        indices: &[usize],
    ) -> Option<Vec<f64>> {
        if q.len() != self.dimension {
            return None;
        }
        if indices.is_empty() {
            return dot_f32_8(q, q).is_finite().then(Vec::new);
        }
        self.squared_distances_prepared_subset(q, indices)
    }

    /// Computes squared Euclidean distances from `coords` to the centers at `indices`, returning
    /// `None` on dimension mismatch, out-of-bounds index, non-finite inputs, or `f32` overflow.
    pub fn squared_distances_for_coordinates_subset(
        &self,
        coords: &[f64],
        indices: &[usize],
    ) -> Option<Vec<f64>> {
        if coords.len() != self.dimension {
            return None;
        }
        self.with_f64_coords_as_f32(coords, |q| {
            if indices.is_empty() {
                return Some(Vec::new());
            }
            self.squared_distances_prepared_subset(q, indices)
        })
    }

    fn with_f64_coords_as_f32<R>(
        &self,
        coords: &[f64],
        f: impl FnOnce(&[f32]) -> Option<R>,
    ) -> Option<R> {
        if self.dimension <= 1024 {
            let mut q_buf = [0.0_f32; 1024];
            for (dst, &v) in q_buf[..self.dimension].iter_mut().zip(coords) {
                let narrowed = v as f32;
                if !v.is_finite() || !narrowed.is_finite() {
                    return None;
                }
                *dst = narrowed;
            }
            return f(&q_buf[..self.dimension]);
        }
        let mut q_vec = Vec::with_capacity(self.dimension);
        for &v in coords {
            let narrowed = v as f32;
            if !v.is_finite() || !narrowed.is_finite() {
                return None;
            }
            q_vec.push(narrowed);
        }
        f(&q_vec)
    }

    /// Computes squared Euclidean distances from a pre-validated, metric-normalized `f32` query
    /// slice to every stored center, returning `None` on dimension mismatch or non-finite values.
    pub fn squared_distances_for_f32(&self, q: &[f32]) -> Option<Vec<f64>> {
        if q.len() != self.dimension {
            return None;
        }
        if self.count == 0 {
            return Some(Vec::new());
        }
        self.squared_distances_prepared(q)
    }

    fn squared_distances_prepared(&self, q: &[f32]) -> Option<Vec<f64>> {
        let mut out = Vec::with_capacity(self.count);
        self.visit_squared_distances(q, |_, dist| out.push(f64::from(dist)))?;
        Some(out)
    }

    fn squared_distances_prepared_subset(&self, q: &[f32], indices: &[usize]) -> Option<Vec<f64>> {
        let dim = self.dimension;
        let q_norm_sq = dot_f32_8(q, q);
        if !q_norm_sq.is_finite() {
            return None;
        }
        let mut out = Vec::with_capacity(indices.len());
        let mut i = 0;
        while i + 4 <= indices.len() {
            let i0 = indices[i];
            let i1 = indices[i + 1];
            let i2 = indices[i + 2];
            let i3 = indices[i + 3];
            if i0 >= self.count || i1 >= self.count || i2 >= self.count || i3 >= self.count {
                return None;
            }
            let c0 = &self.centers_flat[i0 * dim..(i0 + 1) * dim];
            let c1 = &self.centers_flat[i1 * dim..(i1 + 1) * dim];
            let c2 = &self.centers_flat[i2 * dim..(i2 + 1) * dim];
            let c3 = &self.centers_flat[i3 * dim..(i3 + 1) * dim];
            let dots = dot_f32_4x8(c0, c1, c2, c3, q);
            let slices = [c0, c1, c2, c3];
            let ids = [i0, i1, i2, i3];
            for (lane, &dot) in dots.iter().enumerate() {
                let dist = squared_dist_from_dot_f32(
                    slices[lane],
                    self.center_norm_sq[ids[lane]],
                    q,
                    q_norm_sq,
                    dot,
                )?;
                out.push(f64::from(dist));
            }
            i += 4;
        }
        while i < indices.len() {
            let idx = indices[i];
            if idx >= self.count {
                return None;
            }
            let center = &self.centers_flat[idx * dim..(idx + 1) * dim];
            let dot = dot_f32_8(center, q);
            let dist =
                squared_dist_from_dot_f32(center, self.center_norm_sq[idx], q, q_norm_sq, dot)?;
            out.push(f64::from(dist));
            i += 1;
        }
        Some(out)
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

    #[test]
    fn flat_centers_f32_euclidean_cancellation_and_tails_match_f64() {
        for (dim, count) in [(9_usize, 7_usize), (768, 13), (1536, 15)] {
            let mut rows: Vec<Vec<f64>> = (0..count)
                .map(|c| {
                    (0..dim)
                        .map(|d| 100.0 + (((c * 13 + d * 5) % 29) as f64 - 14.0) * 0.05)
                        .collect()
                })
                .collect();
            // Make row 2 identical to query and row 5 very close to trigger `squared_distance_f32` fallback.
            let query: Vec<f32> = rows[2].iter().map(|&v| v as f32).collect();
            rows[5] = rows[2].clone();
            rows[5][0] += 1e-3;
            let flat = FlatCentersF32::from_f64_rows(&rows).unwrap();
            let got = flat
                .rank_with_distances(Metric::Euclidean, &query, 5)
                .unwrap();
            let q_coord = coordinates(Metric::Euclidean, &query);
            let mut ref_ranked: Vec<(usize, f64)> = rows
                .iter()
                .enumerate()
                .map(|(i, c)| (i, squared_distance(c, &q_coord)))
                .collect();
            ref_ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let got_ids: Vec<usize> = got.iter().map(|&(i, _)| i).collect();
            let exp_ids: Vec<usize> = ref_ranked.iter().take(5).map(|&(i, _)| i).collect();
            assert_eq!(got_ids, exp_ids, "dim={dim} count={count}");
            assert_eq!(got[0].0, 2);
            assert!(got[0].1 <= 1e-6);
            assert_eq!(got[1].0, 5);
        }
    }

    #[test]
    fn from_f64_slices_and_squared_distances_for_coordinates_match_f64_and_reject_overflow() {
        for (dim, count) in [(9_usize, 7_usize), (771, 13), (1536, 15)] {
            let mut rows: Vec<Vec<f64>> = (0..count)
                .map(|c| {
                    (0..dim)
                        .map(|d| 100.0 + (((c * 13 + d * 5) % 29) as f64 - 14.0) * 0.05)
                        .collect()
                })
                .collect();
            let coords = rows[2].clone();
            // Near-zero cancellation row close to `coords`.
            rows[5] = coords.clone();
            rows[5][0] += 1e-3;
            rows[5][dim - 1] -= 5e-4;

            let from_rows = FlatCentersF32::from_f64_rows(&rows).unwrap();
            let from_slices =
                FlatCentersF32::from_f64_slices(rows.iter().map(Vec::as_slice)).unwrap();
            assert_eq!(from_slices, from_rows);

            let got = from_slices
                .squared_distances_for_coordinates(&coords)
                .unwrap();
            assert_eq!(got.len(), count);
            for (idx, (row, dist)) in rows.iter().zip(&got).enumerate() {
                let expected = squared_distance(row, &coords);
                if idx == 2 || idx == 5 {
                    assert!(
                        (dist - expected).abs() < 1e-7,
                        "dim={dim} idx={idx} cancellation fallback missed: got={dist} expected={expected}"
                    );
                } else {
                    let denom = expected.abs().max(1e-6);
                    assert!(
                        (dist - expected).abs() / denom < 1e-4,
                        "dim={dim} idx={idx} got={dist} expected={expected}"
                    );
                }
            }

            // Length mismatch and non-finite coordinates return None.
            assert!(
                from_slices
                    .squared_distances_for_coordinates(&coords[..dim - 1])
                    .is_none()
            );
            let mut nan_coords = coords.clone();
            nan_coords[dim / 2] = f64::NAN;
            assert!(
                from_slices
                    .squared_distances_for_coordinates(&nan_coords)
                    .is_none()
            );
        }

        // Overflow cases return None for both construction and distance evaluation.
        let empty: Vec<&[f64]> = Vec::new();
        assert!(FlatCentersF32::from_f64_slices(empty.into_iter()).is_none());

        let too_large = [vec![1e20_f64; 9]];
        assert!(FlatCentersF32::from_f64_slices(too_large.iter().map(Vec::as_slice)).is_none());

        // Finite center_norm_sq (1e38) and finite q_norm_sq (1e38), but squared distance 4e38 > f32::MAX.
        let mut row = vec![0.0_f64; 9];
        row[0] = -1e19;
        let rows = [row];
        let flat = FlatCentersF32::from_f64_slices(rows.iter().map(Vec::as_slice)).unwrap();
        let mut q = vec![0.0_f64; 9];
        q[0] = 1e19;
        assert!(flat.squared_distances_for_coordinates(&q).is_none());
        assert!(
            flat.squared_distances_for_coordinates(&[1e20_f64; 9])
                .is_none()
        );
    }

    #[test]
    fn dot_f32_4x8_matches_dot_f32_8_and_f64_across_tile_and_tail_boundaries() {
        for dim in [
            1_usize, 7, 8, 9, 15, 16, 17, 255, 256, 257, 512, 513, 520, 768, 771, 1536,
        ] {
            let q: Vec<f32> = (0..dim)
                .map(|d| (((d * 13 + 5) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let rows: Vec<Vec<f32>> = (0..4)
                .map(|r| {
                    (0..dim)
                        .map(|d| (((r * 19 + d * 7 + 3) % 37) as f32 - 18.0) * 0.05)
                        .collect()
                })
                .collect();
            let got = dot_f32_4x8(&rows[0], &rows[1], &rows[2], &rows[3], &q);
            for (r, row) in rows.iter().enumerate() {
                let single = dot_f32_8(row, &q);
                let expected: f64 = row
                    .iter()
                    .zip(&q)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let tol = expected.abs().max(1.0) * 1e-5;
                assert!(
                    (f64::from(got[r]) - expected).abs() <= tol,
                    "dim={dim} row={r}: got={} expected={expected}",
                    got[r]
                );
                assert!(
                    (got[r] - single).abs() <= single.abs().max(1.0) * 1e-6,
                    "dim={dim} row={r}: got={} single={single}",
                    got[r]
                );
            }
        }
    }

    #[test]
    fn flat_centers_f32_rank_selection_handles_boundaries_ties_and_large_top_k() {
        // Construct centers whose distances against `query = [0.0; 9]` have deliberate
        // ties and an element at `keep - 1` vs `keep` to exercise `select_nth_unstable_by(keep - 1)`
        // and the stack-heap (`<= 64`) vs full-buffer (`> 64`) paths.
        let dim = 9;
        let query = vec![0.0_f32; dim];

        // 1) Small dataset with ties and distinct orderings across 4-center SIMD + remainder.
        // Center squared distances from 0:
        // idx 0: 9.0, idx 1: 4.0, idx 2: 4.0 (tie with 1), idx 3: 1.0,
        // idx 4: 4.0 (tie with 1, 2), idx 5: 0.0, idx 6: 16.0
        let norms = [3.0_f64, 2.0, 2.0, 1.0, 2.0, 0.0, 4.0];
        let small_rows: Vec<Vec<f64>> = norms
            .iter()
            .map(|&v| {
                let mut row = vec![0.0_f64; dim];
                row[0] = v;
                row
            })
            .collect();
        let small = FlatCentersF32::from_f64_rows(&small_rows).unwrap();
        let full_expected = [
            (5_usize, 0.0_f32),
            (3, 1.0),
            (1, 4.0),
            (2, 4.0),
            (4, 4.0),
            (0, 9.0),
            (6, 16.0),
        ];
        // Table-driven boundary cases: keep=0, keep=1, ties straddling keep, keep=len-1, keep=len, >len.
        let cases = [
            ("keep_0", 0_usize),
            ("keep_1", 1),
            ("keep_2_before_tie", 2),
            ("keep_3_tie_edge_first", 3),
            ("keep_4_tie_edge_middle", 4),
            ("keep_5_after_tie", 5),
            ("keep_len_minus_1", small.count() - 1),
            ("keep_len", small.count()),
            ("keep_above_len", small.count() + 4),
        ];
        for (name, top_k) in cases {
            let keep = top_k.min(small.count());
            let exp_scored: Vec<(usize, f32)> = full_expected[..keep].to_vec();
            let exp_indices: Vec<usize> = exp_scored.iter().map(|&(i, _)| i).collect();

            assert_eq!(
                small.rank_prepared_scored(&query, top_k).unwrap(),
                exp_scored,
                "case={name} rank_prepared_scored"
            );
            assert_eq!(
                small
                    .rank_with_distances(Metric::Euclidean, &query, top_k)
                    .unwrap(),
                exp_scored,
                "case={name} rank_with_distances"
            );
            assert_eq!(
                small.rank(Metric::Euclidean, &query, top_k).unwrap(),
                exp_indices,
                "case={name} rank"
            );
            assert_eq!(
                small.rank_prepared(&query, top_k).unwrap(),
                exp_indices,
                "case={name} rank_prepared"
            );
        }

        // 2) Large dataset crossing STACK_RANK_CAP (64) to exercise both stack-heap and
        // `select_nth_unstable_by(keep - 1)` on larger `top_k`.
        let large_count = 83_usize;
        let large_rows: Vec<Vec<f64>> = (0..large_count)
            .map(|c| {
                let mut row = vec![0.0_f64; dim];
                // Non-monotonic distances with deliberate ties every 7 rows.
                row[0] = ((c * 13) % 19) as f64;
                row[1] = 0.5;
                row
            })
            .collect();
        let large = FlatCentersF32::from_f64_rows(&large_rows).unwrap();
        let all_dists = large.squared_distances_for_f32(&query).unwrap();
        let mut ref_all: Vec<(usize, f32)> = all_dists
            .iter()
            .enumerate()
            .map(|(i, &d)| (i, d as f32))
            .collect();
        ref_all.sort_by(cmp_ranked_f32);

        for (name, top_k) in [
            ("large_0", 0_usize),
            ("large_1", 1),
            ("large_64_stack_cap", STACK_RANK_CAP),
            ("large_65_heap_spill", STACK_RANK_CAP + 1),
            ("large_len_minus_1", large_count - 1),
            ("large_len", large_count),
        ] {
            let keep = top_k.min(large_count);
            let exp_scored = ref_all[..keep].to_vec();
            let exp_indices: Vec<usize> = exp_scored.iter().map(|&(i, _)| i).collect();
            assert_eq!(
                large
                    .rank_with_distances(Metric::Euclidean, &query, top_k)
                    .unwrap(),
                exp_scored,
                "case={name} rank_with_distances"
            );
            assert_eq!(
                large.rank(Metric::Euclidean, &query, top_k).unwrap(),
                exp_indices,
                "case={name} rank"
            );
            assert_eq!(
                large.rank_prepared(&query, top_k).unwrap(),
                exp_indices,
                "case={name} rank_prepared"
            );
        }

        // Verify overflow/non-finite rejection still returns None across all centers even when keep=1.
        let mut bad_q = vec![0.0_f32; dim];
        bad_q[0] = f32::NAN;
        assert!(small.rank_prepared(&bad_q, 1).is_none());
        assert!(small.rank(Metric::Euclidean, &bad_q, 1).is_none());
        assert!(
            small
                .rank_with_distances(Metric::Euclidean, &bad_q, 1)
                .is_none()
        );
    }

    #[test]
    fn flat_centers_subset_distances_match_full_scan() {
        let dim = 24;
        let rows: Vec<Vec<f64>> = (0..13)
            .map(|c| {
                let mut row = vec![0.0_f64; dim];
                row[0] = (c as f64) * 0.7 - 2.0;
                row[5] = ((c * 3) % 7) as f64;
                row[19] = 0.25 * (c as f64);
                row
            })
            .collect();
        let flat = FlatCentersF32::from_f64_rows(&rows).unwrap();
        let q_f32: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let q_f64: Vec<f64> = q_f32.iter().map(|&v| f64::from(v)).collect();
        let full = flat.squared_distances_for_f32(&q_f32).unwrap();

        for (name, indices, expect_some) in [
            ("empty", vec![], true),
            ("single", vec![7], true),
            ("four_lane_exact", vec![11, 2, 9, 4], true),
            ("five_with_tail", vec![12, 0, 5, 3, 8], true),
            ("oob_index", vec![1, 13, 2], false),
        ] {
            let f32_res = flat.squared_distances_for_f32_subset(&q_f32, &indices);
            let f64_res = flat.squared_distances_for_coordinates_subset(&q_f64, &indices);
            assert_eq!(f32_res.is_some(), expect_some, "case={name} f32");
            assert_eq!(f64_res.is_some(), expect_some, "case={name} f64");
            if expect_some {
                let expected: Vec<f64> = indices.iter().map(|&i| full[i]).collect();
                assert_eq!(f32_res.unwrap(), expected, "case={name} f32 values");
                assert_eq!(f64_res.unwrap(), expected, "case={name} f64 values");
            }
        }
        let mut bad_q = q_f32.clone();
        bad_q[2] = f32::NAN;
        assert!(
            flat.squared_distances_for_f32_subset(&bad_q, &[0])
                .is_none()
        );
        assert!(
            flat.squared_distances_for_f32_subset(&q_f32[..dim - 1], &[0])
                .is_none()
        );
    }

    #[test]
    fn flat_centers_f32_f64_fallback_matches_rank_centers_across_overflow_and_ties() {
        let rows = vec![
            vec![0.0_f64; 16],
            {
                let mut r = vec![0.0_f64; 16];
                for x in &mut r[9..16] {
                    *x = (2.0_f64).powi(38);
                }
                r
            },
            vec![(2.0_f64).powi(30); 16],
        ];
        let flat = FlatCentersF32::from_f64_rows(&rows).unwrap();
        let mut query = vec![0.0_f32; 16];
        query[0] = (2.0_f32).powi(65);
        assert!(flat.rank(Metric::Euclidean, &query, 3).is_none());
        let expected = crate::rank_centers(Metric::Euclidean, &rows, &query, 3);
        let actual = flat.rank_f64_fallback(Metric::Euclidean, &query, 3);
        assert_eq!(actual, expected);
    }
}
