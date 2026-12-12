//! Compact postings for Euclidean and Cosine ANN. The checkpoint manifest binds each page
//! to its centroid, and the canonical page supplies the full-precision record.
use crate::{Error, Result, candidate_bundles, corrupt, rabitq};
use bytes::{Buf, Bytes};
use s3v_filter::{MAX_ID_BYTES, validate_key};
use s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES;
use s3v_proto::{IndexSchema, MAX_BATCH_BYTES, Metric, VersionedDocument};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::collections::BTreeMap;

const MAGIC: &[u8] = b"S3VC\x01";
const HEADER_BYTES: usize = MAGIC.len() + 1 + 2 + 4;
const IDENTITY_BYTES: usize = 4 + 8 + 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    Int8,
    OneBit,
    #[serde(rename = "rabitq")]
    RaBitQ,
}

impl Encoding {
    pub fn supported(self, schema: &IndexSchema) -> bool {
        matches!(schema.metric, Metric::Euclidean | Metric::Cosine)
            && self.supports_dimension(schema.dimension)
    }

    fn supports_dimension(self, dimension: usize) -> bool {
        let _ = self;
        (1..=s3v_format::MAX_DIMENSION).contains(&dimension)
    }

    fn tag(self) -> u8 {
        match self {
            Self::Int8 => 1,
            Self::OneBit => 2,
            Self::RaBitQ => 3,
        }
    }

    fn scales_bytes(self, dimension: usize) -> usize {
        match self {
            Self::Int8 => dimension * size_of::<f64>(),
            Self::OneBit | Self::RaBitQ => 0,
        }
    }

    fn code_bytes(self, dimension: usize) -> usize {
        match self {
            Self::Int8 => dimension,
            Self::OneBit => 2 * size_of::<f64>() + dimension.div_ceil(8),
            Self::RaBitQ => rabitq::CODE_HEADER_BYTES + dimension.next_power_of_two().div_ceil(8),
        }
    }

    pub fn max_page_rows(self, dimension: usize) -> usize {
        self.rows_for_page_bytes(dimension, MAX_BATCH_BYTES)
    }

    pub fn max_bundled_page_rows(self, dimension: usize) -> usize {
        self.rows_for_page_bytes(dimension, MAX_BATCH_BYTES - candidate_bundles::OVERHEAD)
    }

    fn rows_for_page_bytes(self, dimension: usize, page_bytes: usize) -> usize {
        if !self.supports_dimension(dimension) {
            return 0;
        }
        (page_bytes - HEADER_BYTES - self.scales_bytes(dimension))
            / (IDENTITY_BYTES + MAX_ID_BYTES + self.code_bytes(dimension))
    }
}

pub fn encode<'a>(
    encoding: Encoding,
    center: &[f64],
    dimension: usize,
    rows: impl IntoIterator<Item = (u32, &'a VersionedDocument)>,
) -> Result<Bytes> {
    encode_with_metric(encoding, Metric::Euclidean, center, dimension, rows)
}

pub fn encode_with_metric<'a>(
    encoding: Encoding,
    metric: Metric,
    center: &[f64],
    dimension: usize,
    rows: impl IntoIterator<Item = (u32, &'a VersionedDocument)>,
) -> Result<Bytes> {
    if !encoding.supported(&IndexSchema {
        version: 1,
        dimension,
        metric,
    }) {
        return Err(Error::Invalid(
            "unsupported compact candidate encoding or dimension".into(),
        ));
    }
    validate_center(center, dimension)?;
    let limit = encoding.max_page_rows(dimension);
    if limit == 0 {
        return Err(Error::Invalid(
            "unsupported compact candidate dimension".into(),
        ));
    }
    let rows: Vec<_> = rows.into_iter().take(limit + 1).collect();
    if rows.len() > limit {
        return Err(Error::Capacity("compact candidate page row limit".into()));
    }
    if rows.is_empty() {
        return Err(Error::Invalid("empty compact candidate page".into()));
    }
    let mut norms = if metric == Metric::Cosine {
        Vec::with_capacity(rows.len())
    } else {
        Vec::new()
    };
    for &(page, row) in &rows {
        validate_key(&row.document.key).map_err(|error| Error::Invalid(error.as_str().into()))?;
        if page as usize >= MAX_TREE_PACKED_RECORD_PAGES
            || row.sequence == 0
            || row.document.vector.len() != dimension
            || row.document.vector.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("invalid compact candidate record".into()));
        }
        if metric == Metric::Cosine {
            let norm = l2_norm(&row.document.vector);
            if !norm.is_finite() || norm <= 0.0 {
                return Err(Error::Invalid("invalid compact candidate record".into()));
            }
            norms.push(norm);
        }
    }

    let mut payload = Vec::new();
    payload.extend_from_slice(MAGIC);
    payload.push(encoding.tag());
    payload.extend_from_slice(&(dimension as u16).to_le_bytes());
    payload.extend_from_slice(&(rows.len() as u32).to_le_bytes());

    // Scale residuals independently in each coordinate. A zero scale represents
    // a coordinate that is exactly equal to the center throughout this page.
    let mut scales = Vec::new();
    if encoding == Encoding::Int8 {
        scales.resize(dimension, 0.0_f64);
        for (idx, &(_, row)) in rows.iter().enumerate() {
            let norm = norms.get(idx).copied();
            for (scale, residual) in
                scales
                    .iter_mut()
                    .zip(residual_with_norm(&row.document.vector, center, norm))
            {
                *scale = scale.max(residual.abs());
            }
        }
        for scale in &mut scales {
            *scale /= 127.0;
            payload.extend_from_slice(&scale.to_le_bytes());
        }
    }

    for (idx, (page, row)) in rows.into_iter().enumerate() {
        let key = row.document.key.as_bytes();
        payload.extend_from_slice(&page.to_le_bytes());
        payload.extend_from_slice(&row.sequence.to_le_bytes());
        payload.extend_from_slice(&(key.len() as u16).to_le_bytes());
        payload.extend_from_slice(key);
        let norm = norms.get(idx).copied();
        let residual = residual_with_norm(&row.document.vector, center, norm);
        match encoding {
            Encoding::Int8 => {
                for (value, &scale) in residual.zip(&scales) {
                    let code = if scale == 0.0 {
                        0
                    } else {
                        (value / scale).round().clamp(-127.0, 127.0) as i8
                    };
                    payload.push(code as u8);
                }
            }
            Encoding::OneBit => {
                let mut rotated: Vec<_> = residual.collect();
                rotate_blocks(&mut rotated);
                let norm_squared: f64 = rotated.iter().map(|v| v * v).sum();
                let l1: f64 = rotated.iter().map(|v| v.abs()).sum();
                let correction = if l1 == 0.0 { 0.0 } else { norm_squared / l1 };
                payload.extend_from_slice(&norm_squared.to_le_bytes());
                payload.extend_from_slice(&correction.to_le_bytes());
                for values in rotated.chunks(8) {
                    let bits = values
                        .iter()
                        .enumerate()
                        .fold(0_u8, |bits, (i, &v)| bits | (u8::from(v >= 0.0) << i));
                    payload.push(bits);
                }
            }
            Encoding::RaBitQ => {
                let relative_row: Vec<_> = residual.collect();
                let quantized = rabitq::quantize_residual(dimension, &relative_row)?;
                payload.extend_from_slice(&quantized.norm.to_le_bytes());
                payload.extend_from_slice(&quantized.inner_corr.to_le_bytes());
                payload.extend_from_slice(&quantized.code_bytes);
            }
        }
    }
    Ok(Bytes::from(payload))
}

fn l2_norm(vector: &[f32]) -> f64 {
    vector
        .iter()
        .map(|&v| {
            let d = f64::from(v);
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn validate_center(center: &[f64], dimension: usize) -> Result<()> {
    if center.len() != dimension
        || center
            .iter()
            .any(|v| !v.is_finite() || v.abs() > f64::from(f32::MAX))
    {
        return Err(corrupt("invalid compact candidate center"));
    }
    Ok(())
}

fn to_f32_slice(values: &[f64]) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(values.len());
    for &value in values {
        let narrow = value as f32;
        if !narrow.is_finite() {
            return None;
        }
        out.push(narrow);
    }
    Some(out)
}

#[inline]
fn dot_int8_f32(code: &[u8], scaled_query: &[f32]) -> f32 {
    let n = code.len().min(scaled_query.len());
    let (code, sq) = (&code[..n], &scaled_query[..n]);
    let (mut a0, mut a1, mut a2, mut a3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let (mut b0, mut b1, mut b2, mut b3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let mut c_chunks = code.chunks_exact(16);
    let mut q_chunks = sq.chunks_exact(16);
    for (cc, qc) in c_chunks.by_ref().zip(q_chunks.by_ref()) {
        a0 = f32::from(cc[0] as i8).mul_add(qc[0], a0);
        a1 = f32::from(cc[1] as i8).mul_add(qc[1], a1);
        a2 = f32::from(cc[2] as i8).mul_add(qc[2], a2);
        a3 = f32::from(cc[3] as i8).mul_add(qc[3], a3);
        b0 = f32::from(cc[4] as i8).mul_add(qc[4], b0);
        b1 = f32::from(cc[5] as i8).mul_add(qc[5], b1);
        b2 = f32::from(cc[6] as i8).mul_add(qc[6], b2);
        b3 = f32::from(cc[7] as i8).mul_add(qc[7], b3);
        a0 = f32::from(cc[8] as i8).mul_add(qc[8], a0);
        a1 = f32::from(cc[9] as i8).mul_add(qc[9], a1);
        a2 = f32::from(cc[10] as i8).mul_add(qc[10], a2);
        a3 = f32::from(cc[11] as i8).mul_add(qc[11], a3);
        b0 = f32::from(cc[12] as i8).mul_add(qc[12], b0);
        b1 = f32::from(cc[13] as i8).mul_add(qc[13], b1);
        b2 = f32::from(cc[14] as i8).mul_add(qc[14], b2);
        b3 = f32::from(cc[15] as i8).mul_add(qc[15], b3);
    }
    let mut rem = 0.0_f32;
    for (&c, &q) in c_chunks.remainder().iter().zip(q_chunks.remainder()) {
        rem = f32::from(c as i8).mul_add(q, rem);
    }
    ((a0 + a1) + (a2 + a3)) + ((b0 + b1) + (b2 + b3)) + rem
}

fn score_int8_f64_row(code: &[u8], scales: &[f64], relative: &[f64]) -> f64 {
    let n = code.len().min(scales.len()).min(relative.len());
    let (code, scales, relative) = (&code[..n], &scales[..n], &relative[..n]);
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut c_chunks = code.chunks_exact(8);
    let mut s_chunks = scales.chunks_exact(8);
    let mut r_chunks = relative.chunks_exact(8);
    for ((cc, sc), rc) in c_chunks
        .by_ref()
        .zip(s_chunks.by_ref())
        .zip(r_chunks.by_ref())
    {
        let d0 = f64::from(cc[0] as i8) * sc[0] - rc[0];
        let d1 = f64::from(cc[1] as i8) * sc[1] - rc[1];
        let d2 = f64::from(cc[2] as i8) * sc[2] - rc[2];
        let d3 = f64::from(cc[3] as i8) * sc[3] - rc[3];
        let d4 = f64::from(cc[4] as i8) * sc[4] - rc[4];
        let d5 = f64::from(cc[5] as i8) * sc[5] - rc[5];
        let d6 = f64::from(cc[6] as i8) * sc[6] - rc[6];
        let d7 = f64::from(cc[7] as i8) * sc[7] - rc[7];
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
    for ((&c, &s), &r) in c_chunks
        .remainder()
        .iter()
        .zip(s_chunks.remainder())
        .zip(r_chunks.remainder())
    {
        let d = f64::from(c as i8) * s - r;
        rem += d * d;
    }
    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + rem
}

fn residual_with_norm<'a>(
    vector: &'a [f32],
    center: &'a [f64],
    norm: Option<f64>,
) -> impl Iterator<Item = f64> + 'a {
    vector.iter().zip(center).map(move |(&v, &c)| {
        let val = match norm {
            Some(norm) => f64::from(v) / norm,
            None => f64::from(v),
        };
        val - c
    })
}

// Decompose arbitrary dimensions into largest power-of-two orthonormal blocks
// so block-diagonal Walsh-Hadamard rotation preserves L2 norms and inner
// products for every dimension 1..=MAX_DIMENSION (and matches `rotate`
// identically whenever `values.len()` is a power of two).
fn rotate_blocks(values: &mut [f64]) {
    let mut offset = 0;
    while offset < values.len() {
        let remaining = values.len() - offset;
        let block_len = 1usize << (usize::BITS - 1 - remaining.leading_zeros());
        rotate(&mut values[offset..offset + block_len]);
        offset += block_len;
    }
}

// Two sign-scrambled, normalized Walsh-Hadamard transforms give a
// deterministic orthogonal rotation in O(d log d). The format version fixes
// the signs and transform order. This is a structured rotation rather than
// the uniformly random rotation assumed by the RaBitQ error bound.
fn rotate(values: &mut [f64]) {
    for mut signs in [0xa0761d6478bd642f_u64, 0xe7037ed1a0b428db] {
        for value in &mut *values {
            signs ^= signs << 13;
            signs ^= signs >> 7;
            signs ^= signs << 17;
            if signs & 1 != 0 {
                *value = -*value;
            }
        }
        let mut span = 1;
        while span < values.len() {
            for chunk in values.chunks_exact_mut(2 * span) {
                let (left, right) = chunk.split_at_mut(span);
                for (a, b) in left.iter_mut().zip(right) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            span *= 2;
        }
    }
    // Each Hadamard scales the norm by sqrt(d).
    let dimension = values.len() as f64;
    for value in values {
        *value /= dimension;
    }
}

struct Row<'a> {
    page: u32,
    sequence: u64,
    key: &'a str,
    code: &'a [u8],
    row_norm_sq: f32,
}

pub struct Page<'a> {
    encoding: Encoding,
    dimension: usize,
    scales: Vec<f64>,
    scales_f32: Option<Vec<f32>>,
    rows: Vec<Row<'a>>,
}

pub fn decode(payload: &[u8], encoding: Encoding, dimension: usize) -> Result<Page<'_>> {
    if payload.len() < HEADER_BYTES
        || payload.len() > MAX_BATCH_BYTES
        || !payload.starts_with(MAGIC)
        || !encoding.supports_dimension(dimension)
    {
        return Err(corrupt("invalid compact candidate page format"));
    }
    let mut rest = &payload[MAGIC.len()..];
    let tag = rest.get_u8();
    let stored_dimension = rest.get_u16_le() as usize;
    let count = rest.get_u32_le() as usize;
    let scale_bytes = encoding.scales_bytes(dimension);
    let code_bytes = encoding.code_bytes(dimension);
    if tag != encoding.tag()
        || stored_dimension != dimension
        || !(1..=encoding.max_page_rows(dimension)).contains(&count)
        || rest.len() < scale_bytes + count * (IDENTITY_BYTES + 1 + code_bytes)
    {
        return Err(corrupt("invalid compact candidate page header"));
    }
    let scale_count = scale_bytes / size_of::<f64>();
    let mut scales = Vec::with_capacity(scale_count);
    for _ in 0..scale_count {
        let scale = rest.get_f64_le();
        if !scale.is_finite() || scale < 0.0 || scale > 2.0 * f64::from(f32::MAX) {
            return Err(corrupt("invalid compact candidate scale"));
        }
        scales.push(scale);
    }
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        if rest.len() < IDENTITY_BYTES {
            return Err(corrupt("truncated compact candidate identity"));
        }
        let page = rest.get_u32_le();
        let sequence = rest.get_u64_le();
        let key_bytes = rest.get_u16_le() as usize;
        if page as usize >= MAX_TREE_PACKED_RECORD_PAGES
            || sequence == 0
            || !(1..=MAX_ID_BYTES).contains(&key_bytes)
            || rest.len() < key_bytes + code_bytes
        {
            return Err(corrupt("invalid compact candidate row"));
        }
        let (key, rest_of_row) = rest.split_at(key_bytes);
        let key = std::str::from_utf8(key).map_err(|_| corrupt("invalid compact candidate key"))?;
        validate_key(key).map_err(|_| corrupt("invalid compact candidate key"))?;
        let (code, remaining) = rest_of_row.split_at(code_bytes);
        if encoding == Encoding::OneBit {
            let mut numbers = code;
            let norm_squared = numbers.get_f64_le();
            let correction = numbers.get_f64_le();
            let maximum_residual = 2.0 * f64::from(f32::MAX);
            if !norm_squared.is_finite()
                || !(0.0..=maximum_residual.powi(2) * dimension as f64 * 1.000_001)
                    .contains(&norm_squared)
                || !correction.is_finite()
                || !(0.0..=maximum_residual * (dimension as f64).sqrt() * 1.000_001)
                    .contains(&correction)
                || (norm_squared == 0.0) != (correction == 0.0)
                || (!dimension.is_multiple_of(8) && numbers[dimension / 8] >> (dimension % 8) != 0)
            {
                return Err(corrupt("invalid compact candidate residual"));
            }
        } else if encoding == Encoding::RaBitQ {
            let mut numbers = code;
            let norm = numbers.get_f32_le();
            let inner_corr = numbers.get_f32_le();
            rabitq::validate_code(dimension, norm, inner_corr, numbers)
                .map_err(|_| corrupt("invalid compact candidate residual"))?;
        }
        rows.push(Row {
            page,
            sequence,
            key,
            code,
            row_norm_sq: if encoding == Encoding::Int8 {
                let norm_sq: f64 = code
                    .iter()
                    .zip(&scales)
                    .map(|(&c, &s)| {
                        let v = f64::from(c as i8) * s;
                        v * v
                    })
                    .sum();
                let narrow = norm_sq as f32;
                if norm_sq.is_finite() && narrow.is_finite() {
                    narrow
                } else {
                    f32::NAN
                }
            } else {
                0.0
            },
        });
        rest = remaining;
    }
    if !rest.is_empty() {
        return Err(corrupt("trailing compact candidate bytes"));
    }
    let scales_f32 = if encoding == Encoding::Int8 {
        to_f32_slice(&scales)
    } else {
        None
    };
    Ok(Page {
        encoding,
        dimension,
        scales,
        scales_f32,
        rows,
    })
}

impl Page<'_> {
    /// Per-row encoded vector operands consumed by scoring, including one-bit row coefficients.
    pub fn scored_code_bytes(&self) -> usize {
        self.rows.len() * self.encoding.code_bytes(self.dimension)
    }

    pub fn rows(&self) -> impl Iterator<Item = (u32, u64, &str)> {
        self.rows
            .iter()
            .map(|row| (row.page, row.sequence, row.key))
    }

    pub fn score(
        &self,
        center: &[f64],
        query: &[f32],
        visit: impl FnMut(u32, u64, &str, f64),
    ) -> Result<()> {
        self.score_with_metric(center, Metric::Euclidean, query, visit)
    }

    pub fn score_with_metric(
        &self,
        center: &[f64],
        metric: Metric,
        query: &[f32],
        mut visit: impl FnMut(u32, u64, &str, f64),
    ) -> Result<()> {
        if !self.encoding.supported(&IndexSchema {
            version: 1,
            dimension: self.dimension,
            metric,
        }) {
            return Err(Error::Invalid(
                "unsupported compact candidate metric".into(),
            ));
        }
        validate_center(center, self.dimension)?;
        if query.len() != self.dimension || query.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid(
                "invalid compact candidate query vector".into(),
            ));
        }
        let query_norm = if metric == Metric::Cosine {
            let norm = l2_norm(query);
            if !norm.is_finite() || norm <= 0.0 {
                return Err(Error::Invalid(
                    "invalid compact candidate query vector".into(),
                ));
            }
            Some(norm)
        } else {
            None
        };
        let mut relative: Vec<_> = residual_with_norm(query, center, query_norm).collect();
        match self.encoding {
            Encoding::Int8 => {
                let fast_inputs = self
                    .scales_f32
                    .as_deref()
                    .zip(to_f32_slice(&relative))
                    .and_then(|(scales_f32, rel_f32)| {
                        let mut scaled_query = Vec::with_capacity(scales_f32.len());
                        let mut query_rel_norm_sq = 0.0_f32;
                        for (&s, &r) in scales_f32.iter().zip(&rel_f32) {
                            let sq = s * r;
                            if !sq.is_finite() {
                                return None;
                            }
                            scaled_query.push(sq);
                            query_rel_norm_sq = r.mul_add(r, query_rel_norm_sq);
                        }
                        query_rel_norm_sq
                            .is_finite()
                            .then_some((scaled_query, query_rel_norm_sq))
                    });
                match fast_inputs {
                    Some((scaled_query, query_rel_norm_sq)) => {
                        for row in &self.rows {
                            let sum_norm_sq = row.row_norm_sq + query_rel_norm_sq;
                            let dot = dot_int8_f32(row.code, &scaled_query);
                            let approx = sum_norm_sq - 2.0_f32 * dot;
                            let distance = if approx.is_finite()
                                && sum_norm_sq.is_finite()
                                && approx >= sum_norm_sq * 1e-3
                            {
                                f64::from(approx)
                            } else {
                                score_int8_f64_row(row.code, &self.scales, &relative)
                            };
                            visit(row.page, row.sequence, row.key, distance);
                        }
                    }
                    None => {
                        for row in &self.rows {
                            let distance = score_int8_f64_row(row.code, &self.scales, &relative);
                            visit(row.page, row.sequence, row.key, distance);
                        }
                    }
                }
            }
            Encoding::OneBit => {
                rotate_blocks(&mut relative);
                let query_norm: f64 = relative.iter().map(|v| v * v).sum();
                let nibble_tables = build_one_bit_nibble_tables(&relative);
                for row in &self.rows {
                    let mut code = row.code;
                    let norm_squared = code.get_f64_le();
                    let correction = code.get_f64_le();
                    let mut s0 = 0.0_f64;
                    let mut s1 = 0.0_f64;
                    let mut s2 = 0.0_f64;
                    let mut s3 = 0.0_f64;
                    let mut code_chunks = code.chunks_exact(4);
                    let mut table_chunks = nibble_tables.chunks_exact(4);
                    for (c, t) in (&mut code_chunks).zip(&mut table_chunks) {
                        s0 += t[0].0[usize::from(c[0] & 0x0f)] + t[0].1[usize::from(c[0] >> 4)];
                        s1 += t[1].0[usize::from(c[1] & 0x0f)] + t[1].1[usize::from(c[1] >> 4)];
                        s2 += t[2].0[usize::from(c[2] & 0x0f)] + t[2].1[usize::from(c[2] >> 4)];
                        s3 += t[3].0[usize::from(c[3] & 0x0f)] + t[3].1[usize::from(c[3] >> 4)];
                    }
                    let mut dot = (s0 + s1) + (s2 + s3);
                    for (&bits, (lo, hi)) in
                        code_chunks.remainder().iter().zip(table_chunks.remainder())
                    {
                        dot += lo[usize::from(bits & 0x0f)] + hi[usize::from(bits >> 4)];
                    }
                    let distance = norm_squared + query_norm - 2.0 * correction * dot;
                    if !distance.is_finite() {
                        return Err(corrupt("invalid compact candidate score"));
                    }
                    // Cancellation of finite terms can produce a tiny negative
                    // approximation for a source equal to the query.
                    visit(row.page, row.sequence, row.key, distance.max(0.0));
                }
            }
            Encoding::RaBitQ => {
                let q_rot = rabitq::rotate(self.dimension, &relative)?;
                let q_norm_sq: f64 = relative.iter().map(|v| v * v).sum();
                let nibble_tables = rabitq::NibbleTables::from_rotated(&q_rot)?;
                for row in &self.rows {
                    let mut code = row.code;
                    let norm = code.get_f32_le();
                    let inner_corr = code.get_f32_le();
                    let distance = nibble_tables
                        .estimate_squared_distance(q_norm_sq, code, norm, inner_corr)?;
                    if !distance.is_finite() {
                        return Err(corrupt("invalid compact candidate score"));
                    }
                    visit(row.page, row.sequence, row.key, distance);
                }
            }
        }
        Ok(())
    }
}

fn build_one_bit_nibble_tables(values: &[f64]) -> Vec<([f64; 16], [f64; 16])> {
    values
        .chunks(8)
        .map(|byte_values| {
            let split = 4.min(byte_values.len());
            let (lo, hi) = byte_values.split_at(split);
            (sign_nibble_table(lo), sign_nibble_table(hi))
        })
        .collect()
}

fn sign_nibble_table(values: &[f64]) -> [f64; 16] {
    let mut table = [0.0; 16];
    table[0] = -values.iter().sum::<f64>();
    for (i, value) in values.iter().enumerate() {
        let step = 1 << i;
        for bits in 0..step {
            table[bits + step] = table[bits] + 2.0 * value;
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_proto::Document;

    fn record(key: &str, vector: Vec<f32>) -> VersionedDocument {
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: key.into(),
                vector,
                metadata: BTreeMap::new(),
                text: None,
            },
        }
    }

    #[test]
    fn codecs_preserve_row_identity_and_score_zero_residual_exactly() {
        for encoding in [Encoding::Int8, Encoding::OneBit, Encoding::RaBitQ] {
            let center = [2.0; 128];
            let base = record("at-center", vec![2.0; 128]);
            let mut neighbor = record("neighbor", vec![4.0; 128]);
            neighbor.sequence = 2;
            let payload = encode(encoding, &center, 128, [(3, &base), (7, &neighbor)]).unwrap();
            let page = decode(&payload, encoding, 128).unwrap();
            assert_eq!(
                page.rows().collect::<Vec<_>>(),
                [(3, 1, "at-center"), (7, 2, "neighbor")]
            );
            let tol = if encoding == Encoding::RaBitQ {
                1e-3
            } else {
                1e-10
            };
            let mut scores = Vec::new();
            page.score(&center, &[2.0; 128], |_, _, _, score| scores.push(score))
                .unwrap();
            assert_eq!(scores[0], 0.0);
            assert!(
                (scores[1] - 512.0).abs() < tol,
                "{encoding:?}: {:?}",
                scores
            );
            scores.clear();
            page.score(&center, &[4.0; 128], |_, _, _, score| scores.push(score))
                .unwrap();
            assert_eq!(scores[0], 512.0);
            assert!(scores[1].abs() < tol, "{encoding:?}: {:?}", scores);
        }
    }

    #[test]
    fn codecs_reject_every_single_row_truncation_and_trailing_byte() {
        for encoding in [Encoding::Int8, Encoding::OneBit, Encoding::RaBitQ] {
            let item = record("valid", vec![1.0; 8]);
            let payload = encode(encoding, &[0.0; 8], 8, [(5, &item)]).unwrap();
            for end in 0..payload.len() {
                assert!(
                    matches!(decode(&payload[..end], encoding, 8), Err(Error::Corrupt(_))),
                    "{encoding:?} accepted truncation at {end}"
                );
            }
            let mut trailing = payload.to_vec();
            trailing.push(0);
            assert!(matches!(
                decode(&trailing, encoding, 8),
                Err(Error::Corrupt(_))
            ));
            assert!(matches!(
                decode(&payload, encoding, 4),
                Err(Error::Corrupt(_))
            ));
            let mut corrupt_key = payload.to_vec();
            corrupt_key[HEADER_BYTES + encoding.scales_bytes(8) + IDENTITY_BYTES] = b'/';
            assert!(matches!(
                decode(&corrupt_key, encoding, 8),
                Err(Error::Corrupt(_))
            ));
        }
    }

    #[test]
    fn one_bit_keeps_large_finite_vectors_and_partial_sign_bytes() {
        for dimension in [1, 2, 4, 13, 256, 768, 1024, 1536] {
            let item = record("large", vec![f32::MAX; dimension]);
            let center = vec![-f64::from(f32::MAX); dimension];
            let payload = encode(Encoding::OneBit, &center, dimension, [(0, &item)]).unwrap();
            let page = decode(&payload, Encoding::OneBit, dimension).unwrap();
            page.score(&center, &item.document.vector, |_, _, _, score| {
                assert!(score.is_finite());
            })
            .unwrap();
        }
    }

    #[test]
    fn one_bit_scores_stay_finite_and_nonnegative_for_extreme_intervals() {
        fn check(case: &str, center: Vec<f64>, vector: Vec<f32>) {
            let item = record(case, vector);
            let dimension = item.document.vector.len();
            let payload = encode(Encoding::OneBit, &center, dimension, [(0, &item)]).unwrap();
            let page = decode(&payload, Encoding::OneBit, dimension).unwrap();
            page.score(&center, &item.document.vector, |_, _, _, score| {
                assert!(
                    score.is_finite() && score >= 0.0,
                    "{case}, dimension {dimension}: invalid score {score}"
                );
            })
            .unwrap();
        }

        for dimension in [1, 2, 4, 13, 16, 32, 64, 256, 768, 1024, 1536] {
            check(
                "max-opposite",
                vec![-f64::from(f32::MAX); dimension],
                vec![f32::MAX; dimension],
            );
            check(
                "large-small-mix",
                (0..dimension)
                    .map(|i| {
                        if i % 2 == 0 {
                            -f64::from(f32::MAX)
                        } else {
                            -0.25
                        }
                    })
                    .collect(),
                (0..dimension)
                    .map(|i| {
                        if i % 2 == 0 {
                            f32::MAX
                        } else {
                            f32::MIN_POSITIVE
                        }
                    })
                    .collect(),
            );
            check(
                "varied-finite",
                vec![0.125; dimension],
                (0..dimension)
                    .map(|i| match i % 3 {
                        0 => 3.5,
                        1 => -0.125,
                        _ => 2.5,
                    })
                    .collect(),
            );
            check(
                "subnormal",
                vec![0.0; dimension],
                vec![f32::MIN_POSITIVE; dimension],
            );
        }
    }

    #[test]
    fn int8_supports_high_dim_cosine_and_euclidean_and_rejects_zero_norm_or_truncation() {
        for (metric, dim) in [
            (Metric::Cosine, 768usize),
            (Metric::Cosine, s3v_format::MAX_DIMENSION),
            (Metric::Euclidean, s3v_format::MAX_DIMENSION),
        ] {
            assert!(Encoding::Int8.supported(&IndexSchema {
                version: 1,
                dimension: dim,
                metric,
            }));
            let mut center = vec![0.0_f64; dim];
            center[0] = if metric == Metric::Cosine { 0.5 } else { 1.0 };

            let mut near_vec = vec![0.0_f32; dim];
            near_vec[0] = 10.0;
            near_vec[1] = 1.0;

            let mut orth_vec = vec![0.0_f32; dim];
            orth_vec[1] = 10.0;

            let mut opp_vec = vec![0.0_f32; dim];
            opp_vec[0] = -10.0;

            let near = record("near", near_vec);
            let mut orth = record("orth", orth_vec);
            orth.sequence = 2;
            let mut opp = record("opp", opp_vec);
            opp.sequence = 3;

            let payload = encode_with_metric(
                Encoding::Int8,
                metric,
                &center,
                dim,
                [(0, &near), (1, &orth), (2, &opp)],
            )
            .unwrap();
            let page = decode(&payload, Encoding::Int8, dim).unwrap();
            let mut query = vec![0.0_f32; dim];
            query[0] = 5.0;
            query[1] = 0.5;

            let mut scores = BTreeMap::new();
            page.score_with_metric(&center, metric, &query, |_, _, key, score| {
                scores.insert(key.to_string(), score);
            })
            .unwrap();
            assert!(
                scores["near"] < scores["orth"] && scores["orth"] < scores["opp"],
                "{metric:?} dim={dim} ordering failed: {scores:?}"
            );

            // Truncated payloads fail closed with Corrupt.
            assert!(matches!(
                decode(&payload[..payload.len() - 1], Encoding::Int8, dim),
                Err(Error::Corrupt(_))
            ));
        }

        // Zero-norm vector rejected for Cosine (both encode and score).
        let zero_doc = record("zero", vec![0.0; 768]);
        assert!(matches!(
            encode_with_metric(
                Encoding::Int8,
                Metric::Cosine,
                &[0.0; 768],
                768,
                [(0, &zero_doc)]
            ),
            Err(Error::Invalid(_))
        ));
        let unit_doc = record("unit", vec![1.0; 768]);
        let payload = encode_with_metric(
            Encoding::Int8,
            Metric::Cosine,
            &[0.0; 768],
            768,
            [(0, &unit_doc)],
        )
        .unwrap();
        let page = decode(&payload, Encoding::Int8, 768).unwrap();
        assert!(matches!(
            page.score_with_metric(&[0.0; 768], Metric::Cosine, &[0.0; 768], |_, _, _, _| {}),
            Err(Error::Invalid(_))
        ));

        // OneBit supports Cosine + Euclidean for 1..=MAX_DIMENSION, and rejects out-of-range dims.
        for metric in [Metric::Euclidean, Metric::Cosine] {
            for dim in [1, 768, 1024, 1536, s3v_format::MAX_DIMENSION] {
                assert!(Encoding::OneBit.supported(&IndexSchema {
                    version: 1,
                    dimension: dim,
                    metric,
                }));
            }
            assert!(!Encoding::OneBit.supported(&IndexSchema {
                version: 1,
                dimension: 0,
                metric,
            }));
            assert!(!Encoding::OneBit.supported(&IndexSchema {
                version: 1,
                dimension: s3v_format::MAX_DIMENSION + 1,
                metric,
            }));
        }
    }

    #[test]
    fn one_bit_cosine_and_arbitrary_dimensions_rank_ordered() {
        for (metric, dim) in [
            (Metric::Cosine, 1024usize),
            (Metric::Euclidean, 768usize),
            (Metric::Cosine, 768usize),
            (Metric::Cosine, 1536usize),
            (Metric::Euclidean, 13usize),
        ] {
            let center: Vec<f64> = (0..dim).map(|i| ((i % 7) as f64 - 3.0) * 0.05).collect();
            let query: Vec<f32> = (0..dim).map(|i| ((i % 5) as f32 + 1.0) * 0.5).collect();
            let near = record("near", query.clone());
            let mut orth_vec = vec![0.0_f32; dim];
            for i in (0..dim - 1).step_by(2) {
                orth_vec[i] = query[i + 1];
                orth_vec[i + 1] = -query[i];
            }
            let orth = record("orth", orth_vec);
            let opp = record("opp", query.iter().map(|v| -*v).collect());
            let payload = encode_with_metric(
                Encoding::OneBit,
                metric,
                &center,
                dim,
                [(0, &near), (1, &orth), (2, &opp)],
            )
            .unwrap();
            let page = decode(&payload, Encoding::OneBit, dim).unwrap();
            let mut scores = BTreeMap::new();
            page.score_with_metric(&center, metric, &query, |_, _, key, score| {
                scores.insert(key.to_string(), score);
            })
            .unwrap();
            assert!(
                scores["near"] < scores["orth"] && scores["orth"] < scores["opp"],
                "OneBit {metric:?} dim={dim} ordering failed: {scores:?}"
            );
        }

        let zero_doc = record("zero", vec![0.0; 1024]);
        assert!(matches!(
            encode_with_metric(
                Encoding::OneBit,
                Metric::Cosine,
                &[0.0; 1024],
                1024,
                [(0, &zero_doc)]
            ),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn one_bit_rejects_nonzero_trailing_bits_for_non_byte_aligned_dimensions() {
        for dim in [7usize, 13, 771] {
            let item = record("item", vec![1.0; dim]);
            let mut payload = encode(Encoding::OneBit, &vec![0.0; dim], dim, [(0, &item)])
                .unwrap()
                .to_vec();
            let last_idx = payload.len() - 1;
            payload[last_idx] |= 1_u8 << (dim % 8);
            assert!(
                matches!(
                    decode(&payload, Encoding::OneBit, dim),
                    Err(Error::Corrupt(_))
                ),
                "dim={dim} accepted non-zero unused trailing sign bit"
            );
        }
    }

    #[test]
    fn rotate_blocks_preserves_l2_norms_and_inner_products() {
        for dim in [13usize, 768, 1024, 1536] {
            let x: Vec<f64> = (0..dim).map(|i| ((i % 13) as f64 - 6.0) * 0.25).collect();
            let y: Vec<f64> = (0..dim).map(|i| ((i % 9) as f64 - 4.0) * 0.35).collect();
            let dot_before: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
            let norm_x_before: f64 = x.iter().map(|a| a * a).sum();
            let mut rx = x.clone();
            let mut ry = y.clone();
            rotate_blocks(&mut rx);
            rotate_blocks(&mut ry);
            let dot_after: f64 = rx.iter().zip(&ry).map(|(a, b)| a * b).sum();
            let norm_x_after: f64 = rx.iter().map(|a| a * a).sum();
            assert!(
                (norm_x_after - norm_x_before).abs() < 1e-9,
                "dim={dim} norm drift: {norm_x_before} vs {norm_x_after}"
            );
            assert!(
                (dot_after - dot_before).abs() < 1e-9,
                "dim={dim} dot drift: {dot_before} vs {dot_after}"
            );
            if dim.is_power_of_two() {
                let mut direct = x;
                rotate(&mut direct);
                assert_eq!(rx, direct);
            }
        }
    }

    #[test]
    fn int8_f32_scoring_matches_f64_reference_across_metrics_and_dimensions() {
        for metric in [Metric::Cosine, Metric::Euclidean] {
            for dim in [1usize, 7, 13, 1024] {
                let center: Vec<f64> = (0..dim).map(|i| ((i % 11) as f64 - 5.0) * 0.03).collect();
                let mut doc_a = vec![0.0_f32; dim];
                let mut doc_b = vec![0.0_f32; dim];
                let mut query = vec![0.0_f32; dim];
                for i in 0..dim {
                    doc_a[i] = ((i % 7) as f32 + 1.0) * 0.25;
                    doc_b[i] = ((i % 5) as f32 - 2.0) * 0.4;
                    query[i] = ((i % 9) as f32 + 0.5) * 0.3;
                }
                let rec_a = record("doc-a", doc_a);
                let rec_b = record("doc-b", doc_b);
                let payload = encode_with_metric(
                    Encoding::Int8,
                    metric,
                    &center,
                    dim,
                    [(0, &rec_a), (1, &rec_b)],
                )
                .unwrap();
                let page = decode(&payload, Encoding::Int8, dim).unwrap();
                let query_norm = (metric == Metric::Cosine).then(|| l2_norm(&query));
                let relative: Vec<f64> = residual_with_norm(&query, &center, query_norm).collect();
                let mut actual = BTreeMap::new();
                page.score_with_metric(&center, metric, &query, |_, _, key, score| {
                    actual.insert(key.to_string(), score);
                })
                .unwrap();
                for row in &page.rows {
                    let expected = score_int8_f64_row(row.code, &page.scales, &relative);
                    let got = actual[row.key];
                    let denom = expected.abs().max(1e-12);
                    assert!(
                        (got - expected).abs() / denom < 1e-4,
                        "{metric:?} dim={dim} key={}: got={got} expected={expected}",
                        row.key
                    );
                }
            }
        }
    }

    #[test]
    fn int8_expanded_f32_falls_back_on_overflow_and_matches_f64_oracle_on_large_dims() {
        for dim in [12usize, 128, 1536, s3v_format::MAX_DIMENSION] {
            let center: Vec<f64> = (0..dim).map(|i| ((i % 7) as f64 - 3.0) * 0.125).collect();
            let doc_normal = record(
                "norm",
                (0..dim).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect(),
            );
            let doc_exact = record(
                "exact",
                (0..dim).map(|i| ((i % 5) as f32 + 1.0) * 0.3).collect(),
            );
            let query: Vec<f32> = doc_exact.document.vector.clone();
            let payload = encode_with_metric(
                Encoding::Int8,
                Metric::Euclidean,
                &center,
                dim,
                [(0, &doc_normal), (1, &doc_exact)],
            )
            .unwrap();
            let page = decode(&payload, Encoding::Int8, dim).unwrap();
            let relative: Vec<f64> = residual_with_norm(&query, &center, None).collect();
            let mut actual = BTreeMap::new();
            page.score_with_metric(&center, Metric::Euclidean, &query, |_, _, key, score| {
                actual.insert(key.to_string(), score);
            })
            .unwrap();
            for row in &page.rows {
                let expected = score_int8_f64_row(row.code, &page.scales, &relative);
                let got = actual[row.key];
                let denom = expected.abs().max(1e-12);
                assert!(
                    (got - expected).abs() / denom < 1e-4,
                    "dim={dim} key={}: got={got} expected={expected}",
                    row.key
                );
            }
        }

        // Large residuals whose squares overflow f32 fall back cleanly to f64 without NaN/Inf.
        let dim = 16;
        let center = vec![-1e20_f64; dim];
        let doc_huge = record("huge", vec![1e20_f32; dim]);
        let payload = encode(Encoding::Int8, &center, dim, [(0, &doc_huge)]).unwrap();
        let page = decode(&payload, Encoding::Int8, dim).unwrap();
        let mut scores = Vec::new();
        page.score(&center, &[0.0_f32; 16], |_, _, _, s| scores.push(s))
            .unwrap();
        assert_eq!(scores.len(), 1);
        assert!(scores[0].is_finite() && scores[0] > 0.0);
    }

    #[test]
    fn one_bit_nibble_lut_matches_exact_f64_reference_across_dimensions() {
        fn scalar_sign_dot(code: &[u8], values: &[f64]) -> f64 {
            values
                .iter()
                .enumerate()
                .map(|(i, &val)| {
                    let bit = (code[i / 8] >> (i % 8)) & 1;
                    if bit != 0 { val } else { -val }
                })
                .sum()
        }

        for metric in [Metric::Euclidean, Metric::Cosine] {
            for dim in [1usize, 7, 12, 13, 128, 1536, s3v_format::MAX_DIMENSION] {
                let center: Vec<f64> = (0..dim).map(|i| ((i % 7) as f64 - 3.0) * 0.05).collect();
                let doc_a = record(
                    "doc-a",
                    (0..dim).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect(),
                );
                let query: Vec<f32> = (0..dim).map(|i| ((i % 5) as f32 + 1.0) * 0.4).collect();
                let payload =
                    encode_with_metric(Encoding::OneBit, metric, &center, dim, [(0, &doc_a)])
                        .unwrap();
                let page = decode(&payload, Encoding::OneBit, dim).unwrap();

                let query_norm_in = (metric == Metric::Cosine).then(|| l2_norm(&query));
                let mut relative: Vec<f64> =
                    residual_with_norm(&query, &center, query_norm_in).collect();
                rotate_blocks(&mut relative);
                let query_rel_norm: f64 = relative.iter().map(|v| v * v).sum();
                let mut raw_code = page.rows[0].code;
                let row_norm_sq = raw_code.get_f64_le();
                let correction = raw_code.get_f64_le();
                let dot = scalar_sign_dot(raw_code, &relative);
                let expected = (row_norm_sq + query_rel_norm - 2.0 * correction * dot).max(0.0);

                let mut actual = Vec::new();
                page.score_with_metric(&center, metric, &query, |_, _, _, s| actual.push(s))
                    .unwrap();
                assert_eq!(actual.len(), 1);
                let denom = expected.abs().max(1.0);
                assert!(
                    (actual[0] - expected).abs() / denom < 1e-12,
                    "OneBit {metric:?} dim={dim}: got={} expected={expected}",
                    actual[0]
                );
            }
        }
    }

    #[test]
    fn rabitq_serde_sizing_and_fail_closed_validation() {
        assert_eq!(
            serde_json::to_string(&Encoding::RaBitQ).unwrap(),
            "\"rabitq\""
        );
        assert_eq!(
            serde_json::from_str::<Encoding>("\"rabitq\"").unwrap(),
            Encoding::RaBitQ
        );
        assert_eq!(Encoding::RaBitQ.tag(), 3);
        assert_eq!(Encoding::RaBitQ.scales_bytes(768), 0);
        assert_eq!(Encoding::RaBitQ.code_bytes(768), 136);
        assert_eq!(Encoding::Int8.code_bytes(768), 768);
        assert!(
            Encoding::Int8.code_bytes(768) >= Encoding::RaBitQ.code_bytes(768) * 5,
            "expected ~5.6x smaller per-row code than Int8"
        );
        assert!(
            Encoding::RaBitQ.max_page_rows(768) > Encoding::Int8.max_page_rows(768) * 2,
            "RaBitQ rows={} vs Int8 rows={}",
            Encoding::RaBitQ.max_page_rows(768),
            Encoding::Int8.max_page_rows(768)
        );
        for metric in [Metric::Euclidean, Metric::Cosine] {
            assert!(Encoding::RaBitQ.supported(&IndexSchema {
                version: 1,
                dimension: 768,
                metric,
            }));
            assert!(Encoding::RaBitQ.supported(&IndexSchema {
                version: 1,
                dimension: s3v_format::MAX_DIMENSION,
                metric,
            }));
        }
        assert!(!Encoding::RaBitQ.supported(&IndexSchema {
            version: 1,
            dimension: 0,
            metric: Metric::Cosine,
        }));
        assert!(!Encoding::RaBitQ.supported(&IndexSchema {
            version: 1,
            dimension: s3v_format::MAX_DIMENSION + 1,
            metric: Metric::Euclidean,
        }));

        // Extreme f32::MAX residuals whose L2 norm exceeds f32::MAX fail cleanly with Capacity.
        let huge = record("huge", vec![f32::MAX; 16]);
        let center = vec![-f64::from(f32::MAX); 16];
        assert!(matches!(
            encode(Encoding::RaBitQ, &center, 16, [(0, &huge)]),
            Err(Error::Capacity(_))
        ));

        // Corrupt padding bits and inconsistent zero norm/corr fail decode cleanly.
        let small = record("small", vec![1.0_f32; 3]);
        let payload = encode(Encoding::RaBitQ, &[0.0_f64; 3], 3, [(0, &small)]).unwrap();
        let mut bad_pad = payload.to_vec();
        let last = bad_pad.len() - 1;
        bad_pad[last] |= 0b1000_0000;
        assert!(matches!(
            decode(&bad_pad, Encoding::RaBitQ, 3),
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn rabitq_768d_cosine_and_euclidean_top64_rerank_achieves_high_recall() {
        fn next_unit_normal(state: &mut u64) -> f64 {
            let mut sum = 0.0_f64;
            for _ in 0..12 {
                *state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                sum += ((*state >> 11) as f64) / ((1_u64 << 53) as f64);
            }
            sum - 6.0
        }

        const DIM: usize = 768;
        const NUM_ITEMS: usize = 400;
        const NUM_TOPICS: usize = 16;
        const NUM_QUERIES: usize = 20;
        const TOP_K: usize = 10;
        const RERANK_K: usize = 64;

        let mut rng = 0x5151_A7B3_91C4_2D0F_u64;
        let topics: Vec<Vec<f64>> = (0..NUM_TOPICS)
            .map(|_| {
                let mut v: Vec<f64> = (0..DIM).map(|_| next_unit_normal(&mut rng)).collect();
                let n: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in &mut v {
                    *x /= n;
                }
                v
            })
            .collect();

        let docs: Vec<VersionedDocument> = (0..NUM_ITEMS)
            .map(|i| {
                let primary = i % NUM_TOPICS;
                let secondary = (i * 7 + 3) % NUM_TOPICS;
                let mut vec_f32 = vec![0.0_f32; DIM];
                for d in 0..DIM {
                    let val = 1.4 * topics[primary][d]
                        + 0.45 * topics[secondary][d]
                        + 0.08 * next_unit_normal(&mut rng);
                    vec_f32[d] = val as f32;
                }
                let mut doc = record(&format!("doc-{i:04}"), vec_f32);
                doc.sequence = (i + 1) as u64;
                doc
            })
            .collect();

        let queries: Vec<Vec<f32>> = (0..NUM_QUERIES)
            .map(|q| {
                let primary = q % NUM_TOPICS;
                let secondary = (q * 5 + 1) % NUM_TOPICS;
                (0..DIM)
                    .map(|d| {
                        (1.4 * topics[primary][d]
                            + 0.45 * topics[secondary][d]
                            + 0.08 * next_unit_normal(&mut rng)) as f32
                    })
                    .collect()
            })
            .collect();

        for metric in [Metric::Cosine, Metric::Euclidean] {
            let mut center = vec![0.0_f64; DIM];
            for doc in &docs {
                let norm = (metric == Metric::Cosine).then(|| l2_norm(&doc.document.vector));
                for (c, &v) in center.iter_mut().zip(&doc.document.vector) {
                    *c += match norm {
                        Some(n) => f64::from(v) / n,
                        None => f64::from(v),
                    };
                }
            }
            for c in &mut center {
                *c /= docs.len() as f64;
            }

            let max_rows = Encoding::RaBitQ.max_page_rows(DIM);
            assert!(max_rows >= 200);
            let mut payloads = Vec::new();
            for chunk in docs.chunks(max_rows) {
                let payload = encode_with_metric(
                    Encoding::RaBitQ,
                    metric,
                    &center,
                    DIM,
                    chunk.iter().enumerate().map(|(i, doc)| (i as u32, doc)),
                )
                .unwrap();
                payloads.push(payload);
            }
            let pages: Vec<Page<'_>> = payloads
                .iter()
                .map(|p| decode(p, Encoding::RaBitQ, DIM).unwrap())
                .collect();

            let mut total_hits = 0usize;
            for query in &queries {
                let q_norm = (metric == Metric::Cosine).then(|| l2_norm(query));
                let q_rel: Vec<f64> = residual_with_norm(query, &center, q_norm).collect();

                let mut exact: Vec<(f64, &str)> = docs
                    .iter()
                    .map(|doc| {
                        let d_norm =
                            (metric == Metric::Cosine).then(|| l2_norm(&doc.document.vector));
                        let dist: f64 = residual_with_norm(&doc.document.vector, &center, d_norm)
                            .zip(&q_rel)
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum();
                        (dist, doc.document.key.as_str())
                    })
                    .collect();
                exact.sort_by(|a, b| a.0.total_cmp(&b.0));
                let truth: Vec<&str> = exact.iter().take(TOP_K).map(|&(_, k)| k).collect();

                let mut approx: Vec<(f64, String)> = Vec::with_capacity(NUM_ITEMS);
                for page in &pages {
                    page.score_with_metric(&center, metric, query, |_, _, key, score| {
                        approx.push((score, key.to_string()));
                    })
                    .unwrap();
                }
                approx.sort_by(|a, b| a.0.total_cmp(&b.0));

                let mut reranked: Vec<(f64, String)> = approx
                    .into_iter()
                    .take(RERANK_K)
                    .map(|(_, key)| {
                        let idx: usize = key["doc-".len()..].parse().unwrap();
                        let doc = &docs[idx];
                        let d_norm =
                            (metric == Metric::Cosine).then(|| l2_norm(&doc.document.vector));
                        let dist: f64 = residual_with_norm(&doc.document.vector, &center, d_norm)
                            .zip(&q_rel)
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum();
                        (dist, key)
                    })
                    .collect();
                reranked.sort_by(|a, b| a.0.total_cmp(&b.0));
                let hits = reranked
                    .iter()
                    .take(TOP_K)
                    .filter(|(_, k)| truth.contains(&k.as_str()))
                    .count();
                total_hits += hits;
            }

            let recall = total_hits as f64 / (NUM_QUERIES * TOP_K) as f64;
            assert!(
                recall >= 0.96,
                "RaBitQ 768d {metric:?} top-{RERANK_K} rerank recall@{TOP_K}={recall:.4} < 0.96"
            );
        }
    }

    #[test]
    fn compact_candidates_allow_tree_page_ordinals_and_reject_at_limit() {
        let dim = 16usize;
        let max_valid_page = (MAX_TREE_PACKED_RECORD_PAGES - 1) as u32;
        let out_of_bounds_page = MAX_TREE_PACKED_RECORD_PAGES as u32;
        let center = vec![0.0_f64; dim];
        let vector = vec![1.0_f32; dim];
        let doc = record("high-ordinal", vector.clone());

        for (encoding, metric) in [
            (Encoding::Int8, Metric::Euclidean),
            (Encoding::OneBit, Metric::Euclidean),
            (Encoding::RaBitQ, Metric::Euclidean),
            (Encoding::RaBitQ, Metric::Cosine),
        ] {
            let payload =
                encode_with_metric(encoding, metric, &center, dim, [(max_valid_page, &doc)])
                    .expect("tree page ordinal below MAX_TREE_PACKED_RECORD_PAGES must encode");
            let decoded = decode(&payload, encoding, dim)
                .expect("tree page ordinal below MAX_TREE_PACKED_RECORD_PAGES must decode");
            assert_eq!(
                decoded.rows().collect::<Vec<_>>(),
                vec![(max_valid_page, 1, "high-ordinal")],
                "decoded rows mismatch for {encoding:?}/{metric:?}"
            );

            let mut scored_pages = Vec::new();
            decoded
                .score_with_metric(&center, metric, &vector, |page, seq, key, dist| {
                    scored_pages.push((page, seq, key.to_string(), dist));
                })
                .expect("scoring decoded high-ordinal page must succeed");
            assert_eq!(scored_pages.len(), 1);
            assert_eq!(scored_pages[0].0, max_valid_page);
            assert_eq!(scored_pages[0].1, 1);
            assert_eq!(scored_pages[0].2, "high-ordinal");
            assert!(scored_pages[0].3.is_finite());

            let rejected_encode =
                encode_with_metric(encoding, metric, &center, dim, [(out_of_bounds_page, &doc)]);
            assert!(
                matches!(rejected_encode, Err(Error::Invalid(_))),
                "expected Error::Invalid at MAX_TREE_PACKED_RECORD_PAGES for {encoding:?}/{metric:?}, got {rejected_encode:?}"
            );

            let mut mutated = payload.to_vec();
            let offset = HEADER_BYTES + encoding.scales_bytes(dim);
            mutated[offset..offset + 4].copy_from_slice(&out_of_bounds_page.to_le_bytes());
            let rejected_decode = decode(&mutated, encoding, dim);
            assert!(
                matches!(rejected_decode, Err(Error::Corrupt(_))),
                "expected Error::Corrupt at MAX_TREE_PACKED_RECORD_PAGES for {encoding:?}/{metric:?}"
            );
        }
    }
}
