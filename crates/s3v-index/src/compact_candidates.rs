//! Compact postings for Euclidean and Cosine ANN. The checkpoint manifest binds each page
//! to its centroid, and the canonical page supplies the full-precision record.
use crate::{Error, Result, candidate_bundles, corrupt, exrabitq, rabitq};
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
    #[serde(rename = "exrabitq2")]
    ExRaBitQ2,
    #[serde(rename = "exrabitq4")]
    ExRaBitQ4,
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

    fn exrabitq_bits(self) -> Option<exrabitq::ExRaBitQBits> {
        match self {
            Self::ExRaBitQ2 => Some(exrabitq::ExRaBitQBits::TwoBit),
            Self::ExRaBitQ4 => Some(exrabitq::ExRaBitQBits::FourBit),
            Self::Int8 | Self::OneBit | Self::RaBitQ => None,
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::Int8 => 1,
            Self::OneBit => 2,
            Self::RaBitQ => 3,
            Self::ExRaBitQ2 => 4,
            Self::ExRaBitQ4 => 5,
        }
    }

    fn scales_bytes(self, dimension: usize) -> usize {
        match self {
            Self::Int8 => dimension * size_of::<f64>(),
            Self::OneBit | Self::RaBitQ | Self::ExRaBitQ2 | Self::ExRaBitQ4 => 0,
        }
    }

    fn code_bytes(self, dimension: usize) -> usize {
        match self {
            Self::Int8 => dimension,
            Self::OneBit => 2 * size_of::<f64>() + dimension.div_ceil(8),
            Self::RaBitQ => rabitq::CODE_HEADER_BYTES + dimension.next_power_of_two().div_ceil(8),
            Self::ExRaBitQ2 => {
                exrabitq::exrabitq_code_byte_len(exrabitq::ExRaBitQBits::TwoBit, dimension)
                    .unwrap_or(0)
            }
            Self::ExRaBitQ4 => {
                exrabitq::exrabitq_code_byte_len(exrabitq::ExRaBitQBits::FourBit, dimension)
                    .unwrap_or(0)
            }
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
            Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4 => {
                let bits = encoding.exrabitq_bits().expect("exrabitq bits");
                let relative_row: Vec<_> = residual.collect();
                let quantized =
                    exrabitq::quantize_exrabitq_residual(dimension, &relative_row, bits)?;
                exrabitq::encode_exrabitq_code_into(dimension, &quantized, &mut payload)?;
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

struct ParsedHeader<'a> {
    count: usize,
    code_bytes: usize,
    scales: Vec<f64>,
    scales_f32: Option<Vec<f32>>,
    rest: &'a [u8],
}

fn validate_header_prefix(
    payload: &[u8],
    encoding: Encoding,
    dimension: usize,
) -> Result<(usize, usize, usize, &[u8])> {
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
    Ok((count, scale_bytes, code_bytes, rest))
}

/// Validates a plaintext compact candidate payload header and returns its row count.
pub fn payload_row_count(payload: &[u8], encoding: Encoding, dimension: usize) -> Result<usize> {
    let (count, ..) = validate_header_prefix(payload, encoding, dimension)?;
    Ok(count)
}

fn parse_header(payload: &[u8], encoding: Encoding, dimension: usize) -> Result<ParsedHeader<'_>> {
    let (count, scale_bytes, code_bytes, mut rest) =
        validate_header_prefix(payload, encoding, dimension)?;
    let scale_count = scale_bytes / size_of::<f64>();
    let mut scales = Vec::with_capacity(scale_count);
    for _ in 0..scale_count {
        let scale = rest.get_f64_le();
        if !scale.is_finite() || scale < 0.0 || scale > 2.0 * f64::from(f32::MAX) {
            return Err(corrupt("invalid compact candidate scale"));
        }
        scales.push(scale);
    }
    let scales_f32 = if encoding == Encoding::Int8 {
        to_f32_slice(&scales)
    } else {
        None
    };
    Ok(ParsedHeader {
        count,
        code_bytes,
        scales,
        scales_f32,
        rest,
    })
}

fn parse_next_row<'a>(
    rest: &mut &'a [u8],
    encoding: Encoding,
    dimension: usize,
    code_bytes: usize,
) -> Result<(u32, u64, &'a str, &'a [u8])> {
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
    } else if let Some(bits) = encoding.exrabitq_bits() {
        let parts = exrabitq::decode_exrabitq_code_parts(dimension, code)
            .map_err(|_| corrupt("invalid compact candidate residual"))?;
        if parts.bits != bits {
            return Err(corrupt("compact candidate ExRaBitQ bit width mismatch"));
        }
    }
    *rest = remaining;
    Ok((page, sequence, key, code))
}

fn int8_row_norm_sq_f32(code: &[u8], scales: &[f64]) -> f32 {
    let norm_sq: f64 = code
        .iter()
        .zip(scales)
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
}

pub fn decode(payload: &[u8], encoding: Encoding, dimension: usize) -> Result<Page<'_>> {
    let header = parse_header(payload, encoding, dimension)?;
    let mut rest = header.rest;
    let mut rows = Vec::with_capacity(header.count);
    for _ in 0..header.count {
        let (page, sequence, key, code) =
            parse_next_row(&mut rest, encoding, dimension, header.code_bytes)?;
        rows.push(Row {
            page,
            sequence,
            key,
            code,
            row_norm_sq: if encoding == Encoding::Int8 {
                int8_row_norm_sq_f32(code, &header.scales)
            } else {
                0.0
            },
        });
    }
    if !rest.is_empty() {
        return Err(corrupt("trailing compact candidate bytes"));
    }
    Ok(Page {
        encoding,
        dimension,
        scales: header.scales,
        scales_f32: header.scales_f32,
        rows,
    })
}

trait RotatedDiffInput: Copy {
    fn fill_bitplane<const BITS: usize>(
        bp: &mut rabitq::BitPlaneTables<BITS>,
        q_rot: &[Self],
        c_rot: &[Self],
        scratch: Option<&mut Vec<f32>>,
    ) -> Result<bool>;

    fn build_nibble_f32(q_rot: &[Self], c_rot: &[Self]) -> Result<Option<rabitq::NibbleTablesF32>>;

    fn fill_fallback_f64(
        tables: &mut rabitq::NibbleTables,
        q_rot: &[Self],
        c_rot: &[Self],
    ) -> Result<()>;

    fn build_fallback_f64(q_rot: &[Self], c_rot: &[Self]) -> Result<rabitq::NibbleTables>;
}

impl RotatedDiffInput for f32 {
    #[inline]
    fn fill_bitplane<const BITS: usize>(
        bp: &mut rabitq::BitPlaneTables<BITS>,
        q_rot: &[Self],
        c_rot: &[Self],
        scratch: Option<&mut Vec<f32>>,
    ) -> Result<bool> {
        match scratch {
            Some(scratch) => bp.fill_rotated_diff_f32_with_scratch(q_rot, c_rot, scratch),
            None => bp.fill_rotated_diff_f32(q_rot, c_rot),
        }
    }

    #[inline]
    fn build_nibble_f32(q_rot: &[Self], c_rot: &[Self]) -> Result<Option<rabitq::NibbleTablesF32>> {
        rabitq::NibbleTablesF32::from_rotated_diff_f32(q_rot, c_rot)
    }

    #[inline]
    fn fill_fallback_f64(
        tables: &mut rabitq::NibbleTables,
        q_rot: &[Self],
        c_rot: &[Self],
    ) -> Result<()> {
        tables.fill_rotated_diff_f32(q_rot, c_rot)
    }

    #[inline]
    fn build_fallback_f64(q_rot: &[Self], c_rot: &[Self]) -> Result<rabitq::NibbleTables> {
        rabitq::NibbleTables::from_rotated_diff_f32(q_rot, c_rot)
    }
}

impl RotatedDiffInput for f64 {
    #[inline]
    fn fill_bitplane<const BITS: usize>(
        bp: &mut rabitq::BitPlaneTables<BITS>,
        q_rot: &[Self],
        c_rot: &[Self],
        scratch: Option<&mut Vec<f32>>,
    ) -> Result<bool> {
        match scratch {
            Some(scratch) => bp.fill_rotated_diff_with_scratch(q_rot, c_rot, scratch),
            None => bp.fill_rotated_diff(q_rot, c_rot),
        }
    }

    #[inline]
    fn build_nibble_f32(q_rot: &[Self], c_rot: &[Self]) -> Result<Option<rabitq::NibbleTablesF32>> {
        rabitq::NibbleTablesF32::from_rotated_diff(q_rot, c_rot)
    }

    #[inline]
    fn fill_fallback_f64(
        tables: &mut rabitq::NibbleTables,
        q_rot: &[Self],
        c_rot: &[Self],
    ) -> Result<()> {
        tables.fill_rotated_diff(q_rot, c_rot)
    }

    #[inline]
    fn build_fallback_f64(q_rot: &[Self], c_rot: &[Self]) -> Result<rabitq::NibbleTables> {
        rabitq::NibbleTables::from_rotated_diff(q_rot, c_rot)
    }
}

#[doc(hidden)]
pub enum PreparedRaBitQTables<const BITS: usize> {
    BitPlane(rabitq::BitPlaneTables<BITS>),
    NibbleF32(rabitq::NibbleTablesF32),
    FallbackF64(rabitq::NibbleTables),
}

impl<const BITS: usize> PreparedRaBitQTables<BITS> {
    /// Returns heap bytes retained by this prepared table variant.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::BitPlane(_) => 0,
            Self::NibbleF32(t) => t.heap_bytes(),
            Self::FallbackF64(t) => t.heap_bytes(),
        }
    }

    /// Allocates a boxed reusable `BitPlane` buffer to fill in place across clusters.
    #[must_use]
    pub fn boxed_empty_bitplane() -> Box<Self> {
        Box::new(Self::BitPlane(rabitq::BitPlaneTables::empty()))
    }

    #[inline]
    pub fn matches_padded_dim(&self, padded_dim: usize) -> bool {
        match self {
            Self::BitPlane(bp) => padded_dim > 0 && bp.words() == padded_dim.div_ceil(64),
            Self::NibbleF32(nt) => nt.padded_dim() == padded_dim,
            Self::FallbackF64(nt) => nt.padded_dim() == padded_dim,
        }
    }

    #[inline]
    const fn use_bitplanes(padded_dim: usize) -> bool {
        BITS > 0 && padded_dim >= 256
    }

    #[inline]
    fn validate_rotated_diff_dim(dimension: usize, q_len: usize, c_len: usize) -> Option<usize> {
        let padded_dim = dimension.checked_next_power_of_two()?;
        if padded_dim == 0 || q_len != padded_dim || c_len != padded_dim {
            return None;
        }
        Some(padded_dim)
    }

    /// Rebuilds `self` in place when possible so large cluster scans avoid copying 2 KiB tables.
    pub fn fill_rotated_diff(
        &mut self,
        dimension: usize,
        q_rot: &[f64],
        c_rot: &[f64],
    ) -> Result<bool> {
        self.fill_diff_tables(dimension, q_rot, c_rot, None)
    }

    /// Rebuilds `self` in place using a caller-owned `f32` scratch buffer so large cluster scans
    /// avoid repeated stack zeroing and heap allocations.
    pub fn fill_rotated_diff_with_scratch(
        &mut self,
        dimension: usize,
        q_rot: &[f64],
        c_rot: &[f64],
        scratch: &mut Vec<f32>,
    ) -> Result<bool> {
        self.fill_diff_tables(dimension, q_rot, c_rot, Some(scratch))
    }

    /// Rebuilds `self` in place directly from pre-rotated `f32` vectors using a caller-owned
    /// `f32` scratch buffer, avoiding per-cluster `f64 -> f32` narrowing on the hot path.
    pub fn fill_rotated_diff_f32_with_scratch(
        &mut self,
        dimension: usize,
        q_rot: &[f32],
        c_rot: &[f32],
        scratch: &mut Vec<f32>,
    ) -> Result<bool> {
        self.fill_diff_tables(dimension, q_rot, c_rot, Some(scratch))
    }

    fn fill_diff_tables<T: RotatedDiffInput>(
        &mut self,
        dimension: usize,
        q_rot: &[T],
        c_rot: &[T],
        scratch: Option<&mut Vec<f32>>,
    ) -> Result<bool> {
        let Some(padded_dim) = Self::validate_rotated_diff_dim(dimension, q_rot.len(), c_rot.len())
        else {
            return Ok(false);
        };
        if Self::use_bitplanes(padded_dim) {
            if !matches!(self, Self::BitPlane(_)) {
                *self = Self::BitPlane(rabitq::BitPlaneTables::empty());
            }
            if let Self::BitPlane(bp) = self
                && T::fill_bitplane(bp, q_rot, c_rot, scratch)?
            {
                return Ok(true);
            }
            self.set_fallback_f64(q_rot, c_rot)?;
            return Ok(true);
        }
        match T::build_nibble_f32(q_rot, c_rot)? {
            Some(t) => *self = Self::NibbleF32(t),
            None => self.set_fallback_f64(q_rot, c_rot)?,
        }
        Ok(true)
    }

    fn set_fallback_f64<T: RotatedDiffInput>(&mut self, q_rot: &[T], c_rot: &[T]) -> Result<()> {
        if let Self::FallbackF64(tables) = self {
            T::fill_fallback_f64(tables, q_rot, c_rot)
        } else {
            *self = Self::FallbackF64(T::build_fallback_f64(q_rot, c_rot)?);
            Ok(())
        }
    }

    fn from_validated_diff<T: RotatedDiffInput>(
        padded_dim: usize,
        q_rot: &[T],
        c_rot: &[T],
    ) -> Result<Self> {
        if Self::use_bitplanes(padded_dim) {
            let mut bp = rabitq::BitPlaneTables::<BITS>::empty();
            if T::fill_bitplane(&mut bp, q_rot, c_rot, None)? {
                return Ok(Self::BitPlane(bp));
            }
            return Ok(Self::FallbackF64(T::build_fallback_f64(q_rot, c_rot)?));
        }
        Ok(match T::build_nibble_f32(q_rot, c_rot)? {
            Some(t) => Self::NibbleF32(t),
            None => Self::FallbackF64(T::build_fallback_f64(q_rot, c_rot)?),
        })
    }

    /// Prebuilds RaBitQ scoring tables once per cluster from pre-rotated query and center vectors.
    pub fn from_rotated_diff(
        dimension: usize,
        q_rot: &[f64],
        c_rot: &[f64],
    ) -> Result<Option<Self>> {
        let Some(padded_dim) = Self::validate_rotated_diff_dim(dimension, q_rot.len(), c_rot.len())
        else {
            return Ok(None);
        };
        Self::from_validated_diff(padded_dim, q_rot, c_rot).map(Some)
    }

    fn from_rotated_pair(
        padded_dim: usize,
        pair: Option<(&[f64], &[f64])>,
        rotated: Option<&[f64]>,
    ) -> Result<Option<Self>> {
        if let Some((qr, cr)) = pair {
            return Self::from_validated_diff(padded_dim, qr, cr).map(Some);
        }
        let Some(rot) = rotated else {
            return Ok(None);
        };
        if Self::use_bitplanes(padded_dim) {
            return Ok(Some(
                match rabitq::BitPlaneTables::<BITS>::from_rotated(rot)? {
                    Some(bp) => Self::BitPlane(bp),
                    None => Self::FallbackF64(rabitq::NibbleTables::from_rotated(rot)?),
                },
            ));
        }
        Ok(Some(match rabitq::NibbleTablesF32::from_rotated(rot)? {
            Some(t) => Self::NibbleF32(t),
            None => Self::FallbackF64(rabitq::NibbleTables::from_rotated(rot)?),
        }))
    }

    fn fill_rotated_pair_with_scratch(
        &mut self,
        dimension: usize,
        padded_dim: usize,
        pair: Option<(&[f64], &[f64])>,
        rotated: Option<&[f64]>,
        scratch: &mut Vec<f32>,
    ) -> Result<bool> {
        if let Some((qr, cr)) = pair {
            return self.fill_diff_tables(dimension, qr, cr, Some(scratch));
        }
        let Some(rot) = rotated else {
            return Ok(false);
        };
        if Self::use_bitplanes(padded_dim) {
            if !matches!(self, Self::BitPlane(_)) {
                *self = Self::BitPlane(rabitq::BitPlaneTables::empty());
            }
            if let Self::BitPlane(bp) = self
                && bp.fill_rotated_with_scratch(rot, scratch)?
            {
                return Ok(true);
            }
            *self = Self::FallbackF64(rabitq::NibbleTables::from_rotated(rot)?);
            return Ok(true);
        }
        *self = match rabitq::NibbleTablesF32::from_rotated(rot)? {
            Some(t) => Self::NibbleF32(t),
            None => Self::FallbackF64(rabitq::NibbleTables::from_rotated(rot)?),
        };
        Ok(true)
    }
}

/// Reusable per-worker or per-query scratch buffers for [`PreparedClusterScorer`].
pub struct ClusterScoringScratch<const RABITQ_BITS: usize = 4> {
    relative: Vec<f64>,
    relative_f32: Vec<f32>,
    scaled_query: Vec<f32>,
    one_bit_tables: Vec<([f64; 16], [f64; 16])>,
    rabitq_tables: Option<Box<PreparedRaBitQTables<RABITQ_BITS>>>,
    rabitq_scratch: Vec<f32>,
}

impl<const RABITQ_BITS: usize> Default for ClusterScoringScratch<RABITQ_BITS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const RABITQ_BITS: usize> ClusterScoringScratch<RABITQ_BITS> {
    /// Creates an empty reusable scratch buffer set without eager allocations.
    #[must_use]
    pub fn new() -> Self {
        Self {
            relative: Vec::new(),
            relative_f32: Vec::new(),
            scaled_query: Vec::new(),
            one_bit_tables: Vec::new(),
            rabitq_tables: None,
            rabitq_scratch: Vec::new(),
        }
    }

    /// Returns exact retained heap bytes across all internal vectors and lookup tables.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        let vecs = self
            .relative
            .capacity()
            .saturating_mul(core::mem::size_of::<f64>())
            .saturating_add(
                self.relative_f32
                    .capacity()
                    .saturating_mul(core::mem::size_of::<f32>()),
            )
            .saturating_add(
                self.scaled_query
                    .capacity()
                    .saturating_mul(core::mem::size_of::<f32>()),
            )
            .saturating_add(
                self.one_bit_tables
                    .capacity()
                    .saturating_mul(core::mem::size_of::<([f64; 16], [f64; 16])>()),
            )
            .saturating_add(
                self.rabitq_scratch
                    .capacity()
                    .saturating_mul(core::mem::size_of::<f32>()),
            );
        let tables = self.rabitq_tables.as_deref().map_or(0, |t| {
            core::mem::size_of_val(t).saturating_add(t.heap_bytes())
        });
        vecs.saturating_add(tables)
    }

    /// Pre-sizes scratch buffers for repeated scoring under `(encoding, dimension)`.
    #[must_use]
    pub fn with_capacity(encoding: Encoding, dimension: usize) -> Self {
        match encoding {
            Encoding::Int8 => Self {
                relative: Vec::with_capacity(dimension),
                relative_f32: Vec::with_capacity(dimension),
                scaled_query: Vec::with_capacity(dimension),
                one_bit_tables: Vec::new(),
                rabitq_tables: None,
                rabitq_scratch: Vec::new(),
            },
            Encoding::OneBit => Self {
                relative: Vec::with_capacity(dimension),
                relative_f32: Vec::new(),
                scaled_query: Vec::new(),
                one_bit_tables: Vec::with_capacity(dimension.div_ceil(8)),
                rabitq_tables: None,
                rabitq_scratch: Vec::new(),
            },
            Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4 => {
                let padded_dim = dimension.checked_next_power_of_two().unwrap_or(0);
                let use_bp = PreparedRaBitQTables::<RABITQ_BITS>::use_bitplanes(padded_dim);
                Self {
                    relative: Vec::with_capacity(dimension),
                    relative_f32: Vec::new(),
                    scaled_query: Vec::new(),
                    one_bit_tables: Vec::new(),
                    rabitq_tables: use_bp.then(PreparedRaBitQTables::boxed_empty_bitplane),
                    rabitq_scratch: if use_bp {
                        Vec::with_capacity(padded_dim)
                    } else {
                        Vec::new()
                    },
                }
            }
        }
    }

    /// Prepares cluster-invariant query/center state in `self` once for all frames of a cluster.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'a>(
        &'a mut self,
        encoding: Encoding,
        dimension: usize,
        center: Option<&[f64]>,
        metric: Metric,
        query: &[f32],
        prevalidated_query_norm: Option<Option<f64>>,
        q_rot: Option<&[f64]>,
        c_rot: Option<&[f64]>,
        precomputed_q_rel_norm_sq: Option<f64>,
        precomputed_tables: Option<&'a PreparedRaBitQTables<RABITQ_BITS>>,
    ) -> Result<PreparedClusterScorer<'a, RABITQ_BITS>> {
        let state = prepare_cluster_state(
            self,
            encoding,
            dimension,
            center,
            metric,
            query,
            prevalidated_query_norm,
            q_rot,
            c_rot,
            precomputed_q_rel_norm_sq,
            precomputed_tables,
        )?;
        Ok(PreparedClusterScorer {
            encoding,
            dimension,
            scratch: ScratchSlot::Borrowed(self),
            state,
        })
    }
}

enum ScratchSlot<'a, T> {
    Owned(T),
    Borrowed(&'a mut T),
}

impl<T> ScratchSlot<'_, T> {
    #[inline]
    fn get(&self) -> &T {
        match self {
            Self::Owned(val) => val,
            Self::Borrowed(val) => val,
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut T {
        match self {
            Self::Owned(val) => val,
            Self::Borrowed(val) => val,
        }
    }
}

enum PreparedClusterState<'a, const RABITQ_BITS: usize> {
    Int8 {
        query_rel_norm_sq: Option<f32>,
    },
    OneBit {
        query_norm_sq: f64,
    },
    RaBitQ {
        q_norm_sq: f64,
        borrowed_tables: Option<&'a PreparedRaBitQTables<RABITQ_BITS>>,
    },
}

/// Cluster-invariant query and center scoring state shared across candidate pages
/// belonging to the same centroid cluster.
pub struct PreparedClusterScorer<'a, const RABITQ_BITS: usize = 4> {
    encoding: Encoding,
    dimension: usize,
    scratch: ScratchSlot<'a, ClusterScoringScratch<RABITQ_BITS>>,
    state: PreparedClusterState<'a, RABITQ_BITS>,
}

impl<'a, const RABITQ_BITS: usize> PreparedClusterScorer<'a, RABITQ_BITS> {
    /// Validates and prepares cluster-invariant query/center state once for one or more
    /// candidate pages in a cluster.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        encoding: Encoding,
        dimension: usize,
        center: Option<&[f64]>,
        metric: Metric,
        query: &[f32],
        prevalidated_query_norm: Option<Option<f64>>,
        q_rot: Option<&[f64]>,
        c_rot: Option<&[f64]>,
        precomputed_q_rel_norm_sq: Option<f64>,
        precomputed_tables: Option<&'a PreparedRaBitQTables<RABITQ_BITS>>,
    ) -> Result<Self> {
        let mut scratch = ClusterScoringScratch::new();
        let state = prepare_cluster_state(
            &mut scratch,
            encoding,
            dimension,
            center,
            metric,
            query,
            prevalidated_query_norm,
            q_rot,
            c_rot,
            precomputed_q_rel_norm_sq,
            precomputed_tables,
        )?;
        Ok(Self {
            encoding,
            dimension,
            scratch: ScratchSlot::Owned(scratch),
            state,
        })
    }

    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Scores one decoded [`OwnedPage`] using this cluster's pre-validated query/center state.
    pub fn score_page<F, V>(
        &mut self,
        page: &OwnedPage,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u64, &str, f64, &mut f64),
    {
        self.score_page_with_rows(
            page,
            cutoff,
            has_changed,
            is_changed,
            |_, ordinal, sequence, key, distance, cutoff| {
                visit(ordinal, sequence, key, distance, cutoff);
            },
        )
    }

    #[inline(always)]
    fn validate_page_match(&self, page: &OwnedPage) -> Result<()> {
        if page.encoding != self.encoding || page.dimension != self.dimension {
            return Err(Error::Invalid(
                "compact candidate page encoding or dimension mismatch".into(),
            ));
        }
        Ok(())
    }

    #[inline(always)]
    fn resolve_rabitq_tables<'s>(
        scratch: &'s ScratchSlot<'a, ClusterScoringScratch<RABITQ_BITS>>,
        borrowed_tables: Option<&'a PreparedRaBitQTables<RABITQ_BITS>>,
    ) -> Result<&'s PreparedRaBitQTables<RABITQ_BITS>> {
        match borrowed_tables {
            Some(tables) => Ok(tables),
            None => scratch
                .get()
                .rabitq_tables
                .as_deref()
                .ok_or_else(|| Error::Invalid("missing RaBitQ scoring tables".into())),
        }
    }

    /// Scores one decoded [`OwnedPage`] using this cluster's pre-validated query/center state,
    /// passing the 0-based `row_in_page` index to `visit` before `(ordinal, sequence, key, distance, cutoff)`.
    pub fn score_page_with_rows<F, V>(
        &mut self,
        page: &OwnedPage,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        self.validate_page_match(page)?;
        match self.state {
            PreparedClusterState::Int8 { query_rel_norm_sq } => page.score_int8_with_prepared(
                self.dimension,
                query_rel_norm_sq,
                self.scratch.get_mut(),
                cutoff,
                has_changed,
                is_changed,
                visit,
            ),
            PreparedClusterState::OneBit { query_norm_sq } => page.score_one_bit_with_prepared(
                query_norm_sq,
                &self.scratch.get().one_bit_tables,
                cutoff,
                has_changed,
                is_changed,
                visit,
            ),
            PreparedClusterState::RaBitQ {
                q_norm_sq,
                borrowed_tables,
            } => {
                let tables = Self::resolve_rabitq_tables(&self.scratch, borrowed_tables)?;
                if let Some(bits) = self.encoding.exrabitq_bits() {
                    page.score_exrabitq_with_prepared(
                        bits,
                        q_norm_sq,
                        tables,
                        cutoff,
                        has_changed,
                        is_changed,
                        visit,
                    )
                } else {
                    page.score_rabitq_with_prepared(
                        q_norm_sq,
                        tables,
                        cutoff,
                        has_changed,
                        is_changed,
                        visit,
                    )
                }
            }
        }
    }

    /// Scores only rows whose bit is set in `eligible_mask` (when `Some`), skipping vector
    /// distance computation for masked-out rows while preserving `is_changed` WAL overlay checks
    /// and `eligible` cluster probe-accounting semantics.
    #[inline]
    pub fn score_page_with_rows_masked<F, V>(
        &mut self,
        page: &OwnedPage,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        eligible_mask: Option<&[u64]>,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let Some(mask) = eligible_mask else {
            return self.score_page_with_rows(page, cutoff, has_changed, is_changed, visit);
        };
        self.validate_page_match(page)?;
        let required_words = validate_eligible_mask(mask, page.pages.len())?;
        match self.state {
            PreparedClusterState::Int8 { query_rel_norm_sq } => page
                .score_int8_with_prepared_masked(
                    self.dimension,
                    query_rel_norm_sq,
                    self.scratch.get_mut(),
                    cutoff,
                    has_changed,
                    is_changed,
                    mask,
                    required_words,
                    visit,
                ),
            PreparedClusterState::OneBit { query_norm_sq } => page
                .score_one_bit_with_prepared_masked(
                    query_norm_sq,
                    &self.scratch.get().one_bit_tables,
                    cutoff,
                    has_changed,
                    is_changed,
                    mask,
                    required_words,
                    visit,
                ),
            PreparedClusterState::RaBitQ {
                q_norm_sq,
                borrowed_tables,
            } => {
                let tables = Self::resolve_rabitq_tables(&self.scratch, borrowed_tables)?;
                if let Some(bits) = self.encoding.exrabitq_bits() {
                    page.score_exrabitq_with_prepared_masked(
                        bits,
                        q_norm_sq,
                        tables,
                        cutoff,
                        has_changed,
                        is_changed,
                        mask,
                        required_words,
                        visit,
                    )
                } else {
                    page.score_rabitq_with_prepared_masked(
                        q_norm_sq,
                        tables,
                        cutoff,
                        has_changed,
                        is_changed,
                        mask,
                        required_words,
                        visit,
                    )
                }
            }
        }
    }

    /// Counts up to `cap` masked-out (`eligible_mask` bit == 0) rows in `page` whose key is not
    /// marked changed by `is_changed`, after validating encoding and dimension against this scorer.
    pub fn count_unmasked_unchanged_up_to<F>(
        &self,
        page: &OwnedPage,
        eligible_mask: &[u64],
        cap: usize,
        is_changed: F,
    ) -> Result<usize>
    where
        F: FnMut(&str) -> bool,
    {
        self.validate_page_match(page)?;
        page.count_unmasked_unchanged_up_to(eligible_mask, cap, is_changed)
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_cluster_state<'a, const RABITQ_BITS: usize>(
    scratch: &mut ClusterScoringScratch<RABITQ_BITS>,
    encoding: Encoding,
    dimension: usize,
    center: Option<&[f64]>,
    metric: Metric,
    query: &[f32],
    prevalidated_query_norm: Option<Option<f64>>,
    q_rot: Option<&[f64]>,
    c_rot: Option<&[f64]>,
    precomputed_q_rel_norm_sq: Option<f64>,
    precomputed_tables: Option<&'a PreparedRaBitQTables<RABITQ_BITS>>,
) -> Result<PreparedClusterState<'a, RABITQ_BITS>> {
    if !encoding.supported(&IndexSchema {
        version: 1,
        dimension,
        metric,
    }) {
        return Err(Error::Invalid(
            "unsupported compact candidate metric".into(),
        ));
    }
    if let Some(center) = center {
        validate_center(center, dimension)?;
    }
    if query.len() != dimension {
        return Err(Error::Invalid(
            "invalid compact candidate query vector".into(),
        ));
    }
    let query_norm = match prevalidated_query_norm {
        Some(norm) => norm,
        None => {
            if query.iter().any(|v| !v.is_finite()) {
                return Err(Error::Invalid(
                    "invalid compact candidate query vector".into(),
                ));
            }
            if metric == Metric::Cosine {
                let norm = l2_norm(query);
                if !norm.is_finite() || norm <= 0.0 {
                    return Err(Error::Invalid(
                        "invalid compact candidate query vector".into(),
                    ));
                }
                Some(norm)
            } else {
                None
            }
        }
    };

    match encoding {
        Encoding::Int8 => {
            let center = center
                .ok_or_else(|| Error::Invalid("Int8 scoring requires cluster center".into()))?;
            scratch.relative.clear();
            scratch
                .relative
                .extend(residual_with_norm(query, center, query_norm));
            scratch.relative_f32.clear();
            let mut query_rel_norm_sq = 0.0_f32;
            let mut rel_f32_valid = true;
            for &value in &scratch.relative {
                let narrow = value as f32;
                if !narrow.is_finite() {
                    rel_f32_valid = false;
                    break;
                }
                scratch.relative_f32.push(narrow);
                query_rel_norm_sq = narrow.mul_add(narrow, query_rel_norm_sq);
            }
            let query_rel_norm_sq =
                (rel_f32_valid && query_rel_norm_sq.is_finite()).then_some(query_rel_norm_sq);
            Ok(PreparedClusterState::Int8 { query_rel_norm_sq })
        }
        Encoding::OneBit => {
            let center = center
                .ok_or_else(|| Error::Invalid("OneBit scoring requires cluster center".into()))?;
            scratch.relative.clear();
            scratch
                .relative
                .extend(residual_with_norm(query, center, query_norm));
            rotate_blocks(&mut scratch.relative);
            let query_norm_sq: f64 = scratch.relative.iter().map(|v| v * v).sum();
            build_one_bit_nibble_tables_into(&scratch.relative, &mut scratch.one_bit_tables);
            Ok(PreparedClusterState::OneBit { query_norm_sq })
        }
        Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4 => {
            let padded_dim = dimension.next_power_of_two();
            let prepared = q_rot
                .zip(c_rot)
                .filter(|(q, c)| q.len() == padded_dim && c.len() == padded_dim);
            if let Some(tables) = precomputed_tables {
                if !tables.matches_padded_dim(padded_dim) {
                    return Err(corrupt("invalid RaBitQ table word stride"));
                }
                let q_norm_sq =
                    resolve_rabitq_q_norm_sq(precomputed_q_rel_norm_sq, center, query, query_norm)?;
                return Ok(PreparedClusterState::RaBitQ {
                    q_norm_sq,
                    borrowed_tables: Some(tables),
                });
            }
            if let Some((qr, cr)) = prepared {
                let q_norm_sq =
                    resolve_rabitq_q_norm_sq(precomputed_q_rel_norm_sq, center, query, query_norm)?;
                prepare_rabitq_scratch_tables(
                    scratch,
                    dimension,
                    padded_dim,
                    Some((qr, cr)),
                    None,
                )?;
                return Ok(PreparedClusterState::RaBitQ {
                    q_norm_sq,
                    borrowed_tables: None,
                });
            }
            let center = center
                .ok_or_else(|| Error::Invalid("RaBitQ scoring requires cluster center".into()))?;
            scratch.relative.clear();
            scratch
                .relative
                .extend(residual_with_norm(query, center, query_norm));
            let q_norm_sq = precomputed_q_rel_norm_sq
                .filter(|v| v.is_finite())
                .unwrap_or_else(|| scratch.relative.iter().map(|v| v * v).sum());
            let rotated = rabitq::rotate(dimension, &scratch.relative)?;
            prepare_rabitq_scratch_tables(scratch, dimension, padded_dim, None, Some(&rotated))?;
            Ok(PreparedClusterState::RaBitQ {
                q_norm_sq,
                borrowed_tables: None,
            })
        }
    }
}

fn resolve_rabitq_q_norm_sq(
    precomputed_q_rel_norm_sq: Option<f64>,
    center: Option<&[f64]>,
    query: &[f32],
    query_norm: Option<f64>,
) -> Result<f64> {
    match precomputed_q_rel_norm_sq {
        Some(norm_sq) if norm_sq.is_finite() => Ok(norm_sq),
        _ => {
            let center = center.ok_or_else(|| {
                Error::Invalid("RaBitQ scoring requires center or precomputed distance".into())
            })?;
            Ok(residual_with_norm(query, center, query_norm)
                .map(|v| v * v)
                .sum())
        }
    }
}

fn prepare_rabitq_scratch_tables<const RABITQ_BITS: usize>(
    scratch: &mut ClusterScoringScratch<RABITQ_BITS>,
    dimension: usize,
    padded_dim: usize,
    pair: Option<(&[f64], &[f64])>,
    rotated: Option<&[f64]>,
) -> Result<()> {
    if let Some(tables) = scratch.rabitq_tables.as_deref_mut() {
        if tables.fill_rotated_pair_with_scratch(
            dimension,
            padded_dim,
            pair,
            rotated,
            &mut scratch.rabitq_scratch,
        )? {
            return Ok(());
        }
        return Err(Error::Invalid("invalid RaBitQ rotated dimensions".into()));
    }
    let built = if PreparedRaBitQTables::<RABITQ_BITS>::use_bitplanes(padded_dim) {
        let mut tables = PreparedRaBitQTables::<RABITQ_BITS>::boxed_empty_bitplane();
        if !tables.fill_rotated_pair_with_scratch(
            dimension,
            padded_dim,
            pair,
            rotated,
            &mut scratch.rabitq_scratch,
        )? {
            return Err(Error::Invalid("invalid RaBitQ rotated dimensions".into()));
        }
        tables
    } else {
        let tables =
            PreparedRaBitQTables::<RABITQ_BITS>::from_rotated_pair(padded_dim, pair, rotated)?
                .ok_or_else(|| Error::Invalid("invalid RaBitQ rotated dimensions".into()))?;
        Box::new(tables)
    };
    scratch.rabitq_tables = Some(built);
    Ok(())
}

/// Pre-decoded and pre-validated immutable compact candidate page for warm cache reuse.
/// Eliminates per-query wire decoding, key validation, and per-row floating-point division.
pub struct OwnedPage {
    encoding: Encoding,
    dimension: usize,
    scales: Vec<f64>,
    scales_f32: Option<Vec<f32>>,
    pages: Vec<u32>,
    sequences: Vec<u64>,
    keys_buf: String,
    key_offsets: Vec<u32>,
    codes_buf: Vec<u8>,
    code_stride: usize,
    codes_u64: Vec<u64>,
    word_stride: usize,
    row_popcnt: Vec<u16>,
    row_weighted_popcnt: Vec<u32>,
    int8_row_norm_sq: Vec<f32>,
    row_norm_sq: Vec<f64>,
    row_neg_two_scale: Vec<f64>,
    max_ordinal: u32,
    max_sequence: u64,
}

impl OwnedPage {
    /// Heap buffer bytes retained by this decoded page, excluding `size_of::<Self>()`.
    pub fn heap_bytes(&self) -> usize {
        self.scales
            .capacity()
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(self.scales_f32.as_ref().map_or(0, |s| {
                s.capacity().saturating_mul(std::mem::size_of::<f32>())
            }))
            .saturating_add(
                self.pages
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.sequences
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(self.keys_buf.capacity())
            .saturating_add(
                self.key_offsets
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(self.codes_buf.capacity())
            .saturating_add(
                self.codes_u64
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(
                self.row_popcnt
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u16>()),
            )
            .saturating_add(
                self.row_weighted_popcnt
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.int8_row_norm_sq
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
            .saturating_add(
                self.row_norm_sq
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                self.row_neg_two_scale
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
    }

    /// Total struct and heap buffer bytes retained by this decoded page.
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(self.heap_bytes())
    }
}

fn exact_decoded_key_bytes(wire_rest_len: usize, count: usize, code_bytes: usize) -> usize {
    wire_rest_len.saturating_sub(count.saturating_mul(IDENTITY_BYTES.saturating_add(code_bytes)))
}

/// Conservatively estimates heap buffer bytes an `OwnedPage` will allocate if decoded from `payload`,
/// excluding `size_of::<OwnedPage>()`.
pub fn estimate_decoded_heap_bytes(payload: &[u8], encoding: Encoding, dimension: usize) -> usize {
    let Ok(header) = parse_header(payload, encoding, dimension) else {
        return payload.len().saturating_mul(4);
    };
    let count = header.count;
    let code_stride = match encoding {
        Encoding::Int8 => dimension,
        Encoding::OneBit => dimension.div_ceil(8),
        Encoding::RaBitQ => dimension.next_power_of_two().div_ceil(8),
        Encoding::ExRaBitQ2 => exrabitq::ExRaBitQBits::TwoBit
            .payload_bytes(dimension)
            .unwrap_or(0),
        Encoding::ExRaBitQ4 => exrabitq::ExRaBitQBits::FourBit
            .payload_bytes(dimension)
            .unwrap_or(0),
    };
    let planes_per_row = match encoding {
        Encoding::RaBitQ => 1,
        Encoding::ExRaBitQ2 => 2,
        Encoding::ExRaBitQ4 => 4,
        Encoding::Int8 | Encoding::OneBit => 0,
    };
    let word_stride = if planes_per_row > 0 {
        dimension.next_power_of_two().div_ceil(64) * planes_per_row
    } else {
        0
    };
    let scale_bytes = header
        .scales
        .len()
        .saturating_mul(std::mem::size_of::<f64>())
        .saturating_add(
            header
                .scales_f32
                .as_ref()
                .map_or(0, |s| s.len().saturating_mul(std::mem::size_of::<f32>())),
        );
    let per_row_meta =
        std::mem::size_of::<u32>() + std::mem::size_of::<u64>() + std::mem::size_of::<u32>();
    let key_offset_bytes = count
        .saturating_add(1)
        .saturating_mul(std::mem::size_of::<u32>());
    let keys_buf_cap = exact_decoded_key_bytes(header.rest.len(), count, header.code_bytes);
    let codes_bytes = if planes_per_row > 0 {
        count
            .saturating_mul(word_stride)
            .saturating_mul(std::mem::size_of::<u64>())
            .saturating_add(
                count
                    .saturating_mul(planes_per_row)
                    .saturating_mul(std::mem::size_of::<u16>()),
            )
            .saturating_add(
                if matches!(encoding, Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4) {
                    count.saturating_mul(std::mem::size_of::<u32>())
                } else {
                    0
                },
            )
            .saturating_add(count.saturating_mul(std::mem::size_of::<f64>() * 2))
    } else if encoding == Encoding::OneBit {
        count
            .saturating_mul(code_stride)
            .saturating_add(count.saturating_mul(std::mem::size_of::<f64>() * 2))
    } else {
        count
            .saturating_mul(code_stride)
            .saturating_add(count.saturating_mul(std::mem::size_of::<f32>()))
    };
    scale_bytes
        .saturating_add(count.saturating_mul(per_row_meta))
        .saturating_add(key_offset_bytes)
        .saturating_add(keys_buf_cap)
        .saturating_add(codes_bytes)
}

/// Conservatively estimates the total struct and heap bytes an `OwnedPage` will allocate if decoded from `payload`.
pub fn estimate_decoded_bytes(payload: &[u8], encoding: Encoding, dimension: usize) -> usize {
    std::mem::size_of::<OwnedPage>()
        .saturating_add(estimate_decoded_heap_bytes(payload, encoding, dimension))
}

fn pack_bitplane_into_words(
    plane: &[u8],
    codes_u64: &mut Vec<u64>,
    row_popcnt: &mut Vec<u16>,
) -> u16 {
    let mut popcnt = 0_u32;
    let mut chunks = plane.chunks_exact(8);
    for chunk in chunks.by_ref() {
        let word = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
        popcnt += word.count_ones();
        codes_u64.push(word);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0_u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        let word = u64::from_le_bytes(buf);
        popcnt += word.count_ones();
        codes_u64.push(word);
    }
    let pop = popcnt as u16;
    row_popcnt.push(pop);
    pop
}

/// Decodes and validates a compact candidate payload once into a flat cacheable [`OwnedPage`].
pub fn decode_owned(payload: &[u8], encoding: Encoding, dimension: usize) -> Result<OwnedPage> {
    let header = parse_header(payload, encoding, dimension)?;
    let mut rest = header.rest;
    let count = header.count;
    let code_stride = match encoding {
        Encoding::Int8 => dimension,
        Encoding::OneBit => dimension.div_ceil(8),
        Encoding::RaBitQ => dimension.next_power_of_two().div_ceil(8),
        Encoding::ExRaBitQ2 => exrabitq::ExRaBitQBits::TwoBit.payload_bytes(dimension)?,
        Encoding::ExRaBitQ4 => exrabitq::ExRaBitQBits::FourBit.payload_bytes(dimension)?,
    };
    let planes_per_row = match encoding {
        Encoding::RaBitQ => 1,
        Encoding::ExRaBitQ2 => 2,
        Encoding::ExRaBitQ4 => 4,
        Encoding::Int8 | Encoding::OneBit => 0,
    };
    let word_stride = if planes_per_row > 0 {
        dimension.next_power_of_two().div_ceil(64) * planes_per_row
    } else {
        0
    };
    let sqrt_padded_dim = if encoding == Encoding::RaBitQ {
        (dimension.next_power_of_two() as f64).sqrt()
    } else {
        1.0
    };

    let exact_key_bytes = exact_decoded_key_bytes(rest.len(), count, header.code_bytes);
    let mut pages = Vec::with_capacity(count);
    let mut sequences = Vec::with_capacity(count);
    let mut keys_buf = String::with_capacity(exact_key_bytes);
    let mut key_offsets = Vec::with_capacity(count + 1);
    key_offsets.push(0);
    let mut codes_buf = if planes_per_row > 0 {
        Vec::new()
    } else {
        Vec::with_capacity(count * code_stride)
    };
    let mut codes_u64 = if planes_per_row > 0 {
        Vec::with_capacity(count * word_stride)
    } else {
        Vec::new()
    };
    let mut row_popcnt = if planes_per_row > 0 {
        Vec::with_capacity(count * planes_per_row)
    } else {
        Vec::new()
    };
    let mut row_weighted_popcnt = if matches!(encoding, Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4) {
        Vec::with_capacity(count)
    } else {
        Vec::new()
    };
    let mut int8_row_norm_sq = if encoding == Encoding::Int8 {
        Vec::with_capacity(count)
    } else {
        Vec::new()
    };
    let (mut row_norm_sq, mut row_neg_two_scale) =
        if planes_per_row > 0 || encoding == Encoding::OneBit {
            (Vec::with_capacity(count), Vec::with_capacity(count))
        } else {
            (Vec::new(), Vec::new())
        };
    let mut max_ordinal = 0_u32;
    let mut max_sequence = 0_u64;

    for _ in 0..count {
        let (page, sequence, key, code) =
            parse_next_row(&mut rest, encoding, dimension, header.code_bytes)?;
        max_ordinal = max_ordinal.max(page);
        max_sequence = max_sequence.max(sequence);
        pages.push(page);
        sequences.push(sequence);
        keys_buf.push_str(key);
        let next_offset = u32::try_from(keys_buf.len())
            .map_err(|_| corrupt("compact candidate keys buffer overflow"))?;
        key_offsets.push(next_offset);

        match encoding {
            Encoding::Int8 => {
                codes_buf.extend_from_slice(code);
                int8_row_norm_sq.push(int8_row_norm_sq_f32(code, &header.scales));
            }
            Encoding::OneBit => {
                let mut numbers = code;
                let norm_squared = numbers.get_f64_le();
                let correction = numbers.get_f64_le();
                codes_buf.extend_from_slice(numbers);
                row_norm_sq.push(norm_squared);
                row_neg_two_scale.push(-2.0 * correction);
            }
            Encoding::RaBitQ => {
                let mut numbers = code;
                let norm = numbers.get_f32_le();
                let inner_corr = numbers.get_f32_le();
                let _ = pack_bitplane_into_words(numbers, &mut codes_u64, &mut row_popcnt);
                let norm_f64 = f64::from(norm);
                row_norm_sq.push(norm_f64 * norm_f64);
                let neg_two_scale = if norm == 0.0 || inner_corr == 0.0 {
                    0.0
                } else {
                    -2.0 * norm_f64 / (f64::from(inner_corr) * sqrt_padded_dim)
                };
                row_neg_two_scale.push(neg_two_scale);
            }
            Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4 => {
                let parts = exrabitq::decode_exrabitq_code_parts(dimension, code)
                    .map_err(|_| corrupt("invalid compact candidate residual"))?;
                let total_bits = parts.bits.total_bits();
                let mut weighted_popcnt = 0_u32;
                for (b, plane) in parts.planes.chunks_exact(parts.plane_bytes).enumerate() {
                    let pop = pack_bitplane_into_words(plane, &mut codes_u64, &mut row_popcnt);
                    weighted_popcnt += u32::from(pop) << (total_bits - 1 - b);
                }
                row_weighted_popcnt.push(weighted_popcnt);
                if parts.norm == 0.0 || parts.dot_scale == 0.0 {
                    row_norm_sq.push(0.0);
                    row_neg_two_scale.push(0.0);
                } else {
                    let norm_f64 = f64::from(parts.norm);
                    row_norm_sq.push(norm_f64 * norm_f64);
                    row_neg_two_scale.push(-2.0 * f64::from(parts.dot_scale));
                }
            }
        }
    }
    if !rest.is_empty() {
        return Err(corrupt("trailing compact candidate bytes"));
    }
    debug_assert_eq!(keys_buf.len(), exact_key_bytes);

    Ok(OwnedPage {
        encoding,
        dimension,
        scales: header.scales,
        scales_f32: header.scales_f32,
        pages,
        sequences,
        keys_buf,
        key_offsets,
        codes_buf,
        code_stride,
        codes_u64,
        word_stride,
        row_popcnt,
        row_weighted_popcnt,
        int8_row_norm_sq,
        row_norm_sq,
        row_neg_two_scale,
        max_ordinal,
        max_sequence,
    })
}

impl Page<'_> {
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Per-row encoded vector operands consumed by scoring, including one-bit row coefficients.
    pub fn scored_code_bytes(&self) -> usize {
        self.rows.len() * self.encoding.code_bytes(self.dimension)
    }

    pub fn rows(&self) -> impl Iterator<Item = (u32, u64, &str)> {
        self.rows
            .iter()
            .map(|row| (row.page, row.sequence, row.key))
    }

    /// Counts up to `cap` masked-out (`eligible_mask` bit == 0) rows in this page whose key is
    /// not marked changed by `is_changed`.
    pub fn count_unmasked_unchanged_up_to<F>(
        &self,
        eligible_mask: &[u64],
        cap: usize,
        mut is_changed: F,
    ) -> Result<usize>
    where
        F: FnMut(&str) -> bool,
    {
        let count = self.rows.len();
        let required_words = validate_eligible_mask(eligible_mask, count)?;
        Ok(count_unmasked_unchanged_words(
            eligible_mask,
            count,
            required_words,
            cap,
            |idx| !is_changed(self.rows[idx].key),
        ))
    }

    pub fn count_scored_rows<F>(
        &self,
        eligible_mask: Option<&[u64]>,
        mut is_excluded: F,
    ) -> Result<usize>
    where
        F: FnMut(&str) -> bool,
    {
        let count = self.rows.len();
        let mut scored = 0usize;
        if let Some(mask) = eligible_mask {
            let required_words = validate_eligible_mask(mask, count)?;
            for_each_masked_row(mask, count, required_words, |i| {
                if !is_excluded(self.rows[i].key) {
                    scored += 1;
                }
                Ok(())
            })?;
        } else {
            for row in &self.rows {
                if !is_excluded(row.key) {
                    scored += 1;
                }
            }
        }
        Ok(scored)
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
        self.score_with_metric_rows(center, metric, query, |_, page, sequence, key, distance| {
            visit(page, sequence, key, distance);
        })
    }

    fn prepare_metric_relative(
        &self,
        center: &[f64],
        metric: Metric,
        query: &[f32],
    ) -> Result<Vec<f64>> {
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
        Ok(residual_with_norm(query, center, query_norm).collect())
    }

    fn prepare_int8_fast_inputs(&self, relative: &[f64]) -> Option<(Vec<f32>, f32)> {
        self.scales_f32
            .as_deref()
            .zip(to_f32_slice(relative))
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
            })
    }

    /// Scores one borrowed `OneBit` candidate row, clamping via
    /// `checked_non_negative_distance` (`>= 0.0`) before comparing against any caller cutoff
    /// so negative cutoffs are uniformly skipped, matching unmasked `score_one_bit_with_prepared`.
    #[inline(always)]
    fn score_one_bit_row(
        mut code: &[u8],
        query_norm: f64,
        nibble_tables: &[([f64; 16], [f64; 16])],
    ) -> Result<f64> {
        let norm_squared = code.get_f64_le();
        let correction = code.get_f64_le();
        let dot = one_bit_nibble_dot(code, nibble_tables);
        // Cancellation of finite terms can produce a tiny negative
        // approximation for a source equal to the query.
        checked_non_negative_distance(norm_squared + query_norm - 2.0 * correction * dot)
    }

    #[inline(always)]
    fn score_rabitq_row(
        mut code: &[u8],
        q_norm_sq: f64,
        nibble_tables: &rabitq::NibbleTables,
    ) -> Result<f64> {
        let norm = code.get_f32_le();
        let inner_corr = code.get_f32_le();
        let distance =
            nibble_tables.estimate_squared_distance(q_norm_sq, code, norm, inner_corr)?;
        if !distance.is_finite() {
            return Err(corrupt("invalid compact candidate score"));
        }
        Ok(distance)
    }

    /// Scores only rows whose bit is set in `eligible_mask` (when `Some`), skipping vector
    /// distance computation for masked-out rows while preserving exact score semantics.
    pub fn score_with_metric_rows_masked(
        &self,
        center: &[f64],
        metric: Metric,
        query: &[f32],
        eligible_mask: Option<&[u64]>,
        mut visit: impl FnMut(u32, u32, u64, &str, f64),
    ) -> Result<()> {
        let Some(mask) = eligible_mask else {
            return self.score_with_metric_rows(center, metric, query, visit);
        };
        let mut relative = self.prepare_metric_relative(center, metric, query)?;
        let required_words = validate_eligible_mask(mask, self.rows.len())?;
        if !mask_has_any_bit(mask, self.rows.len(), required_words) {
            return Ok(());
        }
        match self.encoding {
            Encoding::Int8 => match self.prepare_int8_fast_inputs(&relative) {
                Some((scaled_query, query_rel_norm_sq)) => {
                    for_each_masked_row(mask, self.rows.len(), required_words, |row_idx| {
                        let row = &self.rows[row_idx];
                        let distance = int8_fast_or_f64_row_distance(
                            row.code,
                            row.row_norm_sq,
                            query_rel_norm_sq,
                            &scaled_query,
                            &self.scales,
                            &relative,
                        );
                        visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                        Ok(())
                    })?;
                }
                None => {
                    for_each_masked_row(mask, self.rows.len(), required_words, |row_idx| {
                        let row = &self.rows[row_idx];
                        let distance = score_int8_f64_row(row.code, &self.scales, &relative);
                        visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                        Ok(())
                    })?;
                }
            },
            Encoding::OneBit => {
                rotate_blocks(&mut relative);
                let query_norm: f64 = relative.iter().map(|v| v * v).sum();
                let nibble_tables = build_one_bit_nibble_tables(&relative);
                for_each_masked_row(mask, self.rows.len(), required_words, |row_idx| {
                    let row = &self.rows[row_idx];
                    let distance = Self::score_one_bit_row(row.code, query_norm, &nibble_tables)?;
                    visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                    Ok(())
                })?;
            }
            Encoding::RaBitQ => {
                let q_rot = rabitq::rotate(self.dimension, &relative)?;
                let q_norm_sq: f64 = relative.iter().map(|v| v * v).sum();
                let nibble_tables = rabitq::NibbleTables::from_rotated(&q_rot)?;
                for_each_masked_row(mask, self.rows.len(), required_words, |row_idx| {
                    let row = &self.rows[row_idx];
                    let distance = Self::score_rabitq_row(row.code, q_norm_sq, &nibble_tables)?;
                    visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                    Ok(())
                })?;
            }
            Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4 => {
                let prepared =
                    exrabitq::PreparedExRaBitQQuery::from_residual(self.dimension, &relative)?;
                for_each_masked_row(mask, self.rows.len(), required_words, |row_idx| {
                    let row = &self.rows[row_idx];
                    let parts = exrabitq::decode_exrabitq_code_parts(self.dimension, row.code)?;
                    let distance = prepared.estimate_squared_distance_parts(&parts)?;
                    if !distance.is_finite() {
                        return Err(corrupt("invalid compact candidate score"));
                    }
                    visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    /// Scores all rows on this borrowed page against `(center, metric, query)`, passing
    /// `(row_in_page, page_ordinal, sequence, key, distance)` to `visit`.
    pub fn score_with_metric_rows(
        &self,
        center: &[f64],
        metric: Metric,
        query: &[f32],
        mut visit: impl FnMut(u32, u32, u64, &str, f64),
    ) -> Result<()> {
        let mut relative = self.prepare_metric_relative(center, metric, query)?;
        match self.encoding {
            Encoding::Int8 => match self.prepare_int8_fast_inputs(&relative) {
                Some((scaled_query, query_rel_norm_sq)) => {
                    for (row_idx, row) in self.rows.iter().enumerate() {
                        let distance = int8_fast_or_f64_row_distance(
                            row.code,
                            row.row_norm_sq,
                            query_rel_norm_sq,
                            &scaled_query,
                            &self.scales,
                            &relative,
                        );
                        visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                    }
                }
                None => {
                    for (row_idx, row) in self.rows.iter().enumerate() {
                        let distance = score_int8_f64_row(row.code, &self.scales, &relative);
                        visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                    }
                }
            },
            Encoding::OneBit => {
                rotate_blocks(&mut relative);
                let query_norm: f64 = relative.iter().map(|v| v * v).sum();
                let nibble_tables = build_one_bit_nibble_tables(&relative);
                for (row_idx, row) in self.rows.iter().enumerate() {
                    let distance = Self::score_one_bit_row(row.code, query_norm, &nibble_tables)?;
                    visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                }
            }
            Encoding::RaBitQ => {
                let q_rot = rabitq::rotate(self.dimension, &relative)?;
                let q_norm_sq: f64 = relative.iter().map(|v| v * v).sum();
                let nibble_tables = rabitq::NibbleTables::from_rotated(&q_rot)?;
                for (row_idx, row) in self.rows.iter().enumerate() {
                    let distance = Self::score_rabitq_row(row.code, q_norm_sq, &nibble_tables)?;
                    visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                }
            }
            Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4 => {
                let prepared =
                    exrabitq::PreparedExRaBitQQuery::from_residual(self.dimension, &relative)?;
                let mut parts = Vec::with_capacity(self.rows.len());
                for row in &self.rows {
                    parts.push(exrabitq::decode_exrabitq_code_parts(
                        self.dimension,
                        row.code,
                    )?);
                }
                let distances = exrabitq::score_exrabitq_parts_batch(&prepared, &parts)?;
                for (row_idx, (row, distance)) in self.rows.iter().zip(distances).enumerate() {
                    if !distance.is_finite() {
                        return Err(corrupt("invalid compact candidate score"));
                    }
                    visit(row_idx as u32, row.page, row.sequence, row.key, distance);
                }
            }
        }
        Ok(())
    }
}

impl OwnedPage {
    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn max_ordinal(&self) -> u32 {
        self.max_ordinal
    }

    pub fn max_sequence(&self) -> u64 {
        self.max_sequence
    }

    #[inline]
    pub fn row_key(&self, index: usize) -> &str {
        let start = self.key_offsets[index] as usize;
        let end = self.key_offsets[index + 1] as usize;
        &self.keys_buf[start..end]
    }

    pub fn score_with_metric(
        &self,
        center: &[f64],
        metric: Metric,
        query: &[f32],
        visit: impl FnMut(u32, u64, &str, f64),
    ) -> Result<()> {
        self.score_with_metric_prepared(center, metric, query, None, None, visit)
    }

    /// Scores all rows against `(center, query)`, optionally reusing pre-rotated `(q_rot, c_rot)`
    /// (`R(query_unit)` and `R(center)`) under `Encoding::RaBitQ` to skip redundant `O(D log D)` FWHT.
    pub fn score_with_metric_prepared(
        &self,
        center: &[f64],
        metric: Metric,
        query: &[f32],
        q_rot: Option<&[f64]>,
        c_rot: Option<&[f64]>,
        mut visit: impl FnMut(u32, u64, &str, f64),
    ) -> Result<()> {
        let mut cutoff = f64::INFINITY;
        self.score_with_threshold_prepared::<0, _, _>(
            Some(center),
            metric,
            query,
            q_rot,
            c_rot,
            None,
            &mut cutoff,
            false,
            |_| false,
            |ordinal, sequence, key, distance, _| visit(ordinal, sequence, key, distance),
        )?;
        Ok(())
    }

    /// Scores all rows with threshold-first early skipping and optional precomputed cluster
    /// distance (`precomputed_q_rel_norm_sq`). When `center` is `None`, `(q_rot, c_rot, precomputed_q_rel_norm_sq)`
    /// must be provided for `Encoding::RaBitQ` to avoid cloning cluster centers across worker threads.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn score_with_threshold_prepared<const RABITQ_BITS: usize, F, V>(
        &self,
        center: Option<&[f64]>,
        metric: Metric,
        query: &[f32],
        q_rot: Option<&[f64]>,
        c_rot: Option<&[f64]>,
        precomputed_q_rel_norm_sq: Option<f64>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u64, &str, f64, &mut f64),
    {
        self.score_with_threshold_prepared_with_tables::<RABITQ_BITS, F, V>(
            center,
            metric,
            query,
            None,
            q_rot,
            c_rot,
            precomputed_q_rel_norm_sq,
            None,
            cutoff,
            has_changed,
            is_changed,
            visit,
        )
    }

    /// Variant of [`Self::score_with_threshold_prepared`] accepting pre-validated query norm state
    /// (`Some(Some(norm))` for Cosine, `Some(None)` for Euclidean) and prebuilt cluster RaBitQ tables.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn score_with_threshold_prepared_with_tables<const RABITQ_BITS: usize, F, V>(
        &self,
        center: Option<&[f64]>,
        metric: Metric,
        query: &[f32],
        prevalidated_query_norm: Option<Option<f64>>,
        q_rot: Option<&[f64]>,
        c_rot: Option<&[f64]>,
        precomputed_q_rel_norm_sq: Option<f64>,
        precomputed_tables: Option<&PreparedRaBitQTables<RABITQ_BITS>>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u64, &str, f64, &mut f64),
    {
        self.score_with_threshold_prepared_with_rows::<RABITQ_BITS, F, _>(
            center,
            metric,
            query,
            prevalidated_query_norm,
            q_rot,
            c_rot,
            precomputed_q_rel_norm_sq,
            precomputed_tables,
            cutoff,
            has_changed,
            is_changed,
            |_, ordinal, sequence, key, distance, cutoff| {
                visit(ordinal, sequence, key, distance, cutoff);
            },
        )
    }

    /// Variant of [`Self::score_with_threshold_prepared_with_tables`] passing the 0-based
    /// `row_in_page` index to `visit` before `(ordinal, sequence, key, distance, cutoff)`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn score_with_threshold_prepared_with_rows<const RABITQ_BITS: usize, F, V>(
        &self,
        center: Option<&[f64]>,
        metric: Metric,
        query: &[f32],
        prevalidated_query_norm: Option<Option<f64>>,
        q_rot: Option<&[f64]>,
        c_rot: Option<&[f64]>,
        precomputed_q_rel_norm_sq: Option<f64>,
        precomputed_tables: Option<&PreparedRaBitQTables<RABITQ_BITS>>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let mut scorer = PreparedClusterScorer::<RABITQ_BITS>::new(
            self.encoding,
            self.dimension,
            center,
            metric,
            query,
            prevalidated_query_norm,
            q_rot,
            c_rot,
            precomputed_q_rel_norm_sq,
            precomputed_tables,
        )?;
        scorer.score_page_with_rows(self, cutoff, has_changed, is_changed, visit)
    }

    /// Counts up to `cap` masked-out (`eligible_mask` bit == 0) rows in this page whose key is
    /// not marked changed by `is_changed`.
    pub fn count_unmasked_unchanged_up_to<F>(
        &self,
        eligible_mask: &[u64],
        cap: usize,
        mut is_changed: F,
    ) -> Result<usize>
    where
        F: FnMut(&str) -> bool,
    {
        let count = self.pages.len();
        let required_words = validate_eligible_mask(eligible_mask, count)?;
        Ok(count_unmasked_unchanged_words(
            eligible_mask,
            count,
            required_words,
            cap,
            |idx| !is_changed(self.row_key(idx)),
        ))
    }

    pub fn count_scored_rows<F>(
        &self,
        eligible_mask: Option<&[u64]>,
        mut is_excluded: F,
    ) -> Result<usize>
    where
        F: FnMut(&str) -> bool,
    {
        let count = self.pages.len();
        let mut scored = 0usize;
        if let Some(mask) = eligible_mask {
            let required_words = validate_eligible_mask(mask, count)?;
            for_each_masked_row(mask, count, required_words, |i| {
                if !is_excluded(self.row_key(i)) {
                    scored += 1;
                }
                Ok(())
            })?;
        } else {
            for i in 0..count {
                if !is_excluded(self.row_key(i)) {
                    scored += 1;
                }
            }
        }
        Ok(scored)
    }

    #[inline]
    fn any_unmasked_unchanged<F>(
        &self,
        mask: &[u64],
        count: usize,
        required_words: usize,
        is_changed: &mut F,
    ) -> bool
    where
        F: FnMut(&str) -> bool,
    {
        count_unmasked_unchanged_words(mask, count, required_words, 1, |idx| {
            !is_changed(self.row_key(idx))
        }) > 0
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn emit_row<F, V>(
        &self,
        idx: usize,
        distance: f64,
        cutoff: &mut f64,
        eligible: &mut bool,
        has_changed: bool,
        is_changed: &mut F,
        visit: &mut V,
    ) where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        if distance <= *cutoff {
            let key = self.row_key(idx);
            if has_changed && is_changed(key) {
                return;
            }
            *eligible = true;
            visit(
                idx as u32,
                self.pages[idx],
                self.sequences[idx],
                key,
                distance,
                cutoff,
            );
        } else if !*eligible && has_changed {
            let key = self.row_key(idx);
            if !is_changed(key) {
                *eligible = true;
            }
        }
    }

    #[inline(always)]
    fn prepare_int8_fast_query<const RABITQ_BITS: usize>(
        &self,
        dimension: usize,
        query_rel_norm_sq: Option<f32>,
        scratch: &mut ClusterScoringScratch<RABITQ_BITS>,
    ) -> Option<f32> {
        match (self.scales_f32.as_deref(), query_rel_norm_sq) {
            (Some(scales_f32), Some(q_norm_sq)) if scales_f32.len() == dimension => {
                scratch.scaled_query.clear();
                let mut all_finite = true;
                for (&s, &r) in scales_f32.iter().zip(&scratch.relative_f32) {
                    let sq = s * r;
                    if !sq.is_finite() {
                        all_finite = false;
                        break;
                    }
                    scratch.scaled_query.push(sq);
                }
                all_finite.then_some(q_norm_sq)
            }
            _ => None,
        }
    }

    #[inline(always)]
    fn score_int8_fast_row(
        &self,
        idx: usize,
        query_rel_norm_sq: f32,
        scaled_query: &[f32],
        relative: &[f64],
    ) -> f64 {
        let code = &self.codes_buf[idx * self.code_stride..(idx + 1) * self.code_stride];
        int8_fast_or_f64_row_distance(
            code,
            self.int8_row_norm_sq[idx],
            query_rel_norm_sq,
            scaled_query,
            &self.scales,
            relative,
        )
    }

    #[inline(always)]
    fn score_int8_f64_row_at(&self, idx: usize, relative: &[f64]) -> f64 {
        let code = &self.codes_buf[idx * self.code_stride..(idx + 1) * self.code_stride];
        score_int8_f64_row(code, &self.scales, relative)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_int8_with_prepared<const RABITQ_BITS: usize, F, V>(
        &self,
        dimension: usize,
        query_rel_norm_sq: Option<f32>,
        scratch: &mut ClusterScoringScratch<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        mut is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let count = self.pages.len();
        let mut eligible = !has_changed && count > 0;
        match self.prepare_int8_fast_query(dimension, query_rel_norm_sq, scratch) {
            Some(query_rel_norm_sq) => {
                for i in 0..count {
                    let distance = self.score_int8_fast_row(
                        i,
                        query_rel_norm_sq,
                        &scratch.scaled_query,
                        &scratch.relative,
                    );
                    self.emit_row(
                        i,
                        distance,
                        cutoff,
                        &mut eligible,
                        has_changed,
                        &mut is_changed,
                        &mut visit,
                    );
                }
            }
            None => {
                for i in 0..count {
                    let distance = self.score_int8_f64_row_at(i, &scratch.relative);
                    self.emit_row(
                        i,
                        distance,
                        cutoff,
                        &mut eligible,
                        has_changed,
                        &mut is_changed,
                        &mut visit,
                    );
                }
            }
        }
        Ok(eligible)
    }

    /// Scores one owned `OneBit` candidate row, clamping via
    /// `checked_non_negative_distance` (`>= 0.0`) before comparing against `cutoff` in
    /// `emit_row` or `score_masked_rows` so negative cutoffs are uniformly skipped, matching
    /// unmasked `score_one_bit_with_prepared`.
    #[inline(always)]
    fn score_one_bit_owned_row(
        &self,
        idx: usize,
        query_norm_sq: f64,
        nibble_tables: &[([f64; 16], [f64; 16])],
    ) -> Result<f64> {
        let code = &self.codes_buf[idx * self.code_stride..(idx + 1) * self.code_stride];
        let dot = one_bit_nibble_dot(code, nibble_tables);
        checked_non_negative_distance(
            self.row_norm_sq[idx] + query_norm_sq + self.row_neg_two_scale[idx] * dot,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_one_bit_with_prepared<F, V>(
        &self,
        query_norm_sq: f64,
        nibble_tables: &[([f64; 16], [f64; 16])],
        cutoff: &mut f64,
        has_changed: bool,
        mut is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let count = self.pages.len();
        let mut eligible = !has_changed && count > 0;
        for i in 0..count {
            let distance = self.score_one_bit_owned_row(i, query_norm_sq, nibble_tables)?;
            self.emit_row(
                i,
                distance,
                cutoff,
                &mut eligible,
                has_changed,
                &mut is_changed,
                &mut visit,
            );
        }
        Ok(eligible)
    }

    #[inline]
    fn validate_rabitq_layout(&self, count: usize) -> Result<(usize, usize)> {
        let stride = self.word_stride;
        let expected_words = count
            .checked_mul(stride)
            .ok_or_else(|| corrupt("compact candidate word buffer overflow"))?;
        if stride == 0
            || stride > rabitq::MAX_WORDS
            || self.codes_u64.len() < expected_words
            || self.row_popcnt.len() < count
            || self.row_norm_sq.len() < count
            || self.row_neg_two_scale.len() < count
            || self.pages.len() < count
            || self.sequences.len() < count
        {
            return Err(corrupt("invalid compact candidate RaBitQ layout"));
        }
        Ok((stride, expected_words))
    }

    #[inline]
    fn score_rabitq_with_prepared<const RABITQ_BITS: usize, F, V>(
        &self,
        q_norm_sq: f64,
        kernel: &PreparedRaBitQTables<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let count = self.pages.len();
        if count == 0 {
            return Ok(false);
        }
        let (stride, expected_words) = self.validate_rabitq_layout(count)?;
        match kernel {
            PreparedRaBitQTables::BitPlane(tables) => self.score_rabitq_bitplane(
                count,
                stride,
                expected_words,
                q_norm_sq,
                tables,
                cutoff,
                has_changed,
                is_changed,
                visit,
            ),
            PreparedRaBitQTables::NibbleF32(tables) => self.score_rabitq_nibble_f32(
                count,
                stride,
                expected_words,
                q_norm_sq,
                tables,
                cutoff,
                has_changed,
                is_changed,
                visit,
            ),
            PreparedRaBitQTables::FallbackF64(tables_f64) => self.score_rabitq_fallback_f64(
                count,
                stride,
                expected_words,
                q_norm_sq,
                tables_f64,
                cutoff,
                has_changed,
                is_changed,
                visit,
            ),
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn score_rabitq_bitplane_row<const RABITQ_BITS: usize>(
        tables: &rabitq::BitPlaneTables<RABITQ_BITS>,
        code_row: &[u64],
        pop: u16,
        norm_sq: f64,
        nts: f64,
        q_norm_sq: f64,
        abs_q_norm_sq: f64,
        active_cutoff: f64,
    ) -> Result<Option<f64>> {
        let split = RABITQ_BITS / 2;
        let base_dist = norm_sq + q_norm_sq;
        let dot = if split > 0 && active_cutoff.is_finite() {
            let top_ip = tables.ip_range(code_row, split, RABITQ_BITS);
            let (_, pruned) = rabitq_bitplane_bound_pruned(
                tables,
                top_ip,
                split,
                pop,
                norm_sq,
                nts,
                q_norm_sq,
                abs_q_norm_sq,
                active_cutoff,
            );
            if pruned {
                return Ok(None);
            }
            let low_ip = tables.ip_range(code_row, 0, split);
            tables.dot_from_ip(pop, top_ip + low_ip)
        } else {
            tables.sign_dot(code_row, pop)
        };
        checked_non_negative_distance(base_dist + nts * dot).map(Some)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_rabitq_bitplane<const RABITQ_BITS: usize, F, V>(
        &self,
        count: usize,
        stride: usize,
        expected_words: usize,
        q_norm_sq: f64,
        tables: &rabitq::BitPlaneTables<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        mut is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let words = tables.words();
        if words > stride {
            return Err(corrupt("invalid RaBitQ table word stride"));
        }
        let mut eligible = !has_changed;
        let split = RABITQ_BITS / 2;
        let batch_stride = 4 * stride;
        let abs_q_norm_sq = q_norm_sq.abs();
        let mut rem_codes = &self.codes_u64[..expected_words];
        let mut rem_pop = &self.row_popcnt[..count];
        let mut rem_norm = &self.row_norm_sq[..count];
        let mut rem_nts = &self.row_neg_two_scale[..count];
        let mut i = 0_usize;
        while rem_codes.len() >= batch_stride
            && rem_pop.len() >= 4
            && rem_norm.len() >= 4
            && rem_nts.len() >= 4
        {
            let (batch, rest_codes) = rem_codes.split_at(batch_stride);
            rem_codes = rest_codes;
            let (pop_slice, rest_pop) = rem_pop.split_at(4);
            rem_pop = rest_pop;
            let (norm_slice, rest_norm) = rem_norm.split_at(4);
            rem_norm = rest_norm;
            let (nts_slice, rest_nts) = rem_nts.split_at(4);
            rem_nts = rest_nts;

            let pop4 = [pop_slice[0], pop_slice[1], pop_slice[2], pop_slice[3]];
            let norm4 = [norm_slice[0], norm_slice[1], norm_slice[2], norm_slice[3]];
            let nts4 = [nts_slice[0], nts_slice[1], nts_slice[2], nts_slice[3]];
            let c0 = &batch[..words];
            let c1 = &batch[stride..stride + words];
            let c2 = &batch[2 * stride..2 * stride + words];
            let c3 = &batch[3 * stride..3 * stride + words];
            let active_cutoff = *cutoff;
            if split > 0 && active_cutoff.is_finite() {
                let top_ips = tables.ip_range_4(c0, c1, c2, c3, split, RABITQ_BITS);
                let mut surviving_lanes = [0_usize; 4];
                let mut surviving = 0_usize;
                let mut base_dists = [0.0_f64; 4];
                for lane in 0..4 {
                    let (base_dist, pruned) = rabitq_bitplane_bound_pruned(
                        tables,
                        top_ips[lane],
                        split,
                        pop4[lane],
                        norm4[lane],
                        nts4[lane],
                        q_norm_sq,
                        abs_q_norm_sq,
                        active_cutoff,
                    );
                    base_dists[lane] = base_dist;
                    if pruned {
                        if !eligible && has_changed && !is_changed(self.row_key(i + lane)) {
                            eligible = true;
                        }
                    } else {
                        surviving_lanes[surviving] = lane;
                        surviving += 1;
                    }
                }
                if surviving > 0 {
                    let slices = [c0, c1, c2, c3];
                    let low_ips = if surviving >= 3 {
                        tables.ip_range_4(c0, c1, c2, c3, 0, split)
                    } else {
                        [0; 4]
                    };
                    for &raw_lane in &surviving_lanes[..surviving] {
                        let lane = raw_lane & 3;
                        let low_ip = if surviving >= 3 {
                            low_ips[lane]
                        } else {
                            tables.ip_range(slices[lane], 0, split)
                        };
                        let dot = tables.dot_from_ip(pop4[lane], top_ips[lane] + low_ip);
                        let distance =
                            checked_non_negative_distance(base_dists[lane] + nts4[lane] * dot)?;
                        self.emit_row(
                            i + lane,
                            distance,
                            cutoff,
                            &mut eligible,
                            has_changed,
                            &mut is_changed,
                            &mut visit,
                        );
                    }
                }
            } else {
                let dots = tables.sign_dot_4(c0, c1, c2, c3, pop4);
                for (lane, &dot) in dots.iter().enumerate() {
                    let distance =
                        checked_non_negative_distance(norm4[lane] + q_norm_sq + nts4[lane] * dot)?;
                    self.emit_row(
                        i + lane,
                        distance,
                        cutoff,
                        &mut eligible,
                        has_changed,
                        &mut is_changed,
                        &mut visit,
                    );
                }
            }
            i += 4;
        }
        while rem_codes.len() >= stride
            && !rem_pop.is_empty()
            && !rem_norm.is_empty()
            && !rem_nts.is_empty()
        {
            let (code_slice, rest_codes) = rem_codes.split_at(stride);
            rem_codes = rest_codes;
            let code_row = &code_slice[..words];
            let pop = rem_pop[0];
            rem_pop = &rem_pop[1..];
            let norm_sq = rem_norm[0];
            rem_norm = &rem_norm[1..];
            let nts = rem_nts[0];
            rem_nts = &rem_nts[1..];
            let active_cutoff = *cutoff;
            if let Some(distance) = Self::score_rabitq_bitplane_row(
                tables,
                code_row,
                pop,
                norm_sq,
                nts,
                q_norm_sq,
                abs_q_norm_sq,
                active_cutoff,
            )? {
                self.emit_row(
                    i,
                    distance,
                    cutoff,
                    &mut eligible,
                    has_changed,
                    &mut is_changed,
                    &mut visit,
                );
            } else if !eligible && has_changed && !is_changed(self.row_key(i)) {
                eligible = true;
            }
            i += 1;
        }
        Ok(eligible)
    }

    #[inline(always)]
    fn score_rabitq_nibble_f32_row(
        &self,
        idx: usize,
        code_words: &[u64],
        q_norm_sq: f64,
        tables: &rabitq::NibbleTablesF32,
    ) -> Result<f64> {
        let dot = tables.sign_dot_u64(code_words);
        checked_non_negative_distance(
            self.row_norm_sq[idx] + q_norm_sq + self.row_neg_two_scale[idx] * f64::from(dot),
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_rabitq_nibble_f32<F, V>(
        &self,
        count: usize,
        stride: usize,
        expected_words: usize,
        q_norm_sq: f64,
        tables: &rabitq::NibbleTablesF32,
        cutoff: &mut f64,
        has_changed: bool,
        mut is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let mut eligible = !has_changed;
        let batch_stride = 4 * stride;
        let mut rem_codes = &self.codes_u64[..expected_words];
        let mut rem_norm = &self.row_norm_sq[..count];
        let mut rem_nts = &self.row_neg_two_scale[..count];
        let mut i = 0_usize;
        while rem_codes.len() >= batch_stride && rem_norm.len() >= 4 && rem_nts.len() >= 4 {
            let (batch, rest_codes) = rem_codes.split_at(batch_stride);
            rem_codes = rest_codes;
            let (norm_slice, rest_norm) = rem_norm.split_at(4);
            rem_norm = rest_norm;
            let (nts_slice, rest_nts) = rem_nts.split_at(4);
            rem_nts = rest_nts;
            let norm4 = [norm_slice[0], norm_slice[1], norm_slice[2], norm_slice[3]];
            let nts4 = [nts_slice[0], nts_slice[1], nts_slice[2], nts_slice[3]];
            let dots = tables.sign_dot_4_u64(
                &batch[..stride],
                &batch[stride..2 * stride],
                &batch[2 * stride..3 * stride],
                &batch[3 * stride..batch_stride],
            );
            for (lane, &dot) in dots.iter().enumerate() {
                let distance = checked_non_negative_distance(
                    norm4[lane] + q_norm_sq + nts4[lane] * f64::from(dot),
                )?;
                self.emit_row(
                    i + lane,
                    distance,
                    cutoff,
                    &mut eligible,
                    has_changed,
                    &mut is_changed,
                    &mut visit,
                );
            }
            i += 4;
        }
        while rem_codes.len() >= stride && !rem_norm.is_empty() && !rem_nts.is_empty() {
            let (words, rest_codes) = rem_codes.split_at(stride);
            rem_codes = rest_codes;
            rem_norm = &rem_norm[1..];
            rem_nts = &rem_nts[1..];
            let distance = self.score_rabitq_nibble_f32_row(i, words, q_norm_sq, tables)?;
            self.emit_row(
                i,
                distance,
                cutoff,
                &mut eligible,
                has_changed,
                &mut is_changed,
                &mut visit,
            );
            i += 1;
        }
        Ok(eligible)
    }

    #[inline(always)]
    fn score_rabitq_fallback_f64_row(
        &self,
        idx: usize,
        code_words: &[u64],
        q_norm_sq: f64,
        tables_f64: &rabitq::NibbleTables,
    ) -> Result<f64> {
        let dot = tables_f64.sign_dot_u64(code_words)?;
        checked_non_negative_distance(
            self.row_norm_sq[idx] + q_norm_sq + self.row_neg_two_scale[idx] * dot,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_rabitq_fallback_f64<F, V>(
        &self,
        count: usize,
        stride: usize,
        expected_words: usize,
        q_norm_sq: f64,
        tables_f64: &rabitq::NibbleTables,
        cutoff: &mut f64,
        has_changed: bool,
        mut is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let mut eligible = !has_changed;
        let mut rem_codes = &self.codes_u64[..expected_words];
        for i in 0..count {
            let (words, rest_codes) = rem_codes.split_at(stride);
            rem_codes = rest_codes;
            let distance = self.score_rabitq_fallback_f64_row(i, words, q_norm_sq, tables_f64)?;
            self.emit_row(
                i,
                distance,
                cutoff,
                &mut eligible,
                has_changed,
                &mut is_changed,
                &mut visit,
            );
        }
        Ok(eligible)
    }

    #[inline(always)]
    fn score_exrabitq_bitplane_row<const RABITQ_BITS: usize, const EX_BITS: usize>(
        &self,
        idx: usize,
        row_words: &[u64],
        q_norm_sq: f64,
        tables: &rabitq::BitPlaneTables<RABITQ_BITS>,
    ) -> Result<f64> {
        let dot_v = tables.exrabitq_dot_1::<EX_BITS>(row_words, self.row_weighted_popcnt[idx]);
        checked_non_negative_distance(
            self.row_norm_sq[idx] + q_norm_sq + self.row_neg_two_scale[idx] * dot_v,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_exrabitq_bitplane_rows<const RABITQ_BITS: usize, const EX_BITS: usize, F, V>(
        &self,
        count: usize,
        stride: usize,
        expected_words: usize,
        q_norm_sq: f64,
        tables: &rabitq::BitPlaneTables<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        mut is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        if self.row_weighted_popcnt.len() < count {
            return Err(corrupt("invalid compact candidate ExRaBitQ layout"));
        }
        let mut eligible = !has_changed;
        let batch_stride = 4 * stride;
        let mut rem_codes = &self.codes_u64[..expected_words];
        let mut rem_wpop = &self.row_weighted_popcnt[..count];
        let mut rem_norm = &self.row_norm_sq[..count];
        let mut rem_nts = &self.row_neg_two_scale[..count];
        let mut i = 0_usize;

        while rem_codes.len() >= batch_stride
            && rem_wpop.len() >= 4
            && rem_norm.len() >= 4
            && rem_nts.len() >= 4
        {
            let (batch, rest_codes) = rem_codes.split_at(batch_stride);
            rem_codes = rest_codes;
            let (wpop_slice, rest_wpop) = rem_wpop.split_at(4);
            rem_wpop = rest_wpop;
            let (norm_slice, rest_norm) = rem_norm.split_at(4);
            rem_norm = rest_norm;
            let (nts_slice, rest_nts) = rem_nts.split_at(4);
            rem_nts = rest_nts;

            let wpop4 = [wpop_slice[0], wpop_slice[1], wpop_slice[2], wpop_slice[3]];
            let dot_v = tables.exrabitq_dot_4::<EX_BITS>(batch, stride, wpop4);
            for lane in 0..4 {
                let distance = checked_non_negative_distance(
                    norm_slice[lane] + q_norm_sq + nts_slice[lane] * dot_v[lane],
                )?;
                self.emit_row(
                    i + lane,
                    distance,
                    cutoff,
                    &mut eligible,
                    has_changed,
                    &mut is_changed,
                    &mut visit,
                );
            }
            i += 4;
        }
        while rem_codes.len() >= stride
            && !rem_wpop.is_empty()
            && !rem_norm.is_empty()
            && !rem_nts.is_empty()
        {
            let (row_words, rest_codes) = rem_codes.split_at(stride);
            rem_codes = rest_codes;
            rem_wpop = &rem_wpop[1..];
            rem_norm = &rem_norm[1..];
            rem_nts = &rem_nts[1..];

            let distance = self.score_exrabitq_bitplane_row::<RABITQ_BITS, EX_BITS>(
                i, row_words, q_norm_sq, tables,
            )?;
            self.emit_row(
                i,
                distance,
                cutoff,
                &mut eligible,
                has_changed,
                &mut is_changed,
                &mut visit,
            );
            i += 1;
        }
        Ok(eligible)
    }

    #[inline]
    fn validate_exrabitq_layout(
        &self,
        count: usize,
        bits: exrabitq::ExRaBitQBits,
    ) -> Result<(usize, usize, usize, usize)> {
        let total_bits = bits.total_bits();
        let stride = self.word_stride;
        if stride == 0 || !stride.is_multiple_of(total_bits) {
            return Err(corrupt("invalid compact candidate ExRaBitQ layout"));
        }
        let plane_words = stride / total_bits;
        let expected_words = count
            .checked_mul(stride)
            .ok_or_else(|| corrupt("compact candidate ExRaBitQ word overflow"))?;
        let expected_popcnt = count
            .checked_mul(total_bits)
            .ok_or_else(|| corrupt("compact candidate ExRaBitQ popcnt overflow"))?;
        if plane_words > rabitq::MAX_WORDS
            || self.codes_u64.len() < expected_words
            || self.row_popcnt.len() < expected_popcnt
            || self.row_norm_sq.len() < count
            || self.row_neg_two_scale.len() < count
        {
            return Err(corrupt("invalid compact candidate ExRaBitQ layout"));
        }
        Ok((total_bits, stride, plane_words, expected_words))
    }

    #[inline(always)]
    fn score_exrabitq_nibble_f32_row(
        &self,
        idx: usize,
        row_words: &[u64],
        total_bits: usize,
        plane_words: usize,
        q_norm_sq: f64,
        tables: &rabitq::NibbleTablesF32,
    ) -> Result<f64> {
        let mut dot_v = 0.0_f64;
        for b in 0..total_bits {
            let p_off = b * plane_words;
            let plane = &row_words[p_off..p_off + plane_words];
            let weight = f64::from(1_u32 << (total_bits - 1 - b));
            dot_v += weight * f64::from(tables.sign_dot_u64(plane));
        }
        checked_non_negative_distance(
            self.row_norm_sq[idx] + q_norm_sq + self.row_neg_two_scale[idx] * dot_v,
        )
    }

    #[inline(always)]
    fn score_exrabitq_fallback_f64_row(
        &self,
        idx: usize,
        row_words: &[u64],
        total_bits: usize,
        plane_words: usize,
        q_norm_sq: f64,
        tables_f64: &rabitq::NibbleTables,
    ) -> Result<f64> {
        let mut dot_v = 0.0_f64;
        for b in 0..total_bits {
            let p_off = b * plane_words;
            let plane = &row_words[p_off..p_off + plane_words];
            let weight = f64::from(1_u32 << (total_bits - 1 - b));
            dot_v += weight * tables_f64.sign_dot_u64(plane)?;
        }
        checked_non_negative_distance(
            self.row_norm_sq[idx] + q_norm_sq + self.row_neg_two_scale[idx] * dot_v,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_exrabitq_with_prepared<const RABITQ_BITS: usize, F, V>(
        &self,
        bits: exrabitq::ExRaBitQBits,
        q_norm_sq: f64,
        kernel: &PreparedRaBitQTables<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        mut is_changed: F,
        mut visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let count = self.pages.len();
        if count == 0 {
            return Ok(false);
        }
        let (total_bits, stride, plane_words, expected_words) =
            self.validate_exrabitq_layout(count, bits)?;

        let mut eligible = !has_changed;
        let batch_stride = 4 * stride;
        let mut rem_codes = &self.codes_u64[..expected_words];
        let mut rem_norm = &self.row_norm_sq[..count];
        let mut rem_nts = &self.row_neg_two_scale[..count];
        let mut i = 0_usize;

        match kernel {
            PreparedRaBitQTables::BitPlane(tables) => {
                if tables.words() != plane_words {
                    return Err(corrupt("invalid ExRaBitQ BitPlane word stride"));
                }
                return match bits {
                    exrabitq::ExRaBitQBits::TwoBit => self
                        .score_exrabitq_bitplane_rows::<RABITQ_BITS, 2, F, V>(
                            count,
                            stride,
                            expected_words,
                            q_norm_sq,
                            tables,
                            cutoff,
                            has_changed,
                            is_changed,
                            visit,
                        ),
                    exrabitq::ExRaBitQBits::FourBit => self
                        .score_exrabitq_bitplane_rows::<RABITQ_BITS, 4, F, V>(
                            count,
                            stride,
                            expected_words,
                            q_norm_sq,
                            tables,
                            cutoff,
                            has_changed,
                            is_changed,
                            visit,
                        ),
                };
            }
            PreparedRaBitQTables::NibbleF32(tables) => {
                while rem_codes.len() >= batch_stride && rem_norm.len() >= 4 && rem_nts.len() >= 4 {
                    let (batch, rest_codes) = rem_codes.split_at(batch_stride);
                    rem_codes = rest_codes;
                    let (norm_slice, rest_norm) = rem_norm.split_at(4);
                    rem_norm = rest_norm;
                    let (nts_slice, rest_nts) = rem_nts.split_at(4);
                    rem_nts = rest_nts;

                    let mut dot_v = [0.0_f64; 4];
                    for b in 0..total_bits {
                        let p_off = b * plane_words;
                        let plane_dots = tables.sign_dot_4_u64(
                            &batch[p_off..p_off + plane_words],
                            &batch[stride + p_off..stride + p_off + plane_words],
                            &batch[2 * stride + p_off..2 * stride + p_off + plane_words],
                            &batch[3 * stride + p_off..3 * stride + p_off + plane_words],
                        );
                        let weight = f64::from(1_u32 << (total_bits - 1 - b));
                        dot_v[0] += weight * f64::from(plane_dots[0]);
                        dot_v[1] += weight * f64::from(plane_dots[1]);
                        dot_v[2] += weight * f64::from(plane_dots[2]);
                        dot_v[3] += weight * f64::from(plane_dots[3]);
                    }
                    for lane in 0..4 {
                        let distance = checked_non_negative_distance(
                            norm_slice[lane] + q_norm_sq + nts_slice[lane] * dot_v[lane],
                        )?;
                        self.emit_row(
                            i + lane,
                            distance,
                            cutoff,
                            &mut eligible,
                            has_changed,
                            &mut is_changed,
                            &mut visit,
                        );
                    }
                    i += 4;
                }
                while rem_codes.len() >= stride && !rem_norm.is_empty() && !rem_nts.is_empty() {
                    let (row_words, rest_codes) = rem_codes.split_at(stride);
                    rem_codes = rest_codes;
                    rem_norm = &rem_norm[1..];
                    rem_nts = &rem_nts[1..];

                    let distance = self.score_exrabitq_nibble_f32_row(
                        i,
                        row_words,
                        total_bits,
                        plane_words,
                        q_norm_sq,
                        tables,
                    )?;
                    self.emit_row(
                        i,
                        distance,
                        cutoff,
                        &mut eligible,
                        has_changed,
                        &mut is_changed,
                        &mut visit,
                    );
                    i += 1;
                }
            }
            PreparedRaBitQTables::FallbackF64(tables_f64) => {
                while rem_codes.len() >= stride && !rem_norm.is_empty() && !rem_nts.is_empty() {
                    let (row_words, rest_codes) = rem_codes.split_at(stride);
                    rem_codes = rest_codes;
                    rem_norm = &rem_norm[1..];
                    rem_nts = &rem_nts[1..];

                    let distance = self.score_exrabitq_fallback_f64_row(
                        i,
                        row_words,
                        total_bits,
                        plane_words,
                        q_norm_sq,
                        tables_f64,
                    )?;
                    self.emit_row(
                        i,
                        distance,
                        cutoff,
                        &mut eligible,
                        has_changed,
                        &mut is_changed,
                        &mut visit,
                    );
                    i += 1;
                }
            }
        }
        Ok(eligible)
    }
}

#[inline(always)]
fn checked_non_negative_distance(distance: f64) -> Result<f64> {
    if !distance.is_finite() {
        return Err(corrupt("invalid compact candidate score"));
    }
    Ok(distance.max(0.0))
}

#[inline(always)]
fn one_bit_nibble_dot(code: &[u8], nibble_tables: &[([f64; 16], [f64; 16])]) -> f64 {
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
    for (&bits, (lo, hi)) in code_chunks.remainder().iter().zip(table_chunks.remainder()) {
        dot += lo[usize::from(bits & 0x0f)] + hi[usize::from(bits >> 4)];
    }
    dot
}

#[inline(always)]
fn int8_fast_or_f64_row_distance(
    code: &[u8],
    row_norm_sq: f32,
    query_rel_norm_sq: f32,
    scaled_query: &[f32],
    scales: &[f64],
    relative: &[f64],
) -> f64 {
    let sum_norm_sq = row_norm_sq + query_rel_norm_sq;
    let dot = dot_int8_f32(code, scaled_query);
    let approx = sum_norm_sq - 2.0_f32 * dot;
    if approx.is_finite() && sum_norm_sq.is_finite() && approx >= sum_norm_sq * 1e-3 {
        f64::from(approx)
    } else {
        score_int8_f64_row(code, scales, relative)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rabitq_bitplane_bound_pruned<const RABITQ_BITS: usize>(
    tables: &rabitq::BitPlaneTables<RABITQ_BITS>,
    top_ip: u32,
    split: usize,
    pop: u16,
    norm_sq: f64,
    nts: f64,
    q_norm_sq: f64,
    abs_q_norm_sq: f64,
    active_cutoff: f64,
) -> (f64, bool) {
    let bound_ip = if nts <= 0.0 {
        top_ip + tables.max_low_ip_for_row(split, pop)
    } else {
        top_ip
    };
    let dot_bound = tables.dot_from_ip(pop, bound_ip);
    let base_dist = norm_sq + q_norm_sq;
    let scaled_dot = nts * dot_bound;
    let dist_lb = base_dist + scaled_dot;
    let ulp_slack = (norm_sq.abs() + abs_q_norm_sq + scaled_dot.abs()) * 1e-12 + 1e-12;
    let pruned = dist_lb.is_finite() && dist_lb.max(0.0) - ulp_slack > active_cutoff;
    (base_dist, pruned)
}

#[inline]
fn count_unmasked_unchanged_words(
    mask: &[u64],
    count: usize,
    required_words: usize,
    cap: usize,
    mut is_unchanged_row: impl FnMut(usize) -> bool,
) -> usize {
    if cap == 0 || count == 0 {
        return 0;
    }
    let tail_bits = count & 63;
    let mut found = 0usize;
    for (word_idx, &raw_word) in mask[..required_words].iter().enumerate() {
        let valid = if word_idx + 1 == required_words && tail_bits != 0 {
            (1_u64 << tail_bits) - 1
        } else {
            !0_u64
        };
        let mut w = (!raw_word) & valid;
        let base = word_idx * 64;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            if is_unchanged_row(base + bit) {
                found += 1;
                if found >= cap {
                    return found;
                }
            }
        }
    }
    found
}

#[inline]
fn validate_eligible_mask(mask: &[u64], count: usize) -> Result<usize> {
    let required_words = count.div_ceil(64);
    if mask.len() < required_words {
        return Err(Error::Invalid(
            "eligible row mask shorter than compact candidate page".into(),
        ));
    }
    Ok(required_words)
}

#[inline]
fn mask_has_any_bit(mask: &[u64], count: usize, required_words: usize) -> bool {
    let tail_bits = count & 63;
    for (word_idx, &raw_word) in mask[..required_words].iter().enumerate() {
        let w = if word_idx + 1 == required_words && tail_bits != 0 {
            raw_word & ((1_u64 << tail_bits) - 1)
        } else {
            raw_word
        };
        if w != 0 {
            return true;
        }
    }
    false
}

#[inline]
fn for_each_masked_row(
    mask: &[u64],
    count: usize,
    required_words: usize,
    mut f: impl FnMut(usize) -> Result<()>,
) -> Result<()> {
    let tail_bits = count & 63;
    for (word_idx, &raw_word) in mask[..required_words].iter().enumerate() {
        let mut w = if word_idx + 1 == required_words && tail_bits != 0 {
            raw_word & ((1_u64 << tail_bits) - 1)
        } else {
            raw_word
        };
        let base = word_idx * 64;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            f(base + bit)?;
        }
    }
    Ok(())
}

#[inline]
fn for_each_masked_batch4<S>(
    mask: &[u64],
    count: usize,
    required_words: usize,
    state: &mut S,
    mut on_batch4: impl FnMut(&mut S, [usize; 4]) -> Result<()>,
    mut on_tail: impl FnMut(&mut S, usize) -> Result<()>,
) -> Result<()> {
    let tail_bits = count & 63;
    let mut batch = [0_usize; 4];
    let mut len = 0_usize;
    for (word_idx, &raw_word) in mask[..required_words].iter().enumerate() {
        let mut w = if word_idx + 1 == required_words && tail_bits != 0 {
            raw_word & ((1_u64 << tail_bits) - 1)
        } else {
            raw_word
        };
        let base = word_idx * 64;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            batch[len] = base + bit;
            len += 1;
            if len == 4 {
                on_batch4(state, batch)?;
                len = 0;
            }
        }
    }
    for &idx in &batch[..len] {
        on_tail(state, idx)?;
    }
    Ok(())
}

impl OwnedPage {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn score_masked_rows<F, V, D>(
        &self,
        count: usize,
        cutoff: &mut f64,
        has_changed: bool,
        mut is_changed: F,
        mask: &[u64],
        required_words: usize,
        mut visit: V,
        mut score_row: D,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
        D: FnMut(usize, f64) -> Result<Option<f64>>,
    {
        let mut eligible = !has_changed;
        for_each_masked_row(mask, count, required_words, |i| {
            let key = self.row_key(i);
            if has_changed {
                if is_changed(key) {
                    return Ok(());
                }
                eligible = true;
            }
            if let Some(distance) = score_row(i, *cutoff)?
                && distance <= *cutoff
            {
                visit(
                    i as u32,
                    self.pages[i],
                    self.sequences[i],
                    key,
                    distance,
                    cutoff,
                );
            }
            Ok(())
        })?;
        if has_changed && !eligible {
            eligible = self.any_unmasked_unchanged(mask, count, required_words, &mut is_changed);
        }
        Ok(eligible)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_int8_with_prepared_masked<const RABITQ_BITS: usize, F, V>(
        &self,
        dimension: usize,
        query_rel_norm_sq: Option<f32>,
        scratch: &mut ClusterScoringScratch<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        mask: &[u64],
        required_words: usize,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let count = self.pages.len();
        if count == 0 {
            return Ok(false);
        }
        match self.prepare_int8_fast_query(dimension, query_rel_norm_sq, scratch) {
            Some(query_rel_norm_sq) => self.score_masked_rows(
                count,
                cutoff,
                has_changed,
                is_changed,
                mask,
                required_words,
                visit,
                |i, _| {
                    Ok(Some(self.score_int8_fast_row(
                        i,
                        query_rel_norm_sq,
                        &scratch.scaled_query,
                        &scratch.relative,
                    )))
                },
            ),
            None => self.score_masked_rows(
                count,
                cutoff,
                has_changed,
                is_changed,
                mask,
                required_words,
                visit,
                |i, _| Ok(Some(self.score_int8_f64_row_at(i, &scratch.relative))),
            ),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_one_bit_with_prepared_masked<F, V>(
        &self,
        query_norm_sq: f64,
        nibble_tables: &[([f64; 16], [f64; 16])],
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        mask: &[u64],
        required_words: usize,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let count = self.pages.len();
        if count == 0 {
            return Ok(false);
        }
        self.score_masked_rows(
            count,
            cutoff,
            has_changed,
            is_changed,
            mask,
            required_words,
            visit,
            |i, _| {
                self.score_one_bit_owned_row(i, query_norm_sq, nibble_tables)
                    .map(Some)
            },
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_rabitq_bitplane_masked<const RABITQ_BITS: usize, F, V>(
        &self,
        count: usize,
        stride: usize,
        q_norm_sq: f64,
        tables: &rabitq::BitPlaneTables<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        mask: &[u64],
        required_words: usize,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        struct MaskedEmitState<'c, F, V> {
            cutoff: &'c mut f64,
            eligible: bool,
            is_changed: F,
            visit: V,
        }

        let words = tables.words();
        if words > stride {
            return Err(corrupt("invalid RaBitQ table word stride"));
        }
        let split = RABITQ_BITS / 2;
        let abs_q_norm_sq = q_norm_sq.abs();
        let mut state = MaskedEmitState {
            cutoff,
            eligible: !has_changed,
            is_changed,
            visit,
        };
        for_each_masked_batch4(
            mask,
            count,
            required_words,
            &mut state,
            |state, rows| {
                let [i0, i1, i2, i3] = rows;
                let c0 = &self.codes_u64[i0 * stride..i0 * stride + words];
                let c1 = &self.codes_u64[i1 * stride..i1 * stride + words];
                let c2 = &self.codes_u64[i2 * stride..i2 * stride + words];
                let c3 = &self.codes_u64[i3 * stride..i3 * stride + words];
                let pop4 = [
                    self.row_popcnt[i0],
                    self.row_popcnt[i1],
                    self.row_popcnt[i2],
                    self.row_popcnt[i3],
                ];
                let norm4 = [
                    self.row_norm_sq[i0],
                    self.row_norm_sq[i1],
                    self.row_norm_sq[i2],
                    self.row_norm_sq[i3],
                ];
                let nts4 = [
                    self.row_neg_two_scale[i0],
                    self.row_neg_two_scale[i1],
                    self.row_neg_two_scale[i2],
                    self.row_neg_two_scale[i3],
                ];
                let active_cutoff = *state.cutoff;
                if split > 0 && active_cutoff.is_finite() {
                    let top_ips = tables.ip_range_4(c0, c1, c2, c3, split, RABITQ_BITS);
                    let mut surviving_lanes = [0_usize; 4];
                    let mut surviving = 0_usize;
                    let mut base_dists = [0.0_f64; 4];
                    for lane in 0..4 {
                        let (base_dist, pruned) = rabitq_bitplane_bound_pruned(
                            tables,
                            top_ips[lane],
                            split,
                            pop4[lane],
                            norm4[lane],
                            nts4[lane],
                            q_norm_sq,
                            abs_q_norm_sq,
                            active_cutoff,
                        );
                        base_dists[lane] = base_dist;
                        if pruned {
                            if !state.eligible
                                && has_changed
                                && !(state.is_changed)(self.row_key(rows[lane]))
                            {
                                state.eligible = true;
                            }
                        } else {
                            surviving_lanes[surviving] = lane;
                            surviving += 1;
                        }
                    }
                    if surviving > 0 {
                        let slices = [c0, c1, c2, c3];
                        let low_ips = if surviving >= 3 {
                            tables.ip_range_4(c0, c1, c2, c3, 0, split)
                        } else {
                            [0; 4]
                        };
                        for &raw_lane in &surviving_lanes[..surviving] {
                            let lane = raw_lane & 3;
                            let low_ip = if surviving >= 3 {
                                low_ips[lane]
                            } else {
                                if *state.cutoff != active_cutoff {
                                    let (_, pruned) = rabitq_bitplane_bound_pruned(
                                        tables,
                                        top_ips[lane],
                                        split,
                                        pop4[lane],
                                        norm4[lane],
                                        nts4[lane],
                                        q_norm_sq,
                                        abs_q_norm_sq,
                                        *state.cutoff,
                                    );
                                    if pruned {
                                        if !state.eligible
                                            && has_changed
                                            && !(state.is_changed)(self.row_key(rows[lane]))
                                        {
                                            state.eligible = true;
                                        }
                                        continue;
                                    }
                                }
                                tables.ip_range(slices[lane], 0, split)
                            };
                            let dot = tables.dot_from_ip(pop4[lane], top_ips[lane] + low_ip);
                            let distance =
                                checked_non_negative_distance(base_dists[lane] + nts4[lane] * dot)?;
                            self.emit_row(
                                rows[lane],
                                distance,
                                state.cutoff,
                                &mut state.eligible,
                                has_changed,
                                &mut state.is_changed,
                                &mut state.visit,
                            );
                        }
                    }
                } else {
                    let dots = tables.sign_dot_4(c0, c1, c2, c3, pop4);
                    for (lane, &dot) in dots.iter().enumerate() {
                        let distance = checked_non_negative_distance(
                            norm4[lane] + q_norm_sq + nts4[lane] * dot,
                        )?;
                        self.emit_row(
                            rows[lane],
                            distance,
                            state.cutoff,
                            &mut state.eligible,
                            has_changed,
                            &mut state.is_changed,
                            &mut state.visit,
                        );
                    }
                }
                Ok(())
            },
            |state, i| {
                let code_row = &self.codes_u64[i * stride..i * stride + words];
                let active_cutoff = *state.cutoff;
                if let Some(distance) = Self::score_rabitq_bitplane_row(
                    tables,
                    code_row,
                    self.row_popcnt[i],
                    self.row_norm_sq[i],
                    self.row_neg_two_scale[i],
                    q_norm_sq,
                    abs_q_norm_sq,
                    active_cutoff,
                )? {
                    self.emit_row(
                        i,
                        distance,
                        state.cutoff,
                        &mut state.eligible,
                        has_changed,
                        &mut state.is_changed,
                        &mut state.visit,
                    );
                } else if !state.eligible && has_changed && !(state.is_changed)(self.row_key(i)) {
                    state.eligible = true;
                }
                Ok(())
            },
        )?;
        let mut eligible = state.eligible;
        if has_changed && !eligible {
            eligible =
                self.any_unmasked_unchanged(mask, count, required_words, &mut state.is_changed);
        }
        Ok(eligible)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_rabitq_with_prepared_masked<const RABITQ_BITS: usize, F, V>(
        &self,
        q_norm_sq: f64,
        kernel: &PreparedRaBitQTables<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        mask: &[u64],
        required_words: usize,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let count = self.pages.len();
        if count == 0 {
            return Ok(false);
        }
        let (stride, _) = self.validate_rabitq_layout(count)?;
        match kernel {
            PreparedRaBitQTables::BitPlane(tables) => {
                let words = tables.words();
                if words > stride {
                    return Err(corrupt("invalid RaBitQ table word stride"));
                }
                // On ARM64, `ip_range_4` outperforms single-row `ip_range`:
                // - on short vectors (`words < 8`, padded_dim < 512) with `RABITQ_BITS >= 5` where
                //   single-row `ip_range` falls back to `ip_range_generic` (at `words < 8` with
                //   `RABITQ_BITS <= 4`, single-row `ip_range_fused` avoids batch gather overhead);
                // - on long vectors (`words >= 8`) with `RABITQ_BITS <= 4` when `cutoff` is finite
                //   (pruning path), where `DirectBatch4` beats `BaseScalar` by 1.09x-1.38x on 768d
                //   (`unpruned` `cutoff = inf` stays on single-row, and `RABITQ_BITS >= 5` stays
                //   gated to `words < 8` because pruned 768d regresses 0.87x-0.93x).
                if cfg!(target_arch = "x86_64")
                    || (words < 8 && RABITQ_BITS >= 5)
                    || (words >= 8 && RABITQ_BITS <= 4 && cutoff.is_finite())
                {
                    self.score_rabitq_bitplane_masked(
                        count,
                        stride,
                        q_norm_sq,
                        tables,
                        cutoff,
                        has_changed,
                        is_changed,
                        mask,
                        required_words,
                        visit,
                    )
                } else {
                    let abs_q_norm_sq = q_norm_sq.abs();
                    self.score_masked_rows(
                        count,
                        cutoff,
                        has_changed,
                        is_changed,
                        mask,
                        required_words,
                        visit,
                        |i, active_cutoff| {
                            let code_row = &self.codes_u64[i * stride..i * stride + words];
                            Self::score_rabitq_bitplane_row(
                                tables,
                                code_row,
                                self.row_popcnt[i],
                                self.row_norm_sq[i],
                                self.row_neg_two_scale[i],
                                q_norm_sq,
                                abs_q_norm_sq,
                                active_cutoff,
                            )
                        },
                    )
                }
            }
            PreparedRaBitQTables::NibbleF32(tables) => self.score_masked_rows(
                count,
                cutoff,
                has_changed,
                is_changed,
                mask,
                required_words,
                visit,
                |i, _| {
                    let code_words = &self.codes_u64[i * stride..(i + 1) * stride];
                    self.score_rabitq_nibble_f32_row(i, code_words, q_norm_sq, tables)
                        .map(Some)
                },
            ),
            PreparedRaBitQTables::FallbackF64(tables_f64) => self.score_masked_rows(
                count,
                cutoff,
                has_changed,
                is_changed,
                mask,
                required_words,
                visit,
                |i, _| {
                    let code_words = &self.codes_u64[i * stride..(i + 1) * stride];
                    self.score_rabitq_fallback_f64_row(i, code_words, q_norm_sq, tables_f64)
                        .map(Some)
                },
            ),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_exrabitq_bitplane_rows_masked<const RABITQ_BITS: usize, const EX_BITS: usize, F, V>(
        &self,
        count: usize,
        stride: usize,
        q_norm_sq: f64,
        tables: &rabitq::BitPlaneTables<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        mask: &[u64],
        required_words: usize,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        struct ExMaskedEmitState<'c, F, V> {
            cutoff: &'c mut f64,
            eligible: bool,
            is_changed: F,
            visit: V,
        }

        if self.row_weighted_popcnt.len() < count {
            return Err(corrupt("invalid compact candidate ExRaBitQ layout"));
        }
        let mut state = ExMaskedEmitState {
            cutoff,
            eligible: !has_changed,
            is_changed,
            visit,
        };
        for_each_masked_batch4(
            mask,
            count,
            required_words,
            &mut state,
            |state, rows| {
                let [i0, i1, i2, i3] = rows;
                let wpop4 = [
                    self.row_weighted_popcnt[i0],
                    self.row_weighted_popcnt[i1],
                    self.row_weighted_popcnt[i2],
                    self.row_weighted_popcnt[i3],
                ];
                let r0 = &self.codes_u64[i0 * stride..(i0 + 1) * stride];
                let r1 = &self.codes_u64[i1 * stride..(i1 + 1) * stride];
                let r2 = &self.codes_u64[i2 * stride..(i2 + 1) * stride];
                let r3 = &self.codes_u64[i3 * stride..(i3 + 1) * stride];
                let dot_v = tables.exrabitq_dot_4_rows::<EX_BITS>([r0, r1, r2, r3], wpop4);
                for (lane, &row_idx) in rows.iter().enumerate() {
                    let distance = checked_non_negative_distance(
                        self.row_norm_sq[row_idx]
                            + q_norm_sq
                            + self.row_neg_two_scale[row_idx] * dot_v[lane],
                    )?;
                    self.emit_row(
                        row_idx,
                        distance,
                        state.cutoff,
                        &mut state.eligible,
                        has_changed,
                        &mut state.is_changed,
                        &mut state.visit,
                    );
                }
                Ok(())
            },
            |state, i| {
                let row_words = &self.codes_u64[i * stride..(i + 1) * stride];
                let distance = self.score_exrabitq_bitplane_row::<RABITQ_BITS, EX_BITS>(
                    i, row_words, q_norm_sq, tables,
                )?;
                self.emit_row(
                    i,
                    distance,
                    state.cutoff,
                    &mut state.eligible,
                    has_changed,
                    &mut state.is_changed,
                    &mut state.visit,
                );
                Ok(())
            },
        )?;
        let mut eligible = state.eligible;
        if has_changed && !eligible {
            eligible =
                self.any_unmasked_unchanged(mask, count, required_words, &mut state.is_changed);
        }
        Ok(eligible)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn score_exrabitq_with_prepared_masked<const RABITQ_BITS: usize, F, V>(
        &self,
        bits: exrabitq::ExRaBitQBits,
        q_norm_sq: f64,
        kernel: &PreparedRaBitQTables<RABITQ_BITS>,
        cutoff: &mut f64,
        has_changed: bool,
        is_changed: F,
        mask: &[u64],
        required_words: usize,
        visit: V,
    ) -> Result<bool>
    where
        F: FnMut(&str) -> bool,
        V: FnMut(u32, u32, u64, &str, f64, &mut f64),
    {
        let count = self.pages.len();
        if count == 0 {
            return Ok(false);
        }
        let (total_bits, stride, plane_words, _) = self.validate_exrabitq_layout(count, bits)?;
        match kernel {
            PreparedRaBitQTables::BitPlane(tables) => {
                if tables.words() != plane_words {
                    return Err(corrupt("invalid ExRaBitQ BitPlane word stride"));
                }
                if self.row_weighted_popcnt.len() < count {
                    return Err(corrupt("invalid compact candidate ExRaBitQ layout"));
                }
                // `exrabitq_dot_4_rows` beats single-row `exrabitq_dot_1` across both short (`128d`)
                // and long (`768d+`) vectors for both clustered and scattered masks (1.14x-2.54x on
                // ARM64), so always dispatch masked ExRaBitQ BitPlane scoring through batch-4.
                match bits {
                    exrabitq::ExRaBitQBits::TwoBit => self
                        .score_exrabitq_bitplane_rows_masked::<RABITQ_BITS, 2, _, _>(
                            count,
                            stride,
                            q_norm_sq,
                            tables,
                            cutoff,
                            has_changed,
                            is_changed,
                            mask,
                            required_words,
                            visit,
                        ),
                    exrabitq::ExRaBitQBits::FourBit => self
                        .score_exrabitq_bitplane_rows_masked::<RABITQ_BITS, 4, _, _>(
                            count,
                            stride,
                            q_norm_sq,
                            tables,
                            cutoff,
                            has_changed,
                            is_changed,
                            mask,
                            required_words,
                            visit,
                        ),
                }
            }
            PreparedRaBitQTables::NibbleF32(tables) => self.score_masked_rows(
                count,
                cutoff,
                has_changed,
                is_changed,
                mask,
                required_words,
                visit,
                |i, _| {
                    let row_words = &self.codes_u64[i * stride..(i + 1) * stride];
                    self.score_exrabitq_nibble_f32_row(
                        i,
                        row_words,
                        total_bits,
                        plane_words,
                        q_norm_sq,
                        tables,
                    )
                    .map(Some)
                },
            ),
            PreparedRaBitQTables::FallbackF64(tables_f64) => self.score_masked_rows(
                count,
                cutoff,
                has_changed,
                is_changed,
                mask,
                required_words,
                visit,
                |i, _| {
                    let row_words = &self.codes_u64[i * stride..(i + 1) * stride];
                    self.score_exrabitq_fallback_f64_row(
                        i,
                        row_words,
                        total_bits,
                        plane_words,
                        q_norm_sq,
                        tables_f64,
                    )
                    .map(Some)
                },
            ),
        }
    }
}

fn build_one_bit_nibble_tables_into(values: &[f64], out: &mut Vec<([f64; 16], [f64; 16])>) {
    out.clear();
    out.extend(values.chunks(8).map(|byte_values| {
        let split = 4.min(byte_values.len());
        let (lo, hi) = byte_values.split_at(split);
        (sign_nibble_table(lo), sign_nibble_table(hi))
    }));
}

fn build_one_bit_nibble_tables(values: &[f64]) -> Vec<([f64; 16], [f64; 16])> {
    let mut out = Vec::with_capacity(values.len().div_ceil(8));
    build_one_bit_nibble_tables_into(values, &mut out);
    out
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
        for encoding in [
            Encoding::Int8,
            Encoding::OneBit,
            Encoding::RaBitQ,
            Encoding::ExRaBitQ2,
            Encoding::ExRaBitQ4,
        ] {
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
            let tol = match encoding {
                Encoding::RaBitQ => 1e-3,
                Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4 => 1e-2,
                Encoding::Int8 | Encoding::OneBit => 1e-10,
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
        for encoding in [
            Encoding::Int8,
            Encoding::OneBit,
            Encoding::RaBitQ,
            Encoding::ExRaBitQ2,
            Encoding::ExRaBitQ4,
        ] {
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

    #[test]
    fn one_bit_scores_stay_finite_and_nonnegative_for_extreme_intervals() {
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

    #[test]
    fn one_bit_nibble_lut_matches_exact_f64_reference_across_dimensions() {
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

    #[test]
    fn rabitq_768d_cosine_and_euclidean_top64_rerank_achieves_high_recall() {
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
            let owned_pages: Vec<OwnedPage> = payloads
                .iter()
                .map(|p| decode_owned(p, Encoding::RaBitQ, DIM).unwrap())
                .collect();
            let c_rot = rabitq::rotate(DIM, &center).unwrap();

            let mut total_hits = 0usize;
            let mut bp4_hits = 0usize;
            let mut bp5_hits = 0usize;
            let mut bp6_hits = 0usize;
            for query in &queries {
                let q_norm = (metric == Metric::Cosine).then(|| l2_norm(query));
                let q_rel: Vec<f64> = residual_with_norm(query, &center, q_norm).collect();
                let q_coord = crate::centroids::coordinates(metric, query);
                let q_rot = rabitq::rotate(DIM, &q_coord).unwrap();
                let q_rel_norm_sq: f64 = q_rel.iter().map(|v| v * v).sum();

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

                let eval_bp = |bits: usize| -> usize {
                    let mut approx_bp: Vec<(f64, String)> = Vec::with_capacity(NUM_ITEMS);
                    for page in &owned_pages {
                        let mut cutoff = f64::INFINITY;
                        match bits {
                            4 => page
                                .score_with_threshold_prepared::<4, _, _>(
                                    None,
                                    metric,
                                    query,
                                    Some(&q_rot),
                                    Some(&c_rot),
                                    Some(q_rel_norm_sq),
                                    &mut cutoff,
                                    false,
                                    |_| false,
                                    |_, _, key, score, _| approx_bp.push((score, key.to_string())),
                                )
                                .unwrap(),
                            5 => page
                                .score_with_threshold_prepared::<5, _, _>(
                                    None,
                                    metric,
                                    query,
                                    Some(&q_rot),
                                    Some(&c_rot),
                                    Some(q_rel_norm_sq),
                                    &mut cutoff,
                                    false,
                                    |_| false,
                                    |_, _, key, score, _| approx_bp.push((score, key.to_string())),
                                )
                                .unwrap(),
                            _ => page
                                .score_with_threshold_prepared::<6, _, _>(
                                    None,
                                    metric,
                                    query,
                                    Some(&q_rot),
                                    Some(&c_rot),
                                    Some(q_rel_norm_sq),
                                    &mut cutoff,
                                    false,
                                    |_| false,
                                    |_, _, key, score, _| approx_bp.push((score, key.to_string())),
                                )
                                .unwrap(),
                        };
                    }
                    approx_bp.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let mut reranked_bp: Vec<(f64, String)> = approx_bp
                        .into_iter()
                        .take(RERANK_K)
                        .map(|(_, key)| {
                            let idx: usize = key["doc-".len()..].parse().unwrap();
                            let doc = &docs[idx];
                            let d_norm =
                                (metric == Metric::Cosine).then(|| l2_norm(&doc.document.vector));
                            let dist: f64 =
                                residual_with_norm(&doc.document.vector, &center, d_norm)
                                    .zip(&q_rel)
                                    .map(|(a, b)| (a - b) * (a - b))
                                    .sum();
                            (dist, key)
                        })
                        .collect();
                    reranked_bp.sort_by(|a, b| a.0.total_cmp(&b.0));
                    reranked_bp
                        .iter()
                        .take(TOP_K)
                        .filter(|(_, k)| truth.contains(&k.as_str()))
                        .count()
                };
                bp4_hits += eval_bp(4);
                bp5_hits += eval_bp(5);
                bp6_hits += eval_bp(6);
            }

            let recall = total_hits as f64 / (NUM_QUERIES * TOP_K) as f64;
            let r4 = bp4_hits as f64 / (NUM_QUERIES * TOP_K) as f64;
            let r5 = bp5_hits as f64 / (NUM_QUERIES * TOP_K) as f64;
            let r6 = bp6_hits as f64 / (NUM_QUERIES * TOP_K) as f64;
            println!(
                "RaBitQ 768d {metric:?} top-{RERANK_K} recall@{TOP_K}: exact={recall:.4} bp4={r4:.4} bp5={r5:.4} bp6={r6:.4}"
            );
            assert!(
                recall >= 0.96,
                "RaBitQ 768d {metric:?} top-{RERANK_K} rerank recall@{TOP_K}={recall:.4} < 0.96"
            );
            assert!(r4 >= 0.96, "bp4 recall {r4:.4} < 0.96");
            assert!(r5 >= 0.96, "bp5 recall {r5:.4} < 0.96");
            assert!(r6 >= 0.96, "bp6 recall {r6:.4} < 0.96");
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
            assert!(matches!(
                decode_owned(&mutated, encoding, dim),
                Err(Error::Corrupt(_))
            ));
        }
    }

    #[test]
    fn owned_page_matches_borrowed_page_across_encodings_and_prepared_rotation() {
        let dim = 128;
        let center: Vec<f64> = (0..dim).map(|i| ((i % 7) as f64 - 3.0) * 0.05).collect();
        let query: Vec<f32> = (0..dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1 + 1.0)
            .collect();
        let docs: Vec<VersionedDocument> = (0..11)
            .map(|r| {
                let mut doc = record(
                    &format!("row-{r:02}"),
                    (0..dim)
                        .map(|i| (((i + r * 3) % 13) as f32 - 6.0) * 0.12 + 1.0)
                        .collect(),
                );
                doc.sequence = (r + 1) as u64;
                doc
            })
            .collect();

        for (encoding, metric) in [
            (Encoding::Int8, Metric::Euclidean),
            (Encoding::Int8, Metric::Cosine),
            (Encoding::OneBit, Metric::Euclidean),
            (Encoding::RaBitQ, Metric::Euclidean),
            (Encoding::RaBitQ, Metric::Cosine),
        ] {
            let payload = encode_with_metric(
                encoding,
                metric,
                &center,
                dim,
                docs.iter().enumerate().map(|(i, d)| (i as u32 + 2, d)),
            )
            .unwrap();
            let borrowed = decode(&payload, encoding, dim).unwrap();
            let owned = decode_owned(&payload, encoding, dim).unwrap();
            assert_eq!(owned.len(), docs.len());
            assert_eq!(owned.max_ordinal(), docs.len() as u32 + 1);
            assert_eq!(owned.max_sequence(), docs.len() as u64);

            let mut expected = Vec::new();
            borrowed
                .score_with_metric(&center, metric, &query, |p, s, k, d| {
                    expected.push((p, s, k.to_string(), d));
                })
                .unwrap();

            let mut actual = Vec::new();
            owned
                .score_with_metric(&center, metric, &query, |p, s, k, d| {
                    actual.push((p, s, k.to_string(), d));
                })
                .unwrap();
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(&expected) {
                assert_eq!((a.0, a.1, &a.2), (e.0, e.1, &e.2));
                let tol = if encoding == Encoding::RaBitQ {
                    e.3.abs().max(1.0) * 1e-4
                } else {
                    1e-10
                };
                assert!(
                    (a.3 - e.3).abs() <= tol,
                    "{encoding:?}/{metric:?}: owned={} borrowed={}",
                    a.3,
                    e.3
                );
            }

            if encoding == Encoding::RaBitQ {
                let q_coord = crate::centroids::coordinates(metric, &query);
                let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
                let c_rot = rabitq::rotate(dim, &center).unwrap();
                let mut prepared = Vec::new();
                owned
                    .score_with_metric_prepared(
                        &center,
                        metric,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        |p, s, k, d| prepared.push((p, s, k.to_string(), d)),
                    )
                    .unwrap();
                for (a, e) in prepared.iter().zip(&expected) {
                    assert_eq!((a.0, a.1, &a.2), (e.0, e.1, &e.2));
                    let tol = e.3.abs().max(1.0) * 1e-4;
                    assert!((a.3 - e.3).abs() <= tol);
                }
            }
        }
    }

    #[test]
    #[ignore = "CPU/assembly microbenchmark measuring 768d RaBitQ legacy decode+score vs OwnedPage+NibbleTablesF32"]
    fn rabitq_scoring_kernel_comparison_bench() {
        let dim = 768;
        let clusters = 24;
        let rows_per_cluster = 512;
        let queries = 20;
        let center: Vec<f64> = (0..dim).map(|i| ((i % 19) as f64 - 9.0) * 0.03).collect();
        let norm_c = center.iter().map(|v| v * v).sum::<f64>().sqrt();
        let center_unit: Vec<f64> = center.iter().map(|v| v / norm_c).collect();
        let docs: Vec<VersionedDocument> = (0..rows_per_cluster)
            .map(|r| {
                let mut d = record(
                    &format!("doc-{r:04}"),
                    (0..dim)
                        .map(|i| (((i * 7 + r * 13) % 31) as f32 - 15.0) * 0.05)
                        .collect(),
                );
                d.sequence = (r + 1) as u64;
                d
            })
            .collect();
        let payload = encode_with_metric(
            Encoding::RaBitQ,
            Metric::Cosine,
            &center_unit,
            dim,
            docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
        let c_rot = rabitq::rotate(dim, &center_unit).unwrap();
        let query: Vec<f32> = (0..dim)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.07)
            .collect();
        let total_vecs = (queries * clusters * rows_per_cluster) as f64;

        let t_legacy = std::time::Instant::now();
        let mut legacy_acc = 0.0_f64;
        for _ in 0..queries {
            for _ in 0..clusters {
                let page = decode(&payload, Encoding::RaBitQ, dim).unwrap();
                page.score_with_metric(&center_unit, Metric::Cosine, &query, |_, _, _, dist| {
                    legacy_acc += dist;
                })
                .unwrap();
            }
        }
        let legacy_dt = t_legacy.elapsed();

        let t_nibble = std::time::Instant::now();
        let mut nibble_acc = 0.0_f64;
        for _ in 0..queries {
            let q_coord = crate::centroids::coordinates(Metric::Cosine, &query);
            let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
            for _ in 0..clusters {
                owned
                    .score_with_metric_prepared(
                        &center_unit,
                        Metric::Cosine,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        |_, _, _, dist| {
                            nibble_acc += dist;
                        },
                    )
                    .unwrap();
            }
        }
        let nibble_dt = t_nibble.elapsed();

        let bench_bp = |bits: usize| -> (std::time::Duration, f64) {
            let t = std::time::Instant::now();
            let mut acc = 0.0_f64;
            for _ in 0..queries {
                let q_coord = crate::centroids::coordinates(Metric::Cosine, &query);
                let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
                let q_rel_norm_sq = crate::centroids::squared_distance(&center_unit, &q_coord);
                for _ in 0..clusters {
                    let mut cutoff = f64::INFINITY;
                    match bits {
                        4 => owned
                            .score_with_threshold_prepared::<4, _, _>(
                                None,
                                Metric::Cosine,
                                &query,
                                Some(&q_rot),
                                Some(&c_rot),
                                Some(q_rel_norm_sq),
                                &mut cutoff,
                                false,
                                |_| false,
                                |_, _, _, dist, _| acc += dist,
                            )
                            .unwrap(),
                        5 => owned
                            .score_with_threshold_prepared::<5, _, _>(
                                None,
                                Metric::Cosine,
                                &query,
                                Some(&q_rot),
                                Some(&c_rot),
                                Some(q_rel_norm_sq),
                                &mut cutoff,
                                false,
                                |_| false,
                                |_, _, _, dist, _| acc += dist,
                            )
                            .unwrap(),
                        _ => owned
                            .score_with_threshold_prepared::<6, _, _>(
                                None,
                                Metric::Cosine,
                                &query,
                                Some(&q_rot),
                                Some(&c_rot),
                                Some(q_rel_norm_sq),
                                &mut cutoff,
                                false,
                                |_| false,
                                |_, _, _, dist, _| acc += dist,
                            )
                            .unwrap(),
                    };
                }
            }
            (t.elapsed(), acc)
        };
        let (bp4_dt, bp4_acc) = bench_bp(4);
        let (bp5_dt, bp5_acc) = bench_bp(5);
        let (bp6_dt, bp6_acc) = bench_bp(6);

        let bench_bp_topk = |bits: usize| -> (std::time::Duration, f64) {
            let t = std::time::Instant::now();
            let mut acc = 0.0_f64;
            let mut heap: Vec<f64> = Vec::with_capacity(65);
            for _ in 0..queries {
                let q_coord = crate::centroids::coordinates(Metric::Cosine, &query);
                let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
                let q_rel_norm_sq = crate::centroids::squared_distance(&center_unit, &q_coord);
                let mut cutoff = f64::INFINITY;
                heap.clear();
                for _ in 0..clusters {
                    let mut on_hit = |_: u32, _: u64, _: &str, dist: f64, cur_cutoff: &mut f64| {
                        acc += dist;
                        if heap.len() < 64 {
                            heap.push(dist);
                            if heap.len() == 64 {
                                heap.sort_by(f64::total_cmp);
                                *cur_cutoff = heap[63];
                            }
                        } else if dist < heap[63] {
                            let pos = heap.partition_point(|&x| x <= dist).min(63);
                            heap.copy_within(pos..63, pos + 1);
                            heap[pos] = dist;
                            *cur_cutoff = heap[63];
                        }
                    };
                    match bits {
                        4 => owned
                            .score_with_threshold_prepared::<4, _, _>(
                                None,
                                Metric::Cosine,
                                &query,
                                Some(&q_rot),
                                Some(&c_rot),
                                Some(q_rel_norm_sq),
                                &mut cutoff,
                                false,
                                |_| false,
                                &mut on_hit,
                            )
                            .unwrap(),
                        _ => owned
                            .score_with_threshold_prepared::<5, _, _>(
                                None,
                                Metric::Cosine,
                                &query,
                                Some(&q_rot),
                                Some(&c_rot),
                                Some(q_rel_norm_sq),
                                &mut cutoff,
                                false,
                                |_| false,
                                &mut on_hit,
                            )
                            .unwrap(),
                    };
                }
            }
            (t.elapsed(), acc)
        };
        let (bp4_topk_dt, bp4_topk_acc) = bench_bp_topk(4);
        let (bp5_topk_dt, bp5_topk_acc) = bench_bp_topk(5);

        std::hint::black_box((
            legacy_acc,
            nibble_acc,
            bp4_acc,
            bp5_acc,
            bp6_acc,
            bp4_topk_acc,
            bp5_topk_acc,
        ));
        let legacy_ms = legacy_dt.as_secs_f64() * 1e3 / queries as f64;
        let nibble_ms = nibble_dt.as_secs_f64() * 1e3 / queries as f64;
        let legacy_ns_vec = legacy_dt.as_nanos() as f64 / total_vecs;
        let nibble_ns_vec = nibble_dt.as_nanos() as f64 / total_vecs;
        println!(
            "rabitq_scoring_kernel_comparison_bench (768d, 24x512=12288 vecs/query, {queries} queries): legacy={legacy_ms:.2} ms/q ({legacy_ns_vec:.1} ns/vec) | nibble_u64={nibble_ms:.2} ms/q ({nibble_ns_vec:.1} ns/vec) | bp4={:.2}ms ({:.1} ns/v) | bp5={:.2}ms ({:.1} ns/v) | bp6={:.2}ms ({:.1} ns/v) | bp4_topk64={:.2}ms ({:.1} ns/v) | bp5_topk64={:.2}ms ({:.1} ns/v)",
            bp4_dt.as_secs_f64() * 1e3 / queries as f64,
            bp4_dt.as_nanos() as f64 / total_vecs,
            bp5_dt.as_secs_f64() * 1e3 / queries as f64,
            bp5_dt.as_nanos() as f64 / total_vecs,
            bp6_dt.as_secs_f64() * 1e3 / queries as f64,
            bp6_dt.as_nanos() as f64 / total_vecs,
            bp4_topk_dt.as_secs_f64() * 1e3 / queries as f64,
            bp4_topk_dt.as_nanos() as f64 / total_vecs,
            bp5_topk_dt.as_secs_f64() * 1e3 / queries as f64,
            bp5_topk_dt.as_nanos() as f64 / total_vecs,
        );
    }

    fn assert_bit_plane_threshold_and_top_k_parity<const BITS: usize>() {
        for (dim, row_count) in [
            (128_usize, 19_usize),
            (256, 25),
            (512, 37),
            (768, 63),
            (1536, 29),
        ] {
            for metric in [Metric::Cosine, Metric::Euclidean] {
                let center: Vec<f64> = (0..dim)
                    .map(|i| (((i * 7 + 3) % 19) as f64 - 9.0) * 0.04)
                    .collect();
                let mut docs = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let mut vec_vals: Vec<f32> = (0..dim)
                        .map(|i| {
                            let base = center[i] as f32;
                            let jitter = (((r * 23 + i * 13 + 5) % 41) as f32 - 20.0) * 0.06;
                            if r % 9 == 0 {
                                base + jitter * 0.05
                            } else if r % 5 == 0 {
                                -base + jitter
                            } else {
                                base + jitter
                            }
                        })
                        .collect();
                    if r == 0 {
                        // Also include a near-zero residual row.
                        vec_vals = center.iter().map(|&v| v as f32).collect();
                    }
                    let mut doc = record(&format!("k-{r:03}"), vec_vals);
                    doc.sequence = (r + 1) as u64;
                    docs.push(doc);
                }

                let payload = encode_with_metric(
                    Encoding::RaBitQ,
                    metric,
                    &center,
                    dim,
                    docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
                )
                .unwrap();
                let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();

                let query: Vec<f32> = (0..dim)
                    .map(|i| center[i] as f32 + (((i * 11 + 1) % 17) as f32 - 8.0) * 0.02)
                    .collect();
                let q_coord = crate::centroids::coordinates(metric, &query);
                let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
                let c_rot = rabitq::rotate(dim, &center).unwrap();
                let q_norm = (metric == Metric::Cosine).then(|| l2_norm(&query));
                let q_rel_norm_sq: f64 = residual_with_norm(&query, &center, q_norm)
                    .map(|v| v * v)
                    .sum();

                let mut inf_cutoff = f64::INFINITY;
                let mut full_scores: Vec<(u32, u64, String, f64)> = Vec::new();
                let full_eligible = owned
                    .score_with_threshold_prepared::<BITS, _, _>(
                        None,
                        metric,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        &mut inf_cutoff,
                        false,
                        |_| false,
                        |p, s, k, d, _| full_scores.push((p, s, k.to_string(), d)),
                    )
                    .unwrap();
                assert!(full_eligible);
                assert_eq!(full_scores.len(), row_count);

                // Sort full scores to derive realistic tight cutoffs (e.g. top-1, top-5, median, zero).
                let mut sorted_dists: Vec<f64> = full_scores.iter().map(|x| x.3).collect();
                sorted_dists.sort_by(f64::total_cmp);

                for cutoff_val in [
                    0.0,
                    sorted_dists[0],
                    sorted_dists[4.min(row_count - 1)],
                    sorted_dists[row_count / 2],
                    sorted_dists[row_count - 1],
                ] {
                    let mut pruned_cutoff = cutoff_val;
                    let mut got_scores: Vec<(u32, u64, String, f64)> = Vec::new();
                    let eligible = owned
                        .score_with_threshold_prepared::<BITS, _, _>(
                            None,
                            metric,
                            &query,
                            Some(&q_rot),
                            Some(&c_rot),
                            Some(q_rel_norm_sq),
                            &mut pruned_cutoff,
                            false,
                            |_| false,
                            |p, s, k, d, _| got_scores.push((p, s, k.to_string(), d)),
                        )
                        .unwrap();
                    assert!(eligible);
                    let expected: Vec<(u32, u64, String, f64)> = full_scores
                        .iter()
                        .filter(|x| x.3 <= cutoff_val)
                        .cloned()
                        .collect();
                    assert_eq!(
                        got_scores.len(),
                        expected.len(),
                        "bits={BITS} dim={dim} metric={metric:?} cutoff={cutoff_val}"
                    );
                    for (g, e) in got_scores.iter().zip(&expected) {
                        assert_eq!((g.0, g.1, &g.2), (e.0, e.1, &e.2));
                        assert_eq!(
                            g.3.to_bits(),
                            e.3.to_bits(),
                            "bits={BITS} dim={dim} metric={metric:?} key={} score bit mismatch",
                            e.2
                        );
                    }
                }

                // Dynamic top-k heap cutoff tightening parity (and non-prepared rotation path).
                let top_k = 5_usize;
                let mut ref_heap: Vec<(f64, String)> =
                    full_scores.iter().map(|x| (x.3, x.2.clone())).collect();
                ref_heap.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                ref_heap.truncate(top_k);

                let mut dyn_cutoff = sorted_dists[row_count - 1] + 1.0;
                let mut dyn_heap: Vec<(f64, String)> = Vec::new();
                owned
                    .score_with_threshold_prepared::<BITS, _, _>(
                        Some(&center),
                        metric,
                        &query,
                        None,
                        None,
                        None,
                        &mut dyn_cutoff,
                        false,
                        |_| false,
                        |_, _, key, dist, cur_cutoff| {
                            dyn_heap.push((dist, key.to_string()));
                            dyn_heap
                                .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                            if dyn_heap.len() > top_k {
                                dyn_heap.truncate(top_k);
                            }
                            if dyn_heap.len() == top_k {
                                *cur_cutoff = dyn_heap.last().unwrap().0;
                            }
                        },
                    )
                    .unwrap();
                assert_eq!(dyn_heap.len(), ref_heap.len());
                for (g, e) in dyn_heap.iter().zip(&ref_heap) {
                    assert_eq!(
                        g.1, e.1,
                        "bits={BITS} dim={dim} metric={metric:?} top-k key mismatch"
                    );
                    assert_eq!(g.0.to_bits(), e.0.to_bits());
                }

                // `has_changed = true` parity: even when every row is pruned by a tiny cutoff,
                // `eligible` must still be `true` iff at least one unchanged row exists.
                let mut tight = -1.0_f64;
                let all_changed = owned
                    .score_with_threshold_prepared::<BITS, _, _>(
                        None,
                        metric,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        &mut tight,
                        true,
                        |_| true,
                        |_, _, _, _, _| panic!("no row should pass negative cutoff"),
                    )
                    .unwrap();
                assert!(!all_changed);

                let mut tight2 = -1.0_f64;
                let last_key = format!("k-{:03}", row_count - 1);
                let one_unchanged = owned
                    .score_with_threshold_prepared::<BITS, _, _>(
                        None,
                        metric,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        &mut tight2,
                        true,
                        |k| k != last_key,
                        |_, _, _, _, _| panic!("no row should pass negative cutoff"),
                    )
                    .unwrap();
                assert!(one_unchanged);
            }
        }
    }

    #[test]
    fn bit_plane_5_two_stage_pruning_matches_full_scoring_and_top_k_parity() {
        assert_bit_plane_threshold_and_top_k_parity::<5>();
    }

    #[test]
    fn bit_plane_4_and_6_threshold_scoring_match_full_and_top_k_parity() {
        assert_bit_plane_threshold_and_top_k_parity::<4>();
        assert_bit_plane_threshold_and_top_k_parity::<6>();
    }

    #[test]
    fn prepared_rabitq_tables_and_prevalidated_query_match_unprepared_parity() {
        for metric in [Metric::Cosine, Metric::Euclidean] {
            for dim in [128_usize, 384] {
                let row_count = 37_usize;
                let center: Vec<f64> = (0..dim).map(|i| ((i % 9) as f64 - 4.0) * 0.05).collect();
                let mut docs = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let mut vec_vals = Vec::with_capacity(dim);
                    for (i, &c) in center.iter().enumerate().take(dim) {
                        let d = (((r * 13 + i * 7) % 23) as f32 - 11.0) * 0.04;
                        vec_vals.push(c as f32 + d);
                    }
                    let mut doc = record(&format!("k-{r:03}"), vec_vals);
                    doc.sequence = (r + 1) as u64;
                    docs.push(doc);
                }
                let payload = encode_with_metric(
                    Encoding::RaBitQ,
                    metric,
                    &center,
                    dim,
                    docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
                )
                .unwrap();
                let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
                let query: Vec<f32> = (0..dim)
                    .map(|i| center[i] as f32 + (((i * 5 + 3) % 19) as f32 - 9.0) * 0.02)
                    .collect();
                let q_coord = crate::centroids::coordinates(metric, &query);
                let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
                let c_rot = rabitq::rotate(dim, &center).unwrap();
                let q_norm = (metric == Metric::Cosine).then(|| l2_norm(&query));
                let q_rel_norm_sq: f64 = residual_with_norm(&query, &center, q_norm)
                    .map(|v| v * v)
                    .sum();
                let tables = PreparedRaBitQTables::<4>::from_rotated_diff(dim, &q_rot, &c_rot)
                    .unwrap()
                    .unwrap();

                let mut c_expected = f64::INFINITY;
                let mut expected = Vec::new();
                owned
                    .score_with_threshold_prepared::<4, _, _>(
                        None,
                        metric,
                        &query,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        &mut c_expected,
                        false,
                        |_| false,
                        |p, s, k, d, _| expected.push((p, s, k.to_string(), d)),
                    )
                    .unwrap();

                let mut c_got = f64::INFINITY;
                let mut got = Vec::new();
                owned
                    .score_with_threshold_prepared_with_tables::<4, _, _>(
                        None,
                        metric,
                        &query,
                        Some(q_norm),
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        Some(&tables),
                        &mut c_got,
                        false,
                        |_| false,
                        |p, s, k, d, _| got.push((p, s, k.to_string(), d)),
                    )
                    .unwrap();
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn prepared_rabitq_tables_fill_rotated_diff_f32_with_scratch_covers_nibble_bitplane_and_fallback()
     {
        let mut tables = PreparedRaBitQTables::<4>::boxed_empty_bitplane();
        let mut tables_f64 = PreparedRaBitQTables::<4>::boxed_empty_bitplane();
        let mut scratch = Vec::new();
        let mut scratch_f64 = Vec::new();

        for metric in [Metric::Cosine, Metric::Euclidean] {
            for dim in [128_usize, 384] {
                let row_count = 29_usize;
                let center: Vec<f64> = (0..dim).map(|i| ((i % 9) as f64 - 4.0) * 0.05).collect();
                let mut docs = Vec::with_capacity(row_count);
                for r in 0..row_count {
                    let mut vec_vals = Vec::with_capacity(dim);
                    for (i, &c) in center.iter().enumerate().take(dim) {
                        let d = (((r * 13 + i * 7) % 23) as f32 - 11.0) * 0.04;
                        vec_vals.push(c as f32 + d);
                    }
                    let mut doc = record(&format!("k-{r:03}"), vec_vals);
                    doc.sequence = (r + 1) as u64;
                    docs.push(doc);
                }
                let payload = encode_with_metric(
                    Encoding::RaBitQ,
                    metric,
                    &center,
                    dim,
                    docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
                )
                .unwrap();
                let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
                let query: Vec<f32> = (0..dim)
                    .map(|i| center[i] as f32 + (((i * 5 + 3) % 19) as f32 - 9.0) * 0.02)
                    .collect();
                let q_coord = crate::centroids::coordinates(metric, &query);
                let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
                let c_rot = rabitq::rotate(dim, &center).unwrap();
                let q_rot_f32: Vec<f32> = q_rot.iter().map(|&v| v as f32).collect();
                let c_rot_f32: Vec<f32> = c_rot.iter().map(|&v| v as f32).collect();
                let q_rot_round: Vec<f64> = q_rot_f32.iter().map(|&v| f64::from(v)).collect();
                let c_rot_round: Vec<f64> = c_rot_f32.iter().map(|&v| f64::from(v)).collect();
                let q_norm = (metric == Metric::Cosine).then(|| l2_norm(&query));
                let q_rel_norm_sq: f64 = residual_with_norm(&query, &center, q_norm)
                    .map(|v| v * v)
                    .sum();

                assert!(
                    tables
                        .fill_rotated_diff_f32_with_scratch(
                            dim,
                            &q_rot_f32,
                            &c_rot_f32,
                            &mut scratch
                        )
                        .unwrap()
                );
                assert!(
                    tables_f64
                        .fill_rotated_diff_with_scratch(
                            dim,
                            &q_rot_round,
                            &c_rot_round,
                            &mut scratch_f64,
                        )
                        .unwrap()
                );
                if dim < 256 {
                    assert!(matches!(
                        tables.as_ref(),
                        PreparedRaBitQTables::NibbleF32(_)
                    ));
                } else {
                    assert!(matches!(tables.as_ref(), PreparedRaBitQTables::BitPlane(_)));
                }

                let mut c_expected = f64::INFINITY;
                let mut expected = Vec::new();
                owned
                    .score_with_threshold_prepared_with_tables::<4, _, _>(
                        None,
                        metric,
                        &query,
                        Some(q_norm),
                        Some(&q_rot_round),
                        Some(&c_rot_round),
                        Some(q_rel_norm_sq),
                        Some(tables_f64.as_ref()),
                        &mut c_expected,
                        false,
                        |_| false,
                        |p, s, k, d, _| expected.push((p, s, k.to_string(), d)),
                    )
                    .unwrap();

                let mut c_got = f64::INFINITY;
                let mut got = Vec::new();
                owned
                    .score_with_threshold_prepared_with_tables::<4, _, _>(
                        None,
                        metric,
                        &query,
                        Some(q_norm),
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        Some(tables.as_ref()),
                        &mut c_got,
                        false,
                        |_| false,
                        |p, s, k, d, _| got.push((p, s, k.to_string(), d)),
                    )
                    .unwrap();
                assert_eq!(got, expected);
            }
        }

        // Dimension mismatch returns Ok(false).
        assert!(
            !tables
                .fill_rotated_diff_f32_with_scratch(
                    256,
                    &[0.0_f32; 128],
                    &[0.0_f32; 128],
                    &mut scratch
                )
                .unwrap()
        );

        // Overflowing f32 subtraction falls back to FallbackF64 cleanly for both <256 and >=256.
        for dim in [128_usize, 256] {
            let mut q_ovf = vec![0.0_f32; dim];
            let mut c_ovf = vec![0.0_f32; dim];
            q_ovf[0] = 3.0e38_f32;
            c_ovf[0] = -3.0e38_f32;
            assert!(
                tables
                    .fill_rotated_diff_f32_with_scratch(dim, &q_ovf, &c_ovf, &mut scratch)
                    .unwrap()
            );
            assert!(matches!(
                tables.as_ref(),
                PreparedRaBitQTables::FallbackF64(_)
            ));
            // Refilling an already-FallbackF64 table reuses its NibbleTables storage in place
            // and matches a freshly built f64 reference table.
            q_ovf[1] = 1.5e38_f32;
            assert!(
                tables
                    .fill_rotated_diff_f32_with_scratch(dim, &q_ovf, &c_ovf, &mut scratch)
                    .unwrap()
            );
            assert!(matches!(
                tables.as_ref(),
                PreparedRaBitQTables::FallbackF64(_)
            ));
            let q_ovf_f64: Vec<f64> = q_ovf.iter().map(|&v| f64::from(v)).collect();
            let c_ovf_f64: Vec<f64> = c_ovf.iter().map(|&v| f64::from(v)).collect();
            let mut ref_tables = PreparedRaBitQTables::<4>::boxed_empty_bitplane();
            assert!(
                ref_tables
                    .fill_rotated_diff_with_scratch(dim, &q_ovf_f64, &c_ovf_f64, &mut scratch_f64)
                    .unwrap()
            );
            if let (
                PreparedRaBitQTables::FallbackF64(got),
                PreparedRaBitQTables::FallbackF64(expected),
            ) = (tables.as_ref(), ref_tables.as_ref())
            {
                let code = vec![0xA5_u8; dim.div_ceil(8)];
                assert_eq!(
                    got.sign_dot(&code).unwrap().to_bits(),
                    expected.sign_dot(&code).unwrap().to_bits()
                );
            } else {
                panic!("expected FallbackF64 tables on overflow");
            }
        }
    }

    #[test]
    fn owned_page_prepared_threshold_handles_empty_and_batch_tail_edges() {
        for dim in [128_usize, 256] {
            let center: Vec<f64> = (0..dim).map(|i| ((i % 7) as f64 - 3.0) * 0.05).collect();
            let query: Vec<f32> = (0..dim)
                .map(|i| center[i] as f32 + (((i * 3 + 1) % 13) as f32 - 6.0) * 0.03)
                .collect();
            let q_coord = crate::centroids::coordinates(Metric::Euclidean, &query);
            let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
            let c_rot = rabitq::rotate(dim, &center).unwrap();
            let q_rel_norm_sq: f64 = residual_with_norm(&query, &center, None)
                .map(|v| v * v)
                .sum();
            let tables = PreparedRaBitQTables::<4>::from_rotated_diff(dim, &q_rot, &c_rot)
                .unwrap()
                .unwrap();

            // Synthetic empty OwnedPage must return Ok(false) without touching callbacks.
            let empty_owned = OwnedPage {
                encoding: Encoding::RaBitQ,
                dimension: dim,
                scales: Vec::new(),
                scales_f32: None,
                pages: Vec::new(),
                sequences: Vec::new(),
                keys_buf: String::new(),
                key_offsets: vec![0],
                codes_buf: Vec::new(),
                code_stride: dim.next_power_of_two().div_ceil(8),
                codes_u64: Vec::new(),
                word_stride: dim.next_power_of_two().div_ceil(64),
                row_popcnt: Vec::new(),
                row_weighted_popcnt: Vec::new(),
                int8_row_norm_sq: Vec::new(),
                row_norm_sq: Vec::new(),
                row_neg_two_scale: Vec::new(),
                max_ordinal: 0,
                max_sequence: 0,
            };
            let mut empty_cutoff = f64::INFINITY;
            assert!(
                !empty_owned
                    .score_with_threshold_prepared_with_tables::<4, _, _>(
                        None,
                        Metric::Euclidean,
                        &query,
                        Some(None),
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        Some(&tables),
                        &mut empty_cutoff,
                        false,
                        |_| panic!("is_changed must not be called on empty page"),
                        |_, _, _, _, _| panic!("visit must not be called on empty page"),
                    )
                    .unwrap()
            );

            for row_count in [1_usize, 3, 4, 5, 7, 8, 9] {
                let docs: Vec<VersionedDocument> = (0..row_count)
                    .map(|r| {
                        let vec_vals: Vec<f32> = (0..dim)
                            .map(|i| {
                                center[i] as f32 + (((r * 17 + i * 5) % 29) as f32 - 14.0) * 0.04
                            })
                            .collect();
                        let mut d = record(&format!("row-{r:02}"), vec_vals);
                        d.sequence = (r + 1) as u64;
                        d
                    })
                    .collect();
                let payload = encode_with_metric(
                    Encoding::RaBitQ,
                    Metric::Euclidean,
                    &center,
                    dim,
                    docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
                )
                .unwrap();
                let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();

                let mut inf_cutoff = f64::INFINITY;
                let mut got_inf = Vec::new();
                let eligible = owned
                    .score_with_threshold_prepared_with_tables::<4, _, _>(
                        None,
                        Metric::Euclidean,
                        &query,
                        Some(None),
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        Some(&tables),
                        &mut inf_cutoff,
                        false,
                        |_| panic!("is_changed must not be called when has_changed is false"),
                        |p, s, k, d, _| got_inf.push((p, s, k.to_string(), d)),
                    )
                    .unwrap();
                assert_eq!(eligible, row_count > 0);
                assert_eq!(got_inf.len(), row_count);

                if row_count > 0 {
                    let mut dists: Vec<f64> = got_inf.iter().map(|x| x.3).collect();
                    dists.sort_by(f64::total_cmp);
                    let mut tight_cutoff = dists[row_count / 2];
                    let mut got_tight = Vec::new();
                    let tight_eligible = owned
                        .score_with_threshold_prepared_with_tables::<4, _, _>(
                            None,
                            Metric::Euclidean,
                            &query,
                            Some(None),
                            Some(&q_rot),
                            Some(&c_rot),
                            Some(q_rel_norm_sq),
                            Some(&tables),
                            &mut tight_cutoff,
                            false,
                            |_| false,
                            |p, s, k, d, _| got_tight.push((p, s, k.to_string(), d)),
                        )
                        .unwrap();
                    assert!(tight_eligible);
                    let expected: Vec<_> = got_inf
                        .iter()
                        .filter(|x| x.3 <= tight_cutoff)
                        .cloned()
                        .collect();
                    assert_eq!(got_tight, expected, "dim={dim} row_count={row_count}");
                }
            }

            if dim == 256 {
                // Mismatched larger BitPlaneTables word stride fails closed with Corrupt instead of panicking.
                let bad_q = vec![0.1_f64; 512];
                let bad_c = vec![0.0_f64; 512];
                let bad_tables = PreparedRaBitQTables::<4>::from_rotated_diff(512, &bad_q, &bad_c)
                    .unwrap()
                    .unwrap();
                let doc = record("one", vec![0.25_f32; dim]);
                let payload = encode_with_metric(
                    Encoding::RaBitQ,
                    Metric::Euclidean,
                    &center,
                    dim,
                    std::iter::once((0_u32, &doc)),
                )
                .unwrap();
                let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
                let mut cutoff = f64::INFINITY;
                let err = owned
                    .score_with_threshold_prepared_with_tables::<4, _, _>(
                        None,
                        Metric::Euclidean,
                        &query,
                        Some(None),
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_rel_norm_sq),
                        Some(&bad_tables),
                        &mut cutoff,
                        false,
                        |_| false,
                        |_, _, _, _, _| {},
                    )
                    .unwrap_err();
                assert!(matches!(err, Error::Corrupt(_)));
            }
        }
    }

    #[test]
    fn prepared_cluster_scorer_and_scratch_match_unprepared_across_encodings_and_edge_cases() {
        // Multi-page clusters across Cosine/Euclidean x Int8/OneBit/RaBitQ (both NibbleF32 and BitPlane),
        // exercising ClusterScoringScratch reuse across clusters, tight cutoffs, changed keys, and
        // non-finite / overflow / degenerate edge cases.
        let mut scratch = ClusterScoringScratch::<4>::with_capacity(Encoding::RaBitQ, 256);

        for (encoding, dim) in [
            (Encoding::Int8, 128_usize),
            (Encoding::OneBit, 131_usize),
            (Encoding::RaBitQ, 128_usize),
            (Encoding::RaBitQ, 256_usize),
        ] {
            for metric in [Metric::Cosine, Metric::Euclidean] {
                let center: Vec<f64> = (0..dim).map(|i| ((i % 11) as f64 - 5.0) * 0.04).collect();
                let mut page_docs = Vec::new();
                for page_idx in 0..2_usize {
                    let mut docs = Vec::new();
                    for r in 0..11_usize {
                        let global_r = page_idx * 11 + r;
                        let vec_vals: Vec<f32> = (0..dim)
                            .map(|i| {
                                center[i] as f32
                                    + (((global_r * 13 + i * 7 + page_idx) % 23) as f32 - 11.0)
                                        * 0.03
                            })
                            .collect();
                        let mut doc = record(&format!("k-{page_idx}-{r:02}"), vec_vals);
                        doc.sequence = (global_r + 1) as u64;
                        docs.push(doc);
                    }
                    page_docs.push(docs);
                }

                let owned_pages: Vec<OwnedPage> = page_docs
                    .iter()
                    .enumerate()
                    .map(|(page_idx, docs)| {
                        let payload = encode_with_metric(
                            encoding,
                            metric,
                            &center,
                            dim,
                            docs.iter()
                                .enumerate()
                                .map(|(i, d)| ((page_idx * 11 + i) as u32, d)),
                        )
                        .unwrap();
                        decode_owned(&payload, encoding, dim).unwrap()
                    })
                    .collect();

                let query: Vec<f32> = (0..dim)
                    .map(|i| center[i] as f32 + (((i * 5 + 3) % 19) as f32 - 9.0) * 0.025)
                    .collect();

                // 1) Full-range parity against un-prepared OwnedPage::score_with_metric (0-bit nibble tables).
                let mut expected_full = Vec::new();
                for page in &owned_pages {
                    page.score_with_metric(&center, metric, &query, |p, s, k, d| {
                        expected_full.push((p, s, k.to_string(), d));
                    })
                    .unwrap();
                }

                let mut got_standalone = Vec::new();
                let mut scorer = PreparedClusterScorer::<0>::new(
                    encoding,
                    dim,
                    Some(&center),
                    metric,
                    &query,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                assert_eq!(scorer.encoding(), encoding);
                assert_eq!(scorer.dimension(), dim);
                let mut inf_cutoff = f64::INFINITY;
                for page in &owned_pages {
                    assert!(
                        scorer
                            .score_page(
                                page,
                                &mut inf_cutoff,
                                false,
                                |_| panic!("is_changed must not run when has_changed=false"),
                                |p, s, k, d, _| got_standalone.push((p, s, k.to_string(), d)),
                            )
                            .unwrap()
                    );
                }
                assert_eq!(
                    got_standalone, expected_full,
                    "standalone parity failed for {encoding:?} {metric:?} dim={dim}"
                );

                // 2) Scratch-reused parity with 4-bit bitplanes, tight cutoff, and changed-key filtering.
                let mut expected_bp_inf = Vec::new();
                let mut c_bp_inf = f64::INFINITY;
                for page in &owned_pages {
                    page.score_with_threshold_prepared::<4, _, _>(
                        Some(&center),
                        metric,
                        &query,
                        None,
                        None,
                        None,
                        &mut c_bp_inf,
                        false,
                        |_| false,
                        |p, s, k, d, _| expected_bp_inf.push((p, s, k.to_string(), d)),
                    )
                    .unwrap();
                }
                let mut dists: Vec<f64> = expected_bp_inf.iter().map(|x| x.3).collect();
                dists.sort_by(f64::total_cmp);
                let initial_cutoff = dists[dists.len() / 2];

                let mut exp_cutoff = initial_cutoff;
                let mut exp_filtered = Vec::new();
                let mut exp_eligible = Vec::new();
                for page in &owned_pages {
                    let elig = page
                        .score_with_threshold_prepared_with_tables::<4, _, _>(
                            Some(&center),
                            metric,
                            &query,
                            None,
                            None,
                            None,
                            None,
                            None,
                            &mut exp_cutoff,
                            true,
                            |k| k.ends_with("03"),
                            |p, s, k, d, _| exp_filtered.push((p, s, k.to_string(), d)),
                        )
                        .unwrap();
                    exp_eligible.push(elig);
                }

                let mut got_cutoff = initial_cutoff;
                let mut got_filtered = Vec::new();
                let mut got_eligible = Vec::new();
                let mut scratch_scorer = scratch
                    .prepare(
                        encoding,
                        dim,
                        Some(&center),
                        metric,
                        &query,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                    .unwrap();
                for page in &owned_pages {
                    let elig = scratch_scorer
                        .score_page(
                            page,
                            &mut got_cutoff,
                            true,
                            |k| k.ends_with("03"),
                            |p, s, k, d, _| got_filtered.push((p, s, k.to_string(), d)),
                        )
                        .unwrap();
                    got_eligible.push(elig);
                }
                assert_eq!(got_eligible, exp_eligible);
                assert_eq!(got_filtered, exp_filtered);
                assert_eq!(got_cutoff.to_bits(), exp_cutoff.to_bits());

                // 3) For RaBitQ, also verify precomputed_tables + prevalidated_query_norm parity.
                if encoding == Encoding::RaBitQ {
                    let q_coord = crate::centroids::coordinates(metric, &query);
                    let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
                    let c_rot = rabitq::rotate(dim, &center).unwrap();
                    let q_norm = (metric == Metric::Cosine).then(|| l2_norm(&query));
                    let q_rel_norm_sq: f64 = residual_with_norm(&query, &center, q_norm)
                        .map(|v| v * v)
                        .sum();
                    let tables = PreparedRaBitQTables::<4>::from_rotated_diff(dim, &q_rot, &c_rot)
                        .unwrap()
                        .unwrap();
                    let mut pre_scorer = scratch
                        .prepare(
                            encoding,
                            dim,
                            None,
                            metric,
                            &query,
                            Some(q_norm),
                            Some(&q_rot),
                            Some(&c_rot),
                            Some(q_rel_norm_sq),
                            Some(&tables),
                        )
                        .unwrap();
                    let mut got_pre = Vec::new();
                    let mut c_pre = f64::INFINITY;
                    for page in &owned_pages {
                        assert!(
                            pre_scorer
                                .score_page(
                                    page,
                                    &mut c_pre,
                                    false,
                                    |_| false,
                                    |p, s, k, d, _| got_pre.push((p, s, k.to_string(), d)),
                                )
                                .unwrap()
                        );
                    }
                    let mut exp_pre = Vec::new();
                    let mut c_exp_pre = f64::INFINITY;
                    for page in &owned_pages {
                        page.score_with_threshold_prepared_with_tables::<4, _, _>(
                            None,
                            metric,
                            &query,
                            Some(q_norm),
                            Some(&q_rot),
                            Some(&c_rot),
                            Some(q_rel_norm_sq),
                            Some(&tables),
                            &mut c_exp_pre,
                            false,
                            |_| false,
                            |p, s, k, d, _| exp_pre.push((p, s, k.to_string(), d)),
                        )
                        .unwrap();
                    }
                    assert_eq!(got_pre, exp_pre);
                }
            }
        }

        // Non-finite, zero-norm, missing center, length mismatch, and f32 overflow fallback cases.
        let dim = 16_usize;
        let center = vec![0.0_f64; dim];
        let zero_query = vec![0.0_f32; dim];
        let mut nan_query = vec![1.0_f32; dim];
        nan_query[3] = f32::NAN;
        let mut inf_center = vec![0.0_f64; dim];
        inf_center[1] = f64::INFINITY;

        for encoding in [Encoding::Int8, Encoding::OneBit, Encoding::RaBitQ] {
            // Zero-norm query fails for Cosine, succeeds for Euclidean.
            assert!(matches!(
                PreparedClusterScorer::<4>::new(
                    encoding,
                    dim,
                    Some(&center),
                    Metric::Cosine,
                    &zero_query,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
                Err(Error::Invalid(_))
            ));
            assert!(
                PreparedClusterScorer::<4>::new(
                    encoding,
                    dim,
                    Some(&center),
                    Metric::Euclidean,
                    &zero_query,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .is_ok()
            );

            // Non-finite query fails with Invalid; non-finite center fails with Corrupt.
            assert!(matches!(
                PreparedClusterScorer::<4>::new(
                    encoding,
                    dim,
                    Some(&center),
                    Metric::Euclidean,
                    &nan_query,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
                Err(Error::Invalid(_))
            ));
            assert!(matches!(
                PreparedClusterScorer::<4>::new(
                    encoding,
                    dim,
                    Some(&inf_center),
                    Metric::Euclidean,
                    &zero_query,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
                Err(Error::Corrupt(_))
            ));

            // Missing center fails with Invalid.
            assert!(matches!(
                PreparedClusterScorer::<4>::new(
                    encoding,
                    dim,
                    None,
                    Metric::Euclidean,
                    &zero_query,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
                Err(Error::Invalid(_))
            ));
        }

        // Int8 f32-overflow fallback parity: huge center/query triggers f64 fallback identically.
        let int8_dim = 16_usize;
        let int8_center = vec![-2.0e38_f64; int8_dim];
        let mut doc = record("huge", vec![-2.0e38_f32; int8_dim]);
        doc.sequence = 1;
        let payload = encode_with_metric(
            Encoding::Int8,
            Metric::Euclidean,
            &int8_center,
            int8_dim,
            std::iter::once((0_u32, &doc)),
        )
        .unwrap();
        let huge_page = decode_owned(&payload, Encoding::Int8, int8_dim).unwrap();
        let huge_query = vec![2.0e38_f32; int8_dim];
        let mut exp_huge = Vec::new();
        huge_page
            .score_with_metric(
                &int8_center,
                Metric::Euclidean,
                &huge_query,
                |p, s, k, d| {
                    exp_huge.push((p, s, k.to_string(), d));
                },
            )
            .unwrap();
        let mut huge_scorer = PreparedClusterScorer::<4>::new(
            Encoding::Int8,
            int8_dim,
            Some(&int8_center),
            Metric::Euclidean,
            &huge_query,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let mut got_huge = Vec::new();
        let mut huge_cutoff = f64::INFINITY;
        assert!(
            huge_scorer
                .score_page(
                    &huge_page,
                    &mut huge_cutoff,
                    false,
                    |_| false,
                    |p, s, k, d, _| got_huge.push((p, s, k.to_string(), d)),
                )
                .unwrap()
        );
        assert_eq!(got_huge, exp_huge);

        // Encoding/dimension mismatch passed to score_page fails closed.
        let err = huge_scorer
            .score_page(
                &decode_owned(
                    &encode_with_metric(
                        Encoding::OneBit,
                        Metric::Euclidean,
                        &center,
                        dim,
                        std::iter::once((0_u32, &record("ob", vec![0.0_f32; dim]))),
                    )
                    .unwrap(),
                    Encoding::OneBit,
                    dim,
                )
                .unwrap(),
                &mut huge_cutoff,
                false,
                |_| false,
                |_, _, _, _, _| {},
            )
            .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));

        // Wrong-dimension precomputed RaBitQ tables must fail closed at preparation time.
        let wrong_q_rot = vec![0.25_f64; 256];
        let wrong_c_rot = vec![0.125_f64; 256];
        let wrong_tables =
            PreparedRaBitQTables::<4>::from_rotated_diff(256, &wrong_q_rot, &wrong_c_rot)
                .unwrap()
                .unwrap();
        assert!(matches!(
            PreparedClusterScorer::<4>::new(
                Encoding::RaBitQ,
                512,
                None,
                Metric::Euclidean,
                &vec![0.5_f32; 512],
                None,
                None,
                None,
                Some(1.0),
                Some(&wrong_tables),
            ),
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn exrabitq2_and_exrabitq4_compact_pages_roundtrip_and_match_scalar() {
        for encoding in [Encoding::ExRaBitQ2, Encoding::ExRaBitQ4] {
            for metric in [Metric::Euclidean, Metric::Cosine] {
                for dim in [13_usize, 128, 768] {
                    let mut center = vec![0.0_f64; dim];
                    for (i, c) in center.iter_mut().enumerate() {
                        *c = ((i % 11) as f64 - 5.0) * 0.05;
                    }
                    let mut docs = Vec::with_capacity(9);
                    for r in 0..9usize {
                        let mut v = vec![0.0_f32; dim];
                        for (i, slot) in v.iter_mut().enumerate() {
                            *slot = (((r * 17 + i * 31) % 97) as f32 - 48.0) * 0.02 + 0.1;
                        }
                        let mut doc = record(&format!("ex-{r:02}"), v);
                        doc.sequence = (r + 1) as u64;
                        docs.push(doc);
                    }
                    let payload = encode_with_metric(
                        encoding,
                        metric,
                        &center,
                        dim,
                        docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
                    )
                    .unwrap();
                    let raw_page = decode(&payload, encoding, dim).unwrap();
                    let owned_page = decode_owned(&payload, encoding, dim).unwrap();
                    assert_eq!(owned_page.len(), 9);
                    assert_eq!(owned_page.encoding(), encoding);

                    // Cross-encoding decode must fail closed.
                    let wrong_encoding = if encoding == Encoding::ExRaBitQ2 {
                        Encoding::ExRaBitQ4
                    } else {
                        Encoding::ExRaBitQ2
                    };
                    assert!(matches!(
                        decode(&payload, wrong_encoding, dim),
                        Err(Error::Corrupt(_))
                    ));
                    assert!(matches!(
                        decode_owned(&payload, wrong_encoding, dim),
                        Err(Error::Corrupt(_))
                    ));

                    let mut query = vec![0.0_f32; dim];
                    for (i, slot) in query.iter_mut().enumerate() {
                        *slot = (((i * 19 + 7) % 53) as f32 - 26.0) * 0.03 + 0.05;
                    }
                    let mut raw_scores = Vec::new();
                    raw_page
                        .score_with_metric(&center, metric, &query, |p, s, k, d| {
                            raw_scores.push((p, s, k.to_string(), d));
                        })
                        .unwrap();

                    let mut nibble_scratch =
                        ClusterScoringScratch::<0>::with_capacity(encoding, dim);
                    let mut nibble_scorer = nibble_scratch
                        .prepare(
                            encoding,
                            dim,
                            Some(&center),
                            metric,
                            &query,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                        .unwrap();
                    let mut nibble_scores = Vec::new();
                    let mut cutoff = f64::INFINITY;
                    assert!(
                        nibble_scorer
                            .score_page(
                                &owned_page,
                                &mut cutoff,
                                false,
                                |_| false,
                                |p, s, k, d, _| nibble_scores.push((p, s, k.to_string(), d)),
                            )
                            .unwrap()
                    );
                    assert_eq!(nibble_scores.len(), raw_scores.len());
                    for ((rp, rs, rk, rd), (op, os, ok, od)) in
                        raw_scores.iter().zip(nibble_scores.iter())
                    {
                        assert_eq!((rp, rs, rk), (op, os, ok));
                        let tol = 1e-4 * rd.abs().max(1.0);
                        assert!(
                            (rd - od).abs() <= tol,
                            "ExRaBitQ NibbleF32 drift exceeded tol for dim={dim} {encoding:?}: raw={rd} owned={od}"
                        );
                    }

                    // BitPlaneTables<4> path (used at dim >= 256) reuses prebuilt scratch tables with zero allocs.
                    let mut bp_scratch = ClusterScoringScratch::<4>::with_capacity(encoding, dim);
                    let mut bp_scorer = bp_scratch
                        .prepare(
                            encoding,
                            dim,
                            Some(&center),
                            metric,
                            &query,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                        .unwrap();
                    let mut bp_scores = Vec::new();
                    let mut bp_cutoff = f64::INFINITY;
                    assert!(
                        bp_scorer
                            .score_page(
                                &owned_page,
                                &mut bp_cutoff,
                                false,
                                |_| false,
                                |p, s, k, d, _| bp_scores.push((p, s, k.to_string(), d)),
                            )
                            .unwrap()
                    );
                    assert_eq!(bp_scores.len(), raw_scores.len());
                    for ((rp, rs, rk, rd), (op, os, ok, od)) in
                        raw_scores.iter().zip(bp_scores.iter())
                    {
                        assert_eq!((rp, rs, rk), (op, os, ok));
                        let tol = 0.25 * rd.abs().max(2.0);
                        assert!(
                            (rd - od).abs() <= tol,
                            "ExRaBitQ BitPlane drift exceeded tol for dim={dim} {encoding:?}: raw={rd} owned={od}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn row_in_page_matches_exact_zero_based_order_across_all_encodings_and_paths() {
        let encodings = [
            Encoding::Int8,
            Encoding::OneBit,
            Encoding::RaBitQ,
            Encoding::ExRaBitQ2,
            Encoding::ExRaBitQ4,
        ];
        // Use 11 rows (2 full 4-row batches + 3 scalar tail rows) across both <256 and >=256 dims
        // to exercise NibbleF32, BitPlane, FallbackF64, Int8, and OneBit scan loops.
        let num_rows = 11_usize;
        for &dim in &[16_usize, 256] {
            let center: Vec<f64> = (0..dim).map(|d| ((d % 5) as f64) * 0.25).collect();
            let query: Vec<f32> = (0..dim).map(|d| ((d % 7) as f32) * 0.125 + 0.5).collect();
            let docs: Vec<VersionedDocument> = (0..num_rows)
                .map(|i| {
                    let mut doc = record(
                        &format!("row-{i:02}"),
                        (0..dim)
                            .map(|d| (((i * 13 + d * 7) % 19) as f32) * 0.1 - 0.5)
                            .collect(),
                    );
                    doc.sequence = (i as u64) + 100;
                    doc
                })
                .collect();
            let indexed_rows: Vec<(u32, &VersionedDocument)> = docs
                .iter()
                .enumerate()
                .map(|(i, d)| ((i * 2 + 1) as u32, d))
                .collect();

            for &encoding in &encodings {
                let payload = encode_with_metric(
                    encoding,
                    Metric::Euclidean,
                    &center,
                    dim,
                    indexed_rows.iter().copied(),
                )
                .unwrap();

                let borrowed = decode(&payload, encoding, dim).unwrap();
                let mut borrowed_rows = Vec::new();
                borrowed
                    .score_with_metric_rows(
                        &center,
                        Metric::Euclidean,
                        &query,
                        |row_in_page, page_ord, seq, key, dist| {
                            assert!(dist.is_finite());
                            borrowed_rows.push((row_in_page, page_ord, seq, key.to_string()));
                        },
                    )
                    .unwrap();
                assert_eq!(borrowed_rows.len(), num_rows, "{encoding:?} dim={dim}");
                for (expected_idx, (row_in_page, page_ord, seq, key)) in
                    borrowed_rows.iter().enumerate()
                {
                    assert_eq!(
                        *row_in_page as usize, expected_idx,
                        "{encoding:?} dim={dim}"
                    );
                    assert_eq!(*page_ord, (expected_idx * 2 + 1) as u32);
                    assert_eq!(*seq, (expected_idx as u64) + 100);
                    assert_eq!(key, &format!("row-{expected_idx:02}"));
                }

                let owned = decode_owned(&payload, encoding, dim).unwrap();
                let mut scratch = ClusterScoringScratch::<4>::with_capacity(encoding, dim);
                let mut scorer = scratch
                    .prepare(
                        encoding,
                        dim,
                        Some(&center),
                        Metric::Euclidean,
                        &query,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                    .unwrap();
                let mut owned_rows = Vec::new();
                let mut cutoff = f64::INFINITY;
                assert!(
                    scorer
                        .score_page_with_rows(
                            &owned,
                            &mut cutoff,
                            false,
                            |_| false,
                            |row_in_page, page_ord, seq, key, dist, _| {
                                assert!(dist.is_finite());
                                owned_rows.push((row_in_page, page_ord, seq, key.to_string()));
                            },
                        )
                        .unwrap()
                );
                assert_eq!(owned_rows, borrowed_rows, "{encoding:?} dim={dim}");

                // Verify FallbackF64 path directly on RaBitQ/ExRaBitQ when precomputed fallback tables are supplied.
                if matches!(
                    encoding,
                    Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4
                ) {
                    let relative: Vec<f64> = query
                        .iter()
                        .zip(&center)
                        .map(|(&q, &c)| f64::from(q) - c)
                        .collect();
                    let q_rot = rabitq::rotate(dim, &relative).unwrap();
                    let fallback = PreparedRaBitQTables::<4>::FallbackF64(
                        rabitq::NibbleTables::from_rotated(&q_rot).unwrap(),
                    );
                    let mut fb_rows = Vec::new();
                    let mut fb_cutoff = f64::INFINITY;
                    assert!(
                        owned
                            .score_with_threshold_prepared_with_rows::<4, _, _>(
                                Some(&center),
                                Metric::Euclidean,
                                &query,
                                None,
                                None,
                                None,
                                None,
                                Some(&fallback),
                                &mut fb_cutoff,
                                false,
                                |_| false,
                                |row_in_page, page_ord, seq, key, dist, _| {
                                    assert!(dist.is_finite());
                                    fb_rows.push((row_in_page, page_ord, seq, key.to_string()));
                                },
                            )
                            .unwrap()
                    );
                    assert_eq!(fb_rows, borrowed_rows, "FallbackF64 {encoding:?} dim={dim}");
                }
            }
        }
    }

    #[test]
    fn exrabitq_fused_bitplane_scoring_matches_unfused_reference() {
        for encoding in [Encoding::ExRaBitQ2, Encoding::ExRaBitQ4] {
            let total_bits = encoding.exrabitq_bits().unwrap().total_bits();
            for dim in [64_usize, 128, 768] {
                let center: Vec<f64> = (0..dim)
                    .map(|i| (((i * 11 + 3) % 17) as f64 - 8.0) * 0.025)
                    .collect();
                let query: Vec<f32> = (0..dim)
                    .map(|i| center[i] as f32 + (((i * 7 + 5) % 13) as f32 - 6.0) * 0.02)
                    .collect();
                let q_coord = crate::centroids::coordinates(Metric::Euclidean, &query);
                let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
                let c_rot = rabitq::rotate(dim, &center).unwrap();
                let q_rel_norm_sq: f64 = residual_with_norm(&query, &center, None)
                    .map(|v| v * v)
                    .sum();
                let bp = rabitq::BitPlaneTables::<4>::from_rotated_diff(&q_rot, &c_rot)
                    .unwrap()
                    .unwrap();
                let tables = PreparedRaBitQTables::<4>::BitPlane(bp.clone());
                let plane_words = dim.next_power_of_two().div_ceil(64);

                for count in [0_usize, 1, 3, 4, 5, 16, 65] {
                    let owned = if count == 0 {
                        OwnedPage {
                            encoding,
                            dimension: dim,
                            scales: Vec::new(),
                            scales_f32: None,
                            pages: Vec::new(),
                            sequences: Vec::new(),
                            keys_buf: String::new(),
                            key_offsets: vec![0],
                            codes_buf: Vec::new(),
                            code_stride: encoding.code_bytes(dim),
                            codes_u64: Vec::new(),
                            word_stride: plane_words * total_bits,
                            row_popcnt: Vec::new(),
                            row_weighted_popcnt: Vec::new(),
                            int8_row_norm_sq: Vec::new(),
                            row_norm_sq: Vec::new(),
                            row_neg_two_scale: Vec::new(),
                            max_ordinal: 0,
                            max_sequence: 0,
                        }
                    } else {
                        let docs: Vec<VersionedDocument> = (0..count)
                            .map(|r| {
                                let vec_vals: Vec<f32> = (0..dim)
                                    .map(|i| {
                                        center[i] as f32
                                            + (((r * 19 + i * 7) % 29) as f32 - 14.0) * 0.02
                                    })
                                    .collect();
                                let mut doc = record(&format!("row-{r:03}"), vec_vals);
                                doc.sequence = (r + 1) as u64;
                                doc
                            })
                            .collect();
                        let payload = encode_with_metric(
                            encoding,
                            Metric::Euclidean,
                            &center,
                            dim,
                            docs.iter().enumerate().map(|(i, d)| ((i * 3) as u32, d)),
                        )
                        .unwrap();
                        decode_owned(&payload, encoding, dim).unwrap()
                    };

                    assert_eq!(owned.row_weighted_popcnt.len(), count);
                    for (r, &wpop) in owned.row_weighted_popcnt.iter().enumerate() {
                        let expected_wpop = (0..total_bits)
                            .map(|b| {
                                u32::from(owned.row_popcnt[r * total_bits + b])
                                    << (total_bits - 1 - b)
                            })
                            .sum::<u32>();
                        assert_eq!(wpop, expected_wpop);
                    }

                    for has_changed in [false, true] {
                        let mut fused_cutoff = f64::INFINITY;
                        let mut fused_rows = Vec::new();
                        let fused_eligible = owned
                            .score_with_threshold_prepared_with_rows::<4, _, _>(
                                None,
                                Metric::Euclidean,
                                &query,
                                Some(None),
                                Some(&q_rot),
                                Some(&c_rot),
                                Some(q_rel_norm_sq),
                                Some(&tables),
                                &mut fused_cutoff,
                                has_changed,
                                |key| key.ends_with('0') || key.ends_with('2'),
                                |row_in_page, page_ord, seq, key, dist, _| {
                                    fused_rows.push((
                                        row_in_page,
                                        page_ord,
                                        seq,
                                        key.to_string(),
                                        dist,
                                    ));
                                },
                            )
                            .unwrap();

                        // Un-fused reference computed with individual BitPlaneTables::sign_dot calls.
                        let ref_cutoff = f64::INFINITY;
                        let mut ref_eligible = !has_changed && count > 0;
                        let mut ref_rows = Vec::new();
                        for r in 0..count {
                            let row_codes = &owned.codes_u64
                                [r * owned.word_stride..(r + 1) * owned.word_stride];
                            let mut dot_v = 0.0_f64;
                            for b in 0..total_bits {
                                let plane = &row_codes[b * plane_words..(b + 1) * plane_words];
                                let pop = owned.row_popcnt[r * total_bits + b];
                                let weight = f64::from(1_u32 << (total_bits - 1 - b));
                                dot_v += weight * bp.sign_dot(plane, pop);
                            }
                            let dist = (owned.row_norm_sq[r]
                                + q_rel_norm_sq
                                + owned.row_neg_two_scale[r] * dot_v)
                                .max(0.0);
                            let key = owned.row_key(r);
                            let changed = has_changed && (key.ends_with('0') || key.ends_with('2'));
                            if dist <= ref_cutoff {
                                if !changed {
                                    ref_eligible = true;
                                    ref_rows.push((
                                        r as u32,
                                        owned.pages[r],
                                        owned.sequences[r],
                                        key.to_string(),
                                        dist,
                                    ));
                                }
                            } else if !ref_eligible && has_changed && !changed {
                                ref_eligible = true;
                            }
                        }

                        assert_eq!(
                            fused_eligible, ref_eligible,
                            "{encoding:?} dim={dim} count={count} has_changed={has_changed}"
                        );
                        assert_eq!(
                            fused_rows.len(),
                            ref_rows.len(),
                            "{encoding:?} dim={dim} count={count} has_changed={has_changed}"
                        );
                        for (fused, unfused) in fused_rows.iter().zip(ref_rows.iter()) {
                            assert_eq!(
                                (fused.0, fused.1, fused.2, &fused.3),
                                (unfused.0, unfused.1, unfused.2, &unfused.3),
                            );
                            assert!(
                                (fused.4 - unfused.4).abs() <= 1e-11,
                                "{encoding:?} dim={dim} count={count} row={}: fused={} unfused={}",
                                fused.0,
                                fused.4,
                                unfused.4
                            );
                        }
                    }

                    // Truncating row_weighted_popcnt on a non-empty ExRaBitQ page must fail closed.
                    if count > 0 {
                        let mut bad_owned = OwnedPage {
                            encoding: owned.encoding,
                            dimension: owned.dimension,
                            scales: owned.scales.clone(),
                            scales_f32: owned.scales_f32.clone(),
                            pages: owned.pages.clone(),
                            sequences: owned.sequences.clone(),
                            keys_buf: owned.keys_buf.clone(),
                            key_offsets: owned.key_offsets.clone(),
                            codes_buf: owned.codes_buf.clone(),
                            code_stride: owned.code_stride,
                            codes_u64: owned.codes_u64.clone(),
                            word_stride: owned.word_stride,
                            row_popcnt: owned.row_popcnt.clone(),
                            row_weighted_popcnt: Vec::new(),
                            int8_row_norm_sq: owned.int8_row_norm_sq.clone(),
                            row_norm_sq: owned.row_norm_sq.clone(),
                            row_neg_two_scale: owned.row_neg_two_scale.clone(),
                            max_ordinal: owned.max_ordinal,
                            max_sequence: owned.max_sequence,
                        };
                        bad_owned.row_weighted_popcnt.resize(count - 1, 0);
                        let mut bad_cutoff = f64::INFINITY;
                        let err = bad_owned.score_with_threshold_prepared_with_rows::<4, _, _>(
                            None,
                            Metric::Euclidean,
                            &query,
                            Some(None),
                            Some(&q_rot),
                            Some(&c_rot),
                            Some(q_rel_norm_sq),
                            Some(&tables),
                            &mut bad_cutoff,
                            false,
                            |_| false,
                            |_, _, _, _, _, _| {},
                        );
                        assert!(matches!(err, Err(Error::Corrupt(_))));
                    }
                }
            }
        }
    }

    #[test]
    fn compact_candidates_masked_scoring_matches_unmasked_and_preserves_eligible_across_encodings()
    {
        for encoding in [
            Encoding::Int8,
            Encoding::OneBit,
            Encoding::RaBitQ,
            Encoding::ExRaBitQ2,
            Encoding::ExRaBitQ4,
        ] {
            for metric in [Metric::Euclidean, Metric::Cosine] {
                if !encoding.supported(&IndexSchema {
                    version: 1,
                    dimension: 32,
                    metric,
                }) {
                    continue;
                }
                let dim = 32usize;
                let count = 70usize; // Crosses 64-bit word boundary with 6 tail bits.
                let center: Vec<f64> = (0..dim).map(|d| (d as f64) * 0.01 + 0.5).collect();
                let query: Vec<f32> = (0..dim).map(|d| ((d % 7) as f32) * 0.1 + 0.2).collect();
                let docs: Vec<VersionedDocument> = (0..count)
                    .map(|i| VersionedDocument {
                        sequence: (i + 1) as u64,
                        document: Document {
                            key: format!("k-{i:04}"),
                            vector: (0..dim)
                                .map(|d| ((i + d) % 11) as f32 * 0.08 + 0.3)
                                .collect(),
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    })
                    .collect();
                let payload = encode_with_metric(
                    encoding,
                    metric,
                    &center,
                    dim,
                    docs.iter().enumerate().map(|(i, d)| ((i % 4) as u32, d)),
                )
                .unwrap();
                let owned = decode_owned(&payload, encoding, dim).unwrap();
                let borrowed = decode(&payload, encoding, dim).unwrap();

                let mut scratch = ClusterScoringScratch::<4>::with_capacity(encoding, dim);
                let c_rot = matches!(
                    encoding,
                    Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4
                )
                .then(|| rabitq::rotate(dim, &center).unwrap());
                let q_coords = crate::coordinates(metric, &query);
                let q_rot = matches!(
                    encoding,
                    Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4
                )
                .then(|| rabitq::rotate(dim, &q_coords).unwrap());

                // Build a mask covering word 0 and word 1, WITH dirty bits >= count in word 1.
                let mut mask = vec![0_u64; 2];
                for i in [0usize, 3, 17, 63, 64, 69] {
                    mask[i >> 6] |= 1_u64 << (i & 63);
                }
                mask[1] |= 1_u64 << 10; // out-of-range bit 74 >= 70 must be ignored safely

                let is_masked_in = |idx: usize| matches!(idx, 0 | 3 | 17 | 63 | 64 | 69);

                for has_changed in [false, true] {
                    let changed_set =
                        |key: &str| has_changed && (key == "k-0003" || key == "k-0069");

                    let mut unmasked_rows = Vec::new();
                    let mut unmasked_cutoff = f64::INFINITY;
                    let mut scorer = scratch
                        .prepare(
                            encoding,
                            dim,
                            Some(&center),
                            metric,
                            &query,
                            None,
                            q_rot.as_deref(),
                            c_rot.as_deref(),
                            None,
                            None,
                        )
                        .unwrap();
                    let unmasked_eligible = scorer
                        .score_page_with_rows(
                            &owned,
                            &mut unmasked_cutoff,
                            has_changed,
                            changed_set,
                            |row, ord, seq, key, dist, _| {
                                if is_masked_in(row as usize) {
                                    unmasked_rows.push((row, ord, seq, key.to_owned(), dist));
                                }
                            },
                        )
                        .unwrap();

                    let mut masked_rows = Vec::new();
                    let mut masked_cutoff = f64::INFINITY;
                    let mut scorer_m = scratch
                        .prepare(
                            encoding,
                            dim,
                            Some(&center),
                            metric,
                            &query,
                            None,
                            q_rot.as_deref(),
                            c_rot.as_deref(),
                            None,
                            None,
                        )
                        .unwrap();
                    let masked_eligible = scorer_m
                        .score_page_with_rows_masked(
                            &owned,
                            &mut masked_cutoff,
                            has_changed,
                            changed_set,
                            Some(&mask),
                            |row, ord, seq, key, dist, _| {
                                masked_rows.push((row, ord, seq, key.to_owned(), dist));
                            },
                        )
                        .unwrap();

                    assert_eq!(masked_eligible, unmasked_eligible);
                    assert_eq!(masked_rows.len(), unmasked_rows.len());
                    for (m, u) in masked_rows.iter().zip(&unmasked_rows) {
                        assert_eq!((m.0, m.1, m.2, &m.3), (u.0, u.1, u.2, &u.3));
                        let tol = if matches!(
                            encoding,
                            Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4
                        ) {
                            u.4.abs().max(1.0) * 1e-5
                        } else {
                            1e-11
                        };
                        assert!(
                            (m.4 - u.4).abs() <= tol,
                            "{encoding:?} {metric:?} has_changed={has_changed} row={}: masked={} unmasked={}",
                            m.0,
                            m.4,
                            u.4
                        );
                    }
                }

                // Plaintext Page::score_with_metric_rows_masked parity
                let mut unmasked_plain = Vec::new();
                borrowed
                    .score_with_metric_rows(&center, metric, &query, |row, ord, seq, key, dist| {
                        if is_masked_in(row as usize) {
                            unmasked_plain.push((row, ord, seq, key.to_owned(), dist));
                        }
                    })
                    .unwrap();
                let mut masked_plain = Vec::new();
                borrowed
                    .score_with_metric_rows_masked(
                        &center,
                        metric,
                        &query,
                        Some(&mask),
                        |row, ord, seq, key, dist| {
                            masked_plain.push((row, ord, seq, key.to_owned(), dist));
                        },
                    )
                    .unwrap();
                assert_eq!(masked_plain.len(), unmasked_plain.len());
                for (m, u) in masked_plain.iter().zip(&unmasked_plain) {
                    assert_eq!((m.0, m.1, m.2, &m.3), (u.0, u.1, u.2, &u.3));
                    let tol = if matches!(
                        encoding,
                        Encoding::RaBitQ | Encoding::ExRaBitQ2 | Encoding::ExRaBitQ4
                    ) {
                        u.4.abs().max(1.0) * 1e-5
                    } else {
                        1e-11
                    };
                    assert!(
                        (m.4 - u.4).abs() <= tol,
                        "plain {encoding:?} {metric:?} row={}: masked={} unmasked={}",
                        m.0,
                        m.4,
                        u.4
                    );
                }

                // Entirely masked-out populated page still returns eligible=true unless all rows are WAL-changed.
                let empty_mask = vec![0_u64; 2];
                let mut scorer_empty = scratch
                    .prepare(
                        encoding,
                        dim,
                        Some(&center),
                        metric,
                        &query,
                        None,
                        q_rot.as_deref(),
                        c_rot.as_deref(),
                        None,
                        None,
                    )
                    .unwrap();
                let mut c0 = f64::INFINITY;
                let mut visited_any = false;
                assert!(
                    scorer_empty
                        .score_page_with_rows_masked(
                            &owned,
                            &mut c0,
                            false,
                            |_| false,
                            Some(&empty_mask),
                            |_, _, _, _, _, _| visited_any = true,
                        )
                        .unwrap()
                );
                assert!(!visited_any);

                // When masked-in rows are WAL-changed, unmasked non-changed row still makes eligible=true.
                let only_row_0 = vec![1_u64, 0];
                assert!(
                    scorer_empty
                        .score_page_with_rows_masked(
                            &owned,
                            &mut c0,
                            true,
                            |key| key == "k-0000",
                            Some(&only_row_0),
                            |_, _, _, _, _, _| visited_any = true,
                        )
                        .unwrap()
                );
                assert!(!visited_any);

                // When ALL rows in the page are WAL-changed, eligible=false.
                assert!(
                    !scorer_empty
                        .score_page_with_rows_masked(
                            &owned,
                            &mut c0,
                            true,
                            |_| true,
                            Some(&only_row_0),
                            |_, _, _, _, _, _| visited_any = true,
                        )
                        .unwrap()
                );
                assert!(!visited_any);

                // Short mask fails closed with Error::Invalid (no panic).
                assert!(matches!(
                    scorer_empty.score_page_with_rows_masked(
                        &owned,
                        &mut c0,
                        false,
                        |_| false,
                        Some(&[0_u64]),
                        |_, _, _, _, _, _| {},
                    ),
                    Err(Error::Invalid(_))
                ));
                assert!(matches!(
                    borrowed.score_with_metric_rows_masked(
                        &center,
                        metric,
                        &query,
                        Some(&[0_u64]),
                        |_, _, _, _, _| {},
                    ),
                    Err(Error::Invalid(_))
                ));
            }
        }
    }

    #[test]
    fn count_unmasked_unchanged_up_to_validates_mask_and_stops_at_cap() {
        let dim = 4usize;
        let center = vec![0.0_f64; dim];
        let docs: Vec<VersionedDocument> = (0..70)
            .map(|i| VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key: format!("k-{i:04}"),
                    vector: vec![0.1 * (i + 1) as f32; dim],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let payload = encode_with_metric(
            Encoding::Int8,
            Metric::Euclidean,
            &center,
            dim,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        assert_eq!(
            payload_row_count(&payload, Encoding::Int8, dim).unwrap(),
            70
        );
        assert!(matches!(
            payload_row_count(&payload, Encoding::Int8, dim + 1),
            Err(Error::Corrupt(_))
        ));

        let owned = decode_owned(&payload, Encoding::Int8, dim).unwrap();
        let borrowed = decode(&payload, Encoding::Int8, dim).unwrap();
        let scorer = PreparedClusterScorer::<4>::new(
            Encoding::Int8,
            dim,
            Some(&center),
            Metric::Euclidean,
            &[0.0_f32; 4],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Word 0: rows 0, 2 masked IN (bits 0, 2 set); rows 1, 3..63 masked OUT.
        // Word 1: rows 64..69 valid (6 tail bits); mask bits 64..67 set, rows 68, 69 masked OUT.
        let mask = [0b0101_u64, 0b00_1111_u64];
        let is_changed = |k: &str| k == "k-0001" || k == "k-0003" || k == "k-0068";

        // cap=0 returns 0 after validating mask.
        assert_eq!(
            owned
                .count_unmasked_unchanged_up_to(&mask, 0, is_changed)
                .unwrap(),
            0
        );
        assert_eq!(
            borrowed
                .count_unmasked_unchanged_up_to(&mask, 0, is_changed)
                .unwrap(),
            0
        );

        // Early-stop cap stops after finding 2 unmasked unchanged rows (k-0004, k-0005).
        let mut seen = 0usize;
        assert_eq!(
            owned
                .count_unmasked_unchanged_up_to(&mask, 2, |k| {
                    seen += 1;
                    is_changed(k)
                })
                .unwrap(),
            2
        );
        assert_eq!(seen, 4); // k-0001 (changed), k-0003 (changed), k-0004 (ok), k-0005 (ok)

        // Exact full count across both words (62 in word 0 - 2 changed = 60, + 1 in word 1: k-0069 = 61).
        assert_eq!(
            owned
                .count_unmasked_unchanged_up_to(&mask, 100, is_changed)
                .unwrap(),
            61
        );
        assert_eq!(
            borrowed
                .count_unmasked_unchanged_up_to(&mask, 100, is_changed)
                .unwrap(),
            61
        );
        assert_eq!(
            scorer
                .count_unmasked_unchanged_up_to(&owned, &mask, 100, is_changed)
                .unwrap(),
            61
        );

        // Short mask fails closed cleanly with Error::Invalid (even when cap == 0).
        assert!(matches!(
            owned.count_unmasked_unchanged_up_to(&[0_u64], 0, |_| false),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            borrowed.count_unmasked_unchanged_up_to(&[0_u64], 1, |_| false),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            scorer.count_unmasked_unchanged_up_to(&owned, &[0_u64], 1, |_| false),
            Err(Error::Invalid(_))
        ));

        // Scorer dimension/encoding mismatch fails closed with Error::Invalid.
        let wrong_dim_scorer = PreparedClusterScorer::<4>::new(
            Encoding::Int8,
            dim + 1,
            Some(&vec![0.0_f64; dim + 1]),
            Metric::Euclidean,
            &vec![0.0_f32; dim + 1],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(matches!(
            wrong_dim_scorer.count_unmasked_unchanged_up_to(&owned, &mask, 1, |_| false),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn one_bit_negative_cutoff_clamping_parity() {
        let dim = 2usize;
        let center = vec![0.0_f64; dim];
        let metric = Metric::Euclidean;
        let docs = [VersionedDocument {
            sequence: 1,
            document: Document {
                key: "k-0000".to_owned(),
                vector: vec![3.0_f32, 1.0_f32],
                metadata: BTreeMap::new(),
                text: None,
            },
        }];
        let payload = encode_with_metric(
            Encoding::OneBit,
            metric,
            &center,
            dim,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, Encoding::OneBit, dim).unwrap();
        let borrowed = decode(&payload, Encoding::OneBit, dim).unwrap();
        let query = vec![2.0_f32, 2.0_f32];
        let mask = [1_u64];

        let mut page_unmasked = Vec::new();
        borrowed
            .score_with_metric_rows(&center, metric, &query, |row, ord, seq, key, dist| {
                page_unmasked.push((row, ord, seq, key.to_owned(), dist));
            })
            .unwrap();
        let mut page_masked = Vec::new();
        borrowed
            .score_with_metric_rows_masked(
                &center,
                metric,
                &query,
                Some(&mask),
                |row, ord, seq, key, dist| {
                    page_masked.push((row, ord, seq, key.to_owned(), dist));
                },
            )
            .unwrap();
        assert_eq!(page_unmasked.len(), 1);
        assert_eq!(page_masked, page_unmasked);
        assert_eq!(page_unmasked[0].4, 0.0);

        let mut scratch = ClusterScoringScratch::<4>::with_capacity(Encoding::OneBit, dim);

        // At cutoff = -1.0, both unmasked and masked OwnedPage scoring skip the clamped 0.0 distance.
        let mut cutoff_neg_u = -1.0_f64;
        let mut hits_neg_u = Vec::new();
        let mut scorer_neg_u = scratch
            .prepare(
                Encoding::OneBit,
                dim,
                Some(&center),
                metric,
                &query,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert!(
            scorer_neg_u
                .score_page_with_rows(
                    &owned,
                    &mut cutoff_neg_u,
                    false,
                    |_| false,
                    |r, o, s, k, d, _| {
                        hits_neg_u.push((r, o, s, k.to_owned(), d));
                    }
                )
                .unwrap()
        );
        assert!(hits_neg_u.is_empty());

        let mut cutoff_neg_m = -1.0_f64;
        let mut hits_neg_m = Vec::new();
        let mut scorer_neg_m = scratch
            .prepare(
                Encoding::OneBit,
                dim,
                Some(&center),
                metric,
                &query,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert!(
            scorer_neg_m
                .score_page_with_rows_masked(
                    &owned,
                    &mut cutoff_neg_m,
                    false,
                    |_| false,
                    Some(&mask),
                    |r, o, s, k, d, _| {
                        hits_neg_m.push((r, o, s, k.to_owned(), d));
                    },
                )
                .unwrap()
        );
        assert!(hits_neg_m.is_empty());

        // At cutoff = 0.0, both unmasked and masked OwnedPage scoring emit distance 0.0.
        let mut cutoff_zero_u = 0.0_f64;
        let mut hits_zero_u = Vec::new();
        let mut scorer_zero_u = scratch
            .prepare(
                Encoding::OneBit,
                dim,
                Some(&center),
                metric,
                &query,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert!(
            scorer_zero_u
                .score_page_with_rows(
                    &owned,
                    &mut cutoff_zero_u,
                    false,
                    |_| false,
                    |r, o, s, k, d, _| {
                        hits_zero_u.push((r, o, s, k.to_owned(), d));
                    },
                )
                .unwrap()
        );
        assert_eq!(hits_zero_u.len(), 1);
        assert_eq!(hits_zero_u[0].4, 0.0);

        let mut cutoff_zero_m = 0.0_f64;
        let mut hits_zero_m = Vec::new();
        let mut scorer_zero_m = scratch
            .prepare(
                Encoding::OneBit,
                dim,
                Some(&center),
                metric,
                &query,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert!(
            scorer_zero_m
                .score_page_with_rows_masked(
                    &owned,
                    &mut cutoff_zero_m,
                    false,
                    |_| false,
                    Some(&mask),
                    |r, o, s, k, d, _| {
                        hits_zero_m.push((r, o, s, k.to_owned(), d));
                    },
                )
                .unwrap()
        );
        assert_eq!(hits_zero_m, hits_zero_u);
    }

    #[test]
    fn for_each_masked_batch4_emits_strict_ascending_batches_and_tail_ignoring_dirty_bits() {
        let cases: &[(&str, usize, &[usize])] = &[
            ("empty_0", 0, &[]),
            ("count_1_empty", 1, &[]),
            ("count_1_single", 1, &[0]),
            ("count_5_tail_3", 5, &[0, 2, 4]),
            ("count_10_exact_4", 10, &[1, 3, 6, 9]),
            ("count_10_batch4_plus_tail1", 10, &[0, 2, 5, 7, 8]),
            ("cross_64_boundary_7_bits", 70, &[0, 1, 62, 63, 64, 65, 69]),
            ("exact_64_bits", 64, &(0..64).collect::<Vec<_>>()),
        ];

        for &(name, count, set_indices) in cases {
            let required_words = count.div_ceil(64);
            let mut mask = vec![0_u64; required_words.max(1)];
            for &idx in set_indices {
                mask[idx >> 6] |= 1_u64 << (idx & 63);
            }
            // Set dirty bits >= count in the final word to verify tail masking.
            if required_words > 0 && (count & 63) != 0 {
                let dirty_mask = !((1_u64 << (count & 63)) - 1);
                mask[required_words - 1] |= dirty_mask;
            }

            let mut row_order = Vec::new();
            for_each_masked_row(&mask, count, required_words, |idx| {
                row_order.push(idx);
                Ok(())
            })
            .unwrap();
            assert_eq!(row_order, set_indices, "case={name}");

            struct TestBatchState {
                order: Vec<usize>,
                batch_count: usize,
                tail_count: usize,
            }
            let mut state = TestBatchState {
                order: Vec::new(),
                batch_count: 0,
                tail_count: 0,
            };
            for_each_masked_batch4(
                &mask,
                count,
                required_words,
                &mut state,
                |state, batch| {
                    assert!(batch[0] < batch[1] && batch[1] < batch[2] && batch[2] < batch[3]);
                    state.order.extend_from_slice(&batch);
                    state.batch_count += 1;
                    Ok(())
                },
                |state, idx| {
                    if let Some(&prev) = state.order.last() {
                        assert!(prev < idx, "case={name}");
                    }
                    state.order.push(idx);
                    state.tail_count += 1;
                    Ok(())
                },
            )
            .unwrap();

            assert_eq!(state.batch_count, set_indices.len() / 4, "case={name}");
            assert_eq!(state.tail_count, set_indices.len() % 4, "case={name}");
            assert_eq!(state.order, set_indices, "case={name}");
        }
    }

    fn build_mask_from_indices(count: usize, indices: &[usize], set_dirty_tail: bool) -> Vec<u64> {
        let words = count.div_ceil(64);
        let mut mask = vec![0_u64; words];
        for &idx in indices {
            if idx < count {
                mask[idx >> 6] |= 1_u64 << (idx & 63);
            }
        }
        if set_dirty_tail && words > 0 && (count & 63) != 0 {
            mask[words - 1] |= !((1_u64 << (count & 63)) - 1);
        }
        mask
    }

    #[derive(Clone, Copy)]
    enum ParityCutoffMode {
        Infinite,
        TightMedian,
        MidBatchTighten,
        ZeroOrNegative,
    }

    #[derive(Clone, Copy)]
    enum ParityChangedMode {
        None,
        Mixed,
        AllMaskedChangedUnmaskedPresent,
        AllRowsChanged,
    }

    #[allow(clippy::too_many_arguments)]
    fn assert_masked_bitplane_parity_case<const RABITQ_BITS: usize>(
        label: &str,
        encoding: Encoding,
        metric: Metric,
        dim: usize,
        count: usize,
        owned: &OwnedPage,
        center: &[f64],
        query: &[f32],
        q_rot: &[f64],
        c_rot: &[f64],
        tables: &PreparedRaBitQTables<RABITQ_BITS>,
        full_sorted_dists: &[f64],
        mask: &[u64],
        is_masked_in: impl Fn(usize) -> bool,
        cutoff_mode: ParityCutoffMode,
        changed_mode: ParityChangedMode,
    ) {
        let initial_cutoff = match cutoff_mode {
            ParityCutoffMode::Infinite => f64::INFINITY,
            ParityCutoffMode::TightMedian => full_sorted_dists[count / 2],
            ParityCutoffMode::MidBatchTighten => full_sorted_dists[count - 1] + 1.0,
            ParityCutoffMode::ZeroOrNegative => -1.0,
        };
        let has_changed = !matches!(changed_mode, ParityChangedMode::None);
        let is_changed = |key: &str| -> bool {
            let row_idx: usize = key.strip_prefix("k-").unwrap().parse().unwrap();
            match changed_mode {
                ParityChangedMode::None => false,
                ParityChangedMode::Mixed => row_idx.is_multiple_of(3) || row_idx == count - 1,
                ParityChangedMode::AllMaskedChangedUnmaskedPresent => is_masked_in(row_idx),
                ParityChangedMode::AllRowsChanged => true,
            }
        };

        let mut scratch = ClusterScoringScratch::<RABITQ_BITS>::with_capacity(encoding, dim);

        let mut unmasked_cutoff = initial_cutoff;
        let mut unmasked_hits = Vec::new();
        let mut unmasked_seen = 0usize;
        let mut scorer_u = scratch
            .prepare(
                encoding,
                dim,
                Some(center),
                metric,
                query,
                None,
                Some(q_rot),
                Some(c_rot),
                None,
                Some(tables),
            )
            .unwrap();
        let unmasked_eligible = scorer_u
            .score_page_with_rows(
                owned,
                &mut unmasked_cutoff,
                has_changed,
                is_changed,
                |row, page, seq, key, dist, cur_cutoff| {
                    if is_masked_in(row as usize) {
                        unmasked_hits.push((row, page, seq, key.to_owned(), dist.to_bits()));
                        if matches!(cutoff_mode, ParityCutoffMode::MidBatchTighten) {
                            unmasked_seen += 1;
                            if unmasked_seen >= 2 {
                                *cur_cutoff = (*cur_cutoff).min(dist * 0.99);
                            }
                        }
                    }
                },
            )
            .unwrap();

        let mut masked_cutoff = initial_cutoff;
        let mut masked_hits = Vec::new();
        let mut masked_seen = 0usize;
        let mut scorer_m = scratch
            .prepare(
                encoding,
                dim,
                Some(center),
                metric,
                query,
                None,
                Some(q_rot),
                Some(c_rot),
                None,
                Some(tables),
            )
            .unwrap();
        let masked_eligible = scorer_m
            .score_page_with_rows_masked(
                owned,
                &mut masked_cutoff,
                has_changed,
                is_changed,
                Some(mask),
                |row, page, seq, key, dist, cur_cutoff| {
                    masked_hits.push((row, page, seq, key.to_owned(), dist.to_bits()));
                    if matches!(cutoff_mode, ParityCutoffMode::MidBatchTighten) {
                        masked_seen += 1;
                        if masked_seen >= 2 {
                            *cur_cutoff = (*cur_cutoff).min(dist * 0.99);
                        }
                    }
                },
            )
            .unwrap();

        assert_eq!(
            masked_eligible, unmasked_eligible,
            "{label}: eligible mismatch"
        );
        assert_eq!(
            masked_cutoff.to_bits(),
            unmasked_cutoff.to_bits(),
            "{label}: cutoff mismatch"
        );
        assert_eq!(masked_hits, unmasked_hits, "{label}: masked hits mismatch");

        // Also directly verify the batch4 BitPlane kernels across all dimensions (including >=512d
        // where `score_page_with_rows_masked` routes to single-row `score_masked_rows` on ARM64).
        if let PreparedRaBitQTables::BitPlane(bp) = tables {
            let required_words = count.div_ceil(64);
            let q_norm = (metric == Metric::Cosine).then(|| l2_norm(query));
            let q_norm_sq: f64 = residual_with_norm(query, center, q_norm)
                .map(|v| v * v)
                .sum();
            let mut batch_cutoff = initial_cutoff;
            let mut batch_hits = Vec::new();
            let mut batch_seen = 0usize;
            let batch_eligible = match encoding.exrabitq_bits() {
                None => {
                    let (stride, _) = owned.validate_rabitq_layout(count).unwrap();
                    owned
                        .score_rabitq_bitplane_masked(
                            count,
                            stride,
                            q_norm_sq,
                            bp,
                            &mut batch_cutoff,
                            has_changed,
                            is_changed,
                            mask,
                            required_words,
                            |row, page, seq, key, dist, cur_cutoff| {
                                batch_hits.push((row, page, seq, key.to_owned(), dist.to_bits()));
                                if matches!(cutoff_mode, ParityCutoffMode::MidBatchTighten) {
                                    batch_seen += 1;
                                    if batch_seen >= 2 {
                                        *cur_cutoff = (*cur_cutoff).min(dist * 0.99);
                                    }
                                }
                            },
                        )
                        .unwrap()
                }
                Some(exrabitq::ExRaBitQBits::TwoBit) => {
                    let (_, stride, _, _) = owned
                        .validate_exrabitq_layout(count, exrabitq::ExRaBitQBits::TwoBit)
                        .unwrap();
                    owned
                        .score_exrabitq_bitplane_rows_masked::<RABITQ_BITS, 2, _, _>(
                            count,
                            stride,
                            q_norm_sq,
                            bp,
                            &mut batch_cutoff,
                            has_changed,
                            is_changed,
                            mask,
                            required_words,
                            |row, page, seq, key, dist, cur_cutoff| {
                                batch_hits.push((row, page, seq, key.to_owned(), dist.to_bits()));
                                if matches!(cutoff_mode, ParityCutoffMode::MidBatchTighten) {
                                    batch_seen += 1;
                                    if batch_seen >= 2 {
                                        *cur_cutoff = (*cur_cutoff).min(dist * 0.99);
                                    }
                                }
                            },
                        )
                        .unwrap()
                }
                Some(exrabitq::ExRaBitQBits::FourBit) => {
                    let (_, stride, _, _) = owned
                        .validate_exrabitq_layout(count, exrabitq::ExRaBitQBits::FourBit)
                        .unwrap();
                    owned
                        .score_exrabitq_bitplane_rows_masked::<RABITQ_BITS, 4, _, _>(
                            count,
                            stride,
                            q_norm_sq,
                            bp,
                            &mut batch_cutoff,
                            has_changed,
                            is_changed,
                            mask,
                            required_words,
                            |row, page, seq, key, dist, cur_cutoff| {
                                batch_hits.push((row, page, seq, key.to_owned(), dist.to_bits()));
                                if matches!(cutoff_mode, ParityCutoffMode::MidBatchTighten) {
                                    batch_seen += 1;
                                    if batch_seen >= 2 {
                                        *cur_cutoff = (*cur_cutoff).min(dist * 0.99);
                                    }
                                }
                            },
                        )
                        .unwrap()
                }
            };
            assert_eq!(
                batch_eligible, unmasked_eligible,
                "{label}: direct batch4 eligible mismatch"
            );
            assert_eq!(
                batch_cutoff.to_bits(),
                unmasked_cutoff.to_bits(),
                "{label}: direct batch4 cutoff mismatch"
            );
            assert_eq!(
                batch_hits, unmasked_hits,
                "{label}: direct batch4 hits mismatch"
            );
        }
    }

    fn run_masked_batch4_bitplane_parity_for_codec<const RABITQ_BITS: usize>(
        encoding: Encoding,
        metric: Metric,
        dim: usize,
    ) {
        let count = 135usize; // Spans 3 u64 mask words (64 + 64 + 7 tail bits).
        let center: Vec<f64> = (0..dim)
            .map(|d| (((d * 7 + 3) % 19) as f64 - 9.0) * 0.03)
            .collect();
        let query: Vec<f32> = (0..dim)
            .map(|d| center[d] as f32 + (((d * 11 + 5) % 17) as f32 - 8.0) * 0.025)
            .collect();
        let docs: Vec<VersionedDocument> = (0..count)
            .map(|r| {
                let vector = (0..dim)
                    .map(|d| center[d] as f32 + (((r * 23 + d * 13 + 7) % 41) as f32 - 20.0) * 0.04)
                    .collect();
                let mut doc = record(&format!("k-{r:04}"), vector);
                doc.sequence = (r + 10) as u64;
                doc
            })
            .collect();
        let payload = encode_with_metric(
            encoding,
            metric,
            &center,
            dim,
            docs.iter().enumerate().map(|(i, d)| ((i * 5) as u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, encoding, dim).unwrap();
        let q_coords = crate::coordinates(metric, &query);
        let q_rot = rabitq::rotate(dim, &q_coords).unwrap();
        let c_rot = rabitq::rotate(dim, &center).unwrap();
        let bp = rabitq::BitPlaneTables::<RABITQ_BITS>::from_rotated_diff(&q_rot, &c_rot)
            .unwrap()
            .unwrap();
        let tables = PreparedRaBitQTables::<RABITQ_BITS>::BitPlane(bp);

        // Collect baseline distances to calibrate tight/mid-batch cutoffs.
        let mut scratch = ClusterScoringScratch::<RABITQ_BITS>::with_capacity(encoding, dim);
        let mut scorer_full = scratch
            .prepare(
                encoding,
                dim,
                Some(&center),
                metric,
                &query,
                None,
                Some(&q_rot),
                Some(&c_rot),
                None,
                Some(&tables),
            )
            .unwrap();
        let mut inf = f64::INFINITY;
        let mut full_dists = Vec::with_capacity(count);
        scorer_full
            .score_page_with_rows(
                &owned,
                &mut inf,
                false,
                |_| false,
                |_, _, _, _, dist, _| {
                    full_dists.push(dist);
                },
            )
            .unwrap();
        full_dists.sort_by(f64::total_cmp);

        // Table of masks covering 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 63, 64, 65, and 100% set
        // bits, both clustered and scattered, plus explicit stride-gap masks with tail rows 1..=3.
        let mut mask_cases: Vec<(&str, Vec<usize>)> = Vec::new();
        mask_cases.push(("bits_0", Vec::new()));
        for k in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 63, 64, 65] {
            let clustered_start = if k <= 65 { 3 } else { 0 };
            let clustered: Vec<usize> = (clustered_start..clustered_start + k).collect();
            mask_cases.push((
                match k {
                    1 => "clustered_1",
                    2 => "clustered_2",
                    3 => "clustered_3",
                    4 => "clustered_4",
                    5 => "clustered_5",
                    6 => "clustered_6",
                    7 => "clustered_7",
                    8 => "clustered_8",
                    9 => "clustered_9",
                    10 => "clustered_10",
                    11 => "clustered_11",
                    63 => "clustered_63",
                    64 => "clustered_64",
                    _ => "clustered_65",
                },
                clustered,
            ));

            // Scattered pattern hitting exactly k distinct rows across [0..count).
            let mut scattered = Vec::with_capacity(k);
            let mut idx = (k * 7) % count;
            while scattered.len() < k {
                if !scattered.contains(&idx) {
                    scattered.push(idx);
                }
                idx = (idx + 17) % count;
            }
            scattered.sort_unstable();
            mask_cases.push((
                match k {
                    1 => "scattered_1",
                    2 => "scattered_2",
                    3 => "scattered_3",
                    4 => "scattered_4",
                    5 => "scattered_5",
                    6 => "scattered_6",
                    7 => "scattered_7",
                    8 => "scattered_8",
                    9 => "scattered_9",
                    10 => "scattered_10",
                    11 => "scattered_11",
                    63 => "scattered_63",
                    64 => "scattered_64",
                    _ => "scattered_65",
                },
                scattered,
            ));
        }
        for (name, stride_gap, take_n) in [
            ("stride3_tail1", 3usize, 5usize),
            ("stride5_tail2", 5, 6),
            ("stride11_tail3", 11, 7),
        ] {
            let indices: Vec<usize> = (1..count).step_by(stride_gap).take(take_n).collect();
            assert_eq!(indices.len(), take_n);
            mask_cases.push((name, indices));
        }
        mask_cases.push(("all_100pct", (0..count).collect()));

        let cutoff_modes = [
            ("inf", ParityCutoffMode::Infinite),
            ("tight_median", ParityCutoffMode::TightMedian),
            ("mid_batch_tighten", ParityCutoffMode::MidBatchTighten),
            ("neg_cutoff", ParityCutoffMode::ZeroOrNegative),
        ];

        for (mask_name, indices) in &mask_cases {
            let mask = build_mask_from_indices(count, indices, true);
            let is_masked_in = |row: usize| indices.binary_search(&row).is_ok();
            for (cutoff_name, cutoff_mode) in cutoff_modes {
                for (changed_name, changed_mode) in [
                    ("unchanged", ParityChangedMode::None),
                    ("mixed_changed", ParityChangedMode::Mixed),
                ] {
                    let label = format!(
                        "{encoding:?} bits={RABITQ_BITS} {metric:?} dim={dim} {mask_name} {cutoff_name} {changed_name}"
                    );
                    assert_masked_bitplane_parity_case(
                        &label,
                        encoding,
                        metric,
                        dim,
                        count,
                        &owned,
                        &center,
                        &query,
                        &q_rot,
                        &c_rot,
                        &tables,
                        &full_dists,
                        &mask,
                        is_masked_in,
                        cutoff_mode,
                        changed_mode,
                    );
                }
            }
            // Check WAL eligible edge cases when mask is non-empty and < 100%.
            if !indices.is_empty() && indices.len() < count {
                for (changed_name, changed_mode) in [
                    (
                        "all_masked_changed",
                        ParityChangedMode::AllMaskedChangedUnmaskedPresent,
                    ),
                    ("all_rows_changed", ParityChangedMode::AllRowsChanged),
                ] {
                    let label = format!(
                        "{encoding:?} bits={RABITQ_BITS} {metric:?} dim={dim} {mask_name} {changed_name}"
                    );
                    assert_masked_bitplane_parity_case(
                        &label,
                        encoding,
                        metric,
                        dim,
                        count,
                        &owned,
                        &center,
                        &query,
                        &q_rot,
                        &c_rot,
                        &tables,
                        &full_dists,
                        &mask,
                        is_masked_in,
                        ParityCutoffMode::Infinite,
                        changed_mode,
                    );
                }
            }
        }
    }

    #[test]
    fn compact_candidates_masked_batch4_bitplane_parity() {
        for dim in [96usize, 128, 256, 768, 4096] {
            for metric in [Metric::Euclidean, Metric::Cosine] {
                run_masked_batch4_bitplane_parity_for_codec::<4>(Encoding::RaBitQ, metric, dim);
                run_masked_batch4_bitplane_parity_for_codec::<5>(Encoding::RaBitQ, metric, dim);
                run_masked_batch4_bitplane_parity_for_codec::<4>(Encoding::ExRaBitQ2, metric, dim);
                run_masked_batch4_bitplane_parity_for_codec::<5>(Encoding::ExRaBitQ2, metric, dim);
                run_masked_batch4_bitplane_parity_for_codec::<4>(Encoding::ExRaBitQ4, metric, dim);
                run_masked_batch4_bitplane_parity_for_codec::<5>(Encoding::ExRaBitQ4, metric, dim);
            }
        }
    }

    #[test]
    #[ignore = "Batch 8 Track 2 microbenchmark: run with `cargo test --locked --release -p s3v-index --lib compact_candidates_masked_batch4_microbench -- --ignored --nocapture`"]
    fn compact_candidates_masked_batch4_microbench() {
        fn run_case<const RABITQ_BITS: usize>(
            label: &str,
            encoding: Encoding,
            dim: usize,
            density_pct: usize,
            stride_mod: usize,
            clustered: bool,
        ) {
            let count = 512usize;
            let pages = 16usize;
            let queries = 200usize;
            let center: Vec<f64> = (0..dim)
                .map(|i| (((i * 19 + 3) % 29) as f64 - 14.0) * 0.03)
                .collect();
            let norm_c = center.iter().map(|v| v * v).sum::<f64>().sqrt();
            let center_unit: Vec<f64> = center.iter().map(|v| v / norm_c).collect();
            let docs: Vec<VersionedDocument> = (0..count)
                .map(|r| {
                    let mut d = record(
                        &format!("doc-{r:04}"),
                        (0..dim)
                            .map(|i| (((i * 7 + r * 13) % 31) as f32 - 15.0) * 0.05)
                            .collect(),
                    );
                    d.sequence = (r + 1) as u64;
                    d
                })
                .collect();
            let payload = encode_with_metric(
                encoding,
                Metric::Cosine,
                &center_unit,
                dim,
                docs.iter().enumerate().map(|(i, d)| (i as u32, d)),
            )
            .unwrap();
            let owned = decode_owned(&payload, encoding, dim).unwrap();
            let c_rot = rabitq::rotate(dim, &center_unit).unwrap();
            let query: Vec<f32> = (0..dim)
                .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.07)
                .collect();
            let q_coord = crate::centroids::coordinates(Metric::Cosine, &query);
            let q_rot = rabitq::rotate(dim, &q_coord).unwrap();
            let q_norm = l2_norm(&query);
            let q_norm_sq: f64 = residual_with_norm(&query, &center_unit, Some(q_norm))
                .map(|v| v * v)
                .sum();
            let bp = rabitq::BitPlaneTables::<RABITQ_BITS>::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let tables = PreparedRaBitQTables::<RABITQ_BITS>::BitPlane(bp.clone());

            let indices: Vec<usize> = if clustered {
                (0..(count * density_pct / 100)).collect()
            } else {
                (0..count)
                    .filter(|i| i.is_multiple_of(stride_mod))
                    .collect()
            };
            let mask = build_mask_from_indices(count, &indices, false);
            let required_words = count.div_ceil(64);
            let masked_vecs = (queries * pages * indices.len()) as f64;
            let pattern = if clustered { "clustered" } else { "scattered" };

            let init_cutoff = std::hint::black_box(f64::INFINITY);
            let mut sorted_dists = Vec::with_capacity(indices.len());
            {
                let mut cutoff = f64::INFINITY;
                let mut s = ClusterScoringScratch::<RABITQ_BITS>::with_capacity(encoding, dim);
                let mut sc = s
                    .prepare(
                        encoding,
                        dim,
                        Some(&center_unit),
                        Metric::Cosine,
                        &query,
                        None,
                        Some(&q_rot),
                        Some(&c_rot),
                        Some(q_norm_sq),
                        Some(&tables),
                    )
                    .unwrap();
                sc.score_page_with_rows_masked(
                    &owned,
                    &mut cutoff,
                    false,
                    |_| false,
                    Some(&mask),
                    |_, _, _, _, d, _| sorted_dists.push(d),
                )
                .unwrap();
            }
            sorted_dists.sort_by(f64::total_cmp);
            let tight_cutoff = std::hint::black_box(sorted_dists[sorted_dists.len() / 5]);

            #[derive(Clone, Copy)]
            enum BenchPath {
                BaseScalar,
                DirectBatch4,
                ProdDispatch,
            }

            let run_direct = |init_c: f64, path: BenchPath| -> (f64, std::time::Duration) {
                let t0 = std::time::Instant::now();
                let mut acc = 0.0_f64;
                for _ in 0..queries {
                    for _ in 0..pages {
                        let mut cutoff = init_c;
                        match (encoding.exrabitq_bits(), path) {
                            (None, BenchPath::ProdDispatch) => {
                                owned
                                    .score_rabitq_with_prepared_masked(
                                        q_norm_sq,
                                        &tables,
                                        &mut cutoff,
                                        false,
                                        |_| false,
                                        &mask,
                                        required_words,
                                        |_, _, _, _, d, _| acc += d,
                                    )
                                    .unwrap();
                            }
                            (None, BenchPath::DirectBatch4) => {
                                let (stride, _) = owned.validate_rabitq_layout(count).unwrap();
                                owned
                                    .score_rabitq_bitplane_masked(
                                        count,
                                        stride,
                                        q_norm_sq,
                                        &bp,
                                        &mut cutoff,
                                        false,
                                        |_| false,
                                        &mask,
                                        required_words,
                                        |_, _, _, _, d, _| acc += d,
                                    )
                                    .unwrap();
                            }
                            (None, BenchPath::BaseScalar) => {
                                let (stride, _) = owned.validate_rabitq_layout(count).unwrap();
                                let words = bp.words();
                                let abs_q = q_norm_sq.abs();
                                owned
                                    .score_masked_rows(
                                        count,
                                        &mut cutoff,
                                        false,
                                        |_| false,
                                        &mask,
                                        required_words,
                                        |_, _, _, _, d, _| acc += d,
                                        |i, active_cutoff| {
                                            let code_row =
                                                &owned.codes_u64[i * stride..i * stride + words];
                                            OwnedPage::score_rabitq_bitplane_row(
                                                &bp,
                                                code_row,
                                                owned.row_popcnt[i],
                                                owned.row_norm_sq[i],
                                                owned.row_neg_two_scale[i],
                                                q_norm_sq,
                                                abs_q,
                                                active_cutoff,
                                            )
                                        },
                                    )
                                    .unwrap();
                            }
                            (Some(ex_bits), BenchPath::ProdDispatch) => {
                                owned
                                    .score_exrabitq_with_prepared_masked(
                                        ex_bits,
                                        q_norm_sq,
                                        &tables,
                                        &mut cutoff,
                                        false,
                                        |_| false,
                                        &mask,
                                        required_words,
                                        |_, _, _, _, d, _| acc += d,
                                    )
                                    .unwrap();
                            }
                            (Some(ex_bits), BenchPath::DirectBatch4) => {
                                let (_, stride, _, _) =
                                    owned.validate_exrabitq_layout(count, ex_bits).unwrap();
                                match ex_bits {
                                    exrabitq::ExRaBitQBits::TwoBit => owned
                                        .score_exrabitq_bitplane_rows_masked::<RABITQ_BITS, 2, _, _>(
                                            count,
                                            stride,
                                            q_norm_sq,
                                            &bp,
                                            &mut cutoff,
                                            false,
                                            |_| false,
                                            &mask,
                                            required_words,
                                            |_, _, _, _, d, _| acc += d,
                                        )
                                        .unwrap(),
                                    exrabitq::ExRaBitQBits::FourBit => owned
                                        .score_exrabitq_bitplane_rows_masked::<RABITQ_BITS, 4, _, _>(
                                            count,
                                            stride,
                                            q_norm_sq,
                                            &bp,
                                            &mut cutoff,
                                            false,
                                            |_| false,
                                            &mask,
                                            required_words,
                                            |_, _, _, _, d, _| acc += d,
                                        )
                                        .unwrap(),
                                };
                            }
                            (Some(ex_bits), BenchPath::BaseScalar) => {
                                let (_, stride, _, _) =
                                    owned.validate_exrabitq_layout(count, ex_bits).unwrap();
                                owned
                                    .score_masked_rows(
                                        count,
                                        &mut cutoff,
                                        false,
                                        |_| false,
                                        &mask,
                                        required_words,
                                        |_, _, _, _, d, _| acc += d,
                                        |i, _| {
                                            let row_words =
                                                &owned.codes_u64[i * stride..(i + 1) * stride];
                                            match ex_bits {
                                                exrabitq::ExRaBitQBits::TwoBit => owned
                                                    .score_exrabitq_bitplane_row::<RABITQ_BITS, 2>(
                                                        i, row_words, q_norm_sq, &bp,
                                                    )
                                                    .map(Some),
                                                exrabitq::ExRaBitQBits::FourBit => owned
                                                    .score_exrabitq_bitplane_row::<RABITQ_BITS, 4>(
                                                        i, row_words, q_norm_sq, &bp,
                                                    )
                                                    .map(Some),
                                            }
                                        },
                                    )
                                    .unwrap();
                            }
                        }
                    }
                }
                (acc, t0.elapsed())
            };

            let (base_acc, base_dt) = run_direct(init_cutoff, BenchPath::BaseScalar);
            let (dir_acc, dir_dt) = run_direct(init_cutoff, BenchPath::DirectBatch4);
            let (disp_acc, disp_dt) = run_direct(init_cutoff, BenchPath::ProdDispatch);
            assert_eq!(
                dir_acc.to_bits(),
                base_acc.to_bits(),
                "{label} {pattern} direct"
            );
            assert_eq!(
                disp_acc.to_bits(),
                base_acc.to_bits(),
                "{label} {pattern} dispatch"
            );
            std::hint::black_box((base_acc, dir_acc, disp_acc));

            let base_ns = base_dt.as_nanos() as f64 / masked_vecs;
            let dir_ns = dir_dt.as_nanos() as f64 / masked_vecs;
            let disp_ns = disp_dt.as_nanos() as f64 / masked_vecs;
            let dir_speedup = base_dt.as_secs_f64() / dir_dt.as_secs_f64();
            let disp_speedup = base_dt.as_secs_f64() / disp_dt.as_secs_f64();
            println!(
                "masked_batch4_microbench | {pattern:<9} | {label:<10} | {dim:>4}d | ~{density_pct:>2}% | base={base_ns:>6.2} | direct_batch4={dir_ns:>6.2} ({dir_speedup:.2}x) | prod_dispatch={disp_ns:>6.2} ({disp_speedup:.2}x)"
            );

            if encoding.exrabitq_bits().is_none() {
                let (base_p_acc, base_p_dt) = run_direct(tight_cutoff, BenchPath::BaseScalar);
                let (dir_p_acc, dir_p_dt) = run_direct(tight_cutoff, BenchPath::DirectBatch4);
                let (disp_p_acc, disp_p_dt) = run_direct(tight_cutoff, BenchPath::ProdDispatch);
                assert_eq!(
                    dir_p_acc.to_bits(),
                    base_p_acc.to_bits(),
                    "{label} {pattern} direct pruned"
                );
                assert_eq!(
                    disp_p_acc.to_bits(),
                    base_p_acc.to_bits(),
                    "{label} {pattern} dispatch pruned"
                );
                std::hint::black_box((base_p_acc, dir_p_acc, disp_p_acc));
                let base_p_ns = base_p_dt.as_nanos() as f64 / masked_vecs;
                let dir_p_ns = dir_p_dt.as_nanos() as f64 / masked_vecs;
                let disp_p_ns = disp_p_dt.as_nanos() as f64 / masked_vecs;
                let dir_speedup_p = base_p_dt.as_secs_f64() / dir_p_dt.as_secs_f64();
                let disp_speedup_p = base_p_dt.as_secs_f64() / disp_p_dt.as_secs_f64();
                println!(
                    "masked_batch4_pruned     | {pattern:<9} | {label:<10} | {dim:>4}d | ~{density_pct:>2}% | base={base_p_ns:>6.2} | direct_batch4={dir_p_ns:>6.2} ({dir_speedup_p:.2}x) | prod_dispatch={disp_p_ns:>6.2} ({disp_speedup_p:.2}x)"
                );
            }
        }

        for clustered in [false, true] {
            for dim in [128usize, 768] {
                for (density_pct, stride_mod) in [(1usize, 100usize), (10, 10), (25, 4), (50, 2)] {
                    run_case::<4>(
                        "RaBitQ(4b)",
                        Encoding::RaBitQ,
                        dim,
                        density_pct,
                        stride_mod,
                        clustered,
                    );
                    run_case::<5>(
                        "RaBitQ(5b)",
                        Encoding::RaBitQ,
                        dim,
                        density_pct,
                        stride_mod,
                        clustered,
                    );
                    run_case::<4>(
                        "ExRaBitQ2",
                        Encoding::ExRaBitQ2,
                        dim,
                        density_pct,
                        stride_mod,
                        clustered,
                    );
                    run_case::<4>(
                        "ExRaBitQ4",
                        Encoding::ExRaBitQ4,
                        dim,
                        density_pct,
                        stride_mod,
                        clustered,
                    );
                }
            }
        }
    }

    #[test]
    fn decode_owned_tightens_key_buffer_and_bounds_estimate_across_encodings() {
        for encoding in [
            Encoding::Int8,
            Encoding::OneBit,
            Encoding::RaBitQ,
            Encoding::ExRaBitQ2,
            Encoding::ExRaBitQ4,
        ] {
            let docs: Vec<(u32, VersionedDocument)> = (0..128u32)
                .map(|i| {
                    let key = format!("doc-{i:04}-candidate-key");
                    let val = (i as f32) * 0.125;
                    (i, record(&key, vec![val; 64]))
                })
                .collect();
            let refs: Vec<(u32, &VersionedDocument)> =
                docs.iter().map(|(page, doc)| (*page, doc)).collect();
            let payload = encode(encoding, &[0.5; 64], 64, refs).unwrap();
            let decoded = decode_owned(&payload, encoding, 64).unwrap();
            assert!(
                decoded.keys_buf.capacity() <= decoded.keys_buf.len().saturating_add(64),
                "{encoding:?}: keys_buf cap {} exceeded len {} + 64",
                decoded.keys_buf.capacity(),
                decoded.keys_buf.len(),
            );
            let estimated_heap = estimate_decoded_heap_bytes(&payload, encoding, 64);
            assert!(
                estimated_heap >= decoded.heap_bytes(),
                "{encoding:?}: heap estimate {estimated_heap} < heap_bytes {}",
                decoded.heap_bytes(),
            );
            assert_eq!(
                decoded.resident_bytes(),
                std::mem::size_of::<OwnedPage>() + decoded.heap_bytes(),
            );
            let estimated = estimate_decoded_bytes(&payload, encoding, 64);
            assert!(
                estimated >= decoded.resident_bytes(),
                "{encoding:?}: estimate {estimated} < resident_bytes {}",
                decoded.resident_bytes(),
            );
        }
    }
}
