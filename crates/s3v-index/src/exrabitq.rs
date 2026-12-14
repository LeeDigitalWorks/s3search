#![forbid(unsafe_code)]

//! Extended RaBitQ (ExRaBitQ) 2-bit and 4-bit residual quantization and asymmetric
//! squared-distance estimation.
//!
//! Reuses `crate::rabitq`'s deterministic padded Fast Walsh-Hadamard rotation and
//! L1d-friendly 4-row batched nibble lookup tables without code duplication.
//!
//! Each rotated coordinate `o_i` of the unit residual `o = R(x) / ||x||_2` is quantized
//! onto a symmetric odd-integer grid `v_i in {-(2^B - 1), ..., -3, -1, +1, +3, ..., +(2^B - 1)}`
//! represented in offset-binary as `B` contiguous bit-planes:
//! - Plane `0` is the exact 1-bit RaBitQ sign plane (`s_i = 1` iff `o_i >= 0`).
//! - Planes `1..B` are the `b_ex in {1, 3}` refinement planes from MSB to LSB.
//!
//! Because `v_i = sum_{p=0..B} 2^(B - 1 - p) * (2 * bit_{i,p} - 1)`, the inner product
//! `<v, R(q)>` decomposes cleanly into `B` sign-plane dot products evaluated via
//! `crate::rabitq::NibbleTablesF32::sign_dot_4` (or `NibbleTables::sign_dot` on `f64` fallback).

use crate::error::{Error, Result, corrupt};
use crate::rabitq::{NibbleTables, NibbleTablesF32, padded_dimension, rotate, sign_code_bytes_len};

/// Wire format version for serialized `ExRaBitQCode` records.
pub const EXRABITQ_FORMAT_VERSION: u8 = 1;

/// Fixed binary header size for a serialized `ExRaBitQCode`:
/// `[version: u8 | bits: u8 | reserved: u16 LE | norm: f32 LE | dot_scale: f32 LE]`.
pub const EXRABITQ_CODE_HEADER_BYTES: usize = 12;

/// Bit-width configuration for Extended RaBitQ residual codes (1 sign bit + `b_ex` refinement bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExRaBitQBits {
    /// 1 sign bit + 1 refinement bit per rotated coordinate (2 bits total, 4 symmetric levels).
    TwoBit = 2,
    /// 1 sign bit + 3 refinement bits per rotated coordinate (4 bits total, 16 symmetric levels).
    FourBit = 4,
}

impl ExRaBitQBits {
    /// Total bits per rotated coordinate (`2` or `4`).
    #[inline]
    pub const fn total_bits(self) -> usize {
        self as usize
    }

    /// Number of refinement bits beyond the 1-bit RaBitQ sign bit (`1` or `3`).
    #[inline]
    pub const fn ex_bits(self) -> usize {
        self.total_bits() - 1
    }

    /// Maximum magnitude bucket index `2^b_ex - 1` (`1` for 2-bit, `7` for 4-bit).
    #[inline]
    pub const fn max_mag_level(self) -> u8 {
        (1_u8 << self.ex_bits()) - 1
    }

    /// Maximum odd grid magnitude `2^B - 1` (`3.0` for 2-bit, `15.0` for 4-bit).
    #[inline]
    pub const fn max_odd_weight(self) -> f64 {
        ((1_u32 << self.total_bits()) - 1) as f64
    }

    /// Parses a wire bit-width discriminator fail-closed.
    pub fn from_u8(raw: u8) -> Result<Self> {
        match raw {
            2 => Ok(Self::TwoBit),
            4 => Ok(Self::FourBit),
            _ => Err(corrupt(&format!("unsupported ExRaBitQ bit width {raw}"))),
        }
    }

    /// Returns the bit-plane payload byte length (`total_bits * padded_dim.div_ceil(8)`).
    pub fn payload_bytes(self, dimension: usize) -> Result<usize> {
        let plane_bytes = sign_code_bytes_len(dimension)?;
        plane_bytes
            .checked_mul(self.total_bits())
            .ok_or_else(|| corrupt("ExRaBitQ payload byte length overflow"))
    }

    /// Returns the full serialized byte length (`EXRABITQ_CODE_HEADER_BYTES + payload_bytes`).
    pub fn encoded_bytes(self, dimension: usize) -> Result<usize> {
        EXRABITQ_CODE_HEADER_BYTES
            .checked_add(self.payload_bytes(dimension)?)
            .ok_or_else(|| corrupt("ExRaBitQ encoded byte length overflow"))
    }
}

/// Validated Extended RaBitQ quantized code for a single residual vector.
#[derive(Clone, Debug, PartialEq)]
pub struct ExRaBitQCode {
    pub bits: ExRaBitQBits,
    /// L2 norm `||x||_2` of the residual vector.
    pub norm: f32,
    /// Unbiased asymmetric estimator scale `||x||_2 / <v, o>` (zero iff `norm == 0.0`).
    pub dot_scale: f32,
    /// Contiguous bit-planes (`bits.total_bits() * padded_dim.div_ceil(8)` bytes).
    /// Plane 0 is the 1-bit RaBitQ sign plane; planes `1..bits.total_bits()` are the
    /// refinement planes from MSB to LSB.
    pub planes: Vec<u8>,
}

impl ExRaBitQCode {
    /// Returns the byte length of a single bit-plane in `self`.
    #[inline]
    pub fn plane_bytes(&self) -> usize {
        self.planes.len() / self.bits.total_bits()
    }

    /// Returns the MSB sign bit-plane (compatible with 1-bit RaBitQ sign codes).
    #[inline]
    pub fn sign_plane(&self) -> &[u8] {
        let plane_len = self.plane_bytes();
        &self.planes[..plane_len]
    }

    /// Returns bit-plane `plane_idx` (`0` = sign MSB, `total_bits - 1` = LSB).
    #[inline]
    pub fn plane(&self, plane_idx: usize) -> Option<&[u8]> {
        if plane_idx >= self.bits.total_bits() {
            return None;
        }
        let plane_len = self.plane_bytes();
        let start = plane_idx.checked_mul(plane_len)?;
        let end = start.checked_add(plane_len)?;
        self.planes.get(start..end)
    }

    /// Validates all structural and numerical invariants of `self` for `dimension`.
    pub fn validate(&self, dimension: usize) -> Result<()> {
        validate_exrabitq_code(dimension, self)
    }

    /// Serializes `self` into the canonical versioned binary representation.
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(EXRABITQ_CODE_HEADER_BYTES + self.planes.len());
        out.push(EXRABITQ_FORMAT_VERSION);
        out.push(self.bits as u8);
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&self.norm.to_le_bytes());
        out.extend_from_slice(&self.dot_scale.to_le_bytes());
        out.extend_from_slice(&self.planes);
        out
    }

    /// Decodes and validates a serialized `ExRaBitQCode` for `dimension` fail-closed.
    pub fn decode_from_bytes(dimension: usize, bytes: &[u8]) -> Result<Self> {
        if bytes.len() < EXRABITQ_CODE_HEADER_BYTES {
            return Err(corrupt("truncated ExRaBitQ code header"));
        }
        let version = bytes[0];
        if version != EXRABITQ_FORMAT_VERSION {
            return Err(corrupt(&format!(
                "unsupported ExRaBitQ format version {version}"
            )));
        }
        let bits = ExRaBitQBits::from_u8(bytes[1])?;
        let reserved = u16::from_le_bytes([bytes[2], bytes[3]]);
        if reserved != 0 {
            return Err(corrupt("non-zero reserved bytes in ExRaBitQ header"));
        }
        let expected_len = bits.encoded_bytes(dimension)?;
        if bytes.len() != expected_len {
            return Err(corrupt(&format!(
                "invalid ExRaBitQ encoded length: expected {expected_len}, got {}",
                bytes.len()
            )));
        }
        let norm = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let dot_scale = f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let code = Self {
            bits,
            norm,
            dot_scale,
            planes: bytes[EXRABITQ_CODE_HEADER_BYTES..].to_vec(),
        };
        validate_exrabitq_code(dimension, &code)?;
        Ok(code)
    }
}

/// Validates decoded or constructed `ExRaBitQCode` invariants fail-closed.
pub fn validate_exrabitq_code(dimension: usize, code: &ExRaBitQCode) -> Result<()> {
    let padded_dim = padded_dimension(dimension)?;
    let plane_bytes = padded_dim.div_ceil(8);
    let expected_payload = code.bits.payload_bytes(dimension)?;
    if code.planes.len() != expected_payload {
        return Err(corrupt(&format!(
            "invalid ExRaBitQ plane payload length: expected {expected_payload}, got {}",
            code.planes.len()
        )));
    }
    if !code.norm.is_finite() || code.norm < 0.0 {
        return Err(corrupt(&format!("invalid ExRaBitQ norm {}", code.norm)));
    }
    if !code.dot_scale.is_finite() || code.dot_scale < 0.0 {
        return Err(corrupt(&format!(
            "invalid ExRaBitQ dot_scale {}",
            code.dot_scale
        )));
    }
    if (code.norm == 0.0) != (code.dot_scale == 0.0) {
        return Err(corrupt(&format!(
            "inconsistent zero state in ExRaBitQ header: norm={}, dot_scale={}",
            code.norm, code.dot_scale
        )));
    }
    if code.norm > 0.0 {
        let norm_f64 = f64::from(code.norm);
        let scale_f64 = f64::from(code.dot_scale);
        let sqrt_d = (padded_dim as f64).sqrt();
        let min_scale = (norm_f64 / (code.bits.max_odd_weight() * sqrt_d)) * 0.999;
        let max_scale = norm_f64 * 1.001;
        if scale_f64 < min_scale || scale_f64 > max_scale {
            return Err(corrupt(&format!(
                "ExRaBitQ dot_scale {} outside valid bounds [{min_scale}, {max_scale}]",
                code.dot_scale
            )));
        }
    }
    let rem = padded_dim % 8;
    if rem != 0 {
        let mask = !((1_u8 << rem) - 1);
        for plane_idx in 0..code.bits.total_bits() {
            let tail = code.planes[(plane_idx + 1) * plane_bytes - 1];
            if (tail & mask) != 0 {
                return Err(corrupt(
                    "non-zero padding bits in partial ExRaBitQ bit-plane byte",
                ));
            }
        }
    }
    Ok(())
}

/// Finds the globally optimal 2-bit magnitude assignment `m_i in {0, 1}` maximizing
/// `cos(o, v) = <abs(o), 2m + 1> / ||2m + 1||_2` in `O(D log D)`.
fn optimal_two_bit_magnitudes(abs_unit: &[f64]) -> Vec<u8> {
    let dim = abs_unit.len();
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| abs_unit[b].total_cmp(&abs_unit[a]).then_with(|| a.cmp(&b)));

    let mut dot: f64 = abs_unit.iter().sum();
    let mut norm_sq = dim as f64;
    let mut best_k = 0_usize;
    let mut best_cos_sq = if norm_sq > 0.0 {
        (dot * dot) / norm_sq
    } else {
        0.0
    };

    for (rank, &idx) in order.iter().enumerate() {
        dot += 2.0 * abs_unit[idx];
        norm_sq += 8.0; // 3^2 - 1^2 = 8
        let cos_sq = (dot * dot) / norm_sq;
        if cos_sq > best_cos_sq {
            best_cos_sq = cos_sq;
            best_k = rank + 1;
        }
    }

    let mut mags = vec![0_u8; dim];
    for &idx in &order[..best_k] {
        mags[idx] = 1;
    }
    mags
}

/// Evaluates Lloyd-Max alternating minimization from a starting rescale factor `t0`
/// for `bits` refinement levels, returning `(best_cos_sq, mags)`.
fn refine_magnitudes_from_seed(abs_unit: &[f64], max_level: u8, t0: f64) -> (f64, Vec<u8>) {
    let dim = abs_unit.len();
    let max_f = f64::from(max_level);
    let mut mags = vec![0_u8; dim];
    let mut prev = vec![u8::MAX; dim];
    let mut best_mags = vec![0_u8; dim];
    let mut best_cos_sq = -1.0_f64;
    let mut t = t0;

    for _ in 0..16 {
        if !t.is_finite() || t <= 0.0 {
            break;
        }
        let mut dot = 0.0_f64;
        let mut norm_sq = 0.0_f64;
        let mut changed = false;
        for i in 0..dim {
            let m = (t * abs_unit[i]).floor().clamp(0.0, max_f) as u8;
            if m != prev[i] {
                changed = true;
            }
            mags[i] = m;
            let odd = f64::from(2_u16 * u16::from(m) + 1);
            dot += abs_unit[i] * odd;
            norm_sq += odd * odd;
        }
        if norm_sq > 0.0 {
            let cos_sq = (dot * dot) / norm_sq;
            if cos_sq > best_cos_sq {
                best_cos_sq = cos_sq;
                best_mags.copy_from_slice(&mags);
            }
            let alpha = dot / norm_sq;
            if alpha <= 0.0 || !alpha.is_finite() {
                break;
            }
            t = 0.5 / alpha;
        } else {
            break;
        }
        if !changed {
            break;
        }
        prev.copy_from_slice(&mags);
    }

    (best_cos_sq, best_mags)
}

/// Selects high-accuracy 4-bit magnitude buckets `m_i in {0..=7}` via multi-seed
/// alternating Lloyd-Max optimization maximizing `cos(o, v)`.
fn optimal_four_bit_magnitudes(abs_unit: &[f64]) -> Vec<u8> {
    let dim = abs_unit.len();
    let max_level = ExRaBitQBits::FourBit.max_mag_level();
    let sqrt_d = (dim as f64).sqrt();
    let max_abs = abs_unit.iter().copied().fold(0.0_f64, f64::max);

    let l1: f64 = abs_unit.iter().sum();
    let mut best_cos_sq = if dim > 0 {
        (l1 * l1) / (dim as f64)
    } else {
        0.0
    };
    let mut best_mags = vec![0_u8; dim];

    let t_gauss = 2.98 * sqrt_d;
    let t_heavy = 2.0 * sqrt_d;
    let t_peak = if max_abs > 0.0 {
        (f64::from(max_level) + 0.5) / max_abs
    } else {
        t_gauss
    };
    let t_mid = 0.5 * (t_gauss + t_peak);

    for seed in [t_gauss, t_peak, t_mid, t_heavy] {
        let (cos_sq, candidate) = refine_magnitudes_from_seed(abs_unit, max_level, seed);
        if cos_sq > best_cos_sq {
            best_cos_sq = cos_sq;
            best_mags = candidate;
        }
    }
    best_mags
}

/// Rotates and quantizes a residual vector into an `ExRaBitQCode` (`TwoBit` or `FourBit`).
pub fn quantize_exrabitq_residual(
    dimension: usize,
    values: &[f64],
    bits: ExRaBitQBits,
) -> Result<ExRaBitQCode> {
    let rotated = rotate(dimension, values)?;
    let padded_dim = rotated.len();
    let plane_bytes = padded_dim.div_ceil(8);
    let total_bits = bits.total_bits();
    let ex_bits = bits.ex_bits();
    let max_mag = bits.max_mag_level();

    let mut norm_sq = 0.0_f64;
    for &coord in &rotated {
        norm_sq += coord * coord;
    }
    let norm_f64 = norm_sq.sqrt();
    if !norm_f64.is_finite() {
        return Err(Error::Capacity(
            "ExRaBitQ residual L2 norm overflows f64".into(),
        ));
    }
    let norm = norm_f64 as f32;
    if !norm.is_finite() {
        return Err(Error::Capacity(
            "ExRaBitQ residual L2 norm exceeds f32::MAX".into(),
        ));
    }

    let mut planes = vec![0_u8; total_bits * plane_bytes];
    if norm == 0.0 {
        return Ok(ExRaBitQCode {
            bits,
            norm: 0.0,
            dot_scale: 0.0,
            planes,
        });
    }

    let inv_norm = 1.0 / norm_f64;
    let abs_unit: Vec<f64> = rotated.iter().map(|&c| c.abs() * inv_norm).collect();
    let mags = match bits {
        ExRaBitQBits::TwoBit => optimal_two_bit_magnitudes(&abs_unit),
        ExRaBitQBits::FourBit => optimal_four_bit_magnitudes(&abs_unit),
    };

    let mut dot_vo = 0.0_f64;
    for (idx, (&coord, &m)) in rotated.iter().zip(&mags).enumerate() {
        let is_pos = coord >= 0.0;
        let odd_mag = f64::from(2_u16 * u16::from(m) + 1);
        dot_vo += abs_unit[idx] * odd_mag;

        let u = if is_pos {
            (1_u8 << ex_bits) + m
        } else {
            max_mag - m
        };
        let byte_idx = idx / 8;
        let bit_mask = 1_u8 << (idx % 8);
        for plane_idx in 0..total_bits {
            let shift = total_bits - 1 - plane_idx;
            if ((u >> shift) & 1) != 0 {
                planes[plane_idx * plane_bytes + byte_idx] |= bit_mask;
            }
        }
    }

    if !dot_vo.is_finite() || dot_vo <= 0.0 {
        return Err(Error::Capacity(
            "ExRaBitQ inner correlation is non-positive or non-finite".into(),
        ));
    }
    let dot_scale = (norm_f64 / dot_vo) as f32;
    if !dot_scale.is_finite() || dot_scale <= 0.0 {
        return Err(Error::Capacity(
            "ExRaBitQ dot_scale overflows finite positive f32".into(),
        ));
    }

    Ok(ExRaBitQCode {
        bits,
        norm,
        dot_scale,
        planes,
    })
}

/// Prepared query tables for fast asymmetric ExRaBitQ distance scoring.
///
/// Reuses `crate::rabitq::NibbleTablesF32` (4-row batched L1d tables) with exact
/// `crate::rabitq::NibbleTables` (`f64`) fallback if any query coordinate overflows `f32`.
#[derive(Clone, Debug)]
pub struct PreparedExRaBitQQuery {
    padded_dim: usize,
    plane_bytes: usize,
    q_norm_sq: f64,
    tables_f32: Option<NibbleTablesF32>,
    tables_f64: NibbleTables,
}

impl PreparedExRaBitQQuery {
    /// Prepares lookup tables for a raw query residual vector `q = query - centroid`.
    pub fn from_residual(dimension: usize, values: &[f64]) -> Result<Self> {
        let q_rot = rotate(dimension, values)?;
        let q_norm_sq: f64 = values.iter().map(|&v| v * v).sum();
        if !q_norm_sq.is_finite() {
            return Err(Error::Capacity(
                "ExRaBitQ query squared norm overflows f64".into(),
            ));
        }
        Self::from_rotated(&q_rot, q_norm_sq)
    }

    /// Prepares lookup tables from an already FWHT-rotated query residual `q_rot` and `||q||^2`.
    pub fn from_rotated(q_rot: &[f64], q_norm_sq: f64) -> Result<Self> {
        if !q_norm_sq.is_finite() || q_norm_sq < 0.0 {
            return Err(Error::Invalid(format!(
                "invalid ExRaBitQ query squared norm {q_norm_sq}"
            )));
        }
        let tables_f64 = NibbleTables::from_rotated(q_rot)?;
        let sum_abs: f64 = q_rot.iter().map(|v| v.abs()).sum();
        let tables_f32 = if sum_abs.is_finite() && sum_abs <= f64::from(f32::MAX) * 0.25 {
            NibbleTablesF32::from_rotated(q_rot)?
        } else {
            None
        };
        let padded_dim = tables_f64.padded_dim();
        Ok(Self {
            padded_dim,
            plane_bytes: padded_dim.div_ceil(8),
            q_norm_sq,
            tables_f32,
            tables_f64,
        })
    }

    /// Prepares lookup tables for `R(q - c) = R(q) - R(c)` using pre-rotated vectors.
    pub fn from_rotated_diff(q_rot: &[f64], c_rot: &[f64], q_norm_sq: f64) -> Result<Self> {
        if !q_norm_sq.is_finite() || q_norm_sq < 0.0 {
            return Err(Error::Invalid(format!(
                "invalid ExRaBitQ query squared norm {q_norm_sq}"
            )));
        }
        let tables_f64 = NibbleTables::from_rotated_diff(q_rot, c_rot)?;
        let sum_abs: f64 = q_rot
            .iter()
            .zip(c_rot.iter())
            .map(|(q, c)| (q - c).abs())
            .sum();
        let tables_f32 = if sum_abs.is_finite() && sum_abs <= f64::from(f32::MAX) * 0.25 {
            NibbleTablesF32::from_rotated_diff(q_rot, c_rot)?
        } else {
            None
        };
        let padded_dim = tables_f64.padded_dim();
        Ok(Self {
            padded_dim,
            plane_bytes: padded_dim.div_ceil(8),
            q_norm_sq,
            tables_f32,
            tables_f64,
        })
    }

    /// Returns the padded rotated dimension expected by `self`.
    #[inline]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Returns the query residual squared L2 norm `||q||_2^2`.
    #[inline]
    pub fn q_norm_sq(&self) -> f64 {
        self.q_norm_sq
    }

    /// Estimates `||x - q||_2^2` for a single `ExRaBitQCode`, matching the exact table
    /// precision used by `score_exrabitq_batch_into` so scores never depend on batch position.
    #[inline]
    pub fn estimate_squared_distance(&self, code: &ExRaBitQCode) -> Result<f64> {
        let total_bits = code.bits.total_bits();
        let expected_len = total_bits * self.plane_bytes;
        if code.planes.len() != expected_len {
            return Err(corrupt(&format!(
                "invalid ExRaBitQ plane payload length: expected {expected_len}, got {}",
                code.planes.len()
            )));
        }
        if code.norm == 0.0 || code.dot_scale == 0.0 {
            return Ok(self.q_norm_sq.max(0.0));
        }
        let mut dot_v = 0.0_f64;
        if let Some(tables_f32) = self.tables_f32.as_ref() {
            for plane_idx in 0..total_bits {
                let start = plane_idx * self.plane_bytes;
                let plane = &code.planes[start..start + self.plane_bytes];
                let weight = f64::from(1_u32 << (total_bits - 1 - plane_idx));
                dot_v += weight * f64::from(tables_f32.sign_dot(plane)?);
            }
        } else {
            for plane_idx in 0..total_bits {
                let start = plane_idx * self.plane_bytes;
                let plane = &code.planes[start..start + self.plane_bytes];
                let weight = f64::from(1_u32 << (total_bits - 1 - plane_idx));
                dot_v += weight * self.tables_f64.sign_dot(plane)?;
            }
        }
        let norm_f64 = f64::from(code.norm);
        Ok(
            (norm_f64 * norm_f64 + self.q_norm_sq - 2.0 * f64::from(code.dot_scale) * dot_v)
                .max(0.0),
        )
    }
}

/// Scores a batch of `ExRaBitQCode` candidates against `query`, returning estimated
/// squared Euclidean distances in the same order as `codes`.
pub fn score_exrabitq_batch(
    query: &PreparedExRaBitQQuery,
    codes: &[ExRaBitQCode],
) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(codes.len());
    score_exrabitq_batch_into(query, codes, &mut out)?;
    Ok(out)
}

/// Scores a batch of `ExRaBitQCode` candidates into caller-owned buffer `out`,
/// using 4-row batched `NibbleTablesF32::sign_dot_4` kernels whenever `f32` tables
/// are available and all 4 codes in a group share the same bit width.
pub fn score_exrabitq_batch_into(
    query: &PreparedExRaBitQQuery,
    codes: &[ExRaBitQCode],
    out: &mut Vec<f64>,
) -> Result<()> {
    out.clear();
    out.reserve(codes.len());

    let plane_bytes = query.plane_bytes;
    let Some(tables_f32) = query.tables_f32.as_ref() else {
        for code in codes {
            out.push(query.estimate_squared_distance(code)?);
        }
        return Ok(());
    };

    let mut chunks = codes.chunks_exact(4);
    for group in &mut chunks {
        let bits = group[0].bits;
        let same_bits = group[1].bits == bits && group[2].bits == bits && group[3].bits == bits;
        let total_bits = bits.total_bits();
        let expected_len = total_bits * plane_bytes;
        let valid_lens = group.iter().all(|c| c.planes.len() == expected_len);
        if !same_bits || !valid_lens {
            for code in group {
                out.push(query.estimate_squared_distance(code)?);
            }
            continue;
        }

        let mut dots = [0.0_f64; 4];
        for plane_idx in 0..total_bits {
            let start = plane_idx * plane_bytes;
            let end = start + plane_bytes;
            let plane_dots = tables_f32.sign_dot_4(
                &group[0].planes[start..end],
                &group[1].planes[start..end],
                &group[2].planes[start..end],
                &group[3].planes[start..end],
            )?;
            let weight = f64::from(1_u32 << (total_bits - 1 - plane_idx));
            dots[0] += weight * f64::from(plane_dots[0]);
            dots[1] += weight * f64::from(plane_dots[1]);
            dots[2] += weight * f64::from(plane_dots[2]);
            dots[3] += weight * f64::from(plane_dots[3]);
        }

        for (code, dot_v) in group.iter().zip(dots) {
            if code.norm == 0.0 || code.dot_scale == 0.0 {
                out.push(query.q_norm_sq.max(0.0));
            } else {
                let norm_f64 = f64::from(code.norm);
                let dist = (norm_f64 * norm_f64 + query.q_norm_sq
                    - 2.0 * f64::from(code.dot_scale) * dot_v)
                    .max(0.0);
                out.push(dist);
            }
        }
    }

    for code in chunks.remainder() {
        out.push(query.estimate_squared_distance(code)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rabitq;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_unit_open(&mut self) -> f64 {
            // Map to (0, 1) strictly away from 0 for Box-Muller log().
            let bits = (self.next_u64() >> 11) as f64;
            (bits + 0.5) / ((1_u64 << 53) as f64)
        }

        fn next_gaussian(&mut self) -> f64 {
            let u1 = self.next_unit_open();
            let u2 = self.next_unit_open();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    fn l2_sq(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                let d = x - y;
                d * d
            })
            .sum()
    }

    #[test]
    fn exrabitq_deterministic_roundtrip_and_batch_parity_across_dimensions() {
        for dim in [1_usize, 3, 7, 16, 128, 768, 1536] {
            let mut rng = SplitMix64(0x1234_5678_9abc_def0 ^ (dim as u64));
            let mut residuals = Vec::with_capacity(9);
            for _ in 0..8 {
                let v: Vec<f64> = (0..dim).map(|_| rng.next_gaussian()).collect();
                residuals.push(v);
            }
            residuals.push(vec![0.0_f64; dim]);

            let q: Vec<f64> = (0..dim).map(|_| rng.next_gaussian()).collect();
            let prepared = PreparedExRaBitQQuery::from_residual(dim, &q).unwrap();

            for bits in [ExRaBitQBits::TwoBit, ExRaBitQBits::FourBit] {
                let mut codes = Vec::with_capacity(residuals.len());
                for r in &residuals {
                    let c1 = quantize_exrabitq_residual(dim, r, bits).unwrap();
                    let c2 = quantize_exrabitq_residual(dim, r, bits).unwrap();
                    assert_eq!(
                        c1, c2,
                        "quantization must be deterministic dim={dim} bits={bits:?}"
                    );

                    let encoded = c1.encode_to_bytes();
                    assert_eq!(encoded.len(), bits.encoded_bytes(dim).unwrap());
                    let decoded = ExRaBitQCode::decode_from_bytes(dim, &encoded).unwrap();
                    assert_eq!(decoded, c1, "roundtrip mismatch dim={dim} bits={bits:?}");

                    // Sign plane must match 1-bit RaBitQ sign plane for non-zero vectors.
                    if c1.norm > 0.0 {
                        let rb1 = rabitq::quantize_residual(dim, r).unwrap();
                        assert_eq!(c1.sign_plane(), rb1.code_bytes.as_slice());
                    }
                    codes.push(decoded);
                }

                let batch = score_exrabitq_batch(&prepared, &codes).unwrap();
                assert_eq!(batch.len(), codes.len());
                for (row_idx, (code, &batched)) in codes.iter().zip(&batch).enumerate() {
                    let single = prepared.estimate_squared_distance(code).unwrap();
                    let tol = single.abs().max(1.0) * 1e-4;
                    assert!(
                        (single - batched).abs() <= tol,
                        "dim={dim} bits={bits:?} row={row_idx}: single={single} batched={batched}"
                    );
                }
                // Zero residual must evaluate to ||q||^2.
                let zero_est = batch.last().copied().unwrap();
                assert!(
                    (zero_est - prepared.q_norm_sq()).abs() <= 1e-9,
                    "dim={dim} bits={bits:?}: zero_est={zero_est} q_norm_sq={}",
                    prepared.q_norm_sq()
                );
            }
        }
    }

    #[test]
    fn exrabitq_decode_and_validate_reject_truncated_and_corrupt_buffers() {
        let dim = 3_usize; // padded_dim = 4 -> 4 high padding bits per plane byte
        let sample = vec![0.4, -1.2, 0.7];
        let valid = quantize_exrabitq_residual(dim, &sample, ExRaBitQBits::TwoBit).unwrap();
        let encoded = valid.encode_to_bytes();

        // Truncated header & payload.
        for len in [
            0_usize,
            1,
            EXRABITQ_CODE_HEADER_BYTES - 1,
            encoded.len() - 1,
        ] {
            assert!(
                matches!(
                    ExRaBitQCode::decode_from_bytes(dim, &encoded[..len]),
                    Err(Error::Corrupt(_))
                ),
                "expected Corrupt for truncated len={len}"
            );
        }

        // Trailing garbage byte.
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(matches!(
            ExRaBitQCode::decode_from_bytes(dim, &trailing),
            Err(Error::Corrupt(_))
        ));

        // Bad format version.
        let mut bad_ver = encoded.clone();
        bad_ver[0] = 2;
        assert!(matches!(
            ExRaBitQCode::decode_from_bytes(dim, &bad_ver),
            Err(Error::Corrupt(_))
        ));

        // Unsupported bit width (1, 3, 8).
        for raw_bits in [0_u8, 1, 3, 5, 8] {
            let mut bad_bits = encoded.clone();
            bad_bits[1] = raw_bits;
            assert!(matches!(
                ExRaBitQCode::decode_from_bytes(dim, &bad_bits),
                Err(Error::Corrupt(_))
            ));
        }

        // Non-zero reserved bytes.
        let mut bad_res = encoded.clone();
        bad_res[2] = 1;
        assert!(matches!(
            ExRaBitQCode::decode_from_bytes(dim, &bad_res),
            Err(Error::Corrupt(_))
        ));

        // Non-zero padding bit in trailing byte of plane 1.
        let mut bad_pad = encoded.clone();
        let last = bad_pad.len() - 1;
        bad_pad[last] |= 0x10;
        assert!(matches!(
            ExRaBitQCode::decode_from_bytes(dim, &bad_pad),
            Err(Error::Corrupt(_))
        ));

        // Corrupt norm / dot_scale invariants (NaN, negative, inconsistent zero, out-of-bounds).
        let bad_headers: &[(&str, f32, f32)] = &[
            ("nan_norm", f32::NAN, valid.dot_scale),
            ("neg_norm", -1.0, valid.dot_scale),
            ("inf_scale", valid.norm, f32::INFINITY),
            ("zero_norm_nonzero_scale", 0.0, 0.5),
            ("nonzero_norm_zero_scale", 1.0, 0.0),
            ("scale_above_norm", valid.norm, valid.norm * 2.0),
            ("scale_below_lower_bound", valid.norm, valid.norm * 1e-4),
        ];
        for (name, norm, dot_scale) in bad_headers {
            let mut mutated = valid.clone();
            mutated.norm = *norm;
            mutated.dot_scale = *dot_scale;
            assert!(
                matches!(
                    validate_exrabitq_code(dim, &mutated),
                    Err(Error::Corrupt(_))
                ),
                "expected Corrupt for case={name}"
            );
        }
    }

    #[test]
    fn exrabitq_monotonic_accuracy_and_768d_recall_beats_1bit_at_far_lower_rerank() {
        let dim = 768_usize;
        let num_docs = 1500_usize;
        let num_queries = 25_usize;
        let top_k = 10_usize;
        let mut rng = SplitMix64(0x5eed_cafe_beef_1717);

        // Generate 1500 isotropic residual vectors around a cluster centroid.
        let mut docs: Vec<Vec<f64>> = Vec::with_capacity(num_docs);
        for _ in 0..num_docs {
            let mut v: Vec<f64> = (0..dim).map(|_| rng.next_gaussian()).collect();
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let scale = 1.0 / norm;
            for coord in &mut v {
                *coord *= scale;
            }
            docs.push(v);
        }

        // Quantize all docs under 1-bit RaBitQ, 2-bit ExRaBitQ, and 4-bit ExRaBitQ.
        let rb1_codes: Vec<rabitq::QuantizedCode> = docs
            .iter()
            .map(|d| rabitq::quantize_residual(dim, d).unwrap())
            .collect();
        let ex2_codes: Vec<ExRaBitQCode> = docs
            .iter()
            .map(|d| quantize_exrabitq_residual(dim, d, ExRaBitQBits::TwoBit).unwrap())
            .collect();
        let ex4_codes: Vec<ExRaBitQCode> = docs
            .iter()
            .map(|d| quantize_exrabitq_residual(dim, d, ExRaBitQBits::FourBit).unwrap())
            .collect();

        // Build queries planted near random documents + controlled noise so true top-10 neighbors
        // exist with realistic distance separation (typical ANN cluster distribution).
        let mut queries: Vec<Vec<f64>> = Vec::with_capacity(num_queries);
        for q_idx in 0..num_queries {
            let anchor = &docs[(q_idx * 53) % num_docs];
            let mut q: Vec<f64> = anchor
                .iter()
                .map(|&a| a + 0.65 * rng.next_gaussian() / (dim as f64).sqrt().sqrt())
                .collect();
            let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            for coord in &mut q {
                *coord /= norm;
            }
            queries.push(q);
        }

        let mut err_sum_1bit = 0.0_f64;
        let mut err_sum_2bit = 0.0_f64;
        let mut err_sum_4bit = 0.0_f64;
        let mut total_pairs = 0_usize;

        let mut recall_1bit_r128 = 0.0_f64;
        let mut recall_2bit_r32 = 0.0_f64;
        let mut recall_4bit_r16 = 0.0_f64;
        let mut recall_4bit_r32 = 0.0_f64;

        for q in &queries {
            let q_rot = rabitq::rotate(dim, q).unwrap();
            let q_norm_sq: f64 = q.iter().map(|x| x * x).sum();
            let rb1_tables = rabitq::NibbleTables::from_rotated(&q_rot).unwrap();
            let ex_query = PreparedExRaBitQQuery::from_rotated(&q_rot, q_norm_sq).unwrap();

            let exact_dists: Vec<f64> = docs.iter().map(|d| l2_sq(d, q)).collect();
            let rb1_dists: Vec<f64> = rb1_codes
                .iter()
                .map(|c| {
                    rb1_tables
                        .estimate_squared_distance(q_norm_sq, &c.code_bytes, c.norm, c.inner_corr)
                        .unwrap()
                })
                .collect();
            let ex2_dists = score_exrabitq_batch(&ex_query, &ex2_codes).unwrap();
            let ex4_dists = score_exrabitq_batch(&ex_query, &ex4_codes).unwrap();

            for i in 0..num_docs {
                let exact = exact_dists[i].max(1e-9);
                err_sum_1bit += (rb1_dists[i] - exact).abs() / exact;
                err_sum_2bit += (ex2_dists[i] - exact).abs() / exact;
                err_sum_4bit += (ex4_dists[i] - exact).abs() / exact;
                total_pairs += 1;
            }

            let mut exact_order: Vec<usize> = (0..num_docs).collect();
            exact_order.sort_by(|&a, &b| exact_dists[a].total_cmp(&exact_dists[b]));
            let gt: std::collections::HashSet<usize> =
                exact_order.iter().take(top_k).copied().collect();

            let mut rb1_order: Vec<usize> = (0..num_docs).collect();
            rb1_order.sort_by(|&a, &b| rb1_dists[a].total_cmp(&rb1_dists[b]));
            let hits_1bit_128 = rb1_order
                .iter()
                .take(128)
                .filter(|idx| gt.contains(idx))
                .count();
            recall_1bit_r128 += (hits_1bit_128 as f64) / (top_k as f64);

            let mut ex2_order: Vec<usize> = (0..num_docs).collect();
            ex2_order.sort_by(|&a, &b| ex2_dists[a].total_cmp(&ex2_dists[b]));
            let hits_2bit_32 = ex2_order
                .iter()
                .take(32)
                .filter(|idx| gt.contains(idx))
                .count();
            recall_2bit_r32 += (hits_2bit_32 as f64) / (top_k as f64);

            let mut ex4_order: Vec<usize> = (0..num_docs).collect();
            ex4_order.sort_by(|&a, &b| ex4_dists[a].total_cmp(&ex4_dists[b]));
            let hits_4bit_16 = ex4_order
                .iter()
                .take(16)
                .filter(|idx| gt.contains(idx))
                .count();
            let hits_4bit_32 = ex4_order
                .iter()
                .take(32)
                .filter(|idx| gt.contains(idx))
                .count();
            recall_4bit_r16 += (hits_4bit_16 as f64) / (top_k as f64);
            recall_4bit_r32 += (hits_4bit_32 as f64) / (top_k as f64);
        }

        let mean_err_1bit = err_sum_1bit / (total_pairs as f64);
        let mean_err_2bit = err_sum_2bit / (total_pairs as f64);
        let mean_err_4bit = err_sum_4bit / (total_pairs as f64);

        let avg_recall_1bit_r128 = recall_1bit_r128 / (num_queries as f64);
        let avg_recall_2bit_r32 = recall_2bit_r32 / (num_queries as f64);
        let avg_recall_4bit_r16 = recall_4bit_r16 / (num_queries as f64);
        let avg_recall_4bit_r32 = recall_4bit_r32 / (num_queries as f64);

        eprintln!(
            "768d ExRaBitQ metrics: MRE 1b={mean_err_1bit:.5} 2b={mean_err_2bit:.5} 4b={mean_err_4bit:.5} | \
             recall@10: 1b@128={avg_recall_1bit_r128:.4} 2b@32={avg_recall_2bit_r32:.4} 4b@16={avg_recall_4bit_r16:.4} 4b@32={avg_recall_4bit_r32:.4}"
        );

        // Strictly monotonic accuracy improvement: FourBit > TwoBit > 1-bit RaBitQ.
        assert!(
            mean_err_4bit < mean_err_2bit && mean_err_2bit < mean_err_1bit,
            "expected monotonic MRE improvement: 4b={mean_err_4bit} < 2b={mean_err_2bit} < 1b={mean_err_1bit}"
        );
        // 2-bit at rerank=32 and 4-bit at rerank=16..32 must meet or exceed 1-bit at rerank=128.
        assert!(
            avg_recall_2bit_r32 >= avg_recall_1bit_r128,
            "expected 2-bit@32 ({avg_recall_2bit_r32:.4}) >= 1-bit@128 ({avg_recall_1bit_r128:.4})"
        );
        assert!(
            avg_recall_4bit_r16 >= avg_recall_1bit_r128,
            "expected 4-bit@16 ({avg_recall_4bit_r16:.4}) >= 1-bit@128 ({avg_recall_1bit_r128:.4})"
        );
        assert!(
            avg_recall_4bit_r32 >= avg_recall_2bit_r32,
            "expected 4-bit@32 ({avg_recall_4bit_r32:.4}) >= 2-bit@32 ({avg_recall_2bit_r32:.4})"
        );
    }

    #[test]
    fn exrabitq_large_finite_query_falls_back_to_f64_without_f32_overflow() {
        let dim = 4;
        let res = [1.0_f64, 0.0, 0.0, 0.0];
        let code = quantize_exrabitq_residual(dim, &res, ExRaBitQBits::TwoBit).unwrap();
        let large_query = [2e38_f64, 0.0, 0.0, 0.0];
        let prepared = PreparedExRaBitQQuery::from_residual(dim, &large_query).unwrap();
        assert!(prepared.tables_f32.is_none());

        let scalar = prepared.estimate_squared_distance(&code).unwrap();
        let batch = score_exrabitq_batch(&prepared, &[code]).unwrap();
        assert!(scalar.is_finite() && scalar > 0.0);
        assert_eq!(batch[0].to_bits(), scalar.to_bits());
    }

    #[test]
    fn exrabitq_batch_scores_are_position_independent_across_chunk_and_tail() {
        let dim = 1;
        let code = quantize_exrabitq_residual(dim, &[1.0_f64], ExRaBitQBits::FourBit).unwrap();
        let query = [1.0_f64 + f64::from(2.0_f32).powi(-25)];
        let prepared = PreparedExRaBitQQuery::from_residual(dim, &query).unwrap();

        let five = vec![code.clone(); 5];
        let batch = score_exrabitq_batch(&prepared, &five).unwrap();
        let single = prepared.estimate_squared_distance(&code).unwrap();
        for d in batch {
            assert_eq!(d.to_bits(), single.to_bits());
        }
    }
}
