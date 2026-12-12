#![forbid(unsafe_code)]

//! Deterministic padded Fast Walsh-Hadamard transform and 1-bit RaBitQ asymmetric
//! squared-distance estimation.

use crate::error::{Error, Result, corrupt};

const RABITQ_SIGN_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const RABITQ_SIGN_STEP: u64 = 0xBF58_476D_1CE4_E5B9;
const RABITQ_MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;
const RABITQ_MIX_B: u64 = 0x94D0_49BB_1331_11EB;

/// Maximum unpadded vector dimension accepted by RaBitQ rotation and coding.
pub const MAX_DIMENSION: usize = s3v_format::MAX_DIMENSION;

/// Number of header bytes prepended to each RaBitQ row (`norm: f32` + `inner_corr: f32`).
pub const CODE_HEADER_BYTES: usize = 2 * size_of::<f32>();

/// Validated RaBitQ quantized code parameters for one residual vector.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantizedCode {
    pub norm: f32,
    pub inner_corr: f32,
    pub code_bytes: Vec<u8>,
}

/// Precomputed per-nibble sign dot-product tables for fast page-level RaBitQ scoring.
#[derive(Clone, Debug)]
pub struct NibbleTables {
    padded_dim: usize,
    sqrt_padded_dim: f64,
    tables: Vec<[f64; 16]>,
}

impl NibbleTables {
    /// Builds nibble lookup tables once per rotated query residual `q_rot`.
    pub fn from_rotated(q_rot: &[f64]) -> Result<Self> {
        let padded_dim = q_rot.len();
        if padded_dim == 0 || !padded_dim.is_power_of_two() || padded_dim > MAX_DIMENSION {
            return Err(Error::Invalid(format!(
                "invalid RaBitQ padded dimension {padded_dim}"
            )));
        }
        let code_len = padded_dim.div_ceil(8);
        let mut tables = Vec::with_capacity(code_len * 2);
        for byte_idx in 0..code_len {
            let base = byte_idx * 8;
            tables.push(sign_nibble_table(q_rot, base, padded_dim));
            tables.push(sign_nibble_table(q_rot, base + 4, padded_dim));
        }
        Ok(Self {
            padded_dim,
            sqrt_padded_dim: (padded_dim as f64).sqrt(),
            tables,
        })
    }

    /// Computes `<s, q_rot>` from packed 1-bit sign bytes.
    #[inline]
    pub fn sign_dot(&self, code_bytes: &[u8]) -> Result<f64> {
        let expected = self.padded_dim.div_ceil(8);
        if code_bytes.len() != expected {
            return Err(corrupt(&format!(
                "invalid RaBitQ code length: expected {expected}, got {}",
                code_bytes.len()
            )));
        }
        let mut dot0 = 0.0_f64;
        let mut dot1 = 0.0_f64;
        let mut dot2 = 0.0_f64;
        let mut dot3 = 0.0_f64;
        let mut byte_chunks = code_bytes.chunks_exact(4);
        let mut table_chunks = self.tables.chunks_exact(8);
        for (bytes, tables) in (&mut byte_chunks).zip(&mut table_chunks) {
            let b0 = bytes[0];
            let b1 = bytes[1];
            let b2 = bytes[2];
            let b3 = bytes[3];
            dot0 += tables[0][usize::from(b0 & 0x0f)] + tables[1][usize::from(b0 >> 4)];
            dot1 += tables[2][usize::from(b1 & 0x0f)] + tables[3][usize::from(b1 >> 4)];
            dot2 += tables[4][usize::from(b2 & 0x0f)] + tables[5][usize::from(b2 >> 4)];
            dot3 += tables[6][usize::from(b3 & 0x0f)] + tables[7][usize::from(b3 >> 4)];
        }
        for (&byte, pair) in byte_chunks
            .remainder()
            .iter()
            .zip(table_chunks.remainder().chunks_exact(2))
        {
            dot0 += pair[0][usize::from(byte & 0x0f)] + pair[1][usize::from(byte >> 4)];
        }
        Ok((dot0 + dot1) + (dot2 + dot3))
    }

    /// Estimates `||x - q||^2` against precomputed query tables and `||q||^2`.
    #[inline]
    pub fn estimate_squared_distance(
        &self,
        q_norm_sq: f64,
        code_bytes: &[u8],
        norm: f32,
        inner_corr: f32,
    ) -> Result<f64> {
        if norm == 0.0 || inner_corr == 0.0 {
            if code_bytes.len() != self.padded_dim.div_ceil(8) {
                return Err(corrupt(&format!(
                    "invalid RaBitQ code length: expected {}, got {}",
                    self.padded_dim.div_ceil(8),
                    code_bytes.len()
                )));
            }
            return Ok(q_norm_sq.max(0.0));
        }
        let dot_sign = self.sign_dot(code_bytes)?;
        let scale = f64::from(norm) / (f64::from(inner_corr) * self.sqrt_padded_dim);
        let norm_f64 = f64::from(norm);
        Ok((norm_f64 * norm_f64 + q_norm_sq - 2.0 * scale * dot_sign).max(0.0))
    }
}

/// Compact `[f32; 16]` per-nibble sign dot-product tables (64-byte cache-line aligned size;
/// 16 KiB total for `768d`) with 4-row batched lookup to amortize L1d table loads.
#[derive(Clone, Debug)]
pub struct NibbleTablesF32 {
    padded_dim: usize,
    tables: Vec<[f32; 16]>,
}

impl NibbleTablesF32 {
    /// Builds `f32` nibble lookup tables from a rotated query residual `q_rot`.
    /// Returns `Ok(None)` if any entry overflows finite `f32` so callers can fall back to `f64`.
    pub fn from_rotated(q_rot: &[f64]) -> Result<Option<Self>> {
        let padded_dim = q_rot.len();
        if padded_dim == 0 || !padded_dim.is_power_of_two() || padded_dim > MAX_DIMENSION {
            return Err(Error::Invalid(format!(
                "invalid RaBitQ padded dimension {padded_dim}"
            )));
        }
        let mut q_f32 = [0.0_f32; MAX_DIMENSION];
        for (dst, &src) in q_f32[..padded_dim].iter_mut().zip(q_rot) {
            let narrowed = src as f32;
            if !narrowed.is_finite() {
                return Ok(None);
            }
            *dst = narrowed;
        }
        Ok(Some(Self::from_f32_rotated_slice(&q_f32[..padded_dim])))
    }

    /// Builds `f32` nibble lookup tables for `R(q - c) = R(q) - R(c)` using pre-rotated vectors,
    /// avoiding a repeat `O(D log D)` FWHT transform on cached cluster centers.
    pub fn from_rotated_diff(q_rot: &[f64], c_rot: &[f64]) -> Result<Option<Self>> {
        let padded_dim = q_rot.len();
        if padded_dim == 0
            || c_rot.len() != padded_dim
            || !padded_dim.is_power_of_two()
            || padded_dim > MAX_DIMENSION
        {
            return Err(Error::Invalid(format!(
                "invalid RaBitQ rotated pair dimensions ({}, {})",
                q_rot.len(),
                c_rot.len()
            )));
        }
        let mut diff_f32 = [0.0_f32; MAX_DIMENSION];
        for ((dst, &q), &c) in diff_f32[..padded_dim].iter_mut().zip(q_rot).zip(c_rot) {
            let narrowed = (q - c) as f32;
            if !narrowed.is_finite() {
                return Ok(None);
            }
            *dst = narrowed;
        }
        Ok(Some(Self::from_f32_rotated_slice(&diff_f32[..padded_dim])))
    }

    fn from_f32_rotated_slice(q_rot: &[f32]) -> Self {
        let padded_dim = q_rot.len();
        let code_len = padded_dim.div_ceil(8);
        let mut tables = Vec::with_capacity(code_len * 2);
        for byte_idx in 0..code_len {
            let base = byte_idx * 8;
            tables.push(sign_nibble_table_f32(q_rot, base, padded_dim));
            tables.push(sign_nibble_table_f32(q_rot, base + 4, padded_dim));
        }
        Self { padded_dim, tables }
    }

    /// Computes `<s, q_rot>` in `f32` for one packed 1-bit sign code.
    #[inline]
    pub fn sign_dot(&self, code_bytes: &[u8]) -> Result<f32> {
        let expected = self.padded_dim.div_ceil(8);
        if code_bytes.len() != expected {
            return Err(corrupt(&format!(
                "invalid RaBitQ code length: expected {expected}, got {}",
                code_bytes.len()
            )));
        }
        let (mut dot0, mut dot1, mut dot2, mut dot3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        let mut byte_chunks = code_bytes.chunks_exact(4);
        let mut table_chunks = self.tables.chunks_exact(8);
        for (bytes, tables) in (&mut byte_chunks).zip(&mut table_chunks) {
            let b0 = bytes[0];
            let b1 = bytes[1];
            let b2 = bytes[2];
            let b3 = bytes[3];
            dot0 += tables[0][usize::from(b0 & 0x0f)] + tables[1][usize::from(b0 >> 4)];
            dot1 += tables[2][usize::from(b1 & 0x0f)] + tables[3][usize::from(b1 >> 4)];
            dot2 += tables[4][usize::from(b2 & 0x0f)] + tables[5][usize::from(b2 >> 4)];
            dot3 += tables[6][usize::from(b3 & 0x0f)] + tables[7][usize::from(b3 >> 4)];
        }
        for (&byte, pair) in byte_chunks
            .remainder()
            .iter()
            .zip(table_chunks.remainder().chunks_exact(2))
        {
            dot0 += pair[0][usize::from(byte & 0x0f)] + pair[1][usize::from(byte >> 4)];
        }
        Ok((dot0 + dot1) + (dot2 + dot3))
    }

    /// Computes `<s_i, q_rot>` across 4 rows simultaneously, reusing each pair of `[f32; 16]`
    /// lookup tables across all 4 sign bytes while keeping 8 independent FP accumulators.
    #[inline]
    pub fn sign_dot_4(&self, c0: &[u8], c1: &[u8], c2: &[u8], c3: &[u8]) -> Result<[f32; 4]> {
        let expected = self.padded_dim.div_ceil(8);
        if c0.len() != expected
            || c1.len() != expected
            || c2.len() != expected
            || c3.len() != expected
        {
            return Err(corrupt("invalid RaBitQ code length in batch"));
        }
        let (mut d0_lo, mut d0_hi) = (0.0_f32, 0.0_f32);
        let (mut d1_lo, mut d1_hi) = (0.0_f32, 0.0_f32);
        let (mut d2_lo, mut d2_hi) = (0.0_f32, 0.0_f32);
        let (mut d3_lo, mut d3_hi) = (0.0_f32, 0.0_f32);
        for ((((&b0, &b1), &b2), &b3), pair) in c0[..expected]
            .iter()
            .zip(&c1[..expected])
            .zip(&c2[..expected])
            .zip(&c3[..expected])
            .zip(self.tables.chunks_exact(2))
        {
            let lo = &pair[0];
            let hi = &pair[1];
            d0_lo += lo[usize::from(b0 & 0x0f)];
            d0_hi += hi[usize::from(b0 >> 4)];
            d1_lo += lo[usize::from(b1 & 0x0f)];
            d1_hi += hi[usize::from(b1 >> 4)];
            d2_lo += lo[usize::from(b2 & 0x0f)];
            d2_hi += hi[usize::from(b2 >> 4)];
            d3_lo += lo[usize::from(b3 & 0x0f)];
            d3_hi += hi[usize::from(b3 >> 4)];
        }
        Ok([d0_lo + d0_hi, d1_lo + d1_hi, d2_lo + d2_hi, d3_lo + d3_hi])
    }
}

/// Returns the smallest power-of-two padded dimension `D >= dimension`.
pub fn padded_dimension(dimension: usize) -> Result<usize> {
    if dimension == 0 || dimension > MAX_DIMENSION {
        return Err(Error::Invalid(format!(
            "RaBitQ dimension {dimension} outside 1..={MAX_DIMENSION}"
        )));
    }
    Ok(dimension.next_power_of_two())
}

/// Returns the packed 1-bit sign payload length (`D.div_ceil(8)`) for `dimension`.
pub fn sign_code_bytes_len(dimension: usize) -> Result<usize> {
    Ok(padded_dimension(dimension)?.div_ceil(8))
}

#[inline]
fn diagonal_sign(index: usize) -> f64 {
    let mut x = RABITQ_SIGN_SEED.wrapping_add((index as u64).wrapping_mul(RABITQ_SIGN_STEP));
    x = (x ^ (x >> 30)).wrapping_mul(RABITQ_MIX_A);
    x = (x ^ (x >> 27)).wrapping_mul(RABITQ_MIX_B);
    x ^= x >> 31;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

/// Applies the orthogonal randomized Walsh-Hadamard rotation `R(v) = (H_D / sqrt(D)) * S * pad(v)`.
pub fn rotate(dimension: usize, values: &[f64]) -> Result<Vec<f64>> {
    let padded_dim = padded_dimension(dimension)?;
    if values.len() != dimension {
        return Err(Error::Invalid(format!(
            "RaBitQ vector length mismatch: expected {dimension}, got {}",
            values.len()
        )));
    }

    let mut out = vec![0.0_f64; padded_dim];
    for (idx, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::Invalid(format!(
                "RaBitQ input coordinate {idx} must be finite"
            )));
        }
        out[idx] = value * diagonal_sign(idx);
    }

    let mut half = 1_usize;
    while half < padded_dim {
        let step = half << 1;
        for chunk in out.chunks_exact_mut(step) {
            let (left, right) = chunk.split_at_mut(half);
            for (a, b) in left.iter_mut().zip(right) {
                let av = *a;
                let bv = *b;
                *a = av + bv;
                *b = av - bv;
            }
        }
        half = step;
    }

    let inv_sqrt_d = 1.0 / (padded_dim as f64).sqrt();
    for value in &mut out {
        *value *= inv_sqrt_d;
    }
    Ok(out)
}

/// Rotates and 1-bit quantizes a residual vector into `(norm, inner_corr, code_bytes)`.
pub fn quantize_residual(dimension: usize, values: &[f64]) -> Result<QuantizedCode> {
    let rotated = rotate(dimension, values)?;
    let padded_dim = rotated.len();
    let sqrt_d = (padded_dim as f64).sqrt();

    let mut norm_sq = 0.0_f64;
    let mut l1 = 0.0_f64;
    let mut code_bytes = vec![0_u8; padded_dim.div_ceil(8)];
    for (idx, &coord) in rotated.iter().enumerate() {
        norm_sq += coord * coord;
        l1 += coord.abs();
        if coord >= 0.0 {
            code_bytes[idx / 8] |= 1_u8 << (idx % 8);
        }
    }

    let norm_f64 = norm_sq.sqrt();
    if !norm_f64.is_finite() {
        return Err(Error::Capacity(
            "RaBitQ residual L2 norm overflows f64".into(),
        ));
    }
    let norm = norm_f64 as f32;
    if !norm.is_finite() {
        return Err(Error::Capacity(
            "RaBitQ residual L2 norm exceeds f32::MAX".into(),
        ));
    }

    let inner_corr = if norm == 0.0 || !l1.is_finite() {
        if !l1.is_finite() {
            return Err(Error::Capacity(
                "RaBitQ rotated L1 norm overflows f64".into(),
            ));
        }
        0.0_f32
    } else {
        (l1 / (norm_f64 * sqrt_d)) as f32
    };

    Ok(QuantizedCode {
        norm,
        inner_corr,
        code_bytes,
    })
}

/// Validates decoded RaBitQ `(norm, inner_corr, code_bytes)` invariants fail-closed.
pub fn validate_code(
    dimension: usize,
    norm: f32,
    inner_corr: f32,
    code_bytes: &[u8],
) -> Result<()> {
    let padded_dim = padded_dimension(dimension)?;
    let expected_len = padded_dim.div_ceil(8);
    if code_bytes.len() != expected_len {
        return Err(corrupt(&format!(
            "invalid RaBitQ code length: expected {expected_len}, got {}",
            code_bytes.len()
        )));
    }
    if !norm.is_finite() || norm < 0.0 {
        return Err(corrupt(&format!("invalid RaBitQ norm {norm}")));
    }
    if !inner_corr.is_finite() || !(0.0..=1.000_001).contains(&inner_corr) {
        return Err(corrupt(&format!("invalid RaBitQ inner_corr {inner_corr}")));
    }
    if (norm == 0.0) != (inner_corr == 0.0) {
        return Err(corrupt(&format!(
            "inconsistent zero state in RaBitQ header: norm={norm}, inner_corr={inner_corr}"
        )));
    }
    let rem = padded_dim % 8;
    if rem != 0 {
        let mask = !((1_u8 << rem) - 1);
        if (code_bytes[expected_len - 1] & mask) != 0 {
            return Err(corrupt("non-zero padding bits in partial RaBitQ sign byte"));
        }
    }
    Ok(())
}

/// Estimates `||x - q||^2` from a rotated query `q_rot`, its squared norm `q_norm_sq`,
/// and a quantized row `(code_bytes, norm, inner_corr)`.
#[inline]
pub fn estimate_squared_distance(
    q_rot: &[f64],
    q_norm_sq: f64,
    code_bytes: &[u8],
    norm: f32,
    inner_corr: f32,
) -> f64 {
    let padded_dim = q_rot.len();
    assert!(
        padded_dim > 0 && padded_dim.is_power_of_two(),
        "q_rot length {padded_dim} must be a non-zero power of two"
    );
    assert_eq!(
        code_bytes.len(),
        padded_dim.div_ceil(8),
        "RaBitQ code_bytes length mismatch"
    );

    if norm == 0.0 || inner_corr == 0.0 {
        return q_norm_sq.max(0.0);
    }

    let mut dot_sign = 0.0_f64;
    for (idx, &q_val) in q_rot.iter().enumerate() {
        let bit = (code_bytes[idx / 8] >> (idx % 8)) & 1;
        if bit != 0 {
            dot_sign += q_val;
        } else {
            dot_sign -= q_val;
        }
    }

    let scale = f64::from(norm) / (f64::from(inner_corr) * (padded_dim as f64).sqrt());
    let norm_f64 = f64::from(norm);
    (norm_f64 * norm_f64 + q_norm_sq - 2.0 * scale * dot_sign).max(0.0)
}

fn sign_nibble_table(values: &[f64], base: usize, limit: usize) -> [f64; 16] {
    let mut table = [0.0_f64; 16];
    let lanes = limit.saturating_sub(base).min(4);
    if lanes == 0 {
        return table;
    }
    let slice = &values[base..base + lanes];
    table[0] = -slice.iter().sum::<f64>();
    for (bit, &val) in slice.iter().enumerate() {
        let step = 1 << bit;
        let two_val = 2.0 * val;
        for b in 0..step {
            table[b + step] = table[b] + two_val;
        }
    }
    let used = 1 << lanes;
    for hi in (used..16).step_by(used) {
        table.copy_within(0..used, hi);
    }
    table
}

fn sign_nibble_table_f32(values: &[f32], base: usize, limit: usize) -> [f32; 16] {
    let mut table = [0.0_f32; 16];
    let lanes = limit.saturating_sub(base).min(4);
    if lanes == 0 {
        return table;
    }
    let slice = &values[base..base + lanes];
    table[0] = -slice.iter().sum::<f32>();
    for (bit, &val) in slice.iter().enumerate() {
        let step = 1 << bit;
        let two_val = 2.0_f32 * val;
        for b in 0..step {
            table[b + step] = table[b] + two_val;
        }
    }
    let used = 1 << lanes;
    for hi in (used..16).step_by(used) {
        table.copy_within(0..used, hi);
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walsh_hadamard_rotation_preserves_norms_and_inner_products() {
        for dim in [1_usize, 3, 7, 13, 128, 768, 1536, MAX_DIMENSION] {
            let a: Vec<f64> = (0..dim)
                .map(|i| (((i * 37 + 11) % 23) as f64 - 11.0) * 0.13)
                .collect();
            let b: Vec<f64> = (0..dim)
                .map(|i| (((i * 19 + 5) % 17) as f64 - 8.0) * 0.17)
                .collect();

            let rot_a = rotate(dim, &a).unwrap();
            let rot_b = rotate(dim, &b).unwrap();
            assert_eq!(rot_a.len(), dim.next_power_of_two());

            let orig_norm_sq: f64 = a.iter().map(|v| v * v).sum();
            let rot_norm_sq: f64 = rot_a.iter().map(|v| v * v).sum();
            assert!(
                (orig_norm_sq - rot_norm_sq).abs() <= orig_norm_sq.max(1.0) * 1e-11,
                "dim={dim}: orig={orig_norm_sq} rot={rot_norm_sq}"
            );

            let orig_dot: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let rot_dot: f64 = rot_a.iter().zip(&rot_b).map(|(x, y)| x * y).sum();
            assert!(
                (orig_dot - rot_dot).abs() <= orig_norm_sq.max(1.0) * 1e-11,
                "dim={dim}: orig_dot={orig_dot} rot_dot={rot_dot}"
            );
        }
    }

    #[test]
    fn quantize_and_estimate_match_nibble_tables_and_zero_residual() {
        for dim in [1_usize, 3, 7, 128, 768, 1536, MAX_DIMENSION] {
            let x: Vec<f64> = (0..dim)
                .map(|i| (((i * 13 + 3) % 19) as f64 - 9.0) * 0.25)
                .collect();
            let q: Vec<f64> = (0..dim)
                .map(|i| (((i * 29 + 7) % 11) as f64 - 5.0) * 0.2)
                .collect();

            let quantized = quantize_residual(dim, &x).unwrap();
            validate_code(
                dim,
                quantized.norm,
                quantized.inner_corr,
                &quantized.code_bytes,
            )
            .unwrap();

            let q_rot = rotate(dim, &q).unwrap();
            let q_norm_sq: f64 = q.iter().map(|v| v * v).sum();
            let scalar_est = estimate_squared_distance(
                &q_rot,
                q_norm_sq,
                &quantized.code_bytes,
                quantized.norm,
                quantized.inner_corr,
            );

            let tables = NibbleTables::from_rotated(&q_rot).unwrap();
            let lut_est = tables
                .estimate_squared_distance(
                    q_norm_sq,
                    &quantized.code_bytes,
                    quantized.norm,
                    quantized.inner_corr,
                )
                .unwrap();
            assert!(
                (scalar_est - lut_est).abs() <= scalar_est.abs().max(1.0) * 1e-12,
                "dim={dim}: scalar={scalar_est} lut={lut_est}"
            );

            let zero = vec![0.0_f64; dim];
            let q_zero = quantize_residual(dim, &zero).unwrap();
            assert_eq!(q_zero.norm, 0.0);
            assert_eq!(q_zero.inner_corr, 0.0);
            let zero_est = estimate_squared_distance(
                &q_rot,
                q_norm_sq,
                &q_zero.code_bytes,
                q_zero.norm,
                q_zero.inner_corr,
            );
            assert!((zero_est - q_norm_sq).abs() < 1e-12);
        }
    }

    #[test]
    fn validate_code_rejects_corrupt_headers_lengths_and_padding() {
        assert!(validate_code(3, 1.0, 0.5, &[0b0001_0000]).is_err());
        assert!(validate_code(8, f32::NAN, 0.5, &[0]).is_err());
        assert!(validate_code(8, -1.0, 0.5, &[0]).is_err());
        assert!(validate_code(8, 1.0, 0.0, &[0]).is_err());
        assert!(validate_code(8, 0.0, 0.5, &[0]).is_err());
        assert!(validate_code(8, 1.0, 1.5, &[0]).is_err());
        assert!(validate_code(8, 1.0, 0.5, &[0, 0]).is_err());
    }

    #[test]
    fn nibble_tables_f32_and_sign_dot_4_match_f64_across_dimensions() {
        for dim in [1_usize, 3, 7, 128, 768, 1536, MAX_DIMENSION] {
            let q: Vec<f64> = (0..dim)
                .map(|i| (((i * 29 + 7) % 19) as f64 - 9.0) * 0.17)
                .collect();
            let q_rot = rotate(dim, &q).unwrap();
            let t64 = NibbleTables::from_rotated(&q_rot).unwrap();
            let t32 = NibbleTablesF32::from_rotated(&q_rot).unwrap().unwrap();
            let codes: Vec<Vec<u8>> = (0..4)
                .map(|row| {
                    let x: Vec<f64> = (0..dim)
                        .map(|i| (((i * (row + 11) + row * 7) % 23) as f64 - 11.0) * 0.19)
                        .collect();
                    quantize_residual(dim, &x).unwrap().code_bytes
                })
                .collect();
            let batch = t32
                .sign_dot_4(&codes[0], &codes[1], &codes[2], &codes[3])
                .unwrap();
            for row in 0..4 {
                let d64 = t64.sign_dot(&codes[row]).unwrap();
                let d32_single = t32.sign_dot(&codes[row]).unwrap();
                assert!((f64::from(d32_single) - f64::from(batch[row])).abs() <= 1e-4);
                let tol = d64.abs().max(1.0) * 1e-4;
                assert!(
                    (d64 - f64::from(batch[row])).abs() <= tol,
                    "dim={dim} row={row}: d64={d64} d32={}",
                    batch[row]
                );
            }
        }
    }

    #[test]
    fn rotated_difference_matches_direct_residual_rotation() {
        for dim in [1_usize, 3, 7, 128, 768, 1536] {
            let q: Vec<f64> = (0..dim).map(|i| ((i % 13) as f64 - 6.0) * 0.15).collect();
            let c: Vec<f64> = (0..dim).map(|i| ((i % 17) as f64 - 8.0) * 0.11).collect();
            let diff: Vec<f64> = q.iter().zip(&c).map(|(qv, cv)| qv - cv).collect();
            let direct = rotate(dim, &diff).unwrap();
            let q_rot = rotate(dim, &q).unwrap();
            let c_rot = rotate(dim, &c).unwrap();
            for (d, (qr, cr)) in direct.iter().zip(q_rot.iter().zip(&c_rot)) {
                assert!((d - (qr - cr)).abs() <= 1e-11);
            }
            let td = NibbleTablesF32::from_rotated(&direct).unwrap().unwrap();
            let tdiff = NibbleTablesF32::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let code = quantize_residual(dim, &diff).unwrap().code_bytes;
            assert!(
                (f64::from(td.sign_dot(&code).unwrap())
                    - f64::from(tdiff.sign_dot(&code).unwrap()))
                .abs()
                    <= 1e-4
            );
        }
    }
}
