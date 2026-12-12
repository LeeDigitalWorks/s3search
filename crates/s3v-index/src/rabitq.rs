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
        for base in (0..padded_dim).step_by(step) {
            for offset in 0..half {
                let a = out[base + offset];
                let b = out[base + offset + half];
                out[base + offset] = a + b;
                out[base + offset + half] = a - b;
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
    for (nibble, entry) in table.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for bit in 0..lanes {
            let val = values[base + bit];
            if (nibble & (1 << bit)) != 0 {
                sum += val;
            } else {
                sum -= val;
            }
        }
        *entry = sum;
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
}
