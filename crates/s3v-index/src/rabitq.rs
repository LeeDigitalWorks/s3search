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

/// Maximum number of `u64` words required to store `MAX_DIMENSION` 1-bit sign codes.
pub const MAX_WORDS: usize = MAX_DIMENSION.div_ceil(64);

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
    /// Returns the padded rotated dimension expected by `self`.
    #[inline]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Returns heap bytes retained by the lookup table vector.
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.tables.capacity() * core::mem::size_of::<[f64; 16]>()
    }

    /// Builds nibble lookup tables once per rotated query residual `q_rot`.
    pub fn from_rotated(q_rot: &[f64]) -> Result<Self> {
        let padded_dim = validate_rotated_dim_len(q_rot.len())?;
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

    /// Builds `f64` nibble lookup tables for `R(q - c) = R(q) - R(c)` without intermediate
    /// `Vec<f64>` allocation.
    pub fn from_rotated_diff(q_rot: &[f64], c_rot: &[f64]) -> Result<Self> {
        Self::from_rotated_diff_slice(q_rot, c_rot)
    }

    /// Rebuilds `self` in place for `R(q - c) = R(q) - R(c)` from `f64` vectors, reusing
    /// `self.tables` capacity.
    pub fn fill_rotated_diff(&mut self, q_rot: &[f64], c_rot: &[f64]) -> Result<()> {
        self.fill_rotated_diff_slice(q_rot, c_rot)
    }

    /// Builds `f64` nibble lookup tables for `R(q - c) = R(q) - R(c)` from `f32` vectors
    /// without intermediate `Vec<f64>` allocation.
    pub fn from_rotated_diff_f32(q_rot: &[f32], c_rot: &[f32]) -> Result<Self> {
        Self::from_rotated_diff_slice(q_rot, c_rot)
    }

    /// Rebuilds `self` in place for `R(q - c) = R(q) - R(c)` from `f32` vectors, reusing
    /// `self.tables` capacity.
    pub fn fill_rotated_diff_f32(&mut self, q_rot: &[f32], c_rot: &[f32]) -> Result<()> {
        self.fill_rotated_diff_slice(q_rot, c_rot)
    }

    fn from_rotated_diff_slice<T: FloatDiffF64>(q_rot: &[T], c_rot: &[T]) -> Result<Self> {
        let mut out = Self {
            padded_dim: 0,
            sqrt_padded_dim: 0.0,
            tables: Vec::new(),
        };
        out.fill_rotated_diff_slice(q_rot, c_rot)?;
        Ok(out)
    }

    fn fill_rotated_diff_slice<T: FloatDiffF64>(&mut self, q_rot: &[T], c_rot: &[T]) -> Result<()> {
        let padded_dim = validate_rotated_pair_len(q_rot.len(), c_rot.len())?;
        let code_len = padded_dim.div_ceil(8);
        let needed = code_len * 2;
        self.tables.clear();
        self.tables.reserve(needed);
        for byte_idx in 0..code_len {
            let base = byte_idx * 8;
            self.tables
                .push(sign_nibble_table_diff(q_rot, c_rot, base, padded_dim));
            self.tables
                .push(sign_nibble_table_diff(q_rot, c_rot, base + 4, padded_dim));
        }
        self.padded_dim = padded_dim;
        self.sqrt_padded_dim = (padded_dim as f64).sqrt();
        Ok(())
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

    /// Computes `<s, q_rot>` from packed little-endian `u64` sign words (`words = padded_dim.div_ceil(64)`).
    #[inline]
    pub fn sign_dot_u64(&self, code_words: &[u64]) -> Result<f64> {
        let expected_bytes = self.padded_dim.div_ceil(8);
        let expected_words = self.padded_dim.div_ceil(64);
        if code_words.len() != expected_words {
            return Err(corrupt(&format!(
                "invalid RaBitQ code word length: expected {expected_words}, got {}",
                code_words.len()
            )));
        }
        let mut dot = 0.0_f64;
        let mut table_pairs = self.tables.chunks_exact(2);
        let mut rem_bytes = expected_bytes;
        for &word in code_words {
            let bytes = word.to_le_bytes();
            let take = rem_bytes.min(8);
            for &byte in &bytes[..take] {
                if let Some(pair) = table_pairs.next() {
                    dot += pair[0][usize::from(byte & 0x0f)] + pair[1][usize::from(byte >> 4)];
                }
            }
            rem_bytes -= take;
        }
        Ok(dot)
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
    /// Returns the padded rotated dimension expected by `self`.
    #[inline]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Returns heap bytes retained by the lookup table vector.
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.tables.capacity() * core::mem::size_of::<[f32; 16]>()
    }

    /// Builds `f32` nibble lookup tables from a rotated query residual `q_rot`.
    /// Returns `Ok(None)` if any entry overflows finite `f32` so callers can fall back to `f64`.
    pub fn from_rotated(q_rot: &[f64]) -> Result<Option<Self>> {
        let padded_dim = q_rot.len();
        if padded_dim == 0 || !padded_dim.is_power_of_two() || padded_dim > MAX_DIMENSION {
            return Err(Error::Invalid(format!(
                "invalid RaBitQ padded dimension {padded_dim}"
            )));
        }
        if padded_dim <= 1024 {
            let mut q_f32 = [0.0_f32; 1024];
            for (dst, &src) in q_f32[..padded_dim].iter_mut().zip(q_rot) {
                let narrowed = src as f32;
                if !narrowed.is_finite() {
                    return Ok(None);
                }
                *dst = narrowed;
            }
            Ok(Some(Self::from_f32_rotated_slice(&q_f32[..padded_dim])))
        } else {
            let mut q_f32 = Vec::with_capacity(padded_dim);
            for &src in q_rot {
                let narrowed = src as f32;
                if !narrowed.is_finite() {
                    return Ok(None);
                }
                q_f32.push(narrowed);
            }
            Ok(Some(Self::from_f32_rotated_slice(&q_f32)))
        }
    }

    /// Builds `f32` nibble lookup tables for `R(q - c) = R(q) - R(c)` using pre-rotated vectors,
    /// avoiding a repeat `O(D log D)` FWHT transform on cached cluster centers.
    pub fn from_rotated_diff(q_rot: &[f64], c_rot: &[f64]) -> Result<Option<Self>> {
        Self::from_rotated_diff_slice(q_rot, c_rot)
    }

    /// Builds `f32` nibble lookup tables for `R(q - c) = R(q) - R(c)` directly from pre-rotated
    /// `f32` vectors without `f64 -> f32` narrowing on the hot path.
    pub fn from_rotated_diff_f32(q_rot: &[f32], c_rot: &[f32]) -> Result<Option<Self>> {
        Self::from_rotated_diff_slice(q_rot, c_rot)
    }

    fn from_rotated_diff_slice<T: FloatDiff>(q_rot: &[T], c_rot: &[T]) -> Result<Option<Self>> {
        let padded_dim = validate_rotated_pair_len(q_rot.len(), c_rot.len())?;
        Ok(with_temp_f32_buf(padded_dim, |buf| {
            diff_slice_min_max_exact(q_rot, c_rot, buf)?;
            Some(Self::from_f32_rotated_slice(buf))
        }))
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

    /// Computes `<s_i, q_rot>` across 4 rows simultaneously from `u64` packed sign words.
    #[inline(always)]
    pub fn sign_dot_4_u64(&self, c0: &[u64], c1: &[u64], c2: &[u64], c3: &[u64]) -> [f32; 4] {
        let words = self.padded_dim.div_ceil(64);
        let expected_bytes = self.padded_dim.div_ceil(8);
        let (mut d0_lo, mut d0_hi) = (0.0_f32, 0.0_f32);
        let (mut d1_lo, mut d1_hi) = (0.0_f32, 0.0_f32);
        let (mut d2_lo, mut d2_hi) = (0.0_f32, 0.0_f32);
        let (mut d3_lo, mut d3_hi) = (0.0_f32, 0.0_f32);
        let full_words = expected_bytes / 8;
        let table_len = full_words * 16;
        for ((((&w0, &w1), &w2), &w3), word_tables) in c0[..full_words]
            .iter()
            .zip(&c1[..full_words])
            .zip(&c2[..full_words])
            .zip(&c3[..full_words])
            .zip(self.tables[..table_len].chunks_exact(16))
        {
            for byte_idx in 0..8 {
                let shift = byte_idx * 8;
                let lo = &word_tables[byte_idx * 2];
                let hi = &word_tables[byte_idx * 2 + 1];
                let b0 = (w0 >> shift) as usize;
                let b1 = (w1 >> shift) as usize;
                let b2 = (w2 >> shift) as usize;
                let b3 = (w3 >> shift) as usize;
                d0_lo += lo[b0 & 0x0f];
                d0_hi += hi[(b0 >> 4) & 0x0f];
                d1_lo += lo[b1 & 0x0f];
                d1_hi += hi[(b1 >> 4) & 0x0f];
                d2_lo += lo[b2 & 0x0f];
                d2_hi += hi[(b2 >> 4) & 0x0f];
                d3_lo += lo[b3 & 0x0f];
                d3_hi += hi[(b3 >> 4) & 0x0f];
            }
        }
        if full_words < words {
            let rem_bytes = expected_bytes - full_words * 8;
            let (w0, w1, w2, w3) = (
                c0[full_words],
                c1[full_words],
                c2[full_words],
                c3[full_words],
            );
            let rem_tables = &self.tables[table_len..];
            for byte_idx in 0..rem_bytes {
                let shift = byte_idx * 8;
                let lo = &rem_tables[byte_idx * 2];
                let hi = &rem_tables[byte_idx * 2 + 1];
                let b0 = (w0 >> shift) as usize;
                let b1 = (w1 >> shift) as usize;
                let b2 = (w2 >> shift) as usize;
                let b3 = (w3 >> shift) as usize;
                d0_lo += lo[b0 & 0x0f];
                d0_hi += hi[(b0 >> 4) & 0x0f];
                d1_lo += lo[b1 & 0x0f];
                d1_hi += hi[(b1 >> 4) & 0x0f];
                d2_lo += lo[b2 & 0x0f];
                d2_hi += hi[(b2 >> 4) & 0x0f];
                d3_lo += lo[b3 & 0x0f];
                d3_hi += hi[(b3 >> 4) & 0x0f];
            }
        }
        [d0_lo + d0_hi, d1_lo + d1_hi, d2_lo + d2_hi, d3_lo + d3_hi]
    }

    /// Computes `<s, q_rot>` in `f32` from packed `u64` sign words.
    #[inline(always)]
    pub fn sign_dot_u64(&self, code_words: &[u64]) -> f32 {
        let expected_bytes = self.padded_dim.div_ceil(8);
        let mut dot = 0.0_f32;
        let mut pairs = self.tables.chunks_exact(2);
        let mut rem = expected_bytes;
        for &word in code_words {
            let take = rem.min(8);
            for byte_idx in 0..take {
                let b = ((word >> (byte_idx * 8)) & 0xff) as usize;
                if let Some(pair) = pairs.next() {
                    dot += pair[0][b & 0x0f] + pair[1][b >> 4];
                }
            }
            rem -= take;
        }
        dot
    }

    /// Computes `<s_i, q_rot>` across 4 rows simultaneously, reusing each pair of `[f32; 16]`
    /// lookup tables across all 4 sign bytes while keeping 8 independent FP accumulators.
    #[inline(always)]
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

/// Safe-Rust `BITS`-bitplane `POPCNT` query representation for RaBitQ scoring.
/// Packs quantized rotated query residual coordinates into `BITS` `u64` planes
/// (`<= 384 B` for `768d` at `4` bits, `<= 576 B` at `6` bits), scoring 4 rows
/// simultaneously via `(word & plane).count_ones()`.
#[derive(Clone, Debug)]
pub struct BitPlaneTables<const BITS: usize> {
    padded_dim: usize,
    words: usize,
    c0: f64,
    two_v_min: f64,
    two_delta: f64,
    plane_popcnt: [u32; BITS],
    planes: [[u64; MAX_WORDS]; BITS],
}

impl<const BITS: usize> BitPlaneTables<BITS> {
    /// Returns a zero-initialized reusable table buffer sized for `fill_rotated_diff`.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            padded_dim: 0,
            words: 0,
            c0: 0.0,
            two_v_min: 0.0,
            two_delta: 0.0,
            plane_popcnt: [0_u32; BITS],
            planes: [[0_u64; MAX_WORDS]; BITS],
        }
    }

    /// Builds `BITS`-bit bit-plane tables from a rotated query residual `q_rot`.
    /// Returns `Ok(None)` if any entry overflows finite `f32` so callers can fall back to `f64`.
    pub fn from_rotated(q_rot: &[f64]) -> Result<Option<Self>> {
        let mut out = Self::empty();
        if out.fill_rotated(q_rot)? {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    /// Rebuilds `self` in place from `q_rot` without copying unused `MAX_WORDS` words.
    pub fn fill_rotated(&mut self, q_rot: &[f64]) -> Result<bool> {
        self.fill_rotated_with_opt_scratch(q_rot, None)
    }

    /// Rebuilds `self` in place from `q_rot` using a caller-owned `f32` scratch buffer.
    pub fn fill_rotated_with_scratch(
        &mut self,
        q_rot: &[f64],
        scratch: &mut Vec<f32>,
    ) -> Result<bool> {
        self.fill_rotated_with_opt_scratch(q_rot, Some(scratch))
    }

    fn fill_rotated_with_opt_scratch(
        &mut self,
        q_rot: &[f64],
        scratch: Option<&mut Vec<f32>>,
    ) -> Result<bool> {
        let padded_dim = Self::validate_rotated_dim(q_rot)?;
        Ok(match scratch {
            Some(scratch) => {
                if scratch.len() != padded_dim {
                    scratch.resize(padded_dim, 0.0);
                }
                self.fill_rotated_with_buf(q_rot, scratch)
            }
            None => with_temp_f32_buf(padded_dim, |buf| self.fill_rotated_with_buf(q_rot, buf)),
        })
    }

    fn validate_rotated_dim(q_rot: &[f64]) -> Result<usize> {
        let padded_dim = validate_rotated_dim_len(q_rot.len()).map_err(|_| {
            Error::Invalid(format!(
                "invalid RaBitQ bit-plane parameters: dim={}, bits={BITS}",
                q_rot.len()
            ))
        })?;
        if !(1..=8).contains(&BITS) {
            return Err(Error::Invalid(format!(
                "invalid RaBitQ bit-plane parameters: dim={padded_dim}, bits={BITS}"
            )));
        }
        Ok(padded_dim)
    }

    fn fill_rotated_with_buf(&mut self, q_rot: &[f64], buf: &mut [f32]) -> bool {
        let Some((v_min, v_max)) = narrow_slice_min_max(q_rot, buf) else {
            return false;
        };
        self.fill_f32_slice_with_range(buf, v_min, v_max)
    }

    /// Builds `BITS`-bit bit-plane tables for `R(q - c) = R(q) - R(c)` using pre-rotated vectors.
    pub fn from_rotated_diff(q_rot: &[f64], c_rot: &[f64]) -> Result<Option<Self>> {
        let mut out = Self::empty();
        if out.fill_rotated_diff(q_rot, c_rot)? {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    /// Rebuilds `self` in place for `R(q - c) = R(q) - R(c)` without returning a 2 KiB struct.
    pub fn fill_rotated_diff(&mut self, q_rot: &[f64], c_rot: &[f64]) -> Result<bool> {
        self.fill_rotated_diff_with_opt_scratch(q_rot, c_rot, None)
    }

    /// Rebuilds `self` in place for `R(q - c) = R(q) - R(c)` using a caller-owned `f32` scratch
    /// buffer.
    pub fn fill_rotated_diff_with_scratch(
        &mut self,
        q_rot: &[f64],
        c_rot: &[f64],
        scratch: &mut Vec<f32>,
    ) -> Result<bool> {
        self.fill_rotated_diff_with_opt_scratch(q_rot, c_rot, Some(scratch))
    }

    /// Builds `BITS`-bit bit-plane tables for `R(q - c) = R(q) - R(c)` using pre-rotated `f32`
    /// vectors.
    pub fn from_rotated_diff_f32(q_rot: &[f32], c_rot: &[f32]) -> Result<Option<Self>> {
        let mut out = Self::empty();
        if out.fill_rotated_diff_f32(q_rot, c_rot)? {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    /// Rebuilds `self` in place for `R(q - c) = R(q) - R(c)` from pre-rotated `f32` vectors.
    pub fn fill_rotated_diff_f32(&mut self, q_rot: &[f32], c_rot: &[f32]) -> Result<bool> {
        self.fill_rotated_diff_with_opt_scratch(q_rot, c_rot, None)
    }

    /// Rebuilds `self` in place for `R(q - c) = R(q) - R(c)` directly from pre-rotated `f32`
    /// vectors using a caller-owned `f32` scratch buffer.
    pub fn fill_rotated_diff_f32_with_scratch(
        &mut self,
        q_rot: &[f32],
        c_rot: &[f32],
        scratch: &mut Vec<f32>,
    ) -> Result<bool> {
        self.fill_rotated_diff_with_opt_scratch(q_rot, c_rot, Some(scratch))
    }

    #[inline]
    fn fill_rotated_diff_with_opt_scratch<T: FloatDiff>(
        &mut self,
        q_rot: &[T],
        c_rot: &[T],
        scratch: Option<&mut Vec<f32>>,
    ) -> Result<bool> {
        let padded_dim = Self::validate_rotated_pair_len(q_rot.len(), c_rot.len())?;
        Ok(match scratch {
            Some(scratch) => {
                if scratch.len() != padded_dim {
                    scratch.resize(padded_dim, 0.0);
                }
                self.fill_rotated_diff_slice_with_buf(q_rot, c_rot, scratch)
            }
            None => with_temp_f32_buf(padded_dim, |buf| {
                self.fill_rotated_diff_slice_with_buf(q_rot, c_rot, buf)
            }),
        })
    }

    fn validate_rotated_pair_len(q_len: usize, c_len: usize) -> Result<usize> {
        let padded_dim = validate_rotated_pair_len(q_len, c_len)?;
        if !(1..=8).contains(&BITS) {
            return Err(Error::Invalid(format!(
                "invalid RaBitQ rotated pair dimensions ({q_len}, {c_len})"
            )));
        }
        Ok(padded_dim)
    }

    #[inline]
    fn fill_rotated_diff_slice_with_buf<T: FloatDiff>(
        &mut self,
        q_rot: &[T],
        c_rot: &[T],
        buf: &mut [f32],
    ) -> bool {
        let Some((v_min, v_max)) = diff_slice_min_max_exact(q_rot, c_rot, buf) else {
            return false;
        };
        self.fill_f32_slice_with_range(buf, v_min, v_max)
    }

    fn fill_f32_slice_with_range(&mut self, values: &[f32], v_min: f32, v_max: f32) -> bool {
        if !(1..=8).contains(&BITS) {
            return false;
        }
        let padded_dim = values.len();
        if padded_dim == 0 || padded_dim > MAX_DIMENSION {
            return false;
        }
        let words = padded_dim.div_ceil(64);
        let span = f64::from(v_max) - f64::from(v_min);
        if !span.is_finite() {
            return false;
        }
        self.padded_dim = padded_dim;
        self.words = words;
        self.plane_popcnt = [0_u32; BITS];
        if span == 0.0 {
            let v_min_f64 = f64::from(v_min);
            self.c0 = -v_min_f64 * (padded_dim as f64);
            self.two_v_min = 2.0 * v_min_f64;
            self.two_delta = 0.0;
            for plane in &mut self.planes {
                plane[..words].fill(0);
            }
            return true;
        }
        let levels = (1_u32 << BITS) - 1;
        let delta = span / f64::from(levels);
        let inv_delta = (levels as f32) / (span as f32);
        let bias = (-v_min).mul_add(inv_delta, 0.5);
        if inv_delta == 0.0 || !inv_delta.is_finite() || !bias.is_finite() || delta == 0.0 {
            return false;
        }
        let max_f = levels as f32;
        let mut popcnt = [0_u32; BITS];
        let (full_chunks, tail_chunk) = values.as_chunks::<64>();
        for (word_idx, chunk) in full_chunks.iter().enumerate() {
            let q_bytes = quantize_64_to_u8(chunk, inv_delta, bias, max_f);
            let word_planes = pack_64_bit_planes::<BITS>(&q_bytes);
            for ((plane, pc), wp) in self
                .planes
                .iter_mut()
                .zip(popcnt.iter_mut())
                .zip(word_planes)
            {
                plane[word_idx] = wp;
                *pc += wp.count_ones();
            }
        }
        if !tail_chunk.is_empty() {
            let word_idx = full_chunks.len();
            let mut word_planes = [0_u64; BITS];
            for (bit_idx, &val) in tail_chunk.iter().enumerate() {
                let q = u32::from(quantize_f32_to_u8(val, inv_delta, bias, max_f));
                for (p, wp) in word_planes.iter_mut().enumerate() {
                    *wp |= u64::from((q >> p) & 1) << bit_idx;
                }
            }
            for ((plane, pc), wp) in self
                .planes
                .iter_mut()
                .zip(popcnt.iter_mut())
                .zip(word_planes)
            {
                plane[word_idx] = wp;
                *pc += wp.count_ones();
            }
        }
        self.plane_popcnt = popcnt;
        let mut weighted_plane_sum = 0.0_f64;
        for (p, &cnt) in popcnt.iter().enumerate() {
            weighted_plane_sum += ((1_u64 << p) as f64) * f64::from(cnt);
        }
        let v_min_f64 = f64::from(v_min);
        self.c0 = -v_min_f64 * (padded_dim as f64) - delta * weighted_plane_sum;
        self.two_v_min = 2.0 * v_min_f64;
        self.two_delta = 2.0 * delta;
        true
    }

    #[inline]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    #[inline(always)]
    pub(crate) fn words(&self) -> usize {
        self.words.min(MAX_WORDS)
    }

    /// Converts an integer weighted plane-popcount sum `ip` and `row_popcnt` into `<s, q_rot>`.
    #[inline(always)]
    pub fn dot_from_ip(&self, row_popcnt: u16, ip: u32) -> f64 {
        self.c0 + self.two_v_min * f64::from(row_popcnt) + self.two_delta * f64::from(ip)
    }

    /// Exact conservative upper bound on the integer contribution of bit-planes `0..lower_planes`
    /// for a row with `row_popcnt` set bits: each plane `p` can intersect at most
    /// `min(plane_popcnt[p], row_popcnt)` bits.
    #[inline(always)]
    pub fn max_low_ip_for_row(&self, lower_planes: usize, row_popcnt: u16) -> u32 {
        let r = u32::from(row_popcnt);
        let mut max_ip = 0_u32;
        let mut p = 0_usize;
        while p < lower_planes && p < BITS {
            max_ip += self.plane_popcnt[p].min(r) << p;
            p += 1;
        }
        max_ip
    }

    /// Evaluates bit-planes `start_plane..end_plane` for one row and returns their weighted `ip`.
    #[inline(always)]
    pub fn ip_range(&self, code_words: &[u64], start_plane: usize, end_plane: usize) -> u32 {
        let words = self.words.min(MAX_WORDS);
        let code_words = &code_words[..words];
        let planes = &self.planes[start_plane..end_plane];
        match planes.len() {
            0 => 0,
            2 => ip_range_fused::<2>(code_words, planes, start_plane),
            4 => ip_range_fused::<4>(code_words, planes, start_plane),
            _ => ip_range_generic(code_words, planes, start_plane),
        }
    }

    /// Evaluates bit-planes `start_plane..end_plane` across 4 rows simultaneously.
    #[inline(always)]
    pub fn ip_range_4(
        &self,
        c0: &[u64],
        c1: &[u64],
        c2: &[u64],
        c3: &[u64],
        start_plane: usize,
        end_plane: usize,
    ) -> [u32; 4] {
        let words = self.words.min(MAX_WORDS);
        let c0 = &c0[..words];
        let c1 = &c1[..words];
        let c2 = &c2[..words];
        let c3 = &c3[..words];
        let planes = &self.planes[start_plane..end_plane];
        match planes.len() {
            0 => [0; 4],
            1 => ip_range_4_fused::<1>(c0, c1, c2, c3, planes, start_plane),
            2 => ip_range_4_fused::<2>(c0, c1, c2, c3, planes, start_plane),
            3 => ip_range_4_fused::<3>(c0, c1, c2, c3, planes, start_plane),
            4 => ip_range_4_fused::<4>(c0, c1, c2, c3, planes, start_plane),
            _ => ip_range_4_generic(c0, c1, c2, c3, planes, start_plane),
        }
    }

    /// Approximates `<s, q_rot>` for one row using precomputed `row_popcnt` and `u64` words.
    #[inline(always)]
    pub fn sign_dot(&self, code_words: &[u64], row_popcnt: u16) -> f64 {
        self.dot_from_ip(row_popcnt, self.ip_range(code_words, 0, BITS))
    }

    /// Approximates `<s_i, q_rot>` across 4 rows simultaneously via `u64::count_ones()`.
    #[inline(always)]
    pub fn sign_dot_4(
        &self,
        c0: &[u64],
        c1: &[u64],
        c2: &[u64],
        c3: &[u64],
        popcnts: [u16; 4],
    ) -> [f64; 4] {
        let ips = self.ip_range_4(c0, c1, c2, c3, 0, BITS);
        [
            self.dot_from_ip(popcnts[0], ips[0]),
            self.dot_from_ip(popcnts[1], ips[1]),
            self.dot_from_ip(popcnts[2], ips[2]),
            self.dot_from_ip(popcnts[3], ips[3]),
        ]
    }

    /// Computes weighted ExRaBitQ sign dot products across 4 arbitrary (possibly non-contiguous)
    /// row slices in parallel by delegating each residual bit-plane `b in 0..EX_BITS` to
    /// `ip_range_4` with bit-weighted accumulation.
    #[inline(always)]
    pub fn exrabitq_dot_4_rows<const EX_BITS: usize>(
        &self,
        rows: [&[u64]; 4],
        wpop: [u32; 4],
    ) -> [f64; 4] {
        const {
            assert!(EX_BITS == 2 || EX_BITS == 4, "EX_BITS must be 2 or 4");
        }
        let words = self.words.min(MAX_WORDS);
        let row_words = EX_BITS * words;
        for row in &rows {
            assert!(row.len() >= row_words);
        }
        let r0 = &rows[0][..row_words];
        let r1 = &rows[1][..row_words];
        let r2 = &rows[2][..row_words];
        let r3 = &rows[3][..row_words];
        let mut ips = [0_u32; 4];
        for b in 0..EX_BITS {
            let off = b * words;
            let b_ips = self.ip_range_4(
                &r0[off..off + words],
                &r1[off..off + words],
                &r2[off..off + words],
                &r3[off..off + words],
                0,
                BITS,
            );
            let shift = EX_BITS - 1 - b;
            for (ip, b_ip) in ips.iter_mut().zip(b_ips) {
                *ip += b_ip << shift;
            }
        }
        let plane_scale = f64::from((1_u32 << EX_BITS) - 1);
        let base_c0 = self.c0 * plane_scale;
        [0, 1, 2, 3].map(|r| {
            base_c0 + self.two_v_min * f64::from(wpop[r]) + self.two_delta * f64::from(ips[r])
        })
    }

    /// Computes weighted ExRaBitQ sign dot products across 4 contiguous strided rows in
    /// `batch_codes` by slicing the 4 rows and delegating to [`Self::exrabitq_dot_4_rows`].
    #[inline(always)]
    pub fn exrabitq_dot_4<const EX_BITS: usize>(
        &self,
        batch_codes: &[u64],
        row_stride: usize,
        wpop: [u32; 4],
    ) -> [f64; 4] {
        const {
            assert!(EX_BITS == 2 || EX_BITS == 4, "EX_BITS must be 2 or 4");
        }
        let words = self.words.min(MAX_WORDS);
        let row_words = EX_BITS * words;
        assert!(row_stride >= row_words);
        let min_len = row_stride
            .checked_mul(3)
            .and_then(|v| v.checked_add(row_words))
            .expect("row_stride overflow");
        assert!(batch_codes.len() >= min_len);
        let rows: [&[u64]; 4] = [
            &batch_codes[..row_words],
            &batch_codes[row_stride..row_stride + row_words],
            &batch_codes[2 * row_stride..2 * row_stride + row_words],
            &batch_codes[3 * row_stride..3 * row_stride + row_words],
        ];
        self.exrabitq_dot_4_rows::<EX_BITS>(rows, wpop)
    }

    /// Computes fused weighted ExRaBitQ sign dot product for a single row (`< 4` tail path).
    #[inline(always)]
    pub fn exrabitq_dot_1<const EX_BITS: usize>(&self, row_codes: &[u64], wpop: u32) -> f64 {
        const {
            assert!(EX_BITS == 2 || EX_BITS == 4, "EX_BITS must be 2 or 4");
        }
        let words = self.words.min(MAX_WORDS);
        let row_words = EX_BITS * words;
        let row_codes = &row_codes[..row_words];
        let mut ip = 0_u32;
        for (p, plane) in self.planes[..BITS].iter().enumerate() {
            let plane = &plane[..words];
            let mut row_weighted_s = 0_u32;
            for b in 0..EX_BITS {
                let off = b * words;
                let code = &row_codes[off..off + words];
                let mut s = 0_u32;
                for (&w, &pw) in code.iter().zip(plane) {
                    s += (w & pw).count_ones();
                }
                row_weighted_s += s << (EX_BITS - 1 - b);
            }
            ip += row_weighted_s << p;
        }
        let plane_scale = f64::from((1_u32 << EX_BITS) - 1);
        self.c0 * plane_scale + self.two_v_min * f64::from(wpop) + self.two_delta * f64::from(ip)
    }
}

#[inline(always)]
fn accum_popcnt_u64_4(acc: &mut [u64; 4], w: &[u64; 4], pw: &[u64; 4]) {
    for lane in 0..4 {
        acc[lane] += u64::from((w[lane] & pw[lane]).count_ones());
    }
}

#[inline(always)]
fn accum_popcnt_4x4(
    acc: &mut [[u64; 4]; 4],
    w0: &[u64; 4],
    w1: &[u64; 4],
    w2: &[u64; 4],
    w3: &[u64; 4],
    pw: &[u64; 4],
) {
    accum_popcnt_u64_4(&mut acc[0], w0, pw);
    accum_popcnt_u64_4(&mut acc[1], w1, pw);
    accum_popcnt_u64_4(&mut acc[2], w2, pw);
    accum_popcnt_u64_4(&mut acc[3], w3, pw);
}

#[inline(always)]
fn hsum_u64_4(acc: [u64; 4]) -> u64 {
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

#[inline(always)]
fn accum_popcnt_u64_2(acc: &mut [u64; 2], w: &[u64; 2], pw: &[u64; 2]) {
    acc[0] += u64::from((w[0] & pw[0]).count_ones());
    acc[1] += u64::from((w[1] & pw[1]).count_ones());
}

#[inline(always)]
fn accum_popcnt_4x2(
    acc: &mut [[u64; 2]; 4],
    w0: &[u64; 2],
    w1: &[u64; 2],
    w2: &[u64; 2],
    w3: &[u64; 2],
    pw: &[u64; 2],
) {
    accum_popcnt_u64_2(&mut acc[0], w0, pw);
    accum_popcnt_u64_2(&mut acc[1], w1, pw);
    accum_popcnt_u64_2(&mut acc[2], w2, pw);
    accum_popcnt_u64_2(&mut acc[3], w3, pw);
}

#[inline(never)]
fn ip_range_fused<const P: usize>(
    code_words: &[u64],
    planes: &[[u64; MAX_WORDS]],
    start_plane: usize,
) -> u32 {
    let words = code_words.len();
    if words < 4 {
        let mut totals = [0_u64; P];
        for (idx, &w) in code_words.iter().enumerate() {
            for (total, plane) in totals.iter_mut().zip(planes) {
                *total += u64::from((w & plane[idx]).count_ones());
            }
        }
        let mut ip = 0_u32;
        for (k, &s) in totals.iter().enumerate() {
            ip += (s as u32) << (start_plane + k);
        }
        return ip;
    }

    let (cw_chunks, cw_rem) = code_words.as_chunks::<4>();
    let n_chunks = cw_chunks.len();
    let rem_len = cw_rem.len();
    let p_slices: [&[u64]; P] = core::array::from_fn(|k| &planes[k][..words]);
    let p_chunks: [&[[u64; 4]]; P] =
        core::array::from_fn(|k| &p_slices[k].as_chunks::<4>().0[..n_chunks]);

    let mut acc = [[0_u64; 4]; P];
    for (idx, w) in cw_chunks.iter().enumerate() {
        for (plane_acc, plane_chunks) in acc.iter_mut().zip(&p_chunks) {
            accum_popcnt_u64_4(plane_acc, w, &plane_chunks[idx]);
        }
    }

    let mut totals: [u64; P] = core::array::from_fn(|k| hsum_u64_4(acc[k]));
    if rem_len != 0 {
        let base = n_chunks * 4;
        let p_rem: [&[u64]; P] = core::array::from_fn(|k| &p_slices[k][base..]);
        for (idx, &w) in cw_rem.iter().enumerate() {
            for (total, plane_rem) in totals.iter_mut().zip(&p_rem) {
                *total += u64::from((w & plane_rem[idx]).count_ones());
            }
        }
    }

    let mut ip = 0_u32;
    for (k, &s) in totals.iter().enumerate() {
        ip += (s as u32) << (start_plane + k);
    }
    ip
}

#[inline(always)]
fn ip_range_generic(code_words: &[u64], planes: &[[u64; MAX_WORDS]], start_plane: usize) -> u32 {
    let words = code_words.len();
    let (cw_chunks, cw_rem) = code_words.as_chunks::<4>();
    let mut ip = 0_u32;
    for (p, plane) in planes.iter().enumerate() {
        let plane = &plane[..words];
        let (p_chunks, p_rem) = plane.as_chunks::<4>();
        let mut acc = [0_u64; 4];
        for (w, pw) in cw_chunks.iter().zip(p_chunks) {
            accum_popcnt_u64_4(&mut acc, w, pw);
        }
        let mut s = hsum_u64_4(acc);
        for (&w, &pw) in cw_rem.iter().zip(p_rem) {
            s += u64::from((w & pw).count_ones());
        }
        ip += (s as u32) << (start_plane + p);
    }
    ip
}

#[inline(always)]
fn ip_range_4_fused_chunk2<const P: usize>(
    c0: &[u64],
    c1: &[u64],
    c2: &[u64],
    c3: &[u64],
    planes: &[[u64; MAX_WORDS]],
    start_plane: usize,
) -> [u32; 4] {
    let words = c0.len();
    let (c0_chunks, c0_rem) = c0.as_chunks::<2>();
    let (c1_chunks, c1_rem) = c1.as_chunks::<2>();
    let (c2_chunks, c2_rem) = c2.as_chunks::<2>();
    let (c3_chunks, c3_rem) = c3.as_chunks::<2>();
    let n_chunks = c0_chunks.len();
    let rem_len = c0_rem.len();

    let p_slices: [&[u64]; P] = core::array::from_fn(|k| &planes[k][..words]);
    let p_chunks: [&[[u64; 2]]; P] =
        core::array::from_fn(|k| &p_slices[k].as_chunks::<2>().0[..n_chunks]);

    let mut acc = [[[0_u64; 2]; 4]; P];
    for (idx, (((w0, w1), w2), w3)) in c0_chunks
        .iter()
        .zip(c1_chunks)
        .zip(c2_chunks)
        .zip(c3_chunks)
        .enumerate()
    {
        for (plane_acc, plane_chunks) in acc.iter_mut().zip(&p_chunks) {
            accum_popcnt_4x2(plane_acc, w0, w1, w2, w3, &plane_chunks[idx]);
        }
    }

    let mut totals = [[0_u64; 4]; P];
    for (plane_totals, plane_acc) in totals.iter_mut().zip(&acc) {
        for (total, row_acc) in plane_totals.iter_mut().zip(plane_acc) {
            *total = row_acc[0] + row_acc[1];
        }
    }

    if rem_len != 0 {
        let base = n_chunks * 2;
        let p_rem: [&[u64]; P] = core::array::from_fn(|k| &p_slices[k][base..]);
        for (idx, (((&w0, &w1), &w2), &w3)) in c0_rem
            .iter()
            .zip(c1_rem)
            .zip(c2_rem)
            .zip(c3_rem)
            .enumerate()
        {
            for (plane_totals, plane_rem) in totals.iter_mut().zip(&p_rem) {
                let pw = plane_rem[idx];
                plane_totals[0] += u64::from((w0 & pw).count_ones());
                plane_totals[1] += u64::from((w1 & pw).count_ones());
                plane_totals[2] += u64::from((w2 & pw).count_ones());
                plane_totals[3] += u64::from((w3 & pw).count_ones());
            }
        }
    }

    let mut ips = [0_u32; 4];
    for (k, plane_totals) in totals.iter().enumerate() {
        let shift = start_plane + k;
        for (ip, &total) in ips.iter_mut().zip(plane_totals) {
            *ip += (total as u32) << shift;
        }
    }
    ips
}

#[inline(never)]
fn ip_range_4_fused<const P: usize>(
    c0: &[u64],
    c1: &[u64],
    c2: &[u64],
    c3: &[u64],
    planes: &[[u64; MAX_WORDS]],
    start_plane: usize,
) -> [u32; 4] {
    let words = c0.len();
    if words < 4 {
        let mut totals = [[0_u64; 4]; P];
        for (idx, (((&w0, &w1), &w2), &w3)) in c0.iter().zip(c1).zip(c2).zip(c3).enumerate() {
            for (plane_totals, plane) in totals.iter_mut().zip(planes) {
                let pw = plane[idx];
                plane_totals[0] += u64::from((w0 & pw).count_ones());
                plane_totals[1] += u64::from((w1 & pw).count_ones());
                plane_totals[2] += u64::from((w2 & pw).count_ones());
                plane_totals[3] += u64::from((w3 & pw).count_ones());
            }
        }
        let mut ips = [0_u32; 4];
        for (k, plane_totals) in totals.iter().enumerate() {
            let shift = start_plane + k;
            for (ip, &total) in ips.iter_mut().zip(plane_totals) {
                *ip += (total as u32) << shift;
            }
        }
        return ips;
    }

    if !cfg!(target_arch = "x86_64") {
        // ARM64 NEON has 32 128-bit V registers; `[[[u64; 8]; 4]; 4]` requires 64 registers and
        // spills. Using 2-word (`[u64; 2]` = 1 NEON V reg) chunks keeps `[[[u64; 2]; 4]; P]`
        // within 16 V registers for `P=4` while keeping all `P` planes fused per row load.
        return ip_range_4_fused_chunk2::<P>(c0, c1, c2, c3, planes, start_plane);
    }

    // Use 4-word (`[u64; 4]` = 1 AVX-256 YMM reg) chunks so `[[[u64; 4]; 4]; 4]` fits in
    // 16 YMM registers without spilling and divides 768d (12 words) with zero remainder.
    let (c0_chunks, c0_rem) = c0.as_chunks::<4>();
    let (c1_chunks, c1_rem) = c1.as_chunks::<4>();
    let (c2_chunks, c2_rem) = c2.as_chunks::<4>();
    let (c3_chunks, c3_rem) = c3.as_chunks::<4>();
    let n_chunks = c0_chunks.len();
    let rem_len = c0_rem.len();

    let p_slices: [&[u64]; P] = core::array::from_fn(|k| &planes[k][..words]);
    let p_chunks: [&[[u64; 4]]; P] =
        core::array::from_fn(|k| &p_slices[k].as_chunks::<4>().0[..n_chunks]);

    let mut acc = [[[0_u64; 4]; 4]; P];
    for (idx, (((w0, w1), w2), w3)) in c0_chunks
        .iter()
        .zip(c1_chunks)
        .zip(c2_chunks)
        .zip(c3_chunks)
        .enumerate()
    {
        for (plane_acc, plane_chunks) in acc.iter_mut().zip(&p_chunks) {
            accum_popcnt_4x4(plane_acc, w0, w1, w2, w3, &plane_chunks[idx]);
        }
    }

    let mut totals = [[0_u64; 4]; P];
    for (plane_totals, plane_acc) in totals.iter_mut().zip(&acc) {
        for (total, row_acc) in plane_totals.iter_mut().zip(plane_acc) {
            *total = hsum_u64_4(*row_acc);
        }
    }

    if rem_len != 0 {
        let base = n_chunks * 4;
        let p_rem: [&[u64]; P] = core::array::from_fn(|k| &p_slices[k][base..]);
        for (idx, (((&w0, &w1), &w2), &w3)) in c0_rem
            .iter()
            .zip(c1_rem)
            .zip(c2_rem)
            .zip(c3_rem)
            .enumerate()
        {
            for (plane_totals, plane_rem) in totals.iter_mut().zip(&p_rem) {
                let pw = plane_rem[idx];
                plane_totals[0] += u64::from((w0 & pw).count_ones());
                plane_totals[1] += u64::from((w1 & pw).count_ones());
                plane_totals[2] += u64::from((w2 & pw).count_ones());
                plane_totals[3] += u64::from((w3 & pw).count_ones());
            }
        }
    }

    let mut ips = [0_u32; 4];
    for (k, plane_totals) in totals.iter().enumerate() {
        let shift = start_plane + k;
        for (ip, &total) in ips.iter_mut().zip(plane_totals) {
            *ip += (total as u32) << shift;
        }
    }
    ips
}

#[inline(always)]
fn ip_range_4_generic(
    c0: &[u64],
    c1: &[u64],
    c2: &[u64],
    c3: &[u64],
    planes: &[[u64; MAX_WORDS]],
    start_plane: usize,
) -> [u32; 4] {
    let mut ips = [0_u32; 4];
    let mut offset = 0_usize;
    let mut rem = planes;
    while rem.len() >= 4 {
        let (chunk, rest) = rem.split_at(4);
        let sub = ip_range_4_fused::<4>(c0, c1, c2, c3, chunk, start_plane + offset);
        for (ip, s) in ips.iter_mut().zip(sub) {
            *ip += s;
        }
        offset += 4;
        rem = rest;
    }
    let tail = match rem.len() {
        0 => [0; 4],
        1 => ip_range_4_fused::<1>(c0, c1, c2, c3, rem, start_plane + offset),
        2 => ip_range_4_fused::<2>(c0, c1, c2, c3, rem, start_plane + offset),
        3 => ip_range_4_fused::<3>(c0, c1, c2, c3, rem, start_plane + offset),
        _ => unreachable!(),
    };
    for (ip, s) in ips.iter_mut().zip(tail) {
        *ip += s;
    }
    ips
}

#[inline(always)]
fn quantize_f32_to_u8(val: f32, inv_delta: f32, bias: f32, max_f: f32) -> u8 {
    // 2^23 aligns integers in [0, 2^22] into the low mantissa bits of an IEEE-754 `f32`,
    // keeping `f32 -> u8` inside SIMD registers without scalar `vcvttss2si` stalls.
    const MAGIC: f32 = 8_388_608.0_f32;
    let z = val.mul_add(inv_delta, bias);
    let z = if z > 0.0 { z } else { 0.0 };
    let z = if z < max_f { z } else { max_f };
    let rounded = z + MAGIC;
    let q_exact = (rounded.to_bits() & 0xff) - u32::from((rounded - MAGIC) > z);
    q_exact as u8
}

#[inline(always)]
fn quantize_64_to_u8(chunk: &[f32; 64], inv_delta: f32, bias: f32, max_f: f32) -> [u8; 64] {
    let mut q_bytes = [0_u8; 64];
    for (dst, &val) in q_bytes.iter_mut().zip(chunk) {
        *dst = quantize_f32_to_u8(val, inv_delta, bias, max_f);
    }
    q_bytes
}

#[inline(always)]
fn pack_64_bit_planes<const BITS: usize>(q_bytes: &[u8; 64]) -> [u64; BITS] {
    let (q8, _) = q_bytes.as_chunks::<8>();
    let mut t: [u64; 8] = core::array::from_fn(|i| u64::from_le_bytes(q8[i]));
    for x in &mut t {
        let d1 = (*x ^ (*x >> 7)) & 0x00AA_00AA_00AA_00AA;
        *x = *x ^ d1 ^ (d1 << 7);
        let d2 = (*x ^ (*x >> 14)) & 0x0000_CCCC_0000_CCCC;
        *x = *x ^ d2 ^ (d2 << 14);
        let d3 = (*x ^ (*x >> 28)) & 0x0000_0000_F0F0_F0F0;
        *x = *x ^ d3 ^ (d3 << 28);
    }
    let mut out = [0_u64; BITS];
    if BITS <= 4 {
        const M8: u32 = 0x00FF_00FF;
        let (t0, t1, t2, t3) = (t[0] as u32, t[1] as u32, t[2] as u32, t[3] as u32);
        let (t4, t5, t6, t7) = (t[4] as u32, t[5] as u32, t[6] as u32, t[7] as u32);
        let b0 = (t0 & M8) | ((t1 & M8) << 8);
        let b1 = ((t0 >> 8) & M8) | (t1 & !M8);
        let b2 = (t2 & M8) | ((t3 & M8) << 8);
        let b3 = ((t2 >> 8) & M8) | (t3 & !M8);
        let b4 = (t4 & M8) | ((t5 & M8) << 8);
        let b5 = ((t4 >> 8) & M8) | (t5 & !M8);
        let b6 = (t6 & M8) | ((t7 & M8) << 8);
        let b7 = ((t6 >> 8) & M8) | (t7 & !M8);
        let c0 = (b0 & 0xFFFF) | (b2 << 16);
        let c4 = (b4 & 0xFFFF) | (b6 << 16);
        out[0] = u64::from(c0) | (u64::from(c4) << 32);
        if BITS > 1 {
            let c1 = (b1 & 0xFFFF) | (b3 << 16);
            let c5 = (b5 & 0xFFFF) | (b7 << 16);
            out[1] = u64::from(c1) | (u64::from(c5) << 32);
        }
        if BITS > 2 {
            let c2 = (b0 >> 16) | (b2 & 0xFFFF_0000);
            let c6 = (b4 >> 16) | (b6 & 0xFFFF_0000);
            out[2] = u64::from(c2) | (u64::from(c6) << 32);
        }
        if BITS > 3 {
            let c3 = (b1 >> 16) | (b3 & 0xFFFF_0000);
            let c7 = (b5 >> 16) | (b7 & 0xFFFF_0000);
            out[3] = u64::from(c3) | (u64::from(c7) << 32);
        }
    } else {
        const M8: u64 = 0x00FF_00FF_00FF_00FF;
        const M16: u64 = 0x0000_FFFF_0000_FFFF;
        const M32: u64 = 0x0000_0000_FFFF_FFFF;
        let b0 = (t[0] & M8) | ((t[1] & M8) << 8);
        let b1 = ((t[0] >> 8) & M8) | (t[1] & !M8);
        let b2 = (t[2] & M8) | ((t[3] & M8) << 8);
        let b3 = ((t[2] >> 8) & M8) | (t[3] & !M8);
        let b4 = (t[4] & M8) | ((t[5] & M8) << 8);
        let b5 = ((t[4] >> 8) & M8) | (t[5] & !M8);
        let b6 = (t[6] & M8) | ((t[7] & M8) << 8);
        let b7 = ((t[6] >> 8) & M8) | (t[7] & !M8);
        let c0 = (b0 & M16) | ((b2 & M16) << 16);
        let c1 = (b1 & M16) | ((b3 & M16) << 16);
        let c2 = ((b0 >> 16) & M16) | (b2 & !M16);
        let c3 = ((b1 >> 16) & M16) | (b3 & !M16);
        let c4 = (b4 & M16) | ((b6 & M16) << 16);
        let c5 = (b5 & M16) | ((b7 & M16) << 16);
        let c6 = ((b4 >> 16) & M16) | (b6 & !M16);
        let c7 = ((b5 >> 16) & M16) | (b7 & !M16);
        out[0] = (c0 & M32) | ((c4 & M32) << 32);
        out[1] = (c1 & M32) | ((c5 & M32) << 32);
        out[2] = (c2 & M32) | ((c6 & M32) << 32);
        out[3] = (c3 & M32) | ((c7 & M32) << 32);
        out[4] = (c0 >> 32) | (c4 & !M32);
        if BITS > 5 {
            out[5] = (c1 >> 32) | (c5 & !M32);
        }
        if BITS > 6 {
            out[6] = (c2 >> 32) | (c6 & !M32);
        }
        if BITS > 7 {
            out[7] = (c3 >> 32) | (c7 & !M32);
        }
    }
    out
}

/// Maps `f32` bits onto order-preserving signed `i32` so LLVM auto-vectorizes min/max
/// reductions with integer `smin`/`smax` (`vpminsd`/`vpmaxsd` on AVX2) without `vcmpunordps`
/// or scalar XMM lane extractions; non-finite bits (`+Inf`, `-Inf`, `NaN`) are detected
/// separately via `non_finite_mask` and fail closed to `None`.
#[inline(always)]
fn f32_to_ordered_i32(val: f32) -> (u32, i32) {
    let bits = val.to_bits();
    let nf = (bits & 0x7fff_ffff).wrapping_add(0x0080_0000);
    let sbits = bits as i32;
    let ord = sbits ^ (((sbits >> 31) as u32 >> 1) as i32);
    (nf, ord)
}

#[inline(always)]
fn ordered_i32_to_f32(ord: i32) -> f32 {
    let bits = ord ^ (((ord >> 31) as u32 >> 1) as i32);
    f32::from_bits(bits as u32)
}

trait FloatDiff: Copy {
    fn diff_to_f32(self, other: Self) -> f32;
}

impl FloatDiff for f32 {
    #[inline(always)]
    fn diff_to_f32(self, other: Self) -> f32 {
        self - other
    }
}

impl FloatDiff for f64 {
    #[inline(always)]
    fn diff_to_f32(self, other: Self) -> f32 {
        (self - other) as f32
    }
}

trait FloatDiffF64: Copy {
    fn diff_f64(self, other: Self) -> f64;
}

impl FloatDiffF64 for f32 {
    #[inline(always)]
    fn diff_f64(self, other: Self) -> f64 {
        f64::from(self) - f64::from(other)
    }
}

impl FloatDiffF64 for f64 {
    #[inline(always)]
    fn diff_f64(self, other: Self) -> f64 {
        self - other
    }
}

#[inline]
fn with_temp_f32_buf<R>(padded_dim: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    if padded_dim <= 1024 {
        let mut buf = [0.0_f32; 1024];
        f(&mut buf[..padded_dim])
    } else {
        let mut buf = vec![0.0_f32; padded_dim];
        f(&mut buf)
    }
}

#[inline]
fn validate_rotated_dim_len(padded_dim: usize) -> Result<usize> {
    if padded_dim == 0 || !padded_dim.is_power_of_two() || padded_dim > MAX_DIMENSION {
        return Err(Error::Invalid(format!(
            "invalid RaBitQ padded dimension {padded_dim}"
        )));
    }
    Ok(padded_dim)
}

#[inline]
fn narrow_slice_min_max(src: &[f64], dst: &mut [f32]) -> Option<(f32, f32)> {
    let n = dst.len().min(src.len());
    if n == 0 {
        return Some((f32::INFINITY, f32::NEG_INFINITY));
    }
    let mut o_min = i32::MAX;
    let mut o_max = i32::MIN;
    let mut non_finite_mask = 0_u32;
    for (out, &sv) in dst[..n].iter_mut().zip(&src[..n]) {
        let narrowed = sv as f32;
        *out = narrowed;
        let (nf, ord) = f32_to_ordered_i32(narrowed);
        non_finite_mask |= nf;
        o_min = o_min.min(ord);
        o_max = o_max.max(ord);
    }
    if (non_finite_mask & 0x8000_0000) != 0 {
        return None;
    }
    Some((ordered_i32_to_f32(o_min), ordered_i32_to_f32(o_max)))
}

#[inline]
fn validate_rotated_pair_len(q_len: usize, c_len: usize) -> Result<usize> {
    if q_len == 0 || c_len != q_len || !q_len.is_power_of_two() || q_len > MAX_DIMENSION {
        return Err(Error::Invalid(format!(
            "invalid RaBitQ rotated pair dimensions ({q_len}, {c_len})"
        )));
    }
    Ok(q_len)
}

#[inline]
fn diff_slice_min_max_exact<T: FloatDiff>(
    q_rot: &[T],
    c_rot: &[T],
    dst: &mut [f32],
) -> Option<(f32, f32)> {
    let n = dst.len().min(q_rot.len()).min(c_rot.len());
    if n == 0 {
        return None;
    }
    let dst = &mut dst[..n];
    let q_rot = &q_rot[..n];
    let c_rot = &c_rot[..n];

    let mut min_lanes = [f32::INFINITY; 16];
    let mut max_lanes = [f32::NEG_INFINITY; 16];
    let mut non_finite_lanes = [0_u32; 16];

    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<16>();
    let (q_chunks, q_rem) = q_rot.as_chunks::<16>();
    let (c_chunks, c_rem) = c_rot.as_chunks::<16>();

    for ((dst_chunk, q_chunk), c_chunk) in dst_chunks.iter_mut().zip(q_chunks).zip(c_chunks) {
        for i in 0..16 {
            let diff = q_chunk[i].diff_to_f32(c_chunk[i]);
            dst_chunk[i] = diff;
            non_finite_lanes[i] |= (diff.to_bits() & 0x7fff_ffff).wrapping_add(0x0080_0000);
            min_lanes[i] = if diff < min_lanes[i] {
                diff
            } else {
                min_lanes[i]
            };
            max_lanes[i] = if diff > max_lanes[i] {
                diff
            } else {
                max_lanes[i]
            };
        }
    }

    let mut non_finite_mask = 0_u32;
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    for i in 0..16 {
        non_finite_mask |= non_finite_lanes[i];
        v_min = v_min.min(min_lanes[i]);
        v_max = v_max.max(max_lanes[i]);
    }

    for ((out, &q), &c) in dst_rem.iter_mut().zip(q_rem).zip(c_rem) {
        let diff = q.diff_to_f32(c);
        *out = diff;
        non_finite_mask |= (diff.to_bits() & 0x7fff_ffff).wrapping_add(0x0080_0000);
        v_min = v_min.min(diff);
        v_max = v_max.max(diff);
    }

    if (non_finite_mask & 0x8000_0000) != 0 {
        return None;
    }
    Some((v_min, v_max))
}

#[cfg(test)]
#[inline]
fn diff_slice_min_max<T: FloatDiff>(
    q_rot: &[T],
    c_rot: &[T],
    dst: &mut [f32],
) -> Option<(f32, f32)> {
    if q_rot.len() == c_rot.len() && dst.len() == q_rot.len() {
        return diff_slice_min_max_exact(q_rot, c_rot, dst);
    }
    let n = dst.len().min(q_rot.len()).min(c_rot.len());
    diff_slice_min_max_exact(&q_rot[..n], &c_rot[..n], &mut dst[..n])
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

fn sign_nibble_table_slice(slice: &[f64]) -> [f64; 16] {
    let mut table = [0.0_f64; 16];
    let lanes = slice.len().min(4);
    if lanes == 0 {
        return table;
    }
    let slice = &slice[..lanes];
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

fn sign_nibble_table(values: &[f64], base: usize, limit: usize) -> [f64; 16] {
    let lanes = limit.saturating_sub(base).min(4);
    if lanes == 0 {
        return [0.0_f64; 16];
    }
    sign_nibble_table_slice(&values[base..base + lanes])
}

fn sign_nibble_table_diff<T: FloatDiffF64>(
    q_rot: &[T],
    c_rot: &[T],
    base: usize,
    limit: usize,
) -> [f64; 16] {
    let lanes = limit.saturating_sub(base).min(4);
    if lanes == 0 {
        return [0.0_f64; 16];
    }
    let mut vals = [0.0_f64; 4];
    for ((dst, &q), &c) in vals[..lanes]
        .iter_mut()
        .zip(&q_rot[base..base + lanes])
        .zip(&c_rot[base..base + lanes])
    {
        *dst = q.diff_f64(c);
    }
    sign_nibble_table_slice(&vals[..lanes])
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

    #[test]
    fn bit_plane_tables_match_f64_sign_dot_across_dimensions() {
        for dim in [1_usize, 3, 7, 128, 768, 1536, MAX_DIMENSION] {
            let q: Vec<f64> = (0..dim)
                .map(|i| (((i * 29 + 7) % 19) as f64 - 9.0) * 0.17)
                .collect();
            let c: Vec<f64> = (0..dim)
                .map(|i| (((i * 13 + 5) % 17) as f64 - 8.0) * 0.11)
                .collect();
            let q_rot = rotate(dim, &q).unwrap();
            let c_rot = rotate(dim, &c).unwrap();
            let diff: Vec<f64> = q_rot.iter().zip(&c_rot).map(|(a, b)| a - b).collect();
            let t64 = NibbleTables::from_rotated(&diff).unwrap();
            let bp4 = BitPlaneTables::<4>::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let bp6 = BitPlaneTables::<6>::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let words = diff.len().div_ceil(64);
            let mut word_rows = Vec::new();
            let mut popcnts = [0_u16; 4];
            for (row, popcnt_slot) in popcnts.iter_mut().enumerate() {
                let x: Vec<f64> = (0..dim)
                    .map(|i| (((i * (row + 11) + row * 7) % 23) as f64 - 11.0) * 0.19)
                    .collect();
                let code = quantize_residual(dim, &x).unwrap().code_bytes;
                let mut row_words = vec![0_u64; words];
                let mut pcnt = 0_u32;
                for (w_idx, chunk) in code.chunks(8).enumerate() {
                    let mut buf = [0_u8; 8];
                    buf[..chunk.len()].copy_from_slice(chunk);
                    let w = u64::from_le_bytes(buf);
                    pcnt += w.count_ones();
                    row_words[w_idx] = w;
                }
                *popcnt_slot = pcnt as u16;
                word_rows.push(row_words);
            }
            let d4 = bp4.sign_dot_4(
                &word_rows[0],
                &word_rows[1],
                &word_rows[2],
                &word_rows[3],
                popcnts,
            );
            let d6 = bp6.sign_dot_4(
                &word_rows[0],
                &word_rows[1],
                &word_rows[2],
                &word_rows[3],
                popcnts,
            );
            for row in 0..4 {
                let exact = t64.sign_dot_u64(&word_rows[row]).unwrap();
                let s4 = bp4.sign_dot(&word_rows[row], popcnts[row]);
                let s6 = bp6.sign_dot(&word_rows[row], popcnts[row]);
                assert!((s4 - d4[row]).abs() <= 1e-10);
                assert!((s6 - d6[row]).abs() <= 1e-10);
                let l1: f64 = diff.iter().map(|v| v.abs()).sum();
                let max_err_4 = l1 * 0.05 + 1.0;
                let max_err_6 = l1 * 0.015 + 1.0;
                assert!(
                    (exact - d4[row]).abs() <= max_err_4,
                    "dim={dim} row={row}: exact={exact} d4={}",
                    d4[row]
                );
                assert!(
                    (exact - d6[row]).abs() <= max_err_6,
                    "dim={dim} row={row}: exact={exact} d6={}",
                    d6[row]
                );
            }

            let const_q = vec![0.25_f64; diff.len()];
            let const_bp4 = BitPlaneTables::<4>::from_rotated(&const_q)
                .unwrap()
                .unwrap();
            let const_t64 = NibbleTables::from_rotated(&const_q).unwrap();
            let const_d4 = const_bp4.sign_dot_4(
                &word_rows[0],
                &word_rows[1],
                &word_rows[2],
                &word_rows[3],
                popcnts,
            );
            for row in 0..4 {
                let exact = const_t64.sign_dot_u64(&word_rows[row]).unwrap();
                assert!((exact - const_d4[row]).abs() <= 1e-10);
            }
        }
    }

    #[test]
    fn bit_plane_5_two_stage_ip_range_and_upper_bound_are_conservative_and_exact() {
        for dim in [512_usize, 768, 1024, 1536, MAX_DIMENSION] {
            let q: Vec<f64> = (0..dim)
                .map(|i| (((i * 31 + 11) % 23) as f64 - 11.0) * 0.13)
                .collect();
            let c: Vec<f64> = (0..dim)
                .map(|i| (((i * 17 + 3) % 19) as f64 - 9.0) * 0.09)
                .collect();
            let q_rot = rotate(dim, &q).unwrap();
            let c_rot = rotate(dim, &c).unwrap();
            let bp5 = BitPlaneTables::<5>::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let words = q_rot.len().div_ceil(64);

            let mut rows = Vec::new();
            let mut popcnts = [0_u16; 4];
            for (r, p_slot) in popcnts.iter_mut().enumerate() {
                let x: Vec<f64> = (0..dim)
                    .map(|i| (((i * (r + 7) + r * 13) % 29) as f64 - 14.0) * 0.17)
                    .collect();
                let code = quantize_residual(dim, &x).unwrap().code_bytes;
                let mut rw = vec![0_u64; words];
                let mut cnt = 0_u32;
                for (wi, chunk) in code.chunks(8).enumerate() {
                    let mut buf = [0_u8; 8];
                    buf[..chunk.len()].copy_from_slice(chunk);
                    let w = u64::from_le_bytes(buf);
                    cnt += w.count_ones();
                    rw[wi] = w;
                }
                *p_slot = cnt as u16;
                rows.push(rw);
            }

            let top_4 = bp5.ip_range_4(&rows[0], &rows[1], &rows[2], &rows[3], 3, 5);
            let low_4 = bp5.ip_range_4(&rows[0], &rows[1], &rows[2], &rows[3], 0, 3);
            let full_4 = bp5.sign_dot_4(&rows[0], &rows[1], &rows[2], &rows[3], popcnts);

            for r in 0..4 {
                let top_1 = bp5.ip_range(&rows[r], 3, 5);
                let low_1 = bp5.ip_range(&rows[r], 0, 3);
                assert_eq!(top_1, top_4[r]);
                assert_eq!(low_1, low_4[r]);

                let stitched = bp5.dot_from_ip(popcnts[r], top_1 + low_1);
                let single = bp5.sign_dot(&rows[r], popcnts[r]);
                assert_eq!(stitched.to_bits(), single.to_bits());
                assert_eq!(stitched.to_bits(), full_4[r].to_bits());

                let ub_ip = top_1 + bp5.max_low_ip_for_row(3, popcnts[r]);
                let dot_ub = bp5.dot_from_ip(popcnts[r], ub_ip);
                assert!(
                    dot_ub >= single,
                    "dim={dim} row={r}: dot_ub={dot_ub} < single={single}"
                );
            }

            // Constant rotated vector (two_delta == 0.0) must still yield exact zero-slack bounds.
            let const_q = vec![0.25_f64; q_rot.len()];
            let const_bp5 = BitPlaneTables::<5>::from_rotated(&const_q)
                .unwrap()
                .unwrap();
            assert_eq!(const_bp5.max_low_ip_for_row(3, popcnts[0]), 0);
            assert_eq!(
                const_bp5
                    .dot_from_ip(popcnts[0], const_bp5.ip_range(&rows[0], 3, 5))
                    .to_bits(),
                const_bp5.sign_dot(&rows[0], popcnts[0]).to_bits()
            );
        }
    }

    fn scalar_ip_range_ref<const BITS: usize>(
        planes: &[[u64; MAX_WORDS]; BITS],
        words: usize,
        code_words: &[u64],
        start_plane: usize,
        end_plane: usize,
    ) -> u32 {
        let mut ip = 0_u32;
        for (p, plane) in planes[start_plane..end_plane].iter().enumerate() {
            let mut s = 0_u32;
            for (&w, &pw) in code_words[..words].iter().zip(&plane[..words]) {
                for bit in 0..64 {
                    s += (((w & pw) >> bit) & 1) as u32;
                }
            }
            ip += s << (start_plane + p);
        }
        ip
    }

    fn check_ip_range_table_for_bits<const BITS: usize>(word_counts: &[usize]) {
        for &words in word_counts {
            assert!(
                words <= MAX_WORDS,
                "words={words} exceeds MAX_WORDS={MAX_WORDS}"
            );
            let dim = words * 64;
            let values: Vec<f32> = (0..dim)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.125)
                .collect();
            let v_min = values.iter().copied().fold(f32::INFINITY, f32::min);
            let v_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);

            let mut bp = BitPlaneTables::<BITS>::empty();
            assert!(
                bp.fill_f32_slice_with_range(&values, v_min, v_max),
                "BITS={BITS} words={words}: fill_f32_slice_with_range failed"
            );
            assert_eq!(bp.words(), words);

            // Include +2 extra trailing words to verify slices longer than `words` are accepted
            // without reading past `words`.
            let rows: [Vec<u64>; 4] = core::array::from_fn(|row| {
                (0..words + 2)
                    .map(|w_idx| {
                        0x9E37_79B9_7F4A_7C15_u64
                            .wrapping_mul((row * 193 + w_idx * 41 + BITS * 7 + 1) as u64)
                            ^ (w_idx as u64).rotate_left(((row * 13 + w_idx) % 64) as u32)
                    })
                    .collect()
            });

            for start_plane in 0..=BITS {
                for end_plane in start_plane..=BITS {
                    let expected = [
                        scalar_ip_range_ref(&bp.planes, words, &rows[0], start_plane, end_plane),
                        scalar_ip_range_ref(&bp.planes, words, &rows[1], start_plane, end_plane),
                        scalar_ip_range_ref(&bp.planes, words, &rows[2], start_plane, end_plane),
                        scalar_ip_range_ref(&bp.planes, words, &rows[3], start_plane, end_plane),
                    ];
                    let got_4 = bp.ip_range_4(
                        &rows[0],
                        &rows[1],
                        &rows[2],
                        &rows[3],
                        start_plane,
                        end_plane,
                    );
                    assert_eq!(
                        got_4, expected,
                        "ip_range_4 mismatch BITS={BITS} words={words} range={start_plane}..{end_plane}"
                    );
                    for (r, &exp) in expected.iter().enumerate() {
                        let got_1 = bp.ip_range(&rows[r], start_plane, end_plane);
                        assert_eq!(
                            got_1, exp,
                            "ip_range mismatch BITS={BITS} words={words} row={r} range={start_plane}..{end_plane}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ip_range_and_ip_range_4_match_scalar_reference_table() {
        const WORD_COUNTS: &[usize] = &[1, 2, 4, 7, 8, 9, 12, 16, 24, 32, 64];
        check_ip_range_table_for_bits::<2>(WORD_COUNTS);
        check_ip_range_table_for_bits::<4>(WORD_COUNTS);
        check_ip_range_table_for_bits::<8>(WORD_COUNTS);

        // Empty table (`words == 0`) must evaluate any valid subrange to zero.
        let empty = BitPlaneTables::<4>::empty();
        assert_eq!(empty.ip_range(&[], 0, 4), 0);
        assert_eq!(empty.ip_range_4(&[], &[], &[], &[], 0, 4), [0; 4]);
    }

    #[test]
    #[should_panic]
    fn ip_range_panics_on_out_of_range_planes() {
        let bp = BitPlaneTables::<4>::empty();
        let _ = bp.ip_range(&[], 2, 5);
    }

    #[test]
    #[should_panic]
    fn ip_range_4_panics_on_inverted_planes() {
        let bp = BitPlaneTables::<4>::empty();
        let _ = bp.ip_range_4(&[], &[], &[], &[], 3, 1);
    }

    #[test]
    #[should_panic]
    fn ip_range_4_panics_on_short_code_slice() {
        let mut bp = BitPlaneTables::<4>::empty();
        let values = vec![1.0_f32; 128];
        assert!(bp.fill_f32_slice_with_range(&values, 0.0, 2.0));
        let full = [0_u64; 2];
        let short = [0_u64; 1];
        let _ = bp.ip_range_4(&full, &full, &short, &full, 0, 0);
    }

    struct ScalarRef {
        padded_dim: usize,
        words: usize,
        c0: f64,
        two_v_min: f64,
        two_delta: f64,
        popcnt: [u32; 4],
        planes: Vec<[u64; 4]>,
    }

    fn scalar_reference_diff(q_rot: &[f64], c_rot: &[f64]) -> Option<ScalarRef> {
        let padded_dim = q_rot.len();
        let words = padded_dim.div_ceil(64);
        let mut vals = Vec::with_capacity(padded_dim);
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;
        for (&q, &c) in q_rot.iter().zip(c_rot) {
            let n = (q - c) as f32;
            if !n.is_finite() {
                return None;
            }
            v_min = v_min.min(n);
            v_max = v_max.max(n);
            vals.push(n);
        }
        let span = f64::from(v_max) - f64::from(v_min);
        if !span.is_finite() {
            return None;
        }
        let mut popcnt = [0_u32; 4];
        let mut planes = vec![[0_u64; 4]; words];
        if span == 0.0 {
            return Some(ScalarRef {
                padded_dim,
                words,
                c0: -f64::from(v_min) * (padded_dim as f64),
                two_v_min: 2.0 * f64::from(v_min),
                two_delta: 0.0,
                popcnt,
                planes,
            });
        }
        let levels = 15_u32;
        let delta = span / f64::from(levels);
        let inv_delta = (levels as f32) / (span as f32);
        let bias = (-v_min).mul_add(inv_delta, 0.5);
        let max_f = levels as f32;
        let mut unfused_bin_diffs = 0_usize;
        for (wi, chunk) in vals.chunks(64).enumerate() {
            for (bi, &val) in chunk.iter().enumerate() {
                let q = (val.mul_add(inv_delta, bias).max(0.0).min(max_f) as u32).min(levels);
                let q_unfused = (((val - v_min) * inv_delta + 0.5) as u32).min(levels);
                let bin_diff = q.abs_diff(q_unfused);
                assert!(
                    bin_diff <= 1,
                    "dim={padded_dim} wi={wi} bi={bi}: q={q} q_unfused={q_unfused}"
                );
                unfused_bin_diffs += bin_diff as usize;
                for (p, plane) in planes[wi].iter_mut().enumerate() {
                    *plane |= u64::from((q >> p) & 1) << bi;
                }
            }
            for (cnt, &plane) in popcnt.iter_mut().zip(&planes[wi]) {
                *cnt += plane.count_ones();
            }
        }
        let weighted: f64 = popcnt
            .iter()
            .enumerate()
            .map(|(p, &c)| ((1_u64 << p) as f64) * f64::from(c))
            .sum();
        let c0 = -f64::from(v_min) * (padded_dim as f64) - delta * weighted;
        assert!(
            unfused_bin_diffs <= padded_dim / 64 + 2,
            "dim={padded_dim}: excessive FMA boundary drift {unfused_bin_diffs}"
        );
        Some(ScalarRef {
            padded_dim,
            words,
            c0,
            two_v_min: 2.0 * f64::from(v_min),
            two_delta: 2.0 * delta,
            popcnt,
            planes,
        })
    }

    #[test]
    fn bit_plane_tables_swar_fill_matches_scalar_reference_and_reuses_buffer() {
        let mut reusable = BitPlaneTables::<4>::empty();
        let mut reusable_scratch = BitPlaneTables::<4>::empty();
        let mut scratch = vec![f32::NAN; 17];
        // Pre-poison unused words to verify fill_rotated_diff never relies on clean unused tail.
        reusable.planes[0].fill(u64::MAX);
        reusable_scratch.planes[0].fill(u64::MAX);
        for dim in [16usize, 64, 128, 256, 768, 1024, 2048] {
            let padded_dim = dim.next_power_of_two();
            let raw_q: Vec<f64> = (0..padded_dim)
                .map(|i| (((i * 17 + dim) % 97) as f64 - 48.0) * 0.13)
                .collect();
            let raw_c: Vec<f64> = (0..padded_dim)
                .map(|i| (((i * 31 + 7) % 53) as f64 - 26.0) * 0.09)
                .collect();
            let reference = scalar_reference_diff(&raw_q, &raw_c).unwrap();
            assert!(reusable.fill_rotated_diff(&raw_q, &raw_c).unwrap());
            assert!(
                reusable_scratch
                    .fill_rotated_diff_with_scratch(&raw_q, &raw_c, &mut scratch)
                    .unwrap()
            );
            let built = BitPlaneTables::<4>::from_rotated_diff(&raw_q, &raw_c)
                .unwrap()
                .unwrap();
            assert_eq!(reusable.padded_dim, reference.padded_dim);
            assert_eq!(reusable.words, reference.words);
            assert_eq!(reusable.c0.to_bits(), reference.c0.to_bits());
            assert_eq!(reusable.two_v_min.to_bits(), reference.two_v_min.to_bits());
            assert_eq!(reusable.two_delta.to_bits(), reference.two_delta.to_bits());
            assert_eq!(reusable.plane_popcnt, reference.popcnt);
            assert_eq!(reusable_scratch.padded_dim, reference.padded_dim);
            assert_eq!(reusable_scratch.words, reference.words);
            assert_eq!(reusable_scratch.c0.to_bits(), reference.c0.to_bits());
            assert_eq!(
                reusable_scratch.two_v_min.to_bits(),
                reference.two_v_min.to_bits()
            );
            assert_eq!(
                reusable_scratch.two_delta.to_bits(),
                reference.two_delta.to_bits()
            );
            assert_eq!(reusable_scratch.plane_popcnt, reference.popcnt);
            assert_eq!(built.plane_popcnt, reference.popcnt);
            for wi in 0..reference.words {
                for p in 0..4 {
                    assert_eq!(reusable.planes[p][wi], reference.planes[wi][p]);
                    assert_eq!(reusable_scratch.planes[p][wi], reference.planes[wi][p]);
                    assert_eq!(built.planes[p][wi], reference.planes[wi][p]);
                }
            }

            let built_rot = BitPlaneTables::<4>::from_rotated(&raw_q).unwrap().unwrap();
            assert!(
                reusable_scratch
                    .fill_rotated_with_scratch(&raw_q, &mut scratch)
                    .unwrap()
            );
            assert_eq!(reusable_scratch.padded_dim, built_rot.padded_dim);
            assert_eq!(reusable_scratch.words, built_rot.words);
            assert_eq!(reusable_scratch.c0.to_bits(), built_rot.c0.to_bits());
            assert_eq!(
                reusable_scratch.two_v_min.to_bits(),
                built_rot.two_v_min.to_bits()
            );
            assert_eq!(
                reusable_scratch.two_delta.to_bits(),
                built_rot.two_delta.to_bits()
            );
            assert_eq!(reusable_scratch.plane_popcnt, built_rot.plane_popcnt);
            for wi in 0..built_rot.words {
                for p in 0..4 {
                    assert_eq!(reusable_scratch.planes[p][wi], built_rot.planes[p][wi]);
                }
            }
        }
        let mut nan_q = vec![0.1_f64; 1024];
        nan_q[777] = f64::NAN;
        let zero_c = vec![0.0_f64; 1024];
        assert!(!reusable.fill_rotated_diff(&nan_q, &zero_c).unwrap());
        assert!(
            !reusable_scratch
                .fill_rotated_diff_with_scratch(&nan_q, &zero_c, &mut scratch)
                .unwrap()
        );
        assert!(
            !reusable_scratch
                .fill_rotated_with_scratch(&nan_q, &mut scratch)
                .unwrap()
        );
    }

    fn assert_tables_equal<const B: usize>(a: &BitPlaneTables<B>, b: &BitPlaneTables<B>) {
        assert_eq!(a.padded_dim, b.padded_dim);
        assert_eq!(a.words, b.words);
        assert_eq!(a.c0.to_bits(), b.c0.to_bits());
        assert_eq!(a.two_v_min.to_bits(), b.two_v_min.to_bits());
        assert_eq!(a.two_delta.to_bits(), b.two_delta.to_bits());
        assert_eq!(a.plane_popcnt, b.plane_popcnt);
        for wi in 0..a.words {
            for p in 0..B {
                assert_eq!(a.planes[p][wi], b.planes[p][wi], "word={wi} plane={p}");
            }
        }
    }

    #[test]
    fn bit_plane_tables_f32_diff_matches_f64_numerical_and_ranking_parity() {
        let mut scratch_f64 = Vec::new();
        let mut scratch_f32 = vec![f32::NAN; 19];
        let mut bp4_f64 = BitPlaneTables::<4>::empty();
        let mut bp4_f32 = BitPlaneTables::<4>::empty();
        let mut bp5_f64 = BitPlaneTables::<5>::empty();
        let mut bp5_f32 = BitPlaneTables::<5>::empty();
        let mut bp6_f64 = BitPlaneTables::<6>::empty();
        let mut bp6_f32 = BitPlaneTables::<6>::empty();
        bp4_f32.planes[0].fill(u64::MAX);

        for dim in [16_usize, 128, 256, 768, 1024, 1536, MAX_DIMENSION] {
            let q: Vec<f64> = (0..dim)
                .map(|i| (((i * 29 + 7) % 19) as f64 - 9.0) * 0.17)
                .collect();
            let c: Vec<f64> = (0..dim)
                .map(|i| (((i * 13 + 5) % 17) as f64 - 8.0) * 0.11)
                .collect();
            let q_rot = rotate(dim, &q).unwrap();
            let c_rot = rotate(dim, &c).unwrap();
            let q_rot_f32: Vec<f32> = q_rot.iter().map(|&v| v as f32).collect();
            let c_rot_f32: Vec<f32> = c_rot.iter().map(|&v| v as f32).collect();

            // Exact table equality when inputs are representable as f32 (round-trip f32 -> f64).
            let q_round: Vec<f64> = q_rot_f32.iter().map(|&v| f64::from(v)).collect();
            let c_round: Vec<f64> = c_rot_f32.iter().map(|&v| f64::from(v)).collect();
            assert!(
                bp4_f64
                    .fill_rotated_diff_with_scratch(&q_round, &c_round, &mut scratch_f64)
                    .unwrap()
            );
            assert!(
                bp4_f32
                    .fill_rotated_diff_f32_with_scratch(&q_rot_f32, &c_rot_f32, &mut scratch_f32)
                    .unwrap()
            );
            assert_tables_equal(&bp4_f64, &bp4_f32);
            let built_f32 = BitPlaneTables::<4>::from_rotated_diff_f32(&q_rot_f32, &c_rot_f32)
                .unwrap()
                .unwrap();
            assert_tables_equal(&bp4_f32, &built_f32);

            // Numerical & ranking parity against true f64 rotated vectors.
            assert!(
                bp4_f64
                    .fill_rotated_diff_with_scratch(&q_rot, &c_rot, &mut scratch_f64)
                    .unwrap()
            );
            assert!(
                bp5_f64
                    .fill_rotated_diff_with_scratch(&q_rot, &c_rot, &mut scratch_f64)
                    .unwrap()
            );
            assert!(
                bp5_f32
                    .fill_rotated_diff_f32_with_scratch(&q_rot_f32, &c_rot_f32, &mut scratch_f32)
                    .unwrap()
            );
            assert!(
                bp6_f64
                    .fill_rotated_diff_with_scratch(&q_rot, &c_rot, &mut scratch_f64)
                    .unwrap()
            );
            assert!(
                bp6_f32
                    .fill_rotated_diff_f32_with_scratch(&q_rot_f32, &c_rot_f32, &mut scratch_f32)
                    .unwrap()
            );

            let words = q_rot.len().div_ceil(64);
            let row_count = 16_usize;
            let mut row_words = Vec::with_capacity(row_count);
            let mut popcnts = Vec::with_capacity(row_count);
            for r in 0..row_count {
                // Bias rows from negative to positive alignment with (q - c) so ranking gaps are well separated.
                let alpha = (r as f64 - 7.5) * 0.2;
                let x: Vec<f64> = (0..dim)
                    .map(|i| {
                        let base = (((i * (r + 11) + r * 7) % 23) as f64 - 11.0) * 0.05;
                        alpha * (q[i] - c[i]) + base
                    })
                    .collect();
                let code = quantize_residual(dim, &x).unwrap().code_bytes;
                let mut rw = vec![0_u64; words];
                let mut pcnt = 0_u32;
                for (wi, chunk) in code.chunks(8).enumerate() {
                    let mut buf = [0_u8; 8];
                    buf[..chunk.len()].copy_from_slice(chunk);
                    let w = u64::from_le_bytes(buf);
                    pcnt += w.count_ones();
                    rw[wi] = w;
                }
                row_words.push(rw);
                popcnts.push(pcnt as u16);
            }

            let l1_norm: f64 = q_rot.iter().zip(&c_rot).map(|(a, b)| (a - b).abs()).sum();
            let tol = l1_norm * 0.005 + 0.5;
            let mut ranked_f64 = Vec::with_capacity(row_count);
            let mut ranked_f32 = Vec::with_capacity(row_count);
            for r in 0..row_count {
                let d4_64 = bp4_f64.sign_dot(&row_words[r], popcnts[r]);
                let d4_32 = bp4_f32.sign_dot(&row_words[r], popcnts[r]);
                let d5_64 = bp5_f64.sign_dot(&row_words[r], popcnts[r]);
                let d5_32 = bp5_f32.sign_dot(&row_words[r], popcnts[r]);
                let d6_64 = bp6_f64.sign_dot(&row_words[r], popcnts[r]);
                let d6_32 = bp6_f32.sign_dot(&row_words[r], popcnts[r]);
                assert!(
                    (d4_64 - d4_32).abs() <= tol,
                    "dim={dim} row={r}: d4_64={d4_64} d4_32={d4_32}"
                );
                assert!(
                    (d5_64 - d5_32).abs() <= tol,
                    "dim={dim} row={r}: d5_64={d5_64} d5_32={d5_32}"
                );
                assert!(
                    (d6_64 - d6_32).abs() <= tol,
                    "dim={dim} row={r}: d6_64={d6_64} d6_32={d6_32}"
                );
                ranked_f64.push((r, d4_64));
                ranked_f32.push((r, d4_32));
            }
            ranked_f64.sort_by(|a, b| b.1.total_cmp(&a.1));
            ranked_f32.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top4_f64: Vec<usize> = ranked_f64.iter().take(4).map(|x| x.0).collect();
            let top4_f32: Vec<usize> = ranked_f32.iter().take(4).map(|x| x.0).collect();
            assert_eq!(top4_f64, top4_f32, "dim={dim} top-4 ranking mismatch");

            let nib_f64 = NibbleTablesF32::from_rotated_diff(&q_round, &c_round)
                .unwrap()
                .unwrap();
            let nib_f32 = NibbleTablesF32::from_rotated_diff_f32(&q_rot_f32, &c_rot_f32)
                .unwrap()
                .unwrap();
            let nib_d64 = nib_f64.sign_dot_u64(&row_words[0]);
            let nib_d32 = nib_f32.sign_dot_u64(&row_words[0]);
            assert_eq!(nib_d64.to_bits(), nib_d32.to_bits());
        }

        // Constant diff (span == 0.0), invalid dims, and non-finite / overflow inputs.
        let const_q = vec![0.25_f32; 256];
        let const_c = vec![0.125_f32; 256];
        assert!(
            bp4_f32
                .fill_rotated_diff_f32_with_scratch(&const_q, &const_c, &mut scratch_f32)
                .unwrap()
        );
        assert_eq!(bp4_f32.two_delta, 0.0);

        let mut nan_q = vec![0.1_f32; 256];
        nan_q[123] = f32::NAN;
        let zero_c = vec![0.0_f32; 256];
        assert!(
            !bp4_f32
                .fill_rotated_diff_f32_with_scratch(&nan_q, &zero_c, &mut scratch_f32)
                .unwrap()
        );
        assert!(
            BitPlaneTables::<4>::from_rotated_diff_f32(&nan_q, &zero_c)
                .unwrap()
                .is_none()
        );

        let mut overflow_q = vec![0.0_f32; 256];
        overflow_q[0] = 3.0e38_f32;
        let mut overflow_c = vec![0.0_f32; 256];
        overflow_c[0] = -3.0e38_f32;
        assert!(
            !bp4_f32
                .fill_rotated_diff_f32_with_scratch(&overflow_q, &overflow_c, &mut scratch_f32)
                .unwrap()
        );
        assert!(
            NibbleTablesF32::from_rotated_diff_f32(&overflow_q, &overflow_c)
                .unwrap()
                .is_none()
        );

        assert!(
            bp4_f32
                .fill_rotated_diff_f32_with_scratch(&[], &[], &mut scratch_f32)
                .is_err()
        );
        assert!(
            bp4_f32
                .fill_rotated_diff_f32_with_scratch(&const_q, &const_c[..128], &mut scratch_f32)
                .is_err()
        );
        assert!(
            bp4_f32
                .fill_rotated_diff_f32_with_scratch(
                    &const_q[..192],
                    &const_c[..192],
                    &mut scratch_f32
                )
                .is_err()
        );
    }

    fn check_bits<const B: usize>() {
        let levels = (1_u32 << B) - 1;
        let max_f = levels as f32;
        for padded_dim in [16_usize, 64, 256, 1024] {
            let values: Vec<f32> = (0..padded_dim)
                .map(|i| (((i * 23 + 11) % 79) as f32 - 39.0) * 0.125)
                .collect();
            let v_min = values.iter().copied().fold(f32::INFINITY, f32::min);
            let v_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut bp = BitPlaneTables::<B>::empty();
            assert!(bp.fill_f32_slice_with_range(&values, v_min, v_max));

            let span = f64::from(v_max) - f64::from(v_min);
            let inv_delta = (levels as f32) / (span as f32);
            let bias = (-v_min).mul_add(inv_delta, 0.5);
            let words = padded_dim.div_ceil(64);
            let mut ref_planes = vec![[0_u64; B]; words];
            let mut ref_popcnt = [0_u32; B];
            for (wi, chunk) in values.chunks(64).enumerate() {
                for (bi, &val) in chunk.iter().enumerate() {
                    let q = (val.mul_add(inv_delta, bias).max(0.0).min(max_f) as u32).min(levels);
                    for (p, plane) in ref_planes[wi].iter_mut().enumerate() {
                        *plane |= u64::from((q >> p) & 1) << bi;
                    }
                }
                for (cnt, &plane) in ref_popcnt.iter_mut().zip(&ref_planes[wi]) {
                    *cnt += plane.count_ones();
                }
            }
            assert_eq!(bp.padded_dim, padded_dim);
            assert_eq!(bp.words, words);
            assert_eq!(bp.plane_popcnt, ref_popcnt, "B={B} dim={padded_dim}");
            for (wi, ref_word) in ref_planes.iter().enumerate() {
                for (p, &ref_plane) in ref_word.iter().enumerate() {
                    assert_eq!(
                        bp.planes[p][wi], ref_plane,
                        "B={B} dim={padded_dim} wi={wi} p={p}"
                    );
                }
            }
        }
    }

    #[test]
    fn bit_plane_tables_swar_pack_handles_all_bit_widths_and_non_finite_ranges() {
        check_bits::<1>();
        check_bits::<2>();
        check_bits::<3>();
        check_bits::<4>();
        check_bits::<5>();
        check_bits::<6>();
        check_bits::<7>();
        check_bits::<8>();

        // Span overflowing f32::MAX yields inv_delta == 0.0 and fails closed (returns false).
        let mut bp4 = BitPlaneTables::<4>::empty();
        assert!(!bp4.fill_f32_slice_with_range(&[], 0.0, 0.0));
        let mut wide = vec![0.0_f32; 64];
        wide[0] = -2.0e38_f32;
        wide[1] = 2.0e38_f32;
        assert!(!bp4.fill_f32_slice_with_range(&wide, -2.0e38_f32, 2.0e38_f32));
        assert!(!bp4.fill_f32_slice_with_range(&wide, f32::NAN, 1.0));

        // Direct call with an out-of-range NaN coordinate clamps cleanly to 0 without exceeding `levels`.
        let mut with_nan = vec![0.5_f32; 64];
        with_nan[0] = -1.0_f32;
        with_nan[1] = 1.0_f32;
        with_nan[7] = f32::NAN;
        assert!(bp4.fill_f32_slice_with_range(&with_nan, -1.0_f32, 1.0_f32));
        assert_eq!(
            (0..4)
                .map(|p| ((bp4.planes[p][0] >> 7) & 1) << p)
                .sum::<u64>(),
            0
        );
    }

    #[test]
    fn diff_min_max_helpers_match_scalar_across_lengths_and_reject_non_finite() {
        for n in [
            0_usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 768, 1024,
        ] {
            let q64: Vec<f64> = (0..n).map(|i| ((i % 29) as f64 - 14.0) * 0.25).collect();
            let c64: Vec<f64> = (0..n).map(|i| ((i % 17) as f64 - 8.0) * 0.5).collect();
            let q32: Vec<f32> = q64.iter().map(|&v| v as f32).collect();
            let c32: Vec<f32> = c64.iter().map(|&v| v as f32).collect();
            let mut out64 = vec![0.0_f32; n];
            let mut out32 = vec![0.0_f32; n];

            let got64 = diff_slice_min_max(&q64, &c64, &mut out64);
            let got32 = diff_slice_min_max(&q32, &c32, &mut out32);

            if n == 0 {
                assert_eq!(got64, None);
                assert_eq!(got32, None);
                continue;
            }

            let expected: Vec<f32> = q64
                .iter()
                .zip(&c64)
                .map(|(&q, &c)| (q - c) as f32)
                .collect();
            let exp_min = expected.iter().copied().fold(f32::INFINITY, f32::min);
            let exp_max = expected.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(out64, expected, "n={n}");
            assert_eq!(out32, expected, "n={n}");
            assert_eq!(got64, Some((exp_min, exp_max)), "n={n}");
            assert_eq!(got32, Some((exp_min, exp_max)), "n={n}");

            // Identical vectors yield zero span and matching (0.0, 0.0).
            let mut same32 = vec![-1.0_f32; n];
            assert_eq!(
                diff_slice_min_max(&q32, &q32, &mut same32),
                Some((0.0, 0.0)),
                "identical n={n}"
            );
            assert!(same32.iter().all(|&v| v == 0.0));
        }

        // Reject +Inf, -Inf, and NaN across scalar, 4-wide, 8-wide, and 16-wide vector boundaries,
        // in both `q_rot` and `c_rot` operands.
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for (len, bad_idx) in [
                (1_usize, 0_usize),
                (4, 3),
                (13, 11),
                (16, 3),
                (19, 16),
                (33, 32),
            ] {
                let mut q32 = vec![1.0_f32; len];
                let mut c32 = vec![0.5_f32; len];
                let mut dst32 = vec![0.0_f32; len];
                q32[bad_idx] = bad;
                assert_eq!(
                    diff_slice_min_max(&q32, &c32, &mut dst32),
                    None,
                    "f32 q bad={bad} len={len} idx={bad_idx}"
                );
                q32[bad_idx] = 1.0_f32;
                c32[bad_idx] = bad;
                assert_eq!(
                    diff_slice_min_max(&q32, &c32, &mut dst32),
                    None,
                    "f32 c bad={bad} len={len} idx={bad_idx}"
                );

                let mut q64 = vec![1.0_f64; len];
                let mut c64 = vec![0.5_f64; len];
                let mut dst64 = vec![0.0_f32; len];
                q64[bad_idx] = f64::from(bad);
                assert_eq!(
                    diff_slice_min_max(&q64, &c64, &mut dst64),
                    None,
                    "f64 q bad={bad} len={len} idx={bad_idx}"
                );
                q64[bad_idx] = 1.0_f64;
                c64[bad_idx] = f64::from(bad);
                assert_eq!(
                    diff_slice_min_max(&q64, &c64, &mut dst64),
                    None,
                    "f64 c bad={bad} len={len} idx={bad_idx}"
                );
            }
        }
    }

    #[test]
    fn diff_and_narrow_min_max_preserve_ordered_signed_extremes_and_reject_overflow() {
        // Mixed negative values, subnormals, +/-0.0, and finite +/-f32::MAX extremes.
        let diffs: [f32; 19] = [
            -f32::MAX,
            -123.5,
            -1.0,
            -f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE * 0.5,
            -0.0,
            0.0,
            f32::MIN_POSITIVE * 0.5,
            f32::MIN_POSITIVE,
            0.25,
            f32::MAX,
            -42.0,
            -0.125,
            3.5,
            -999.0,
            17.0,
            -0.0,
            1.0,
            -7.25,
        ];
        let q32: Vec<f32> = diffs.to_vec();
        let c32 = vec![0.0_f32; diffs.len()];
        let mut dst32 = vec![99.0_f32; diffs.len() + 3];
        let got32 = diff_slice_min_max(&q32, &c32, &mut dst32[..diffs.len()]);
        assert_eq!(got32, Some((-f32::MAX, f32::MAX)));
        assert_eq!(&dst32[diffs.len()..], &[99.0_f32; 3]);

        // All-negative values must order negative magnitudes properly.
        let neg_q64: Vec<f64> = (1..=21).map(|i| -(i as f64) * 1.25).collect();
        let neg_c64 = vec![0.0_f64; neg_q64.len()];
        let mut neg_dst = vec![0.0_f32; neg_q64.len()];
        assert_eq!(
            diff_slice_min_max(&neg_q64, &neg_c64, &mut neg_dst),
            Some((-26.25_f32, -1.25_f32))
        );

        // Finite inputs whose subtraction or narrowing overflows to +/-Inf must fail closed.
        for (q, c) in [(3.0e38_f32, -3.0e38_f32), (-3.0e38_f32, 3.0e38_f32)] {
            let mut q_arr = vec![0.0_f32; 17];
            let mut c_arr = vec![0.0_f32; 17];
            let mut dst = vec![0.0_f32; 17];
            q_arr[16] = q;
            c_arr[16] = c;
            assert_eq!(diff_slice_min_max(&q_arr, &c_arr, &mut dst), None);
        }
        for (q, c) in [(1.0e40_f64, -1.0e40_f64), (-1.0e40_f64, 1.0e40_f64)] {
            let mut q_arr = vec![0.0_f64; 17];
            let mut c_arr = vec![0.0_f64; 17];
            let mut dst = vec![0.0_f32; 17];
            q_arr[15] = q;
            c_arr[15] = c;
            assert_eq!(diff_slice_min_max(&q_arr, &c_arr, &mut dst), None);
        }

        // Direct `narrow_slice_min_max` edge coverage.
        let mut empty_dst = [];
        assert_eq!(
            narrow_slice_min_max(&[], &mut empty_dst),
            Some((f32::INFINITY, f32::NEG_INFINITY))
        );
        let finite64: Vec<f64> = diffs.iter().map(|&v| f64::from(v)).collect();
        let mut narrow_dst = vec![0.0_f32; finite64.len()];
        assert_eq!(
            narrow_slice_min_max(&finite64, &mut narrow_dst),
            Some((-f32::MAX, f32::MAX))
        );
        let mut ovf64 = finite64;
        ovf64[9] = 1.0e40_f64;
        assert_eq!(narrow_slice_min_max(&ovf64, &mut narrow_dst), None);
    }

    #[test]
    fn nibble_tables_diff_and_refill_match_from_rotated_bit_for_bit() {
        let mut reusable = NibbleTables::from_rotated(&[0.0_f64; 16]).unwrap();
        for dim in [1_usize, 7, 16, 256, 768] {
            let q: Vec<f64> = (0..dim)
                .map(|i| ((i * 19 + 3) % 23) as f64 * 0.25)
                .collect();
            let c: Vec<f64> = (0..dim).map(|i| ((i * 11 + 5) % 17) as f64 * 0.5).collect();
            let q_rot = rotate(dim, &q).unwrap();
            let c_rot = rotate(dim, &c).unwrap();
            let q_f32: Vec<f32> = q_rot.iter().map(|&v| v as f32).collect();
            let c_f32: Vec<f32> = c_rot.iter().map(|&v| v as f32).collect();
            let q_round: Vec<f64> = q_f32.iter().map(|&v| f64::from(v)).collect();
            let c_round: Vec<f64> = c_f32.iter().map(|&v| f64::from(v)).collect();

            let diff: Vec<f64> = q_rot.iter().zip(&c_rot).map(|(&a, &b)| a - b).collect();
            let expected = NibbleTables::from_rotated(&diff).unwrap();
            let built = NibbleTables::from_rotated_diff(&q_rot, &c_rot).unwrap();
            reusable.fill_rotated_diff(&q_rot, &c_rot).unwrap();

            let diff_round: Vec<f64> = q_round.iter().zip(&c_round).map(|(&a, &b)| a - b).collect();
            let expected_f32 = NibbleTables::from_rotated(&diff_round).unwrap();
            let built_f32 = NibbleTables::from_rotated_diff_f32(&q_f32, &c_f32).unwrap();

            let code = quantize_residual(dim, &q).unwrap().code_bytes;
            assert_eq!(
                built.sign_dot(&code).unwrap().to_bits(),
                expected.sign_dot(&code).unwrap().to_bits()
            );
            assert_eq!(
                reusable.sign_dot(&code).unwrap().to_bits(),
                expected.sign_dot(&code).unwrap().to_bits()
            );
            assert_eq!(
                built_f32.sign_dot(&code).unwrap().to_bits(),
                expected_f32.sign_dot(&code).unwrap().to_bits()
            );
            reusable.fill_rotated_diff_f32(&q_f32, &c_f32).unwrap();
            assert_eq!(
                reusable.sign_dot(&code).unwrap().to_bits(),
                expected_f32.sign_dot(&code).unwrap().to_bits()
            );
        }
        assert!(NibbleTables::from_rotated_diff(&[], &[]).is_err());
        assert!(NibbleTables::from_rotated_diff(&[1.0; 16], &[1.0; 8]).is_err());
        assert!(NibbleTables::from_rotated_diff_f32(&[1.0; 12], &[1.0; 12]).is_err());
    }

    struct ScalarBitPlaneRef<const B: usize> {
        padded_dim: usize,
        words: usize,
        c0: f64,
        two_v_min: f64,
        two_delta: f64,
        plane_popcnt: [u32; B],
        planes: Vec<[u64; B]>,
    }

    fn scalar_reference_diff_f32<const B: usize>(
        q_rot: &[f32],
        c_rot: &[f32],
    ) -> Option<ScalarBitPlaneRef<B>> {
        let padded_dim = q_rot.len();
        let words = padded_dim.div_ceil(64);
        let mut diffs = Vec::with_capacity(padded_dim);
        let mut v_min = f32::INFINITY;
        let mut v_max = f32::NEG_INFINITY;
        for (&q, &c) in q_rot.iter().zip(c_rot) {
            let d = q - c;
            if !d.is_finite() {
                return None;
            }
            v_min = v_min.min(d);
            v_max = v_max.max(d);
            diffs.push(d);
        }
        let span = f64::from(v_max) - f64::from(v_min);
        if !span.is_finite() {
            return None;
        }
        let mut plane_popcnt = [0_u32; B];
        let mut planes = vec![[0_u64; B]; words];
        if span == 0.0 {
            let v_min_f64 = f64::from(v_min);
            return Some(ScalarBitPlaneRef {
                padded_dim,
                words,
                c0: -v_min_f64 * (padded_dim as f64),
                two_v_min: 2.0 * v_min_f64,
                two_delta: 0.0,
                plane_popcnt,
                planes,
            });
        }
        let levels = (1_u32 << B) - 1;
        let delta = span / f64::from(levels);
        let inv_delta = (levels as f32) / (span as f32);
        let bias = (-v_min).mul_add(inv_delta, 0.5);
        if inv_delta == 0.0 || !inv_delta.is_finite() || !bias.is_finite() || delta == 0.0 {
            return None;
        }
        let max_f = levels as f32;
        for (wi, chunk) in diffs.chunks(64).enumerate() {
            for (bi, &val) in chunk.iter().enumerate() {
                let q = (val.mul_add(inv_delta, bias).max(0.0).min(max_f) as u32).min(levels);
                for (p, plane) in planes[wi].iter_mut().enumerate() {
                    *plane |= u64::from((q >> p) & 1) << bi;
                }
            }
            for (cnt, &plane) in plane_popcnt.iter_mut().zip(&planes[wi]) {
                *cnt += plane.count_ones();
            }
        }
        let weighted: f64 = plane_popcnt
            .iter()
            .enumerate()
            .map(|(p, &cnt)| ((1_u64 << p) as f64) * f64::from(cnt))
            .sum();
        let v_min_f64 = f64::from(v_min);
        Some(ScalarBitPlaneRef {
            padded_dim,
            words,
            c0: -v_min_f64 * (padded_dim as f64) - delta * weighted,
            two_v_min: 2.0 * v_min_f64,
            two_delta: 2.0 * delta,
            plane_popcnt,
            planes,
        })
    }

    fn check_f32_diff_case_for_bits<const B: usize>(
        case_name: &str,
        q_rot: &[f32],
        c_rot: &[f32],
        expected_ok: bool,
        bp: &mut BitPlaneTables<B>,
        scratch: &mut Vec<f32>,
    ) {
        bp.planes.iter_mut().for_each(|p| p.fill(u64::MAX));
        bp.plane_popcnt.fill(u32::MAX);
        scratch.fill(f32::NAN);

        let ok = bp
            .fill_rotated_diff_f32_with_scratch(q_rot, c_rot, scratch)
            .unwrap();
        assert_eq!(ok, expected_ok, "case={case_name} bits={B}");
        if !expected_ok {
            assert!(
                scalar_reference_diff_f32::<B>(q_rot, c_rot).is_none(),
                "expected scalar reference None for case={case_name} bits={B}"
            );
            return;
        }
        let reference = scalar_reference_diff_f32::<B>(q_rot, c_rot).unwrap();
        assert_eq!(
            bp.padded_dim, reference.padded_dim,
            "padded_dim mismatch case={case_name} bits={B}"
        );
        assert_eq!(
            bp.words, reference.words,
            "words mismatch case={case_name} bits={B}"
        );
        assert_eq!(
            bp.c0.to_bits(),
            reference.c0.to_bits(),
            "c0 mismatch case={case_name} bits={B}"
        );
        assert_eq!(
            bp.two_v_min.to_bits(),
            reference.two_v_min.to_bits(),
            "two_v_min mismatch case={case_name} bits={B}"
        );
        assert_eq!(
            bp.two_delta.to_bits(),
            reference.two_delta.to_bits(),
            "two_delta mismatch case={case_name} bits={B}"
        );
        assert_eq!(
            bp.plane_popcnt, reference.plane_popcnt,
            "plane_popcnt mismatch case={case_name} bits={B}"
        );
        for (wi, ref_word) in reference.planes.iter().enumerate() {
            for (p, &ref_plane) in ref_word.iter().enumerate() {
                assert_eq!(
                    bp.planes[p][wi], ref_plane,
                    "plane word mismatch case={case_name} bits={B} wi={wi} p={p}"
                );
            }
        }
    }

    struct TestBitPlaneSet {
        bp4: BitPlaneTables<4>,
        bp5: BitPlaneTables<5>,
        bp6: BitPlaneTables<6>,
        scratch: Vec<f32>,
    }

    fn run_f32_diff_case_all_bits(
        case_name: &str,
        q_rot: &[f32],
        c_rot: &[f32],
        expected_ok: bool,
        set: &mut TestBitPlaneSet,
    ) {
        check_f32_diff_case_for_bits(
            case_name,
            q_rot,
            c_rot,
            expected_ok,
            &mut set.bp4,
            &mut set.scratch,
        );
        check_f32_diff_case_for_bits(
            case_name,
            q_rot,
            c_rot,
            expected_ok,
            &mut set.bp5,
            &mut set.scratch,
        );
        check_f32_diff_case_for_bits(
            case_name,
            q_rot,
            c_rot,
            expected_ok,
            &mut set.bp6,
            &mut set.scratch,
        );
    }

    #[test]
    fn fill_rotated_diff_f32_with_scratch_matches_scalar_reference_and_fails_closed() {
        #[derive(Clone, Copy)]
        enum CaseKind {
            Rotated,
            ZeroSpanIdentical,
            ZeroSpanConstantOffset(f32),
            LargeFinite(f32),
            OverflowDiffPair,
            OverflowSpanExtremes,
            NonFinite {
                q_bad: Option<f32>,
                c_bad: Option<f32>,
                pos: BadPos,
            },
        }

        #[derive(Clone, Copy)]
        enum BadPos {
            Start,
            Middle,
            Tail,
        }

        struct CaseSpec {
            name: &'static str,
            dim: usize,
            kind: CaseKind,
            expected_ok: bool,
        }

        let mut cases = Vec::new();
        for dim in [128_usize, 768, 1536, 4096] {
            cases.push(CaseSpec {
                name: "rotated",
                dim,
                kind: CaseKind::Rotated,
                expected_ok: true,
            });
            cases.push(CaseSpec {
                name: "zero_span_identical",
                dim,
                kind: CaseKind::ZeroSpanIdentical,
                expected_ok: true,
            });
            cases.push(CaseSpec {
                name: "zero_span_pos_offset",
                dim,
                kind: CaseKind::ZeroSpanConstantOffset(0.375_f32),
                expected_ok: true,
            });
            cases.push(CaseSpec {
                name: "zero_span_neg_offset",
                dim,
                kind: CaseKind::ZeroSpanConstantOffset(-0.625_f32),
                expected_ok: true,
            });
            cases.push(CaseSpec {
                name: "large_finite_1e18",
                dim,
                kind: CaseKind::LargeFinite(1.0e18_f32),
                expected_ok: true,
            });
            cases.push(CaseSpec {
                name: "large_finite_1e30",
                dim,
                kind: CaseKind::LargeFinite(1.0e30_f32),
                expected_ok: true,
            });
            cases.push(CaseSpec {
                name: "overflow_diff_pair",
                dim,
                kind: CaseKind::OverflowDiffPair,
                expected_ok: false,
            });
            cases.push(CaseSpec {
                name: "overflow_span_extremes",
                dim,
                kind: CaseKind::OverflowSpanExtremes,
                expected_ok: false,
            });
            for (pos_name, pos) in [
                ("start", BadPos::Start),
                ("middle", BadPos::Middle),
                ("tail", BadPos::Tail),
            ] {
                for (val_name, bad) in [
                    ("nan", f32::NAN),
                    ("pos_inf", f32::INFINITY),
                    ("neg_inf", f32::NEG_INFINITY),
                ] {
                    let _ = (pos_name, val_name);
                    cases.push(CaseSpec {
                        name: "non_finite_q",
                        dim,
                        kind: CaseKind::NonFinite {
                            q_bad: Some(bad),
                            c_bad: None,
                            pos,
                        },
                        expected_ok: false,
                    });
                    cases.push(CaseSpec {
                        name: "non_finite_c",
                        dim,
                        kind: CaseKind::NonFinite {
                            q_bad: None,
                            c_bad: Some(bad),
                            pos,
                        },
                        expected_ok: false,
                    });
                }
                cases.push(CaseSpec {
                    name: "pos_inf_minus_pos_inf",
                    dim,
                    kind: CaseKind::NonFinite {
                        q_bad: Some(f32::INFINITY),
                        c_bad: Some(f32::INFINITY),
                        pos,
                    },
                    expected_ok: false,
                });
                cases.push(CaseSpec {
                    name: "neg_inf_minus_neg_inf",
                    dim,
                    kind: CaseKind::NonFinite {
                        q_bad: Some(f32::NEG_INFINITY),
                        c_bad: Some(f32::NEG_INFINITY),
                        pos,
                    },
                    expected_ok: false,
                });
            }
        }

        let mut set = TestBitPlaneSet {
            bp4: BitPlaneTables::<4>::empty(),
            bp5: BitPlaneTables::<5>::empty(),
            bp6: BitPlaneTables::<6>::empty(),
            scratch: vec![f32::NAN; 17],
        };

        for case in cases {
            let padded_dim = case.dim.next_power_of_two();
            let (q_rot, c_rot, label): (Vec<f32>, Vec<f32>, String) = match case.kind {
                CaseKind::Rotated => {
                    let q: Vec<f64> = (0..case.dim)
                        .map(|i| (((i * 29 + 7) % 37) as f64 - 18.0) * 0.17)
                        .collect();
                    let c: Vec<f64> = (0..case.dim)
                        .map(|i| (((i * 13 + 5) % 31) as f64 - 15.0) * 0.11)
                        .collect();
                    let qr: Vec<f32> = rotate(case.dim, &q)
                        .unwrap()
                        .into_iter()
                        .map(|v| v as f32)
                        .collect();
                    let cr: Vec<f32> = rotate(case.dim, &c)
                        .unwrap()
                        .into_iter()
                        .map(|v| v as f32)
                        .collect();
                    (qr, cr, format!("{}_dim{}", case.name, case.dim))
                }
                CaseKind::ZeroSpanIdentical => {
                    let qr: Vec<f32> = (0..padded_dim)
                        .map(|i| ((i % 23) as f32 - 11.0) * 0.25)
                        .collect();
                    let cr = qr.clone();
                    (qr, cr, format!("{}_dim{}", case.name, case.dim))
                }
                CaseKind::ZeroSpanConstantOffset(offset) => {
                    let cr: Vec<f32> = (0..padded_dim)
                        .map(|i| ((i % 19) as f32 - 9.0) * 0.5)
                        .collect();
                    let qr: Vec<f32> = cr.iter().map(|&v| v + offset).collect();
                    (qr, cr, format!("{}_dim{}", case.name, case.dim))
                }
                CaseKind::LargeFinite(scale) => {
                    let qr: Vec<f32> = (0..padded_dim)
                        .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * (scale / 32.0))
                        .collect();
                    let cr: Vec<f32> = (0..padded_dim)
                        .map(|i| (((i * 11 + 9) % 29) as f32 - 14.0) * (scale / 32.0))
                        .collect();
                    (qr, cr, format!("{}_dim{}", case.name, case.dim))
                }
                CaseKind::OverflowDiffPair => {
                    let mut qr = vec![0.0_f32; padded_dim];
                    let mut cr = vec![0.0_f32; padded_dim];
                    qr[padded_dim / 2] = 3.0e38_f32;
                    cr[padded_dim / 2] = -3.0e38_f32;
                    (qr, cr, format!("{}_dim{}", case.name, case.dim))
                }
                CaseKind::OverflowSpanExtremes => {
                    let mut qr = vec![0.0_f32; padded_dim];
                    let cr = vec![0.0_f32; padded_dim];
                    qr[0] = -2.0e38_f32;
                    qr[padded_dim - 1] = 2.0e38_f32;
                    (qr, cr, format!("{}_dim{}", case.name, case.dim))
                }
                CaseKind::NonFinite { q_bad, c_bad, pos } => {
                    let idx = match pos {
                        BadPos::Start => 0,
                        BadPos::Middle => padded_dim / 2,
                        BadPos::Tail => padded_dim - 1,
                    };
                    let mut qr: Vec<f32> = (0..padded_dim)
                        .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
                        .collect();
                    let mut cr: Vec<f32> = (0..padded_dim)
                        .map(|i| ((i % 13) as f32 - 6.0) * 0.125)
                        .collect();
                    if let Some(bad) = q_bad {
                        qr[idx] = bad;
                    }
                    if let Some(bad) = c_bad {
                        cr[idx] = bad;
                    }
                    (
                        qr,
                        cr,
                        format!(
                            "{}_dim{}_idx{}_q{:?}_c{:?}",
                            case.name, case.dim, idx, q_bad, c_bad
                        ),
                    )
                }
            };

            run_f32_diff_case_all_bits(&label, &q_rot, &c_rot, case.expected_ok, &mut set);
        }
    }

    fn check_exrabitq_fused_parity<const BITS: usize, const EX_BITS: usize>(
        bp: &BitPlaneTables<BITS>,
        words: usize,
        label: &str,
    ) {
        let row_words = EX_BITS * words;
        let mut row_planes: Vec<Vec<u64>> = Vec::with_capacity(4);
        let mut row_pops: Vec<Vec<u16>> = Vec::with_capacity(4);
        let mut wpops = [0_u32; 4];

        for (row, wpop_slot) in wpops.iter_mut().enumerate() {
            let mut planes = Vec::with_capacity(row_words);
            let mut pops = Vec::with_capacity(EX_BITS);
            let mut wpop = 0_u32;
            for b in 0..EX_BITS {
                let mut plane_pop = 0_u32;
                for w_idx in 0..words {
                    let word = 0x9E37_79B9_7F4A_7C15_u64
                        .wrapping_mul((row * 131 + b * 37 + w_idx * 17 + 1) as u64)
                        ^ ((w_idx as u64).rotate_left(((b * 7 + row * 11) % 64) as u32));
                    plane_pop += word.count_ones();
                    planes.push(word);
                }
                pops.push(plane_pop as u16);
                wpop += plane_pop << (EX_BITS - 1 - b);
            }
            *wpop_slot = wpop;
            row_planes.push(planes);
            row_pops.push(pops);
        }

        let mut expected = [0.0_f64; 4];
        for row in 0..4 {
            let mut sum = 0.0_f64;
            for b in 0..EX_BITS {
                let weight = f64::from(1_u32 << (EX_BITS - 1 - b));
                let slice = &row_planes[row][b * words..(b + 1) * words];
                sum += weight * bp.sign_dot(slice, row_pops[row][b]);
            }
            expected[row] = sum;
        }

        for extra_stride in [0_usize, 3] {
            let stride = row_words + extra_stride;
            let mut batch = vec![0xDEAD_BEEF_DEAD_BEEF_u64; 4 * stride];
            for row in 0..4 {
                batch[row * stride..row * stride + row_words].copy_from_slice(&row_planes[row]);
            }
            let got4 = bp.exrabitq_dot_4::<EX_BITS>(&batch, stride, wpops);
            for row in 0..4 {
                let got1 = bp.exrabitq_dot_1::<EX_BITS>(&row_planes[row], wpops[row]);
                assert!(
                    (got4[row] - expected[row]).abs() <= 1e-11,
                    "{label} stride={stride} row={row}: got4={} expected={}",
                    got4[row],
                    expected[row]
                );
                assert!(
                    (got1 - expected[row]).abs() <= 1e-11,
                    "{label} stride={stride} row={row}: got1={} expected={}",
                    got1,
                    expected[row]
                );
                assert_eq!(got4[row].to_bits(), got1.to_bits());
            }
        }
    }

    #[test]
    fn exrabitq_fused_bit_plane_dots_match_unfused_sign_dot_sum() {
        for dim in [64_usize, 128, 768, 1536, 4096] {
            let q: Vec<f64> = (0..dim)
                .map(|i| (((i * 29 + 7) % 19) as f64 - 9.0) * 0.015)
                .collect();
            let c: Vec<f64> = (0..dim)
                .map(|i| (((i * 13 + 5) % 17) as f64 - 8.0) * 0.011)
                .collect();
            let q_rot = rotate(dim, &q).unwrap();
            let c_rot = rotate(dim, &c).unwrap();
            let words = q_rot.len().div_ceil(64);
            let const_q = vec![0.125_f64; q_rot.len()];

            let bp4 = BitPlaneTables::<4>::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let bp5 = BitPlaneTables::<5>::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let bp6 = BitPlaneTables::<6>::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let const_bp4 = BitPlaneTables::<4>::from_rotated(&const_q)
                .unwrap()
                .unwrap();

            check_exrabitq_fused_parity::<4, 2>(&bp4, words, &format!("dim={dim} B=4 EX=2"));
            check_exrabitq_fused_parity::<4, 4>(&bp4, words, &format!("dim={dim} B=4 EX=4"));
            check_exrabitq_fused_parity::<5, 2>(&bp5, words, &format!("dim={dim} B=5 EX=2"));
            check_exrabitq_fused_parity::<5, 4>(&bp5, words, &format!("dim={dim} B=5 EX=4"));
            check_exrabitq_fused_parity::<6, 2>(&bp6, words, &format!("dim={dim} B=6 EX=2"));
            check_exrabitq_fused_parity::<6, 4>(&bp6, words, &format!("dim={dim} B=6 EX=4"));
            check_exrabitq_fused_parity::<4, 2>(
                &const_bp4,
                words,
                &format!("const dim={dim} B=4 EX=2"),
            );
            check_exrabitq_fused_parity::<4, 4>(
                &const_bp4,
                words,
                &format!("const dim={dim} B=4 EX=4"),
            );
        }
    }

    /// Independent scalar reference oracle for `BITS`-bit uniform query quantization.
    /// Computes `(v_min, delta, q_quant[0..dim])` without touching `BitPlaneTables` or SWAR packing.
    fn scalar_quantize_query_ref(values: &[f32], bits: usize) -> (f32, f64, Vec<u8>) {
        let v_min = values.iter().copied().fold(f32::INFINITY, f32::min);
        let v_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = f64::from(v_max) - f64::from(v_min);
        if span == 0.0 {
            return (v_min, 0.0, vec![0_u8; values.len()]);
        }
        let levels = (1_u32 << bits) - 1;
        let delta = span / f64::from(levels);
        let inv_delta = (levels as f32) / (span as f32);
        let bias = (-v_min).mul_add(inv_delta, 0.5);
        let max_f = levels as f32;
        let q_quant = values
            .iter()
            .map(|&v| {
                let z = v.mul_add(inv_delta, bias).clamp(0.0, max_f);
                (z.floor() as u32).min(levels) as u8
            })
            .collect();
        (v_min, delta, q_quant)
    }

    /// Independent coordinate-by-coordinate scalar oracle for `ip_range_4_fused` (`start_plane..end_plane`)
    /// and full quantized `<s, q_rot>`.
    fn scalar_ip_and_dot_oracle(
        values: &[f32],
        bits: usize,
        code_words: &[u64],
        start_plane: usize,
        end_plane: usize,
    ) -> (u32, f64, u16) {
        let (v_min, delta, q_quant) = scalar_quantize_query_ref(values, bits);
        let mut ip_range = 0_u32;
        let mut popcnt = 0_u16;
        let mut dot = 0.0_f64;
        for (coord_idx, &q_u8) in q_quant.iter().enumerate() {
            let word = code_words[coord_idx / 64];
            let bit = ((word >> (coord_idx % 64)) & 1) as u32;
            popcnt = popcnt.saturating_add(bit as u16);
            if bit != 0 {
                for p in start_plane..end_plane {
                    let q_bit = (u32::from(q_u8) >> p) & 1;
                    ip_range += q_bit << p;
                }
            }
            let s = if bit != 0 { 1.0_f64 } else { -1.0_f64 };
            let q_hat = f64::from(v_min) + delta * f64::from(q_u8);
            dot += s * q_hat;
        }
        (ip_range, dot, popcnt)
    }

    /// Independent coordinate-by-coordinate scalar oracle for `exrabitq_dot_4::<EX_BITS>` / `exrabitq_dot_1::<EX_BITS>`.
    fn scalar_exrabitq_dot_oracle<const EX_BITS: usize>(
        values: &[f32],
        bits: usize,
        row_codes: &[u64],
        words: usize,
    ) -> (f64, u32) {
        let (v_min, delta, q_quant) = scalar_quantize_query_ref(values, bits);
        let max_level = ((1_u32 << EX_BITS) - 1) as i64;
        let mut dot = 0.0_f64;
        let mut wpop = 0_u32;
        for (coord_idx, &q_u8) in q_quant.iter().enumerate() {
            let w_idx = coord_idx / 64;
            let bit_idx = coord_idx % 64;
            let mut ex_val = 0_u32;
            for b in 0..EX_BITS {
                let plane_word = row_codes[b * words + w_idx];
                let bit = ((plane_word >> bit_idx) & 1) as u32;
                ex_val += bit << (EX_BITS - 1 - b);
            }
            wpop += ex_val;
            let s_ex = (2 * i64::from(ex_val) - max_level) as f64;
            let q_hat = f64::from(v_min) + delta * f64::from(q_u8);
            dot += s_ex * q_hat;
        }
        (dot, wpop)
    }

    fn deterministic_code_words(words: usize, valid_bits: usize, seed: u64) -> Vec<u64> {
        let mut out: Vec<u64> = (0..words)
            .map(|w_idx| {
                let mut x = seed.wrapping_add((w_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0xA076_1D64_78BD_642F;
                x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                x ^ (x >> 31)
            })
            .collect();
        // Zero out any padding bits beyond `valid_bits` in the final word, matching packed sign codes.
        let tail_bits = valid_bits % 64;
        if tail_bits != 0
            && let Some(last) = out.last_mut()
        {
            *last &= (1_u64 << tail_bits) - 1;
        }
        out
    }

    fn check_ip_range_4_fused_for_bits<const BITS: usize>(dims: &[usize]) {
        for &dim in dims {
            let words = dim.div_ceil(64);
            let values: Vec<f32> = (0..dim)
                .map(|i| (((i * 31 + 11) % 89) as f32 - 44.0) * 0.125)
                .collect();
            let v_min = values.iter().copied().fold(f32::INFINITY, f32::min);
            let v_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);

            let mut bp = BitPlaneTables::<BITS>::empty();
            assert!(
                bp.fill_f32_slice_with_range(&values, v_min, v_max),
                "BITS={BITS} dim={dim} fill failed"
            );
            assert_eq!(bp.words(), words);

            // Include +2 extra sentinel words past `words` to ensure neither full chunks nor tail reads overrun.
            let mut rows: [Vec<u64>; 4] = core::array::from_fn(|r| {
                let mut w =
                    deterministic_code_words(words, dim, (r as u64 + 1) * 1009 + dim as u64);
                w.extend_from_slice(&[0xDEAD_BEEF_DEAD_BEEF_u64; 2]);
                w
            });
            let popcnts: [u16; 4] = core::array::from_fn(|r| {
                rows[r][..words].iter().map(|w| w.count_ones() as u16).sum()
            });

            // 1. Verify `ip_range_4_fused::<2>` and `ip_range_4_fused::<4>` directly and via `ip_range_4`.
            for start_plane in 0..=BITS.saturating_sub(2) {
                let got_fused_2 = ip_range_4_fused::<2>(
                    &rows[0][..words],
                    &rows[1][..words],
                    &rows[2][..words],
                    &rows[3][..words],
                    &bp.planes[start_plane..start_plane + 2],
                    start_plane,
                );
                let got_api_2 = bp.ip_range_4(
                    &rows[0],
                    &rows[1],
                    &rows[2],
                    &rows[3],
                    start_plane,
                    start_plane + 2,
                );
                assert_eq!(got_fused_2, got_api_2);
                for r in 0..4 {
                    let (exp_ip, _, exp_pop) = scalar_ip_and_dot_oracle(
                        &values,
                        BITS,
                        &rows[r],
                        start_plane,
                        start_plane + 2,
                    );
                    assert_eq!(popcnts[r], exp_pop);
                    assert_eq!(
                        got_fused_2[r], exp_ip,
                        "ip_range_4_fused<2> mismatch BITS={BITS} dim={dim} words={words} start={start_plane} row={r}"
                    );
                    let got_1_fused_2 = ip_range_fused::<2>(
                        &rows[r][..words],
                        &bp.planes[start_plane..start_plane + 2],
                        start_plane,
                    );
                    let got_1_api_2 = bp.ip_range(&rows[r], start_plane, start_plane + 2);
                    assert_eq!(got_1_fused_2, exp_ip);
                    assert_eq!(got_1_api_2, exp_ip);
                }
            }

            if BITS >= 4 {
                for start_plane in 0..=BITS - 4 {
                    let got_fused_4 = ip_range_4_fused::<4>(
                        &rows[0][..words],
                        &rows[1][..words],
                        &rows[2][..words],
                        &rows[3][..words],
                        &bp.planes[start_plane..start_plane + 4],
                        start_plane,
                    );
                    let got_api_4 = bp.ip_range_4(
                        &rows[0],
                        &rows[1],
                        &rows[2],
                        &rows[3],
                        start_plane,
                        start_plane + 4,
                    );
                    assert_eq!(got_fused_4, got_api_4);
                    for r in 0..4 {
                        let (exp_ip, _, _) = scalar_ip_and_dot_oracle(
                            &values,
                            BITS,
                            &rows[r],
                            start_plane,
                            start_plane + 4,
                        );
                        assert_eq!(
                            got_fused_4[r], exp_ip,
                            "ip_range_4_fused<4> mismatch BITS={BITS} dim={dim} words={words} start={start_plane} row={r}"
                        );
                        let got_1_fused_4 = ip_range_fused::<4>(
                            &rows[r][..words],
                            &bp.planes[start_plane..start_plane + 4],
                            start_plane,
                        );
                        let got_1_api_4 = bp.ip_range(&rows[r], start_plane, start_plane + 4);
                        assert_eq!(got_1_fused_4, exp_ip);
                        assert_eq!(got_1_api_4, exp_ip);
                    }
                }
            }

            // Full-range `ip_range` and `ip_range_4` (0..BITS) parity against scalar oracle,
            // plus bit-for-bit `sign_dot` / `sign_dot_4` parity.
            let got_full_4 = bp.ip_range_4(&rows[0], &rows[1], &rows[2], &rows[3], 0, BITS);
            let (v_min_ref, delta_ref, q_quant_ref) = scalar_quantize_query_ref(&values, BITS);
            let weighted_plane_sum_ref: u64 = q_quant_ref.iter().map(|&q| u64::from(q)).sum();
            let c0_ref =
                -f64::from(v_min_ref) * (dim as f64) - delta_ref * (weighted_plane_sum_ref as f64);

            // 2. Verify full floating quantized dot scores `sign_dot_4` vs scalar oracle.
            let got_dots = bp.sign_dot_4(&rows[0], &rows[1], &rows[2], &rows[3], popcnts);
            for r in 0..4 {
                let (exp_full_ip, exp_dot, exp_pop) =
                    scalar_ip_and_dot_oracle(&values, BITS, &rows[r], 0, BITS);
                let got_full_1 = bp.ip_range(&rows[r], 0, BITS);
                assert_eq!(got_full_4[r], exp_full_ip);
                assert_eq!(got_full_1, exp_full_ip);
                let ref_dot_bits = (c0_ref
                    + (2.0 * f64::from(v_min_ref)) * f64::from(exp_pop)
                    + (2.0 * delta_ref) * f64::from(exp_full_ip))
                .to_bits();
                let got_1 = bp.sign_dot(&rows[r], popcnts[r]);
                assert_eq!(got_dots[r].to_bits(), got_1.to_bits());
                assert_eq!(
                    got_dots[r].to_bits(),
                    ref_dot_bits,
                    "sign_dot_4 bit-for-bit mismatch BITS={BITS} dim={dim} row={r}"
                );
                assert!(
                    (got_dots[r] - exp_dot).abs() <= 1e-11,
                    "sign_dot_4 mismatch BITS={BITS} dim={dim} row={r}: got={} exp={}",
                    got_dots[r],
                    exp_dot
                );
            }

            // 3. Deterministic tie checks:
            //    (a) identical code rows across [0, 1] and [2, 3] produce bit-exact ties;
            //    (b) distinct bit patterns placed on equal-value coordinates also tie identically.
            rows[1] = rows[0].clone();
            rows[3] = rows[2].clone();
            let tie_pops = [popcnts[0], popcnts[0], popcnts[2], popcnts[2]];
            let tie_ip2 = ip_range_4_fused::<2>(
                &rows[0][..words],
                &rows[1][..words],
                &rows[2][..words],
                &rows[3][..words],
                &bp.planes[0..2],
                0,
            );
            assert_eq!(tie_ip2[0], tie_ip2[1]);
            assert_eq!(tie_ip2[2], tie_ip2[3]);
            if BITS >= 4 {
                let tie_ip4 = ip_range_4_fused::<4>(
                    &rows[0][..words],
                    &rows[1][..words],
                    &rows[2][..words],
                    &rows[3][..words],
                    &bp.planes[0..4],
                    0,
                );
                assert_eq!(tie_ip4[0], tie_ip4[1]);
                assert_eq!(tie_ip4[2], tie_ip4[3]);
            }
            let tie_dots = bp.sign_dot_4(&rows[0], &rows[1], &rows[2], &rows[3], tie_pops);
            assert_eq!(tie_dots[0].to_bits(), tie_dots[1].to_bits());
            assert_eq!(tie_dots[2].to_bits(), tie_dots[3].to_bits());

            // Distinct-code deterministic tie on a periodic equal-value slice:
            // shifting bits across coordinates with identical quantized query values must tie bit-for-bit.
            let periodic_vals: Vec<f32> = (0..dim).map(|i| ((i % 2) as f32 - 0.5) * 2.0).collect();
            let mut periodic_bp = BitPlaneTables::<BITS>::empty();
            assert!(periodic_bp.fill_f32_slice_with_range(&periodic_vals, -1.0, 1.0));
            let base_word = 0x5555_5555_5555_5555_u64; // all even indices set (0, 2, 4, ...)
            let alt_word = 0xAAAA_AAAA_AAAA_AAAA_u64; // all odd indices set (1, 3, 5, ...)
            let mut tie_even = vec![base_word; words];
            let mut tie_odd = vec![alt_word; words];
            if dim % 64 != 0 {
                let mask = (1_u64 << (dim % 64)) - 1;
                *tie_even.last_mut().unwrap() &= mask;
                *tie_odd.last_mut().unwrap() &= mask;
            }
            // Only test complementary equality when dim is even so even/odd counts match.
            if dim.is_multiple_of(2) {
                let even_pop: u16 = tie_even.iter().map(|w| w.count_ones() as u16).sum();
                let odd_pop: u16 = tie_odd.iter().map(|w| w.count_ones() as u16).sum();
                assert_eq!(even_pop, odd_pop);
                // When even/odd coordinates are swapped in complementary rows, each pair of rows
                // [tie_even, tie_even, tie_odd, tie_odd] yields deterministic symmetric scores,
                // and identical pairs [0,1] and [2,3] tie deterministically.
                let sym_ip = ip_range_4_fused::<2>(
                    &tie_even,
                    &tie_even,
                    &tie_odd,
                    &tie_odd,
                    &periodic_bp.planes[0..2],
                    0,
                );
                assert_eq!(sym_ip[0], sym_ip[1]);
                assert_eq!(sym_ip[2], sym_ip[3]);
                // Construct two distinct bit patterns both setting `dim / 4` even bits -> identical ip & score.
                let mut distinct_a = vec![0_u64; words];
                let mut distinct_b = vec![0_u64; words];
                for coord in (0..dim).step_by(4) {
                    distinct_a[coord / 64] |= 1_u64 << (coord % 64);
                    let shifted = (coord + 2) % (dim - (dim % 2));
                    distinct_b[shifted / 64] |= 1_u64 << (shifted % 64);
                }
                let pop_a: u16 = distinct_a.iter().map(|w| w.count_ones() as u16).sum();
                let pop_b: u16 = distinct_b.iter().map(|w| w.count_ones() as u16).sum();
                assert_eq!(pop_a, pop_b);
                let distinct_ip2 = ip_range_4_fused::<2>(
                    &distinct_a,
                    &distinct_b,
                    &distinct_a,
                    &distinct_b,
                    &periodic_bp.planes[0..2],
                    0,
                );
                assert_eq!(distinct_ip2, [distinct_ip2[0]; 4]);
                let distinct_dots = periodic_bp.sign_dot_4(
                    &distinct_a,
                    &distinct_b,
                    &distinct_a,
                    &distinct_b,
                    [pop_a, pop_b, pop_a, pop_b],
                );
                assert!(
                    distinct_dots
                        .windows(2)
                        .all(|w| w[0].to_bits() == w[1].to_bits())
                );
            }
        }
    }

    #[test]
    fn ip_range_4_fused_parity_across_standard_and_tail_dimensions() {
        // Covers 64, 128, 256 (< 8 u64 words), 512 (8 words), 768 (12 words = 1*8 + 4 tail),
        // 1024, 1536, 4096d, plus unaligned / padded edge lengths (65, 130, 300, 500, 700).
        const DIMS: &[usize] = &[
            64, 65, 128, 130, 256, 300, 500, 512, 700, 768, 1024, 1536, 4096,
        ];
        check_ip_range_4_fused_for_bits::<2>(DIMS);
        check_ip_range_4_fused_for_bits::<4>(DIMS);
        check_ip_range_4_fused_for_bits::<5>(DIMS);
        check_ip_range_4_fused_for_bits::<6>(DIMS);

        // Also validate rotated `from_rotated_diff` inputs at all standard dimensions.
        for &dim in &[128_usize, 256, 768, 1024, 1536, 4096] {
            let q: Vec<f64> = (0..dim)
                .map(|i| (((i * 19 + 3) % 43) as f64 - 21.0) * 0.05)
                .collect();
            let c: Vec<f64> = (0..dim)
                .map(|i| (((i * 23 + 7) % 37) as f64 - 18.0) * 0.04)
                .collect();
            let q_rot = rotate(dim, &q).unwrap();
            let c_rot = rotate(dim, &c).unwrap();
            let diff_f32: Vec<f32> = q_rot
                .iter()
                .zip(&c_rot)
                .map(|(&qv, &cv)| (qv - cv) as f32)
                .collect();
            let bp4 = BitPlaneTables::<4>::from_rotated_diff(&q_rot, &c_rot)
                .unwrap()
                .unwrap();
            let words = bp4.words();
            let rows: [Vec<u64>; 4] = core::array::from_fn(|r| {
                deterministic_code_words(words, q_rot.len(), (r as u64 + 1) * 7919)
            });
            let got2 =
                ip_range_4_fused::<2>(&rows[0], &rows[1], &rows[2], &rows[3], &bp4.planes[1..3], 1);
            let got4 =
                ip_range_4_fused::<4>(&rows[0], &rows[1], &rows[2], &rows[3], &bp4.planes[0..4], 0);
            for r in 0..4 {
                let (exp2, _, _) = scalar_ip_and_dot_oracle(&diff_f32, 4, &rows[r], 1, 3);
                let (exp4, exp_dot, pop) = scalar_ip_and_dot_oracle(&diff_f32, 4, &rows[r], 0, 4);
                assert_eq!(got2[r], exp2);
                assert_eq!(got4[r], exp4);
                let got_dot = bp4.dot_from_ip(pop, got4[r]);
                assert!((got_dot - exp_dot).abs() <= 1e-11);
            }
        }
    }

    fn check_exrabitq_dot_4_oracle_for_bits<const BITS: usize, const EX_BITS: usize>(
        dims: &[usize],
    ) {
        for &dim in dims {
            let words = dim.div_ceil(64);
            let row_words = EX_BITS * words;
            let values: Vec<f32> = (0..dim)
                .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.125)
                .collect();
            let v_min = values.iter().copied().fold(f32::INFINITY, f32::min);
            let v_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);

            let mut bp = BitPlaneTables::<BITS>::empty();
            assert!(
                bp.fill_f32_slice_with_range(&values, v_min, v_max),
                "BITS={BITS} EX_BITS={EX_BITS} dim={dim} fill failed"
            );
            assert_eq!(bp.words(), words);

            let mut row_codes: Vec<Vec<u64>> = (0..4)
                .map(|r| {
                    let mut planes = Vec::with_capacity(row_words);
                    for b in 0..EX_BITS {
                        let plane_words = deterministic_code_words(
                            words,
                            dim,
                            (r as u64 + 1) * 4099 + (b as u64 + 1) * 131 + dim as u64,
                        );
                        planes.extend_from_slice(&plane_words);
                    }
                    planes
                })
                .collect();

            let (v_min_ref, delta_ref, q_quant_ref) = scalar_quantize_query_ref(&values, BITS);
            let weighted_plane_sum_ref: u64 = q_quant_ref.iter().map(|&q| u64::from(q)).sum();
            let c0_ref =
                -f64::from(v_min_ref) * (dim as f64) - delta_ref * (weighted_plane_sum_ref as f64);
            let plane_scale_ref = f64::from((1_u32 << EX_BITS) - 1);
            let base_c0_ref = c0_ref * plane_scale_ref;

            let mut wpops = [0_u32; 4];
            let mut oracle_dots = [0.0_f64; 4];
            let mut exact_dot_bits = [0_u64; 4];
            for r in 0..4 {
                let (exp_dot, exp_wpop) =
                    scalar_exrabitq_dot_oracle::<EX_BITS>(&values, BITS, &row_codes[r], words);
                let mut exp_ip = 0_u32;
                for (coord_idx, &q_u8) in q_quant_ref.iter().enumerate() {
                    let w_idx = coord_idx / 64;
                    let bit_idx = coord_idx % 64;
                    let mut ex_val = 0_u32;
                    for b in 0..EX_BITS {
                        let bit = ((row_codes[r][b * words + w_idx] >> bit_idx) & 1) as u32;
                        ex_val += bit << (EX_BITS - 1 - b);
                    }
                    exp_ip += ex_val * u32::from(q_u8);
                }
                oracle_dots[r] = exp_dot;
                wpops[r] = exp_wpop;
                exact_dot_bits[r] = (base_c0_ref
                    + (2.0 * f64::from(v_min_ref)) * f64::from(exp_wpop)
                    + (2.0 * delta_ref) * f64::from(exp_ip))
                .to_bits();
            }

            for extra_stride in [0_usize, 5] {
                let stride = row_words + extra_stride;
                let mut batch = vec![0xDEAD_BEEF_DEAD_BEEF_u64; 4 * stride];
                for r in 0..4 {
                    batch[r * stride..r * stride + row_words].copy_from_slice(&row_codes[r]);
                }
                let got4 = bp.exrabitq_dot_4::<EX_BITS>(&batch, stride, wpops);
                let gapped_buffers: [Vec<u64>; 4] = core::array::from_fn(|r| {
                    let prefix_gap = r * 7 + extra_stride + 1;
                    let suffix_gap = (3 - r) * 5 + 3;
                    let mut buf = vec![0xCAFE_BABE_DEAD_BEEF_u64; prefix_gap];
                    buf.extend_from_slice(&row_codes[r]);
                    buf.extend(std::iter::repeat_n(0xBAD0_F00D_1234_5678_u64, suffix_gap));
                    buf
                });
                let gapped_rows: [&[u64]; 4] = core::array::from_fn(|r| {
                    let prefix_gap = r * 7 + extra_stride + 1;
                    &gapped_buffers[r][prefix_gap..]
                });
                let got4_rows = bp.exrabitq_dot_4_rows::<EX_BITS>(gapped_rows, wpops);
                for r in 0..4 {
                    let got1 = bp.exrabitq_dot_1::<EX_BITS>(&row_codes[r], wpops[r]);
                    assert_eq!(
                        got4_rows[r].to_bits(),
                        got4[r].to_bits(),
                        "exrabitq_dot_4_rows vs dot_4 bit mismatch BITS={BITS} EX={EX_BITS} dim={dim} row={r}"
                    );
                    assert_eq!(
                        got4[r].to_bits(),
                        got1.to_bits(),
                        "exrabitq_dot_4 vs dot_1 bit mismatch BITS={BITS} EX={EX_BITS} dim={dim} row={r}"
                    );
                    assert_eq!(
                        got4[r].to_bits(),
                        exact_dot_bits[r],
                        "exrabitq_dot_4 bit-for-bit scalar ref mismatch BITS={BITS} EX={EX_BITS} dim={dim} row={r}"
                    );
                    assert_eq!(
                        got1.to_bits(),
                        exact_dot_bits[r],
                        "exrabitq_dot_1 bit-for-bit scalar ref mismatch BITS={BITS} EX={EX_BITS} dim={dim} row={r}"
                    );
                    assert!(
                        (got4[r] - oracle_dots[r]).abs() <= 1e-10,
                        "exrabitq_dot_4 vs scalar oracle mismatch BITS={BITS} EX={EX_BITS} dim={dim} row={r}: got={} oracle={}",
                        got4[r],
                        oracle_dots[r]
                    );
                }
            }

            // Deterministic ties: identical rows and distinct-coordinate ties on equal-value positions.
            row_codes[1] = row_codes[0].clone();
            row_codes[3] = row_codes[2].clone();
            let tie_wpops = [wpops[0], wpops[0], wpops[2], wpops[2]];
            let mut tie_batch = vec![0_u64; 4 * row_words];
            for r in 0..4 {
                tie_batch[r * row_words..(r + 1) * row_words].copy_from_slice(&row_codes[r]);
            }
            let tie4 = bp.exrabitq_dot_4::<EX_BITS>(&tie_batch, row_words, tie_wpops);
            assert_eq!(tie4[0].to_bits(), tie4[1].to_bits());
            assert_eq!(tie4[2].to_bits(), tie4[3].to_bits());

            // Zero-norm / flat query: constant zero query yields v_min == 0, delta == 0.
            let zero_vals = vec![0.0_f32; dim];
            let mut zero_bp = BitPlaneTables::<BITS>::empty();
            assert!(zero_bp.fill_f32_slice_with_range(&zero_vals, 0.0, 0.0));
            let zero_rows: [&[u64]; 4] = core::array::from_fn(|r| row_codes[r].as_slice());
            let zero4 = zero_bp.exrabitq_dot_4_rows::<EX_BITS>(zero_rows, wpops);
            for (r, &dot) in zero4.iter().enumerate() {
                let zero1 = zero_bp.exrabitq_dot_1::<EX_BITS>(&row_codes[r], wpops[r]);
                assert_eq!(dot.to_bits(), 0.0_f64.to_bits());
                assert_eq!(dot.to_bits(), zero1.to_bits());
            }

            if dim.is_multiple_of(4) {
                let flat_vals: Vec<f32> = (0..dim).map(|i| ((i % 2) as f32) * 0.5).collect();
                let mut flat_bp = BitPlaneTables::<BITS>::empty();
                assert!(flat_bp.fill_f32_slice_with_range(&flat_vals, 0.0, 0.5));
                let mut distinct_a = vec![0_u64; row_words];
                let mut distinct_b = vec![0_u64; row_words];
                for coord in (0..dim).step_by(4) {
                    let shifted = coord + 2;
                    for b in 0..EX_BITS {
                        distinct_a[b * words + coord / 64] |= 1_u64 << (coord % 64);
                        distinct_b[b * words + shifted / 64] |= 1_u64 << (shifted % 64);
                    }
                }
                let (_, wpop_a) =
                    scalar_exrabitq_dot_oracle::<EX_BITS>(&flat_vals, BITS, &distinct_a, words);
                let (_, wpop_b) =
                    scalar_exrabitq_dot_oracle::<EX_BITS>(&flat_vals, BITS, &distinct_b, words);
                assert_eq!(wpop_a, wpop_b);
                let mut distinct_batch = Vec::with_capacity(4 * row_words);
                distinct_batch.extend_from_slice(&distinct_a);
                distinct_batch.extend_from_slice(&distinct_b);
                distinct_batch.extend_from_slice(&distinct_a);
                distinct_batch.extend_from_slice(&distinct_b);
                let distinct4 = flat_bp.exrabitq_dot_4::<EX_BITS>(
                    &distinct_batch,
                    row_words,
                    [wpop_a, wpop_b, wpop_a, wpop_b],
                );
                assert!(
                    distinct4
                        .windows(2)
                        .all(|w| w[0].to_bits() == w[1].to_bits())
                );
            }
        }
    }

    #[test]
    fn exrabitq_dot_4_parity_across_standard_and_tail_dimensions() {
        const DIMS: &[usize] = &[
            64, 65, 96, 128, 130, 256, 300, 500, 512, 700, 768, 1024, 1536, 4096,
        ];
        check_exrabitq_dot_4_oracle_for_bits::<2, 2>(DIMS);
        check_exrabitq_dot_4_oracle_for_bits::<2, 4>(DIMS);
        check_exrabitq_dot_4_oracle_for_bits::<4, 2>(DIMS);
        check_exrabitq_dot_4_oracle_for_bits::<4, 4>(DIMS);
        check_exrabitq_dot_4_oracle_for_bits::<5, 2>(DIMS);
        check_exrabitq_dot_4_oracle_for_bits::<5, 4>(DIMS);
        check_exrabitq_dot_4_oracle_for_bits::<6, 2>(DIMS);
        check_exrabitq_dot_4_oracle_for_bits::<6, 4>(DIMS);
    }

    #[test]
    #[should_panic]
    fn exrabitq_dot_4_rows_panics_on_short_row_slice() {
        let values = vec![0.25_f32; 128];
        let mut bp4 = BitPlaneTables::<4>::empty();
        assert!(bp4.fill_f32_slice_with_range(&values, -0.5, 0.5));
        let full = vec![0_u64; 2 * bp4.words()];
        let short = vec![0_u64; 2 * bp4.words() - 1];
        let _ = bp4.exrabitq_dot_4_rows::<2>([&full, &full, &short, &full], [0; 4]);
    }

    #[test]
    #[ignore = "microbenchmark: run with `cargo test -p s3v-index --release rabitq_ip_range_4_fused_and_exrabitq_dot_4_microbench -- --ignored --nocapture`"]
    fn rabitq_ip_range_4_fused_and_exrabitq_dot_4_microbench() {
        const BENCH_DIMS: &[usize] = &[128, 256, 768, 1024, 1536, 4096];
        const NUM_VECTORS: usize = 4096; // 1024 groups of 4 rows
        const ITERS: usize = 200;

        println!(
            "{:<6} {:<6} {:<16} {:<14} {:<14}",
            "dim", "words", "kernel", "ns/vec", "Mvec/s"
        );
        for &dim in BENCH_DIMS {
            let words = dim.div_ceil(64);
            let values: Vec<f32> = (0..dim)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.125)
                .collect();
            let v_min = values.iter().copied().fold(f32::INFINITY, f32::min);
            let v_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut bp4 = BitPlaneTables::<4>::empty();
            assert!(bp4.fill_f32_slice_with_range(&values, v_min, v_max));

            let single_codes: Vec<Vec<u64>> = (0..NUM_VECTORS)
                .map(|r| deterministic_code_words(words, dim, r as u64 + 1))
                .collect();

            // Benchmark ip_range_4_fused::<2>
            let mut acc_u64 = 0_u64;
            let start_ip2 = std::time::Instant::now();
            for _ in 0..ITERS {
                for chunk in single_codes.chunks_exact(4) {
                    let ips = ip_range_4_fused::<2>(
                        std::hint::black_box(&chunk[0]),
                        std::hint::black_box(&chunk[1]),
                        std::hint::black_box(&chunk[2]),
                        std::hint::black_box(&chunk[3]),
                        std::hint::black_box(&bp4.planes[2..4]),
                        2,
                    );
                    acc_u64 = acc_u64.wrapping_add(
                        u64::from(ips[0])
                            + u64::from(ips[1])
                            + u64::from(ips[2])
                            + u64::from(ips[3]),
                    );
                }
            }
            let elapsed_ip2 = start_ip2.elapsed();
            std::hint::black_box(acc_u64);
            let total_vecs = (NUM_VECTORS * ITERS) as f64;
            let ns_ip2 = elapsed_ip2.as_nanos() as f64 / total_vecs;
            let mvecs_ip2 = total_vecs / elapsed_ip2.as_secs_f64() / 1e6;
            println!(
                "{dim:<6} {words:<6} {:<16} {ns_ip2:<14.2} {mvecs_ip2:<14.2}",
                "ip_range_4<2>"
            );

            // Benchmark ip_range_4_fused::<4>
            let mut acc_u64 = 0_u64;
            let start_ip4 = std::time::Instant::now();
            for _ in 0..ITERS {
                for chunk in single_codes.chunks_exact(4) {
                    let ips = ip_range_4_fused::<4>(
                        std::hint::black_box(&chunk[0]),
                        std::hint::black_box(&chunk[1]),
                        std::hint::black_box(&chunk[2]),
                        std::hint::black_box(&chunk[3]),
                        std::hint::black_box(&bp4.planes[0..4]),
                        0,
                    );
                    acc_u64 = acc_u64.wrapping_add(
                        u64::from(ips[0])
                            + u64::from(ips[1])
                            + u64::from(ips[2])
                            + u64::from(ips[3]),
                    );
                }
            }
            let elapsed_ip4 = start_ip4.elapsed();
            std::hint::black_box(acc_u64);
            let ns_ip4 = elapsed_ip4.as_nanos() as f64 / total_vecs;
            let mvecs_ip4 = total_vecs / elapsed_ip4.as_secs_f64() / 1e6;
            println!(
                "{dim:<6} {words:<6} {:<16} {ns_ip4:<14.2} {mvecs_ip4:<14.2}",
                "ip_range_4<4>"
            );

            // Benchmark exrabitq_dot_4::<2> and exrabitq_dot_4::<4>
            for ex_bits in [2_usize, 4_usize] {
                let row_words = ex_bits * words;
                let batch_codes: Vec<u64> = (0..NUM_VECTORS * row_words)
                    .map(|idx| deterministic_code_words(1, 64, idx as u64 + 1)[0])
                    .collect();
                let wpops: Vec<[u32; 4]> = (0..NUM_VECTORS / 4)
                    .map(|g| [((g * 4) as u32) & 0xff; 4])
                    .collect();
                let mut acc_f64 = 0.0_f64;
                let start_ex = std::time::Instant::now();
                for _ in 0..ITERS {
                    for (g, wpop) in wpops.iter().enumerate() {
                        let slice = &batch_codes[g * 4 * row_words..(g + 1) * 4 * row_words];
                        let dots = if ex_bits == 2 {
                            bp4.exrabitq_dot_4::<2>(
                                std::hint::black_box(slice),
                                row_words,
                                std::hint::black_box(*wpop),
                            )
                        } else {
                            bp4.exrabitq_dot_4::<4>(
                                std::hint::black_box(slice),
                                row_words,
                                std::hint::black_box(*wpop),
                            )
                        };
                        acc_f64 += dots[0] + dots[1] + dots[2] + dots[3];
                    }
                }
                let elapsed_ex = start_ex.elapsed();
                std::hint::black_box(acc_f64);
                let ns_ex = elapsed_ex.as_nanos() as f64 / total_vecs;
                let mvecs_ex = total_vecs / elapsed_ex.as_secs_f64() / 1e6;
                println!(
                    "{dim:<6} {words:<6} {:<16} {ns_ex:<14.2} {mvecs_ex:<14.2}",
                    format!("exrabitq_4<{ex_bits}>")
                );
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with `cargo test -p s3v-index --release rabitq_batch7_track3_microbench -- --ignored --nocapture`"]
    fn rabitq_batch7_track3_microbench() {
        const BENCH_DIMS: &[usize] = &[128, 256, 768, 1536, 4096];
        const NUM_VECTORS: usize = 4096; // 1024 groups of 4 rows
        const ITERS: usize = 400;

        fn bench_for_bits<const BITS: usize>() {
            println!("=== BITS={BITS} ===");
            println!(
                "{:<6} {:<6} {:<20} {:<12} {:<12}",
                "dim", "words", "kernel", "ns/call", "ns/vec"
            );
            for &dim in BENCH_DIMS {
                let words = dim.div_ceil(64);
                let values: Vec<f32> = (0..dim)
                    .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.125)
                    .collect();
                let v_min = values.iter().copied().fold(f32::INFINITY, f32::min);
                let v_max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut bp = BitPlaneTables::<BITS>::empty();
                assert!(bp.fill_f32_slice_with_range(&values, v_min, v_max));

                let single_codes: Vec<Vec<u64>> = (0..NUM_VECTORS)
                    .map(|r| deterministic_code_words(words, dim, r as u64 + 1))
                    .collect();

                let total_vecs = (NUM_VECTORS * ITERS) as f64;
                let total_calls_4 = ((NUM_VECTORS / 4) * ITERS) as f64;

                // 1. ip_range(0..BITS)
                let mut acc_u64 = 0_u64;
                for c in &single_codes {
                    acc_u64 = acc_u64.wrapping_add(u64::from(bp.ip_range(c, 0, BITS)));
                }
                let start = std::time::Instant::now();
                for _ in 0..ITERS {
                    for c in &single_codes {
                        let ip = bp.ip_range(std::hint::black_box(c), 0, BITS);
                        acc_u64 = acc_u64.wrapping_add(u64::from(ip));
                    }
                }
                let elapsed = start.elapsed();
                std::hint::black_box(acc_u64);
                let ns_call = elapsed.as_nanos() as f64 / total_vecs;
                println!(
                    "{dim:<6} {words:<6} {:<20} {ns_call:<12.2} {ns_call:<12.2}",
                    format!("ip_range(0..{BITS})")
                );

                // 2. ip_range_4(0..BITS)
                let mut acc_u64 = 0_u64;
                for chunk in single_codes.chunks_exact(4) {
                    let ips = bp.ip_range_4(&chunk[0], &chunk[1], &chunk[2], &chunk[3], 0, BITS);
                    acc_u64 = acc_u64.wrapping_add(u64::from(ips[0]));
                }
                let start = std::time::Instant::now();
                for _ in 0..ITERS {
                    for chunk in single_codes.chunks_exact(4) {
                        let ips = bp.ip_range_4(
                            std::hint::black_box(&chunk[0]),
                            std::hint::black_box(&chunk[1]),
                            std::hint::black_box(&chunk[2]),
                            std::hint::black_box(&chunk[3]),
                            0,
                            BITS,
                        );
                        acc_u64 = acc_u64.wrapping_add(
                            u64::from(ips[0])
                                + u64::from(ips[1])
                                + u64::from(ips[2])
                                + u64::from(ips[3]),
                        );
                    }
                }
                let elapsed = start.elapsed();
                std::hint::black_box(acc_u64);
                let ns_call = elapsed.as_nanos() as f64 / total_calls_4;
                let ns_vec = elapsed.as_nanos() as f64 / total_vecs;
                println!(
                    "{dim:<6} {words:<6} {:<20} {ns_call:<12.2} {ns_vec:<12.2}",
                    format!("ip_range_4(0..{BITS})")
                );

                // 3. exrabitq_dot_4::<EX_BITS> & exrabitq_dot_1::<EX_BITS>
                for ex_bits in [2_usize, 4_usize] {
                    let row_words = ex_bits * words;
                    let batch_codes: Vec<u64> = (0..NUM_VECTORS * row_words)
                        .map(|idx| deterministic_code_words(1, 64, idx as u64 + 1)[0])
                        .collect();
                    let wpops: Vec<[u32; 4]> = (0..NUM_VECTORS / 4)
                        .map(|g| [((g * 4) as u32) & 0xff; 4])
                        .collect();

                    // exrabitq_dot_4
                    let mut acc_f64 = 0.0_f64;
                    for (g, wpop) in wpops.iter().enumerate() {
                        let slice = &batch_codes[g * 4 * row_words..(g + 1) * 4 * row_words];
                        let dots = if ex_bits == 2 {
                            bp.exrabitq_dot_4::<2>(slice, row_words, *wpop)
                        } else {
                            bp.exrabitq_dot_4::<4>(slice, row_words, *wpop)
                        };
                        acc_f64 += dots[0];
                    }
                    let start = std::time::Instant::now();
                    for _ in 0..ITERS {
                        for (g, wpop) in wpops.iter().enumerate() {
                            let slice = &batch_codes[g * 4 * row_words..(g + 1) * 4 * row_words];
                            let dots = if ex_bits == 2 {
                                bp.exrabitq_dot_4::<2>(
                                    std::hint::black_box(slice),
                                    row_words,
                                    std::hint::black_box(*wpop),
                                )
                            } else {
                                bp.exrabitq_dot_4::<4>(
                                    std::hint::black_box(slice),
                                    row_words,
                                    std::hint::black_box(*wpop),
                                )
                            };
                            acc_f64 += dots[0] + dots[1] + dots[2] + dots[3];
                        }
                    }
                    let elapsed = start.elapsed();
                    std::hint::black_box(acc_f64);
                    let ns_call = elapsed.as_nanos() as f64 / total_calls_4;
                    let ns_vec = elapsed.as_nanos() as f64 / total_vecs;
                    println!(
                        "{dim:<6} {words:<6} {:<20} {ns_call:<12.2} {ns_vec:<12.2}",
                        format!("exrabitq_dot_4<{ex_bits}>")
                    );

                    // exrabitq_dot_1
                    let mut acc_f64 = 0.0_f64;
                    for r in 0..NUM_VECTORS {
                        let row = &batch_codes[r * row_words..(r + 1) * row_words];
                        let wpop = ((r as u32) & 0xff) + 1;
                        acc_f64 += if ex_bits == 2 {
                            bp.exrabitq_dot_1::<2>(row, wpop)
                        } else {
                            bp.exrabitq_dot_1::<4>(row, wpop)
                        };
                    }
                    let start = std::time::Instant::now();
                    for _ in 0..ITERS {
                        for r in 0..NUM_VECTORS {
                            let row = &batch_codes[r * row_words..(r + 1) * row_words];
                            let wpop = ((r as u32) & 0xff) + 1;
                            let dot = if ex_bits == 2 {
                                bp.exrabitq_dot_1::<2>(
                                    std::hint::black_box(row),
                                    std::hint::black_box(wpop),
                                )
                            } else {
                                bp.exrabitq_dot_1::<4>(
                                    std::hint::black_box(row),
                                    std::hint::black_box(wpop),
                                )
                            };
                            acc_f64 += dot;
                        }
                    }
                    let elapsed = start.elapsed();
                    std::hint::black_box(acc_f64);
                    let ns_call = elapsed.as_nanos() as f64 / total_vecs;
                    println!(
                        "{dim:<6} {words:<6} {:<20} {ns_call:<12.2} {ns_call:<12.2}",
                        format!("exrabitq_dot_1<{ex_bits}>")
                    );
                }
            }
        }

        bench_for_bits::<4>();
        bench_for_bits::<6>();
    }
}
