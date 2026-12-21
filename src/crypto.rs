//! Versioned, chunk-authenticated envelope encryption.
use crate::{
    Error, Result,
    model::{IndexId, MAX_BATCH_BYTES},
};
use aes_gcm::{
    Aes256Gcm, KeyInit, Nonce,
    aead::{Aead, AeadInOut, Payload, inout::InOutBuf},
};
use async_trait::async_trait;
use aws_lc_rs::kem::{Ciphertext, DecapsulationKey, EncapsulationKey, ML_KEM_1024};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use bytes::Bytes;
use hmac::{Hmac, Mac};
use lru::LruCache;
use s3v_format::layout::ScopedContext;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore};
use zeroize::Zeroizing;

mod object_store;

pub const FORMAT_VERSION: u32 = 1;
pub const ENVELOPE_ALG_AES256_GCM_V1: u16 = 1;
pub const ENVELOPE_ALG_HYBRID_MLKEM1024_AES256_GCM_V1: u16 = 2;
pub const CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum EnvelopeAlgorithm {
    Aes256GcmV1 = ENVELOPE_ALG_AES256_GCM_V1,
    HybridMlKem1024Aes256GcmV1 = ENVELOPE_ALG_HYBRID_MLKEM1024_AES256_GCM_V1,
}

impl EnvelopeAlgorithm {
    pub fn from_u16(raw: u16) -> Result<Self> {
        match raw {
            ENVELOPE_ALG_AES256_GCM_V1 => Ok(Self::Aes256GcmV1),
            ENVELOPE_ALG_HYBRID_MLKEM1024_AES256_GCM_V1 => Ok(Self::HybridMlKem1024Aes256GcmV1),
            _ => Err(corrupt("unsupported encrypted algorithm")),
        }
    }
}
/// Classifies range-decryption errors so cached-ciphertext eviction only triggers
/// on confirmed local ciphertext corruption, never on caller bounds or KEK/KMS failures.
#[derive(Debug)]
pub(crate) enum ClassifiedRangeError {
    CiphertextCorrupt(Error),
    Other(Error),
}

impl ClassifiedRangeError {
    pub(crate) fn into_error(self) -> Error {
        match self {
            Self::CiphertextCorrupt(err) | Self::Other(err) => err,
        }
    }

    fn from_ciphertext_io(err: Error) -> Self {
        if matches!(err, Error::Corrupt(_)) {
            Self::CiphertextCorrupt(err)
        } else {
            Self::Other(err)
        }
    }
}

pub const MAX_ENCRYPTED_BYTES: usize = MAX_BATCH_BYTES + 8192;
const SMALL_PAYLOAD_INLINE_BYTES: usize = 16 * 1024;
const HEADER_PREFIX_FAST_BYTES: u64 = 4096;
const HEADER_PLUS_CHUNK0_PREFETCH_BYTES: u64 = 72 * 1024;
const MAX_COALESCED_CIPHER_SPAN_BYTES: u64 = 2 * 1024 * 1024;
pub(crate) const DEFAULT_MAX_COALESCE_GAP_BYTES: u64 = 128 * 1024;
pub const DEFAULT_PHYSICAL_READ_RTT_MS: u32 = 20;
pub const DEFAULT_PHYSICAL_READ_BANDWIDTH_MIB_PER_S: u32 = 250;
pub const DEFAULT_PHYSICAL_READ_DECRYPT_MIB_PER_S: u32 = 1000;
pub const DEFAULT_MAX_FULL_OBJECT_READ_BYTES: u64 = MAX_COALESCED_CIPHER_SPAN_BYTES;
const FIXED_HEADER: usize = 64;
const DIRECTORY_BYTES: usize = 16;
const MAX_CHUNKS: usize = MAX_BATCH_BYTES / CHUNK_BYTES;
const MAX_KEY_ID: usize = 128;
const MAX_WRAPPED_KEY: usize = 6144;
const MAX_CONTEXT: usize = 128 + 128 + 1024 + 6;
const TAG_BYTES: usize = 16;
const MAGIC: &[u8; 4] = b"S3SE";

/// Secret material deliberately has no Debug or serialization implementation.
pub struct SecretKey(Zeroizing<[u8; 32]>);
impl SecretKey {
    pub fn new(bytes: [u8; 32]) -> Self {
        Self(Zeroizing::new(bytes))
    }
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}
#[derive(Clone, PartialEq, Eq)]
pub struct WrappedKey {
    pub key_id: String,
    pub bytes: Vec<u8>,
}
pub struct DataKey {
    pub plaintext: SecretKey,
    pub wrapped: WrappedKey,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyContext {
    pub index: IndexId,
    pub object_key: String,
}
impl KeyContext {
    pub fn validate(&self) -> Result<()> {
        s3v_format::layout::validate_encryption_object_key(&self.index, &self.object_key)
            .map_err(Error::from)
    }
}
pub type TenantChangeHook = Arc<dyn Fn(&str) + Send + Sync>;

#[async_trait]
pub trait KeyManager: Send + Sync {
    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey>;
    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey>;

    /// Envelope algorithm identifier stamped into new `S3SE` headers.
    ///
    /// Callers generating new envelopes must use [`Self::generate_data_key_for_envelope`]
    /// rather than pairing this method with [`Self::generate_data_key`] separately. Any
    /// [`KeyManager`] implementation whose active algorithm can change dynamically (e.g.,
    /// hot reload, key rotation, or multi-tenant lookup) MUST override
    /// [`Self::generate_data_key_for_envelope`] atomically under a consistent snapshot of
    /// `(alg_id, data_key)` rather than relying on the default two-step trait
    /// implementation.
    fn envelope_algorithm(&self) -> EnvelopeAlgorithm {
        EnvelopeAlgorithm::Aes256GcmV1
    }

    /// Generate a data key paired with the envelope algorithm that wrapped it.
    ///
    /// The default two-step trait implementation calls [`Self::generate_data_key`]
    /// followed by [`Self::envelope_algorithm`], which is only safe when the active
    /// algorithm is static for the lifetime of `self`. Any [`KeyManager`] implementation
    /// whose active algorithm can change dynamically (e.g., hot reload, key rotation, or
    /// multi-tenant lookup) MUST override this method atomically under a consistent
    /// snapshot of `(alg_id, data_key)` rather than relying on the default two-step
    /// trait implementation.
    async fn generate_data_key_for_envelope(
        &self,
        context: &KeyContext,
    ) -> Result<(DataKey, EnvelopeAlgorithm)> {
        Ok((
            self.generate_data_key(context).await?,
            self.envelope_algorithm(),
        ))
    }

    /// Unwrap a data key while enforcing that `algorithm` is authorized for the key.
    async fn unwrap_data_key_for_algorithm(
        &self,
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        if algorithm != self.envelope_algorithm() {
            return Err(corrupt("envelope algorithm mismatch"));
        }
        self.unwrap_data_key(context, wrapped).await
    }

    /// Monotonic epoch bumped on reload/rotation so callers invalidate cached DEKs.
    fn unwrap_epoch(&self) -> u64 {
        0
    }

    /// Maximum concurrent key-manager operations safely admitted right now.
    fn max_concurrent_operations(&self) -> usize {
        usize::MAX
    }
}

#[async_trait]
pub trait TenantKeyProvider: KeyManager + Send + Sync {
    async fn manager(&self, tenant: &str) -> Result<Arc<dyn KeyManager>>;

    fn set_eviction_hook(&self, _hook: TenantChangeHook) {}
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkInfo {
    /// Byte offset relative to the ciphertext body, after the header.
    pub offset: u32,
    pub ciphertext_bytes: u32,
    pub plaintext_bytes: u32,
    pub compressed: bool,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvelopeInfo {
    pub format_version: u32,
    pub algorithm: EnvelopeAlgorithm,
    pub plaintext_bytes: u64,
    pub chunk_size: u32,
    pub index: IndexId,
    pub object_key: String,
    pub key_id: String,
    pub header_bytes: u32,
    pub chunks: Vec<ChunkInfo>,
}
struct Parsed<'a> {
    info: EnvelopeInfo,
    wrapped: WrappedKey,
    header: &'a [u8],
    body: &'a [u8],
}
fn corrupt(message: &'static str) -> Error {
    Error::Corrupt(message.into())
}
fn key_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_KEY_ID
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/._-:".contains(&b))
}
fn validate_wrapped(wrapped: &WrappedKey) -> Result<()> {
    if !key_id(&wrapped.key_id) || wrapped.bytes.is_empty() || wrapped.bytes.len() > MAX_WRAPPED_KEY
    {
        return Err(corrupt("invalid wrapped key descriptor"));
    }
    Ok(())
}
fn context_bytes(context: &KeyContext) -> Result<Vec<u8>> {
    context.validate()?;
    let mut bytes = Vec::new();
    for part in [
        &context.index.tenant,
        &context.index.index,
        &context.object_key,
    ] {
        let len = u16::try_from(part.len()).map_err(|_| corrupt("encryption identity size"))?;
        bytes.extend_from_slice(&len.to_le_bytes());
        bytes.extend_from_slice(part.as_bytes());
    }
    if bytes.len() > MAX_CONTEXT {
        return Err(corrupt("encryption identity size"));
    }
    Ok(bytes)
}
struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| corrupt("envelope offset overflow"))?;
        let value = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| corrupt("truncated encrypted envelope"))?;
        self.position = end;
        Ok(value)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(
            self.take(2)?
                .try_into()
                .map_err(|_| corrupt("envelope integer"))?,
        ))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| corrupt("envelope integer"))?,
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| corrupt("envelope integer"))?,
        ))
    }
}
fn decode_context(bytes: &[u8]) -> Result<KeyContext> {
    let mut reader = Reader { bytes, position: 0 };
    let mut parts = Vec::with_capacity(3);
    for _ in 0..3 {
        let length = reader.u16()? as usize;
        let value = std::str::from_utf8(reader.take(length)?)
            .map_err(|_| corrupt("encryption identity encoding"))?;
        parts.push(value.to_owned());
    }
    if reader.position != bytes.len() {
        return Err(corrupt("encryption identity trailing bytes"));
    }
    let context = KeyContext {
        index: IndexId {
            tenant: parts[0].clone(),
            index: parts[1].clone(),
        },
        object_key: parts[2].clone(),
    };
    context
        .validate()
        .map_err(|_| corrupt("invalid encrypted logical identity"))?;
    Ok(context)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    FullObject,
    HeaderOnlyExact,
    HeaderPrefix,
}

fn parse(encoded: &[u8]) -> Result<Parsed<'_>> {
    parse_inner(encoded, ParseMode::FullObject)
}

fn parse_header_prefix(prefix: &[u8]) -> Result<Parsed<'_>> {
    parse_inner(prefix, ParseMode::HeaderPrefix)
}

fn peek_envelope_header_bytes(prefix: &[u8]) -> Result<usize> {
    if prefix.len() < FIXED_HEADER {
        return Err(corrupt("truncated encrypted envelope header"));
    }
    if prefix.len() > MAX_ENCRYPTED_BYTES {
        return Err(corrupt("encrypted envelope size"));
    }
    let mut reader = Reader {
        bytes: prefix,
        position: 0,
    };
    if reader.take(4)? != MAGIC || reader.u32()? != FORMAT_VERSION {
        return Err(corrupt("unsupported encrypted envelope version"));
    }
    let _alg = EnvelopeAlgorithm::from_u16(reader.u16()?)?;
    if reader.u16()? != 0 {
        return Err(corrupt("unsupported encrypted flags"));
    }
    let header_bytes = reader.u32()? as usize;
    let plain_bytes = reader.u64()?;
    let chunk_size = reader.u32()?;
    let count = reader.u32()? as usize;
    reader.take(8)?; // Nonce prefix authenticated as part of the header.
    let key_len = reader.u16()? as usize;
    let wrapped_len = reader.u16()? as usize;
    let context_len = reader.u16()? as usize;
    if reader.u16()? as usize != DIRECTORY_BYTES || reader.take(16)?.iter().any(|b| *b != 0) {
        return Err(corrupt("encrypted header reserved fields"));
    }
    if plain_bytes > MAX_BATCH_BYTES as u64
        || chunk_size != CHUNK_BYTES as u32
        || count == 0
        || count > MAX_CHUNKS
        || count != (plain_bytes as usize).div_ceil(CHUNK_BYTES).max(1)
        || !(1..=MAX_KEY_ID).contains(&key_len)
        || !(1..=MAX_WRAPPED_KEY).contains(&wrapped_len)
        || !(1..=MAX_CONTEXT).contains(&context_len)
    {
        return Err(corrupt("encrypted envelope bounds"));
    }
    let dir_bytes = count
        .checked_mul(DIRECTORY_BYTES)
        .ok_or_else(|| corrupt("encrypted header length overflow"))?;
    let expected_header = FIXED_HEADER
        .checked_add(key_len)
        .and_then(|v| v.checked_add(wrapped_len))
        .and_then(|v| v.checked_add(context_len))
        .and_then(|v| v.checked_add(dir_bytes))
        .ok_or_else(|| corrupt("encrypted header length overflow"))?;
    if header_bytes != expected_header || expected_header > MAX_ENCRYPTED_BYTES {
        return Err(corrupt("encrypted header length"));
    }
    Ok(expected_header)
}

fn parse_inner(encoded: &[u8], mode: ParseMode) -> Result<Parsed<'_>> {
    if encoded.len() < FIXED_HEADER || encoded.len() > MAX_ENCRYPTED_BYTES {
        return Err(corrupt("encrypted envelope size"));
    }
    let expected_header = peek_envelope_header_bytes(encoded)?;
    if expected_header > encoded.len() {
        return Err(corrupt("truncated encrypted envelope header"));
    }
    let mut reader = Reader {
        bytes: encoded,
        position: 8,
    };
    let algorithm = EnvelopeAlgorithm::from_u16(reader.u16()?)?;
    reader.take(2)?; // flags already validated in peek_envelope_header_bytes
    let header_bytes = reader.u32()?;
    let plain_bytes = reader.u64()?;
    let chunk_size = reader.u32()?;
    let count = reader.u32()? as usize;
    reader.take(8)?; // Nonce prefix authenticated as part of the header.
    let key_len = reader.u16()? as usize;
    let wrapped_len = reader.u16()? as usize;
    let context_len = reader.u16()? as usize;
    reader.take(18)?; // directory entry size + 16 reserved bytes already validated
    let key = std::str::from_utf8(reader.take(key_len)?)
        .map_err(|_| corrupt("key identifier encoding"))?
        .to_owned();
    let wrapped = WrappedKey {
        key_id: key.clone(),
        bytes: reader.take(wrapped_len)?.to_vec(),
    };
    validate_wrapped(&wrapped)?;
    let context = decode_context(reader.take(context_len)?)?;
    let mut chunks = Vec::with_capacity(count);
    let mut offset = 0usize;
    for position in 0..count {
        let chunk_offset = reader.u32()?;
        let cipher_len = reader.u32()? as usize;
        let plaintext_len = reader.u32()? as usize;
        let codec = reader.take(1)?[0];
        if reader.take(3)?.iter().any(|b| *b != 0) {
            return Err(corrupt("chunk reserved fields"));
        }
        let expected_plain = (plain_bytes as usize)
            .saturating_sub(position * CHUNK_BYTES)
            .min(CHUNK_BYTES);
        if chunk_offset as usize != offset
            || plaintext_len != expected_plain
            || !(TAG_BYTES..=CHUNK_BYTES + TAG_BYTES).contains(&cipher_len)
            || match codec {
                0 => cipher_len != plaintext_len + TAG_BYTES,
                1 => {
                    plaintext_len == 0
                        || cipher_len <= TAG_BYTES
                        || cipher_len - TAG_BYTES >= plaintext_len
                }
                _ => true,
            }
        {
            return Err(corrupt("encrypted chunk directory"));
        }
        offset = offset
            .checked_add(cipher_len)
            .ok_or_else(|| corrupt("ciphertext length overflow"))?;
        chunks.push(ChunkInfo {
            offset: chunk_offset,
            ciphertext_bytes: cipher_len as u32,
            plaintext_bytes: plaintext_len as u32,
            compressed: codec == 1,
        });
    }
    let total_encoded = expected_header
        .checked_add(offset)
        .ok_or_else(|| corrupt("ciphertext length overflow"))?;
    if total_encoded > MAX_ENCRYPTED_BYTES {
        return Err(corrupt("encrypted output bound"));
    }
    let length_ok = match mode {
        ParseMode::FullObject => encoded.len() - expected_header == offset,
        ParseMode::HeaderOnlyExact => encoded.len() == expected_header,
        ParseMode::HeaderPrefix => encoded.len() >= expected_header,
    };
    if reader.position != expected_header || !length_ok {
        return Err(corrupt("encrypted body length"));
    }
    Ok(Parsed {
        info: EnvelopeInfo {
            format_version: FORMAT_VERSION,
            algorithm,
            plaintext_bytes: plain_bytes,
            chunk_size,
            index: context.index,
            object_key: context.object_key,
            key_id: key,
            header_bytes,
            chunks,
        },
        wrapped,
        header: &encoded[..expected_header],
        body: &encoded[expected_header..],
    })
}

/// Structural inspection only; key identifiers and directories are not authenticated
/// until decryption succeeds. Malformed structures fail before key-manager calls.
pub fn inspect_envelope(encoded: &[u8]) -> Result<EnvelopeInfo> {
    Ok(parse(encoded)?.info)
}

/// Parse an `S3SE` envelope header from either a full encoded object or any prefix
/// of at least `header_bytes` bytes. Structural only; authentication happens when
/// chunks are decrypted with the header bound as AAD.
pub fn parse_envelope_header_prefix(prefix: &[u8]) -> Result<EnvelopeInfo> {
    Ok(parse_header_prefix(prefix)?.info)
}

/// Computes the SHA-256 digest of the `S3SE` header prefix of an already-authenticated
/// encoded envelope object, for binding subsequent range-read headers before key lookup.
pub(crate) fn envelope_header_sha256(encoded: &[u8]) -> Option<[u8; 32]> {
    let info = parse_envelope_header_prefix(encoded).ok()?;
    let header_len = usize::try_from(info.header_bytes).ok()?;
    let header = encoded.get(..header_len)?;
    Some(Sha256::digest(header).into())
}

/// Overflow-safe mapping from a plaintext byte range `[start..end)` to the covering
/// `(chunk_index, ciphertext_object_byte_range)` pairs in an `S3SE` object.
///
/// An empty in-bounds range returns an empty `Vec`. Out-of-bounds, inverted, or
/// inconsistent chunk metadata fail closed with `Error::Corrupt`.
pub fn chunk_byte_ranges_for_plaintext(
    info: &EnvelopeInfo,
    range: std::ops::Range<u64>,
) -> Result<Vec<(usize, std::ops::Range<u64>)>> {
    if range.start > range.end {
        return Err(corrupt("invalid plaintext byte range"));
    }
    if range.end > info.plaintext_bytes {
        return Err(corrupt("plaintext byte range out of bounds"));
    }
    if info.chunk_size != CHUNK_BYTES as u32 {
        return Err(corrupt("invalid envelope chunk size"));
    }
    if range.start == range.end {
        return Ok(Vec::new());
    }
    let header_bytes = u64::from(info.header_bytes);
    let mut plain_start = 0_u64;
    let mut covering = Vec::new();
    for (chunk_idx, chunk) in info.chunks.iter().enumerate() {
        if (chunk.ciphertext_bytes as usize) < TAG_BYTES {
            return Err(corrupt("encrypted chunk directory"));
        }
        let plain_end = plain_start
            .checked_add(u64::from(chunk.plaintext_bytes))
            .ok_or_else(|| corrupt("plaintext chunk offset overflow"))?;
        if plain_end > range.start && plain_start < range.end {
            let cipher_start = header_bytes
                .checked_add(u64::from(chunk.offset))
                .ok_or_else(|| corrupt("ciphertext chunk start overflow"))?;
            let cipher_end = cipher_start
                .checked_add(u64::from(chunk.ciphertext_bytes))
                .ok_or_else(|| corrupt("ciphertext chunk end overflow"))?;
            covering.push((chunk_idx, cipher_start..cipher_end));
        }
        plain_start = plain_end;
    }
    if plain_start != info.plaintext_bytes || covering.is_empty() {
        return Err(corrupt("envelope chunk plaintext total mismatch"));
    }
    Ok(covering)
}

/// Persist only inside authenticated metadata. No plaintext or unwrapped key is
/// stored. The recipe MAC is checked before reuse of any object chunk nonce.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DurableCiphertextRecipe {
    format_version: u32,
    reproduction_policy: String,
    header: String,
    plaintext_sha256: String,
    plaintext_bytes: u64,
    encoded_sha256: String,
    encoded_bytes: u64,
    authentication: String,
    frames_sha256: String,
}
impl DurableCiphertextRecipe {
    fn decoded_header(&self) -> Result<Vec<u8>> {
        if self.header.len() > 8192usize.div_ceil(3) * 4 {
            return Err(corrupt("recipe header size"));
        }
        let header = STANDARD
            .decode(&self.header)
            .map_err(|_| corrupt("recipe header encoding"))?;
        if header.len() > 8192 || STANDARD.encode(&header) != self.header {
            return Err(corrupt("recipe header size or encoding"));
        }
        Ok(header)
    }
    pub fn validate(&self) -> Result<()> {
        let hash = |s: &str| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        };
        if self.format_version != 1
            || self.reproduction_policy != "zstd-0.13.3-level3-or-raw-v1"
            || !hash(&self.plaintext_sha256)
            || !hash(&self.encoded_sha256)
            || !hash(&self.frames_sha256)
            || self.plaintext_bytes > MAX_BATCH_BYTES as u64
            || self.encoded_bytes > MAX_ENCRYPTED_BYTES as u64
            || self.authentication.len() != 44
        {
            return Err(corrupt("recipe bounds"));
        }
        let tag = STANDARD
            .decode(&self.authentication)
            .map_err(|_| corrupt("recipe tag encoding"))?;
        if tag.len() != 32 || STANDARD.encode(&tag) != self.authentication {
            return Err(corrupt("recipe tag encoding"));
        }
        let header = self.decoded_header()?;
        let parsed = parse_inner(&header, ParseMode::HeaderOnlyExact)?;
        let body: usize = parsed
            .info
            .chunks
            .iter()
            .map(|c| c.ciphertext_bytes as usize)
            .sum();
        if parsed.info.plaintext_bytes != self.plaintext_bytes
            || header.len() as u64 + body as u64 != self.encoded_bytes
        {
            return Err(corrupt("recipe length mismatch"));
        }
        Ok(())
    }
    pub fn validate_binding(
        &self,
        id: &IndexId,
        reference: &crate::model::ObjectRef,
        plaintext_sha256: &str,
    ) -> Result<()> {
        self.validate()?;
        crate::storage::deletion_path(id, reference)?;
        let header = self.decoded_header()?;
        let parsed = parse_inner(&header, ParseMode::HeaderOnlyExact)?;
        if parsed.info.index != *id
            || parsed.info.object_key != reference.key
            || self.encoded_sha256 != reference.sha256
            || self.encoded_bytes != reference.bytes
            || self.plaintext_sha256 != plaintext_sha256
        {
            return Err(Error::Invalid("recipe binding mismatch".into()));
        }
        Ok(())
    }
    fn authentication_aad(&self, header: &[u8]) -> Vec<u8> {
        let mut aad = b"s3search-ciphertext-recipe-v1\0".to_vec();
        aad.extend_from_slice(header);
        aad.extend_from_slice(self.reproduction_policy.as_bytes());
        aad.extend_from_slice(self.plaintext_sha256.as_bytes());
        aad.extend_from_slice(&self.plaintext_bytes.to_be_bytes());
        aad.extend_from_slice(self.encoded_sha256.as_bytes());
        aad.extend_from_slice(&self.encoded_bytes.to_be_bytes());
        aad.extend_from_slice(self.frames_sha256.as_bytes());
        aad
    }
}

fn recipe_mac(key: &SecretKey, bytes: &[u8]) -> Result<Hmac<Sha256>> {
    let mut derived = Zeroizing::new([0u8; 32]);
    hkdf::Hkdf::<Sha256>::new(None, key.as_bytes())
        .expand(b"s3search-ciphertext-recipe-mac-v1", &mut *derived)
        .map_err(|_| corrupt("recipe key derivation"))?;
    let mut mac = <Hmac<Sha256> as KeyInit>::new_from_slice(&*derived)
        .map_err(|_| corrupt("recipe MAC key"))?;
    mac.update(bytes);
    Ok(mac)
}
fn frames_hash(frames: &[Zeroizing<Vec<u8>>]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"s3search-ciphertext-frames-v1\0");
    for frame in frames {
        hash.update((frame.len() as u64).to_be_bytes());
        hash.update(&**frame);
    }
    s3v_format::encode_hex_lower(&hash.finalize())
}
fn mint_recipe(
    context: &KeyContext,
    plaintext: &[u8],
    encoded: &[u8],
    key: SecretKey,
) -> Result<DurableCiphertextRecipe> {
    let parsed = parse(encoded)?;
    if parsed.info.index != context.index || parsed.info.object_key != context.object_key {
        return Err(corrupt("recipe object context"));
    }
    // Authenticate the source body and verify the caller's original plaintext.
    let recovered = Zeroizing::new(
        open(
            &parsed.info,
            parsed.header,
            parsed.body,
            SecretKey::new(*key.as_bytes()),
        )?
        .to_vec(),
    );
    if recovered.as_slice() != plaintext {
        return Err(Error::Invalid("recipe original plaintext mismatch".into()));
    }
    let aes = cipher(&key)?;
    let mut frames = Vec::new();
    for (position, chunk) in parsed.info.chunks.iter().enumerate() {
        let start = chunk.offset as usize;
        let nonce = nonce(&parsed.header[32..40], position)?;
        frames.push(Zeroizing::new(
            aes.decrypt(
                &Nonce::from(nonce),
                Payload {
                    msg: &parsed.body[start..start + chunk.ciphertext_bytes as usize],
                    aad: &aad(parsed.header, position),
                },
            )
            .map_err(|_| corrupt("recipe source authentication"))?,
        ));
    }
    let mut recipe = DurableCiphertextRecipe {
        format_version: 1,
        reproduction_policy: "zstd-0.13.3-level3-or-raw-v1".into(),
        header: STANDARD.encode(parsed.header),
        plaintext_sha256: s3v_format::encode_hex_lower(&Sha256::digest(plaintext)),
        plaintext_bytes: plaintext.len() as u64,
        encoded_sha256: s3v_format::encode_hex_lower(&Sha256::digest(encoded)),
        encoded_bytes: encoded.len() as u64,
        frames_sha256: frames_hash(&frames),
        authentication: String::new(),
    };
    recipe.authentication = STANDARD.encode(
        recipe_mac(&key, &recipe.authentication_aad(parsed.header))?
            .finalize()
            .into_bytes(),
    );
    recipe.validate()?;
    Ok(recipe)
}
fn reconstruct_with_key(
    recipe: &DurableCiphertextRecipe,
    plaintext: &[u8],
    key: SecretKey,
) -> Result<Bytes> {
    let header = recipe.decoded_header()?;
    let parsed = parse_inner(&header, ParseMode::HeaderOnlyExact)?;
    let aes = cipher(&key)?;
    let tag = STANDARD
        .decode(&recipe.authentication)
        .map_err(|_| corrupt("recipe tag encoding"))?;
    recipe_mac(&key, &recipe.authentication_aad(&header))?
        .verify_slice(&tag)
        .map_err(|_| corrupt("recipe authentication"))?;
    // Prepare and verify all compression frames before reusing an object nonce.
    let mut frames = Vec::with_capacity(parsed.info.chunks.len());
    for (position, chunk) in parsed.info.chunks.iter().enumerate() {
        let start = position * CHUNK_BYTES;
        let bytes = plaintext
            .get(start..start + chunk.plaintext_bytes as usize)
            .ok_or_else(|| corrupt("recipe plaintext framing"))?;
        let frame = if chunk.compressed {
            Zeroizing::new(
                zstd::bulk::compress(bytes, 3)
                    .map_err(|_| Error::Dependency("recipe compression failed".into()))?,
            )
        } else {
            Zeroizing::new(bytes.to_vec())
        };
        if frame.len() + TAG_BYTES != chunk.ciphertext_bytes as usize {
            return Err(corrupt("recipe compression compatibility"));
        }
        frames.push(frame);
    }
    if frames_hash(&frames) != recipe.frames_sha256 {
        return Err(corrupt("recipe compression compatibility"));
    }
    let mut encoded = Vec::with_capacity(recipe.encoded_bytes as usize);
    encoded.extend_from_slice(&header);
    for (position, frame) in frames.iter().enumerate() {
        let chunk_nonce = nonce(&header[32..40], position)?;
        encoded.extend_from_slice(
            &aes.encrypt(
                &Nonce::from(chunk_nonce),
                Payload {
                    msg: frame,
                    aad: &aad(&header, position),
                },
            )
            .map_err(|_| corrupt("recipe encryption"))?,
        );
    }
    if encoded.len() as u64 != recipe.encoded_bytes
        || s3v_format::encode_hex_lower(&Sha256::digest(&encoded)) != recipe.encoded_sha256
    {
        return Err(corrupt("recipe ciphertext compatibility"));
    }
    Ok(Bytes::from(encoded))
}
fn aad(header: &[u8], position: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(header.len() + 32);
    out.extend_from_slice(b"s3search-object-envelope-v2\0");
    out.extend_from_slice(header);
    out.extend_from_slice(&(position as u32).to_le_bytes());
    out
}
fn nonce(prefix: &[u8], position: usize) -> Result<[u8; 12]> {
    let mut nonce = [0u8; 12];
    nonce[..8].copy_from_slice(prefix.get(..8).ok_or_else(|| corrupt("nonce prefix"))?);
    nonce[8..].copy_from_slice(&(position as u32).to_be_bytes());
    Ok(nonce)
}
fn random(bytes: &mut [u8]) -> Result<()> {
    getrandom::fill(bytes)
        .map_err(|_| Error::Dependency("cryptographic entropy unavailable".into()))
}
fn cipher(key: &SecretKey) -> Result<Aes256Gcm> {
    Aes256Gcm::new_from_slice(key.as_bytes()).map_err(|_| corrupt("data key length"))
}
fn seal(
    context: &KeyContext,
    algorithm: EnvelopeAlgorithm,
    plaintext: &[u8],
    key: DataKey,
) -> Result<Bytes> {
    validate_wrapped(&key.wrapped)?;
    let context = context_bytes(context)?;
    let mut chunks: Vec<(bool, Zeroizing<Vec<u8>>, usize)> = Vec::new();
    for chunk in plaintext.chunks(CHUNK_BYTES) {
        let compressed = Zeroizing::new(
            zstd::bulk::compress(chunk, 3)
                .map_err(|_| Error::Dependency("chunk compression failed".into()))?,
        );
        if compressed.len() < chunk.len() {
            chunks.push((true, compressed, chunk.len()));
        } else {
            chunks.push((false, Zeroizing::new(chunk.to_vec()), chunk.len()));
        }
    }
    if chunks.is_empty() {
        chunks.push((false, Zeroizing::new(Vec::new()), 0));
    }
    let header_len = FIXED_HEADER
        + key.wrapped.key_id.len()
        + key.wrapped.bytes.len()
        + context.len()
        + chunks.len() * DIRECTORY_BYTES;
    let mut header = Vec::with_capacity(header_len);
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    header.extend_from_slice(&(algorithm as u16).to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    header.extend_from_slice(&(header_len as u32).to_le_bytes());
    header.extend_from_slice(&(plaintext.len() as u64).to_le_bytes());
    header.extend_from_slice(&(CHUNK_BYTES as u32).to_le_bytes());
    header.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    let mut prefix = [0u8; 8];
    random(&mut prefix)?;
    header.extend_from_slice(&prefix);
    header.extend_from_slice(&(key.wrapped.key_id.len() as u16).to_le_bytes());
    header.extend_from_slice(&(key.wrapped.bytes.len() as u16).to_le_bytes());
    header.extend_from_slice(&(context.len() as u16).to_le_bytes());
    header.extend_from_slice(&(DIRECTORY_BYTES as u16).to_le_bytes());
    header.extend_from_slice(&[0u8; 16]);
    header.extend_from_slice(key.wrapped.key_id.as_bytes());
    header.extend_from_slice(&key.wrapped.bytes);
    header.extend_from_slice(&context);
    let mut offset = 0u32;
    for (compressed, bytes, original_len) in &chunks {
        let length = (bytes.len() + TAG_BYTES) as u32;
        header.extend_from_slice(&offset.to_le_bytes());
        header.extend_from_slice(&length.to_le_bytes());
        header.extend_from_slice(&(*original_len as u32).to_le_bytes());
        header.push(u8::from(*compressed));
        header.extend_from_slice(&[0u8; 3]);
        offset += length;
    }
    let aes = cipher(&key.plaintext)?;
    let mut encoded = Vec::with_capacity(header_len + offset as usize);
    encoded.extend_from_slice(&header);
    for (position, (_, bytes, _)) in chunks.iter().enumerate() {
        let nonce = nonce(&prefix, position)?;
        let encrypted = aes
            .encrypt(
                &Nonce::from(nonce),
                Payload {
                    msg: bytes,
                    aad: &aad(&header, position),
                },
            )
            .map_err(|_| corrupt("chunk encryption failed"))?;
        encoded.extend_from_slice(&encrypted);
    }
    if encoded.len() > MAX_ENCRYPTED_BYTES {
        return Err(corrupt("encrypted output bound"));
    }
    Ok(Bytes::from(encoded))
}
fn open(info: &EnvelopeInfo, header: &[u8], body: &[u8], key: SecretKey) -> Result<Bytes> {
    let aes = cipher(&key)?;
    let mut output = Zeroizing::new(vec![0_u8; info.plaintext_bytes as usize]);
    let mut scratch = Zeroizing::new(Vec::new());
    let mut decompressor: Option<zstd::bulk::Decompressor<'static>> = None;
    let mut aad_buf = Vec::with_capacity(header.len() + 32);
    aad_buf.extend_from_slice(b"s3search-object-envelope-v2\0");
    aad_buf.extend_from_slice(header);
    let aad_pos_offset = aad_buf.len();
    aad_buf.extend_from_slice(&0_u32.to_le_bytes());

    let mut out_offset = 0_usize;
    for (position, chunk) in info.chunks.iter().enumerate() {
        let begin = chunk.offset as usize;
        let end = begin + chunk.ciphertext_bytes as usize;
        let encrypted = body.get(begin..end).ok_or_else(|| corrupt("chunk range"))?;
        let cipher_len = encrypted
            .len()
            .checked_sub(TAG_BYTES)
            .ok_or_else(|| corrupt("encrypted chunk authentication"))?;
        let (msg, tag_bytes) = encrypted.split_at(cipher_len);
        let tag = aes_gcm::aead::Tag::<Aes256Gcm>::try_from(tag_bytes)
            .map_err(|_| corrupt("encrypted chunk authentication"))?;
        let chunk_nonce = nonce(&header[32..40], position)?;
        aad_buf[aad_pos_offset..].copy_from_slice(&(position as u32).to_le_bytes());

        let plain_len = chunk.plaintext_bytes as usize;
        let out_end = out_offset
            .checked_add(plain_len)
            .ok_or_else(|| corrupt("plaintext object length"))?;
        let out_slice = output
            .get_mut(out_offset..out_end)
            .ok_or_else(|| corrupt("plaintext object length"))?;

        if chunk.compressed {
            scratch.resize(cipher_len, 0);
            let inout = InOutBuf::new(msg, &mut scratch[..cipher_len])
                .map_err(|_| corrupt("encrypted chunk authentication"))?;
            aes.decrypt_inout_detached(&Nonce::from(chunk_nonce), &aad_buf, inout, &tag)
                .map_err(|_| corrupt("encrypted chunk authentication"))?;
            let dec = match decompressor.as_mut() {
                Some(dec) => dec,
                None => decompressor.insert(
                    zstd::bulk::Decompressor::new()
                        .map_err(|_| corrupt("compressed chunk invalid"))?,
                ),
            };
            let written = dec
                .decompress_to_buffer(&scratch[..cipher_len], out_slice)
                .map_err(|_| corrupt("compressed chunk invalid"))?;
            if written != plain_len {
                return Err(corrupt("compressed chunk length"));
            }
        } else {
            if cipher_len != plain_len {
                return Err(corrupt("chunk plaintext length"));
            }
            let inout = InOutBuf::new(msg, out_slice)
                .map_err(|_| corrupt("encrypted chunk authentication"))?;
            aes.decrypt_inout_detached(&Nonce::from(chunk_nonce), &aad_buf, inout, &tag)
                .map_err(|_| corrupt("encrypted chunk authentication"))?;
        }
        out_offset = out_end;
    }
    if out_offset != info.plaintext_bytes as usize {
        return Err(corrupt("plaintext object length"));
    }
    // Returned plaintext is authorized application memory; scratch is zeroized.
    Ok(Bytes::from(std::mem::take(&mut *output)))
}

fn expected_encoded_object_bytes(info: &EnvelopeInfo) -> Result<u64> {
    let mut expected = u64::from(info.header_bytes);
    for chunk in &info.chunks {
        let chunk_start = u64::from(info.header_bytes)
            .checked_add(u64::from(chunk.offset))
            .ok_or_else(|| corrupt("ciphertext chunk start overflow"))?;
        if chunk_start != expected {
            return Err(corrupt("encrypted chunk directory offset mismatch"));
        }
        expected = expected
            .checked_add(u64::from(chunk.ciphertext_bytes))
            .ok_or_else(|| corrupt("ciphertext chunk end overflow"))?;
    }
    Ok(expected)
}

struct ChunkDecryptScratch {
    aes: Aes256Gcm,
    aad_buf: Vec<u8>,
    aad_pos_offset: usize,
    scratch: Zeroizing<Vec<u8>>,
    decompressor: Option<zstd::bulk::Decompressor<'static>>,
}

impl ChunkDecryptScratch {
    fn new(header: &[u8], key: &SecretKey) -> Result<Self> {
        let aes = cipher(key)?;
        let mut aad_buf = Vec::with_capacity(header.len() + 32);
        aad_buf.extend_from_slice(b"s3search-object-envelope-v2\0");
        aad_buf.extend_from_slice(header);
        let aad_pos_offset = aad_buf.len();
        aad_buf.extend_from_slice(&0_u32.to_le_bytes());
        Ok(Self {
            aes,
            aad_buf,
            aad_pos_offset,
            scratch: Zeroizing::new(Vec::new()),
            decompressor: None,
        })
    }

    fn decrypt_chunk(
        &mut self,
        info: &EnvelopeInfo,
        header: &[u8],
        chunk_idx: usize,
        raw_chunk: &[u8],
        out_plain: &mut Zeroizing<Vec<u8>>,
    ) -> Result<()> {
        let chunk = info
            .chunks
            .get(chunk_idx)
            .ok_or_else(|| corrupt("chunk index out of bounds"))?;
        if raw_chunk.len() != chunk.ciphertext_bytes as usize {
            return Err(corrupt("encrypted chunk length mismatch"));
        }
        let cipher_len = raw_chunk
            .len()
            .checked_sub(TAG_BYTES)
            .ok_or_else(|| corrupt("encrypted chunk authentication"))?;
        let (msg, tag_bytes) = raw_chunk.split_at(cipher_len);
        let tag = aes_gcm::aead::Tag::<Aes256Gcm>::try_from(tag_bytes)
            .map_err(|_| corrupt("encrypted chunk authentication"))?;
        let chunk_nonce = nonce(&header[32..40], chunk_idx)?;
        self.aad_buf[self.aad_pos_offset..].copy_from_slice(&(chunk_idx as u32).to_le_bytes());

        let plain_len = chunk.plaintext_bytes as usize;
        out_plain.resize(plain_len, 0);
        if chunk.compressed {
            self.scratch.resize(cipher_len, 0);
            let inout = InOutBuf::new(msg, &mut self.scratch[..cipher_len])
                .map_err(|_| corrupt("encrypted chunk authentication"))?;
            self.aes
                .decrypt_inout_detached(&Nonce::from(chunk_nonce), &self.aad_buf, inout, &tag)
                .map_err(|_| corrupt("encrypted chunk authentication"))?;
            let dec = match self.decompressor.as_mut() {
                Some(dec) => dec,
                None => self.decompressor.insert(
                    zstd::bulk::Decompressor::new()
                        .map_err(|_| corrupt("compressed chunk invalid"))?,
                ),
            };
            let written = dec
                .decompress_to_buffer(&self.scratch[..cipher_len], &mut out_plain[..plain_len])
                .map_err(|_| corrupt("compressed chunk invalid"))?;
            if written != plain_len {
                return Err(corrupt("compressed chunk length"));
            }
        } else {
            if cipher_len != plain_len {
                return Err(corrupt("chunk plaintext length"));
            }
            let inout = InOutBuf::new(msg, &mut out_plain[..plain_len])
                .map_err(|_| corrupt("encrypted chunk authentication"))?;
            self.aes
                .decrypt_inout_detached(&Nonce::from(chunk_nonce), &self.aad_buf, inout, &tag)
                .map_err(|_| corrupt("encrypted chunk authentication"))?;
        }
        Ok(())
    }
}

fn append_chunk_plaintext_slice(
    chunk_size: u32,
    chunk_idx: usize,
    plain_chunk: &[u8],
    range: &std::ops::Range<u64>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let chunk_plain_start = (chunk_idx as u64)
        .checked_mul(u64::from(chunk_size))
        .ok_or_else(|| corrupt("plaintext chunk offset overflow"))?;
    let chunk_plain_end = chunk_plain_start
        .checked_add(plain_chunk.len() as u64)
        .ok_or_else(|| corrupt("plaintext chunk offset overflow"))?;
    let slice_start = usize::try_from(range.start.saturating_sub(chunk_plain_start))
        .map_err(|_| corrupt("plaintext slice offset overflow"))?;
    let slice_end = usize::try_from(
        range
            .end
            .min(chunk_plain_end)
            .saturating_sub(chunk_plain_start),
    )
    .map_err(|_| corrupt("plaintext slice offset overflow"))?;
    let slice = plain_chunk
        .get(slice_start..slice_end)
        .ok_or_else(|| corrupt("plaintext slice bounds"))?;
    out.extend_from_slice(slice);
    Ok(())
}

/// Authenticate and decrypt only the covering `S3SE` chunks for `range`, verifying
/// each chunk with `nonce(prefix, chunk_idx)` and `aad(header, chunk_idx)`, and
/// return the exact requested plaintext slice.
pub fn open_chunks_slice<C: AsRef<[u8]>>(
    info: &EnvelopeInfo,
    header: &[u8],
    chunks: &[(usize, C)],
    range: std::ops::Range<u64>,
    key: SecretKey,
) -> Result<Bytes> {
    if header.len() < FIXED_HEADER || header.len() != info.header_bytes as usize {
        return Err(corrupt("encrypted header length"));
    }
    let expected = chunk_byte_ranges_for_plaintext(info, range.clone())?;
    if chunks.len() != expected.len() {
        return Err(corrupt("encrypted chunk slice count mismatch"));
    }
    if expected.is_empty() {
        return Ok(Bytes::new());
    }
    let out_len = usize::try_from(range.end - range.start)
        .map_err(|_| corrupt("plaintext range overflow"))?;
    let mut ctx = ChunkDecryptScratch::new(header, &key)?;
    let mut output = Zeroizing::new(Vec::with_capacity(out_len));
    let mut plain_chunk = Zeroizing::new(Vec::new());

    for ((chunk_idx, raw_chunk), (expected_idx, _)) in chunks.iter().zip(&expected) {
        if chunk_idx != expected_idx {
            return Err(corrupt("encrypted chunk index mismatch"));
        }
        ctx.decrypt_chunk(
            info,
            header,
            *chunk_idx,
            raw_chunk.as_ref(),
            &mut plain_chunk,
        )?;
        append_chunk_plaintext_slice(
            info.chunk_size,
            *chunk_idx,
            &plain_chunk,
            &range,
            &mut output,
        )?;
    }

    if output.len() != out_len {
        return Err(corrupt("plaintext slice length mismatch"));
    }
    Ok(Bytes::from(std::mem::take(&mut *output)))
}

fn map_object_store_error(category: &'static str, source: ::object_store::Error) -> Error {
    match source {
        ::object_store::Error::NotFound { .. } => Error::NotFound,
        source => Error::ObjectStorage { category, source },
    }
}

fn header_prefix_probe_end(expected_object_bytes: Option<u64>, probe_bytes: u64) -> u64 {
    expected_object_bytes
        .map_or(probe_bytes, |expected| expected.min(probe_bytes))
        .max(
            HEADER_PREFIX_FAST_BYTES.min(expected_object_bytes.unwrap_or(HEADER_PREFIX_FAST_BYTES)),
        )
}

const MAX_CONSECUTIVE_EMPTY_HEADER_STREAM_CHUNKS: usize = 64;

async fn collect_bounded_get_result(
    res: ::object_store::GetResult,
    expected_range_start: u64,
    max_bytes: usize,
    category: &'static str,
    deadline: tokio::time::Instant,
) -> std::result::Result<Bytes, ClassifiedRangeError> {
    use futures::StreamExt as _;

    let range_len = res.range.end.checked_sub(res.range.start).ok_or_else(|| {
        ClassifiedRangeError::from_ciphertext_io(corrupt(
            "object store header range exceeds requested bounds",
        ))
    })?;
    if res.range.start != expected_range_start || range_len > max_bytes as u64 {
        return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
            "object store header range exceeds requested bounds",
        )));
    }
    let strict_ceiling = usize::try_from(range_len)
        .unwrap_or(max_bytes)
        .min(max_bytes);
    let mut stream = res.into_stream();
    let mut buf: Option<Vec<u8>> = None;
    let mut consecutive_empty = 0usize;
    loop {
        if tokio::time::Instant::now() >= deadline {
            return Err(ClassifiedRangeError::Other(Error::Dependency(
                "decryption deadline exceeded".into(),
            )));
        }
        let next = tokio::time::timeout_at(deadline, stream.next())
            .await
            .map_err(|_| {
                ClassifiedRangeError::Other(Error::Dependency(
                    "decryption deadline exceeded".into(),
                ))
            })?;
        let Some(chunk_res) = next else {
            break;
        };
        let chunk = chunk_res.map_err(|e| {
            ClassifiedRangeError::from_ciphertext_io(map_object_store_error(category, e))
        })?;
        if chunk.is_empty() {
            consecutive_empty += 1;
            if consecutive_empty > MAX_CONSECUTIVE_EMPTY_HEADER_STREAM_CHUNKS {
                return Err(ClassifiedRangeError::Other(Error::Dependency(
                    "object store header stream produced excessive empty chunks".into(),
                )));
            }
            tokio::task::yield_now().await;
            continue;
        }
        consecutive_empty = 0;
        let current_len = buf.as_ref().map_or(0, Vec::len);
        if chunk.len() > strict_ceiling.saturating_sub(current_len) {
            return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                "object store header response exceeds requested byte bound",
            )));
        }
        buf.get_or_insert_with(|| Vec::with_capacity(strict_ceiling))
            .extend_from_slice(&chunk);
    }
    let collected_len = buf.as_ref().map_or(0, Vec::len);
    if collected_len != strict_ceiling {
        return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
            "object store header response truncated before declared range end",
        )));
    }
    Ok(buf.map_or_else(Bytes::new, Bytes::from))
}

async fn fetch_exact_header_bytes(
    store: &dyn ::object_store::ObjectStore,
    path: &::object_store::path::Path,
    header_len: usize,
    expected_object_bytes: u64,
    expected_header_digest: [u8; 32],
    deadline: tokio::time::Instant,
) -> std::result::Result<Bytes, ClassifiedRangeError> {
    EnvelopeCodec::ensure_decrypt_deadline_remaining(deadline)
        .map_err(ClassifiedRangeError::Other)?;
    let res = tokio::time::timeout_at(
        deadline,
        store.get_opts(
            path,
            ::object_store::GetOptions {
                range: Some(::object_store::GetRange::Bounded(0..header_len as u64)),
                ..Default::default()
            },
        ),
    )
    .await
    .map_err(|_| {
        ClassifiedRangeError::Other(Error::Dependency("decryption deadline exceeded".into()))
    })?
    .map_err(|e| {
        ClassifiedRangeError::from_ciphertext_io(map_object_store_error(
            "envelope header exact read",
            e,
        ))
    })?;
    if res.meta.size != expected_object_bytes {
        return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
            "encrypted envelope size changed mid-read",
        )));
    }
    let header =
        collect_bounded_get_result(res, 0, header_len, "envelope header exact read", deadline)
            .await?;
    if header.len() != header_len {
        return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
            "truncated encrypted envelope header",
        )));
    }
    let actual_digest: [u8; 32] = Sha256::digest(&header).into();
    if actual_digest != expected_header_digest {
        return Err(ClassifiedRangeError::CiphertextCorrupt(corrupt(
            "encrypted envelope header sha256 mismatch",
        )));
    }
    Ok(header)
}

#[cfg(test)]
pub(crate) type EncryptionCpuContention =
    Arc<dyn Fn(&KeyContext) -> Option<OwnedSemaphorePermit> + Send + Sync>;

pub(crate) const ENVELOPE_CPU_CONCURRENCY: usize = 4;
pub const DEFAULT_ENVELOPE_OPERATIONS: usize = 16;
pub const MAX_ENVELOPE_OPERATIONS: usize = 512;
const DECRYPT_DEADLINE: Duration = Duration::from_secs(10);
const OBJECT_STORE_GET_RANGES_COALESCE_BYTES: u64 = 1024 * 1024;
const RANGE_CIPHER_BUFFER_UNIT_BYTES: usize = 4096;
const DEFAULT_MAX_IN_FLIGHT_RANGE_CIPHER_BYTES: usize = 128 * 1024 * 1024;
const DEFAULT_MAX_IN_FLIGHT_RANGE_CIPHER_UNITS: usize =
    DEFAULT_MAX_IN_FLIGHT_RANGE_CIPHER_BYTES / RANGE_CIPHER_BUFFER_UNIT_BYTES;
pub const DEFAULT_DEK_CACHE_ENTRIES: usize = 4096;
pub const DEFAULT_DEK_CACHE_TTL: Duration = Duration::from_secs(60);
pub const DEFAULT_VERIFIED_HEADER_CACHE_ENTRIES: usize = 4096;

/// Manifest-bound expectation for verified `S3SE` range decryption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedRangeTarget {
    pub expected_bytes: u64,
    pub expected_header_sha256: Option<[u8; 32]>,
}

pub use s3v_objstore::RangeDescriptorProvenance;

/// Manifest-bound expectation for verified `S3SE` range decryption with an optional
/// persisted checkpoint range descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorRangeTarget<'a> {
    pub expected_bytes: u64,
    pub expected_object_sha256: Option<[u8; 32]>,
    pub expected_header_sha256: Option<[u8; 32]>,
    pub descriptor: Option<&'a s3v_format::EnvelopeRangeDescriptor>,
    pub descriptor_provenance: RangeDescriptorProvenance,
}

impl From<&VerifiedRangeTarget> for DescriptorRangeTarget<'_> {
    fn from(target: &VerifiedRangeTarget) -> Self {
        Self {
            expected_bytes: target.expected_bytes,
            expected_object_sha256: None,
            expected_header_sha256: target.expected_header_sha256,
            descriptor: None,
            descriptor_provenance: RangeDescriptorProvenance::UnverifiedCaller,
        }
    }
}

fn is_protected_checkpoint_object_key(index: &IndexId, object_key: &str) -> bool {
    s3v_format::layout::validate_encryption_object_key(index, object_key).is_ok()
        && object_key
            .strip_prefix("v1/tenants/")
            .and_then(|s| s.strip_prefix(index.tenant.as_str()))
            .and_then(|s| s.strip_prefix("/indexes/"))
            .and_then(|s| s.strip_prefix(index.index.as_str()))
            .and_then(|s| s.strip_prefix("/checkpoints/"))
            .is_some()
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VerifiedHeaderCacheKey {
    tenant: String,
    index: String,
    object_key: String,
    expected_bytes: u64,
}

#[derive(Clone)]
struct CachedVerifiedEnvelopeHeader {
    info: EnvelopeInfo,
    wrapped: WrappedKey,
    header_bytes: Bytes,
    header_bytes_len: usize,
    header_sha256: [u8; 32],
}

struct VerifiedHeaderCacheState {
    entries: LruCache<VerifiedHeaderCacheKey, CachedVerifiedEnvelopeHeader>,
    eviction_epoch: u64,
}

struct VerifiedEnvelopeHeaderCache {
    state: parking_lot::Mutex<VerifiedHeaderCacheState>,
}

impl VerifiedEnvelopeHeaderCache {
    fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity.max(1)).expect("non-zero verified header cache");
        Self {
            state: parking_lot::Mutex::new(VerifiedHeaderCacheState {
                entries: LruCache::new(cap),
                eviction_epoch: 0,
            }),
        }
    }

    fn get(&self, key: &VerifiedHeaderCacheKey) -> (Option<CachedVerifiedEnvelopeHeader>, u64) {
        let mut guard = self.state.lock();
        let epoch = guard.eviction_epoch;
        let entry = guard.entries.get(key).cloned();
        (entry, epoch)
    }

    fn insert_if_epoch(
        &self,
        key: VerifiedHeaderCacheKey,
        value: CachedVerifiedEnvelopeHeader,
        expected_epoch: u64,
    ) {
        let mut guard = self.state.lock();
        if guard.eviction_epoch == expected_epoch {
            guard.entries.put(key, value);
        }
    }

    fn evict_tenant(&self, tenant: &str) -> usize {
        let mut guard = self.state.lock();
        guard.eviction_epoch = guard.eviction_epoch.wrapping_add(1);
        let victims: Vec<VerifiedHeaderCacheKey> = guard
            .entries
            .iter()
            .filter(|(key, _)| key.tenant == tenant)
            .map(|(key, _)| key.clone())
            .collect();
        let mut evicted = 0_usize;
        for victim in victims {
            if guard.entries.pop(&victim).is_some() {
                evicted += 1;
            }
        }
        evicted
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.state.lock().entries.len()
    }
}

struct CachedDek {
    tenant: String,
    index: String,
    object_key: String,
    algorithm: EnvelopeAlgorithm,
    key_id: String,
    wrapped_len: usize,
    epoch: u64,
    key: Zeroizing<[u8; 32]>,
    expires: tokio::time::Instant,
}

struct DekCache {
    ttl: Duration,
    entries: Mutex<Option<LruCache<[u8; 32], CachedDek>>>,
}

impl DekCache {
    fn new(capacity: usize, ttl: Duration) -> Self {
        let entries = NonZeroUsize::new(capacity)
            .filter(|_| !ttl.is_zero())
            .map(LruCache::new);
        Self {
            ttl,
            entries: Mutex::new(entries),
        }
    }

    fn key_digest(
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
    ) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"s3search-dek-cache-v1\0");
        let alg_bytes = (algorithm as u16).to_le_bytes();
        for part in [
            alg_bytes.as_slice(),
            context.index.tenant.as_bytes(),
            context.index.index.as_bytes(),
            context.object_key.as_bytes(),
            wrapped.key_id.as_bytes(),
            wrapped.bytes.as_slice(),
        ] {
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        hasher.finalize().into()
    }

    fn get(
        &self,
        digest: &[u8; 32],
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
        epoch: u64,
    ) -> Option<SecretKey> {
        if self.ttl.is_zero() {
            return None;
        }
        let now = tokio::time::Instant::now();
        let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        let cache = guard.as_mut()?;
        let entry = cache.peek(digest)?;
        let invalidate = now >= entry.expires
            || entry.epoch != epoch
            || entry.algorithm != algorithm
            || entry.tenant != context.index.tenant
            || entry.index != context.index.index
            || entry.object_key != context.object_key
            || entry.key_id != wrapped.key_id
            || entry.wrapped_len != wrapped.bytes.len();
        if invalidate {
            cache.pop(digest);
            return None;
        }
        cache.get(digest).map(|entry| SecretKey::new(*entry.key))
    }

    fn insert(
        &self,
        digest: [u8; 32],
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
        epoch: u64,
        key: &SecretKey,
    ) {
        if self.ttl.is_zero() {
            return;
        }
        let Some(expires) = tokio::time::Instant::now().checked_add(self.ttl) else {
            return;
        };
        let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        let Some(cache) = guard.as_mut() else {
            return;
        };
        cache.put(
            digest,
            CachedDek {
                tenant: context.index.tenant.clone(),
                index: context.index.index.clone(),
                object_key: context.object_key.clone(),
                algorithm,
                key_id: wrapped.key_id.clone(),
                wrapped_len: wrapped.bytes.len(),
                epoch,
                key: Zeroizing::new(*key.as_bytes()),
                expires,
            },
        );
    }

    fn evict_tenant(&self, tenant: &str) -> usize {
        let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        let Some(cache) = guard.as_mut() else {
            return 0;
        };
        let victims: Vec<[u8; 32]> = cache
            .iter()
            .filter(|(_, entry)| entry.tenant == tenant)
            .map(|(digest, _)| *digest)
            .collect();
        let mut evicted = 0usize;
        for victim in victims {
            if cache.pop(&victim).is_some() {
                evicted += 1;
            }
        }
        evicted
    }

    fn clear(&self) {
        let mut guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(cache) = guard.as_mut() {
            cache.clear();
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        let guard = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        guard.as_ref().map_or(0, LruCache::len)
    }
}

const MAX_PLAINTEXT_RANGES: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicalReadStrategy {
    Ranges,
    MergedSpans,
    FullObject,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicalReadPolicy {
    Adaptive,
    Force(PhysicalReadStrategy),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalReadCostModel {
    pub policy: PhysicalReadPolicy,
    pub rtt_ms: u32,
    pub bandwidth_mib_per_s: u32,
    pub decrypt_mib_per_s: u32,
    pub max_coalesced_span_bytes: u64,
    pub max_full_object_read_bytes: u64,
}

impl Default for PhysicalReadCostModel {
    fn default() -> Self {
        Self {
            policy: PhysicalReadPolicy::Adaptive,
            rtt_ms: DEFAULT_PHYSICAL_READ_RTT_MS,
            bandwidth_mib_per_s: DEFAULT_PHYSICAL_READ_BANDWIDTH_MIB_PER_S,
            decrypt_mib_per_s: DEFAULT_PHYSICAL_READ_DECRYPT_MIB_PER_S,
            max_coalesced_span_bytes: MAX_COALESCED_CIPHER_SPAN_BYTES,
            max_full_object_read_bytes: DEFAULT_MAX_FULL_OBJECT_READ_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalReadInputs {
    pub missing_chunk_count: usize,
    pub missing_chunk_bytes: u64,
    pub coalesced_span_count: usize,
    pub coalesced_span_bytes: u64,
    pub remaining_tail_bytes: u64,
    pub total_object_bytes: u64,
    pub expected_waves: usize,
    pub rtt_ms: u32,
    pub bandwidth_mib_per_s: u32,
    pub decrypt_mib_per_s: u32,
    pub max_coalesced_span_bytes: u64,
    pub max_full_object_read_bytes: u64,
}

/// Select a physical read strategy (`Ranges`, `MergedSpans`, or `FullObject`) from
/// chunk layout, remaining tail size, memory budgets, and network/CPU cost parameters.
pub fn plan_physical_read(inputs: PhysicalReadInputs) -> PhysicalReadStrategy {
    if inputs.missing_chunk_count == 0
        || inputs.missing_chunk_bytes == 0
        || inputs.remaining_tail_bytes == 0
    {
        return PhysicalReadStrategy::Ranges;
    }

    let single_chunk_budget = (CHUNK_BYTES + TAG_BYTES) as u64;
    if inputs.max_coalesced_span_bytes <= single_chunk_budget {
        return PhysicalReadStrategy::Ranges;
    }

    let waste_bytes = inputs
        .remaining_tail_bytes
        .saturating_sub(inputs.missing_chunk_bytes);
    let within_memory_caps = inputs.remaining_tail_bytes <= inputs.max_full_object_read_bytes
        && inputs.total_object_bytes <= inputs.max_full_object_read_bytes
        && inputs.remaining_tail_bytes <= inputs.max_coalesced_span_bytes;
    let multi_span_or_batched = inputs.coalesced_span_count > 1 || inputs.expected_waves > 1;
    let dense_tail = waste_bytes <= inputs.remaining_tail_bytes / 4;

    if within_memory_caps
        && multi_span_or_batched
        && dense_tail
        && inputs.bandwidth_mib_per_s > 0
        && inputs.decrypt_mib_per_s > 0
    {
        let rtt_us = u128::from(inputs.rtt_ms) * 1_000;
        let extra_waves = u128::from(inputs.expected_waves.saturating_sub(1) as u64);
        let extra_spans = u128::from(inputs.coalesced_span_count.saturating_sub(1) as u64);
        let additional_rtt_cost_us = extra_waves * rtt_us + extra_spans * (rtt_us / 4);

        let mib = 1_048_576_u128;
        let waste = u128::from(waste_bytes);
        let transfer_us =
            (waste * 1_000_000).div_ceil(u128::from(inputs.bandwidth_mib_per_s) * mib);
        let decrypt_us = (waste * 1_000_000).div_ceil(u128::from(inputs.decrypt_mib_per_s) * mib);
        let extra_tail_cost_us = transfer_us + decrypt_us;

        if extra_tail_cost_us < additional_rtt_cost_us {
            return PhysicalReadStrategy::FullObject;
        }
    }

    if inputs.coalesced_span_count >= inputs.missing_chunk_count {
        PhysicalReadStrategy::Ranges
    } else {
        PhysicalReadStrategy::MergedSpans
    }
}

type PendingDekCacheEntry = (u64, EnvelopeAlgorithm, [u8; 32], Zeroizing<[u8; 32]>);

pub struct EnvelopeCodec {
    #[cfg(test)]
    pub(crate) encryption_cpu_contention: Option<EncryptionCpuContention>,
    #[cfg(test)]
    post_decrypt_before_cache_gate: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    keys: Arc<dyn KeyManager>,
    operations: Arc<Semaphore>,
    operation_limit: usize,
    range_cipher_buffer_units: Arc<Semaphore>,
    range_cipher_buffer_unit_limit: usize,
    cpu: Arc<Semaphore>,
    decrypt_cpu: Arc<Semaphore>,
    encryption_cpu_wait: Duration,
    checkpoint_encryption_cpu_wait: Option<Duration>,
    dek_cache: Arc<DekCache>,
    verified_header_cache: Arc<VerifiedEnvelopeHeaderCache>,
    physical_read_cost_model: PhysicalReadCostModel,
}

impl EnvelopeCodec {
    pub fn new(keys: Arc<dyn KeyManager>) -> Self {
        Self::with_cpu_budget(keys, Arc::new(Semaphore::new(ENVELOPE_CPU_CONCURRENCY)))
    }

    /// Share a CPU owner with the engine or other envelope codecs.
    pub fn with_cpu_budget(keys: Arc<dyn KeyManager>, cpu: Arc<Semaphore>) -> Self {
        Self {
            keys,
            operations: Arc::new(Semaphore::new(DEFAULT_ENVELOPE_OPERATIONS)),
            operation_limit: DEFAULT_ENVELOPE_OPERATIONS,
            range_cipher_buffer_units: Arc::new(Semaphore::new(
                DEFAULT_MAX_IN_FLIGHT_RANGE_CIPHER_UNITS,
            )),
            range_cipher_buffer_unit_limit: DEFAULT_MAX_IN_FLIGHT_RANGE_CIPHER_UNITS,
            decrypt_cpu: Arc::clone(&cpu),
            cpu,
            encryption_cpu_wait: Duration::ZERO,
            checkpoint_encryption_cpu_wait: None,
            dek_cache: Arc::new(DekCache::new(0, Duration::ZERO)),
            verified_header_cache: Arc::new(VerifiedEnvelopeHeaderCache::new(
                DEFAULT_VERIFIED_HEADER_CACHE_ENTRIES,
            )),
            physical_read_cost_model: PhysicalReadCostModel::default(),
            #[cfg(test)]
            encryption_cpu_contention: None,
            #[cfg(test)]
            post_decrypt_before_cache_gate: None,
        }
    }

    /// Isolate decryption CPU concurrency onto a dedicated semaphore so heavy
    /// cold-read decryption bursts cannot starve query scoring on `self.cpu`.
    pub fn with_decrypt_cpu_budget(mut self, decrypt_cpu: Arc<Semaphore>) -> Self {
        self.decrypt_cpu = decrypt_cpu;
        self
    }

    pub fn with_physical_read_policy(mut self, policy: PhysicalReadPolicy) -> Self {
        self.physical_read_cost_model.policy = policy;
        self
    }

    pub fn with_physical_read_cost_model(mut self, model: PhysicalReadCostModel) -> Self {
        self.physical_read_cost_model = model;
        self
    }

    pub fn physical_read_cost_model(&self) -> PhysicalReadCostModel {
        self.physical_read_cost_model
    }

    /// Explicitly opt into the bounded, zeroizing unwrapped-DEK cache (`capacity == 0`
    /// or `ttl == 0` disables caching).
    ///
    /// Security tradeoff: caching skips per-read `KeyManager::unwrap_data_key` RPCs until
    /// `ttl` expires, `evict_tenant` / `clear_dek_cache` runs, or `unwrap_epoch` bumps, so
    /// key revocation or unavailability does not fail closed during that window. Keep
    /// disabled (the default) when live key availability or immediate revocation checks are
    /// required on every object read.
    pub fn with_dek_cache(mut self, capacity: usize, ttl: Duration) -> Self {
        self.dek_cache = Arc::new(DekCache::new(capacity, ttl));
        self
    }

    /// Immediately evict and zeroize all cached unwrapped DEKs and cached verified
    /// envelope headers scoped to `tenant`.
    pub fn evict_tenant(&self, tenant: &str) -> usize {
        self.dek_cache.evict_tenant(tenant) + self.verified_header_cache.evict_tenant(tenant)
    }

    /// Immediately clear and zeroize all cached unwrapped DEKs.
    pub fn clear_dek_cache(&self) {
        self.dek_cache.clear();
    }

    async fn unwrap_data_key_cached(
        &self,
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
    ) -> Result<(SecretKey, Option<PendingDekCacheEntry>)> {
        let epoch = self.keys.unwrap_epoch();
        let digest = DekCache::key_digest(context, algorithm, wrapped);
        if let Some(cached) = self
            .dek_cache
            .get(&digest, context, algorithm, wrapped, epoch)
        {
            return Ok((cached, None));
        }
        let unwrapped = tokio::time::timeout(
            Duration::from_secs(2),
            self.keys
                .unwrap_data_key_for_algorithm(context, algorithm, wrapped),
        )
        .await
        .map_err(|_| Error::Dependency("key manager deadline exceeded".into()))??;
        let pending_cache = self
            .dek_cache
            .entries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
            .then(|| {
                (
                    epoch,
                    algorithm,
                    digest,
                    Zeroizing::new(*unwrapped.as_bytes()),
                )
            });
        Ok((unwrapped, pending_cache))
    }

    fn cache_authenticated_dek(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
        pending: Option<PendingDekCacheEntry>,
    ) {
        if let Some((epoch, algorithm, digest, raw_key)) = pending {
            let key = SecretKey::new(*raw_key);
            self.dek_cache
                .insert(digest, context, algorithm, wrapped, epoch, &key);
        }
    }

    pub fn with_operation_limit(mut self, operations: usize) -> Self {
        let limit = operations.clamp(1, MAX_ENVELOPE_OPERATIONS);
        self.operation_limit = limit;
        self.operations = Arc::new(Semaphore::new(limit));
        self
    }

    #[cfg(test)]
    pub(crate) fn with_max_in_flight_range_cipher_bytes(mut self, bytes: usize) -> Self {
        let units = bytes
            .div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES)
            .clamp(1, DEFAULT_MAX_IN_FLIGHT_RANGE_CIPHER_UNITS);
        self.range_cipher_buffer_unit_limit = units;
        self.range_cipher_buffer_units = Arc::new(Semaphore::new(units));
        self
    }

    /// Maximum concurrent operations safely admitted by this codec right now.
    pub fn max_concurrent_operations(&self) -> usize {
        self.operation_limit
            .min(self.operations.available_permits().max(1))
            .min(self.keys.max_concurrent_operations())
    }

    pub(crate) fn with_encryption_cpu_wait(mut self, wait: Duration) -> Self {
        self.encryption_cpu_wait = wait;
        self
    }

    /// Optional bounded wait for immutable output encryption inside its own
    /// checkpoint build. Foreground and mutable coordination use the regular wait.
    #[cfg(test)]
    pub(crate) fn with_checkpoint_encryption_cpu_wait(mut self, wait: Duration) -> Self {
        self.checkpoint_encryption_cpu_wait = Some(wait.min(Duration::from_millis(25)));
        self
    }

    fn effective_decrypt_deadline(
        caller_deadline: Option<tokio::time::Instant>,
    ) -> tokio::time::Instant {
        let default_deadline = tokio::time::Instant::now() + DECRYPT_DEADLINE;
        match caller_deadline {
            Some(deadline) => deadline.min(default_deadline),
            None => default_deadline,
        }
    }

    fn ensure_decrypt_deadline_remaining(deadline: tokio::time::Instant) -> Result<()> {
        if deadline <= tokio::time::Instant::now() {
            return Err(Error::Dependency("decryption deadline exceeded".into()));
        }
        Ok(())
    }

    async fn acquire_bounded_permits_until(
        sem: &Arc<Semaphore>,
        permits: u32,
        configured_wait: Duration,
        deadline: tokio::time::Instant,
        capacity_reason: &'static str,
    ) -> Result<OwnedSemaphorePermit> {
        let capacity = || Error::Capacity(capacity_reason.into());
        let now = tokio::time::Instant::now();
        if deadline <= now {
            if sem.available_permits() < permits as usize {
                return Err(capacity());
            }
            return Err(Error::Dependency("decryption deadline exceeded".into()));
        }
        if let Ok(permit) = sem.clone().try_acquire_many_owned(permits) {
            return Ok(permit);
        }
        if configured_wait.is_zero() {
            return Err(capacity());
        }
        let bounded_deadline = now
            .checked_add(configured_wait)
            .map_or(deadline, |wait_until| wait_until.min(deadline));
        if bounded_deadline <= now {
            return Err(capacity());
        }
        tokio::time::timeout_at(bounded_deadline, sem.clone().acquire_many_owned(permits))
            .await
            .map_err(|_| capacity())?
            .map_err(|_| capacity())
    }

    async fn acquire_decrypt_cpu_until(
        &self,
        deadline: tokio::time::Instant,
    ) -> Result<s3v_query::snapshot::checkpoint_cpu_trace::Permit> {
        if deadline <= tokio::time::Instant::now() {
            if self.decrypt_cpu.available_permits() == 0 {
                return Err(Error::Capacity("decryption CPU tasks".into()));
            }
            return Err(Error::Dependency("decryption deadline exceeded".into()));
        }
        let raw = match self.decrypt_cpu.clone().try_acquire_owned() {
            Ok(permit) => {
                s3v_query::snapshot::record_active_cpu_queue_wait(Duration::ZERO);
                permit
            }
            Err(_) if deadline <= tokio::time::Instant::now() => {
                return Err(Error::Capacity("decryption CPU tasks".into()));
            }
            Err(_) => {
                let wait_started = tokio::time::Instant::now();
                let res = tokio::time::timeout_at(
                    deadline,
                    s3v_query::snapshot::checkpoint_cpu_trace::acquire(
                        self.decrypt_cpu.clone(),
                        "decrypt",
                        s3v_objstore::cpu_owner_label,
                    ),
                )
                .await;
                s3v_query::snapshot::record_active_cpu_queue_wait(wait_started.elapsed());
                res.map_err(|_| Error::Capacity("decryption CPU tasks".into()))?
                    .map_err(|_| Error::Dependency("decryption CPU queue closed".into()))?
            }
        };
        Ok(s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
            raw,
            "decrypt",
            s3v_objstore::cpu_owner_label,
        ))
    }

    fn range_cipher_buffer_units_for_bytes(&self, bytes: usize) -> Result<usize> {
        if bytes == 0 {
            return Ok(0);
        }
        let units = bytes.div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
        if units > self.range_cipher_buffer_unit_limit {
            return Err(Error::Capacity("decryption range buffer".into()));
        }
        Ok(units)
    }

    async fn acquire_encryption_cpu(&self, context: &KeyContext) -> Result<OwnedSemaphorePermit> {
        use s3v_query::snapshot::checkpoint_cpu_trace as owners;
        let cpu = self.cpu.clone();
        let capacity = || Error::Capacity("encryption CPU tasks".into());
        let checkpoint = (self.checkpoint_encryption_cpu_wait.is_some() || owners::enabled())
            && s3v_objstore::building_checkpoint_for(&context.index)
            && context.object_key.split('/').nth(5) == Some("checkpoints");
        let wait = if checkpoint {
            self.checkpoint_encryption_cpu_wait
                .unwrap_or(self.encryption_cpu_wait)
        } else {
            self.encryption_cpu_wait
        };
        if !checkpoint || !owners::enabled() {
            if wait.is_zero() {
                return cpu.try_acquire_owned().map_err(|_| capacity());
            }
            return tokio::time::timeout(
                wait,
                owners::acquire(cpu, "encrypt", s3v_objstore::cpu_owner_label),
            )
            .await
            .map_err(|_| capacity())?
            .map_err(|_| capacity());
        }
        if let Ok(permit) = cpu.clone().try_acquire_owned() {
            return Ok(permit);
        }
        let trace = crate::read_trace::checkpoint_output::cpu_wait_sample();
        let initial = trace
            .filter(|(_, capture)| *capture)
            .map(|_| owners::snapshot(&cpu));
        let started = std::time::Instant::now();
        let outcome = if wait.is_zero() {
            Err(capacity())
        } else {
            tokio::time::timeout(
                wait,
                owners::acquire(cpu.clone(), "encrypt", s3v_objstore::cpu_owner_label),
            )
            .await
            .ok()
            .and_then(|r| r.ok())
            .ok_or_else(capacity)
        };
        let waited_us = started.elapsed().as_micros();
        if let Some((build_scope, _)) = trace {
            let refused = outcome.is_err();
            let sample = if refused {
                Some(owners::snapshot(&cpu))
            } else {
                initial
            };
            if let Some(s) = sample {
                eprintln!(
                    "{}",
                    serde_json::json!({"event":"checkpoint_encryption_cpu_wait","build_scope":build_scope,
                    "operation":"encrypt","family":crate::read_trace::checkpoint_output::output_family(&context.object_key),
                    "requested_wait_ms":wait.as_millis(),"waited_us":waited_us,
                    "outcome": if refused { "refused" } else { "admitted" },
                    "pool":s.pool,"snapshot_ns":s.snapshot_ns,"available_permits":s.available_permits,
                    "holders":s.holders,"dropped_holders":s.dropped_holders})
                );
            }
        }
        outcome
    }

    #[cfg(test)]
    pub(crate) fn cpu_owner(&self) -> &Arc<Semaphore> {
        &self.cpu
    }
    pub async fn recipe(
        &self,
        context: &KeyContext,
        plaintext: &[u8],
        encoded: &[u8],
    ) -> Result<DurableCiphertextRecipe> {
        context.validate()?;
        if plaintext.len() > MAX_BATCH_BYTES {
            return Err(Error::Capacity("recipe plaintext size".into()));
        }
        let parsed = parse(encoded)?;
        if parsed.info.index != context.index
            || parsed.info.object_key != context.object_key
            || parsed.info.plaintext_bytes != plaintext.len() as u64
        {
            return Err(Error::Invalid("recipe source identity".into()));
        }
        let _admission = self
            .operations
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("recipe operations".into()))?;
        tokio::time::timeout(Duration::from_secs(10), async {
            let (key, pending_cache) = self
                .unwrap_data_key_cached(context, parsed.info.algorithm, &parsed.wrapped)
                .await?;
            let cpu = self
                .cpu
                .clone()
                .try_acquire_owned()
                .map_err(|_| Error::Capacity("recipe CPU tasks".into()))?;
            let cpu = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
                cpu,
                "recipe",
                s3v_objstore::cpu_owner_label,
            );
            let worker_context = context.clone();
            let plaintext = Zeroizing::new(plaintext.to_vec());
            let encoded = Bytes::copy_from_slice(encoded);
            let minted = tokio::task::spawn_blocking(move || {
                let _cpu = cpu;
                mint_recipe(&worker_context, &plaintext, &encoded, key)
            })
            .await
            .map_err(|_| Error::Dependency("recipe worker failed".into()))??;
            self.cache_authenticated_dek(context, &parsed.wrapped, pending_cache);
            Ok(minted)
        })
        .await
        .map_err(|_| Error::Dependency("recipe deadline exceeded".into()))?
    }
    pub async fn reconstruct(
        &self,
        context: &KeyContext,
        plaintext: &[u8],
        recipe: &DurableCiphertextRecipe,
    ) -> Result<Bytes> {
        context.validate()?;
        recipe.validate()?;
        let header = recipe.decoded_header()?;
        let parsed = parse_inner(&header, ParseMode::HeaderOnlyExact)?;
        // These checks precede key access, compression and encryption. A valid
        // MAC is subsequently required before any object nonce is reused.
        if parsed.info.index != context.index
            || parsed.info.object_key != context.object_key
            || plaintext.len() as u64 != recipe.plaintext_bytes
            || s3v_format::encode_hex_lower(&Sha256::digest(plaintext)) != recipe.plaintext_sha256
        {
            return Err(Error::Invalid(
                "recipe plaintext or context mismatch".into(),
            ));
        }
        let _admission = self
            .operations
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("recipe operations".into()))?;
        tokio::time::timeout(Duration::from_secs(10), async {
            let (key, pending_cache) = self
                .unwrap_data_key_cached(context, parsed.info.algorithm, &parsed.wrapped)
                .await?;
            let cpu = self
                .cpu
                .clone()
                .try_acquire_owned()
                .map_err(|_| Error::Capacity("recipe CPU tasks".into()))?;
            let cpu = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
                cpu,
                "reconstruct",
                s3v_objstore::cpu_owner_label,
            );
            let recipe = recipe.clone();
            let plaintext = Zeroizing::new(plaintext.to_vec());
            let reconstructed = tokio::task::spawn_blocking(move || {
                let _cpu = cpu;
                reconstruct_with_key(&recipe, &plaintext, key)
            })
            .await
            .map_err(|_| Error::Dependency("recipe worker failed".into()))??;
            self.cache_authenticated_dek(context, &parsed.wrapped, pending_cache);
            Ok(reconstructed)
        })
        .await
        .map_err(|_| Error::Dependency("recipe deadline exceeded".into()))?
    }
    pub async fn encrypt(&self, context: &KeyContext, plaintext: &[u8]) -> Result<Bytes> {
        context.validate()?;
        if plaintext.len() > MAX_BATCH_BYTES {
            return Err(Error::Invalid(
                "plaintext exceeds encrypted object limit".into(),
            ));
        }
        let _admission = self
            .operations
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("encryption operations".into()))?;
        tokio::time::timeout(Duration::from_secs(10), async {
            let (key, algorithm) = tokio::time::timeout(
                Duration::from_secs(2),
                self.keys.generate_data_key_for_envelope(context),
            )
            .await
            .map_err(|_| Error::Dependency("key manager deadline exceeded".into()))??;
            // The operation permit bounds queued encryption, and the enclosing
            // deadline includes this wait. Copy the plaintext only after admission.
            #[cfg(test)]
            let contention = self
                .encryption_cpu_contention
                .as_ref()
                .and_then(|inject| inject(context));
            let permit = self.acquire_encryption_cpu(context).await;
            #[cfg(test)]
            drop(contention);
            let cpu = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
                permit?,
                "encrypt",
                s3v_objstore::cpu_owner_label,
            );
            let context = context.clone();
            if plaintext.len() <= SMALL_PAYLOAD_INLINE_BYTES {
                let _cpu = cpu;
                return seal(&context, algorithm, plaintext, key);
            }
            let plaintext = Zeroizing::new(plaintext.to_vec());
            tokio::task::spawn_blocking(move || {
                let _cpu = cpu;
                seal(&context, algorithm, &plaintext, key)
            })
            .await
            .map_err(|_| Error::Dependency("encryption worker failed".into()))?
        })
        .await
        .map_err(|_| Error::Dependency("encryption deadline exceeded".into()))?
    }
    pub async fn decrypt(&self, context: &KeyContext, encoded: &[u8]) -> Result<Bytes> {
        self.decrypt_inner(context, encoded, None, || Bytes::copy_from_slice(encoded))
            .await
    }

    pub(crate) async fn decrypt_bytes(
        &self,
        context: &KeyContext,
        encoded: Bytes,
    ) -> Result<Bytes> {
        // Clone the buffer handle only after validation and CPU admission.
        self.decrypt_inner(context, &encoded, None, || encoded.clone())
            .await
    }

    pub(crate) async fn decrypt_bytes_until(
        &self,
        context: &KeyContext,
        encoded: Bytes,
        deadline: tokio::time::Instant,
    ) -> Result<Bytes> {
        self.decrypt_inner(context, &encoded, Some(deadline), || encoded.clone())
            .await
    }

    async fn decrypt_inner(
        &self,
        context: &KeyContext,
        encoded: &[u8],
        caller_deadline: Option<tokio::time::Instant>,
        worker_buffer: impl FnOnce() -> Bytes,
    ) -> Result<Bytes> {
        context.validate()?;
        let deadline = Self::effective_decrypt_deadline(caller_deadline);
        let admission = Self::acquire_bounded_permits_until(
            &self.operations,
            1,
            self.encryption_cpu_wait,
            deadline,
            "decryption operations",
        )
        .await?;
        let parsed = parse(encoded)?;
        if parsed.info.index != context.index || parsed.info.object_key != context.object_key {
            return Err(corrupt("encrypted object identity mismatch"));
        }
        let Parsed { info, wrapped, .. } = parsed;
        Self::ensure_decrypt_deadline_remaining(deadline)?;
        let (key, pending_cache) = tokio::time::timeout_at(
            deadline,
            self.unwrap_data_key_cached(context, info.algorithm, &wrapped),
        )
        .await
        .map_err(|_| Error::Dependency("decryption deadline exceeded".into()))??;
        // Acquire decrypt CPU outside the dependency timeout wrapper so local CPU saturation
        // surfaces as capacity exhaustion (429) rather than a dependency timeout (503).
        let cpu = self.acquire_decrypt_cpu_until(deadline).await?;
        Self::ensure_decrypt_deadline_remaining(deadline)?;
        let opened = tokio::time::timeout_at(deadline, async {
            if encoded.len().saturating_sub(info.header_bytes as usize)
                <= SMALL_PAYLOAD_INLINE_BYTES
            {
                let _admission = admission;
                let _cpu = cpu;
                open_encoded(&info, encoded, key)
            } else {
                let encoded = worker_buffer();
                tokio::task::spawn_blocking(move || {
                    let _admission = admission;
                    let _cpu = cpu;
                    open_encoded(&info, &encoded, key)
                })
                .await
                .map_err(|_| Error::Dependency("decryption worker failed".into()))?
            }
        })
        .await
        .map_err(|_| Error::Dependency("decryption deadline exceeded".into()))??;
        self.cache_authenticated_dek(context, &wrapped, pending_cache);
        Ok(opened)
    }

    /// Authenticate and decrypt an arbitrary plaintext byte range `[range.start..range.end)`
    /// from an `S3SE`-encrypted object without downloading the full ciphertext.
    ///
    /// Reads a 4 KiB header prefix (extending only when `header_bytes > 4096`), verifies
    /// the reported object size against the header chunk directory, maps the plaintext range
    /// onto covering 64 KiB chunks, fetches only those ciphertext chunks via `store.get_ranges`,
    /// and authenticates each chunk with exact `nonce` and header `aad` (authenticating chunk 0
    /// even for an empty in-bounds range).
    pub async fn open_plaintext_range(
        &self,
        context: &KeyContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        range: std::ops::Range<u64>,
    ) -> Result<Bytes> {
        let mut results = self
            .open_plaintext_ranges(context, store, path, &[range])
            .await?;
        results
            .pop()
            .ok_or_else(|| corrupt("missing decrypted range result"))
    }

    /// Authenticate and decrypt multiple plaintext byte ranges from a single `S3SE`
    /// object using one header prefix fetch and one deduplicated `store.get_ranges` call.
    ///
    /// Bounds range count (`<= 1024`) and cumulative requested plaintext output bytes
    /// (`<= MAX_BATCH_BYTES`) before allocating, verifies reported object size against the
    /// header chunk directory, and always authenticates at least chunk 0 so header-only or
    /// tampered envelopes fail closed even on empty ranges.
    pub async fn open_plaintext_ranges(
        &self,
        context: &KeyContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        ranges: &[Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.open_plaintext_ranges_with_policy(
            context,
            store,
            path,
            ranges,
            self.physical_read_cost_model.policy,
        )
        .await
    }

    pub async fn open_plaintext_ranges_with_policy(
        &self,
        context: &KeyContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        ranges: &[Range<u64>],
        policy: PhysicalReadPolicy,
    ) -> Result<Vec<Bytes>> {
        self.open_plaintext_ranges_inner_with_options(
            context,
            store,
            path,
            ranges,
            None,
            false,
            self.physical_read_cost_model.max_coalesced_span_bytes,
            policy,
            None,
        )
        .await
        .map_err(ClassifiedRangeError::into_error)
    }

    /// Authenticate and decrypt multiple plaintext byte ranges from a manifest-bound
    /// `S3SE` object, caching verified envelope headers to eliminate repeat header GETs.
    ///
    /// On cache miss, fetches the header prefix, verifies `object_size` and
    /// Extract a detached `S3SE` range descriptor from fully encoded immutable object bytes.
    ///
    /// Returns `Ok(None)` for legacy unencrypted `S3SV` payloads. Any malformed `S3SE` header,
    /// scope mismatch, length mismatch, or digest mismatch fails closed with `Error::Corrupt`.
    pub fn extract_range_descriptor(
        &self,
        reference: &s3v_proto::ObjectRef,
        plaintext_bytes: u64,
        encoded: &[u8],
    ) -> Result<Option<s3v_format::EnvelopeRangeDescriptor>> {
        if !encoded.starts_with(MAGIC) {
            return Ok(None);
        }
        let context =
            s3v_format::layout::encryption_context(&reference.key).map_err(Error::from)?;
        let parsed = parse_inner(encoded, ParseMode::FullObject)?;
        if parsed.info.index != context.index || parsed.info.object_key != context.object_key {
            return Err(corrupt("encrypted object identity mismatch"));
        }
        if parsed.info.plaintext_bytes != plaintext_bytes {
            return Err(corrupt("encrypted envelope plaintext length mismatch"));
        }
        let expected_encoded = expected_encoded_object_bytes(&parsed.info)?;
        if expected_encoded != reference.bytes || encoded.len() as u64 != reference.bytes {
            return Err(corrupt("encrypted envelope size mismatch"));
        }
        let object_sha256 = s3v_format::decode_hex_sha256(&reference.sha256)
            .ok_or_else(|| corrupt("invalid object reference checksum"))?;
        let actual_object_sha256: [u8; 32] = Sha256::digest(encoded).into();
        if actual_object_sha256 != object_sha256 {
            return Err(corrupt("object reference checksum mismatch"));
        }
        // Detach the header so descriptors never retain a full ciphertext allocation.
        let header = Bytes::copy_from_slice(parsed.header);
        let descriptor = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
            reference.bytes,
            plaintext_bytes,
            object_sha256,
            header,
        )
        .map_err(|_| corrupt("invalid envelope range descriptor"))?;
        Ok(Some(descriptor))
    }

    /// `expected_encoded_object_bytes(&info)` equal `target.expected_bytes`, verifies
    /// `sha256(header_bytes)` against `target.expected_header_sha256` if provided,
    /// authenticates chunk 0 alongside any requested covering chunks in one
    /// `store.get_ranges` call, and caches the verified header. On cache hit or
    /// verified checkpoint descriptor, skips header prefix GETs completely and
    /// fetches only covering ciphertext chunks.
    pub async fn open_plaintext_ranges_verified(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        target: &VerifiedRangeTarget,
        ranges: &[Range<usize>],
    ) -> Result<Vec<Bytes>> {
        self.open_plaintext_ranges_verified_with_policy(
            context,
            store,
            path,
            target,
            ranges,
            self.physical_read_cost_model.policy,
        )
        .await
    }

    /// Range decryption using an optional persisted `S3SE` range descriptor for zero-RTT
    /// cold encrypted range reads. Fails closed before KMS unwrap on any descriptor mismatch.
    pub async fn open_plaintext_ranges_with_descriptor(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        target: &DescriptorRangeTarget<'_>,
        ranges: &[Range<usize>],
    ) -> Result<Vec<Bytes>> {
        self.open_plaintext_ranges_with_descriptor_classified_with_options(
            context,
            store,
            path,
            target,
            ranges,
            target.expected_header_sha256.is_some(),
            self.physical_read_cost_model.policy,
            None,
        )
        .await
        .map_err(ClassifiedRangeError::into_error)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn open_plaintext_ranges_verified_classified(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        target: &VerifiedRangeTarget,
        ranges: &[Range<usize>],
    ) -> std::result::Result<Vec<Bytes>, ClassifiedRangeError> {
        let descriptor_target = DescriptorRangeTarget::from(target);
        self.open_plaintext_ranges_with_descriptor_classified_with_options(
            context,
            store,
            path,
            &descriptor_target,
            ranges,
            target.expected_header_sha256.is_some(),
            self.physical_read_cost_model.policy,
            None,
        )
        .await
    }

    pub(crate) async fn open_plaintext_ranges_verified_classified_until(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        target: &VerifiedRangeTarget,
        ranges: &[Range<usize>],
        deadline: tokio::time::Instant,
    ) -> std::result::Result<Vec<Bytes>, ClassifiedRangeError> {
        let descriptor_target = DescriptorRangeTarget::from(target);
        self.open_plaintext_ranges_with_descriptor_classified_until(
            context,
            store,
            path,
            &descriptor_target,
            ranges,
            deadline,
        )
        .await
    }

    pub(crate) async fn open_plaintext_ranges_with_descriptor_classified_until(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        target: &DescriptorRangeTarget<'_>,
        ranges: &[Range<usize>],
        deadline: tokio::time::Instant,
    ) -> std::result::Result<Vec<Bytes>, ClassifiedRangeError> {
        self.open_plaintext_ranges_with_descriptor_classified_with_options(
            context,
            store,
            path,
            target,
            ranges,
            target.expected_header_sha256.is_some(),
            self.physical_read_cost_model.policy,
            Some(deadline),
        )
        .await
    }

    pub async fn open_plaintext_ranges_verified_with_policy(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        target: &VerifiedRangeTarget,
        ranges: &[Range<usize>],
        policy: PhysicalReadPolicy,
    ) -> Result<Vec<Bytes>> {
        let descriptor_target = DescriptorRangeTarget::from(target);
        self.open_plaintext_ranges_with_descriptor_classified_with_options(
            context,
            store,
            path,
            &descriptor_target,
            ranges,
            false,
            policy,
            None,
        )
        .await
        .map_err(ClassifiedRangeError::into_error)
    }

    #[allow(clippy::too_many_arguments)]
    async fn open_plaintext_ranges_with_descriptor_classified_with_options(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        target: &DescriptorRangeTarget<'_>,
        ranges: &[Range<usize>],
        verify_store_header_on_warm_mismatch: bool,
        policy: PhysicalReadPolicy,
        caller_deadline: Option<tokio::time::Instant>,
    ) -> std::result::Result<Vec<Bytes>, ClassifiedRangeError> {
        let key_context = KeyContext {
            index: context.index.clone(),
            object_key: context.object_key.clone(),
        };
        key_context
            .validate()
            .map_err(ClassifiedRangeError::Other)?;
        if ranges.len() > MAX_PLAINTEXT_RANGES {
            return Err(ClassifiedRangeError::Other(Error::Invalid(
                "plaintext range batch exceeds limit".into(),
            )));
        }
        let mut u64_ranges = Vec::with_capacity(ranges.len());
        for range in ranges {
            let start = u64::try_from(range.start).map_err(|_| {
                ClassifiedRangeError::Other(corrupt("plaintext range offset overflow"))
            })?;
            let end = u64::try_from(range.end).map_err(|_| {
                ClassifiedRangeError::Other(corrupt("plaintext range offset overflow"))
            })?;
            u64_ranges.push(start..end);
        }
        self.open_plaintext_ranges_inner_with_options(
            &key_context,
            store,
            path,
            &u64_ranges,
            Some(target),
            verify_store_header_on_warm_mismatch,
            self.physical_read_cost_model.max_coalesced_span_bytes,
            policy,
            caller_deadline,
        )
        .await
    }

    async fn fetch_envelope_header_bytes_bounded(
        &self,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        expected_object_bytes: Option<u64>,
        probe_bytes: u64,
        deadline: tokio::time::Instant,
    ) -> std::result::Result<FetchedEnvelopeHeader, ClassifiedRangeError> {
        let probe_end = header_prefix_probe_end(expected_object_bytes, probe_bytes);
        let probe_len = usize::try_from(probe_end)
            .map_err(|_| ClassifiedRangeError::Other(corrupt("header probe length overflow")))?;
        let prefix_units = self
            .range_cipher_buffer_units_for_bytes(probe_len)
            .map_err(ClassifiedRangeError::Other)?;
        let prefix_permit = if prefix_units > 0 {
            Some(
                Self::acquire_bounded_permits_until(
                    &self.range_cipher_buffer_units,
                    u32::try_from(prefix_units).unwrap_or(u32::MAX),
                    self.encryption_cpu_wait,
                    deadline,
                    "decryption range buffer",
                )
                .await
                .map_err(ClassifiedRangeError::Other)?,
            )
        } else {
            None
        };
        Self::ensure_decrypt_deadline_remaining(deadline).map_err(ClassifiedRangeError::Other)?;
        let initial_res = tokio::time::timeout_at(
            deadline,
            store.get_opts(
                path,
                ::object_store::GetOptions {
                    range: Some(::object_store::GetRange::Bounded(0..probe_end)),
                    ..Default::default()
                },
            ),
        )
        .await
        .map_err(|_| {
            ClassifiedRangeError::Other(Error::Dependency("decryption deadline exceeded".into()))
        })?
        .map_err(|e| {
            ClassifiedRangeError::from_ciphertext_io(map_object_store_error(
                "envelope header prefix read",
                e,
            ))
        })?;
        let object_size = initial_res.meta.size;
        if let Some(expected) = expected_object_bytes
            && object_size != expected
        {
            return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                "encrypted envelope size mismatch",
            )));
        }
        let initial = collect_bounded_get_result(
            initial_res,
            0,
            probe_len,
            "envelope header prefix read",
            deadline,
        )
        .await?;
        if initial.len() < FIXED_HEADER {
            return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                "truncated encrypted envelope header",
            )));
        }
        let header_bytes = peek_envelope_header_bytes(&initial)
            .map_err(ClassifiedRangeError::from_ciphertext_io)?;
        if initial.len() >= header_bytes {
            // Slice cleanly inside `initial` under `prefix_permit`; cache/detach copies later.
            return Ok(FetchedEnvelopeHeader {
                header_bytes: initial.slice(..header_bytes),
                prefetched_prefix: initial,
                object_size,
                prefix_permit,
                prefix_units,
            });
        }
        if (initial.len() as u64) < probe_end {
            return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                "truncated encrypted envelope header",
            )));
        }
        // Fail fast before any extension read if the final header itself cannot fit the buffer limit.
        let retained_units = self
            .range_cipher_buffer_units_for_bytes(header_bytes)
            .map_err(ClassifiedRangeError::Other)?;
        let tail_len = header_bytes - initial.len();
        let peak_bytes = initial
            .len()
            .saturating_add(tail_len)
            .saturating_add(header_bytes);
        let peak_units = peak_bytes.div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
        let extra_units = peak_units.saturating_sub(prefix_units);
        let extra_attempt: Option<Option<OwnedSemaphorePermit>> =
            if peak_units <= self.range_cipher_buffer_unit_limit {
                if extra_units == 0 {
                    Some(None)
                } else {
                    self.range_cipher_buffer_units
                        .clone()
                        .try_acquire_many_owned(u32::try_from(extra_units).unwrap_or(u32::MAX))
                        .ok()
                        .map(Some)
                }
            } else {
                None
            };

        if let Some(extra_permit) = extra_attempt {
            let tail_start = initial.len() as u64;
            Self::ensure_decrypt_deadline_remaining(deadline)
                .map_err(ClassifiedRangeError::Other)?;
            let tail_res = tokio::time::timeout_at(
                deadline,
                store.get_opts(
                    path,
                    ::object_store::GetOptions {
                        range: Some(::object_store::GetRange::Bounded(
                            tail_start..header_bytes as u64,
                        )),
                        ..Default::default()
                    },
                ),
            )
            .await
            .map_err(|_| {
                ClassifiedRangeError::Other(Error::Dependency(
                    "decryption deadline exceeded".into(),
                ))
            })?
            .map_err(|e| {
                ClassifiedRangeError::from_ciphertext_io(map_object_store_error(
                    "envelope header extension read",
                    e,
                ))
            })?;
            if tail_res.meta.size != object_size {
                return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                    "encrypted envelope size changed mid-read",
                )));
            }
            let tail = collect_bounded_get_result(
                tail_res,
                tail_start,
                tail_len,
                "envelope header extension read",
                deadline,
            )
            .await?;
            if tail.len() != tail_len {
                return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                    "truncated encrypted envelope header",
                )));
            }
            let mut combined = Vec::with_capacity(header_bytes);
            combined.extend_from_slice(&initial);
            combined.extend_from_slice(&tail);
            // Release input buffers before splitting down to the retained header permit count.
            drop(initial);
            drop(tail);
            let combined = Bytes::from(combined);
            let mut combined_permit = match (prefix_permit, extra_permit) {
                (Some(mut p), Some(e)) => {
                    p.merge(e);
                    Some(p)
                }
                (Some(p), None) | (None, Some(p)) => Some(p),
                (None, None) => None,
            };
            let retained_permit = if retained_units == 0 {
                None
            } else {
                combined_permit
                    .as_mut()
                    .and_then(|p| p.split(retained_units))
                    .or_else(|| combined_permit.take())
            };
            return Ok(FetchedEnvelopeHeader {
                header_bytes: combined.clone(),
                prefetched_prefix: combined,
                object_size,
                prefix_permit: retained_permit,
                prefix_units: retained_units,
            });
        }

        // Release initial buffer & prefix permit before acquiring full single-buffer budget
        // so concurrent extension readers do not deadlock holding partial permits.
        drop(initial);
        drop(prefix_permit);
        let full_permit = if retained_units > 0 {
            Some(
                Self::acquire_bounded_permits_until(
                    &self.range_cipher_buffer_units,
                    u32::try_from(retained_units).unwrap_or(u32::MAX),
                    self.encryption_cpu_wait,
                    deadline,
                    "decryption range buffer",
                )
                .await
                .map_err(ClassifiedRangeError::Other)?,
            )
        } else {
            None
        };
        Self::ensure_decrypt_deadline_remaining(deadline).map_err(ClassifiedRangeError::Other)?;
        let full_res = tokio::time::timeout_at(
            deadline,
            store.get_opts(
                path,
                ::object_store::GetOptions {
                    range: Some(::object_store::GetRange::Bounded(0..header_bytes as u64)),
                    ..Default::default()
                },
            ),
        )
        .await
        .map_err(|_| {
            ClassifiedRangeError::Other(Error::Dependency("decryption deadline exceeded".into()))
        })?
        .map_err(|e| {
            ClassifiedRangeError::from_ciphertext_io(map_object_store_error(
                "envelope header full read",
                e,
            ))
        })?;
        if full_res.meta.size != object_size {
            return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                "encrypted envelope size changed mid-read",
            )));
        }
        let full = collect_bounded_get_result(
            full_res,
            0,
            header_bytes,
            "envelope header full read",
            deadline,
        )
        .await?;
        if full.len() != header_bytes {
            return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                "truncated encrypted envelope header",
            )));
        }
        if peek_envelope_header_bytes(&full).map_err(ClassifiedRangeError::from_ciphertext_io)?
            != header_bytes
        {
            return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                "encrypted envelope header length changed mid-read",
            )));
        }
        Ok(FetchedEnvelopeHeader {
            header_bytes: full.clone(),
            prefetched_prefix: full,
            object_size,
            prefix_permit: full_permit,
            prefix_units: retained_units,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn resolve_envelope_header_for_ranges(
        &self,
        context: &KeyContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        verified_target: Option<&DescriptorRangeTarget<'_>>,
        verify_store_header_on_warm_mismatch: bool,
        prefetch_chunk_zero: bool,
        deadline: tokio::time::Instant,
    ) -> std::result::Result<ResolvedEnvelopeHeader, ClassifiedRangeError> {
        let probe_bytes = if prefetch_chunk_zero {
            HEADER_PLUS_CHUNK0_PREFETCH_BYTES
        } else {
            HEADER_PREFIX_FAST_BYTES
        };
        if let Some(target) = verified_target {
            let cache_key = VerifiedHeaderCacheKey {
                tenant: context.index.tenant.clone(),
                index: context.index.index.clone(),
                object_key: context.object_key.clone(),
                expected_bytes: target.expected_bytes,
            };
            if let Some(desc) = target.descriptor {
                match target.descriptor_provenance {
                    RangeDescriptorProvenance::AuthenticatedCheckpoint => {
                        if !is_protected_checkpoint_object_key(&context.index, &context.object_key)
                        {
                            return Err(ClassifiedRangeError::Other(corrupt(
                                "range descriptor requires a protected checkpoint object key",
                            )));
                        }
                    }
                    RangeDescriptorProvenance::UnverifiedCaller => {
                        if target.expected_header_sha256 != Some(desc.header_sha256()) {
                            return Err(ClassifiedRangeError::Other(corrupt(
                                "unverified range descriptor requires matching expected_header_sha256",
                            )));
                        }
                    }
                }
                desc.validate_structure().map_err(|_| {
                    ClassifiedRangeError::Other(corrupt("invalid envelope range descriptor"))
                })?;
                if desc.encoded_bytes() != target.expected_bytes {
                    return Err(ClassifiedRangeError::Other(corrupt(
                        "envelope range descriptor encoded_bytes mismatch",
                    )));
                }
                if target.expected_object_sha256 != Some(desc.object_sha256()) {
                    return Err(ClassifiedRangeError::Other(corrupt(
                        "envelope range descriptor object_sha256 mismatch",
                    )));
                }
                if let Some(expected_hdr_sha) = target.expected_header_sha256
                    && desc.header_sha256() != expected_hdr_sha
                {
                    return Err(ClassifiedRangeError::Other(corrupt(
                        "envelope range descriptor header_sha256 mismatch",
                    )));
                }
                let parsed = parse_inner(desc.header(), ParseMode::HeaderOnlyExact)
                    .map_err(ClassifiedRangeError::Other)?;
                if parsed.info.index != context.index
                    || parsed.info.object_key != context.object_key
                {
                    return Err(ClassifiedRangeError::Other(corrupt(
                        "encrypted object identity mismatch",
                    )));
                }
                if parsed.info.plaintext_bytes != desc.plaintext_bytes() {
                    return Err(ClassifiedRangeError::Other(corrupt(
                        "envelope range descriptor plaintext_bytes mismatch",
                    )));
                }
                let expected_size = expected_encoded_object_bytes(&parsed.info)
                    .map_err(ClassifiedRangeError::Other)?;
                if expected_size != target.expected_bytes {
                    return Err(ClassifiedRangeError::Other(corrupt(
                        "encrypted envelope size mismatch",
                    )));
                }
                let (cached, _) = self.verified_header_cache.get(&cache_key);
                if let Some(entry) = cached
                    && entry.header_sha256 != desc.header_sha256()
                {
                    return Err(ClassifiedRangeError::Other(corrupt(
                        "envelope range descriptor conflicts with cached header",
                    )));
                }
                return Ok(ResolvedEnvelopeHeader {
                    info: parsed.info,
                    wrapped: parsed.wrapped,
                    header_bytes: desc.header_bytes(),
                    prefetched_prefix: Bytes::new(),
                    source: HeaderSource::CheckpointDescriptor,
                    pending_cache: None,
                    prefix_permit: None,
                    prefix_units: 0,
                });
            }
            let (cached, evict_epoch) = self.verified_header_cache.get(&cache_key);
            if let Some(entry) = cached {
                let digest_mismatch = target
                    .expected_header_sha256
                    .is_some_and(|expected_sha| entry.header_sha256 != expected_sha);
                if digest_mismatch {
                    if !verify_store_header_on_warm_mismatch {
                        return Err(ClassifiedRangeError::CiphertextCorrupt(corrupt(
                            "encrypted envelope header sha256 mismatch",
                        )));
                    }
                    // Conflicting warm header for this key (e.g., inconsistent caller reference on
                    // a local disk resident): ignore the warm entry and authenticate `store`'s
                    // actual header directly against `expected_header_sha256`.
                } else {
                    if entry.header_bytes.len() != entry.header_bytes_len {
                        return Err(ClassifiedRangeError::Other(corrupt(
                            "cached encrypted header length mismatch",
                        )));
                    }
                    return Ok(ResolvedEnvelopeHeader {
                        info: entry.info,
                        wrapped: entry.wrapped,
                        header_bytes: entry.header_bytes,
                        prefetched_prefix: Bytes::new(),
                        source: HeaderSource::VerifiedCache,
                        pending_cache: None,
                        prefix_permit: None,
                        prefix_units: 0,
                    });
                }
            }

            let fetched = self
                .fetch_envelope_header_bytes_bounded(
                    store,
                    path,
                    Some(target.expected_bytes),
                    HEADER_PLUS_CHUNK0_PREFETCH_BYTES,
                    deadline,
                )
                .await?;
            let header_sha256: [u8; 32] = Sha256::digest(&fetched.header_bytes).into();
            if let Some(expected_sha) = target.expected_header_sha256
                && header_sha256 != expected_sha
            {
                return Err(ClassifiedRangeError::CiphertextCorrupt(corrupt(
                    "encrypted envelope header sha256 mismatch",
                )));
            }
            let header_authenticated = target.expected_header_sha256.is_some();
            let classify_after_digest = |err| {
                if header_authenticated {
                    ClassifiedRangeError::Other(err)
                } else {
                    ClassifiedRangeError::from_ciphertext_io(err)
                }
            };
            let (info, wrapped) = parse_and_validate_header(&fetched.header_bytes, context)
                .map_err(classify_after_digest)?;
            let expected_size =
                expected_encoded_object_bytes(&info).map_err(classify_after_digest)?;
            if fetched.object_size != target.expected_bytes
                || expected_size != target.expected_bytes
            {
                return Err(classify_after_digest(corrupt(
                    "encrypted envelope size mismatch",
                )));
            }
            return Ok(ResolvedEnvelopeHeader {
                info,
                wrapped,
                header_bytes: fetched.header_bytes,
                prefetched_prefix: fetched.prefetched_prefix,
                source: HeaderSource::Fetched,
                pending_cache: Some((cache_key, evict_epoch, header_sha256)),
                prefix_permit: fetched.prefix_permit,
                prefix_units: fetched.prefix_units,
            });
        }

        let fetched = self
            .fetch_envelope_header_bytes_bounded(store, path, None, probe_bytes, deadline)
            .await?;
        let (info, wrapped) = parse_and_validate_header(&fetched.header_bytes, context)
            .map_err(ClassifiedRangeError::from_ciphertext_io)?;
        let expected_size = expected_encoded_object_bytes(&info)
            .map_err(ClassifiedRangeError::from_ciphertext_io)?;
        if fetched.object_size != expected_size {
            return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                "encrypted envelope size mismatch",
            )));
        }
        Ok(ResolvedEnvelopeHeader {
            info,
            wrapped,
            header_bytes: fetched.header_bytes,
            prefetched_prefix: fetched.prefetched_prefix,
            source: HeaderSource::Fetched,
            pending_cache: None,
            prefix_permit: fetched.prefix_permit,
            prefix_units: fetched.prefix_units,
        })
    }

    #[cfg(test)]
    async fn open_plaintext_ranges_inner_with_max_span(
        &self,
        context: &KeyContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        ranges: &[Range<u64>],
        verified_target: Option<&DescriptorRangeTarget<'_>>,
        max_coalesced_span_bytes: u64,
    ) -> Result<Vec<Bytes>> {
        self.open_plaintext_ranges_inner_with_options(
            context,
            store,
            path,
            ranges,
            verified_target,
            false,
            max_coalesced_span_bytes,
            self.physical_read_cost_model.policy,
            None,
        )
        .await
        .map_err(ClassifiedRangeError::into_error)
    }

    #[allow(clippy::too_many_arguments)]
    async fn open_plaintext_ranges_inner_with_options(
        &self,
        context: &KeyContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        ranges: &[Range<u64>],
        verified_target: Option<&DescriptorRangeTarget<'_>>,
        verify_store_header_on_warm_mismatch: bool,
        max_coalesced_span_bytes: u64,
        policy: PhysicalReadPolicy,
        caller_deadline: Option<tokio::time::Instant>,
    ) -> std::result::Result<Vec<Bytes>, ClassifiedRangeError> {
        validate_plaintext_ranges(context, ranges).map_err(ClassifiedRangeError::Other)?;
        if let Some(target) = verified_target
            && (target.expected_bytes < FIXED_HEADER as u64
                || target.expected_bytes > MAX_ENCRYPTED_BYTES as u64)
        {
            let err = corrupt("encrypted envelope size mismatch");
            return Err(if target.descriptor.is_some() {
                ClassifiedRangeError::Other(err)
            } else {
                ClassifiedRangeError::CiphertextCorrupt(err)
            });
        }
        let prefetch_chunk_zero = verified_target.is_some();
        let deadline = Self::effective_decrypt_deadline(caller_deadline);
        // Declare buffer permits before `resolved` and `fetched_map` so any early exit drops
        // ciphertext and header buffers before releasing permits.
        let mut cipher_buf_permit: Option<OwnedSemaphorePermit> = None;
        let mut resolved = self
            .resolve_envelope_header_for_ranges(
                context,
                store,
                path,
                verified_target,
                verify_store_header_on_warm_mismatch,
                prefetch_chunk_zero,
                deadline,
            )
            .await?;
        let header_externally_bound = verified_target.is_some_and(|target| {
            target.expected_header_sha256.is_some() || target.descriptor.is_some()
        });
        if header_externally_bound {
            for range in ranges {
                if range.end > resolved.info.plaintext_bytes {
                    return Err(ClassifiedRangeError::Other(corrupt(
                        "plaintext byte range out of bounds",
                    )));
                }
            }
        }
        let ensure_chunk_zero =
            verified_target.is_some() && matches!(resolved.source, HeaderSource::Fetched);
        let total_object_bytes = expected_encoded_object_bytes(&resolved.info)
            .map_err(ClassifiedRangeError::CiphertextCorrupt)?;
        let planned = plan_plaintext_range_chunks(&resolved.info, ranges, ensure_chunk_zero)
            .map_err(ClassifiedRangeError::CiphertextCorrupt)?;

        let prefetched_len = resolved.prefetched_prefix.len() as u64;
        let mut fetched_map: BTreeMap<usize, Bytes> = BTreeMap::new();
        let mut missing_chunks = Vec::new();
        let mut prev_missing_end: Option<u64> = None;
        let mut used_prefetch = false;
        for (&chunk_idx, byte_range) in &planned.unique_chunks {
            if byte_range.end <= prefetched_len {
                let slice = resolved
                    .prefetched_prefix
                    .slice(byte_range.start as usize..byte_range.end as usize);
                fetched_map.insert(chunk_idx, slice);
                used_prefetch = true;
            } else {
                if let Some(prev_end) = prev_missing_end
                    && byte_range.start < prev_end
                {
                    return Err(ClassifiedRangeError::CiphertextCorrupt(corrupt(
                        "missing chunk byte ranges out of order",
                    )));
                }
                prev_missing_end = Some(byte_range.end);
                missing_chunks.push((chunk_idx, byte_range.clone()));
            }
        }
        let mut cost_model = self.physical_read_cost_model;
        cost_model.policy = policy;
        cost_model.max_coalesced_span_bytes = max_coalesced_span_bytes;
        let mut planned_read =
            plan_missing_chunks_physical_read(missing_chunks, total_object_bytes, cost_model)
                .map_err(ClassifiedRangeError::from_ciphertext_io)?;
        let prefetched_len = resolved.prefetched_prefix.len();
        let header_len = resolved.header_bytes.len();
        let header_pre_detached = matches!(
            resolved.source,
            HeaderSource::VerifiedCache | HeaderSource::CheckpointDescriptor
        );
        let mut header_is_detached = header_pre_detached || prefetched_len == header_len;
        let mut run_atomic_fallback = false;
        if header_pre_detached {
            resolved.prefetched_prefix = Bytes::new();
            let fetch_units = self
                .range_cipher_buffer_units_for_bytes(planned_read.fetch_bytes())
                .map_err(ClassifiedRangeError::Other)?;
            cipher_buf_permit = if fetch_units > 0 {
                Some(
                    Self::acquire_bounded_permits_until(
                        &self.range_cipher_buffer_units,
                        u32::try_from(fetch_units).unwrap_or(u32::MAX),
                        self.encryption_cpu_wait,
                        deadline,
                        "decryption range buffer",
                    )
                    .await
                    .map_err(ClassifiedRangeError::Other)?,
                )
            } else {
                None
            };
        } else if used_prefetch {
            resolved.prefetched_prefix = Bytes::new();
            if planned_read.fetch_bytes() != 0 {
                let fetch_units = self
                    .range_cipher_buffer_units_for_bytes(planned_read.fetch_bytes())
                    .map_err(ClassifiedRangeError::Other)?;
                let combined_fits = resolved
                    .prefix_units
                    .checked_add(fetch_units)
                    .is_some_and(|total| total <= self.range_cipher_buffer_unit_limit);
                let immediate_extra = if combined_fits {
                    self.range_cipher_buffer_units
                        .clone()
                        .try_acquire_many_owned(u32::try_from(fetch_units).unwrap_or(u32::MAX))
                        .ok()
                } else {
                    None
                };
                if let Some(extra) = immediate_extra {
                    cipher_buf_permit = Some(extra);
                } else {
                    run_atomic_fallback = true;
                }
            }
        } else {
            let exact_total_units = self
                .range_cipher_buffer_units_for_bytes(
                    header_len.saturating_add(planned_read.fetch_bytes()),
                )
                .map_err(ClassifiedRangeError::Other)?;
            let detached_ok = if prefetched_len > header_len {
                let detach_peak_units = prefetched_len
                    .saturating_add(header_len)
                    .div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
                let detach_extra = detach_peak_units.saturating_sub(resolved.prefix_units);
                let detach_permit = if detach_peak_units <= self.range_cipher_buffer_unit_limit {
                    if detach_extra == 0 {
                        Some(None)
                    } else {
                        self.range_cipher_buffer_units
                            .clone()
                            .try_acquire_many_owned(u32::try_from(detach_extra).unwrap_or(u32::MAX))
                            .ok()
                            .map(Some)
                    }
                } else {
                    None
                };
                if let Some(detach_extra_permit) = detach_permit {
                    resolved.header_bytes = Bytes::copy_from_slice(&resolved.header_bytes);
                    resolved.prefetched_prefix = Bytes::new();
                    header_is_detached = true;
                    drop(detach_extra_permit);
                    let header_units = header_len.div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
                    if let Some(split_permit) = resolved
                        .prefix_permit
                        .as_mut()
                        .and_then(|p| p.split(header_units))
                    {
                        resolved.prefix_permit = Some(split_permit);
                        resolved.prefix_units = header_units;
                    }
                    true
                } else {
                    false
                }
            } else {
                resolved.prefetched_prefix = Bytes::new();
                true
            };
            if detached_ok {
                let held_units = resolved.prefix_units;
                let extra_units = exact_total_units.saturating_sub(held_units);
                if extra_units == 0 {
                    if held_units > exact_total_units
                        && let Some(split) = resolved
                            .prefix_permit
                            .as_mut()
                            .and_then(|p| p.split(exact_total_units))
                    {
                        resolved.prefix_permit = Some(split);
                    }
                } else if exact_total_units <= self.range_cipher_buffer_unit_limit
                    && let Ok(extra) = self
                        .range_cipher_buffer_units
                        .clone()
                        .try_acquire_many_owned(u32::try_from(extra_units).unwrap_or(u32::MAX))
                {
                    let merged = match resolved.prefix_permit.take() {
                        Some(mut held) => {
                            held.merge(extra);
                            held
                        }
                        None => extra,
                    };
                    cipher_buf_permit = Some(merged);
                } else {
                    run_atomic_fallback = true;
                }
            } else {
                run_atomic_fallback = true;
            }
        }
        if run_atomic_fallback {
            // Release all retained header/prefix buffers and permits before waiting so concurrent
            // readers cannot deadlock holding partial permits, then reserve atomically.
            let expected_header_digest: [u8; 32] = Sha256::digest(&resolved.header_bytes).into();
            fetched_map.clear();
            resolved.prefetched_prefix = Bytes::new();
            resolved.header_bytes = Bytes::new();
            resolved.prefix_permit = None;
            resolved.prefix_units = 0;
            if used_prefetch {
                planned_read = plan_missing_chunks_physical_read(
                    planned.unique_chunks.into_iter().collect(),
                    total_object_bytes,
                    cost_model,
                )
                .map_err(ClassifiedRangeError::from_ciphertext_io)?;
            }
            let full_units = self
                .range_cipher_buffer_units_for_bytes(
                    header_len.saturating_add(planned_read.fetch_bytes()),
                )
                .map_err(ClassifiedRangeError::Other)?;
            cipher_buf_permit = if full_units > 0 {
                Some(
                    Self::acquire_bounded_permits_until(
                        &self.range_cipher_buffer_units,
                        u32::try_from(full_units).unwrap_or(u32::MAX),
                        self.encryption_cpu_wait,
                        deadline,
                        "decryption range buffer",
                    )
                    .await
                    .map_err(ClassifiedRangeError::Other)?,
                )
            } else {
                None
            };
            resolved.header_bytes = fetch_exact_header_bytes(
                store,
                path,
                header_len,
                total_object_bytes,
                expected_header_digest,
                deadline,
            )
            .await?;
            header_is_detached = true;
        }

        let info = resolved.info;
        let wrapped = resolved.wrapped;
        let pending_cache = resolved.pending_cache;
        let mut active = ActiveCiphertextBuffers {
            header_bytes: resolved.header_bytes,
            fetched_map,
            _prefix_permit: resolved.prefix_permit.take(),
            _cipher_buf_permit: cipher_buf_permit,
        };

        if !matches!(planned_read, PlannedPhysicalRead::Empty) {
            Self::ensure_decrypt_deadline_remaining(deadline)
                .map_err(ClassifiedRangeError::Other)?;
        }
        tokio::time::timeout_at(
            deadline,
            execute_planned_physical_read(
                store,
                path,
                planned_read,
                &mut active.fetched_map,
                &self.range_cipher_buffer_units,
                self.range_cipher_buffer_unit_limit,
            ),
        )
        .await
        .map_err(|_| {
            ClassifiedRangeError::Other(Error::Dependency("decryption deadline exceeded".into()))
        })??;
        let total_cipher_bytes: usize = active.fetched_map.values().map(Bytes::len).sum();
        let admission = Self::acquire_bounded_permits_until(
            &self.operations,
            1,
            self.encryption_cpu_wait,
            deadline,
            "decryption operations",
        )
        .await
        .map_err(ClassifiedRangeError::Other)?;

        Self::ensure_decrypt_deadline_remaining(deadline).map_err(ClassifiedRangeError::Other)?;
        let (key, pending_dek_cache) = tokio::time::timeout_at(
            deadline,
            self.unwrap_data_key_cached(context, info.algorithm, &wrapped),
        )
        .await
        .map_err(|_| {
            ClassifiedRangeError::Other(Error::Dependency("decryption deadline exceeded".into()))
        })?
        .map_err(|err| {
            // When the persisted header SHA-256 or checkpoint descriptor already authenticated
            // `wrapped`, any unwrap failure (including wrong KEK authentication) originates from
            // KMS/KEK or descriptor mismatch, never from corrupt local ciphertext.
            if header_externally_bound {
                ClassifiedRangeError::Other(err)
            } else {
                ClassifiedRangeError::from_ciphertext_io(err)
            }
        })?;
        // Acquire decrypt CPU outside the dependency timeout wrapper so local CPU saturation
        // surfaces as capacity exhaustion (429) rather than a dependency timeout (503).
        let cpu = self
            .acquire_decrypt_cpu_until(deadline)
            .await
            .map_err(ClassifiedRangeError::Other)?;
        Self::ensure_decrypt_deadline_remaining(deadline).map_err(ClassifiedRangeError::Other)?;
        struct RetainedHeaderGuard {
            // Field drop order guarantees retained header memory drops BEFORE releasing permits.
            header_bytes: Bytes,
            _prefix_permit: Option<OwnedSemaphorePermit>,
            _cipher_buf_permit: Option<OwnedSemaphorePermit>,
        }

        struct RangeDecryptOutput {
            opened: std::result::Result<Vec<Bytes>, ClassifiedRangeError>,
            retained_header: Option<RetainedHeaderGuard>,
        }

        let ranges_owned = ranges.to_vec();
        let per_range_chunks = planned.per_range_chunks;
        let info_for_cache = info.clone();
        let wrapped_for_cache = wrapped.clone();
        let retain_header_for_cache = pending_cache.is_some();
        let RangeDecryptOutput {
            opened,
            mut retained_header,
        } = tokio::time::timeout_at(deadline, async {
            if total_cipher_bytes <= SMALL_PAYLOAD_INLINE_BYTES {
                let opened = open_multi_ranges_from_chunks(
                    &info,
                    &active.header_bytes,
                    &active.fetched_map,
                    &ranges_owned,
                    &per_range_chunks,
                    key,
                )
                .map_err(ClassifiedRangeError::from_ciphertext_io);
                let ActiveCiphertextBuffers {
                    header_bytes,
                    fetched_map,
                    _prefix_permit,
                    _cipher_buf_permit,
                } = active;
                drop(fetched_map);
                drop(cpu);
                drop(admission);
                let retained_header = if retain_header_for_cache && opened.is_ok() {
                    Some(RetainedHeaderGuard {
                        header_bytes,
                        _prefix_permit,
                        _cipher_buf_permit,
                    })
                } else {
                    drop(header_bytes);
                    drop(_prefix_permit);
                    drop(_cipher_buf_permit);
                    None
                };
                Ok::<RangeDecryptOutput, ClassifiedRangeError>(RangeDecryptOutput {
                    opened,
                    retained_header,
                })
            } else {
                tokio::task::spawn_blocking(move || {
                    let opened = open_multi_ranges_from_chunks(
                        &info,
                        &active.header_bytes,
                        &active.fetched_map,
                        &ranges_owned,
                        &per_range_chunks,
                        key,
                    )
                    .map_err(ClassifiedRangeError::from_ciphertext_io);
                    let ActiveCiphertextBuffers {
                        header_bytes,
                        fetched_map,
                        _prefix_permit,
                        _cipher_buf_permit,
                    } = active;
                    drop(fetched_map);
                    drop(cpu);
                    drop(admission);
                    let retained_header = if retain_header_for_cache && opened.is_ok() {
                        Some(RetainedHeaderGuard {
                            header_bytes,
                            _prefix_permit,
                            _cipher_buf_permit,
                        })
                    } else {
                        drop(header_bytes);
                        drop(_prefix_permit);
                        drop(_cipher_buf_permit);
                        None
                    };
                    RangeDecryptOutput {
                        opened,
                        retained_header,
                    }
                })
                .await
                .map_err(|_| {
                    ClassifiedRangeError::Other(Error::Dependency(
                        "decryption worker failed".into(),
                    ))
                })
            }
        })
        .await
        .map_err(|_| {
            ClassifiedRangeError::Other(Error::Dependency("decryption deadline exceeded".into()))
        })??;
        #[cfg(test)]
        if let Some((entered, release)) = &self.post_decrypt_before_cache_gate {
            entered.notify_one();
            release.notified().await;
        }
        let opened = match opened {
            Ok(opened) => opened,
            Err(err) => {
                drop(retained_header);
                return Err(err);
            }
        };
        if let (Some((cache_key, evict_epoch, header_sha256)), Some(guard)) =
            (pending_cache, retained_header.take())
        {
            let RetainedHeaderGuard {
                header_bytes,
                _prefix_permit,
                _cipher_buf_permit,
            } = guard;
            if header_is_detached {
                self.verified_header_cache.insert_if_epoch(
                    cache_key,
                    CachedVerifiedEnvelopeHeader {
                        info: info_for_cache,
                        wrapped: wrapped_for_cache.clone(),
                        header_bytes_len: header_bytes.len(),
                        header_bytes,
                        header_sha256,
                    },
                    evict_epoch,
                );
            } else {
                let copy_units = header_bytes.len().div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
                let copy_permit = if copy_units == 0 {
                    Ok(None)
                } else {
                    self.range_cipher_buffer_units
                        .clone()
                        .try_acquire_many_owned(u32::try_from(copy_units).unwrap_or(u32::MAX))
                        .map(Some)
                };
                if let Ok(copy_permit) = copy_permit {
                    let detached = Bytes::copy_from_slice(&header_bytes);
                    drop(header_bytes);
                    drop(_prefix_permit);
                    drop(_cipher_buf_permit);
                    self.verified_header_cache.insert_if_epoch(
                        cache_key,
                        CachedVerifiedEnvelopeHeader {
                            info: info_for_cache,
                            wrapped: wrapped_for_cache.clone(),
                            header_bytes_len: detached.len(),
                            header_bytes: detached,
                            header_sha256,
                        },
                        evict_epoch,
                    );
                    drop(copy_permit);
                } else {
                    drop(header_bytes);
                    drop(_prefix_permit);
                    drop(_cipher_buf_permit);
                }
            }
        }
        self.cache_authenticated_dek(context, &wrapped_for_cache, pending_dek_cache);
        Ok(opened)
    }
}

struct FetchedEnvelopeHeader {
    // Field drop order guarantees header/prefix buffers drop BEFORE releasing `prefix_permit`.
    header_bytes: Bytes,
    prefetched_prefix: Bytes,
    object_size: u64,
    prefix_permit: Option<OwnedSemaphorePermit>,
    prefix_units: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeaderSource {
    Fetched,
    VerifiedCache,
    CheckpointDescriptor,
}

struct ResolvedEnvelopeHeader {
    info: EnvelopeInfo,
    wrapped: WrappedKey,
    header_bytes: Bytes,
    prefetched_prefix: Bytes,
    source: HeaderSource,
    pending_cache: Option<(VerifiedHeaderCacheKey, u64, [u8; 32])>,
    prefix_permit: Option<OwnedSemaphorePermit>,
    prefix_units: usize,
}

struct ActiveCiphertextBuffers {
    // Field drop order guarantees all ciphertext and header allocations drop BEFORE
    // releasing `_prefix_permit` and `_cipher_buf_permit` across any pre-worker exit.
    header_bytes: Bytes,
    fetched_map: BTreeMap<usize, Bytes>,
    _prefix_permit: Option<OwnedSemaphorePermit>,
    _cipher_buf_permit: Option<OwnedSemaphorePermit>,
}

type CoalescedChunkSpans = Vec<(Range<u64>, Vec<(usize, Range<usize>)>)>;

enum PlannedPhysicalRead {
    Empty,
    Ranges {
        missing_chunks: Vec<(usize, Range<u64>)>,
        fetch_bytes: usize,
    },
    MergedSpans {
        coalesced: CoalescedChunkSpans,
        fetch_bytes: usize,
    },
    FullObject {
        missing_chunks: Vec<(usize, Range<u64>)>,
        first_missing_start: u64,
        total_object_bytes: u64,
        expected_tail_len: usize,
    },
}

impl PlannedPhysicalRead {
    fn fetch_bytes(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Ranges { fetch_bytes, .. } | Self::MergedSpans { fetch_bytes, .. } => {
                *fetch_bytes
            }
            Self::FullObject {
                expected_tail_len, ..
            } => *expected_tail_len,
        }
    }
}

fn worst_case_get_ranges_backing_bytes<'a>(
    ranges: impl IntoIterator<Item = &'a Range<u64>>,
) -> Result<usize> {
    let mut total_bytes = 0usize;
    let mut active_span: Option<Range<u64>> = None;
    for range in ranges {
        let _ = usize::try_from(range.end - range.start)
            .map_err(|_| corrupt("chunk range length overflow"))?;
        match active_span.as_mut() {
            Some(span)
                if range.start
                    <= span
                        .end
                        .saturating_add(OBJECT_STORE_GET_RANGES_COALESCE_BYTES) =>
            {
                span.end = span.end.max(range.end);
            }
            Some(span) => {
                let len = usize::try_from(span.end - span.start)
                    .map_err(|_| corrupt("coalesced span length overflow"))?;
                total_bytes = total_bytes
                    .checked_add(len)
                    .ok_or_else(|| corrupt("coalesced span length overflow"))?;
                *span = range.clone();
            }
            None => active_span = Some(range.clone()),
        }
    }
    if let Some(span) = active_span {
        let len = usize::try_from(span.end - span.start)
            .map_err(|_| corrupt("coalesced span length overflow"))?;
        total_bytes = total_bytes
            .checked_add(len)
            .ok_or_else(|| corrupt("coalesced span length overflow"))?;
    }
    Ok(total_bytes)
}

fn plan_missing_chunks_physical_read(
    missing_chunks: Vec<(usize, Range<u64>)>,
    total_object_bytes: u64,
    cost_model: PhysicalReadCostModel,
) -> Result<PlannedPhysicalRead> {
    if missing_chunks.is_empty() {
        return Ok(PlannedPhysicalRead::Empty);
    }
    let first_missing_start = missing_chunks
        .first()
        .ok_or_else(|| corrupt("missing chunk list unexpectedly empty"))?
        .1
        .start;
    let last_missing_end = missing_chunks
        .last()
        .ok_or_else(|| corrupt("missing chunk list unexpectedly empty"))?
        .1
        .end;
    if last_missing_end > total_object_bytes || first_missing_start >= total_object_bytes {
        return Err(corrupt("ciphertext chunk exceeds encoded object length"));
    }

    let (strategy, precomputed_coalesced) = match cost_model.policy {
        PhysicalReadPolicy::Force(strategy) => (strategy, None),
        PhysicalReadPolicy::Adaptive => {
            let coalesced = coalesce_missing_chunk_ranges(
                &missing_chunks,
                cost_model.max_coalesced_span_bytes,
                DEFAULT_MAX_COALESCE_GAP_BYTES,
            )?;
            let missing_chunk_bytes: u64 =
                missing_chunks.iter().map(|(_, r)| r.end - r.start).sum();
            let coalesced_span_bytes: u64 = coalesced
                .iter()
                .map(|(span, _)| span.end - span.start)
                .sum();
            let remaining_tail_bytes = total_object_bytes
                .checked_sub(first_missing_start)
                .ok_or_else(|| corrupt("ciphertext tail offset overflow"))?;
            let inputs = PhysicalReadInputs {
                missing_chunk_count: missing_chunks.len(),
                missing_chunk_bytes,
                coalesced_span_count: coalesced.len(),
                coalesced_span_bytes,
                remaining_tail_bytes,
                total_object_bytes,
                expected_waves: 1,
                rtt_ms: cost_model.rtt_ms,
                bandwidth_mib_per_s: cost_model.bandwidth_mib_per_s,
                decrypt_mib_per_s: cost_model.decrypt_mib_per_s,
                max_coalesced_span_bytes: cost_model.max_coalesced_span_bytes,
                max_full_object_read_bytes: cost_model.max_full_object_read_bytes,
            };
            (plan_physical_read(inputs), Some(coalesced))
        }
    };

    match strategy {
        PhysicalReadStrategy::Ranges => {
            let fetch_bytes =
                worst_case_get_ranges_backing_bytes(missing_chunks.iter().map(|(_, range)| range))?;
            Ok(PlannedPhysicalRead::Ranges {
                missing_chunks,
                fetch_bytes,
            })
        }
        PhysicalReadStrategy::MergedSpans => {
            let coalesced = match precomputed_coalesced {
                Some(coalesced) => coalesced,
                None => coalesce_missing_chunk_ranges(
                    &missing_chunks,
                    cost_model.max_coalesced_span_bytes,
                    DEFAULT_MAX_COALESCE_GAP_BYTES,
                )?,
            };
            let fetch_bytes =
                worst_case_get_ranges_backing_bytes(coalesced.iter().map(|(span, _)| span))?;
            Ok(PlannedPhysicalRead::MergedSpans {
                coalesced,
                fetch_bytes,
            })
        }
        PhysicalReadStrategy::FullObject => {
            let expected_tail_len = usize::try_from(total_object_bytes - first_missing_start)
                .map_err(|_| corrupt("full object tail span length overflow"))?;
            if expected_tail_len == 0 {
                return Err(corrupt("empty full object tail span"));
            }
            Ok(PlannedPhysicalRead::FullObject {
                missing_chunks,
                first_missing_start,
                total_object_bytes,
                expected_tail_len,
            })
        }
    }
}

enum NormalizedSource {
    Bytes(Bytes),
    Vec(Vec<u8>),
}

impl AsRef<[u8]> for NormalizedSource {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Bytes(bytes) => bytes.as_ref(),
            Self::Vec(vec) => vec.as_slice(),
        }
    }
}

enum BoundedSlice {
    Tight(Bytes),
    NeedsCopy(NormalizedSource),
}

fn classify_bounded_slice(bytes: Bytes, expected_len: usize) -> Result<BoundedSlice> {
    if bytes.len() != expected_len {
        return Err(corrupt("object store range length mismatch"));
    }
    if expected_len == 0 {
        return Ok(BoundedSlice::Tight(Bytes::new()));
    }
    if !bytes.is_unique() {
        return Ok(BoundedSlice::NeedsCopy(NormalizedSource::Bytes(bytes)));
    }
    // `bytes.is_unique()` guarantees `Vec::from(bytes)` reclaims the existing
    // allocation without allocating and exposes its full original capacity,
    // including any consumed prefix omitted by `BytesMut::capacity()`.
    let vec = Vec::from(bytes);
    if vec.capacity() <= expected_len {
        Ok(BoundedSlice::Tight(Bytes::from(vec)))
    } else {
        Ok(BoundedSlice::NeedsCopy(NormalizedSource::Vec(vec)))
    }
}

fn try_acquire_normalization_units(
    units_sem: &Arc<Semaphore>,
    unit_limit: usize,
    copy_bytes: usize,
) -> std::result::Result<Option<OwnedSemaphorePermit>, ClassifiedRangeError> {
    if copy_bytes == 0 {
        return Ok(None);
    }
    let copy_units = copy_bytes.div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
    if copy_units > unit_limit {
        return Err(ClassifiedRangeError::Other(Error::Capacity(
            "decryption range buffer".into(),
        )));
    }
    let units_u32 = u32::try_from(copy_units).unwrap_or(u32::MAX);
    units_sem
        .clone()
        .try_acquire_many_owned(units_u32)
        .map(Some)
        .map_err(|_| ClassifiedRangeError::Other(Error::Capacity("decryption range buffer".into())))
}

// Note: local disk ciphertext backends enforce an independent cancellation-safe buffer
// budget inside their blocking workers so detached reads remain bounded after future drops.
async fn execute_planned_physical_read(
    store: &dyn ::object_store::ObjectStore,
    path: &::object_store::path::Path,
    planned: PlannedPhysicalRead,
    fetched_map: &mut BTreeMap<usize, Bytes>,
    range_cipher_buffer_units: &Arc<Semaphore>,
    range_cipher_buffer_unit_limit: usize,
) -> std::result::Result<(), ClassifiedRangeError> {
    match planned {
        PlannedPhysicalRead::Empty => Ok(()),
        PlannedPhysicalRead::Ranges { missing_chunks, .. } => {
            let single_ranges: Vec<Range<u64>> = missing_chunks
                .iter()
                .map(|(_, range)| range.clone())
                .collect();
            let fetched = store.get_ranges(path, &single_ranges).await.map_err(|e| {
                ClassifiedRangeError::from_ciphertext_io(map_object_store_error(
                    "envelope chunk range read",
                    e,
                ))
            })?;
            if fetched.len() != missing_chunks.len() {
                return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                    "object store range count mismatch",
                )));
            }
            let mut classified = Vec::with_capacity(missing_chunks.len());
            let mut copy_bytes = 0usize;
            for ((chunk_idx, expected_range), chunk_bytes) in
                missing_chunks.into_iter().zip(fetched)
            {
                let expected_len = usize::try_from(expected_range.end - expected_range.start)
                    .map_err(|_| {
                        ClassifiedRangeError::from_ciphertext_io(corrupt(
                            "chunk range length overflow",
                        ))
                    })?;
                let bounded = classify_bounded_slice(chunk_bytes, expected_len)
                    .map_err(ClassifiedRangeError::from_ciphertext_io)?;
                if matches!(bounded, BoundedSlice::NeedsCopy(_)) {
                    copy_bytes = copy_bytes.saturating_add(expected_len);
                }
                classified.push((chunk_idx, bounded));
            }
            let norm_permit = try_acquire_normalization_units(
                range_cipher_buffer_units,
                range_cipher_buffer_unit_limit,
                copy_bytes,
            )?;
            let mut copied = Vec::with_capacity(classified.len());
            for (chunk_idx, slice) in classified {
                let tight = match slice {
                    BoundedSlice::Tight(b) => b,
                    BoundedSlice::NeedsCopy(b) => Bytes::copy_from_slice(b.as_ref()),
                };
                copied.push((chunk_idx, tight));
            }
            drop(norm_permit);
            for (chunk_idx, tight) in copied {
                fetched_map.insert(chunk_idx, tight);
            }
            Ok(())
        }
        PlannedPhysicalRead::MergedSpans { coalesced, .. } => {
            let span_ranges: Vec<Range<u64>> =
                coalesced.iter().map(|(span, _)| span.clone()).collect();
            let fetched = store.get_ranges(path, &span_ranges).await.map_err(|e| {
                ClassifiedRangeError::from_ciphertext_io(map_object_store_error(
                    "envelope chunk range read",
                    e,
                ))
            })?;
            if fetched.len() != coalesced.len() {
                return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                    "object store range count mismatch",
                )));
            }
            let mut classified = Vec::with_capacity(coalesced.len());
            let mut copy_bytes = 0usize;
            for ((span, local_chunks), span_bytes) in coalesced.into_iter().zip(fetched) {
                let expected_len = usize::try_from(span.end - span.start).map_err(|_| {
                    ClassifiedRangeError::from_ciphertext_io(corrupt(
                        "coalesced span length overflow",
                    ))
                })?;
                let bounded = classify_bounded_slice(span_bytes, expected_len)
                    .map_err(ClassifiedRangeError::from_ciphertext_io)?;
                for (_, local_range) in &local_chunks {
                    if local_range.end > expected_len {
                        return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                            "coalesced chunk range out of bounds",
                        )));
                    }
                    if matches!(bounded, BoundedSlice::NeedsCopy(_)) {
                        copy_bytes = copy_bytes.saturating_add(local_range.len());
                    }
                }
                classified.push((local_chunks, bounded));
            }
            let norm_permit = try_acquire_normalization_units(
                range_cipher_buffer_units,
                range_cipher_buffer_unit_limit,
                copy_bytes,
            )?;
            let mut copied = Vec::new();
            for (local_chunks, span_slice) in classified {
                match span_slice {
                    BoundedSlice::Tight(span_bytes) => {
                        for (chunk_idx, local_range) in local_chunks {
                            copied.push((chunk_idx, span_bytes.slice(local_range)));
                        }
                    }
                    BoundedSlice::NeedsCopy(span_bytes) => {
                        for (chunk_idx, local_range) in local_chunks {
                            copied.push((
                                chunk_idx,
                                Bytes::copy_from_slice(&span_bytes.as_ref()[local_range]),
                            ));
                        }
                    }
                }
            }
            drop(norm_permit);
            for (chunk_idx, chunk_bytes) in copied {
                fetched_map.insert(chunk_idx, chunk_bytes);
            }
            Ok(())
        }
        PlannedPhysicalRead::FullObject {
            missing_chunks,
            first_missing_start,
            total_object_bytes,
            expected_tail_len,
        } => {
            let tail_span = first_missing_start..total_object_bytes;
            let mut fetched = store
                .get_ranges(path, std::slice::from_ref(&tail_span))
                .await
                .map_err(|e| {
                    ClassifiedRangeError::from_ciphertext_io(map_object_store_error(
                        "envelope chunk range read",
                        e,
                    ))
                })?;
            if fetched.len() != 1 {
                return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                    "object store range count mismatch",
                )));
            }
            let tail_bytes = fetched.pop().ok_or_else(|| {
                ClassifiedRangeError::from_ciphertext_io(corrupt(
                    "object store range count mismatch",
                ))
            })?;
            let bounded = classify_bounded_slice(tail_bytes, expected_tail_len)
                .map_err(ClassifiedRangeError::from_ciphertext_io)?;
            let mut local_slices = Vec::with_capacity(missing_chunks.len());
            let mut copy_bytes = 0usize;
            for (chunk_idx, byte_range) in missing_chunks {
                if byte_range.start < first_missing_start || byte_range.end > total_object_bytes {
                    return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                        "full object chunk range out of bounds",
                    )));
                }
                let local_start =
                    usize::try_from(byte_range.start - first_missing_start).map_err(|_| {
                        ClassifiedRangeError::from_ciphertext_io(corrupt(
                            "full object chunk offset overflow",
                        ))
                    })?;
                let local_end =
                    usize::try_from(byte_range.end - first_missing_start).map_err(|_| {
                        ClassifiedRangeError::from_ciphertext_io(corrupt(
                            "full object chunk offset overflow",
                        ))
                    })?;
                if local_start >= local_end || local_end > expected_tail_len {
                    return Err(ClassifiedRangeError::from_ciphertext_io(corrupt(
                        "full object chunk range out of bounds",
                    )));
                }
                if matches!(bounded, BoundedSlice::NeedsCopy(_)) {
                    copy_bytes = copy_bytes.saturating_add(local_end - local_start);
                }
                local_slices.push((chunk_idx, local_start..local_end));
            }
            let norm_permit = try_acquire_normalization_units(
                range_cipher_buffer_units,
                range_cipher_buffer_unit_limit,
                copy_bytes,
            )?;
            let copied: Vec<(usize, Bytes)> = match bounded {
                BoundedSlice::Tight(tail) => local_slices
                    .into_iter()
                    .map(|(chunk_idx, range)| (chunk_idx, tail.slice(range)))
                    .collect(),
                BoundedSlice::NeedsCopy(tail) => local_slices
                    .into_iter()
                    .map(|(chunk_idx, range)| {
                        (chunk_idx, Bytes::copy_from_slice(&tail.as_ref()[range]))
                    })
                    .collect(),
            };
            drop(norm_permit);
            for (chunk_idx, chunk_bytes) in copied {
                fetched_map.insert(chunk_idx, chunk_bytes);
            }
            Ok(())
        }
    }
}

fn validate_plaintext_ranges(context: &KeyContext, ranges: &[Range<u64>]) -> Result<()> {
    context.validate()?;
    if ranges.len() > MAX_PLAINTEXT_RANGES {
        return Err(Error::Invalid("plaintext range batch exceeds limit".into()));
    }
    let mut total_requested_bytes = 0_u64;
    for range in ranges {
        if range.start > range.end {
            return Err(corrupt("invalid plaintext byte range"));
        }
        total_requested_bytes = total_requested_bytes
            .checked_add(range.end - range.start)
            .ok_or_else(|| corrupt("plaintext range batch length overflow"))?;
        if total_requested_bytes > MAX_BATCH_BYTES as u64 {
            return Err(Error::Capacity(
                "plaintext range batch output exceeds object limit".into(),
            ));
        }
    }
    Ok(())
}

fn parse_and_validate_header(
    header_bytes: &[u8],
    context: &KeyContext,
) -> Result<(EnvelopeInfo, WrappedKey)> {
    let parsed = parse_header_prefix(header_bytes)?;
    if parsed.info.index != context.index || parsed.info.object_key != context.object_key {
        return Err(corrupt("encrypted object identity mismatch"));
    }
    Ok((parsed.info, parsed.wrapped))
}

fn chunk_cipher_range(info: &EnvelopeInfo, chunk_idx: usize) -> Result<Range<u64>> {
    let chunk = info
        .chunks
        .get(chunk_idx)
        .ok_or_else(|| corrupt("encrypted envelope missing chunks"))?;
    let cipher_start = u64::from(info.header_bytes)
        .checked_add(u64::from(chunk.offset))
        .ok_or_else(|| corrupt("ciphertext chunk start overflow"))?;
    let cipher_end = cipher_start
        .checked_add(u64::from(chunk.ciphertext_bytes))
        .ok_or_else(|| corrupt("ciphertext chunk end overflow"))?;
    Ok(cipher_start..cipher_end)
}

struct PlannedRangeChunks {
    per_range_chunks: Vec<Vec<usize>>,
    unique_chunks: BTreeMap<usize, Range<u64>>,
}

type CoalescedChunkSpan = (Range<u64>, Vec<(usize, Range<usize>)>);

/// Coalesces ciphertext chunk ranges with gaps up to `max_gap_bytes` into bounded
/// spans up to `max_span_bytes`, returning each span range paired with
/// `(chunk_idx, local_range)` slices for zero-copy per-chunk extraction of only the
/// requested chunks (never unrequested gap bytes).
fn coalesce_missing_chunk_ranges(
    missing: &[(usize, Range<u64>)],
    max_span_bytes: u64,
    max_gap_bytes: u64,
) -> Result<Vec<CoalescedChunkSpan>> {
    if max_span_bytes == 0 {
        return Err(corrupt("invalid coalesced span limit"));
    }
    if missing.is_empty() {
        return Ok(Vec::new());
    }

    let mut ordered = missing.to_vec();
    ordered.sort_by_key(|(chunk_idx, range)| (range.start, range.end, *chunk_idx));

    let mut iter = ordered.into_iter();
    let (first_idx, first_range) = iter
        .next()
        .ok_or_else(|| corrupt("missing chunk list unexpectedly empty"))?;
    let first_len = first_range
        .end
        .checked_sub(first_range.start)
        .ok_or_else(|| corrupt("invalid missing chunk byte range"))?;
    if first_len == 0 {
        return Err(corrupt("empty missing chunk byte range"));
    }
    let first_local_end =
        usize::try_from(first_len).map_err(|_| corrupt("coalesced chunk length overflow"))?;

    let mut coalesced: Vec<CoalescedChunkSpan> = Vec::new();
    let mut current_span = first_range;
    let mut current_chunks = vec![(first_idx, 0..first_local_end)];

    for (chunk_idx, range) in iter {
        let chunk_len = range
            .end
            .checked_sub(range.start)
            .ok_or_else(|| corrupt("invalid missing chunk byte range"))?;
        if chunk_len == 0 {
            return Err(corrupt("empty missing chunk byte range"));
        }
        if range.start < current_span.end {
            return Err(corrupt("overlapping missing chunk byte ranges"));
        }
        let gap = range
            .start
            .checked_sub(current_span.end)
            .ok_or_else(|| corrupt("overlapping missing chunk byte ranges"))?;
        let combined_len = range
            .end
            .checked_sub(current_span.start)
            .ok_or_else(|| corrupt("coalesced chunk span overflow"))?;
        if gap <= max_gap_bytes && combined_len <= max_span_bytes {
            let local_start_u64 = range
                .start
                .checked_sub(current_span.start)
                .ok_or_else(|| corrupt("coalesced chunk offset overflow"))?;
            let local_start = usize::try_from(local_start_u64)
                .map_err(|_| corrupt("coalesced chunk offset overflow"))?;
            let local_end = usize::try_from(combined_len)
                .map_err(|_| corrupt("coalesced chunk offset overflow"))?;
            current_span.end = range.end;
            current_chunks.push((chunk_idx, local_start..local_end));
        } else {
            let finished_chunks = std::mem::take(&mut current_chunks);
            coalesced.push((current_span, finished_chunks));
            let local_end = usize::try_from(chunk_len)
                .map_err(|_| corrupt("coalesced chunk length overflow"))?;
            current_span = range;
            current_chunks.push((chunk_idx, 0..local_end));
        }
    }

    coalesced.push((current_span, current_chunks));
    Ok(coalesced)
}

fn plan_plaintext_range_chunks(
    info: &EnvelopeInfo,
    ranges: &[Range<u64>],
    ensure_chunk_zero: bool,
) -> Result<PlannedRangeChunks> {
    let mut per_range_chunks: Vec<Vec<usize>> = Vec::with_capacity(ranges.len());
    let mut unique_chunks: BTreeMap<usize, Range<u64>> = BTreeMap::new();
    for range in ranges {
        let mapped = chunk_byte_ranges_for_plaintext(info, range.clone())?;
        let mut indices = Vec::with_capacity(mapped.len());
        for (chunk_idx, cipher_range) in mapped {
            indices.push(chunk_idx);
            unique_chunks.entry(chunk_idx).or_insert(cipher_range);
        }
        per_range_chunks.push(indices);
    }
    // Always authenticate at least chunk 0 on uncached/empty opens so tampered or
    // header-only objects fail closed even when requested ranges skip chunk 0.
    if ensure_chunk_zero || unique_chunks.is_empty() {
        let chunk_zero_range = chunk_cipher_range(info, 0)?;
        unique_chunks.entry(0).or_insert(chunk_zero_range);
    }
    Ok(PlannedRangeChunks {
        per_range_chunks,
        unique_chunks,
    })
}

fn open_multi_ranges_from_chunks(
    info: &EnvelopeInfo,
    header: &[u8],
    fetched_chunks: &BTreeMap<usize, Bytes>,
    ranges: &[std::ops::Range<u64>],
    per_range_chunks: &[Vec<usize>],
    key: SecretKey,
) -> Result<Vec<Bytes>> {
    if header.len() < FIXED_HEADER || header.len() != info.header_bytes as usize {
        return Err(corrupt("encrypted header length"));
    }
    let mut ctx = ChunkDecryptScratch::new(header, &key)?;
    let mut decrypted_chunks: BTreeMap<usize, Bytes> = BTreeMap::new();
    for (&chunk_idx, cipher_bytes) in fetched_chunks {
        let mut plain = Zeroizing::new(Vec::new());
        ctx.decrypt_chunk(info, header, chunk_idx, cipher_bytes.as_ref(), &mut plain)?;
        decrypted_chunks.insert(chunk_idx, Bytes::from(std::mem::take(&mut *plain)));
    }

    let mut outputs = Vec::with_capacity(ranges.len());
    for (range, chunk_indices) in ranges.iter().zip(per_range_chunks) {
        if range.start == range.end {
            outputs.push(Bytes::new());
            continue;
        }
        let out_len = usize::try_from(range.end - range.start)
            .map_err(|_| corrupt("plaintext range overflow"))?;
        let mut buf = Vec::with_capacity(out_len);
        for &chunk_idx in chunk_indices {
            let plain_chunk = decrypted_chunks
                .get(&chunk_idx)
                .ok_or_else(|| corrupt("missing decrypted chunk"))?;
            append_chunk_plaintext_slice(info.chunk_size, chunk_idx, plain_chunk, range, &mut buf)?;
        }
        if buf.len() != out_len {
            return Err(corrupt("plaintext slice length mismatch"));
        }
        outputs.push(Bytes::from(buf));
    }
    Ok(outputs)
}

fn open_encoded(info: &EnvelopeInfo, encoded: &[u8], key: SecretKey) -> Result<Bytes> {
    let (header, body) = encoded.split_at(info.header_bytes as usize);
    open(info, header, body, key)
}

const MAX_KEY_VERSIONS: usize = 32;
const HYBRID_MLKEM1024_WRAP_VERSION: u8 = 2;
const ML_KEM_1024_CIPHERTEXT_LEN: usize = 1568;
const ML_KEM_1024_PUBLIC_KEY_OFFSET_IN_SECRET: usize = 1536;
const ML_KEM_1024_PUBLIC_KEY_LEN: usize = 1568;
pub(crate) const ML_KEM_1024_SECRET_KEY_LEN: usize = 3168;
const HYBRID_MLKEM1024_WRAPPED_KEY_LEN: usize = 1 + ML_KEM_1024_CIPHERTEXT_LEN + 12 + 48;

fn validate_tenant_key_manager_args(tenant: &str, id: &str) -> Result<()> {
    crate::query::validate_id(&IndexId {
        tenant: tenant.to_owned(),
        index: "key_policy".into(),
    })?;
    if !self::key_id(id) {
        return Err(Error::Invalid("invalid local key identifier".into()));
    }
    Ok(())
}

/// Local envelope key provider. Callers supply and retain versioned tenant KEKs.
pub struct LocalKeyManager {
    tenant: String,
    state: RwLock<LocalKeys>,
}

struct LocalKeys {
    current: String,
    keys: BTreeMap<String, SecretKey>,
}
impl LocalKeyManager {
    pub fn new(tenant: String, key_id: String, key: SecretKey) -> Result<Self> {
        validate_tenant_key_manager_args(&tenant, &key_id)?;
        let mut keys = BTreeMap::new();
        keys.insert(key_id.clone(), key);
        Ok(Self {
            tenant,
            state: RwLock::new(LocalKeys {
                current: key_id,
                keys,
            }),
        })
    }
    pub async fn rotate(&self, key_id: String, key: SecretKey) -> Result<()> {
        if !self::key_id(&key_id) {
            return Err(Error::Invalid("invalid local key identifier".into()));
        }
        let mut state = self.state.write().await;
        if state.keys.contains_key(&key_id) {
            return Err(Error::AlreadyExists);
        }
        if state.keys.len() >= MAX_KEY_VERSIONS {
            return Err(Error::Capacity("local key versions".into()));
        }
        state.keys.insert(key_id.clone(), key);
        state.current = key_id;
        Ok(())
    }
    fn check(&self, context: &KeyContext) -> Result<Vec<u8>> {
        if context.index.tenant != self.tenant {
            return Err(Error::Unauthorized);
        }
        context_bytes(context)
    }
}
fn wrap_aad(context: &[u8], id: &str) -> Vec<u8> {
    // Keep the existing authenticated domain for ciphertext compatibility.
    let mut bytes = b"s3search-development-wrap-v1\0".to_vec();
    bytes.extend_from_slice(context);
    bytes.extend_from_slice(&(id.len() as u16).to_le_bytes());
    bytes.extend_from_slice(id.as_bytes());
    bytes
}
fn unwrap_local_aes256_gcm(
    kek: &SecretKey,
    scope: &[u8],
    wrapped: &WrappedKey,
) -> Result<SecretKey> {
    if wrapped.bytes.len() != 60 {
        return Err(corrupt("local wrapped key length"));
    }
    let wrap_nonce: [u8; 12] = wrapped.bytes[..12]
        .try_into()
        .map_err(|_| corrupt("local wrapped key length"))?;
    let plaintext = Zeroizing::new(
        cipher(kek)?
            .decrypt(
                &Nonce::from(wrap_nonce),
                Payload {
                    msg: &wrapped.bytes[12..],
                    aad: &wrap_aad(scope, &wrapped.key_id),
                },
            )
            .map_err(|_| corrupt("wrapped key authentication"))?,
    );
    let key: [u8; 32] = plaintext
        .as_slice()
        .try_into()
        .map_err(|_| corrupt("unwrapped data key length"))?;
    Ok(SecretKey::new(key))
}
#[async_trait]
impl KeyManager for LocalKeyManager {
    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
        let scope = self.check(context)?;
        let state = self.state.read().await;
        let kek = state
            .keys
            .get(&state.current)
            .ok_or_else(|| corrupt("local wrapping key missing"))?;
        let mut plaintext = SecretKey::new([0u8; 32]);
        random(&mut *plaintext.0)?;
        let mut nonce = [0u8; 12];
        random(&mut nonce)?;
        let ciphertext = cipher(kek)?
            .encrypt(
                &Nonce::from(nonce),
                Payload {
                    msg: plaintext.as_bytes(),
                    aad: &wrap_aad(&scope, &state.current),
                },
            )
            .map_err(|_| corrupt("local key wrapping failed"))?;
        let mut wrapped = nonce.to_vec();
        wrapped.extend_from_slice(&ciphertext);
        Ok(DataKey {
            plaintext,
            wrapped: WrappedKey {
                key_id: state.current.clone(),
                bytes: wrapped,
            },
        })
    }
    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        let scope = self.check(context)?;
        validate_wrapped(wrapped)?;
        validate_wrapped_structure(EnvelopeAlgorithm::Aes256GcmV1, wrapped)?;
        let state = self.state.read().await;
        let kek = state
            .keys
            .get(&wrapped.key_id)
            .ok_or_else(|| Error::Dependency("required key version unavailable".into()))?;
        unwrap_local_aes256_gcm(kek, &scope, wrapped)
    }
}

fn validate_wrapped_structure(algorithm: EnvelopeAlgorithm, wrapped: &WrappedKey) -> Result<()> {
    match algorithm {
        EnvelopeAlgorithm::Aes256GcmV1 => {
            if wrapped.bytes.len() != 60 {
                return Err(corrupt("local wrapped key length"));
            }
        }
        EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1 => {
            if wrapped.bytes.len() != HYBRID_MLKEM1024_WRAPPED_KEY_LEN
                || wrapped.bytes[0] != HYBRID_MLKEM1024_WRAP_VERSION
            {
                return Err(corrupt("hybrid wrapped key format"));
            }
        }
    }
    Ok(())
}

enum HybridKeyEntry {
    HybridMlKem1024 {
        classical_kek: SecretKey,
        ml_kem_private: Zeroizing<Vec<u8>>,
        ml_kem_public: Vec<u8>,
    },
    LegacyAes256Gcm(SecretKey),
}

struct HybridKeys {
    current: String,
    keys: BTreeMap<String, HybridKeyEntry>,
}

/// Hybrid post-quantum (`ML-KEM-1024` + `AES-256-GCM`) envelope key provider with
/// read-only `alg_id = 1` unwrap support for rolling upgrades.
///
/// Key versions are held in memory only. To recover across process restarts,
/// callers must durably persist `(key_id, classical_kek, ml_kem_secret_key)` before
/// sealing objects—either by pre-generating `ml_kem_secret_key` via
/// [`Self::generate_mlkem1024_secret_key`] and registering it via
/// [`Self::from_keypair_bytes`] / [`Self::rotate_hybrid_with_keypair_bytes`], or
/// by exporting keys created by [`Self::generate`] / [`Self::rotate_hybrid`] via
/// [`Self::export_secret_key_bytes`]. On restart, reconstruct the active key
/// version with [`Self::from_keypair_bytes`], restore older hybrid key versions
/// with [`Self::register_historical_hybrid_key`], and restore legacy `alg_id = 1`
/// key versions with [`Self::register_legacy_aes256_gcm_key`].
pub struct HybridMlKemKeyManager {
    tenant: String,
    state: RwLock<HybridKeys>,
    epoch: AtomicU64,
}

fn generate_hybrid_key_entry(classical_kek: SecretKey) -> Result<HybridKeyEntry> {
    let dk = DecapsulationKey::generate(&ML_KEM_1024)
        .map_err(|_| Error::Dependency("ML-KEM-1024 key generation failed".into()))?;
    let dk_bytes = dk
        .key_bytes()
        .map_err(|_| corrupt("ML-KEM-1024 private key encoding failed"))?;
    let ek = dk
        .encapsulation_key()
        .map_err(|_| corrupt("ML-KEM-1024 public key extraction failed"))?;
    let ek_bytes = ek
        .key_bytes()
        .map_err(|_| corrupt("ML-KEM-1024 public key encoding failed"))?;
    Ok(HybridKeyEntry::HybridMlKem1024 {
        classical_kek,
        ml_kem_private: Zeroizing::new(dk_bytes.as_ref().to_vec()),
        ml_kem_public: ek_bytes.as_ref().to_vec(),
    })
}

fn hybrid_entry_from_secret_key(
    classical_kek: SecretKey,
    ml_kem_secret_key: &[u8],
) -> Result<HybridKeyEntry> {
    let dk = DecapsulationKey::new(&ML_KEM_1024, ml_kem_secret_key)
        .map_err(|_| corrupt("invalid ML-KEM-1024 private key"))?;
    // `DecapsulationKey::new` does not populate `encapsulation_key()`; FIPS 203
    // places `ek` directly after `dk_PKE` inside `dk`.
    let ek_slice = ml_kem_secret_key
        .get(
            ML_KEM_1024_PUBLIC_KEY_OFFSET_IN_SECRET
                ..ML_KEM_1024_PUBLIC_KEY_OFFSET_IN_SECRET + ML_KEM_1024_PUBLIC_KEY_LEN,
        )
        .ok_or_else(|| corrupt("invalid ML-KEM-1024 private key length"))?;
    let ek = EncapsulationKey::new(&ML_KEM_1024, ek_slice)
        .map_err(|_| corrupt("invalid ML-KEM-1024 public key"))?;
    let (ct, ss_enc) = ek
        .encapsulate()
        .map_err(|_| corrupt("ML-KEM-1024 consistency encapsulation failed"))?;
    let ss_dec = dk
        .decapsulate(ct)
        .map_err(|_| corrupt("invalid ML-KEM-1024 private key"))?;
    if aws_lc_rs::constant_time::verify_slices_are_equal(ss_enc.as_ref(), ss_dec.as_ref()).is_err()
    {
        return Err(corrupt("ML-KEM-1024 keypair consistency check failed"));
    }
    let ml_kem_public = ek
        .key_bytes()
        .map_err(|_| corrupt("ML-KEM-1024 public key encoding failed"))?
        .as_ref()
        .to_vec();
    Ok(HybridKeyEntry::HybridMlKem1024 {
        classical_kek,
        ml_kem_private: Zeroizing::new(ml_kem_secret_key.to_vec()),
        ml_kem_public,
    })
}

fn kek_info(scope: &[u8], key_id: &str) -> Vec<u8> {
    let mut info = Vec::with_capacity(34 + scope.len() + 2 + key_id.len());
    info.extend_from_slice(b"s3search-hybrid-mlkem1024-kek-v1\0");
    info.extend_from_slice(&(scope.len() as u16).to_le_bytes());
    info.extend_from_slice(scope);
    info.extend_from_slice(&(key_id.len() as u16).to_le_bytes());
    info.extend_from_slice(key_id.as_bytes());
    info
}

fn hybrid_wrap_aad(
    algorithm: EnvelopeAlgorithm,
    scope: &[u8],
    key_id: &str,
    kem_ct: &[u8],
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(34 + 2 + scope.len() + 2 + key_id.len() + kem_ct.len());
    aad.extend_from_slice(b"s3search-hybrid-mlkem1024-wrap-v1\0");
    aad.extend_from_slice(&(algorithm as u16).to_le_bytes());
    aad.extend_from_slice(scope);
    aad.extend_from_slice(&(key_id.len() as u16).to_le_bytes());
    aad.extend_from_slice(key_id.as_bytes());
    aad.extend_from_slice(kem_ct);
    aad
}

fn derive_hybrid_kek(
    classical_kek: &SecretKey,
    kem_ct: &[u8],
    kem_ss: &[u8],
    scope: &[u8],
    key_id: &str,
) -> Result<Zeroizing<[u8; 32]>> {
    let mut ikm = Zeroizing::new(Vec::with_capacity(
        classical_kek.as_bytes().len() + kem_ss.len(),
    ));
    ikm.extend_from_slice(classical_kek.as_bytes());
    ikm.extend_from_slice(kem_ss);
    let mut hybrid_kek = Zeroizing::new([0u8; 32]);
    hkdf::Hkdf::<Sha256>::new(Some(kem_ct), &ikm)
        .expand(&kek_info(scope, key_id), &mut *hybrid_kek)
        .map_err(|_| corrupt("hybrid key derivation failed"))?;
    Ok(hybrid_kek)
}

impl HybridMlKemKeyManager {
    /// Generates a fresh `ML-KEM-1024` decapsulation key in `Zeroizing<Vec<u8>>`
    /// so callers can durably persist key material before constructing or rotating
    /// a key version with [`Self::from_keypair_bytes`],
    /// [`Self::rotate_hybrid_with_keypair_bytes`], or
    /// [`Self::register_historical_hybrid_key`].
    pub fn generate_mlkem1024_secret_key() -> Result<Zeroizing<Vec<u8>>> {
        let dk = DecapsulationKey::generate(&ML_KEM_1024)
            .map_err(|_| Error::Dependency("ML-KEM-1024 key generation failed".into()))?;
        let dk_bytes = dk
            .key_bytes()
            .map_err(|_| corrupt("ML-KEM-1024 private key encoding failed"))?;
        Ok(Zeroizing::new(dk_bytes.as_ref().to_vec()))
    }

    /// Generates an initial in-memory hybrid key version for `tenant`.
    ///
    /// Callers requiring restart recovery must export the generated `ML-KEM-1024`
    /// secret key via [`Self::export_secret_key_bytes`] and persist it durably
    /// alongside `(key_id, classical_kek)` before sealing objects, or pre-generate
    /// the key with [`Self::generate_mlkem1024_secret_key`] and call
    /// [`Self::from_keypair_bytes`].
    pub fn generate(tenant: String, key_id: String, classical_kek: SecretKey) -> Result<Self> {
        validate_tenant_key_manager_args(&tenant, &key_id)?;
        let entry = generate_hybrid_key_entry(classical_kek)?;
        let mut keys = BTreeMap::new();
        keys.insert(key_id.clone(), entry);
        Ok(Self {
            tenant,
            state: RwLock::new(HybridKeys {
                current: key_id,
                keys,
            }),
            epoch: AtomicU64::new(0),
        })
    }

    /// Constructs a manager with an externally provisioned or persisted active
    /// hybrid key version `(key_id, classical_kek, ml_kem_secret_key)`.
    ///
    /// On process restart, restore the latest active version with this constructor
    /// and re-register historical versions via
    /// [`Self::register_historical_hybrid_key`] and
    /// [`Self::register_legacy_aes256_gcm_key`].
    pub fn from_keypair_bytes(
        tenant: String,
        key_id: String,
        classical_kek: SecretKey,
        ml_kem_secret_key: &[u8],
    ) -> Result<Self> {
        validate_tenant_key_manager_args(&tenant, &key_id)?;
        let entry = hybrid_entry_from_secret_key(classical_kek, ml_kem_secret_key)?;
        let mut keys = BTreeMap::new();
        keys.insert(key_id.clone(), entry);
        Ok(Self {
            tenant,
            state: RwLock::new(HybridKeys {
                current: key_id,
                keys,
            }),
            epoch: AtomicU64::new(0),
        })
    }

    async fn insert_key_version(
        &self,
        key_id: String,
        entry: HybridKeyEntry,
        make_current: bool,
    ) -> Result<()> {
        let mut state = self.state.write().await;
        if state.keys.contains_key(&key_id) {
            return Err(Error::AlreadyExists);
        }
        if state.keys.len() >= MAX_KEY_VERSIONS {
            return Err(Error::Capacity("hybrid key versions".into()));
        }
        state.keys.insert(key_id.clone(), entry);
        if make_current {
            state.current = key_id;
        }
        self.epoch.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Generates and activates a new in-memory hybrid key version while keeping
    /// previous versions available for unwrapping.
    ///
    /// Callers requiring restart recovery must export the generated secret key
    /// via [`Self::export_secret_key_bytes`] and persist it durably before using
    /// the rotated key, or pre-generate the key via
    /// [`Self::generate_mlkem1024_secret_key`] and call
    /// [`Self::rotate_hybrid_with_keypair_bytes`].
    pub async fn rotate_hybrid(&self, key_id: String, classical_kek: SecretKey) -> Result<()> {
        if !self::key_id(&key_id) {
            return Err(Error::Invalid("invalid hybrid key identifier".into()));
        }
        let mut state = self.state.write().await;
        if state.keys.contains_key(&key_id) {
            return Err(Error::AlreadyExists);
        }
        if state.keys.len() >= MAX_KEY_VERSIONS {
            return Err(Error::Capacity("hybrid key versions".into()));
        }
        let entry = generate_hybrid_key_entry(classical_kek)?;
        state.keys.insert(key_id.clone(), entry);
        state.current = key_id;
        self.epoch.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Validates and activates an externally persisted hybrid key version
    /// `(key_id, classical_kek, ml_kem_secret_key)` as the new current wrapping
    /// key, keeping prior versions registered for unwrapping and bumping `epoch`.
    pub async fn rotate_hybrid_with_keypair_bytes(
        &self,
        key_id: String,
        classical_kek: SecretKey,
        ml_kem_secret_key: &[u8],
    ) -> Result<()> {
        if !self::key_id(&key_id) {
            return Err(Error::Invalid("invalid hybrid key identifier".into()));
        }
        let entry = hybrid_entry_from_secret_key(classical_kek, ml_kem_secret_key)?;
        self.insert_key_version(key_id, entry, true).await
    }

    /// Registers a non-current historical `HybridMlKem1024` key version for
    /// `alg_id = 2` unwrap support across process restarts, bumping `epoch`.
    pub async fn register_historical_hybrid_key(
        &self,
        key_id: String,
        classical_kek: SecretKey,
        ml_kem_secret_key: &[u8],
    ) -> Result<()> {
        if !self::key_id(&key_id) {
            return Err(Error::Invalid("invalid hybrid key identifier".into()));
        }
        let entry = hybrid_entry_from_secret_key(classical_kek, ml_kem_secret_key)?;
        self.insert_key_version(key_id, entry, false).await
    }

    /// Registers a non-current legacy `AES-256-GCM` key version for read-only
    /// `alg_id = 1` unwrap support across rolling upgrades and restarts.
    pub async fn register_legacy_aes256_gcm_key(
        &self,
        key_id: String,
        classical_kek: SecretKey,
    ) -> Result<()> {
        if !self::key_id(&key_id) {
            return Err(Error::Invalid("invalid legacy key identifier".into()));
        }
        self.insert_key_version(
            key_id,
            HybridKeyEntry::LegacyAes256Gcm(classical_kek),
            false,
        )
        .await
    }

    /// Exports the raw `ML-KEM-1024` decapsulation key bytes in `Zeroizing`
    /// storage for a `HybridMlKem1024` version so callers can persist keys
    /// created via [`Self::generate`] or [`Self::rotate_hybrid`].
    ///
    /// Returns `None` for missing key IDs or `LegacyAes256Gcm` versions.
    pub async fn export_secret_key_bytes(
        &self,
        key_id: &str,
    ) -> Result<Option<Zeroizing<Vec<u8>>>> {
        let state = self.state.read().await;
        Ok(match state.keys.get(key_id) {
            Some(HybridKeyEntry::HybridMlKem1024 { ml_kem_private, .. }) => {
                Some(Zeroizing::new(ml_kem_private.as_slice().to_vec()))
            }
            Some(HybridKeyEntry::LegacyAes256Gcm(_)) | None => None,
        })
    }

    pub async fn encapsulation_key_bytes(&self, key_id: &str) -> Result<Option<Vec<u8>>> {
        let state = self.state.read().await;
        Ok(match state.keys.get(key_id) {
            Some(HybridKeyEntry::HybridMlKem1024 { ml_kem_public, .. }) => {
                Some(ml_kem_public.clone())
            }
            Some(HybridKeyEntry::LegacyAes256Gcm(_)) | None => None,
        })
    }

    fn check(&self, context: &KeyContext) -> Result<Vec<u8>> {
        if context.index.tenant != self.tenant {
            return Err(Error::Unauthorized);
        }
        context_bytes(context)
    }
}

#[async_trait]
impl KeyManager for HybridMlKemKeyManager {
    fn envelope_algorithm(&self) -> EnvelopeAlgorithm {
        EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
    }

    fn unwrap_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
        let scope = self.check(context)?;
        let state = self.state.read().await;
        let current = state
            .keys
            .get(&state.current)
            .ok_or_else(|| corrupt("hybrid wrapping key missing"))?;
        let (classical_kek, ml_kem_public) = match current {
            HybridKeyEntry::HybridMlKem1024 {
                classical_kek,
                ml_kem_public,
                ..
            } => (classical_kek, ml_kem_public),
            HybridKeyEntry::LegacyAes256Gcm(_) => {
                return Err(corrupt("current hybrid key cannot be legacy"));
            }
        };
        let ek = EncapsulationKey::new(&ML_KEM_1024, ml_kem_public)
            .map_err(|_| corrupt("invalid ML-KEM-1024 public key"))?;
        let (kem_ct, kem_ss) = ek
            .encapsulate()
            .map_err(|_| corrupt("hybrid ML-KEM encapsulation failed"))?;
        if kem_ct.as_ref().len() != ML_KEM_1024_CIPHERTEXT_LEN {
            return Err(corrupt("unexpected ML-KEM-1024 ciphertext length"));
        }
        let hybrid_kek = derive_hybrid_kek(
            classical_kek,
            kem_ct.as_ref(),
            kem_ss.as_ref(),
            &scope,
            &state.current,
        )?;
        drop(kem_ss);

        let mut plaintext = SecretKey::new([0u8; 32]);
        random(&mut *plaintext.0)?;
        let mut wrap_nonce = [0u8; 12];
        random(&mut wrap_nonce)?;
        let aad = hybrid_wrap_aad(
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
            &scope,
            &state.current,
            kem_ct.as_ref(),
        );
        let aes = Aes256Gcm::new_from_slice(&*hybrid_kek)
            .map_err(|_| corrupt("hybrid wrapping key length"))?;
        let ciphertext = aes
            .encrypt(
                &Nonce::from(wrap_nonce),
                Payload {
                    msg: plaintext.as_bytes(),
                    aad: &aad,
                },
            )
            .map_err(|_| corrupt("hybrid key wrapping failed"))?;
        let mut wrapped_bytes = Vec::with_capacity(HYBRID_MLKEM1024_WRAPPED_KEY_LEN);
        wrapped_bytes.push(HYBRID_MLKEM1024_WRAP_VERSION);
        wrapped_bytes.extend_from_slice(kem_ct.as_ref());
        wrapped_bytes.extend_from_slice(&wrap_nonce);
        wrapped_bytes.extend_from_slice(&ciphertext);
        debug_assert_eq!(wrapped_bytes.len(), HYBRID_MLKEM1024_WRAPPED_KEY_LEN);
        Ok(DataKey {
            plaintext,
            wrapped: WrappedKey {
                key_id: state.current.clone(),
                bytes: wrapped_bytes,
            },
        })
    }

    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.unwrap_data_key_for_algorithm(
            context,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
            wrapped,
        )
        .await
    }

    async fn unwrap_data_key_for_algorithm(
        &self,
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        let scope = self.check(context)?;
        validate_wrapped(wrapped)?;
        let state = self.state.read().await;
        let Some(entry) = state.keys.get(&wrapped.key_id) else {
            validate_wrapped_structure(algorithm, wrapped)?;
            return Err(Error::Dependency("required key version unavailable".into()));
        };
        match (algorithm, entry) {
            (
                EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                HybridKeyEntry::HybridMlKem1024 {
                    classical_kek,
                    ml_kem_private,
                    ..
                },
            ) => {
                validate_wrapped_structure(algorithm, wrapped)?;
                let nonce_start = 1 + ML_KEM_1024_CIPHERTEXT_LEN;
                let ct_start = nonce_start + 12;
                let kem_ct = &wrapped.bytes[1..nonce_start];
                let wrap_nonce: [u8; 12] = wrapped.bytes[nonce_start..ct_start]
                    .try_into()
                    .map_err(|_| corrupt("hybrid wrapped key format"))?;
                let ct_tag = &wrapped.bytes[ct_start..];
                let dk = DecapsulationKey::new(&ML_KEM_1024, ml_kem_private)
                    .map_err(|_| corrupt("invalid ML-KEM-1024 private key"))?;
                let kem_ss = dk
                    .decapsulate(Ciphertext::from(kem_ct))
                    .map_err(|_| corrupt("hybrid ML-KEM decapsulation failed"))?;
                let hybrid_kek = derive_hybrid_kek(
                    classical_kek,
                    kem_ct,
                    kem_ss.as_ref(),
                    &scope,
                    &wrapped.key_id,
                )?;
                drop(kem_ss);
                let aad = hybrid_wrap_aad(
                    EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                    &scope,
                    &wrapped.key_id,
                    kem_ct,
                );
                let aes = Aes256Gcm::new_from_slice(&*hybrid_kek)
                    .map_err(|_| corrupt("hybrid wrapping key length"))?;
                let plaintext = Zeroizing::new(
                    aes.decrypt(
                        &Nonce::from(wrap_nonce),
                        Payload {
                            msg: ct_tag,
                            aad: &aad,
                        },
                    )
                    .map_err(|_| corrupt("wrapped key authentication"))?,
                );
                let key: [u8; 32] = plaintext
                    .as_slice()
                    .try_into()
                    .map_err(|_| corrupt("unwrapped data key length"))?;
                Ok(SecretKey::new(key))
            }
            (EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1, HybridKeyEntry::LegacyAes256Gcm(_)) => {
                Err(corrupt("legacy key cannot unwrap hybrid envelope"))
            }
            (EnvelopeAlgorithm::Aes256GcmV1, HybridKeyEntry::HybridMlKem1024 { .. }) => {
                Err(corrupt("downgrade to legacy envelope algorithm rejected"))
            }
            (EnvelopeAlgorithm::Aes256GcmV1, HybridKeyEntry::LegacyAes256Gcm(kek)) => {
                unwrap_local_aes256_gcm(kek, &scope, wrapped)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn encrypted_read_waits_for_cpu_capacity() {
        let context = KeyContext {
            index: crate::model::IndexId {
                tenant: "tenant".into(),
                index: "index".into(),
            },
            object_key: "v1/tenants/tenant/indexes/index/wal/11111111-1111-4111-8111-111111111111"
                .into(),
        };
        let keys =
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([7; 32])).unwrap();
        let codec = EnvelopeCodec::new(Arc::new(keys));
        let encoded = codec.encrypt(&context, b"test data").await.unwrap();
        let all_slots = codec
            .cpu
            .acquire_many(ENVELOPE_CPU_CONCURRENCY as u32)
            .await
            .unwrap();
        let decrypt = codec.decrypt(&context, &encoded);
        tokio::pin!(decrypt);
        assert!(futures::poll!(&mut decrypt).is_pending());
        drop(all_slots);
        assert_eq!(decrypt.await.unwrap().as_ref(), b"test data");
    }

    struct GatedKeys {
        inner: Arc<LocalKeyManager>,
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        gate_once: std::sync::Mutex<bool>,
    }

    #[async_trait]
    impl KeyManager for GatedKeys {
        async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
            let first = {
                let mut gate = self.gate_once.lock().unwrap();
                std::mem::take(&mut *gate)
            };
            if first {
                self.entered.notify_one();
                self.release.notified().await;
            }
            self.inner.generate_data_key(context).await
        }

        async fn unwrap_data_key(
            &self,
            context: &KeyContext,
            wrapped: &WrappedKey,
        ) -> Result<SecretKey> {
            self.inner.unwrap_data_key(context, wrapped).await
        }
    }

    #[tokio::test]
    async fn kms_wait_does_not_consume_shared_cpu_permit() {
        let inner = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([7; 32])).unwrap(),
        );
        let keys = Arc::new(GatedKeys {
            inner,
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
            gate_once: std::sync::Mutex::new(true),
        });
        let shared = Arc::new(Semaphore::new(1));
        let codec = EnvelopeCodec::with_cpu_budget(keys.clone(), shared.clone());
        let context = KeyContext {
            index: crate::model::IndexId {
                tenant: "tenant".into(),
                index: "index".into(),
            },
            object_key: "v1/tenants/tenant/indexes/index/wal/11111111-1111-4111-8111-111111111111"
                .into(),
        };
        let encryption = Box::pin(codec.encrypt(&context, b"budgeted payload"));
        let mut encryption = encryption;
        tokio::time::timeout(Duration::from_secs(1), async {
            tokio::select! {
                _ = keys.entered.notified() => {}
                result = &mut encryption => panic!("encryption did not wait for key management: {result:?}")
            }
        })
        .await
        .expect("key-manager gate was not reached");
        assert_eq!(shared.available_permits(), 1);
        assert_eq!(codec.operations.available_permits(), 15);

        let other_work = shared.clone().try_acquire_owned().unwrap();
        keys.release.notify_one();
        assert!(matches!(
            encryption.await,
            Err(Error::Capacity(message)) if message == "encryption CPU tasks"
        ));
        assert_eq!(codec.operations.available_permits(), 16);
        drop(other_work);
        assert!(codec.encrypt(&context, b"replacement").await.is_ok());
    }

    #[tokio::test]
    async fn shared_cpu_preserves_queued_decrypt_cancellation_and_recovery() {
        let shared = Arc::new(Semaphore::new(1));
        let codec = EnvelopeCodec::with_cpu_budget(
            Arc::new(
                LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([7; 32]))
                    .unwrap(),
            ),
            shared.clone(),
        );
        let context = KeyContext {
            index: crate::model::IndexId {
                tenant: "tenant".into(),
                index: "index".into(),
            },
            object_key: "v1/tenants/tenant/indexes/index/wal/11111111-1111-4111-8111-111111111111"
                .into(),
        };
        let encoded = codec.encrypt(&context, b"test data").await.unwrap();
        let occupied = shared.clone().try_acquire_owned().unwrap();

        let mut encryption = Box::pin(codec.encrypt(&context, b"second"));
        assert!(matches!(
            futures::poll!(&mut encryption),
            std::task::Poll::Ready(Err(Error::Capacity(message)))
                if message == "encryption CPU tasks"
        ));

        let mut decryption = Box::pin(codec.decrypt(&context, &encoded));
        assert!(futures::poll!(&mut decryption).is_pending());
        assert_eq!(codec.operations.available_permits(), 15);
        drop(decryption);
        assert_eq!(codec.operations.available_permits(), 16);

        let mut replacement = Box::pin(codec.decrypt(&context, &encoded));
        assert!(futures::poll!(&mut replacement).is_pending());
        drop(occupied);
        assert_eq!(replacement.await.unwrap().as_ref(), b"test data");
        assert_eq!(shared.available_permits(), 1);
    }

    fn bounded_encryption_fixture() -> (EnvelopeCodec, KeyContext, Arc<Semaphore>) {
        let shared = Arc::new(Semaphore::new(1));
        let keys =
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([7; 32])).unwrap();
        let codec = EnvelopeCodec::with_cpu_budget(Arc::new(keys), shared.clone())
            .with_encryption_cpu_wait(Duration::from_millis(20));
        let context = KeyContext {
            index: crate::model::IndexId {
                tenant: "tenant".into(),
                index: "index".into(),
            },
            object_key: "v1/tenants/tenant/indexes/index/wal/11111111-1111-4111-8111-111111111111"
                .into(),
        };
        (codec, context, shared)
    }

    #[tokio::test(start_paused = true)]
    async fn checkpoint_encryption_wait_extends_only_same_build_output_and_stays_bounded() {
        let (codec, wal, shared) = bounded_encryption_fixture();
        let codec = codec
            .with_encryption_cpu_wait(Duration::from_millis(5))
            .with_checkpoint_encryption_cpu_wait(Duration::from_millis(20));
        let output = KeyContext {
            index: wal.index.clone(),
            object_key: format!(
                "{}/packed-records/0",
                s3v_format::layout::checkpoint_prefix(&wal.index, uuid::Uuid::new_v4()).unwrap()
            ),
        };
        let other = IndexId {
            tenant: "other".into(),
            index: wal.index.index.clone(),
        };
        let occupied = shared.clone().try_acquire_owned().unwrap();
        let mut build = Box::pin(s3v_objstore::with_checkpoint_build_index(
            &wal.index,
            codec.acquire_encryption_cpu(&output),
        ));
        let mut foreign = Box::pin(s3v_objstore::with_checkpoint_build_index(
            &other,
            codec.acquire_encryption_cpu(&output),
        ));
        let mut foreground = Box::pin(codec.acquire_encryption_cpu(&output));
        let mut same_build_wal = Box::pin(s3v_objstore::with_checkpoint_build_index(
            &wal.index,
            codec.acquire_encryption_cpu(&wal),
        ));
        assert!(futures::poll!(&mut build).is_pending());
        assert!(futures::poll!(&mut foreign).is_pending());
        assert!(futures::poll!(&mut foreground).is_pending());
        assert!(futures::poll!(&mut same_build_wal).is_pending());
        tokio::time::advance(Duration::from_millis(6)).await;
        for result in [foreign.await, foreground.await, same_build_wal.await] {
            assert!(
                matches!(result,Err(Error::Capacity(reason)) if reason == "encryption CPU tasks")
            );
        }
        assert!(futures::poll!(&mut build).is_pending());
        drop(occupied);
        drop(build.await.unwrap());
        assert_eq!(shared.available_permits(), 1);
        let occupied = shared.clone().try_acquire_owned().unwrap();
        let mut expires = Box::pin(s3v_objstore::with_checkpoint_build_index(
            &wal.index,
            codec.acquire_encryption_cpu(&output),
        ));
        assert!(futures::poll!(&mut expires).is_pending());
        tokio::time::advance(Duration::from_millis(20)).await;
        assert!(
            matches!(expires.await,Err(Error::Capacity(reason)) if reason == "encryption CPU tasks")
        );
        drop(occupied);
        assert_eq!(shared.available_permits(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_encryption_wait_reuses_shared_permit_and_releases_cancelled_admission() {
        let (codec, context, shared) = bounded_encryption_fixture();
        let occupied = shared.clone().try_acquire_owned().unwrap();
        let mut cancelled = Box::pin(codec.encrypt(&context, b"cancelled"));
        let mut remaining = Box::pin(codec.encrypt(&context, b"remaining"));
        assert!(futures::poll!(&mut cancelled).is_pending());
        assert!(futures::poll!(&mut remaining).is_pending());
        assert_eq!(codec.operations.available_permits(), 14);
        assert_eq!(shared.available_permits(), 0);
        drop(cancelled);
        assert_eq!(codec.operations.available_permits(), 15);

        tokio::time::advance(Duration::from_millis(5)).await;
        drop(occupied);
        let encoded = remaining.await.unwrap();
        assert_eq!(
            codec.decrypt(&context, &encoded).await.unwrap().as_ref(),
            b"remaining"
        );
        assert_eq!(codec.operations.available_permits(), 16);
        assert_eq!(shared.available_permits(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_encryption_wait_expires_as_cpu_capacity_under_saturation() {
        let (codec, context, shared) = bounded_encryption_fixture();
        let occupied = shared.clone().try_acquire_owned().unwrap();
        let mut waiting: Vec<_> = (0..16)
            .map(|_| Box::pin(codec.encrypt(&context, b"queued")))
            .collect();
        for queued in &mut waiting {
            assert!(futures::poll!(queued).is_pending());
        }
        assert!(matches!(
            codec.encrypt(&context, b"excess").await,
            Err(Error::Capacity(message)) if message == "encryption operations"
        ));
        tokio::time::advance(Duration::from_millis(19)).await;
        assert!(futures::poll!(&mut waiting[0]).is_pending());
        tokio::time::advance(Duration::from_millis(1)).await;
        for queued in waiting {
            assert!(matches!(
                queued.await,
                Err(Error::Capacity(message)) if message == "encryption CPU tasks"
            ));
        }
        assert_eq!(codec.operations.available_permits(), 16);
        assert_eq!(shared.available_permits(), 0);
        drop(occupied);
        assert_eq!(shared.available_permits(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn with_operation_limit_admits_more_than_default_concurrent_operations() {
        let (base_codec, context, shared) = bounded_encryption_fixture();
        let codec = base_codec.with_operation_limit(64);
        assert_eq!(codec.operations.available_permits(), 64);

        let occupied = shared.clone().try_acquire_owned().unwrap();
        let mut encrypting: Vec<_> = (0..64)
            .map(|_| Box::pin(codec.encrypt(&context, b"queued")))
            .collect();
        for pending in &mut encrypting {
            assert!(futures::poll!(pending).is_pending());
        }
        assert!(matches!(
            codec.encrypt(&context, b"excess").await,
            Err(Error::Capacity(message)) if message == "encryption operations"
        ));
        drop(occupied);

        let mut encoded_samples = Vec::with_capacity(64);
        for pending in encrypting {
            encoded_samples.push(pending.await.unwrap());
        }

        let occupied = shared.clone().try_acquire_owned().unwrap();
        let mut decrypting: Vec<_> = encoded_samples
            .iter()
            .map(|encoded| Box::pin(codec.decrypt(&context, encoded)))
            .collect();
        for pending in &mut decrypting {
            assert!(futures::poll!(pending).is_pending());
        }
        assert!(matches!(
            codec.decrypt(&context, &encoded_samples[0]).await,
            Err(Error::Capacity(message)) if message == "decryption operations"
        ));
        drop(occupied);
        for pending in decrypting {
            assert_eq!(pending.await.unwrap().as_ref(), b"queued");
        }
        assert_eq!(codec.operations.available_permits(), 64);
    }

    #[tokio::test]
    async fn inline_small_payload_encrypt_decrypt_roundtrip_around_threshold() {
        let (codec, context, _) = bounded_encryption_fixture();
        for len in [
            0usize,
            1,
            1024,
            SMALL_PAYLOAD_INLINE_BYTES,
            SMALL_PAYLOAD_INLINE_BYTES + 1,
        ] {
            let payload: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let sealed = codec.encrypt(&context, &payload).await.unwrap();
            let opened = codec.decrypt(&context, &sealed).await.unwrap();
            assert_eq!(opened.as_ref(), payload.as_slice(), "len={len}");
        }
    }

    #[test]
    fn envelope_algorithm_accepts_v1_and_hybrid_v2_and_rejects_unknown() {
        assert_eq!(
            EnvelopeAlgorithm::from_u16(ENVELOPE_ALG_AES256_GCM_V1).unwrap(),
            EnvelopeAlgorithm::Aes256GcmV1
        );
        assert_eq!(
            EnvelopeAlgorithm::from_u16(ENVELOPE_ALG_HYBRID_MLKEM1024_AES256_GCM_V1).unwrap(),
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        for unsupported in [0u16, 3u16, 99u16] {
            assert!(matches!(
                EnvelopeAlgorithm::from_u16(unsupported),
                Err(Error::Corrupt(_))
            ));
        }
    }

    #[test]
    fn key_context_validate_allows_scoped_global_read_tree_keys_and_rejects_mismatches() {
        let index = IndexId {
            tenant: "tenant-a".into(),
            index: "idx-main".into(),
        };
        let tree_uuid = uuid::Uuid::new_v4();
        for key in [
            "v1/tenants/tenant-a/global-trees/idx-main/head".to_string(),
            format!("v1/tenants/tenant-a/global-trees/idx-main/{tree_uuid}/manifest"),
            format!("v1/tenants/tenant-a/global-trees/idx-main/{tree_uuid}/l0-centers/0"),
        ] {
            let ctx = KeyContext {
                index: index.clone(),
                object_key: key.clone(),
            };
            assert!(ctx.validate().is_ok(), "expected valid key {key}");
        }

        // Cross-tenant and cross-index contexts must be rejected as Unauthorized.
        for mismatched in [
            "v1/tenants/tenant-b/global-trees/idx-main/head".to_string(),
            "v1/tenants/tenant-a/global-trees/idx-other/head".to_string(),
            format!("v1/tenants/tenant-b/global-trees/idx-main/{tree_uuid}/manifest"),
            format!("v1/tenants/tenant-a/global-trees/idx-other/{tree_uuid}/l0-centers/0"),
        ] {
            let ctx = KeyContext {
                index: index.clone(),
                object_key: mismatched.clone(),
            };
            assert!(
                matches!(ctx.validate(), Err(Error::Unauthorized)),
                "expected Unauthorized for mismatched key {mismatched}"
            );
        }

        // Malformed global read tree keys must also be rejected cleanly.
        for malformed in [
            "v1/tenants/tenant-a/global-trees/idx-main/not-a-uuid/manifest",
            "v1/tenants/tenant-a/global-trees/idx-main/centers/l0",
            "v1/tenants/tenant-a/global-trees/idx-main/other",
            &format!("v1/tenants/tenant-a/global-trees/idx-main/{tree_uuid}/l0-centers/999999999"),
        ] {
            let ctx = KeyContext {
                index: index.clone(),
                object_key: malformed.into(),
            };
            assert!(
                ctx.validate().is_err(),
                "expected malformed key {malformed} to fail"
            );
        }
    }

    #[tokio::test]
    async fn external_tenant_key_provider_upcasts_binds_context_aad_and_fires_eviction_hook() {
        use std::collections::HashMap;
        use std::sync::Mutex;

        struct VaultTransitTenantManager {
            tenant: String,
            key_id: String,
            kek: [u8; 32],
        }

        impl VaultTransitTenantManager {
            fn aad(context: &KeyContext) -> Result<Vec<u8>> {
                context_bytes(context)
            }
        }

        #[async_trait]
        impl KeyManager for VaultTransitTenantManager {
            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                if context.index.tenant != self.tenant {
                    return Err(Error::Unauthorized);
                }
                let aad = Self::aad(context)?;
                let mut dek = [0u8; 32];
                random(&mut dek)?;
                let mut nonce = [0u8; 12];
                random(&mut nonce)?;
                let cipher = Aes256Gcm::new_from_slice(&self.kek)
                    .map_err(|_| corrupt("invalid external kek"))?;
                let sealed = cipher
                    .encrypt(
                        &Nonce::from(nonce),
                        Payload {
                            msg: &dek,
                            aad: &aad,
                        },
                    )
                    .map_err(|_| corrupt("external wrap failed"))?;
                let mut wrapped_bytes = Vec::with_capacity(12 + sealed.len());
                wrapped_bytes.extend_from_slice(&nonce);
                wrapped_bytes.extend_from_slice(&sealed);
                Ok(DataKey {
                    plaintext: SecretKey::new(dek),
                    wrapped: WrappedKey {
                        key_id: self.key_id.clone(),
                        bytes: wrapped_bytes,
                    },
                })
            }

            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                if context.index.tenant != self.tenant || wrapped.key_id != self.key_id {
                    return Err(Error::Unauthorized);
                }
                if wrapped.bytes.len() <= 12 {
                    return Err(corrupt("truncated wrapped key"));
                }
                let aad = Self::aad(context)?;
                let (nonce, ciphertext) = wrapped.bytes.split_at(12);
                let nonce: [u8; 12] = nonce
                    .try_into()
                    .map_err(|_| corrupt("truncated wrapped key"))?;
                let cipher = Aes256Gcm::new_from_slice(&self.kek)
                    .map_err(|_| corrupt("invalid external kek"))?;
                let plain = cipher
                    .decrypt(
                        &Nonce::from(nonce),
                        Payload {
                            msg: ciphertext,
                            aad: &aad,
                        },
                    )
                    .map_err(|_| Error::Unauthorized)?;
                let dek: [u8; 32] = plain
                    .try_into()
                    .map_err(|_| corrupt("unexpected dek length"))?;
                Ok(SecretKey::new(dek))
            }
        }

        struct MockExternalVaultProvider {
            tenants: Mutex<HashMap<String, Arc<VaultTransitTenantManager>>>,
            hook: Mutex<Option<TenantChangeHook>>,
        }

        impl MockExternalVaultProvider {
            fn rotate(&self, tenant: &str, new_key_id: &str, kek: [u8; 32]) {
                self.tenants.lock().unwrap().insert(
                    tenant.to_owned(),
                    Arc::new(VaultTransitTenantManager {
                        tenant: tenant.to_owned(),
                        key_id: new_key_id.to_owned(),
                        kek,
                    }),
                );
                if let Some(hook) = self.hook.lock().unwrap().clone() {
                    hook(tenant);
                }
            }
        }

        #[async_trait]
        impl KeyManager for MockExternalVaultProvider {
            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                self.manager(&context.index.tenant)
                    .await?
                    .generate_data_key(context)
                    .await
            }

            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.manager(&context.index.tenant)
                    .await?
                    .unwrap_data_key(context, wrapped)
                    .await
            }
        }

        #[async_trait]
        impl TenantKeyProvider for MockExternalVaultProvider {
            async fn manager(&self, tenant: &str) -> Result<Arc<dyn KeyManager>> {
                let guard = self.tenants.lock().unwrap();
                let mgr = guard.get(tenant).cloned().ok_or(Error::Unauthorized)?;
                Ok(mgr)
            }

            fn set_eviction_hook(&self, hook: TenantChangeHook) {
                *self.hook.lock().unwrap() = Some(hook);
            }
        }

        let concrete = Arc::new(MockExternalVaultProvider {
            tenants: Mutex::new(HashMap::from([(
                "tenant-a".into(),
                Arc::new(VaultTransitTenantManager {
                    tenant: "tenant-a".into(),
                    key_id: "vault:transit/tenant-a:v1".into(),
                    kek: [0x11; 32],
                }),
            )])),
            hook: Mutex::new(None),
        });
        let provider: Arc<dyn TenantKeyProvider> = concrete.clone();

        // Register eviction hook through the TenantKeyProvider trait object.
        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&evicted);
        provider.set_eviction_hook(Arc::new(move |tenant| {
            recorded.lock().unwrap().push(tenant.to_owned());
        }));

        // Verify Arc<dyn TenantKeyProvider> upcasts cleanly to Arc<dyn KeyManager>
        // both explicitly and when passed into EnvelopeCodec constructors.
        let upcast: Arc<dyn KeyManager> = provider.clone();
        let codec = EnvelopeCodec::new(provider.clone());
        let budgeted = EnvelopeCodec::with_cpu_budget(upcast, Arc::new(Semaphore::new(2)));

        let ctx_a = KeyContext {
            index: IndexId {
                tenant: "tenant-a".into(),
                index: "idx-1".into(),
            },
            object_key:
                "v1/tenants/tenant-a/indexes/idx-1/wal/11111111-1111-4111-8111-111111111111".into(),
        };
        let sealed = codec
            .encrypt(&ctx_a, b"vault-protected-secret")
            .await
            .unwrap();
        assert_eq!(
            budgeted.decrypt(&ctx_a, &sealed).await.unwrap().as_ref(),
            b"vault-protected-secret"
        );

        // Manager delegation returns a usable tenant-scoped KeyManager.
        let mgr_a = provider.manager("tenant-a").await.unwrap();
        let data_key = mgr_a.generate_data_key(&ctx_a).await.unwrap();
        assert_eq!(data_key.wrapped.key_id, "vault:transit/tenant-a:v1");
        assert!(provider.manager("tenant-missing").await.is_err());

        // Cross-tenant, cross-index, and cross-object KeyContext AAD tampering all fail closed.
        let wrong_tenant = KeyContext {
            index: IndexId {
                tenant: "tenant-b".into(),
                index: "idx-1".into(),
            },
            object_key:
                "v1/tenants/tenant-b/indexes/idx-1/wal/11111111-1111-4111-8111-111111111111".into(),
        };
        let wrong_index = KeyContext {
            index: IndexId {
                tenant: "tenant-a".into(),
                index: "idx-2".into(),
            },
            object_key:
                "v1/tenants/tenant-a/indexes/idx-2/wal/11111111-1111-4111-8111-111111111111".into(),
        };
        let wrong_object = KeyContext {
            index: ctx_a.index.clone(),
            object_key:
                "v1/tenants/tenant-a/indexes/idx-1/wal/22222222-2222-4222-8222-222222222222".into(),
        };
        for tampered in [&wrong_tenant, &wrong_index, &wrong_object] {
            assert!(codec.decrypt(tampered, &sealed).await.is_err());
            assert!(
                mgr_a
                    .unwrap_data_key(tampered, &data_key.wrapped)
                    .await
                    .is_err()
            );
        }

        // Rotation triggers the eviction hook registered through TenantKeyProvider.
        concrete.rotate("tenant-a", "vault:transit/tenant-a:v2", [0x22; 32]);
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_string()]);
        assert!(codec.decrypt(&ctx_a, &sealed).await.is_err());
    }

    #[tokio::test]
    async fn dek_cache_reuses_valid_scope_enforces_isolation_and_expires() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingKeyManager {
            inner: LocalKeyManager,
            unwraps: AtomicUsize,
            epoch: std::sync::atomic::AtomicU64,
        }

        #[async_trait]
        impl KeyManager for CountingKeyManager {
            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                self.inner.generate_data_key(context).await
            }
            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.unwraps.fetch_add(1, Ordering::SeqCst);
                self.inner.unwrap_data_key(context, wrapped).await
            }
            fn unwrap_epoch(&self) -> u64 {
                self.epoch.load(Ordering::Acquire)
            }
        }

        tokio::time::pause();
        let keys_a = Arc::new(CountingKeyManager {
            inner: LocalKeyManager::new("tenant-a".into(), "k1".into(), SecretKey::new([0x11; 32]))
                .unwrap(),
            unwraps: AtomicUsize::new(0),
            epoch: std::sync::atomic::AtomicU64::new(0),
        });
        let codec = EnvelopeCodec::new(keys_a.clone()).with_dek_cache(2, Duration::from_secs(30));
        let ctx1 = KeyContext {
            index: IndexId {
                tenant: "tenant-a".into(),
                index: "idx".into(),
            },
            object_key: "v1/tenants/tenant-a/indexes/idx/wal/11111111-1111-4111-8111-111111111111"
                .into(),
        };
        let ctx2 = KeyContext {
            index: ctx1.index.clone(),
            object_key: "v1/tenants/tenant-a/indexes/idx/wal/22222222-2222-4222-8222-222222222222"
                .into(),
        };
        let ctx3 = KeyContext {
            index: ctx1.index.clone(),
            object_key: "v1/tenants/tenant-a/indexes/idx/wal/33333333-3333-4333-8333-333333333333"
                .into(),
        };
        let wrong_ctx = KeyContext {
            index: IndexId {
                tenant: "tenant-b".into(),
                index: "idx".into(),
            },
            object_key: "v1/tenants/tenant-b/indexes/idx/wal/11111111-1111-4111-8111-111111111111"
                .into(),
        };

        let s1 = codec.encrypt(&ctx1, b"payload-1").await.unwrap();
        let s2 = codec.encrypt(&ctx2, b"payload-2").await.unwrap();
        let s3 = codec.encrypt(&ctx3, b"payload-3").await.unwrap();

        // First decrypt misses and caches; repeated decrypts hit without calling KeyManager.
        assert_eq!(
            codec.decrypt(&ctx1, &s1).await.unwrap().as_ref(),
            b"payload-1"
        );
        assert_eq!(
            codec.decrypt(&ctx1, &s1).await.unwrap().as_ref(),
            b"payload-1"
        );
        assert_eq!(keys_a.unwraps.load(Ordering::SeqCst), 1);

        // Wrong context never hits cache and fails closed without bumping unwrap count if mismatch.
        assert!(codec.decrypt(&wrong_ctx, &s1).await.is_err());
        assert_eq!(keys_a.unwraps.load(Ordering::SeqCst), 1);

        // LRU capacity = 2 evicts ctx1 once ctx2 and ctx3 enter.
        assert_eq!(
            codec.decrypt(&ctx2, &s2).await.unwrap().as_ref(),
            b"payload-2"
        );
        assert_eq!(
            codec.decrypt(&ctx3, &s3).await.unwrap().as_ref(),
            b"payload-3"
        );
        assert_eq!(codec.dek_cache.len(), 2);
        assert_eq!(keys_a.unwraps.load(Ordering::SeqCst), 3);

        // ctx1 was evicted -> triggers fresh unwrap.
        assert_eq!(
            codec.decrypt(&ctx1, &s1).await.unwrap().as_ref(),
            b"payload-1"
        );
        assert_eq!(keys_a.unwraps.load(Ordering::SeqCst), 4);

        // Advancing past TTL expires entry -> triggers fresh unwrap.
        tokio::time::advance(Duration::from_secs(31)).await;
        assert_eq!(
            codec.decrypt(&ctx1, &s1).await.unwrap().as_ref(),
            b"payload-1"
        );
        assert_eq!(keys_a.unwraps.load(Ordering::SeqCst), 5);

        // Epoch bump immediately invalidates cached DEKs.
        keys_a.epoch.fetch_add(1, Ordering::AcqRel);
        assert_eq!(
            codec.decrypt(&ctx1, &s1).await.unwrap().as_ref(),
            b"payload-1"
        );
        assert_eq!(keys_a.unwraps.load(Ordering::SeqCst), 6);

        // Tenant eviction purges cached DEKs for tenant-a.
        assert!(codec.evict_tenant("tenant-b") == 0);
        assert!(codec.evict_tenant("tenant-a") >= 1);
        assert_eq!(codec.dek_cache.len(), 0);
    }

    #[derive(Debug)]
    struct CountingObjectStore {
        inner: ::object_store::memory::InMemory,
        bytes_read: std::sync::atomic::AtomicU64,
        get_opts_calls: std::sync::atomic::AtomicUsize,
        get_ranges_calls: std::sync::atomic::AtomicUsize,
        get_ranges_segments: std::sync::atomic::AtomicUsize,
    }

    impl CountingObjectStore {
        fn new() -> Self {
            Self {
                inner: ::object_store::memory::InMemory::new(),
                bytes_read: std::sync::atomic::AtomicU64::new(0),
                get_opts_calls: std::sync::atomic::AtomicUsize::new(0),
                get_ranges_calls: std::sync::atomic::AtomicUsize::new(0),
                get_ranges_segments: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn reset_counters(&self) {
            self.bytes_read
                .store(0, std::sync::atomic::Ordering::SeqCst);
            self.get_opts_calls
                .store(0, std::sync::atomic::Ordering::SeqCst);
            self.get_ranges_calls
                .store(0, std::sync::atomic::Ordering::SeqCst);
            self.get_ranges_segments
                .store(0, std::sync::atomic::Ordering::SeqCst);
        }

        fn bytes_read(&self) -> u64 {
            self.bytes_read.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn get_opts_calls(&self) -> usize {
            self.get_opts_calls
                .load(std::sync::atomic::Ordering::SeqCst)
        }

        fn get_ranges_calls(&self) -> usize {
            self.get_ranges_calls
                .load(std::sync::atomic::Ordering::SeqCst)
        }

        fn get_ranges_segments(&self) -> usize {
            self.get_ranges_segments
                .load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    type CountingRangeStore = CountingObjectStore;

    impl std::fmt::Display for CountingObjectStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CountingObjectStore")
        }
    }

    #[async_trait]
    impl ::object_store::ObjectStore for CountingObjectStore {
        async fn put_opts(
            &self,
            location: &::object_store::path::Path,
            payload: ::object_store::PutPayload,
            opts: ::object_store::PutOptions,
        ) -> ::object_store::Result<::object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &::object_store::path::Path,
            opts: ::object_store::PutMultipartOptions,
        ) -> ::object_store::Result<Box<dyn ::object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &::object_store::path::Path,
            options: ::object_store::GetOptions,
        ) -> ::object_store::Result<::object_store::GetResult> {
            self.get_opts_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let result = self.inner.get_opts(location, options).await?;
            let read_len = result.range.end.saturating_sub(result.range.start);
            self.bytes_read
                .fetch_add(read_len, std::sync::atomic::Ordering::SeqCst);
            Ok(result)
        }

        async fn get_ranges(
            &self,
            location: &::object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> ::object_store::Result<Vec<Bytes>> {
            self.get_ranges_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.get_ranges_segments
                .fetch_add(ranges.len(), std::sync::atomic::Ordering::SeqCst);
            let slices = self.inner.get_ranges(location, ranges).await?;
            let total: u64 = slices.iter().map(|b| b.len() as u64).sum();
            self.bytes_read
                .fetch_add(total, std::sync::atomic::Ordering::SeqCst);
            Ok(slices)
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, ::object_store::Result<::object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&::object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, ::object_store::Result<::object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&::object_store::path::Path>,
        ) -> ::object_store::Result<::object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &::object_store::path::Path,
            to: &::object_store::path::Path,
            options: ::object_store::CopyOptions,
        ) -> ::object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    struct LargeWrappedKeyManager {
        inner: LocalKeyManager,
        pad_bytes: usize,
    }

    #[async_trait]
    impl KeyManager for LargeWrappedKeyManager {
        async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
            let mut key = self.inner.generate_data_key(context).await?;
            key.wrapped.bytes.resize(60 + self.pad_bytes, 0xA5);
            Ok(key)
        }

        async fn unwrap_data_key(
            &self,
            context: &KeyContext,
            wrapped: &WrappedKey,
        ) -> Result<SecretKey> {
            if wrapped.bytes.len() != 60 + self.pad_bytes {
                return Err(corrupt("unexpected padded wrapped key length"));
            }
            let trimmed = WrappedKey {
                key_id: wrapped.key_id.clone(),
                bytes: wrapped.bytes[..60].to_vec(),
            };
            self.inner.unwrap_data_key(context, &trimmed).await
        }
    }

    fn pseudo_random_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            out.push((z & 0xff) as u8);
        }
        out
    }

    fn compressible_bytes(len: usize) -> Vec<u8> {
        let pattern = b"s3search-compressible-chunk-pattern-0123456789abcdef-";
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let take = pattern.len().min(len - out.len());
            out.extend_from_slice(&pattern[..take]);
        }
        out
    }

    fn range_test_context() -> KeyContext {
        KeyContext {
            index: IndexId {
                tenant: "tenant".into(),
                index: "index".into(),
            },
            object_key: "v1/tenants/tenant/indexes/index/wal/11111111-1111-4111-8111-111111111111"
                .into(),
        }
    }

    fn checkpoint_rerank_test_context() -> KeyContext {
        KeyContext {
            index: IndexId {
                tenant: "tenant".into(),
                index: "index".into(),
            },
            object_key: "v1/tenants/tenant/indexes/index/checkpoints/11111111-1111-4111-8111-111111111111/l1-rerank/0/0/0"
                .into(),
        }
    }

    #[tokio::test]
    async fn parse_envelope_header_prefix_accepts_full_or_prefix_and_rejects_truncation() {
        let keys =
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([3; 32])).unwrap();
        let codec = EnvelopeCodec::new(Arc::new(keys));
        let ctx = range_test_context();
        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 123, 42);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let full_info = inspect_envelope(&encoded).unwrap();
        let hdr_len = full_info.header_bytes as usize;

        assert_eq!(parse_envelope_header_prefix(&encoded).unwrap(), full_info);
        assert_eq!(
            parse_envelope_header_prefix(&encoded[..hdr_len]).unwrap(),
            full_info
        );
        assert_eq!(
            parse_envelope_header_prefix(&encoded[..hdr_len + 37]).unwrap(),
            full_info
        );

        for truncated_len in [0_usize, 1, FIXED_HEADER - 1, FIXED_HEADER, hdr_len - 1] {
            assert!(
                matches!(
                    parse_envelope_header_prefix(&encoded[..truncated_len]),
                    Err(Error::Corrupt(_))
                ),
                "expected Corrupt for truncated_len={truncated_len}"
            );
        }
    }

    #[tokio::test]
    #[allow(clippy::reversed_empty_ranges)]
    async fn chunk_byte_ranges_for_plaintext_table_and_overflow_bounds() {
        let keys =
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([5; 32])).unwrap();
        let codec = EnvelopeCodec::new(Arc::new(keys));
        let ctx = range_test_context();
        let total = CHUNK_BYTES * 3 + 500;
        let encoded = codec
            .encrypt(&ctx, &pseudo_random_bytes(total, 99))
            .await
            .unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        let cs = CHUNK_BYTES as u64;

        let valid_cases: &[(&str, std::ops::Range<u64>, &[usize])] = &[
            ("empty_at_start", 0..0, &[]),
            ("empty_at_mid", cs..cs, &[]),
            ("empty_at_end", total as u64..total as u64, &[]),
            ("first_byte", 0..1, &[0]),
            ("single_chunk_mid", 100..500, &[0]),
            ("exact_chunk0", 0..cs, &[0]),
            ("exact_chunk1", cs..2 * cs, &[1]),
            ("cross_0_1", (cs - 1)..(cs + 1), &[0, 1]),
            ("cross_1_2_3", (cs + 17)..(3 * cs + 10), &[1, 2, 3]),
            ("tail_only", (3 * cs)..(total as u64), &[3]),
            ("full_object", 0..(total as u64), &[0, 1, 2, 3]),
        ];
        for (name, range, expected_chunks) in valid_cases {
            let mapped = chunk_byte_ranges_for_plaintext(&info, range.clone())
                .unwrap_or_else(|e| panic!("case {name} failed: {e}"));
            let got_chunks: Vec<usize> = mapped.iter().map(|(i, _)| *i).collect();
            assert_eq!(got_chunks.as_slice(), *expected_chunks, "case={name}");
            for (idx, cipher_range) in mapped {
                let c = &info.chunks[idx];
                let exp_start = u64::from(info.header_bytes) + u64::from(c.offset);
                let exp_end = exp_start + u64::from(c.ciphertext_bytes);
                assert_eq!(cipher_range, exp_start..exp_end, "case={name} chunk={idx}");
            }
        }

        let invalid_cases: &[(&str, std::ops::Range<u64>)] = &[
            ("inverted", 10..9),
            ("oob_end", 0..(total as u64 + 1)),
            ("oob_empty", (total as u64 + 1)..(total as u64 + 1)),
            ("oob_u64_max", (u64::MAX - 1)..u64::MAX),
        ];
        for (name, range) in invalid_cases {
            assert!(
                matches!(
                    chunk_byte_ranges_for_plaintext(&info, range.clone()),
                    Err(Error::Corrupt(_))
                ),
                "expected Corrupt for case={name}"
            );
        }

        // Synthetic overflow/mismatch in EnvelopeInfo must fail closed with Error::Corrupt.
        let mut bad_info = info.clone();
        bad_info.plaintext_bytes = total as u64 + 10;
        assert!(matches!(
            chunk_byte_ranges_for_plaintext(&bad_info, 0..10),
            Err(Error::Corrupt(_))
        ));

        let mut bad_tag = info.clone();
        bad_tag.chunks[0].ciphertext_bytes = (TAG_BYTES - 1) as u32;
        assert!(matches!(
            chunk_byte_ranges_for_plaintext(&bad_tag, 0..10),
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    #[allow(clippy::reversed_empty_ranges)]
    async fn open_plaintext_range_table_covers_compressed_uncompressed_boundaries_tamper_and_large_header()
     {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([11; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();

        // Build mixed-compression payload: chunk 0 compressible, chunk 1 random (uncompressed),
        // chunk 2 compressible, chunk 3 partial random.
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&compressible_bytes(CHUNK_BYTES));
        mixed.extend_from_slice(&pseudo_random_bytes(CHUNK_BYTES, 101));
        mixed.extend_from_slice(&compressible_bytes(CHUNK_BYTES));
        mixed.extend_from_slice(&pseudo_random_bytes(1337, 202));

        let encoded = codec.encrypt(&ctx, &mixed).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert!(info.chunks[0].compressed);
        assert!(!info.chunks[1].compressed);
        assert!(info.chunks[2].compressed);
        assert!(!info.chunks[3].compressed);

        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store.put(&path, encoded.clone().into()).await.unwrap();

        let cs = CHUNK_BYTES as u64;
        let len = mixed.len() as u64;
        let cases: &[(&str, std::ops::Range<u64>)] = &[
            ("empty_zero", 0..0),
            ("empty_mid", cs..cs),
            ("empty_end", len..len),
            ("single_compressed_chunk", 123..4567),
            ("single_uncompressed_chunk", (cs + 50)..(cs + 9000)),
            ("cross_comp_to_uncomp", (cs - 128)..(cs + 128)),
            ("cross_uncomp_to_comp", (2 * cs - 7)..(2 * cs + 19)),
            ("cross_three_chunks", (cs / 2)..(2 * cs + 512)),
            ("tail_partial_chunk", (3 * cs + 10)..len),
            ("full_object", 0..len),
        ];

        for (name, range) in cases {
            let got = codec
                .open_plaintext_range(&ctx, &store, &path, range.clone())
                .await
                .unwrap_or_else(|e| panic!("case {name} failed: {e}"));
            let expected = &mixed[range.start as usize..range.end as usize];
            assert_eq!(got.as_ref(), expected, "case={name}");
        }

        // Full-object equivalence with decrypt().
        let full_via_decrypt = codec.decrypt(&ctx, &encoded).await.unwrap();
        let full_via_range = codec
            .open_plaintext_range(&ctx, &store, &path, 0..len)
            .await
            .unwrap();
        assert_eq!(full_via_range, full_via_decrypt);

        // Out-of-bounds and inverted ranges fail closed.
        for bad_range in [10..9, 0..(len + 1), len..(len + 1), (len + 1)..(len + 1)] {
            assert!(
                matches!(
                    codec
                        .open_plaintext_range(&ctx, &store, &path, bad_range.clone())
                        .await,
                    Err(Error::Corrupt(_))
                ),
                "expected Corrupt for bad_range={bad_range:?}"
            );
        }

        // Tamper detection: flipping a bit in header (nonce prefix) or any fetched chunk fails closed.
        let mut tampered_header = encoded.to_vec();
        tampered_header[33] ^= 0x01; // inside 8-byte nonce prefix authenticated in header AAD
        let bad_hdr_path = ::object_store::path::Path::from("tampered-header");
        store
            .put(&bad_hdr_path, Bytes::from(tampered_header).into())
            .await
            .unwrap();
        assert!(matches!(
            codec
                .open_plaintext_range(&ctx, &store, &bad_hdr_path, (cs + 10)..(cs + 100))
                .await,
            Err(Error::Corrupt(_))
        ));

        for chunk_idx in 0..info.chunks.len() {
            let mut tampered = encoded.to_vec();
            let flip_pos = info.header_bytes as usize + info.chunks[chunk_idx].offset as usize + 5;
            tampered[flip_pos] ^= 0x80;
            let p = ::object_store::path::Path::from(format!("tampered-chunk-{chunk_idx}"));
            store.put(&p, Bytes::from(tampered).into()).await.unwrap();
            let plain_pos = (chunk_idx as u64) * cs + 1;
            assert!(
                matches!(
                    codec
                        .open_plaintext_range(&ctx, &store, &p, plain_pos..(plain_pos + 16))
                        .await,
                    Err(Error::Corrupt(_))
                ),
                "expected Corrupt for tampered chunk {chunk_idx}"
            );
        }

        // Large header (> 4096 bytes) exercises the header extension read path.
        let large_keys = Arc::new(LargeWrappedKeyManager {
            inner: LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([13; 32]))
                .unwrap(),
            pad_bytes: 4500,
        });
        let large_codec = EnvelopeCodec::new(large_keys);
        let large_encoded = large_codec.encrypt(&ctx, &mixed).await.unwrap();
        let large_info = inspect_envelope(&large_encoded).unwrap();
        assert!(u64::from(large_info.header_bytes) > HEADER_PREFIX_FAST_BYTES);
        let large_path = ::object_store::path::Path::from("large-header");
        store.put(&large_path, large_encoded.into()).await.unwrap();
        let slice = large_codec
            .open_plaintext_range(&ctx, &store, &large_path, (cs - 16)..(cs + 48))
            .await
            .unwrap();
        assert_eq!(
            slice.as_ref(),
            &mixed[(CHUNK_BYTES - 16)..(CHUNK_BYTES + 48)]
        );
    }

    #[tokio::test]
    async fn open_plaintext_range_reads_dramatically_fewer_bytes_on_one_mib_object() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([19; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();

        // 1 MiB incompressible payload -> 16 chunks of 64 KiB each.
        let payload = pseudo_random_bytes(MAX_BATCH_BYTES, 777);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let full_object_bytes = encoded.len() as u64;
        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();

        // Baseline full GET bytes.
        store.reset_counters();
        let _full = store.get(&path).await.unwrap().bytes().await.unwrap();
        let full_get_bytes = store.bytes_read();
        assert_eq!(full_get_bytes, full_object_bytes);

        // Range read of a 4 KiB slice inside chunk 9 (576 KiB..580 KiB).
        let range = (9 * CHUNK_BYTES as u64 + 1024)..(9 * CHUNK_BYTES as u64 + 5120);
        store.reset_counters();
        let got = codec
            .open_plaintext_range(&ctx, &store, &path, range.clone())
            .await
            .unwrap();
        let range_bytes_read = store.bytes_read();
        assert_eq!(
            got.as_ref(),
            &payload[range.start as usize..range.end as usize]
        );
        assert_eq!(store.get_ranges_calls(), 1);
        // Header prefix (4 KiB) + 1 chunk (64 KiB + 16 B tag) = ~68 KiB vs >1024 KiB (>93% savings).
        assert!(
            range_bytes_read * 10 < full_get_bytes,
            "expected >90% reduction: range_bytes_read={range_bytes_read}, full_get_bytes={full_get_bytes}"
        );
    }

    #[tokio::test]
    async fn columnar_rerank_300doc_768d_over_s3se_range_read_reduces_s3_bytes_over_80_percent() {
        use ::object_store::ObjectStoreExt as _;
        use s3v_format::{
            ColumnarRerankHeader, VectorStoragePrecision, decode_columnar_metadata_slice,
            decode_columnar_vector_slice, encode_columnar_rerank_page,
        };
        use s3v_proto::{Document, FORMAT_VERSION, IndexSchema, Metric, VersionedDocument};

        let dim = 768_usize;
        let doc_count = 300_usize;
        let ctx = range_test_context();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Euclidean,
        };
        let cursor = 10_000_u64;

        // Deterministic Gaussian float32 vectors (realistic full-entropy embeddings) + JSON metadata.
        let mut state = 0x1717_cafe_babe_0001_u64;
        let mut records = Vec::with_capacity(doc_count);
        for i in 0..doc_count {
            let mut vector = Vec::with_capacity(dim);
            for _ in 0..dim {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z1 = state;
                z1 = (z1 ^ (z1 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z1 = (z1 ^ (z1 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z1 ^= z1 >> 31;
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z2 = state;
                z2 = (z2 ^ (z2 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z2 = (z2 ^ (z2 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z2 ^= z2 >> 31;
                let u1 = (((z1 >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64);
                let u2 = (((z2 >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64);
                let g = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
                vector.push(g);
            }
            records.push(VersionedDocument {
                sequence: (i as u64) + 1,
                document: Document {
                    key: format!("doc-{i:04}"),
                    vector,
                    text: Some(format!(
                        "columnar rerank payload document number {i:04} for S3SE range read verification"
                    )),
                    metadata: BTreeMap::from([
                        ("tenant_group".into(), serde_json::json!(format!("grp-{}", i % 8))),
                        ("rank".into(), serde_json::json!(i as u64)),
                        ("active".into(), serde_json::json!(i % 2 == 0)),
                    ]),
                },
            });
        }

        let page = encode_columnar_rerank_page(
            &ctx.index,
            &schema,
            cursor,
            VectorStoragePrecision::F32,
            &records,
        )
        .unwrap();

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([23; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys).with_dek_cache(16, Duration::from_secs(60));
        let encrypted = codec.encrypt(&ctx, &page).await.unwrap();

        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store.put(&path, encrypted.clone().into()).await.unwrap();

        // Baseline: full encrypted page download.
        store.reset_counters();
        let full_obj = store.get(&path).await.unwrap().bytes().await.unwrap();
        let full_s3_bytes = store.bytes_read();
        assert_eq!(full_s3_bytes, encrypted.len() as u64);
        assert_eq!(full_obj.len(), encrypted.len());

        // Selective columnar rerank via `open_plaintext_range`:
        // 1. Header prefix (never reading vectors/metadata)
        // 2. 4 candidate vectors
        // 3. Metadata offsets + metadata for those 4 winners
        store.reset_counters();
        let hdr_prefix = codec
            .open_plaintext_range(&ctx, &store, &path, 0..1024)
            .await
            .unwrap();
        let header =
            ColumnarRerankHeader::parse_prefix_for_scope(&hdr_prefix, &ctx.index, &schema, cursor)
                .unwrap();
        assert_eq!(header.row_count as usize, doc_count);

        let candidates = [44_usize, 45, 46, 47];
        let vec_ranges = header.vector_rows_ranges(&candidates).unwrap();
        let vec_span = vec_ranges.first().unwrap().start..vec_ranges.last().unwrap().end;
        let vec_bytes = codec
            .open_plaintext_range(&ctx, &store, &path, vec_span)
            .await
            .unwrap();
        let stride = header.vector_row_bytes() as usize;
        for (slot, &row_idx) in candidates.iter().enumerate() {
            let decoded_vec = decode_columnar_vector_slice(
                &vec_bytes[slot * stride..(slot + 1) * stride],
                dim,
                header.precision,
            )
            .unwrap();
            assert_eq!(decoded_vec, records[row_idx].document.vector);
        }

        let meta_offsets = codec
            .open_plaintext_range(&ctx, &store, &path, header.metadata_offsets_range())
            .await
            .unwrap();
        let meta_ranges: Vec<std::ops::Range<u64>> = candidates
            .iter()
            .map(|&row_idx| header.metadata_row_range(row_idx, &meta_offsets).unwrap())
            .collect();
        let meta_span = meta_ranges.first().unwrap().start..meta_ranges.last().unwrap().end;
        let meta_bytes = codec
            .open_plaintext_range(&ctx, &store, &path, meta_span.clone())
            .await
            .unwrap();
        for (&row_idx, r) in candidates.iter().zip(&meta_ranges) {
            let rel_start = (r.start - meta_span.start) as usize;
            let rel_end = (r.end - meta_span.start) as usize;
            let decoded_meta =
                decode_columnar_metadata_slice(&meta_bytes[rel_start..rel_end]).unwrap();
            assert_eq!(decoded_meta.text, records[row_idx].document.text);
            assert_eq!(decoded_meta.metadata, records[row_idx].document.metadata);
        }

        let selective_s3_bytes = store.bytes_read();
        let reduction_pct = (1.0 - (selective_s3_bytes as f64) / (full_s3_bytes as f64)) * 100.0;
        eprintln!(
            "ColumnarRerank + S3SE open_plaintext_range (300x768d F32, 4 candidates + metadata): \
             full={full_s3_bytes} B, selective={selective_s3_bytes} B, reduction={reduction_pct:.2}%"
        );
        assert!(
            reduction_pct > 80.0,
            "expected >80% S3 byte reduction, got {reduction_pct:.2}% \
             (selective={selective_s3_bytes} B vs full={full_s3_bytes} B)"
        );

        // Also verify `open_plaintext_ranges` deduplicates shared chunks across header + vectors + metadata.
        store.reset_counters();
        let mut batched_ranges = Vec::with_capacity(6);
        batched_ranges.push(0..1024);
        batched_ranges.extend(header.vector_rows_ranges(&candidates).unwrap());
        batched_ranges.push(header.metadata_offsets_range());
        let batched_slices = codec
            .open_plaintext_ranges(&ctx, &store, &path, &batched_ranges)
            .await
            .unwrap();
        assert_eq!(batched_slices.len(), 6);
        for (slot, &row_idx) in candidates.iter().enumerate() {
            let decoded_vec =
                decode_columnar_vector_slice(&batched_slices[1 + slot], dim, header.precision)
                    .unwrap();
            assert_eq!(decoded_vec, records[row_idx].document.vector);
        }
        let meta_only_ranges: Vec<std::ops::Range<u64>> = candidates
            .iter()
            .map(|&row_idx| {
                header
                    .metadata_row_range(row_idx, &batched_slices[5])
                    .unwrap()
            })
            .collect();
        let batched_meta = codec
            .open_plaintext_ranges(&ctx, &store, &path, &meta_only_ranges)
            .await
            .unwrap();
        for (&row_idx, raw) in candidates.iter().zip(&batched_meta) {
            let decoded_meta = decode_columnar_metadata_slice(raw).unwrap();
            assert_eq!(decoded_meta.text, records[row_idx].document.text);
            assert_eq!(decoded_meta.metadata, records[row_idx].document.metadata);
        }
        let batched_s3_bytes = store.bytes_read();
        let batched_reduction_pct =
            (1.0 - (batched_s3_bytes as f64) / (full_s3_bytes as f64)) * 100.0;
        eprintln!(
            "ColumnarRerank + S3SE open_plaintext_ranges (300x768d F32, 4 candidates + metadata): \
             full={full_s3_bytes} B, selective={batched_s3_bytes} B, reduction={batched_reduction_pct:.2}%"
        );
        assert!(
            batched_reduction_pct > 70.0,
            "expected >70% batched S3 byte reduction (with 1-chunk gap coalescing), got {batched_reduction_pct:.2}%"
        );
    }

    #[tokio::test]
    async fn open_plaintext_range_empty_range_rejects_header_only_or_tampered_object() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([23; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();
        let store = CountingObjectStore::new();

        // Valid empty range on intact object succeeds and still authenticates chunk 0.
        let encoded = codec.encrypt(&ctx, b"hello-world").await.unwrap();
        let intact_path = ::object_store::path::Path::from("intact-empty-range");
        store
            .put(&intact_path, encoded.clone().into())
            .await
            .unwrap();
        assert!(
            codec
                .open_plaintext_range(&ctx, &store, &intact_path, 0..0)
                .await
                .unwrap()
                .is_empty()
        );

        // Tampered chunk 0 fails closed even on empty range 0..0.
        let info = inspect_envelope(&encoded).unwrap();
        let mut tampered_chunk0 = encoded.to_vec();
        tampered_chunk0[info.header_bytes as usize] ^= 0xff;
        let bad_chunk0 = ::object_store::path::Path::from("tampered-chunk0-empty-range");
        store
            .put(&bad_chunk0, Bytes::from(tampered_chunk0).into())
            .await
            .unwrap();
        assert!(matches!(
            codec
                .open_plaintext_range(&ctx, &store, &bad_chunk0, 0..0)
                .await,
            Err(Error::Corrupt(_))
        ));

        // Header-only object (ciphertext truncated completely) fails 0..0 with Corrupt.
        let header_only = encoded.slice(..info.header_bytes as usize);
        let header_only_path = ::object_store::path::Path::from("header-only");
        store
            .put(&header_only_path, header_only.into())
            .await
            .unwrap();
        assert!(matches!(
            codec
                .open_plaintext_range(&ctx, &store, &header_only_path, 0..0)
                .await,
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    async fn open_plaintext_range_rejects_truncated_multichunk_envelope() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([29; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();
        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 128, 991);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert!(info.chunks.len() >= 3);

        // Drop final chunk bytes while leaving chunk 0 intact; reading within chunk 0 must fail closed.
        let truncated = encoded.slice(..encoded.len() - 4);
        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from("truncated-tail");
        store.put(&path, truncated.into()).await.unwrap();
        assert!(matches!(
            codec.open_plaintext_range(&ctx, &store, &path, 0..32).await,
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    async fn open_plaintext_ranges_rejects_oversized_cumulative_output_before_allocating() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([31; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();
        let payload = pseudo_random_bytes(CHUNK_BYTES * 3, 555);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from("bounded-batch");
        store.put(&path, encoded.into()).await.unwrap();
        store.reset_counters();

        // 20 identical 128 KiB ranges total 2.5 MiB > MAX_BATCH_BYTES (1 MiB): reject pre-I/O.
        let oversized_ranges = vec![0..(128 * 1024); 20];
        assert!(matches!(
            codec
                .open_plaintext_ranges(&ctx, &store, &path, &oversized_ranges)
                .await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(store.get_ranges_calls(), 0);
        assert_eq!(store.bytes_read(), 0);
    }

    fn scoped_context(tenant: &str, index: &str, suffix: &str) -> ScopedContext {
        ScopedContext {
            index: IndexId {
                tenant: tenant.into(),
                index: index.into(),
            },
            object_key: format!("v1/tenants/{tenant}/indexes/{index}/wal/{suffix}"),
        }
    }

    #[tokio::test]
    async fn open_plaintext_ranges_verified_caches_header_and_skips_repeat_header_gets() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([41; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys).with_dek_cache(8, Duration::from_secs(60));
        let scoped = scoped_context("tenant", "index", "11111111-1111-4111-8111-111111111111");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        // 4 chunks so chunk 2 and chunk 3 do not overlap chunk 0.
        let payload = pseudo_random_bytes(CHUNK_BYTES * 3 + 512, 4242);
        let encoded = codec.encrypt(&key_ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        let header_sha256: [u8; 32] = Sha256::digest(&encoded[..info.header_bytes as usize]).into();
        let target = VerifiedRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_header_sha256: Some(header_sha256),
        };

        let store = CountingRangeStore::new();
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.clone().into()).await.unwrap();
        store.reset_counters();

        // 1st call (cache miss): fetches header prefix + authenticates chunk 0 + chunk 2.
        let r1 = (CHUNK_BYTES * 2 + 17)..(CHUNK_BYTES * 2 + 145);
        let got1 = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &target,
                std::slice::from_ref(&r1),
            )
            .await
            .unwrap();
        assert_eq!(got1.len(), 1);
        assert_eq!(got1[0].as_ref(), &payload[r1.clone()]);
        assert_eq!(store.get_opts_calls(), 1);
        assert_eq!(store.get_ranges_calls(), 1);
        assert_eq!(codec.verified_header_cache.len(), 1);
        // Miss fetched chunk 0 + chunk 2 + header prefix.
        let miss_bytes = store.bytes_read();
        assert!(
            miss_bytes
                > u64::from(info.chunks[0].ciphertext_bytes + info.chunks[2].ciphertext_bytes)
        );

        // 2nd call (cache hit) targeting chunk 1 and chunk 3: 0 header GETs, 1 get_ranges call,
        // 1 gap-bridged segment covering chunks 1..=3 (no chunk 0!).
        store.reset_counters();
        let r2a = (CHUNK_BYTES + 10)..(CHUNK_BYTES + 250);
        let r2b = (CHUNK_BYTES * 3 + 32)..(CHUNK_BYTES * 3 + 96);
        let got2 = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &target,
                &[r2a.clone(), r2b.clone()],
            )
            .await
            .unwrap();
        assert_eq!(got2.len(), 2);
        assert_eq!(got2[0].as_ref(), &payload[r2a]);
        assert_eq!(got2[1].as_ref(), &payload[r2b]);
        assert_eq!(store.get_opts_calls(), 0);
        assert_eq!(store.get_ranges_calls(), 1);
        assert_eq!(store.get_ranges_segments(), 1);
        assert_eq!(
            store.bytes_read(),
            u64::from(
                info.chunks[1].ciphertext_bytes
                    + info.chunks[2].ciphertext_bytes
                    + info.chunks[3].ciphertext_bytes
            )
        );

        // Cache hit when target omits expected_header_sha256 also skips header GETs.
        store.reset_counters();
        let target_no_sha = VerifiedRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_header_sha256: None,
        };
        let got3 = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &target_no_sha,
                std::slice::from_ref(&(10..50)),
            )
            .await
            .unwrap();
        assert_eq!(got3[0].as_ref(), &payload[10..50]);
        assert_eq!(store.get_opts_calls(), 0);
        assert_eq!(store.get_ranges_calls(), 1);
        assert_eq!(
            store.bytes_read(),
            u64::from(info.chunks[0].ciphertext_bytes)
        );

        // When chunk 0 IS requested on a cache miss, chunk 0 is served from the single
        // header+chunk0 prefix GET and only chunk 2 is fetched via `get_ranges`.
        codec.evict_tenant("tenant");
        store.reset_counters();
        let got4 = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &target,
                &[0..64, (CHUNK_BYTES * 2)..(CHUNK_BYTES * 2 + 64)],
            )
            .await
            .unwrap();
        assert_eq!(got4[0].as_ref(), &payload[0..64]);
        assert_eq!(
            got4[1].as_ref(),
            &payload[(CHUNK_BYTES * 2)..(CHUNK_BYTES * 2 + 64)]
        );
        assert_eq!(store.get_opts_calls(), 1);
        assert_eq!(store.get_ranges_calls(), 1);
        let expected_hdr_read = (encoded.len() as u64).min(HEADER_PLUS_CHUNK0_PREFETCH_BYTES);
        assert_eq!(
            store.bytes_read(),
            expected_hdr_read + u64::from(info.chunks[2].ciphertext_bytes)
        );

        // Cold prefix-only read within chunk 0 completes in 1 single GET RTT (`get_ranges_calls == 0`).
        codec.evict_tenant("tenant");
        store.reset_counters();
        let got5 = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &target,
                std::slice::from_ref(&(0..1024)),
            )
            .await
            .unwrap();
        assert_eq!(got5[0].as_ref(), &payload[0..1024]);
        assert_eq!(store.get_opts_calls(), 1);
        assert_eq!(store.get_ranges_calls(), 0);
        assert_eq!(store.bytes_read(), expected_hdr_read);
    }

    #[tokio::test]
    async fn open_plaintext_ranges_verified_rejects_mismatched_bytes_sha_or_tampered_chunk0_with_zero_decrypts()
     {
        use ::object_store::ObjectStoreExt as _;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingDecryptKeys {
            inner: LocalKeyManager,
            unwraps: AtomicUsize,
        }

        #[async_trait]
        impl KeyManager for CountingDecryptKeys {
            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                self.inner.generate_data_key(context).await
            }
            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.unwraps.fetch_add(1, Ordering::SeqCst);
                self.inner.unwrap_data_key(context, wrapped).await
            }
        }

        let keys = Arc::new(CountingDecryptKeys {
            inner: LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([47; 32]))
                .unwrap(),
            unwraps: AtomicUsize::new(0),
        });
        let codec = EnvelopeCodec::new(keys.clone());
        let scoped = scoped_context("tenant", "index", "22222222-2222-4222-8222-222222222222");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };
        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 64, 7373);
        let encoded = codec.encrypt(&key_ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        let header_sha256: [u8; 32] = Sha256::digest(&encoded[..info.header_bytes as usize]).into();

        let store = CountingRangeStore::new();
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.clone().into()).await.unwrap();

        // 1. Pre-I/O range bounds fail before any store or key-manager call.
        store.reset_counters();
        let valid_target = VerifiedRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_header_sha256: Some(header_sha256),
        };
        let too_many = vec![0..1; MAX_PLAINTEXT_RANGES + 1];
        assert!(matches!(
            codec
                .open_plaintext_ranges_verified(&scoped, &store, &path, &valid_target, &too_many)
                .await,
            Err(Error::Invalid(_))
        ));
        let too_big = vec![0..(128 * 1024); 20];
        assert!(matches!(
            codec
                .open_plaintext_ranges_verified(&scoped, &store, &path, &valid_target, &too_big)
                .await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(store.get_opts_calls(), 0);
        assert_eq!(store.get_ranges_calls(), 0);
        assert_eq!(keys.unwraps.load(Ordering::SeqCst), 0);

        // 2. Wrong expected_bytes on cold cache fails Corrupt with 0 chunk fetches & 0 decrypts.
        for bad_bytes in [
            0_u64,
            encoded.len() as u64 - 1,
            encoded.len() as u64 + 1,
            (MAX_ENCRYPTED_BYTES + 1) as u64,
        ] {
            store.reset_counters();
            keys.unwraps.store(0, Ordering::SeqCst);
            let bad_target = VerifiedRangeTarget {
                expected_bytes: bad_bytes,
                expected_header_sha256: Some(header_sha256),
            };
            assert!(
                matches!(
                    codec
                        .open_plaintext_ranges_verified(
                            &scoped,
                            &store,
                            &path,
                            &bad_target,
                            std::slice::from_ref(&(0..32)),
                        )
                        .await,
                    Err(Error::Corrupt(_))
                ),
                "expected Corrupt for bad_bytes={bad_bytes}"
            );
            assert_eq!(store.get_ranges_calls(), 0);
            assert_eq!(keys.unwraps.load(Ordering::SeqCst), 0);
        }

        // 3. Wrong expected_header_sha256 on cold cache fails Corrupt with 0 chunk fetches & 0 decrypts.
        let mut wrong_sha = header_sha256;
        wrong_sha[0] ^= 0xff;
        let bad_sha_target = VerifiedRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_header_sha256: Some(wrong_sha),
        };
        store.reset_counters();
        keys.unwraps.store(0, Ordering::SeqCst);
        assert!(matches!(
            codec
                .open_plaintext_ranges_verified(
                    &scoped,
                    &store,
                    &path,
                    &bad_sha_target,
                    std::slice::from_ref(&(0..32)),
                )
                .await,
            Err(Error::Corrupt(_))
        ));
        assert_eq!(store.get_ranges_calls(), 0);
        assert_eq!(keys.unwraps.load(Ordering::SeqCst), 0);
        assert_eq!(codec.verified_header_cache.len(), 0);

        // 4. Populate cache with valid target, then verify wrong expected_header_sha256 on warm
        //    cache STILL fails Corrupt with 0 header GETs, 0 chunk GETs, and 0 decrypts.
        let got = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &valid_target,
                std::slice::from_ref(&((CHUNK_BYTES + 4)..(CHUNK_BYTES + 20))),
            )
            .await
            .unwrap();
        assert_eq!(
            got[0].as_ref(),
            &payload[(CHUNK_BYTES + 4)..(CHUNK_BYTES + 20)]
        );
        assert_eq!(codec.verified_header_cache.len(), 1);

        store.reset_counters();
        keys.unwraps.store(0, Ordering::SeqCst);
        assert!(matches!(
            codec
                .open_plaintext_ranges_verified(
                    &scoped,
                    &store,
                    &path,
                    &bad_sha_target,
                    std::slice::from_ref(&(0..32)),
                )
                .await,
            Err(Error::Corrupt(_))
        ));
        assert_eq!(store.get_opts_calls(), 0);
        assert_eq!(store.get_ranges_calls(), 0);
        assert_eq!(keys.unwraps.load(Ordering::SeqCst), 0);

        // 5. Tampered chunk 0 when requesting only chunk 2 fails closed on cache miss and never
        //    caches the unauthenticated header.
        let tampered_scoped =
            scoped_context("tenant", "index", "33333333-3333-4333-8333-333333333333");
        let tampered_key_ctx = KeyContext {
            index: tampered_scoped.index.clone(),
            object_key: tampered_scoped.object_key.clone(),
        };
        let tampered_encoded = codec.encrypt(&tampered_key_ctx, &payload).await.unwrap();
        let tampered_info = inspect_envelope(&tampered_encoded).unwrap();
        let tampered_sha: [u8; 32] =
            Sha256::digest(&tampered_encoded[..tampered_info.header_bytes as usize]).into();
        let mut tampered_bytes = tampered_encoded.to_vec();
        tampered_bytes[tampered_info.header_bytes as usize] ^= 0x55;
        let tampered_path = ::object_store::path::Path::from(tampered_scoped.object_key.as_str());
        store
            .put(&tampered_path, Bytes::from(tampered_bytes).into())
            .await
            .unwrap();
        let cache_len_before = codec.verified_header_cache.len();
        assert!(matches!(
            codec
                .open_plaintext_ranges_verified(
                    &tampered_scoped,
                    &store,
                    &tampered_path,
                    &VerifiedRangeTarget {
                        expected_bytes: tampered_encoded.len() as u64,
                        expected_header_sha256: Some(tampered_sha),
                    },
                    std::slice::from_ref(&((CHUNK_BYTES * 2)..(CHUNK_BYTES * 2 + 16))),
                )
                .await,
            Err(Error::Corrupt(_))
        ));
        assert_eq!(codec.verified_header_cache.len(), cache_len_before);
    }

    #[tokio::test]
    async fn open_plaintext_ranges_verified_evict_tenant_is_tenant_scoped_and_bounded() {
        use ::object_store::ObjectStoreExt as _;

        struct MultiTenantKeys {
            managers: BTreeMap<String, LocalKeyManager>,
        }

        #[async_trait]
        impl KeyManager for MultiTenantKeys {
            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                self.managers
                    .get(&context.index.tenant)
                    .ok_or(Error::Unauthorized)?
                    .generate_data_key(context)
                    .await
            }
            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.managers
                    .get(&context.index.tenant)
                    .ok_or(Error::Unauthorized)?
                    .unwrap_data_key(context, wrapped)
                    .await
            }
        }

        let keys = Arc::new(MultiTenantKeys {
            managers: BTreeMap::from([
                (
                    "tenant-a".into(),
                    LocalKeyManager::new(
                        "tenant-a".into(),
                        "k1".into(),
                        SecretKey::new([0x1a; 32]),
                    )
                    .unwrap(),
                ),
                (
                    "tenant-b".into(),
                    LocalKeyManager::new(
                        "tenant-b".into(),
                        "k1".into(),
                        SecretKey::new([0x2b; 32]),
                    )
                    .unwrap(),
                ),
            ]),
        });
        let codec = EnvelopeCodec::new(keys);
        let store = CountingRangeStore::new();

        let scoped_a = scoped_context("tenant-a", "idx-1", "11111111-1111-4111-8111-111111111111");
        let scoped_b = scoped_context("tenant-b", "idx-1", "22222222-2222-4222-8222-222222222222");
        let enc_a = codec
            .encrypt(
                &KeyContext {
                    index: scoped_a.index.clone(),
                    object_key: scoped_a.object_key.clone(),
                },
                b"tenant-a-secret-payload",
            )
            .await
            .unwrap();
        let enc_b = codec
            .encrypt(
                &KeyContext {
                    index: scoped_b.index.clone(),
                    object_key: scoped_b.object_key.clone(),
                },
                b"tenant-b-secret-payload",
            )
            .await
            .unwrap();

        let path_a = ::object_store::path::Path::from(scoped_a.object_key.as_str());
        let path_b = ::object_store::path::Path::from(scoped_b.object_key.as_str());
        store.put(&path_a, enc_a.clone().into()).await.unwrap();
        store.put(&path_b, enc_b.clone().into()).await.unwrap();

        let target_a = VerifiedRangeTarget {
            expected_bytes: enc_a.len() as u64,
            expected_header_sha256: None,
        };
        let target_b = VerifiedRangeTarget {
            expected_bytes: enc_b.len() as u64,
            expected_header_sha256: None,
        };

        // Populate cache for both tenants.
        assert_eq!(
            codec
                .open_plaintext_ranges_verified(
                    &scoped_a,
                    &store,
                    &path_a,
                    &target_a,
                    std::slice::from_ref(&(0..8)),
                )
                .await
                .unwrap()[0]
                .as_ref(),
            b"tenant-a"
        );
        assert_eq!(
            codec
                .open_plaintext_ranges_verified(
                    &scoped_b,
                    &store,
                    &path_b,
                    &target_b,
                    std::slice::from_ref(&(0..8)),
                )
                .await
                .unwrap()[0]
                .as_ref(),
            b"tenant-b"
        );
        assert_eq!(codec.verified_header_cache.len(), 2);

        // Evict only tenant-a.
        assert_eq!(codec.evict_tenant("tenant-a"), 1);
        assert_eq!(codec.verified_header_cache.len(), 1);
        assert_eq!(codec.evict_tenant("tenant-missing"), 0);

        // tenant-b remains cached (0 header GETs), while tenant-a must re-fetch header+chunk0 (1 GET, 0 get_ranges).
        store.reset_counters();
        assert_eq!(
            codec
                .open_plaintext_ranges_verified(
                    &scoped_b,
                    &store,
                    &path_b,
                    &target_b,
                    std::slice::from_ref(&(0..8)),
                )
                .await
                .unwrap()[0]
                .as_ref(),
            b"tenant-b"
        );
        assert_eq!(store.get_opts_calls(), 0);
        assert_eq!(store.get_ranges_calls(), 1);

        store.reset_counters();
        assert_eq!(
            codec
                .open_plaintext_ranges_verified(
                    &scoped_a,
                    &store,
                    &path_a,
                    &target_a,
                    std::slice::from_ref(&(0..8)),
                )
                .await
                .unwrap()[0]
                .as_ref(),
            b"tenant-a"
        );
        assert_eq!(store.get_opts_calls(), 1);
        assert_eq!(store.get_ranges_calls(), 0);

        // Verify LRU capacity cap on VerifiedEnvelopeHeaderCache.
        let small_cache = VerifiedEnvelopeHeaderCache::new(3);
        let info_a = inspect_envelope(&enc_a).unwrap();
        let parsed_a = parse(&enc_a).unwrap();
        let entry = CachedVerifiedEnvelopeHeader {
            header_bytes_len: info_a.header_bytes as usize,
            header_bytes: enc_a.slice(..info_a.header_bytes as usize),
            header_sha256: [0_u8; 32],
            info: info_a,
            wrapped: parsed_a.wrapped,
        };
        for i in 0..5_u64 {
            small_cache.insert_if_epoch(
                VerifiedHeaderCacheKey {
                    tenant: "tenant-a".into(),
                    index: "idx".into(),
                    object_key: format!("key-{i}"),
                    expected_bytes: 128 + i,
                },
                entry.clone(),
                0,
            );
        }
        assert_eq!(small_cache.len(), 3);
    }

    #[tokio::test]
    async fn open_plaintext_ranges_coalesces_contiguous_chunks_into_single_segment() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([51; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();

        // 5 incompressible 64 KiB chunks so chunks 1..=4 are adjacent and outside the 4 KiB header prefix.
        let payload = pseudo_random_bytes(CHUNK_BYTES * 4 + 1024, 6161);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(info.chunks.len(), 5);

        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from("coalesce-contiguous");
        store.put(&path, encoded.into()).await.unwrap();
        store.reset_counters();

        // Multiple ranges spanning 4 adjacent chunks (chunks 1, 2, 3, 4).
        let ranges = [
            (CHUNK_BYTES as u64 + 17)..(CHUNK_BYTES as u64 + 513),
            (CHUNK_BYTES as u64 * 2 + 100)..(CHUNK_BYTES as u64 * 3 + 250),
            (CHUNK_BYTES as u64 * 4 + 32)..(CHUNK_BYTES as u64 * 4 + 768),
        ];
        let got = codec
            .open_plaintext_ranges(&ctx, &store, &path, &ranges)
            .await
            .unwrap();
        assert_eq!(got.len(), ranges.len());
        for (slice, range) in got.iter().zip(&ranges) {
            assert_eq!(
                slice.as_ref(),
                &payload[range.start as usize..range.end as usize]
            );
        }

        assert_eq!(store.get_opts_calls(), 1);
        assert_eq!(store.get_ranges_calls(), 1);
        assert_eq!(store.get_ranges_segments(), 1);
        let expected_chunk_bytes: u64 = info.chunks[1..=4]
            .iter()
            .map(|c| u64::from(c.ciphertext_bytes))
            .sum();
        assert_eq!(
            store.bytes_read(),
            HEADER_PREFIX_FAST_BYTES + expected_chunk_bytes
        );
    }

    #[tokio::test]
    async fn open_plaintext_ranges_keeps_non_contiguous_chunks_separate_without_gap_bytes() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([53; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();

        // 6 incompressible chunks: target chunk 1 and chunk 4, leaving chunks 2 and 3 as gaps.
        let payload = pseudo_random_bytes(CHUNK_BYTES * 5 + 512, 6262);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(info.chunks.len(), 6);

        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from("coalesce-non-contiguous");
        store.put(&path, encoded.into()).await.unwrap();
        store.reset_counters();

        let ranges = [
            (CHUNK_BYTES as u64 + 64)..(CHUNK_BYTES as u64 + 320),
            (CHUNK_BYTES as u64 * 4 + 16)..(CHUNK_BYTES as u64 * 4 + 256),
        ];
        let got = codec
            .open_plaintext_ranges(&ctx, &store, &path, &ranges)
            .await
            .unwrap();
        assert_eq!(got.len(), 2);
        for (slice, range) in got.iter().zip(&ranges) {
            assert_eq!(
                slice.as_ref(),
                &payload[range.start as usize..range.end as usize]
            );
        }

        assert_eq!(store.get_opts_calls(), 1);
        assert_eq!(store.get_ranges_calls(), 1);
        assert_eq!(store.get_ranges_segments(), 2);
        assert_eq!(
            store.bytes_read(),
            HEADER_PREFIX_FAST_BYTES
                + u64::from(info.chunks[1].ciphertext_bytes + info.chunks[4].ciphertext_bytes)
        );
    }

    #[tokio::test]
    async fn open_plaintext_ranges_tampered_byte_in_coalesced_span_fails_closed() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([55; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();

        let payload = pseudo_random_bytes(CHUNK_BYTES * 4 + 512, 6363);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(info.chunks.len(), 5);

        // Flip 1 ciphertext byte inside chunk 3 (within a coalesced span covering chunks 1..=4).
        let mut tampered = encoded.to_vec();
        let chunk3_mid = info.header_bytes as usize + info.chunks[3].offset as usize + 128;
        tampered[chunk3_mid] ^= 0x80;

        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from("coalesce-tampered");
        store
            .put(&path, Bytes::from(tampered).into())
            .await
            .unwrap();
        store.reset_counters();

        let ranges = [
            (CHUNK_BYTES as u64 + 8)..(CHUNK_BYTES as u64 + 128),
            (CHUNK_BYTES as u64 * 2 + 8)..(CHUNK_BYTES as u64 * 2 + 128),
            (CHUNK_BYTES as u64 * 3 + 8)..(CHUNK_BYTES as u64 * 3 + 128),
            (CHUNK_BYTES as u64 * 4 + 8)..(CHUNK_BYTES as u64 * 4 + 128),
        ];
        let err = codec
            .open_plaintext_ranges(&ctx, &store, &path, &ranges)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(ref msg) if msg == "encrypted chunk authentication"),
            "expected AES-GCM authentication error, got: {err:?}"
        );
        assert_eq!(store.get_ranges_calls(), 1);
        assert_eq!(store.get_ranges_segments(), 1);
    }

    #[tokio::test]
    async fn coalesce_missing_chunk_ranges_splits_over_two_mib_and_bounded_spans_decrypt_identically()
     {
        use ::object_store::ObjectStoreExt as _;

        // 40 contiguous 64 KiB + 16 B tag chunks (~2.5 MiB) exceeds MAX_COALESCED_CIPHER_SPAN_BYTES (2 MiB).
        let chunk_cipher_bytes = (CHUNK_BYTES + TAG_BYTES) as u64;
        let header_offset = 256_u64;
        let missing: Vec<(usize, Range<u64>)> = (0..40_usize)
            .map(|idx| {
                let start = header_offset + (idx as u64) * chunk_cipher_bytes;
                (idx, start..(start + chunk_cipher_bytes))
            })
            .collect();
        let coalesced = coalesce_missing_chunk_ranges(
            &missing,
            MAX_COALESCED_CIPHER_SPAN_BYTES,
            DEFAULT_MAX_COALESCE_GAP_BYTES,
        )
        .unwrap();
        assert_eq!(coalesced.len(), 2);
        let span0_len = coalesced[0].0.end - coalesced[0].0.start;
        let span1_len = coalesced[1].0.end - coalesced[1].0.start;
        assert!(span0_len <= MAX_COALESCED_CIPHER_SPAN_BYTES);
        assert!(span1_len <= MAX_COALESCED_CIPHER_SPAN_BYTES);
        assert_eq!(coalesced[0].0.end, coalesced[1].0.start);
        assert_eq!(coalesced[0].1.len(), 31);
        assert_eq!(coalesced[1].1.len(), 9);
        assert_eq!(
            span0_len + span1_len,
            40 * chunk_cipher_bytes,
            "zero gap or dropped bytes across split"
        );

        // Unsorted input orders cleanly and coalesces identically; overlapping/empty inputs fail closed.
        let mut reversed = missing.clone();
        reversed.reverse();
        assert_eq!(
            coalesce_missing_chunk_ranges(
                &reversed,
                MAX_COALESCED_CIPHER_SPAN_BYTES,
                DEFAULT_MAX_COALESCE_GAP_BYTES
            )
            .unwrap(),
            coalesced
        );
        assert!(
            coalesce_missing_chunk_ranges(
                &[],
                MAX_COALESCED_CIPHER_SPAN_BYTES,
                DEFAULT_MAX_COALESCE_GAP_BYTES
            )
            .unwrap()
            .is_empty()
        );
        assert!(matches!(
            coalesce_missing_chunk_ranges(
                &[(0, 100..200), (1, 150..250)],
                MAX_COALESCED_CIPHER_SPAN_BYTES,
                DEFAULT_MAX_COALESCE_GAP_BYTES
            ),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            coalesce_missing_chunk_ranges(
                &[(0, 100..100)],
                MAX_COALESCED_CIPHER_SPAN_BYTES,
                DEFAULT_MAX_COALESCE_GAP_BYTES
            ),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            coalesce_missing_chunk_ranges(&[(0, 100..200)], 0, DEFAULT_MAX_COALESCE_GAP_BYTES),
            Err(Error::Corrupt(_))
        ));

        // End-to-end decrypt across a multi-span split on a full 1 MiB (16-chunk) object.
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([57; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys);
        let ctx = range_test_context();
        let payload = pseudo_random_bytes(MAX_BATCH_BYTES, 6464);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(info.chunks.len(), MAX_CHUNKS);

        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from("coalesce-split-decrypt");
        store.put(&path, encoded.into()).await.unwrap();
        store.reset_counters();

        // Read across all 16 chunks with a 256 KiB span cap (~3 chunks per span -> 6 segments).
        let full_range = 0..(CHUNK_BYTES as u64 * 16);
        let ranges = std::slice::from_ref(&full_range);
        let span_cap = 256 * 1024;
        let expected_segments = coalesce_missing_chunk_ranges(
            &(0..info.chunks.len())
                .map(|idx| (idx, chunk_cipher_range(&info, idx).unwrap()))
                .collect::<Vec<_>>(),
            span_cap,
            DEFAULT_MAX_COALESCE_GAP_BYTES,
        )
        .unwrap()
        .len();
        assert!(expected_segments > 1);

        let split_got = codec
            .open_plaintext_ranges_inner_with_max_span(&ctx, &store, &path, ranges, None, span_cap)
            .await
            .unwrap();
        assert_eq!(split_got.len(), 1);
        assert_eq!(split_got[0].as_ref(), payload.as_slice());
        assert_eq!(store.get_ranges_calls(), 1);
        assert_eq!(store.get_ranges_segments(), expected_segments);
        let total_cipher: u64 = info
            .chunks
            .iter()
            .map(|c| u64::from(c.ciphertext_bytes))
            .sum();
        assert_eq!(store.bytes_read(), HEADER_PREFIX_FAST_BYTES + total_cipher);

        // Compare against unsplit default MAX_COALESCED_CIPHER_SPAN_BYTES (1 segment).
        store.reset_counters();
        let single_got = codec
            .open_plaintext_ranges(&ctx, &store, &path, ranges)
            .await
            .unwrap();
        assert_eq!(single_got, split_got);
        assert_eq!(store.get_ranges_calls(), 1);
        assert_eq!(store.get_ranges_segments(), 1);
    }

    #[test]
    fn coalesce_missing_chunk_ranges_gap_bridging_table() {
        let chunk = CHUNK_BYTES as u64;
        let max_span = 512 * 1024;
        let max_gap = DEFAULT_MAX_COALESCE_GAP_BYTES;
        let c0_start = 1_000_u64;
        let c0_end = c0_start + chunk;

        struct Case {
            name: &'static str,
            missing: Vec<(usize, Range<u64>)>,
            max_span_bytes: u64,
            max_gap_bytes: u64,
            expected: Result<Vec<CoalescedChunkSpan>>,
        }

        let cases = [
            Case {
                name: "gap_zero_adjacent_chunks_merge_within_max_span",
                missing: vec![(0, c0_start..c0_end), (1, c0_end..(c0_end + chunk))],
                max_span_bytes: max_span,
                max_gap_bytes: max_gap,
                expected: Ok(vec![(
                    c0_start..(c0_end + chunk),
                    vec![(0, 0..CHUNK_BYTES), (1, CHUNK_BYTES..(CHUNK_BYTES * 2))],
                )]),
            },
            Case {
                name: "one_chunk_gap_bridges_without_recording_gap_slice",
                missing: vec![
                    (0, c0_start..c0_end),
                    (2, (c0_end + chunk)..(c0_end + 2 * chunk)),
                ],
                max_span_bytes: max_span,
                max_gap_bytes: max_gap,
                expected: Ok(vec![(
                    c0_start..(c0_end + 2 * chunk),
                    vec![
                        (0, 0..CHUNK_BYTES),
                        (2, (CHUNK_BYTES * 2)..(CHUNK_BYTES * 3)),
                    ],
                )]),
            },
            Case {
                name: "two_chunk_gap_at_limit_bridges_without_recording_gap_slices",
                missing: vec![
                    (0, c0_start..c0_end),
                    (3, (c0_end + 2 * chunk)..(c0_end + 3 * chunk)),
                ],
                max_span_bytes: max_span,
                max_gap_bytes: max_gap,
                expected: Ok(vec![(
                    c0_start..(c0_end + 3 * chunk),
                    vec![
                        (0, 0..CHUNK_BYTES),
                        (3, (CHUNK_BYTES * 3)..(CHUNK_BYTES * 4)),
                    ],
                )]),
            },
            Case {
                name: "gap_exceeding_max_gap_splits_into_separate_spans",
                missing: vec![
                    (0, c0_start..c0_end),
                    (3, (c0_end + max_gap + 1)..(c0_end + max_gap + 1 + chunk)),
                ],
                max_span_bytes: max_span,
                max_gap_bytes: max_gap,
                expected: Ok(vec![
                    (c0_start..c0_end, vec![(0, 0..CHUNK_BYTES)]),
                    (
                        (c0_end + max_gap + 1)..(c0_end + max_gap + 1 + chunk),
                        vec![(3, 0..CHUNK_BYTES)],
                    ),
                ]),
            },
            Case {
                name: "combined_len_exceeding_max_span_splits_when_gap_fits",
                missing: vec![
                    (0, c0_start..c0_end),
                    (2, (c0_end + chunk)..(c0_end + 2 * chunk)),
                ],
                max_span_bytes: 3 * chunk - 1,
                max_gap_bytes: max_gap,
                expected: Ok(vec![
                    (c0_start..c0_end, vec![(0, 0..CHUNK_BYTES)]),
                    (
                        (c0_end + chunk)..(c0_end + 2 * chunk),
                        vec![(2, 0..CHUNK_BYTES)],
                    ),
                ]),
            },
            Case {
                name: "overlapping_ranges_return_corrupt_error",
                missing: vec![(0, 100..200), (1, 199..300)],
                max_span_bytes: max_span,
                max_gap_bytes: max_gap,
                expected: Err(corrupt("overlapping missing chunk byte ranges")),
            },
            Case {
                name: "same_start_overlapping_ranges_return_corrupt_error",
                missing: vec![(0, 100..200), (1, 100..150)],
                max_span_bytes: max_span,
                max_gap_bytes: max_gap,
                expected: Err(corrupt("overlapping missing chunk byte ranges")),
            },
        ];

        for case in cases {
            let got = coalesce_missing_chunk_ranges(
                &case.missing,
                case.max_span_bytes,
                case.max_gap_bytes,
            );
            match (&got, &case.expected) {
                (Ok(actual), Ok(expected)) => {
                    assert_eq!(actual, expected, "case '{}' mismatch", case.name);
                }
                (Err(Error::Corrupt(_)), Err(Error::Corrupt(_))) => {}
                _ => panic!(
                    "case '{}' unexpected result: got={got:?}, expected={:?}",
                    case.name, case.expected
                ),
            }
        }
    }

    #[tokio::test]
    async fn decrypt_ranges_bridges_one_chunk_gap_and_ignores_corrupt_gap_chunk() {
        use ::object_store::ObjectStoreExt as _;
        use s3v_objstore::ObjectCipher as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([59; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys).with_dek_cache(8, Duration::from_secs(60));
        let scoped = scoped_context("tenant", "index", "33333333-3333-4333-8333-333333333333");
        let ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        // 5 incompressible 64 KiB chunks: target chunks 1 and 3, leaving chunk 2 as a 1-chunk gap.
        let payload = pseudo_random_bytes(CHUNK_BYTES * 4 + 512, 7171);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(info.chunks.len(), 5);
        let total_bytes = encoded.len() as u64;

        let ranges = [
            (CHUNK_BYTES as u64 + 32)..(CHUNK_BYTES as u64 + 544),
            (CHUNK_BYTES as u64 * 3 + 64)..(CHUNK_BYTES as u64 * 3 + 768),
        ];

        // (a) Intact store: 1 range span issued instead of 2, exact plaintext slices returned.
        let intact_store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        intact_store
            .put(&path, encoded.clone().into())
            .await
            .unwrap();
        intact_store.reset_counters();

        let got = codec
            .decrypt_ranges(&scoped, &intact_store, &path, total_bytes, None, &ranges)
            .await
            .unwrap()
            .expect("EnvelopeCodec::decrypt_ranges must return decrypted slices");
        assert_eq!(got.len(), 2);
        for (slice, range) in got.iter().zip(&ranges) {
            assert_eq!(
                slice.as_ref(),
                &payload[range.start as usize..range.end as usize]
            );
        }
        assert_eq!(intact_store.get_ranges_calls(), 1);
        assert_eq!(intact_store.get_ranges_segments(), 1);
        assert_eq!(
            intact_store.bytes_read(),
            total_bytes.min(HEADER_PLUS_CHUNK0_PREFETCH_BYTES)
                + u64::from(
                    info.chunks[1].ciphertext_bytes
                        + info.chunks[2].ciphertext_bytes
                        + info.chunks[3].ciphertext_bytes
                )
        );

        // (b) Corrupt every byte of unrequested gap chunk 2 on the store:
        //     gap bytes are bridged in transit but never extracted/decrypted/authenticated.
        let mut corrupt_gap_bytes = encoded.to_vec();
        let gap_range = chunk_cipher_range(&info, 2).unwrap();
        for b in &mut corrupt_gap_bytes[gap_range.start as usize..gap_range.end as usize] {
            *b ^= 0xff;
        }
        let corrupt_gap_store = CountingObjectStore::new();
        corrupt_gap_store
            .put(&path, Bytes::from(corrupt_gap_bytes).into())
            .await
            .unwrap();

        // Test both cold-cache (prefetched header+chunk0) and warm-cache paths.
        codec.evict_tenant("tenant");
        corrupt_gap_store.reset_counters();
        let got_cold = codec
            .decrypt_ranges(
                &scoped,
                &corrupt_gap_store,
                &path,
                total_bytes,
                None,
                &ranges,
            )
            .await
            .unwrap()
            .expect("EnvelopeCodec::decrypt_ranges must ignore unrequested gap corruption");
        assert_eq!(got_cold, got);
        assert_eq!(corrupt_gap_store.get_opts_calls(), 1);
        assert_eq!(corrupt_gap_store.get_ranges_calls(), 1);
        assert_eq!(corrupt_gap_store.get_ranges_segments(), 1);

        corrupt_gap_store.reset_counters();
        let got_warm = codec
            .decrypt_ranges(
                &scoped,
                &corrupt_gap_store,
                &path,
                total_bytes,
                None,
                &ranges,
            )
            .await
            .unwrap()
            .expect("warm EnvelopeCodec::decrypt_ranges must ignore unrequested gap corruption");
        assert_eq!(got_warm, got);
        assert_eq!(corrupt_gap_store.get_opts_calls(), 0);
        assert_eq!(corrupt_gap_store.get_ranges_calls(), 1);
        assert_eq!(corrupt_gap_store.get_ranges_segments(), 1);
    }

    #[test]
    fn plan_physical_read_selects_expected_strategy_across_scenarios() {
        let chunk_bytes = (CHUNK_BYTES + TAG_BYTES) as u64;
        let base = PhysicalReadInputs {
            missing_chunk_count: 10,
            missing_chunk_bytes: 10 * chunk_bytes,
            coalesced_span_count: 2,
            coalesced_span_bytes: 10 * chunk_bytes,
            remaining_tail_bytes: 11 * chunk_bytes,
            total_object_bytes: 12 * chunk_bytes,
            expected_waves: 1,
            rtt_ms: DEFAULT_PHYSICAL_READ_RTT_MS,
            bandwidth_mib_per_s: DEFAULT_PHYSICAL_READ_BANDWIDTH_MIB_PER_S,
            decrypt_mib_per_s: DEFAULT_PHYSICAL_READ_DECRYPT_MIB_PER_S,
            max_coalesced_span_bytes: MAX_COALESCED_CIPHER_SPAN_BYTES,
            max_full_object_read_bytes: DEFAULT_MAX_FULL_OBJECT_READ_BYTES,
        };

        let cases = [
            (
                "empty_missing_chunks_uses_ranges",
                PhysicalReadInputs {
                    missing_chunk_count: 0,
                    missing_chunk_bytes: 0,
                    coalesced_span_count: 0,
                    coalesced_span_bytes: 0,
                    remaining_tail_bytes: 0,
                    ..base
                },
                PhysicalReadStrategy::Ranges,
            ),
            (
                "tight_span_memory_forces_ranges",
                PhysicalReadInputs {
                    max_coalesced_span_bytes: chunk_bytes,
                    ..base
                },
                PhysicalReadStrategy::Ranges,
            ),
            (
                "sparse_narrow_ranges_stay_ranges",
                PhysicalReadInputs {
                    missing_chunk_count: 2,
                    missing_chunk_bytes: 2 * chunk_bytes,
                    coalesced_span_count: 2,
                    coalesced_span_bytes: 2 * chunk_bytes,
                    remaining_tail_bytes: 8 * chunk_bytes,
                    ..base
                },
                PhysicalReadStrategy::Ranges,
            ),
            (
                "medium_gap_runs_use_merged_spans",
                PhysicalReadInputs {
                    missing_chunk_count: 4,
                    missing_chunk_bytes: 4 * chunk_bytes,
                    coalesced_span_count: 2,
                    coalesced_span_bytes: 4 * chunk_bytes,
                    remaining_tail_bytes: 8 * chunk_bytes,
                    ..base
                },
                PhysicalReadStrategy::MergedSpans,
            ),
            (
                "single_contiguous_span_avoids_blind_full_object",
                PhysicalReadInputs {
                    missing_chunk_count: 4,
                    missing_chunk_bytes: 4 * chunk_bytes,
                    coalesced_span_count: 1,
                    coalesced_span_bytes: 4 * chunk_bytes,
                    remaining_tail_bytes: 5 * chunk_bytes,
                    expected_waves: 1,
                    ..base
                },
                PhysicalReadStrategy::MergedSpans,
            ),
            (
                "dense_multi_span_promotes_to_full_object",
                base,
                PhysicalReadStrategy::FullObject,
            ),
            (
                "batched_rounds_with_dense_tail_promotes_to_full_object",
                PhysicalReadInputs {
                    coalesced_span_count: 1,
                    expected_waves: 2,
                    remaining_tail_bytes: 10 * chunk_bytes,
                    ..base
                },
                PhysicalReadStrategy::FullObject,
            ),
            (
                "object_over_full_read_cap_falls_back_to_merged_spans",
                PhysicalReadInputs {
                    max_full_object_read_bytes: 11 * chunk_bytes,
                    ..base
                },
                PhysicalReadStrategy::MergedSpans,
            ),
            (
                "tail_over_span_budget_falls_back_to_merged_spans",
                PhysicalReadInputs {
                    max_coalesced_span_bytes: 10 * chunk_bytes,
                    ..base
                },
                PhysicalReadStrategy::MergedSpans,
            ),
            (
                "zero_rtt_avoids_full_object_promotion",
                PhysicalReadInputs { rtt_ms: 0, ..base },
                PhysicalReadStrategy::MergedSpans,
            ),
            (
                "slow_bandwidth_avoids_full_object_promotion",
                PhysicalReadInputs {
                    bandwidth_mib_per_s: 5,
                    ..base
                },
                PhysicalReadStrategy::MergedSpans,
            ),
            (
                "zero_decrypt_rate_avoids_full_object_promotion",
                PhysicalReadInputs {
                    decrypt_mib_per_s: 0,
                    ..base
                },
                PhysicalReadStrategy::MergedSpans,
            ),
        ];

        for (name, inputs, expected) in cases {
            assert_eq!(
                plan_physical_read(inputs),
                expected,
                "unexpected strategy for case '{name}'"
            );
        }
    }

    #[tokio::test]
    async fn open_plaintext_ranges_compares_all_physical_read_strategies_on_same_object() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([61; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys).with_dek_cache(8, Duration::from_secs(60));
        let scoped = scoped_context("tenant", "index", "44444444-4444-4444-8444-444444444444");
        let ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        // 12 incompressible 64 KiB chunks (~768 KiB) so every chunk boundary is deterministic.
        let payload = pseudo_random_bytes(CHUNK_BYTES * 11 + 2048, 8080);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(info.chunks.len(), 12);
        let total_object_bytes = expected_encoded_object_bytes(&info).unwrap();
        let header_sha256: [u8; 32] = Sha256::digest(&encoded[..info.header_bytes as usize]).into();
        let target = VerifiedRangeTarget {
            expected_bytes: total_object_bytes,
            expected_header_sha256: Some(header_sha256),
        };

        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();

        let chunk_slice = |idx: usize| -> Range<u64> {
            let start = (idx * CHUNK_BYTES + 32) as u64;
            start..(start + 256)
        };
        let chunk_cipher_sum = |indices: &[usize]| -> u64 {
            indices
                .iter()
                .map(|&idx| u64::from(info.chunks[idx].ciphertext_bytes))
                .sum()
        };

        // 1. Sparse workload (chunks 1 and 8): Adaptive selects Ranges.
        let sparse_ranges = [chunk_slice(1), chunk_slice(8)];
        let sparse_chunk1_start = chunk_cipher_range(&info, 1).unwrap().start;
        let sparse_full_tail = total_object_bytes - sparse_chunk1_start;
        let sparse_exact_chunks = chunk_cipher_sum(&[1, 8]);
        for (policy, expected_segments, expected_chunk_bytes) in [
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::Ranges),
                2,
                sparse_exact_chunks,
            ),
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::MergedSpans),
                2,
                sparse_exact_chunks,
            ),
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::FullObject),
                1,
                sparse_full_tail,
            ),
            (PhysicalReadPolicy::Adaptive, 2, sparse_exact_chunks),
        ] {
            store.reset_counters();
            let got = codec
                .open_plaintext_ranges_with_policy(&ctx, &store, &path, &sparse_ranges, policy)
                .await
                .unwrap();
            assert_eq!(got.len(), sparse_ranges.len());
            for (slice, r) in got.iter().zip(&sparse_ranges) {
                assert_eq!(slice.as_ref(), &payload[r.start as usize..r.end as usize]);
            }
            assert_eq!(store.get_opts_calls(), 1);
            assert_eq!(store.get_ranges_calls(), 1);
            assert_eq!(store.get_ranges_segments(), expected_segments);
            assert_eq!(
                store.bytes_read(),
                HEADER_PREFIX_FAST_BYTES + expected_chunk_bytes
            );
        }

        // 2. Medium-gap workload (chunks 1..=2 and chunks 6..=7): Adaptive selects MergedSpans.
        let medium_ranges = [
            chunk_slice(1),
            chunk_slice(2),
            chunk_slice(6),
            chunk_slice(7),
        ];
        let medium_exact_chunks = chunk_cipher_sum(&[1, 2, 6, 7]);
        for (policy, expected_segments, expected_chunk_bytes) in [
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::Ranges),
                4,
                medium_exact_chunks,
            ),
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::MergedSpans),
                2,
                medium_exact_chunks,
            ),
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::FullObject),
                1,
                sparse_full_tail,
            ),
            (PhysicalReadPolicy::Adaptive, 2, medium_exact_chunks),
        ] {
            store.reset_counters();
            let got = codec
                .open_plaintext_ranges_with_policy(&ctx, &store, &path, &medium_ranges, policy)
                .await
                .unwrap();
            assert_eq!(got.len(), medium_ranges.len());
            for (slice, r) in got.iter().zip(&medium_ranges) {
                assert_eq!(slice.as_ref(), &payload[r.start as usize..r.end as usize]);
            }
            assert_eq!(store.get_ranges_calls(), 1);
            assert_eq!(store.get_ranges_segments(), expected_segments);
            assert_eq!(
                store.bytes_read(),
                HEADER_PREFIX_FAST_BYTES + expected_chunk_bytes
            );
        }

        // 3. Dense multi-span workload (chunks 1..=4 and 7..=11, leaving chunks 5..=6 as a >128 KiB gap):
        //    MergedSpans keeps 2 segments, while Adaptive promotes to FullObject.
        let dense_ranges: Vec<Range<u64>> = [1, 2, 3, 4, 7, 8, 9, 10, 11]
            .into_iter()
            .map(chunk_slice)
            .collect();
        let dense_exact_chunks = chunk_cipher_sum(&[1, 2, 3, 4, 7, 8, 9, 10, 11]);
        for (policy, expected_segments, expected_chunk_bytes) in [
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::Ranges),
                9,
                dense_exact_chunks,
            ),
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::MergedSpans),
                2,
                dense_exact_chunks,
            ),
            (
                PhysicalReadPolicy::Force(PhysicalReadStrategy::FullObject),
                1,
                sparse_full_tail,
            ),
            (PhysicalReadPolicy::Adaptive, 1, sparse_full_tail),
        ] {
            store.reset_counters();
            let got = codec
                .open_plaintext_ranges_with_policy(&ctx, &store, &path, &dense_ranges, policy)
                .await
                .unwrap();
            assert_eq!(got.len(), dense_ranges.len());
            for (slice, r) in got.iter().zip(&dense_ranges) {
                assert_eq!(slice.as_ref(), &payload[r.start as usize..r.end as usize]);
            }
            assert_eq!(store.get_ranges_calls(), 1);
            assert_eq!(store.get_ranges_segments(), expected_segments);
            assert_eq!(
                store.bytes_read(),
                HEADER_PREFIX_FAST_BYTES + expected_chunk_bytes
            );
        }

        // 4. Verified range reads preserve prefetched chunk 0 on cold cache and skip header GETs on warm cache.
        let verified_dense: Vec<Range<usize>> = std::iter::once(0..128)
            .chain(
                [1, 2, 3, 4, 7, 8, 9, 10, 11]
                    .into_iter()
                    .map(|idx| (idx * CHUNK_BYTES + 16)..(idx * CHUNK_BYTES + 144)),
            )
            .collect();
        for (cold_cache, policy, expected_get_opts, expected_segments, expected_bytes) in [
            (
                true,
                PhysicalReadPolicy::Force(PhysicalReadStrategy::FullObject),
                1,
                1,
                HEADER_PLUS_CHUNK0_PREFETCH_BYTES + sparse_full_tail,
            ),
            (
                false,
                PhysicalReadPolicy::Adaptive,
                0,
                1,
                u64::from(info.chunks[0].ciphertext_bytes)
                    + chunk_cipher_range(&info, 11).unwrap().end
                    - chunk_cipher_range(&info, 0).unwrap().start
                    - u64::from(info.chunks[0].ciphertext_bytes),
            ),
            (
                false,
                PhysicalReadPolicy::Force(PhysicalReadStrategy::Ranges),
                0,
                10,
                u64::from(info.chunks[0].ciphertext_bytes) + dense_exact_chunks,
            ),
        ] {
            if cold_cache {
                codec.evict_tenant("tenant");
            }
            store.reset_counters();
            let got = codec
                .open_plaintext_ranges_verified_with_policy(
                    &scoped,
                    &store,
                    &path,
                    &target,
                    &verified_dense,
                    policy,
                )
                .await
                .unwrap();
            assert_eq!(got.len(), verified_dense.len());
            for (slice, r) in got.iter().zip(&verified_dense) {
                assert_eq!(slice.as_ref(), &payload[r.clone()]);
            }
            assert_eq!(store.get_opts_calls(), expected_get_opts);
            assert_eq!(store.get_ranges_calls(), 1);
            assert_eq!(store.get_ranges_segments(), expected_segments);
            assert_eq!(store.bytes_read(), expected_bytes);
        }
    }

    #[derive(Clone, Copy)]
    enum AdversarialRangeMode {
        TruncatedRange,
        WrongRangeCount,
    }

    #[derive(Debug)]
    struct AdversarialRangeStore {
        inner: ::object_store::memory::InMemory,
        mode: std::sync::atomic::AtomicU8,
    }

    impl AdversarialRangeStore {
        fn new(mode: AdversarialRangeMode) -> Self {
            let raw = match mode {
                AdversarialRangeMode::TruncatedRange => 1,
                AdversarialRangeMode::WrongRangeCount => 2,
            };
            Self {
                inner: ::object_store::memory::InMemory::new(),
                mode: std::sync::atomic::AtomicU8::new(raw),
            }
        }
    }

    impl std::fmt::Display for AdversarialRangeStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("AdversarialRangeStore")
        }
    }

    #[async_trait]
    impl ::object_store::ObjectStore for AdversarialRangeStore {
        async fn put_opts(
            &self,
            location: &::object_store::path::Path,
            payload: ::object_store::PutPayload,
            opts: ::object_store::PutOptions,
        ) -> ::object_store::Result<::object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &::object_store::path::Path,
            opts: ::object_store::PutMultipartOptions,
        ) -> ::object_store::Result<Box<dyn ::object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &::object_store::path::Path,
            options: ::object_store::GetOptions,
        ) -> ::object_store::Result<::object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &::object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> ::object_store::Result<Vec<Bytes>> {
            let mut slices = self.inner.get_ranges(location, ranges).await?;
            match self.mode.load(std::sync::atomic::Ordering::SeqCst) {
                1 => {
                    if let Some(first) = slices.first_mut()
                        && !first.is_empty()
                    {
                        *first = first.slice(..first.len() - 1);
                    }
                }
                2 => {
                    slices.pop();
                }
                _ => {}
            }
            Ok(slices)
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, ::object_store::Result<::object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&::object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, ::object_store::Result<::object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&::object_store::path::Path>,
        ) -> ::object_store::Result<::object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &::object_store::path::Path,
            to: &::object_store::path::Path,
            opts: ::object_store::CopyOptions,
        ) -> ::object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    #[tokio::test]
    async fn open_plaintext_ranges_all_strategies_fail_closed_on_corruption_and_truncation() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([67; 32])).unwrap(),
        );
        let scoped = scoped_context("tenant", "index", "55555555-5555-4555-8555-555555555555");
        let ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        let payload = pseudo_random_bytes(CHUNK_BYTES * 5 + 512, 9090);
        let codec = EnvelopeCodec::new(keys);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        let total_bytes = expected_encoded_object_bytes(&info).unwrap();
        let header_sha256: [u8; 32] = Sha256::digest(&encoded[..info.header_bytes as usize]).into();
        let mut wrong_sha = header_sha256;
        wrong_sha[0] ^= 0xff;

        let ranges = [
            (CHUNK_BYTES + 16)..(CHUNK_BYTES + 144),
            (CHUNK_BYTES * 2 + 16)..(CHUNK_BYTES * 2 + 144),
            (CHUNK_BYTES * 4 + 16)..(CHUNK_BYTES * 4 + 144),
        ];
        let u64_ranges: Vec<Range<u64>> = ranges
            .iter()
            .map(|r| (r.start as u64)..(r.end as u64))
            .collect();

        // 1. Corrupt byte inside requested chunk 4 fails authentication under all 3 strategies.
        let mut tampered = encoded.to_vec();
        let chunk4_mid = info.header_bytes as usize + info.chunks[4].offset as usize + 64;
        tampered[chunk4_mid] ^= 0x40;
        let corrupt_store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        corrupt_store
            .put(&path, Bytes::from(tampered).into())
            .await
            .unwrap();

        // 2. Wrong header SHA-256 fails closed before chunk fetches under all 3 strategies.
        let valid_store = CountingObjectStore::new();
        valid_store
            .put(&path, encoded.clone().into())
            .await
            .unwrap();
        let bad_sha_target = VerifiedRangeTarget {
            expected_bytes: total_bytes,
            expected_header_sha256: Some(wrong_sha),
        };

        // 3. Adversarial object store truncation / wrong range count fail closed under all 3 strategies.
        let truncated_store = AdversarialRangeStore::new(AdversarialRangeMode::TruncatedRange);
        truncated_store
            .put(&path, encoded.clone().into())
            .await
            .unwrap();
        let wrong_count_store = AdversarialRangeStore::new(AdversarialRangeMode::WrongRangeCount);
        wrong_count_store.put(&path, encoded.into()).await.unwrap();

        for strategy in [
            PhysicalReadStrategy::Ranges,
            PhysicalReadStrategy::MergedSpans,
            PhysicalReadStrategy::FullObject,
        ] {
            let policy = PhysicalReadPolicy::Force(strategy);

            let corrupt_err = codec
                .open_plaintext_ranges_with_policy(&ctx, &corrupt_store, &path, &u64_ranges, policy)
                .await
                .unwrap_err();
            assert!(
                matches!(corrupt_err, Error::Corrupt(ref msg) if msg == "encrypted chunk authentication"),
                "strategy {strategy:?} failed with unexpected error: {corrupt_err:?}"
            );

            valid_store.reset_counters();
            let sha_err = codec
                .open_plaintext_ranges_verified_with_policy(
                    &scoped,
                    &valid_store,
                    &path,
                    &bad_sha_target,
                    &ranges,
                    policy,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(sha_err, Error::Corrupt(ref msg) if msg == "encrypted envelope header sha256 mismatch"),
                "strategy {strategy:?} sha mismatch unexpected: {sha_err:?}"
            );
            assert_eq!(valid_store.get_ranges_calls(), 0);

            let trunc_err = codec
                .open_plaintext_ranges_with_policy(
                    &ctx,
                    &truncated_store,
                    &path,
                    &u64_ranges,
                    policy,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(trunc_err, Error::Corrupt(ref msg) if msg == "object store range length mismatch"),
                "strategy {strategy:?} truncated span unexpected: {trunc_err:?}"
            );

            let count_err = codec
                .open_plaintext_ranges_with_policy(
                    &ctx,
                    &wrong_count_store,
                    &path,
                    &u64_ranges,
                    policy,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(count_err, Error::Corrupt(ref msg) if msg == "object store range count mismatch"),
                "strategy {strategy:?} range count unexpected: {count_err:?}"
            );
        }
    }

    #[tokio::test]
    async fn hybrid_mlkem1024_round_trip_ranges_and_recipe() {
        use ::object_store::ObjectStoreExt as _;

        let scoped = scoped_context("tenant", "index", "77777777-7777-4777-8777-777777777777");
        let ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };
        let keys = Arc::new(
            HybridMlKemKeyManager::generate(
                "tenant".into(),
                "hybrid-v1".into(),
                SecretKey::new([0x42; 32]),
            )
            .unwrap(),
        );
        let pub_bytes = keys
            .encapsulation_key_bytes("hybrid-v1")
            .await
            .unwrap()
            .expect("hybrid encapsulation key present");
        assert_eq!(pub_bytes.len(), ML_KEM_1024_PUBLIC_KEY_LEN);
        assert!(
            keys.encapsulation_key_bytes("missing-key")
                .await
                .unwrap()
                .is_none()
        );

        let codec = EnvelopeCodec::new(keys);
        let mut payload = Vec::new();
        payload.extend_from_slice(&compressible_bytes(CHUNK_BYTES));
        payload.extend_from_slice(&pseudo_random_bytes(CHUNK_BYTES + 777, 1337));

        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(
            info.algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(info.key_id, "hybrid-v1");
        assert_eq!(
            u16::from_le_bytes(encoded[8..10].try_into().unwrap()),
            ENVELOPE_ALG_HYBRID_MLKEM1024_AES256_GCM_V1
        );
        let parsed_prefix = parse_envelope_header_prefix(&encoded[..info.header_bytes as usize])
            .expect("header prefix parses");
        assert_eq!(
            parsed_prefix.algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        let parsed = parse(&encoded).unwrap();
        assert_eq!(parsed.wrapped.bytes.len(), HYBRID_MLKEM1024_WRAPPED_KEY_LEN);
        assert_eq!(parsed.wrapped.bytes[0], HYBRID_MLKEM1024_WRAP_VERSION);

        let decrypted = codec.decrypt(&ctx, &encoded).await.unwrap();
        assert_eq!(decrypted.as_ref(), payload.as_slice());

        let store = CountingObjectStore::new();
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.clone().into()).await.unwrap();
        let target = VerifiedRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_header_sha256: Some(
                Sha256::digest(&encoded[..info.header_bytes as usize]).into(),
            ),
        };
        let ranges = [
            (CHUNK_BYTES - 128)..(CHUNK_BYTES * 2 + 256),
            (CHUNK_BYTES * 2 + 500)..(CHUNK_BYTES * 2 + 777),
        ];
        let sliced = codec
            .open_plaintext_ranges_verified(&scoped, &store, &path, &target, &ranges)
            .await
            .unwrap();
        assert_eq!(sliced.len(), ranges.len());
        for (slice, range) in sliced.iter().zip(ranges.iter()) {
            assert_eq!(slice.as_ref(), &payload[range.clone()]);
        }

        let recipe = codec.recipe(&ctx, &payload, &encoded).await.unwrap();
        let reconstructed = codec.reconstruct(&ctx, &payload, &recipe).await.unwrap();
        assert_eq!(reconstructed.as_ref(), encoded.as_ref());

        // Verify `from_keypair_bytes` restores working wrap/unwrap and rejects invalid secret keys.
        let dk = DecapsulationKey::generate(&ML_KEM_1024).unwrap();
        let expected_ek = dk
            .encapsulation_key()
            .unwrap()
            .key_bytes()
            .unwrap()
            .as_ref()
            .to_vec();
        let dk_bytes = dk.key_bytes().unwrap();
        let restored = Arc::new(
            HybridMlKemKeyManager::from_keypair_bytes(
                "tenant".into(),
                "restored-v1".into(),
                SecretKey::new([0x55; 32]),
                dk_bytes.as_ref(),
            )
            .unwrap(),
        );
        assert_eq!(
            restored
                .encapsulation_key_bytes("restored-v1")
                .await
                .unwrap()
                .as_deref(),
            Some(expected_ek.as_slice())
        );
        let restored_codec = EnvelopeCodec::new(restored);
        let restored_sealed = restored_codec
            .encrypt(&ctx, b"restored-keypair")
            .await
            .unwrap();
        assert_eq!(
            restored_codec
                .decrypt(&ctx, &restored_sealed)
                .await
                .unwrap()
                .as_ref(),
            b"restored-keypair"
        );
        assert!(matches!(
            HybridMlKemKeyManager::from_keypair_bytes(
                "tenant".into(),
                "bad-len".into(),
                SecretKey::new([0x55; 32]),
                &[0u8; 64],
            ),
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            HybridMlKemKeyManager::from_keypair_bytes(
                "tenant".into(),
                "bad-zeros".into(),
                SecretKey::new([0x55; 32]),
                &vec![0u8; dk_bytes.as_ref().len()],
            ),
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    async fn hybrid_mlkem1024_rolling_upgrade_from_alg_v1_and_rotation() {
        let ctx = range_test_context();
        let legacy_kek = SecretKey::new([0x19; 32]);
        let legacy_keys = Arc::new(
            LocalKeyManager::new(
                "tenant".into(),
                "legacy-v1".into(),
                SecretKey::new(*legacy_kek.as_bytes()),
            )
            .unwrap(),
        );
        let legacy_codec = EnvelopeCodec::new(legacy_keys);
        let legacy_payload = b"legacy-aes256-gcm-v1-payload";
        let v1_encoded = legacy_codec.encrypt(&ctx, legacy_payload).await.unwrap();
        assert_eq!(
            inspect_envelope(&v1_encoded).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );

        let hybrid = Arc::new(
            HybridMlKemKeyManager::generate(
                "tenant".into(),
                "hybrid-v2".into(),
                SecretKey::new([0x2A; 32]),
            )
            .unwrap(),
        );
        assert_eq!(hybrid.unwrap_epoch(), 0);
        hybrid
            .register_legacy_aes256_gcm_key("legacy-v1".into(), legacy_kek)
            .await
            .unwrap();
        assert_eq!(hybrid.unwrap_epoch(), 1);
        assert!(
            hybrid
                .encapsulation_key_bytes("legacy-v1")
                .await
                .unwrap()
                .is_none()
        );

        let codec = EnvelopeCodec::new(Arc::clone(&hybrid) as Arc<dyn KeyManager>)
            .with_dek_cache(64, Duration::from_secs(60));
        let v2_payload = b"hybrid-mlkem1024-v2-payload";
        let v2_encoded = codec.encrypt(&ctx, v2_payload).await.unwrap();
        let v2_info = inspect_envelope(&v2_encoded).unwrap();
        assert_eq!(
            v2_info.algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(v2_info.key_id, "hybrid-v2");

        // Both legacy alg_id=1 and hybrid alg_id=2 objects decrypt seamlessly (twice to hit DEK cache).
        for _ in 0..2 {
            assert_eq!(
                codec.decrypt(&ctx, &v1_encoded).await.unwrap().as_ref(),
                legacy_payload
            );
            assert_eq!(
                codec.decrypt(&ctx, &v2_encoded).await.unwrap().as_ref(),
                v2_payload
            );
        }
        // Recipe/reconstruct preserves alg_id=1 on legacy objects as well.
        let v1_recipe = codec
            .recipe(&ctx, legacy_payload, &v1_encoded)
            .await
            .unwrap();
        assert_eq!(
            codec
                .reconstruct(&ctx, legacy_payload, &v1_recipe)
                .await
                .unwrap()
                .as_ref(),
            v1_encoded.as_ref()
        );

        // Duplicate key_id is rejected before mutating state or epoch.
        assert!(matches!(
            hybrid
                .rotate_hybrid("hybrid-v2".into(), SecretKey::new([0x2B; 32]))
                .await,
            Err(Error::AlreadyExists)
        ));
        assert_eq!(hybrid.unwrap_epoch(), 1);

        // Rotate to hybrid-v3; epoch increments and all versions remain decryptable.
        hybrid
            .rotate_hybrid("hybrid-v3".into(), SecretKey::new([0x3C; 32]))
            .await
            .unwrap();
        assert_eq!(hybrid.unwrap_epoch(), 2);

        let v3_payload = b"hybrid-mlkem1024-v3-payload";
        let v3_encoded = codec.encrypt(&ctx, v3_payload).await.unwrap();
        let v3_info = inspect_envelope(&v3_encoded).unwrap();
        assert_eq!(
            v3_info.algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(v3_info.key_id, "hybrid-v3");

        assert_eq!(
            codec.decrypt(&ctx, &v1_encoded).await.unwrap().as_ref(),
            legacy_payload
        );
        assert_eq!(
            codec.decrypt(&ctx, &v2_encoded).await.unwrap().as_ref(),
            v2_payload
        );
        assert_eq!(
            codec.decrypt(&ctx, &v3_encoded).await.unwrap().as_ref(),
            v3_payload
        );

        // Version table is bounded to 32 entries.
        for i in 3..32 {
            hybrid
                .rotate_hybrid(
                    format!("hybrid-cap-{i}"),
                    SecretKey::new([0x40 + i as u8; 32]),
                )
                .await
                .unwrap();
        }
        assert!(matches!(
            hybrid
                .rotate_hybrid("hybrid-overflow".into(), SecretKey::new([0x7F; 32]))
                .await,
            Err(Error::Capacity(_))
        ));
    }

    #[tokio::test]
    async fn hybrid_mlkem1024_rejects_downgrade_tamper_truncation_and_context_swap() {
        let ctx = range_test_context();
        let legacy_kek = SecretKey::new([0x11; 32]);
        let local_keys = Arc::new(
            LocalKeyManager::new(
                "tenant".into(),
                "legacy-v1".into(),
                SecretKey::new(*legacy_kek.as_bytes()),
            )
            .unwrap(),
        );
        let local_codec = EnvelopeCodec::new(local_keys);
        let v1_encoded = local_codec.encrypt(&ctx, b"legacy-secret").await.unwrap();
        let v1_wrapped = parse(&v1_encoded).unwrap().wrapped;

        let hybrid = Arc::new(
            HybridMlKemKeyManager::generate(
                "tenant".into(),
                "hybrid-v2".into(),
                SecretKey::new([0x22; 32]),
            )
            .unwrap(),
        );
        hybrid
            .register_legacy_aes256_gcm_key("legacy-v1".into(), legacy_kek)
            .await
            .unwrap();
        let hybrid_codec = EnvelopeCodec::new(Arc::clone(&hybrid) as Arc<dyn KeyManager>);
        let v2_encoded = hybrid_codec.encrypt(&ctx, b"hybrid-secret").await.unwrap();
        let v2_wrapped = parse(&v2_encoded).unwrap().wrapped;

        // DEK cache digests must domain-separate by algorithm.
        assert_ne!(
            DekCache::key_digest(&ctx, EnvelopeAlgorithm::Aes256GcmV1, &v2_wrapped),
            DekCache::key_digest(
                &ctx,
                EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                &v2_wrapped
            )
        );

        // 1. Header alg_id tampering in full envelopes.
        let mut downgrade_hdr = v2_encoded.to_vec();
        downgrade_hdr[8..10].copy_from_slice(&ENVELOPE_ALG_AES256_GCM_V1.to_le_bytes());
        assert!(matches!(
            hybrid_codec.decrypt(&ctx, &downgrade_hdr).await,
            Err(Error::Corrupt(_))
        ));

        let mut upgrade_hdr = v1_encoded.to_vec();
        upgrade_hdr[8..10]
            .copy_from_slice(&ENVELOPE_ALG_HYBRID_MLKEM1024_AES256_GCM_V1.to_le_bytes());
        assert!(matches!(
            hybrid_codec.decrypt(&ctx, &upgrade_hdr).await,
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            local_codec.decrypt(&ctx, &upgrade_hdr).await,
            Err(Error::Corrupt(_))
        ));

        // 2. Direct KeyManager algorithm/key-type mismatches.
        assert!(matches!(
            hybrid
                .unwrap_data_key_for_algorithm(&ctx, EnvelopeAlgorithm::Aes256GcmV1, &v2_wrapped)
                .await,
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            hybrid
                .unwrap_data_key_for_algorithm(
                    &ctx,
                    EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                    &v1_wrapped
                )
                .await,
            Err(Error::Corrupt(_))
        ));

        // 3. Table-driven wrapped-key tamper, truncation/extension, and version mismatch cases.
        let mut tampered_kem_ct = v2_wrapped.clone();
        tampered_kem_ct.bytes[1 + 100] ^= 0x80;

        let mut tampered_nonce = v2_wrapped.clone();
        tampered_nonce.bytes[1 + ML_KEM_1024_CIPHERTEXT_LEN] ^= 0x01;

        let mut tampered_tag = v2_wrapped.clone();
        let last = tampered_tag.bytes.len() - 1;
        tampered_tag.bytes[last] ^= 0x40;

        let mut truncated = v2_wrapped.clone();
        truncated.bytes.truncate(1628);

        let mut extended = v2_wrapped.clone();
        extended.bytes.push(0xAA);

        let mut bad_ver_1 = v2_wrapped.clone();
        bad_ver_1.bytes[0] = 1;

        let mut bad_ver_3 = v2_wrapped.clone();
        bad_ver_3.bytes[0] = 3;

        let corrupt_cases = [
            ("tampered_kem_ciphertext", tampered_kem_ct),
            ("tampered_wrap_nonce", tampered_nonce),
            ("tampered_aes_gcm_tag", tampered_tag),
            ("truncated_1628", truncated),
            ("extended_1630", extended),
            ("bad_wrap_version_1", bad_ver_1),
            ("bad_wrap_version_3", bad_ver_3),
        ];
        for (name, mutated_wrapped) in corrupt_cases {
            let err = hybrid
                .unwrap_data_key_for_algorithm(
                    &ctx,
                    EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                    &mutated_wrapped,
                )
                .await
                .err();
            assert!(
                matches!(err, Some(Error::Corrupt(_))),
                "expected Error::Corrupt for case={name}, got {err:?}"
            );
        }

        // 4. Swapped tenant / index / object_key context checks.
        let wrong_tenant = KeyContext {
            index: IndexId {
                tenant: "other-tenant".into(),
                index: ctx.index.index.clone(),
            },
            object_key:
                "v1/tenants/other-tenant/indexes/index/wal/11111111-1111-4111-8111-111111111111"
                    .into(),
        };
        assert!(matches!(
            hybrid
                .unwrap_data_key_for_algorithm(
                    &wrong_tenant,
                    EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                    &v2_wrapped
                )
                .await,
            Err(Error::Unauthorized)
        ));

        let wrong_index = KeyContext {
            index: IndexId {
                tenant: ctx.index.tenant.clone(),
                index: "other-index".into(),
            },
            object_key:
                "v1/tenants/tenant/indexes/other-index/wal/11111111-1111-4111-8111-111111111111"
                    .into(),
        };
        assert!(matches!(
            hybrid
                .unwrap_data_key_for_algorithm(
                    &wrong_index,
                    EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                    &v2_wrapped
                )
                .await,
            Err(Error::Corrupt(_))
        ));

        let wrong_object_key = KeyContext {
            index: ctx.index.clone(),
            object_key: "v1/tenants/tenant/indexes/index/wal/22222222-2222-4222-8222-222222222222"
                .into(),
        };
        assert!(matches!(
            hybrid
                .unwrap_data_key_for_algorithm(
                    &wrong_object_key,
                    EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                    &v2_wrapped
                )
                .await,
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    async fn hybrid_mlkem1024_restart_recovery_across_legacy_initial_and_rotated_versions() {
        let ctx = range_test_context();

        // 1. Encrypt an alg_id = 1 object with LocalKeyManager ("legacy-v1").
        let legacy_kek_bytes = [0x15u8; 32];
        let legacy_keys = Arc::new(
            LocalKeyManager::new(
                "tenant".into(),
                "legacy-v1".into(),
                SecretKey::new(legacy_kek_bytes),
            )
            .unwrap(),
        );
        let legacy_codec = EnvelopeCodec::new(legacy_keys);
        let legacy_payload = b"restart-recovery-legacy-alg1-payload";
        let legacy_encoded = legacy_codec.encrypt(&ctx, legacy_payload).await.unwrap();
        assert_eq!(
            inspect_envelope(&legacy_encoded).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );

        // 2. Pre-generate external k1_sk, build manager via from_keypair_bytes("hybrid-v1"),
        //    register legacy-v1, encrypt an alg_id = 2 object, and mint a DurableCiphertextRecipe.
        let k1_sk = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let kek1_bytes = [0x26u8; 32];
        let keys = Arc::new(
            HybridMlKemKeyManager::from_keypair_bytes(
                "tenant".into(),
                "hybrid-v1".into(),
                SecretKey::new(kek1_bytes),
                &k1_sk,
            )
            .unwrap(),
        );
        keys.register_legacy_aes256_gcm_key("legacy-v1".into(), SecretKey::new(legacy_kek_bytes))
            .await
            .unwrap();
        assert_eq!(keys.unwrap_epoch(), 1);
        let k1_exported = keys
            .export_secret_key_bytes("hybrid-v1")
            .await
            .unwrap()
            .expect("exported hybrid secret key");
        assert!(
            aws_lc_rs::constant_time::verify_slices_are_equal(
                k1_exported.as_slice(),
                k1_sk.as_slice(),
            )
            .is_ok(),
            "exported hybrid-v1 secret key bytes mismatch"
        );
        assert!(
            keys.export_secret_key_bytes("legacy-v1")
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            keys.export_secret_key_bytes("missing-key")
                .await
                .unwrap()
                .is_none()
        );

        let codec = EnvelopeCodec::new(Arc::clone(&keys) as Arc<dyn KeyManager>)
            .with_dek_cache(64, Duration::from_secs(60));
        let v1_hybrid_payload = b"restart-recovery-hybrid-v1-payload-for-recipe";
        let v1_hybrid_sha256: [u8; 32] = Sha256::digest(v1_hybrid_payload).into();
        let v1_hybrid_encoded = codec.encrypt(&ctx, v1_hybrid_payload).await.unwrap();
        assert_eq!(
            inspect_envelope(&v1_hybrid_encoded).unwrap().key_id,
            "hybrid-v1"
        );
        let v1_recipe = codec
            .recipe(&ctx, v1_hybrid_payload, &v1_hybrid_encoded)
            .await
            .unwrap();

        // 3. Pre-generate external k2_sk and rotate via rotate_hybrid_with_keypair_bytes("hybrid-v2").
        let k2_sk = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let kek2_bytes = [0x37u8; 32];

        // Validation failure must not mutate current key or epoch.
        assert!(matches!(
            keys.rotate_hybrid_with_keypair_bytes(
                "hybrid-v2".into(),
                SecretKey::new(kek2_bytes),
                &[0u8; 64]
            )
            .await,
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            keys.rotate_hybrid_with_keypair_bytes(
                "invalid key!".into(),
                SecretKey::new(kek2_bytes),
                &k2_sk
            )
            .await,
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            keys.rotate_hybrid_with_keypair_bytes(
                "hybrid-v1".into(),
                SecretKey::new(kek2_bytes),
                &k2_sk
            )
            .await,
            Err(Error::AlreadyExists)
        ));
        assert_eq!(keys.unwrap_epoch(), 1);

        keys.rotate_hybrid_with_keypair_bytes(
            "hybrid-v2".into(),
            SecretKey::new(kek2_bytes),
            &k2_sk,
        )
        .await
        .unwrap();
        assert_eq!(keys.unwrap_epoch(), 2);

        let v2_hybrid_payload = b"restart-recovery-hybrid-v2-payload";
        let v2_hybrid_encoded = codec.encrypt(&ctx, v2_hybrid_payload).await.unwrap();
        assert_eq!(
            inspect_envelope(&v2_hybrid_encoded).unwrap().key_id,
            "hybrid-v2"
        );

        // 4. Rotate via rotate_hybrid("hybrid-v3-generated") + export_secret_key_bytes, then encrypt.
        let kek3_bytes = [0x48u8; 32];
        keys.rotate_hybrid("hybrid-v3-generated".into(), SecretKey::new(kek3_bytes))
            .await
            .unwrap();
        assert_eq!(keys.unwrap_epoch(), 3);
        let k3_sk = keys
            .export_secret_key_bytes("hybrid-v3-generated")
            .await
            .unwrap()
            .expect("generated v3 secret key exported");

        let v3_hybrid_payload = b"restart-recovery-hybrid-v3-generated-payload";
        let v3_hybrid_encoded = codec.encrypt(&ctx, v3_hybrid_payload).await.unwrap();
        assert_eq!(
            inspect_envelope(&v3_hybrid_encoded).unwrap().key_id,
            "hybrid-v3-generated"
        );

        // 5. Simulate full process restart by dropping manager and codec completely.
        drop(codec);
        drop(keys);

        // 6. Reconstruct a fresh HybridMlKemKeyManager from persisted key materials.
        let restarted_keys = Arc::new(
            HybridMlKemKeyManager::from_keypair_bytes(
                "tenant".into(),
                "hybrid-v3-generated".into(),
                SecretKey::new(kek3_bytes),
                &k3_sk,
            )
            .unwrap(),
        );
        restarted_keys
            .register_historical_hybrid_key("hybrid-v2".into(), SecretKey::new(kek2_bytes), &k2_sk)
            .await
            .unwrap();
        restarted_keys
            .register_historical_hybrid_key("hybrid-v1".into(), SecretKey::new(kek1_bytes), &k1_sk)
            .await
            .unwrap();
        restarted_keys
            .register_legacy_aes256_gcm_key("legacy-v1".into(), SecretKey::new(legacy_kek_bytes))
            .await
            .unwrap();
        assert_eq!(restarted_keys.unwrap_epoch(), 3);

        // Historical registration guards: duplicate and invalid key material fail cleanly.
        assert!(matches!(
            restarted_keys
                .register_historical_hybrid_key(
                    "hybrid-v2".into(),
                    SecretKey::new(kek2_bytes),
                    &k2_sk
                )
                .await,
            Err(Error::AlreadyExists)
        ));
        assert!(matches!(
            restarted_keys
                .register_historical_hybrid_key(
                    "hybrid-bad".into(),
                    SecretKey::new(kek2_bytes),
                    &vec![0u8; k2_sk.len()]
                )
                .await,
            Err(Error::Corrupt(_))
        ));

        let restarted_codec = EnvelopeCodec::new(restarted_keys);

        // All 4 ciphertexts across legacy + v1 + v2 + v3 decrypt identically after restart.
        assert_eq!(
            restarted_codec
                .decrypt(&ctx, &legacy_encoded)
                .await
                .unwrap()
                .as_ref(),
            legacy_payload
        );
        assert_eq!(
            restarted_codec
                .decrypt(&ctx, &v1_hybrid_encoded)
                .await
                .unwrap()
                .as_ref(),
            v1_hybrid_payload
        );
        assert_eq!(
            restarted_codec
                .decrypt(&ctx, &v2_hybrid_encoded)
                .await
                .unwrap()
                .as_ref(),
            v2_hybrid_payload
        );
        assert_eq!(
            restarted_codec
                .decrypt(&ctx, &v3_hybrid_encoded)
                .await
                .unwrap()
                .as_ref(),
            v3_hybrid_payload
        );

        // DurableCiphertextRecipe reconstruct + decrypt reproduces exact ciphertext, plaintext, and SHA-256.
        let reconstructed = restarted_codec
            .reconstruct(&ctx, v1_hybrid_payload, &v1_recipe)
            .await
            .unwrap();
        assert_eq!(reconstructed.as_ref(), v1_hybrid_encoded.as_ref());
        let decrypted_reconstructed = restarted_codec.decrypt(&ctx, &reconstructed).await.unwrap();
        assert_eq!(decrypted_reconstructed.as_ref(), v1_hybrid_payload);
        let decrypted_sha256: [u8; 32] = Sha256::digest(&decrypted_reconstructed).into();
        assert_eq!(decrypted_sha256, v1_hybrid_sha256);
    }

    #[tokio::test]
    async fn unwrap_unknown_key_id_validates_wrapped_structure_before_dependency_error() {
        let ctx = range_test_context();
        let local = LocalKeyManager::new(
            "tenant".into(),
            "local-v1".into(),
            SecretKey::new([0x11; 32]),
        )
        .unwrap();
        let hybrid = HybridMlKemKeyManager::generate(
            "tenant".into(),
            "hybrid-v1".into(),
            SecretKey::new([0x22; 32]),
        )
        .unwrap();

        let unknown_local_cases = [
            ("local_too_short_59", vec![0xAA; 59]),
            ("local_too_long_61", vec![0xAA; 61]),
            (
                "local_hybrid_len",
                vec![HYBRID_MLKEM1024_WRAP_VERSION; HYBRID_MLKEM1024_WRAPPED_KEY_LEN],
            ),
        ];
        for (name, bytes) in unknown_local_cases {
            let wrapped = WrappedKey {
                key_id: "unknown-key-id".into(),
                bytes,
            };
            let local_err = local.unwrap_data_key(&ctx, &wrapped).await.err();
            assert!(
                matches!(local_err, Some(Error::Corrupt(_))),
                "expected Error::Corrupt on LocalKeyManager for {name}, got {local_err:?}"
            );
            let hybrid_alg1_err = hybrid
                .unwrap_data_key_for_algorithm(&ctx, EnvelopeAlgorithm::Aes256GcmV1, &wrapped)
                .await
                .err();
            assert!(
                matches!(hybrid_alg1_err, Some(Error::Corrupt(_))),
                "expected Error::Corrupt on HybridMlKemKeyManager(Aes256GcmV1) for {name}, got {hybrid_alg1_err:?}"
            );
        }

        let valid_len_unknown_local = WrappedKey {
            key_id: "unknown-key-id".into(),
            bytes: vec![0xAA; 60],
        };
        assert!(matches!(
            local.unwrap_data_key(&ctx, &valid_len_unknown_local).await,
            Err(Error::Dependency(_))
        ));
        assert!(matches!(
            hybrid
                .unwrap_data_key_for_algorithm(
                    &ctx,
                    EnvelopeAlgorithm::Aes256GcmV1,
                    &valid_len_unknown_local
                )
                .await,
            Err(Error::Dependency(_))
        ));

        let mut bad_ver_1 = vec![0xBB; HYBRID_MLKEM1024_WRAPPED_KEY_LEN];
        bad_ver_1[0] = 1;
        let mut bad_ver_3 = vec![0xBB; HYBRID_MLKEM1024_WRAPPED_KEY_LEN];
        bad_ver_3[0] = 3;
        let unknown_hybrid_cases = [
            ("hybrid_local_len_60", vec![0xBB; 60]),
            (
                "hybrid_truncated",
                vec![HYBRID_MLKEM1024_WRAP_VERSION; HYBRID_MLKEM1024_WRAPPED_KEY_LEN - 1],
            ),
            (
                "hybrid_extended",
                vec![HYBRID_MLKEM1024_WRAP_VERSION; HYBRID_MLKEM1024_WRAPPED_KEY_LEN + 1],
            ),
            ("hybrid_bad_version_1", bad_ver_1),
            ("hybrid_bad_version_3", bad_ver_3),
        ];
        for (name, bytes) in unknown_hybrid_cases {
            let wrapped = WrappedKey {
                key_id: "unknown-key-id".into(),
                bytes,
            };
            let err = hybrid
                .unwrap_data_key_for_algorithm(
                    &ctx,
                    EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                    &wrapped,
                )
                .await
                .err();
            assert!(
                matches!(err, Some(Error::Corrupt(_))),
                "expected Error::Corrupt on HybridMlKemKeyManager(Hybrid) for {name}, got {err:?}"
            );
            let default_err = hybrid.unwrap_data_key(&ctx, &wrapped).await.err();
            assert!(
                matches!(default_err, Some(Error::Corrupt(_))),
                "expected Error::Corrupt on HybridMlKemKeyManager::unwrap_data_key for {name}, got {default_err:?}"
            );
        }

        let mut valid_len_unknown_hybrid = vec![0xCC; HYBRID_MLKEM1024_WRAPPED_KEY_LEN];
        valid_len_unknown_hybrid[0] = HYBRID_MLKEM1024_WRAP_VERSION;
        let valid_unknown_hybrid = WrappedKey {
            key_id: "unknown-key-id".into(),
            bytes: valid_len_unknown_hybrid,
        };
        assert!(matches!(
            hybrid
                .unwrap_data_key_for_algorithm(
                    &ctx,
                    EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1,
                    &valid_unknown_hybrid
                )
                .await,
            Err(Error::Dependency(_))
        ));
        assert!(matches!(
            hybrid.unwrap_data_key(&ctx, &valid_unknown_hybrid).await,
            Err(Error::Dependency(_))
        ));
    }

    #[tokio::test]
    async fn atomic_generate_data_key_for_envelope_prevents_algorithm_mismatch_across_reload() {
        use std::sync::RwLock;
        use tokio::sync::Barrier;

        struct DynamicReloadableKeyManager {
            inner: RwLock<Arc<dyn KeyManager>>,
        }

        impl DynamicReloadableKeyManager {
            fn new(initial: Arc<dyn KeyManager>) -> Self {
                Self {
                    inner: RwLock::new(initial),
                }
            }

            fn snapshot(&self) -> Arc<dyn KeyManager> {
                self.inner
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clone()
            }

            fn swap(&self, next: Arc<dyn KeyManager>) {
                *self
                    .inner
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = next;
            }
        }

        #[async_trait]
        impl KeyManager for DynamicReloadableKeyManager {
            fn envelope_algorithm(&self) -> EnvelopeAlgorithm {
                self.snapshot().envelope_algorithm()
            }

            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                self.snapshot().generate_data_key(context).await
            }

            async fn generate_data_key_for_envelope(
                &self,
                context: &KeyContext,
            ) -> Result<(DataKey, EnvelopeAlgorithm)> {
                self.snapshot()
                    .generate_data_key_for_envelope(context)
                    .await
            }

            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.snapshot().unwrap_data_key(context, wrapped).await
            }

            async fn unwrap_data_key_for_algorithm(
                &self,
                context: &KeyContext,
                algorithm: EnvelopeAlgorithm,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.snapshot()
                    .unwrap_data_key_for_algorithm(context, algorithm, wrapped)
                    .await
            }
        }

        struct GatedV1Manager {
            inner: Arc<LocalKeyManager>,
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }

        #[async_trait]
        impl KeyManager for GatedV1Manager {
            fn envelope_algorithm(&self) -> EnvelopeAlgorithm {
                self.inner.envelope_algorithm()
            }

            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                self.inner.generate_data_key(context).await
            }

            async fn generate_data_key_for_envelope(
                &self,
                context: &KeyContext,
            ) -> Result<(DataKey, EnvelopeAlgorithm)> {
                let pair = self.inner.generate_data_key_for_envelope(context).await?;
                self.entered.wait().await;
                self.release.wait().await;
                Ok(pair)
            }

            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.inner.unwrap_data_key(context, wrapped).await
            }

            async fn unwrap_data_key_for_algorithm(
                &self,
                context: &KeyContext,
                algorithm: EnvelopeAlgorithm,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.inner
                    .unwrap_data_key_for_algorithm(context, algorithm, wrapped)
                    .await
            }
        }

        let ctx = range_test_context();
        let v1_mgr = Arc::new(
            LocalKeyManager::new("tenant".into(), "v1".into(), SecretKey::new([0x11; 32])).unwrap(),
        );
        let v2_mgr = Arc::new(
            HybridMlKemKeyManager::generate(
                "tenant".into(),
                "v2".into(),
                SecretKey::new([0x22; 32]),
            )
            .unwrap(),
        );
        v2_mgr
            .register_legacy_aes256_gcm_key("v1".into(), SecretKey::new([0x11; 32]))
            .await
            .unwrap();

        let dynamic = Arc::new(DynamicReloadableKeyManager::new(v1_mgr.clone()));

        // 1. Two-step unsynchronized call (envelope_algorithm then generate_data_key)
        // splits old alg_id=1 with new alg_id=2 wrapped key across a concurrent reload.
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let writer_dyn = Arc::clone(&dynamic);
        let writer_v2 = Arc::clone(&v2_mgr);
        let writer_entered = Arc::clone(&entered);
        let writer_release = Arc::clone(&release);
        let writer = tokio::spawn(async move {
            writer_entered.wait().await;
            writer_dyn.swap(writer_v2);
            writer_release.wait().await;
        });

        let old_alg = dynamic.envelope_algorithm();
        assert_eq!(old_alg, EnvelopeAlgorithm::Aes256GcmV1);
        entered.wait().await;
        release.wait().await;
        writer.await.unwrap();

        let new_dk = dynamic.generate_data_key(&ctx).await.unwrap();
        assert_eq!(new_dk.wrapped.key_id, "v2");
        assert!(matches!(
            dynamic
                .unwrap_data_key_for_algorithm(&ctx, old_alg, &new_dk.wrapped)
                .await,
            Err(Error::Corrupt(_))
        ));

        // 2. Reverse two-step unsynchronized call (the default trait impl order:
        // generate_data_key then envelope_algorithm) splits old alg_id=1 key with new alg_id=2.
        dynamic.swap(v1_mgr.clone());
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let writer_dyn = Arc::clone(&dynamic);
        let writer_v2 = Arc::clone(&v2_mgr);
        let writer_entered = Arc::clone(&entered);
        let writer_release = Arc::clone(&release);
        let writer = tokio::spawn(async move {
            writer_entered.wait().await;
            writer_dyn.swap(writer_v2);
            writer_release.wait().await;
        });

        let old_dk = dynamic.generate_data_key(&ctx).await.unwrap();
        assert_eq!(old_dk.wrapped.key_id, "v1");
        entered.wait().await;
        release.wait().await;
        writer.await.unwrap();

        let new_alg = dynamic.envelope_algorithm();
        assert_eq!(new_alg, EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1);
        assert!(matches!(
            dynamic
                .unwrap_data_key_for_algorithm(&ctx, new_alg, &old_dk.wrapped)
                .await,
            Err(Error::Corrupt(_))
        ));

        // 3. Atomic generate_data_key_for_envelope takes one snapshot, so even when a
        // reload flips alg_id=1 -> 2 mid-call, (DataKey, EnvelopeAlgorithm) remain paired.
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let gated_v1 = Arc::new(GatedV1Manager {
            inner: v1_mgr,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        dynamic.swap(gated_v1);

        let writer_dyn = Arc::clone(&dynamic);
        let writer_v2 = Arc::clone(&v2_mgr);
        let writer = tokio::spawn(async move {
            entered.wait().await;
            writer_dyn.swap(writer_v2);
            release.wait().await;
        });

        let (in_flight_dk, in_flight_alg) =
            dynamic.generate_data_key_for_envelope(&ctx).await.unwrap();
        writer.await.unwrap();
        assert_eq!(in_flight_alg, EnvelopeAlgorithm::Aes256GcmV1);
        assert_eq!(in_flight_dk.wrapped.key_id, "v1");
        let unwrapped_in_flight = dynamic
            .unwrap_data_key_for_algorithm(&ctx, in_flight_alg, &in_flight_dk.wrapped)
            .await
            .unwrap();
        assert_eq!(
            unwrapped_in_flight.as_bytes(),
            in_flight_dk.plaintext.as_bytes()
        );

        let (post_dk, post_alg) = dynamic.generate_data_key_for_envelope(&ctx).await.unwrap();
        assert_eq!(post_alg, EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1);
        assert_eq!(post_dk.wrapped.key_id, "v2");
        let unwrapped_post = dynamic
            .unwrap_data_key_for_algorithm(&ctx, post_alg, &post_dk.wrapped)
            .await
            .unwrap();
        assert_eq!(unwrapped_post.as_bytes(), post_dk.plaintext.as_bytes());
    }

    struct GatedRangeStore {
        inner: ::object_store::memory::InMemory,
        range_started: Arc<tokio::sync::Notify>,
        release_range: Arc<tokio::sync::Notify>,
        gate_next_range: std::sync::atomic::AtomicBool,
        get_opts_started: Arc<tokio::sync::Notify>,
        release_get_opts: Arc<tokio::sync::Notify>,
        gate_next_get_opts: std::sync::atomic::AtomicBool,
        range_delay: Duration,
        get_ranges_calls: std::sync::atomic::AtomicUsize,
        get_opts_calls: std::sync::atomic::AtomicUsize,
    }

    impl GatedRangeStore {
        fn new() -> Self {
            Self {
                inner: ::object_store::memory::InMemory::new(),
                range_started: Arc::new(tokio::sync::Notify::new()),
                release_range: Arc::new(tokio::sync::Notify::new()),
                gate_next_range: std::sync::atomic::AtomicBool::new(false),
                get_opts_started: Arc::new(tokio::sync::Notify::new()),
                release_get_opts: Arc::new(tokio::sync::Notify::new()),
                gate_next_get_opts: std::sync::atomic::AtomicBool::new(false),
                range_delay: Duration::ZERO,
                get_ranges_calls: std::sync::atomic::AtomicUsize::new(0),
                get_opts_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn with_range_delay(mut self, delay: Duration) -> Self {
            self.range_delay = delay;
            self
        }
    }

    impl std::fmt::Display for GatedRangeStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("GatedRangeStore")
        }
    }

    impl std::fmt::Debug for GatedRangeStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("GatedRangeStore").finish()
        }
    }

    #[async_trait]
    impl ::object_store::ObjectStore for GatedRangeStore {
        async fn put_opts(
            &self,
            location: &::object_store::path::Path,
            payload: ::object_store::PutPayload,
            opts: ::object_store::PutOptions,
        ) -> ::object_store::Result<::object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &::object_store::path::Path,
            opts: ::object_store::PutMultipartOptions,
        ) -> ::object_store::Result<Box<dyn ::object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &::object_store::path::Path,
            options: ::object_store::GetOptions,
        ) -> ::object_store::Result<::object_store::GetResult> {
            self.get_opts_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self
                .gate_next_get_opts
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                self.get_opts_started.notify_one();
                self.release_get_opts.notified().await;
            }
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &::object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> ::object_store::Result<Vec<Bytes>> {
            self.get_ranges_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if !self.range_delay.is_zero() {
                tokio::time::sleep(self.range_delay).await;
            }
            if self
                .gate_next_range
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                self.range_started.notify_one();
                self.release_range.notified().await;
            }
            let slices = self.inner.get_ranges(location, ranges).await?;
            Ok(slices
                .into_iter()
                .map(|b| Bytes::from(b.to_vec()))
                .collect())
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, ::object_store::Result<::object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&::object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, ::object_store::Result<::object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&::object_store::path::Path>,
        ) -> ::object_store::Result<::object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &::object_store::path::Path,
            to: &::object_store::path::Path,
            options: ::object_store::CopyOptions,
        ) -> ::object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[tokio::test]
    async fn open_plaintext_ranges_does_not_hold_operation_permit_during_store_io() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([53; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys).with_operation_limit(1));
        let scoped = scoped_context("tenant", "index", "22222222-2222-4222-8222-222222222222");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 512, 9191);
        let encoded = codec.encrypt(&key_ctx, &payload).await.unwrap();
        let small_encoded = codec
            .encrypt(&key_ctx, b"concurrent decrypt")
            .await
            .unwrap();

        let store = Arc::new(GatedRangeStore::new());
        let range_started = Arc::clone(&store.range_started);
        let release_range = Arc::clone(&store.release_range);
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();
        // Prime header resolution on first read so the next call enters chunk I/O directly.
        let warm = codec
            .open_plaintext_ranges(
                &key_ctx,
                store.as_ref(),
                &path,
                std::slice::from_ref(&(0..64)),
            )
            .await
            .unwrap();
        assert_eq!(warm[0].as_ref(), &payload[0..64]);

        store
            .gate_next_range
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let read_codec = Arc::clone(&codec);
        let read_store = Arc::clone(&store);
        let read_path = path.clone();
        let read_ctx = key_ctx.clone();
        let target_range = (CHUNK_BYTES as u64 + 17)..(CHUNK_BYTES as u64 + 145);
        let handle = tokio::spawn(async move {
            read_codec
                .open_plaintext_ranges(
                    &read_ctx,
                    read_store.as_ref(),
                    &read_path,
                    std::slice::from_ref(&target_range),
                )
                .await
        });

        tokio::time::timeout(Duration::from_secs(5), range_started.notified())
            .await
            .expect("store range read started within 5s");
        // Operation permit remains available while the store range read is in flight.
        assert_eq!(codec.operations.available_permits(), 1);
        let concurrent = codec.decrypt(&key_ctx, &small_encoded).await.unwrap();
        assert_eq!(concurrent.as_ref(), b"concurrent decrypt");

        release_range.notify_one();
        let slices = tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("range read finished within 5s")
            .unwrap()
            .unwrap();
        assert_eq!(
            slices[0].as_ref(),
            &payload[(CHUNK_BYTES + 17)..(CHUNK_BYTES + 145)]
        );
        assert_eq!(codec.operations.available_permits(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn decrypt_waits_for_operation_permit_when_wait_configured_and_rejects_on_timeout() {
        let (base_codec, context, _) = bounded_encryption_fixture();
        let codec = base_codec
            .with_operation_limit(1)
            .with_encryption_cpu_wait(Duration::from_millis(20));
        let encoded = codec.encrypt(&context, b"queued payload").await.unwrap();

        let occupied = codec.operations.clone().try_acquire_owned().unwrap();
        let mut waiting = Box::pin(codec.decrypt(&context, &encoded));
        assert!(futures::poll!(&mut waiting).is_pending());
        tokio::time::advance(Duration::from_millis(10)).await;
        assert!(futures::poll!(&mut waiting).is_pending());
        drop(occupied);
        assert_eq!(waiting.await.unwrap().as_ref(), b"queued payload");

        let occupied = codec.operations.clone().try_acquire_owned().unwrap();
        let err = codec.decrypt(&context, &encoded).await.unwrap_err();
        assert!(
            matches!(err, Error::Capacity(ref msg) if msg == "decryption operations"),
            "expected operation capacity timeout, got {err:?}"
        );
        drop(occupied);
        assert_eq!(codec.operations.available_permits(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn open_plaintext_ranges_preserves_capacity_error_when_admission_hits_remaining_deadline()
    {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([61; 32])).unwrap(),
        );
        let codec = Arc::new(
            EnvelopeCodec::new(keys)
                .with_operation_limit(1)
                .with_encryption_cpu_wait(Duration::from_secs(5)),
        );
        let scoped = scoped_context("tenant", "index", "33333333-3333-4333-8333-333333333333");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 512, 7171);
        let encoded = codec.encrypt(&key_ctx, &payload).await.unwrap();
        let store = Arc::new(GatedRangeStore::new().with_range_delay(Duration::from_secs(7)));
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();

        let _occupied = codec.operations.clone().try_acquire_owned().unwrap();
        let target_range = (CHUNK_BYTES as u64 + 17)..(CHUNK_BYTES as u64 + 145);
        let started = tokio::time::Instant::now();
        let err = codec
            .open_plaintext_ranges(
                &key_ctx,
                store.as_ref(),
                &path,
                std::slice::from_ref(&target_range),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(ref msg) if msg == "decryption operations"),
            "7s store I/O + 5s wait truncated by 10s deadline must return Capacity, got {err:?}"
        );
        assert_eq!(started.elapsed(), DECRYPT_DEADLINE);
    }

    #[tokio::test(start_paused = true)]
    async fn decrypt_caps_operation_wait_to_deadline_and_preserves_capacity_error() {
        let (base_codec, context, _) = bounded_encryption_fixture();
        let codec = base_codec
            .with_operation_limit(1)
            .with_encryption_cpu_wait(Duration::from_secs(30));
        let encoded = codec.encrypt(&context, b"long wait payload").await.unwrap();

        let _occupied = codec.operations.clone().try_acquire_owned().unwrap();
        let started = tokio::time::Instant::now();
        let err = codec.decrypt(&context, &encoded).await.unwrap_err();
        assert!(
            matches!(err, Error::Capacity(ref msg) if msg == "decryption operations"),
            "30s wait capped to 10s decrypt deadline must return Capacity, got {err:?}"
        );
        assert_eq!(started.elapsed(), DECRYPT_DEADLINE);
    }

    #[tokio::test]
    async fn open_plaintext_ranges_bounds_in_flight_ciphertext_buffer_memory() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([67; 32])).unwrap(),
        );
        let codec = Arc::new(
            EnvelopeCodec::new(keys)
                .with_operation_limit(8)
                .with_max_in_flight_range_cipher_bytes(CHUNK_BYTES + 8 * 1024),
        );
        let scoped = scoped_context("tenant", "index", "44444444-4444-4444-8444-444444444444");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 512, 8181);
        let encoded = codec.encrypt(&key_ctx, &payload).await.unwrap();
        let store = Arc::new(GatedRangeStore::new());
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();

        store
            .gate_next_range
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let r1 = (CHUNK_BYTES as u64 + 17)..(CHUNK_BYTES as u64 + 145);
        let handle = tokio::spawn({
            let codec = Arc::clone(&codec);
            let store = Arc::clone(&store);
            let path = path.clone();
            let key_ctx = key_ctx.clone();
            let r1 = r1.clone();
            async move {
                codec
                    .open_plaintext_ranges(
                        &key_ctx,
                        store.as_ref(),
                        &path,
                        std::slice::from_ref(&r1),
                    )
                    .await
            }
        });

        tokio::time::timeout(Duration::from_secs(5), store.range_started.notified())
            .await
            .expect("first range read started within 5s");
        let calls_before_rejected = store
            .get_ranges_calls
            .load(std::sync::atomic::Ordering::SeqCst);
        let err = codec
            .open_plaintext_ranges(&key_ctx, store.as_ref(), &path, std::slice::from_ref(&r1))
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(ref msg) if msg == "decryption range buffer"),
            "concurrent range read exceeding buffer bound must fail with Capacity, got {err:?}"
        );
        assert_eq!(
            store
                .get_ranges_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            calls_before_rejected,
            "rejected range read must not issue store get_ranges I/O"
        );

        store.release_range.notify_one();
        let got1 = tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("first range read finished within 5s")
            .unwrap()
            .unwrap();
        assert_eq!(
            got1[0].as_ref(),
            &payload[(CHUNK_BYTES + 17)..(CHUNK_BYTES + 145)]
        );
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );

        let got2 = codec
            .open_plaintext_ranges(&key_ctx, store.as_ref(), &path, std::slice::from_ref(&r1))
            .await
            .unwrap();
        assert_eq!(got2[0], got1[0]);
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );
    }

    #[tokio::test]
    async fn header_prefix_read_copies_right_sized_header_and_bounds_prefix_buffer_before_io() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([71; 32])).unwrap(),
        );
        let codec = Arc::new(
            EnvelopeCodec::new(keys)
                .with_max_in_flight_range_cipher_bytes(HEADER_PLUS_CHUNK0_PREFETCH_BYTES as usize),
        );
        let scoped = scoped_context("tenant", "index", "55555555-5555-4555-8555-555555555555");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 512, 9292);
        let encoded = codec.encrypt(&key_ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        let header_sha256: [u8; 32] = Sha256::digest(&encoded[..info.header_bytes as usize]).into();
        let target = VerifiedRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_header_sha256: Some(header_sha256),
        };
        let target_other = VerifiedRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_header_sha256: Some(header_sha256),
        };

        let store = Arc::new(GatedRangeStore::new());
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();
        let scoped_other =
            scoped_context("tenant", "index", "66666666-6666-4666-8666-666666666666");
        let key_ctx_other = KeyContext {
            index: scoped_other.index.clone(),
            object_key: scoped_other.object_key.clone(),
        };
        let encoded_other = codec.encrypt(&key_ctx_other, &payload).await.unwrap();
        let info_other = inspect_envelope(&encoded_other).unwrap();
        let header_sha256_other: [u8; 32] =
            Sha256::digest(&encoded_other[..info_other.header_bytes as usize]).into();
        let path_other = ::object_store::path::Path::from(scoped_other.object_key.as_str());
        store.put(&path_other, encoded_other.into()).await.unwrap();
        let target_other_valid = VerifiedRangeTarget {
            expected_bytes: target_other.expected_bytes,
            expected_header_sha256: Some(header_sha256_other),
        };

        // 1. Direct fetch_envelope_header_bytes_bounded slices within the 72 KiB prefix buffer,
        // avoiding a duplicate copy until detached or cached.
        let fetched_direct = codec
            .fetch_envelope_header_bytes_bounded(
                store.as_ref(),
                &path,
                Some(target.expected_bytes),
                HEADER_PLUS_CHUNK0_PREFETCH_BYTES,
                tokio::time::Instant::now() + DECRYPT_DEADLINE,
            )
            .await
            .map_err(ClassifiedRangeError::into_error)
            .unwrap();
        let prefix_start = fetched_direct.prefetched_prefix.as_ptr() as usize;
        let prefix_end = prefix_start + fetched_direct.prefetched_prefix.len();
        let header_ptr = fetched_direct.header_bytes.as_ptr() as usize;
        assert!(
            (prefix_start..prefix_end).contains(&header_ptr),
            "header_bytes should alias the admitted prefix buffer before caching"
        );
        assert_eq!(
            fetched_direct.header_bytes.len(),
            info.header_bytes as usize
        );
        drop(fetched_direct);

        // 2. Cold verified header probe reserves prefix buffer units BEFORE get_opts I/O.
        store
            .gate_next_get_opts
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let handle = tokio::spawn({
            let codec = Arc::clone(&codec);
            let store = Arc::clone(&store);
            let path = path.clone();
            let scoped = scoped.clone();
            async move {
                codec
                    .open_plaintext_ranges_verified(
                        &scoped,
                        store.as_ref(),
                        &path,
                        &target,
                        std::slice::from_ref(&(0..64)),
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), store.get_opts_started.notified())
            .await
            .expect("first get_opts started within 5s");

        let get_opts_before = store
            .get_opts_calls
            .load(std::sync::atomic::Ordering::SeqCst);
        let err = codec
            .open_plaintext_ranges_verified(
                &scoped_other,
                store.as_ref(),
                &path_other,
                &target_other_valid,
                std::slice::from_ref(&(0..64)),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(ref msg) if msg == "decryption range buffer"),
            "second concurrent cold prefix read exceeding buffer bound must return Capacity, got {err:?}"
        );
        assert_eq!(
            store
                .get_opts_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            get_opts_before,
            "rejected prefix read must not issue store get_opts I/O"
        );

        store.release_get_opts.notify_one();
        let got1 = tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("first verified read completed within 5s")
            .unwrap()
            .unwrap();
        assert_eq!(got1[0].as_ref(), &payload[0..64]);
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );

        let got_other = codec
            .open_plaintext_ranges_verified(
                &scoped_other,
                store.as_ref(),
                &path_other,
                &target_other_valid,
                std::slice::from_ref(&(0..64)),
            )
            .await
            .unwrap();
        assert_eq!(got_other[0].as_ref(), &payload[0..64]);
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );
    }

    #[tokio::test]
    async fn open_plaintext_ranges_accounts_for_default_get_ranges_coalescing_and_rejects_oversized_buffer()
     {
        use ::object_store::ObjectStoreExt as _;

        // Does NOT override `get_ranges()`, inheriting `object_store` 0.14.2's default 1 MiB coalescing.
        #[derive(Debug)]
        struct DefaultGetRangesStore {
            inner: ::object_store::memory::InMemory,
            get_opts_calls: std::sync::atomic::AtomicUsize,
        }

        impl std::fmt::Display for DefaultGetRangesStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("DefaultGetRangesStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for DefaultGetRangesStore {
            async fn put_opts(
                &self,
                location: &::object_store::path::Path,
                payload: ::object_store::PutPayload,
                opts: ::object_store::PutOptions,
            ) -> ::object_store::Result<::object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &::object_store::path::Path,
                opts: ::object_store::PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn ::object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                options: ::object_store::GetOptions,
            ) -> ::object_store::Result<::object_store::GetResult> {
                self.get_opts_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.inner.get_opts(location, options).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::ObjectMeta>,
            > {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<::object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
        }

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([73; 32])).unwrap(),
        );
        // Budget 256 KiB exceeds individual chunk sum (~128 KiB), but default get_ranges() coalesces
        // the ~1 MiB span between chunks 0 and 15 into one allocation (~1 MiB).
        let small_budget_codec = Arc::new(
            EnvelopeCodec::new(Arc::clone(&keys) as Arc<dyn KeyManager>)
                .with_max_in_flight_range_cipher_bytes(256 * 1024),
        );
        let scoped = scoped_context("tenant", "index", "77777777-7777-4777-8777-777777777777");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };

        let payload = pseudo_random_bytes(CHUNK_BYTES * 16, 1313);
        let encoded = small_budget_codec
            .encrypt(&key_ctx, &payload)
            .await
            .unwrap();
        let store = Arc::new(DefaultGetRangesStore {
            inner: ::object_store::memory::InMemory::new(),
            get_opts_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();
        store
            .get_opts_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);

        let sparse_ranges = [
            0..64,
            (CHUNK_BYTES as u64 * 15)..(CHUNK_BYTES as u64 * 15 + 64),
        ];
        let err = small_budget_codec
            .open_plaintext_ranges(&key_ctx, store.as_ref(), &path, &sparse_ranges)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(ref msg) if msg == "decryption range buffer"),
            "sparse default get_ranges spanning ~1 MiB must fail under 256 KiB budget, got {err:?}"
        );
        // Only the 1 header probe get_opts ran; no chunk get_opts calls were dispatched by default get_ranges().
        assert_eq!(
            store
                .get_opts_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );

        let roomy_codec = Arc::new(
            EnvelopeCodec::new(keys).with_max_in_flight_range_cipher_bytes(2 * 1024 * 1024),
        );
        let got = roomy_codec
            .open_plaintext_ranges(&key_ctx, store.as_ref(), &path, &sparse_ranges)
            .await
            .unwrap();
        assert_eq!(got[0].as_ref(), &payload[0..64]);
        assert_eq!(
            got[1].as_ref(),
            &payload[(CHUNK_BYTES * 15)..(CHUNK_BYTES * 15 + 64)]
        );
        assert_eq!(
            roomy_codec.range_cipher_buffer_units.available_permits(),
            roomy_codec.range_cipher_buffer_unit_limit
        );
    }

    #[tokio::test]
    async fn two_synchronized_cold_verified_reads_complete_under_constrained_buffer_budget() {
        use ::object_store::ObjectStoreExt as _;

        #[derive(Debug)]
        struct SyncPrefixStore {
            inner: ::object_store::memory::InMemory,
            barrier: Arc<tokio::sync::Barrier>,
            synced: std::sync::atomic::AtomicUsize,
        }

        impl std::fmt::Display for SyncPrefixStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("SyncPrefixStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for SyncPrefixStore {
            async fn put_opts(
                &self,
                location: &::object_store::path::Path,
                payload: ::object_store::PutPayload,
                opts: ::object_store::PutOptions,
            ) -> ::object_store::Result<::object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &::object_store::path::Path,
                opts: ::object_store::PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn ::object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                options: ::object_store::GetOptions,
            ) -> ::object_store::Result<::object_store::GetResult> {
                let res = self.inner.get_opts(location, options).await?;
                if self
                    .synced
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                    < 2
                {
                    self.barrier.wait().await;
                }
                Ok(res)
            }

            async fn get_ranges(
                &self,
                location: &::object_store::path::Path,
                ranges: &[std::ops::Range<u64>],
            ) -> ::object_store::Result<Vec<Bytes>> {
                self.inner.get_ranges(location, ranges).await.map(|slices| {
                    slices
                        .into_iter()
                        .map(|b| Bytes::from(b.to_vec()))
                        .collect()
                })
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::ObjectMeta>,
            > {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<::object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
        }

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([79; 32])).unwrap(),
        );
        // 192 KiB budget (48 units): both 72 KiB prefixes (36 units) fit simultaneously, leaving
        // only 12 units (48 KiB) < 17 units (chunk 1), forcing both reads to release prefixes and
        // re-reserve their ~132 KiB full read (33 units <= 48 units) sequentially without timing out.
        let codec = Arc::new(
            EnvelopeCodec::new(keys)
                .with_encryption_cpu_wait(Duration::from_secs(5))
                .with_max_in_flight_range_cipher_bytes(192 * 1024),
        );
        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 512, 5151);

        let s1 = scoped_context("tenant", "index", "88888888-8888-4888-8888-888888888888");
        let s2 = scoped_context("tenant", "index", "99999999-9999-4999-8999-999999999999");
        let k1 = KeyContext {
            index: s1.index.clone(),
            object_key: s1.object_key.clone(),
        };
        let k2 = KeyContext {
            index: s2.index.clone(),
            object_key: s2.object_key.clone(),
        };
        let e1 = codec.encrypt(&k1, &payload).await.unwrap();
        let e2 = codec.encrypt(&k2, &payload).await.unwrap();
        let i1 = inspect_envelope(&e1).unwrap();
        let i2 = inspect_envelope(&e2).unwrap();
        let t1 = VerifiedRangeTarget {
            expected_bytes: e1.len() as u64,
            expected_header_sha256: Some(Sha256::digest(&e1[..i1.header_bytes as usize]).into()),
        };
        let t2 = VerifiedRangeTarget {
            expected_bytes: e2.len() as u64,
            expected_header_sha256: Some(Sha256::digest(&e2[..i2.header_bytes as usize]).into()),
        };

        let store = Arc::new(SyncPrefixStore {
            inner: ::object_store::memory::InMemory::new(),
            barrier: Arc::new(tokio::sync::Barrier::new(2)),
            synced: std::sync::atomic::AtomicUsize::new(0),
        });
        let p1 = ::object_store::path::Path::from(s1.object_key.as_str());
        let p2 = ::object_store::path::Path::from(s2.object_key.as_str());
        store.put(&p1, e1.into()).await.unwrap();
        store.put(&p2, e2.into()).await.unwrap();

        let range = (CHUNK_BYTES + 17)..(CHUNK_BYTES + 145);
        let (res1, res2) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(
                codec.open_plaintext_ranges_verified(
                    &s1,
                    store.as_ref(),
                    &p1,
                    &t1,
                    std::slice::from_ref(&range),
                ),
                codec.open_plaintext_ranges_verified(
                    &s2,
                    store.as_ref(),
                    &p2,
                    &t2,
                    std::slice::from_ref(&range),
                ),
            )
        })
        .await
        .expect("synchronized cold verified reads must finish without stalling for timeout");
        assert_eq!(
            res1.unwrap()[0].as_ref(),
            &payload[(CHUNK_BYTES + 17)..(CHUNK_BYTES + 145)]
        );
        assert_eq!(
            res2.unwrap()[0].as_ref(),
            &payload[(CHUNK_BYTES + 17)..(CHUNK_BYTES + 145)]
        );
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );
    }

    #[tokio::test(start_paused = true)]
    async fn decrypt_and_range_decrypt_preserve_cpu_capacity_error_on_deadline_expiry() {
        use ::object_store::ObjectStoreExt as _;

        let (codec, context, shared_cpu) = bounded_encryption_fixture();
        let payload = pseudo_random_bytes(CHUNK_BYTES + 256, 6161);
        let encoded = codec.encrypt(&context, &payload).await.unwrap();
        let store = Arc::new(GatedRangeStore::new());
        let path = ::object_store::path::Path::from(context.object_key.as_str());
        store.put(&path, encoded.clone().into()).await.unwrap();

        let _cpu_occupied = shared_cpu.clone().try_acquire_owned().unwrap();

        let started_decrypt = tokio::time::Instant::now();
        let decrypt_err = codec.decrypt(&context, &encoded).await.unwrap_err();
        assert!(
            matches!(decrypt_err, Error::Capacity(ref msg) if msg == "decryption CPU tasks"),
            "decrypt CPU exhaustion must return Capacity, got {decrypt_err:?}"
        );
        assert_eq!(started_decrypt.elapsed(), DECRYPT_DEADLINE);

        let range = 0..64;
        let started_range = tokio::time::Instant::now();
        let range_err = codec
            .open_plaintext_ranges(
                &context,
                store.as_ref(),
                &path,
                std::slice::from_ref(&range),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(range_err, Error::Capacity(ref msg) if msg == "decryption CPU tasks"),
            "range decrypt CPU exhaustion must return Capacity, got {range_err:?}"
        );
        assert_eq!(started_range.elapsed(), DECRYPT_DEADLINE);
    }

    #[tokio::test]
    async fn large_header_extension_enforces_peak_ciphertext_buffer_budget() {
        use ::object_store::ObjectStoreExt as _;

        #[derive(Debug)]
        struct GatedRecordingHeaderStore {
            inner: ::object_store::memory::InMemory,
            get_opts_ranges: parking_lot::Mutex<Vec<Range<u64>>>,
            get_ranges_calls: std::sync::atomic::AtomicUsize,
            gate_get_opts_call: std::sync::atomic::AtomicUsize,
            gate_get_ranges_call: std::sync::atomic::AtomicUsize,
            gated_started: tokio::sync::Notify,
            release_gated: tokio::sync::Notify,
        }

        impl GatedRecordingHeaderStore {
            fn new() -> Self {
                Self {
                    inner: ::object_store::memory::InMemory::new(),
                    get_opts_ranges: parking_lot::Mutex::new(Vec::new()),
                    get_ranges_calls: std::sync::atomic::AtomicUsize::new(0),
                    gate_get_opts_call: std::sync::atomic::AtomicUsize::new(0),
                    gate_get_ranges_call: std::sync::atomic::AtomicUsize::new(0),
                    gated_started: tokio::sync::Notify::new(),
                    release_gated: tokio::sync::Notify::new(),
                }
            }

            fn reset(&self) {
                self.get_opts_ranges.lock().clear();
                self.get_ranges_calls
                    .store(0, std::sync::atomic::Ordering::SeqCst);
                self.gate_get_opts_call
                    .store(0, std::sync::atomic::Ordering::SeqCst);
                self.gate_get_ranges_call
                    .store(0, std::sync::atomic::Ordering::SeqCst);
            }
        }

        impl std::fmt::Display for GatedRecordingHeaderStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("GatedRecordingHeaderStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for GatedRecordingHeaderStore {
            async fn put_opts(
                &self,
                location: &::object_store::path::Path,
                payload: ::object_store::PutPayload,
                opts: ::object_store::PutOptions,
            ) -> ::object_store::Result<::object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &::object_store::path::Path,
                opts: ::object_store::PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn ::object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                options: ::object_store::GetOptions,
            ) -> ::object_store::Result<::object_store::GetResult> {
                let res = self.inner.get_opts(location, options).await?;
                let call_num = {
                    let mut ranges = self.get_opts_ranges.lock();
                    ranges.push(res.range.clone());
                    ranges.len()
                };
                if self
                    .gate_get_opts_call
                    .load(std::sync::atomic::Ordering::SeqCst)
                    == call_num
                {
                    self.gated_started.notify_one();
                    self.release_gated.notified().await;
                }
                Ok(res)
            }

            async fn get_ranges(
                &self,
                location: &::object_store::path::Path,
                ranges: &[Range<u64>],
            ) -> ::object_store::Result<Vec<Bytes>> {
                let call_num = self
                    .get_ranges_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                    + 1;
                if self
                    .gate_get_ranges_call
                    .load(std::sync::atomic::Ordering::SeqCst)
                    == call_num
                {
                    self.gated_started.notify_one();
                    self.release_gated.notified().await;
                }
                self.inner.get_ranges(location, ranges).await.map(|slices| {
                    slices
                        .into_iter()
                        .map(|b| Bytes::from(b.to_vec()))
                        .collect()
                })
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::ObjectMeta>,
            > {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<::object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::RenameOptions,
            ) -> ::object_store::Result<()> {
                self.inner.rename_opts(from, to, options).await
            }
        }

        let large_keys = Arc::new(LargeWrappedKeyManager {
            inner: LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([29; 32]))
                .unwrap(),
            pad_bytes: 4500,
        });
        let base_codec = EnvelopeCodec::new(large_keys.clone());
        let ctx = range_test_context();
        let small_payload = pseudo_random_bytes(512, 9191);
        let small_encoded = base_codec.encrypt(&ctx, &small_payload).await.unwrap();
        let small_info = inspect_envelope(&small_encoded).unwrap();
        let header_bytes = small_info.header_bytes as usize;
        assert!(header_bytes as u64 > HEADER_PREFIX_FAST_BYTES);
        let retained_units = header_bytes.div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
        let peak_units = (header_bytes * 2).div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
        assert!(retained_units >= 2);
        assert!(peak_units > retained_units);

        // Larger 8 KiB payload where `retained_header + chunk0` requires more units than either alone.
        let chunk_payload = pseudo_random_bytes(8192, 9292);
        let chunk_encoded = base_codec.encrypt(&ctx, &chunk_payload).await.unwrap();
        let chunk_info = inspect_envelope(&chunk_encoded).unwrap();
        let chunk0_bytes = chunk_info.chunks[0].ciphertext_bytes as usize;
        let combined_units = header_bytes
            .saturating_add(chunk0_bytes)
            .div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
        let chunk0_units = chunk0_bytes.div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
        assert!(combined_units > chunk0_units && combined_units > retained_units);

        let store = Arc::new(GatedRecordingHeaderStore::new());
        let small_path = ::object_store::path::Path::from("large-hdr-small");
        let chunk_path = ::object_store::path::Path::from("large-hdr-chunk");
        store.put(&small_path, small_encoded.into()).await.unwrap();
        store.put(&chunk_path, chunk_encoded.into()).await.unwrap();

        // Case 1: budget below single header rejects after initial 4 KiB probe without extension read.
        {
            let mut codec = EnvelopeCodec::new(large_keys.clone());
            codec.range_cipher_buffer_unit_limit = retained_units - 1;
            codec.range_cipher_buffer_units = Arc::new(Semaphore::new(retained_units - 1));
            store.reset();

            let err = codec
                .open_plaintext_ranges(
                    &ctx,
                    store.as_ref(),
                    &small_path,
                    std::slice::from_ref(&(0..64)),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::Capacity(ref msg) if msg == "decryption range buffer"),
                "expected buffer Capacity error, got {err:?}"
            );
            assert_eq!(
                *store.get_opts_ranges.lock(),
                vec![0..HEADER_PREFIX_FAST_BYTES]
            );
            assert_eq!(
                store
                    .get_ranges_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                0
            );
            assert_eq!(
                codec.range_cipher_buffer_units.available_permits(),
                retained_units - 1
            );
        }

        // Case 2: budget >= header and < 2x peak forces 0..header_bytes refetch & holds exact permits mid-flight.
        {
            let mut codec = EnvelopeCodec::new(large_keys.clone());
            codec.range_cipher_buffer_unit_limit = retained_units;
            codec.range_cipher_buffer_units = Arc::new(Semaphore::new(retained_units));
            let codec = Arc::new(codec);
            store.reset();
            store
                .gate_get_opts_call
                .store(2, std::sync::atomic::Ordering::SeqCst);

            let task = tokio::spawn({
                let codec = Arc::clone(&codec);
                let store = Arc::clone(&store);
                let path = small_path.clone();
                let ctx = ctx.clone();
                async move {
                    codec
                        .open_plaintext_ranges(
                            &ctx,
                            store.as_ref(),
                            &path,
                            std::slice::from_ref(&(0..64)),
                        )
                        .await
                }
            });
            tokio::time::timeout(Duration::from_secs(5), store.gated_started.notified())
                .await
                .expect("constrained refetch reached 2nd get_opts");
            assert_eq!(
                *store.get_opts_ranges.lock(),
                vec![0..HEADER_PREFIX_FAST_BYTES, 0..header_bytes as u64]
            );
            assert_eq!(
                codec.range_cipher_buffer_units.available_permits(),
                0,
                "single-buffer refetch must reserve full retained_units while active"
            );
            store.release_gated.notify_one();
            let slices = task.await.unwrap().unwrap();
            assert_eq!(slices[0].as_ref(), &small_payload[0..64]);
            assert_eq!(
                codec.range_cipher_buffer_units.available_permits(),
                retained_units
            );
        }

        // Case 3: budget >= 2x peak takes fast tail extension (HEADER_PREFIX_FAST_BYTES..header_bytes).
        {
            let mut codec = EnvelopeCodec::new(large_keys.clone());
            codec.range_cipher_buffer_unit_limit = peak_units;
            codec.range_cipher_buffer_units = Arc::new(Semaphore::new(peak_units));
            let codec = Arc::new(codec);
            store.reset();
            store
                .gate_get_opts_call
                .store(2, std::sync::atomic::Ordering::SeqCst);

            let task = tokio::spawn({
                let codec = Arc::clone(&codec);
                let store = Arc::clone(&store);
                let path = small_path.clone();
                let ctx = ctx.clone();
                async move {
                    codec
                        .open_plaintext_ranges(
                            &ctx,
                            store.as_ref(),
                            &path,
                            std::slice::from_ref(&(0..64)),
                        )
                        .await
                }
            });
            tokio::time::timeout(Duration::from_secs(5), store.gated_started.notified())
                .await
                .expect("fast extension reached 2nd get_opts");
            assert_eq!(
                *store.get_opts_ranges.lock(),
                vec![
                    0..HEADER_PREFIX_FAST_BYTES,
                    HEADER_PREFIX_FAST_BYTES..header_bytes as u64
                ]
            );
            assert_eq!(
                codec.range_cipher_buffer_units.available_permits(),
                0,
                "fast extension must reserve full peak_units while assembling header"
            );
            store.release_gated.notify_one();
            let slices = task.await.unwrap().unwrap();
            assert_eq!(slices[0].as_ref(), &small_payload[0..64]);
            assert_eq!(
                codec.range_cipher_buffer_units.available_permits(),
                peak_units
            );
        }

        // Case 4: combined retained header + chunk0 accounting fails below combined_units and holds
        // full combined_units across get_ranges when admitted.
        {
            let mut tight = EnvelopeCodec::new(large_keys.clone());
            tight.range_cipher_buffer_unit_limit = combined_units - 1;
            tight.range_cipher_buffer_units = Arc::new(Semaphore::new(combined_units - 1));
            store.reset();

            let err = tight
                .open_plaintext_ranges(
                    &ctx,
                    store.as_ref(),
                    &chunk_path,
                    std::slice::from_ref(&(0..64)),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::Capacity(ref msg) if msg == "decryption range buffer"),
                "below retained_header + chunk0 budget must reject before chunk I/O, got {err:?}"
            );
            assert_eq!(
                store
                    .get_ranges_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                0
            );
            assert_eq!(
                tight.range_cipher_buffer_units.available_permits(),
                combined_units - 1
            );

            let mut exact = EnvelopeCodec::new(large_keys);
            exact.range_cipher_buffer_unit_limit = combined_units;
            exact.range_cipher_buffer_units = Arc::new(Semaphore::new(combined_units));
            let exact = Arc::new(exact);
            store.reset();
            store
                .gate_get_ranges_call
                .store(1, std::sync::atomic::Ordering::SeqCst);

            let task = tokio::spawn({
                let exact = Arc::clone(&exact);
                let store = Arc::clone(&store);
                let path = chunk_path.clone();
                let ctx = ctx.clone();
                async move {
                    exact
                        .open_plaintext_ranges(
                            &ctx,
                            store.as_ref(),
                            &path,
                            std::slice::from_ref(&(0..64)),
                        )
                        .await
                }
            });
            tokio::time::timeout(Duration::from_secs(5), store.gated_started.notified())
                .await
                .expect("chunk fetch started under combined_units");
            assert_eq!(
                exact.range_cipher_buffer_units.available_permits(),
                0,
                "retained header and chunk0 fetch must both be reserved during get_ranges"
            );
            store.release_gated.notify_one();
            let slices = task.await.unwrap().unwrap();
            assert_eq!(slices[0].as_ref(), &chunk_payload[0..64]);
            assert_eq!(
                exact.range_cipher_buffer_units.available_permits(),
                combined_units
            );
        }
    }

    #[tokio::test]
    async fn header_reads_reject_oversized_responses_before_buffering_past_bound() {
        use ::object_store::{
            GetOptions, GetRange, GetResult, GetResultPayload, MultipartUpload, ObjectMeta,
            ObjectStoreExt as _, PutMultipartOptions, PutOptions, PutPayload, PutResult,
        };
        use futures::StreamExt as _;

        #[derive(Clone, Copy, Debug)]
        enum OversizeStage {
            PrefixRangeMetadata,
            PrefixStreamBody,
            ExtensionTailBody,
            FullRefetchBody,
        }

        #[derive(Debug)]
        struct AdversarialHeaderStore {
            inner: ::object_store::memory::InMemory,
            stage: OversizeStage,
            get_opts_calls: std::sync::atomic::AtomicUsize,
            third_chunk_polled: Arc<std::sync::atomic::AtomicBool>,
        }

        impl std::fmt::Display for AdversarialHeaderStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("AdversarialHeaderStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for AdversarialHeaderStore {
            async fn put_opts(
                &self,
                location: &::object_store::path::Path,
                payload: PutPayload,
                opts: PutOptions,
            ) -> ::object_store::Result<PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &::object_store::path::Path,
                opts: PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                options: GetOptions,
            ) -> ::object_store::Result<GetResult> {
                let requested = match options.range.clone() {
                    Some(GetRange::Bounded(r)) => r,
                    _ => return self.inner.get_opts(location, options).await,
                };
                let call = self
                    .get_opts_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                    + 1;
                let base = self.inner.get_opts(location, options).await?;
                let trigger = match (self.stage, call) {
                    (OversizeStage::PrefixRangeMetadata, 1) => {
                        let meta = base.meta.clone();
                        let inflated_range = 0..(requested.end + 64);
                        return Ok(GetResult {
                            payload: GetResultPayload::Stream(
                                futures::stream::iter(Vec::new()).boxed(),
                            ),
                            meta,
                            range: inflated_range,
                            attributes: Default::default(),
                            extensions: Default::default(),
                        });
                    }
                    (OversizeStage::PrefixStreamBody, 1)
                    | (OversizeStage::ExtensionTailBody, 2)
                    | (OversizeStage::FullRefetchBody, 2) => true,
                    _ => false,
                };
                if !trigger {
                    return Ok(base);
                }
                let meta: ObjectMeta = base.meta.clone();
                let valid = base.bytes().await?;
                let first = valid.clone();
                let overshoot = Bytes::from(vec![0xEEu8; 64]);
                let third_polled = Arc::clone(&self.third_chunk_polled);
                // Stream exact requested bytes, then an overshoot chunk exceeding the bound;
                // collect_bounded_get_result must reject on chunk 2 and never poll chunk 3.
                let stream = futures::stream::iter([Ok(first), Ok(overshoot)])
                    .chain(futures::stream::once(async move {
                        third_polled.store(true, std::sync::atomic::Ordering::SeqCst);
                        Ok(Bytes::from(vec![0xFFu8; 64]))
                    }))
                    .boxed();
                Ok(GetResult {
                    payload: GetResultPayload::Stream(stream),
                    meta,
                    range: requested,
                    attributes: Default::default(),
                    extensions: Default::default(),
                })
            }

            async fn get_ranges(
                &self,
                location: &::object_store::path::Path,
                ranges: &[Range<u64>],
            ) -> ::object_store::Result<Vec<Bytes>> {
                self.inner.get_ranges(location, ranges).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::ObjectMeta>,
            > {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<::object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::RenameOptions,
            ) -> ::object_store::Result<()> {
                self.inner.rename_opts(from, to, options).await
            }
        }

        let large_keys = Arc::new(LargeWrappedKeyManager {
            inner: LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([37; 32]))
                .unwrap(),
            pad_bytes: 4500,
        });
        let base_codec = EnvelopeCodec::new(large_keys.clone());
        let ctx = range_test_context();
        let payload = pseudo_random_bytes(512, 9393);
        let encoded = base_codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        let header_bytes = info.header_bytes as usize;
        let retained_units = header_bytes.div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
        let peak_units = (header_bytes * 2).div_ceil(RANGE_CIPHER_BUFFER_UNIT_BYTES);
        let path = ::object_store::path::Path::from("adversarial-hdr");

        for (name, stage, unit_limit) in [
            (
                "prefix range metadata overflow",
                OversizeStage::PrefixRangeMetadata,
                peak_units,
            ),
            (
                "prefix stream overshoot",
                OversizeStage::PrefixStreamBody,
                peak_units,
            ),
            (
                "extension tail stream overshoot",
                OversizeStage::ExtensionTailBody,
                peak_units,
            ),
            (
                "full refetch stream overshoot",
                OversizeStage::FullRefetchBody,
                retained_units,
            ),
        ] {
            let store = AdversarialHeaderStore {
                inner: ::object_store::memory::InMemory::new(),
                stage,
                get_opts_calls: std::sync::atomic::AtomicUsize::new(0),
                third_chunk_polled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            };
            store.put(&path, encoded.clone().into()).await.unwrap();
            let mut codec = EnvelopeCodec::new(large_keys.clone());
            codec.range_cipher_buffer_unit_limit = unit_limit;
            codec.range_cipher_buffer_units = Arc::new(Semaphore::new(unit_limit));

            let err = codec
                .open_plaintext_ranges(&ctx, &store, &path, std::slice::from_ref(&(0..64)))
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::Corrupt(_)),
                "{name}: expected Corrupt for oversized response, got {err:?}"
            );
            assert!(
                !store
                    .third_chunk_polled
                    .load(std::sync::atomic::Ordering::SeqCst),
                "{name}: oversized response must abort stream before polling trailing chunks"
            );
            assert_eq!(
                codec.range_cipher_buffer_units.available_permits(),
                unit_limit,
                "{name}: leaked range buffer permits"
            );
        }
    }

    #[tokio::test]
    async fn post_decrypt_cache_transition_retains_permits_across_gate_and_cancellation() {
        use ::object_store::ObjectStoreExt as _;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([41; 32])).unwrap(),
        );
        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 256, 9494);
        let scoped = scoped_context("tenant", "index", "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };
        let other = scoped_context("tenant", "index", "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb");
        let other_ctx = KeyContext {
            index: other.index.clone(),
            object_key: other.object_key.clone(),
        };

        let store = Arc::new(GatedRangeStore::new());
        let prep_codec = EnvelopeCodec::new(keys.clone());
        let e1 = prep_codec.encrypt(&key_ctx, &payload).await.unwrap();
        let i1 = inspect_envelope(&e1).unwrap();
        let t1 = VerifiedRangeTarget {
            expected_bytes: e1.len() as u64,
            expected_header_sha256: Some(Sha256::digest(&e1[..i1.header_bytes as usize]).into()),
        };
        let e2 = prep_codec.encrypt(&other_ctx, &payload).await.unwrap();
        let i2 = inspect_envelope(&e2).unwrap();
        let t2 = VerifiedRangeTarget {
            expected_bytes: e2.len() as u64,
            expected_header_sha256: Some(Sha256::digest(&e2[..i2.header_bytes as usize]).into()),
        };
        let p1 = ::object_store::path::Path::from(scoped.object_key.as_str());
        let p2 = ::object_store::path::Path::from(other.object_key.as_str());
        store.put(&p1, e1.into()).await.unwrap();
        store.put(&p2, e2.into()).await.unwrap();

        // Sub-case A: exact prefix budget (72 KiB) holds permits across worker completion while
        // paused at post_decrypt_before_cache_gate, blocks competing reads, and skips cache copy.
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let exact_budget = HEADER_PLUS_CHUNK0_PREFETCH_BYTES as usize;
        let codec = Arc::new({
            let mut c = EnvelopeCodec::new(keys.clone())
                .with_max_in_flight_range_cipher_bytes(exact_budget);
            c.post_decrypt_before_cache_gate = Some((entered.clone(), release.clone()));
            c
        });
        let exact_units = codec.range_cipher_buffer_unit_limit;
        let range = (CHUNK_BYTES / 2)..(CHUNK_BYTES / 2 + 64);

        let task = tokio::spawn({
            let codec = Arc::clone(&codec);
            let store = Arc::clone(&store);
            let scoped = scoped.clone();
            let p1 = p1.clone();
            let range = range.clone();
            async move {
                codec
                    .open_plaintext_ranges_verified(
                        &scoped,
                        store.as_ref(),
                        &p1,
                        &t1,
                        std::slice::from_ref(&range),
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("reached post-decrypt gate before cache transition");
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            0,
            "retained header & prefix permits must stay held until cache detachment completes"
        );
        let calls_before = store
            .get_opts_calls
            .load(std::sync::atomic::Ordering::SeqCst);
        let competing_err = codec
            .open_plaintext_ranges_verified(
                &other,
                store.as_ref(),
                &p2,
                &t2,
                std::slice::from_ref(&range),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(competing_err, Error::Capacity(ref msg) if msg == "decryption range buffer"),
            "competing read while paused before cache detach must fail with Capacity, got {competing_err:?}"
        );
        assert_eq!(
            store
                .get_opts_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            calls_before
        );
        release.notify_one();
        let res = task.await.unwrap().unwrap();
        assert_eq!(res[0].as_ref(), &payload[range.clone()]);
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            exact_units
        );

        // Sub-case B: async cancellation while paused before cache transition recovers all permits.
        let abort_task = tokio::spawn({
            let codec = Arc::clone(&codec);
            let store = Arc::clone(&store);
            let scoped = scoped.clone();
            let p1 = p1.clone();
            let range = range.clone();
            async move {
                codec
                    .open_plaintext_ranges_verified(
                        &scoped,
                        store.as_ref(),
                        &p1,
                        &t1,
                        std::slice::from_ref(&range),
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("reached post-decrypt gate before cancellation");
        assert_eq!(codec.range_cipher_buffer_units.available_permits(), 0);
        abort_task.abort();
        let _ = abort_task.await;
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            exact_units
        );

        // Sub-case C: 1 extra unit allows detached header caching and cache hits on repeat reads.
        let roomy_codec = Arc::new(
            EnvelopeCodec::new(keys).with_max_in_flight_range_cipher_bytes(
                HEADER_PLUS_CHUNK0_PREFETCH_BYTES as usize + RANGE_CIPHER_BUFFER_UNIT_BYTES,
            ),
        );
        store
            .get_opts_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);
        let cold = roomy_codec
            .open_plaintext_ranges_verified(
                &scoped,
                store.as_ref(),
                &p1,
                &t1,
                std::slice::from_ref(&range),
            )
            .await
            .unwrap();
        assert_eq!(cold[0].as_ref(), &payload[range.clone()]);
        assert_eq!(
            store
                .get_opts_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert_eq!(
            roomy_codec.range_cipher_buffer_units.available_permits(),
            roomy_codec.range_cipher_buffer_unit_limit
        );
        let warm = roomy_codec
            .open_plaintext_ranges_verified(
                &scoped,
                store.as_ref(),
                &p1,
                &t1,
                std::slice::from_ref(&range),
            )
            .await
            .unwrap();
        assert_eq!(warm[0].as_ref(), &payload[range]);
        assert_eq!(
            store
                .get_opts_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1,
            "detached header must be cached when extra buffer unit fits"
        );
    }

    #[tokio::test]
    async fn header_collector_bounds_fragmented_understated_range_and_normalizes_oversized_backing()
    {
        use ::object_store::{GetResult, GetResultPayload, ObjectMeta};
        use futures::StreamExt as _;

        let deadline = tokio::time::Instant::now() + DECRYPT_DEADLINE;
        let path = ::object_store::path::Path::from("collector-bounds");

        // 1. Fragmented understated range: declared 0..4096 but streamed chunks total 4096 + 64
        // (even though max_bytes is 72 KiB), must fail closed on chunk 2 before buffering.
        let third_polled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fragmented_stream = futures::stream::iter([
            Ok(Bytes::from(vec![0x11u8; 4096])),
            Ok(Bytes::from(vec![0x22u8; 64])),
        ])
        .chain(futures::stream::once({
            let third_polled = Arc::clone(&third_polled);
            async move {
                third_polled.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(Bytes::from(vec![0x33u8; 64]))
            }
        }))
        .boxed();
        let fragmented_res = GetResult {
            payload: GetResultPayload::Stream(fragmented_stream),
            meta: ObjectMeta {
                location: path.clone(),
                last_modified: Default::default(),
                size: 8192,
                e_tag: None,
                version: None,
            },
            range: 0..4096,
            attributes: Default::default(),
            extensions: Default::default(),
        };
        let err = collect_bounded_get_result(
            fragmented_res,
            0,
            HEADER_PLUS_CHUNK0_PREFETCH_BYTES as usize,
            "fragmented understated test",
            deadline,
        )
        .await
        .map_err(ClassifiedRangeError::into_error)
        .unwrap_err();
        assert!(matches!(err, Error::Corrupt(_)), "got {err:?}");
        assert!(!third_polled.load(std::sync::atomic::Ordering::SeqCst));

        // 2. Single chunk sliced out of a much larger backing allocation must be normalized so the
        // large backing Bytes buffer does not stay pinned by a small header slice.
        let large_backing = Bytes::from(vec![0x5Au8; 256 * 1024]);
        let backing_start = large_backing.as_ptr() as usize;
        let backing_end = backing_start + large_backing.len();
        let sliced_chunk = large_backing.slice(1024..5120);
        let single_res = GetResult {
            payload: GetResultPayload::Stream(
                futures::stream::once(async move { Ok(sliced_chunk) }).boxed(),
            ),
            meta: ObjectMeta {
                location: path,
                last_modified: Default::default(),
                size: 8192,
                e_tag: None,
                version: None,
            },
            range: 0..4096,
            attributes: Default::default(),
            extensions: Default::default(),
        };
        let normalized = collect_bounded_get_result(
            single_res,
            0,
            4096,
            "oversized backing slice test",
            deadline,
        )
        .await
        .unwrap();
        assert_eq!(normalized.len(), 4096);
        let norm_ptr = normalized.as_ptr() as usize;
        assert!(
            !(backing_start..backing_end).contains(&norm_ptr),
            "collector must normalize single slice out of larger backing allocation"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn header_collector_terminates_immediately_ready_empty_chunk_stream() {
        use ::object_store::{
            GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
            PutMultipartOptions, PutOptions, PutPayload, PutResult,
        };
        use futures::StreamExt as _;

        #[derive(Debug)]
        struct EmptyChunkStore;

        impl std::fmt::Display for EmptyChunkStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("EmptyChunkStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for EmptyChunkStore {
            async fn put_opts(
                &self,
                _: &::object_store::path::Path,
                _: PutPayload,
                _: PutOptions,
            ) -> ::object_store::Result<PutResult> {
                unreachable!()
            }

            async fn put_multipart_opts(
                &self,
                _: &::object_store::path::Path,
                _: PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn MultipartUpload>> {
                unreachable!()
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                _: GetOptions,
            ) -> ::object_store::Result<GetResult> {
                let empty_stream = futures::stream::repeat_with(|| Ok(Bytes::new())).boxed();
                Ok(GetResult {
                    payload: GetResultPayload::Stream(empty_stream),
                    meta: ObjectMeta {
                        location: location.clone(),
                        last_modified: Default::default(),
                        size: 8192,
                        e_tag: None,
                        version: None,
                    },
                    range: 0..4096,
                    attributes: Default::default(),
                    extensions: Default::default(),
                })
            }

            async fn get_ranges(
                &self,
                _: &::object_store::path::Path,
                _: &[Range<u64>],
            ) -> ::object_store::Result<Vec<Bytes>> {
                unreachable!()
            }

            fn delete_stream(
                &self,
                _: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                unreachable!()
            }

            fn list(
                &self,
                _: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<'static, ::object_store::Result<ObjectMeta>>
            {
                unreachable!()
            }

            async fn list_with_delimiter(
                &self,
                _: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<ListResult> {
                unreachable!()
            }

            async fn copy_opts(
                &self,
                _: &::object_store::path::Path,
                _: &::object_store::path::Path,
                _: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                unreachable!()
            }

            async fn rename_opts(
                &self,
                _: &::object_store::path::Path,
                _: &::object_store::path::Path,
                _: ::object_store::RenameOptions,
            ) -> ::object_store::Result<()> {
                unreachable!()
            }
        }

        let path = ::object_store::path::Path::from("empty-stream");
        let polls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let guarded_stream = futures::stream::poll_fn({
            let polls = Arc::clone(&polls);
            move |_cx| {
                let count = polls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                assert!(count <= 1024, "empty chunk stream exceeded poll guard");
                std::task::Poll::Ready(Some(Ok(Bytes::new())))
            }
        })
        .boxed();
        let expired_res = GetResult {
            payload: GetResultPayload::Stream(guarded_stream),
            meta: ObjectMeta {
                location: path.clone(),
                last_modified: Default::default(),
                size: 8192,
                e_tag: None,
                version: None,
            },
            range: 0..4096,
            attributes: Default::default(),
            extensions: Default::default(),
        };
        let expired_err = collect_bounded_get_result(
            expired_res,
            0,
            4096,
            "expired empty stream",
            tokio::time::Instant::now(),
        )
        .await
        .map_err(ClassifiedRangeError::into_error)
        .unwrap_err();
        assert!(
            matches!(expired_err, Error::Dependency(_)),
            "{expired_err:?}"
        );
        assert_eq!(polls.load(std::sync::atomic::Ordering::SeqCst), 0);

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([43; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys).with_max_in_flight_range_cipher_bytes(16 * 1024);
        let err = codec
            .open_plaintext_ranges(
                &range_test_context(),
                &EmptyChunkStore,
                &path,
                std::slice::from_ref(&(0..64)),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Dependency(_)), "{err:?}");
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );
    }

    struct TrackedBackingOwner {
        buf: Vec<u8>,
        dropped: Arc<std::sync::atomic::AtomicBool>,
        permits_at_drop: Option<(Arc<Semaphore>, Arc<std::sync::atomic::AtomicUsize>)>,
    }

    impl AsRef<[u8]> for TrackedBackingOwner {
        fn as_ref(&self) -> &[u8] {
            &self.buf
        }
    }

    impl Drop for TrackedBackingOwner {
        fn drop(&mut self) {
            if let Some((sem, observed)) = &self.permits_at_drop {
                observed.store(sem.available_permits(), std::sync::atomic::Ordering::SeqCst);
            }
            self.dropped
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn short_header_eof_before_declared_range_is_rejected_without_caching() {
        use ::object_store::{
            GetOptions, GetResult, GetResultPayload, MultipartUpload, ObjectStoreExt as _,
            PutMultipartOptions, PutOptions, PutPayload, PutResult,
        };
        use futures::StreamExt as _;

        #[derive(Debug)]
        struct ShortEofHeaderStore {
            inner: ::object_store::memory::InMemory,
            declared_prefix_end: u64,
        }

        impl std::fmt::Display for ShortEofHeaderStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("ShortEofHeaderStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for ShortEofHeaderStore {
            async fn put_opts(
                &self,
                location: &::object_store::path::Path,
                payload: PutPayload,
                opts: PutOptions,
            ) -> ::object_store::Result<PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &::object_store::path::Path,
                opts: PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                options: GetOptions,
            ) -> ::object_store::Result<GetResult> {
                let base = self.inner.get_opts(location, options).await?;
                let meta = base.meta.clone();
                let full = base.bytes().await?;
                let header_bytes = peek_envelope_header_bytes(&full).unwrap();
                let short_header = full.slice(..header_bytes);
                Ok(GetResult {
                    payload: GetResultPayload::Stream(
                        futures::stream::once(async move { Ok(short_header) }).boxed(),
                    ),
                    meta,
                    range: 0..self.declared_prefix_end,
                    attributes: Default::default(),
                    extensions: Default::default(),
                })
            }

            async fn get_ranges(
                &self,
                location: &::object_store::path::Path,
                ranges: &[Range<u64>],
            ) -> ::object_store::Result<Vec<Bytes>> {
                self.inner.get_ranges(location, ranges).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::ObjectMeta>,
            > {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<::object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::RenameOptions,
            ) -> ::object_store::Result<()> {
                self.inner.rename_opts(from, to, options).await
            }
        }

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([53; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let scoped = scoped_context("tenant", "index", "cccccccc-cccc-4ccc-8ccc-cccccccccccc");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };
        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 256, 9595);
        let encoded = codec.encrypt(&key_ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        let target = VerifiedRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_header_sha256: Some(
                Sha256::digest(&encoded[..info.header_bytes as usize]).into(),
            ),
        };

        let store = ShortEofHeaderStore {
            inner: ::object_store::memory::InMemory::new(),
            declared_prefix_end: HEADER_PLUS_CHUNK0_PREFETCH_BYTES,
        };
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();

        let err = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &target,
                std::slice::from_ref(&(0..64)),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(_)),
            "short EOF before declared range end must be rejected, got {err:?}"
        );
        let cache_key = VerifiedHeaderCacheKey {
            tenant: scoped.index.tenant.clone(),
            index: scoped.index.index.clone(),
            object_key: scoped.object_key.clone(),
            expected_bytes: target.expected_bytes,
        };
        assert!(codec.verified_header_cache.get(&cache_key).0.is_none());
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );
    }

    #[tokio::test]
    async fn physical_chunk_reads_normalize_oversized_backings_across_all_strategies_and_default_get_ranges()
     {
        use ::object_store::{
            GetOptions, GetRange, GetResult, GetResultPayload, MultipartUpload, ObjectMeta,
            ObjectStoreExt as _, PutMultipartOptions, PutOptions, PutPayload, PutResult,
        };
        use futures::StreamExt as _;

        #[derive(Debug)]
        struct OversizedBackingRangeStore {
            inner: ::object_store::memory::InMemory,
            dropped_flags: parking_lot::Mutex<Vec<Arc<std::sync::atomic::AtomicBool>>>,
        }

        impl OversizedBackingRangeStore {
            fn new() -> Self {
                Self {
                    inner: ::object_store::memory::InMemory::new(),
                    dropped_flags: parking_lot::Mutex::new(Vec::new()),
                }
            }

            fn all_source_backings_dropped(&self) -> bool {
                self.dropped_flags
                    .lock()
                    .iter()
                    .all(|flag| flag.load(std::sync::atomic::Ordering::SeqCst))
            }
        }

        impl std::fmt::Display for OversizedBackingRangeStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("OversizedBackingRangeStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for OversizedBackingRangeStore {
            async fn put_opts(
                &self,
                location: &::object_store::path::Path,
                payload: PutPayload,
                opts: PutOptions,
            ) -> ::object_store::Result<PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &::object_store::path::Path,
                opts: PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                options: GetOptions,
            ) -> ::object_store::Result<GetResult> {
                self.inner.get_opts(location, options).await
            }

            async fn get_ranges(
                &self,
                location: &::object_store::path::Path,
                ranges: &[Range<u64>],
            ) -> ::object_store::Result<Vec<Bytes>> {
                let raw = self.inner.get_ranges(location, ranges).await?;
                let mut out = Vec::with_capacity(raw.len());
                for slice in raw {
                    let mut large = vec![0xAAu8; 256 * 1024];
                    let len = slice.len();
                    large[1024..(1024 + len)].copy_from_slice(&slice);
                    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
                    self.dropped_flags.lock().push(Arc::clone(&dropped));
                    let owner = Bytes::from_owner(TrackedBackingOwner {
                        buf: large,
                        dropped,
                        permits_at_drop: None,
                    });
                    out.push(owner.slice(1024..(1024 + len)));
                }
                Ok(out)
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::ObjectMeta>,
            > {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<::object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::RenameOptions,
            ) -> ::object_store::Result<()> {
                self.inner.rename_opts(from, to, options).await
            }
        }

        #[derive(Debug)]
        struct FragmentedDefaultGetRangesOvershootStore {
            inner: ::object_store::memory::InMemory,
        }

        impl std::fmt::Display for FragmentedDefaultGetRangesOvershootStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("FragmentedDefaultGetRangesOvershootStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for FragmentedDefaultGetRangesOvershootStore {
            async fn put_opts(
                &self,
                location: &::object_store::path::Path,
                payload: PutPayload,
                opts: PutOptions,
            ) -> ::object_store::Result<PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &::object_store::path::Path,
                opts: PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                options: GetOptions,
            ) -> ::object_store::Result<GetResult> {
                let is_header_probe = matches!(
                    options.range,
                    Some(GetRange::Bounded(ref r)) if r == &(0..HEADER_PREFIX_FAST_BYTES)
                );
                let base = self.inner.get_opts(location, options).await?;
                if is_header_probe {
                    return Ok(base);
                }
                let meta: ObjectMeta = base.meta.clone();
                let range = base.range.clone();
                let valid = base.bytes().await?;
                let mut oversized = vec![0xCDu8; valid.len() + 64];
                oversized[..valid.len()].copy_from_slice(&valid);
                let backing = Bytes::from(oversized);
                let exact_slice = backing.slice(..valid.len());
                drop(backing);
                Ok(GetResult {
                    payload: GetResultPayload::Stream(
                        futures::stream::iter([Ok(exact_slice)]).boxed(),
                    ),
                    meta,
                    range,
                    attributes: Default::default(),
                    extensions: Default::default(),
                })
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::ObjectMeta>,
            > {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<::object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::RenameOptions,
            ) -> ::object_store::Result<()> {
                self.inner.rename_opts(from, to, options).await
            }
        }

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([59; 32])).unwrap(),
        );
        let ctx = range_test_context();
        let payload = pseudo_random_bytes(CHUNK_BYTES * 3 + 256, 9696);
        let prep = EnvelopeCodec::new(keys.clone());
        let encoded = prep.encrypt(&ctx, &payload).await.unwrap();
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        let query_ranges = [
            128..192,
            (CHUNK_BYTES as u64 * 2 + 16)..(CHUNK_BYTES as u64 * 2 + 80),
        ];

        for strategy in [
            PhysicalReadStrategy::Ranges,
            PhysicalReadStrategy::MergedSpans,
            PhysicalReadStrategy::FullObject,
        ] {
            let store = Arc::new(OversizedBackingRangeStore::new());
            store.put(&path, encoded.clone().into()).await.unwrap();
            let codec = Arc::new(
                EnvelopeCodec::new(keys.clone())
                    .with_physical_read_policy(PhysicalReadPolicy::Force(strategy))
                    .with_operation_limit(1)
                    .with_encryption_cpu_wait(Duration::from_secs(5))
                    .with_max_in_flight_range_cipher_bytes(1024 * 1024),
            );
            let op_permit = codec.operations.clone().try_acquire_owned().unwrap();
            let query_ranges_owned = query_ranges.clone();
            let task = tokio::spawn({
                let codec = Arc::clone(&codec);
                let store = Arc::clone(&store);
                let path = path.clone();
                let ctx = ctx.clone();
                async move {
                    codec
                        .open_plaintext_ranges(&ctx, store.as_ref(), &path, &query_ranges_owned)
                        .await
                }
            });
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    if !store.dropped_flags.lock().is_empty() && store.all_source_backings_dropped()
                    {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("source backings dropped before decrypt admission");
            drop(op_permit);
            let slices = task.await.unwrap().unwrap();
            assert_eq!(slices[0].as_ref(), &payload[128..192]);
            assert_eq!(
                slices[1].as_ref(),
                &payload[(CHUNK_BYTES * 2 + 16)..(CHUNK_BYTES * 2 + 80)]
            );
            assert_eq!(
                codec.range_cipher_buffer_units.available_permits(),
                codec.range_cipher_buffer_unit_limit
            );
        }

        let fragmented_store = FragmentedDefaultGetRangesOvershootStore {
            inner: ::object_store::memory::InMemory::new(),
        };
        fragmented_store.put(&path, encoded.into()).await.unwrap();
        // With headroom: default get_ranges() shared/oversized backing is normalized and dropped
        // before operations admission.
        let norm_codec = EnvelopeCodec::new(keys.clone())
            .with_operation_limit(1)
            .with_max_in_flight_range_cipher_bytes(1024 * 1024);
        let _op_occupied = norm_codec.operations.clone().try_acquire_owned().unwrap();
        let err = norm_codec
            .open_plaintext_ranges(&ctx, &fragmented_store, &path, &query_ranges)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(ref msg) if msg == "decryption operations"),
            "normalized fragmented default get_ranges proceeds cleanly to operations admission, got {err:?}"
        );
        assert_eq!(
            norm_codec.range_cipher_buffer_units.available_permits(),
            norm_codec.range_cipher_buffer_unit_limit
        );
        drop(_op_occupied);
        let ok = norm_codec
            .open_plaintext_ranges(&ctx, &fragmented_store, &path, &query_ranges)
            .await
            .unwrap();
        assert_eq!(ok[0].as_ref(), &payload[128..192]);
        assert_eq!(
            norm_codec.range_cipher_buffer_units.available_permits(),
            norm_codec.range_cipher_buffer_unit_limit
        );

        // Without extra normalization headroom (256 KiB budget leaves ~64 KiB < ~128 KiB copy),
        // default get_ranges() shared backing rejects with range buffer Capacity before op wait.
        let tight_norm_codec = EnvelopeCodec::new(keys)
            .with_operation_limit(1)
            .with_max_in_flight_range_cipher_bytes(256 * 1024);
        let _tight_op_occupied = tight_norm_codec
            .operations
            .clone()
            .try_acquire_owned()
            .unwrap();
        let tight_err = tight_norm_codec
            .open_plaintext_ranges(&ctx, &fragmented_store, &path, &query_ranges)
            .await
            .unwrap_err();
        assert!(
            matches!(tight_err, Error::Capacity(ref msg) if msg == "decryption range buffer"),
            "exhausted normalization headroom on default get_ranges must reject before op wait, got {tight_err:?}"
        );
        assert_eq!(
            tight_norm_codec
                .range_cipher_buffer_units
                .available_permits(),
            tight_norm_codec.range_cipher_buffer_unit_limit
        );
    }

    #[tokio::test]
    async fn pre_worker_cancellation_drops_ciphertext_buffers_before_releasing_permits() {
        use ::object_store::ObjectStoreExt as _;

        {
            let sem = Arc::new(Semaphore::new(2));
            let p1 = sem.clone().try_acquire_owned().unwrap();
            let p2 = sem.clone().try_acquire_owned().unwrap();
            let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let permits_seen_during_drop =
                Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
            let buf = Bytes::from_owner(TrackedBackingOwner {
                buf: vec![0x7Au8; 1024],
                dropped: Arc::clone(&dropped),
                permits_at_drop: Some((Arc::clone(&sem), Arc::clone(&permits_seen_during_drop))),
            });
            let mut fetched_map = BTreeMap::new();
            fetched_map.insert(0usize, buf);
            let active = ActiveCiphertextBuffers {
                header_bytes: Bytes::from_static(b"hdr"),
                fetched_map,
                _prefix_permit: Some(p1),
                _cipher_buf_permit: Some(p2),
            };
            drop(active);
            assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
            assert_eq!(
                permits_seen_during_drop.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "ciphertext backing must drop while permits are still held"
            );
            assert_eq!(sem.available_permits(), 2);
        }

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([63; 32])).unwrap(),
        );
        let codec = Arc::new(
            EnvelopeCodec::new(keys)
                .with_operation_limit(1)
                .with_encryption_cpu_wait(Duration::from_secs(5))
                .with_max_in_flight_range_cipher_bytes(256 * 1024),
        );
        let ctx = range_test_context();
        let payload = pseudo_random_bytes(CHUNK_BYTES + 256, 9797);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let store = Arc::new(GatedRangeStore::new());
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();

        let total_units = codec.range_cipher_buffer_unit_limit;
        let op_permit = codec.operations.clone().try_acquire_owned().unwrap();
        let task = tokio::spawn({
            let codec = Arc::clone(&codec);
            let store = Arc::clone(&store);
            let path = path.clone();
            let ctx = ctx.clone();
            async move {
                codec
                    .open_plaintext_ranges(
                        &ctx,
                        store.as_ref(),
                        &path,
                        std::slice::from_ref(&(0..64)),
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if codec.range_cipher_buffer_units.available_permits() < total_units {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled task acquired ciphertext buffer permits before op wait");
        task.abort();
        let _ = task.await;
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            total_units
        );
        drop(op_permit);

        let recovered = codec
            .open_plaintext_ranges(&ctx, store.as_ref(), &path, std::slice::from_ref(&(0..64)))
            .await
            .unwrap();
        assert_eq!(recovered[0].as_ref(), &payload[0..64]);
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            total_units
        );
    }

    #[test]
    fn classify_bounded_slice_rejects_uniquely_owned_oversized_suffixes() {
        let mut owned_suffix_vec = {
            let mut b = Bytes::from(vec![0xBBu8; 4096]);
            bytes::Buf::advance(&mut b, 2048);
            b
        };
        let split_off_suffix = {
            let mut bm = bytes::BytesMut::with_capacity(4096);
            bm.extend_from_slice(&[0xCCu8; 4096]);
            let suffix = bm.split_off(2048).freeze();
            drop(bm);
            suffix
        };
        let shared_holder = Bytes::from(vec![0xEEu8; 2048]);
        let shared_clone = shared_holder.clone();

        let cases: Vec<(&str, Bytes, usize, bool)> = vec![
            (
                "uniquely owned slice suffix of oversized Vec backing",
                Bytes::from(vec![0xAAu8; 4096]).slice(2048..4096),
                2048,
                false,
            ),
            (
                "uniquely owned Bytes with consumed prefix via Buf::advance",
                std::mem::take(&mut owned_suffix_vec),
                2048,
                false,
            ),
            (
                "uniquely owned BytesMut split_off suffix",
                split_off_suffix,
                2048,
                false,
            ),
            (
                "uniquely owned Vec with spare trailing capacity",
                Bytes::from({
                    let mut v = Vec::with_capacity(4096);
                    v.extend_from_slice(&[0xDDu8; 2048]);
                    v
                }),
                2048,
                false,
            ),
            ("shared multi-ref Bytes", shared_clone, 2048, false),
            (
                "static backing",
                Bytes::from_static(&[0xFFu8; 16]),
                16,
                false,
            ),
            (
                "exact tight Vec backing",
                Bytes::from(vec![0x11u8; 2048]),
                2048,
                true,
            ),
            (
                "empty slice",
                Bytes::from(vec![0x22u8; 64]).slice(64..64),
                0,
                true,
            ),
        ];

        for (case_name, buf, expected_len, expect_tight) in cases {
            let expected_content = buf.to_vec();
            let actual = classify_bounded_slice(buf, expected_len).expect(case_name);
            match (actual, expect_tight) {
                (BoundedSlice::Tight(tight), true) => {
                    assert_eq!(tight.as_ref(), expected_content.as_slice(), "{case_name}");
                }
                (BoundedSlice::NeedsCopy(src), false) => {
                    assert_eq!(src.as_ref(), expected_content.as_slice(), "{case_name}");
                }
                (BoundedSlice::Tight(_), false) => {
                    panic!("{case_name}: oversized/shared backing unexpectedly classified Tight");
                }
                (BoundedSlice::NeedsCopy(_), true) => {
                    panic!("{case_name}: tight backing unexpectedly classified NeedsCopy");
                }
            }
        }
        drop(shared_holder);
    }

    #[tokio::test]
    async fn physical_chunk_reads_normalize_uniquely_owned_oversized_suffixes() {
        use ::object_store::{
            GetOptions, GetResult, MultipartUpload, ObjectStoreExt as _, PutMultipartOptions,
            PutOptions, PutPayload, PutResult,
        };

        #[derive(Debug)]
        struct UniqueSuffixRangeStore {
            inner: ::object_store::memory::InMemory,
        }

        impl std::fmt::Display for UniqueSuffixRangeStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("UniqueSuffixRangeStore")
            }
        }

        #[async_trait]
        impl ::object_store::ObjectStore for UniqueSuffixRangeStore {
            async fn put_opts(
                &self,
                location: &::object_store::path::Path,
                payload: PutPayload,
                opts: PutOptions,
            ) -> ::object_store::Result<PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &::object_store::path::Path,
                opts: PutMultipartOptions,
            ) -> ::object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &::object_store::path::Path,
                options: GetOptions,
            ) -> ::object_store::Result<GetResult> {
                self.inner.get_opts(location, options).await
            }

            async fn get_ranges(
                &self,
                location: &::object_store::path::Path,
                ranges: &[Range<u64>],
            ) -> ::object_store::Result<Vec<Bytes>> {
                let raw = self.inner.get_ranges(location, ranges).await?;
                Ok(raw
                    .into_iter()
                    .map(|slice| {
                        let backing_len = (1024 * 1024).max(slice.len() + 4096);
                        let mut backing = vec![0x5Au8; backing_len];
                        let start = backing_len - slice.len();
                        backing[start..].copy_from_slice(&slice);
                        let suffix = Bytes::from(backing).slice(start..backing_len);
                        debug_assert!(suffix.is_unique());
                        suffix
                    })
                    .collect())
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    ::object_store::Result<::object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            > {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::ObjectMeta>,
            > {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&::object_store::path::Path>,
            ) -> ::object_store::Result<::object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::CopyOptions,
            ) -> ::object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &::object_store::path::Path,
                to: &::object_store::path::Path,
                options: ::object_store::RenameOptions,
            ) -> ::object_store::Result<()> {
                self.inner.rename_opts(from, to, options).await
            }
        }

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([65; 32])).unwrap(),
        );
        let ctx = range_test_context();
        let payload = pseudo_random_bytes(CHUNK_BYTES * 3 + 256, 9898);
        let encoded = EnvelopeCodec::new(keys.clone())
            .encrypt(&ctx, &payload)
            .await
            .unwrap();
        let store = UniqueSuffixRangeStore {
            inner: ::object_store::memory::InMemory::new(),
        };
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store.put(&path, encoded.into()).await.unwrap();
        let query_ranges = [
            128..192,
            (CHUNK_BYTES as u64 * 2 + 16)..(CHUNK_BYTES as u64 * 2 + 80),
        ];

        for strategy in [
            PhysicalReadStrategy::Ranges,
            PhysicalReadStrategy::MergedSpans,
            PhysicalReadStrategy::FullObject,
        ] {
            // Roomy budget normalizes and succeeds with all buffer permits restored.
            let roomy = EnvelopeCodec::new(keys.clone())
                .with_physical_read_policy(PhysicalReadPolicy::Force(strategy))
                .with_max_in_flight_range_cipher_bytes(1024 * 1024);
            let out = roomy
                .open_plaintext_ranges(&ctx, &store, &path, &query_ranges)
                .await
                .unwrap();
            assert_eq!(out[0].as_ref(), &payload[128..192]);
            assert_eq!(
                out[1].as_ref(),
                &payload[(CHUNK_BYTES * 2 + 16)..(CHUNK_BYTES * 2 + 80)]
            );
            assert_eq!(
                roomy.range_cipher_buffer_units.available_permits(),
                roomy.range_cipher_buffer_unit_limit
            );

            // Tight budget (< 2x ciphertext headroom) rejects uniquely owned oversized suffixes
            // with decryption range buffer Capacity before operations admission.
            let tight = EnvelopeCodec::new(keys.clone())
                .with_physical_read_policy(PhysicalReadPolicy::Force(strategy))
                .with_operation_limit(1)
                .with_max_in_flight_range_cipher_bytes(224 * 1024);
            let _op_occupied = tight.operations.clone().try_acquire_owned().unwrap();
            let err = tight
                .open_plaintext_ranges(&ctx, &store, &path, &query_ranges)
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::Capacity(ref msg) if msg == "decryption range buffer"),
                "{strategy:?}: uniquely owned suffix must trigger normalization capacity gate, got {err:?}"
            );
            assert_eq!(
                tight.range_cipher_buffer_units.available_permits(),
                tight.range_cipher_buffer_unit_limit
            );
        }
    }

    #[tokio::test]
    async fn header_validation_errors_drop_buffers_before_releasing_permits() {
        use ::object_store::ObjectStoreExt as _;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        {
            let sem = Arc::new(Semaphore::new(1));
            let permit = sem.clone().try_acquire_owned().unwrap();
            let header_dropped = Arc::new(AtomicBool::new(false));
            let prefix_dropped = Arc::new(AtomicBool::new(false));
            let header_seen_permits = Arc::new(AtomicUsize::new(usize::MAX));
            let prefix_seen_permits = Arc::new(AtomicUsize::new(usize::MAX));

            let header_bytes = Bytes::from_owner(TrackedBackingOwner {
                buf: vec![0x41u8; 512],
                dropped: Arc::clone(&header_dropped),
                permits_at_drop: Some((Arc::clone(&sem), Arc::clone(&header_seen_permits))),
            });
            let prefetched_prefix = Bytes::from_owner(TrackedBackingOwner {
                buf: vec![0x42u8; 4096],
                dropped: Arc::clone(&prefix_dropped),
                permits_at_drop: Some((Arc::clone(&sem), Arc::clone(&prefix_seen_permits))),
            });
            let fetched = FetchedEnvelopeHeader {
                header_bytes,
                prefetched_prefix,
                object_size: 8192,
                prefix_permit: Some(permit),
                prefix_units: 1,
            };
            drop(fetched);

            assert!(header_dropped.load(Ordering::SeqCst));
            assert!(prefix_dropped.load(Ordering::SeqCst));
            assert_eq!(header_seen_permits.load(Ordering::SeqCst), 0);
            assert_eq!(prefix_seen_permits.load(Ordering::SeqCst), 0);
            assert_eq!(sem.available_permits(), 1);
        }

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([68; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys).with_max_in_flight_range_cipher_bytes(256 * 1024);
        let scoped = scoped_context("tenant", "index", "55555555-5555-4555-8555-555555555555");
        let key_ctx = KeyContext {
            index: scoped.index.clone(),
            object_key: scoped.object_key.clone(),
        };
        let payload = pseudo_random_bytes(CHUNK_BYTES + 128, 9191);
        let encoded = codec.encrypt(&key_ctx, &payload).await.unwrap();
        let store = ::object_store::memory::InMemory::new();
        let path = ::object_store::path::Path::from(scoped.object_key.as_str());
        store.put(&path, encoded.clone().into()).await.unwrap();

        // 1. Header SHA-256 mismatch releases all buffer permits cleanly.
        let bad_sha = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &VerifiedRangeTarget {
                    expected_bytes: encoded.len() as u64,
                    expected_header_sha256: Some([0x99; 32]),
                },
                std::slice::from_ref(&(0..64)),
            )
            .await
            .unwrap_err();
        assert!(matches!(bad_sha, Error::Corrupt(_)), "got {bad_sha:?}");
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );

        // 2. Expected size mismatch and corrupt header both restore permits cleanly.
        let wrong_size = codec
            .open_plaintext_ranges_verified(
                &scoped,
                &store,
                &path,
                &VerifiedRangeTarget {
                    expected_bytes: encoded.len() as u64 - 1,
                    expected_header_sha256: None,
                },
                std::slice::from_ref(&(0..64)),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(wrong_size, Error::Corrupt(_)),
            "got {wrong_size:?}"
        );
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );

        let mut corrupt_header = encoded.to_vec();
        corrupt_header[20] ^= 0xFF;
        let corrupt_path = ::object_store::path::Path::from("corrupt-header");
        store
            .put(&corrupt_path, Bytes::from(corrupt_header).into())
            .await
            .unwrap();
        let bad_header = codec
            .open_plaintext_ranges(
                &key_ctx,
                &store,
                &corrupt_path,
                std::slice::from_ref(&(0..64)),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(bad_header, Error::Corrupt(_)),
            "got {bad_header:?}"
        );
        assert_eq!(
            codec.range_cipher_buffer_units.available_permits(),
            codec.range_cipher_buffer_unit_limit
        );
    }

    #[tokio::test(start_paused = true)]
    async fn expired_decrypt_deadlines_reject_work_and_preserve_capacity_classification() {
        use ::object_store::ObjectStoreExt as _;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingUnwrapKeys {
            inner: LocalKeyManager,
            unwraps: AtomicUsize,
        }

        #[async_trait]
        impl KeyManager for CountingUnwrapKeys {
            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                self.inner.generate_data_key(context).await
            }

            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> Result<SecretKey> {
                self.unwraps.fetch_add(1, Ordering::SeqCst);
                self.inner.unwrap_data_key(context, wrapped).await
            }
        }

        let keys = Arc::new(CountingUnwrapKeys {
            inner: LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([71; 32]))
                .unwrap(),
            unwraps: AtomicUsize::new(0),
        });
        let cpu = Arc::new(Semaphore::new(1));
        let codec = EnvelopeCodec::with_cpu_budget(keys.clone(), cpu.clone())
            .with_operation_limit(1)
            .with_encryption_cpu_wait(Duration::from_secs(5))
            .with_max_in_flight_range_cipher_bytes(256 * 1024);
        let ctx = range_test_context();
        let small_encoded = codec.encrypt(&ctx, b"small inline payload").await.unwrap();
        let large_payload = pseudo_random_bytes(SMALL_PAYLOAD_INLINE_BYTES + CHUNK_BYTES, 9292);
        let large_encoded = codec.encrypt(&ctx, &large_payload).await.unwrap();

        let store = GatedRangeStore::new();
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store
            .put(&path, large_encoded.clone().into())
            .await
            .unwrap();

        tokio::time::advance(Duration::from_millis(50)).await;
        let expired = tokio::time::Instant::now() - Duration::from_millis(1);

        // 1. Free queues + expired deadline must reject immediately before unwrap or I/O.
        let small_err = codec
            .decrypt_bytes_until(&ctx, small_encoded.clone(), expired)
            .await
            .unwrap_err();
        assert!(
            matches!(small_err, Error::Dependency(ref msg) if msg == "decryption deadline exceeded"),
            "small expired decrypt must fail with deadline exceeded, got {small_err:?}"
        );
        let large_err = codec
            .decrypt_bytes_until(&ctx, large_encoded.clone(), expired)
            .await
            .unwrap_err();
        assert!(
            matches!(large_err, Error::Dependency(ref msg) if msg == "decryption deadline exceeded"),
            "large expired decrypt must fail with deadline exceeded, got {large_err:?}"
        );
        assert_eq!(keys.unwraps.load(Ordering::SeqCst), 0);

        let range_err = codec
            .open_plaintext_ranges_inner_with_options(
                &ctx,
                &store,
                &path,
                std::slice::from_ref(&(0..64)),
                None,
                false,
                codec.physical_read_cost_model.max_coalesced_span_bytes,
                PhysicalReadPolicy::Adaptive,
                Some(expired),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(
                range_err,
                ClassifiedRangeError::Other(Error::Dependency(ref msg)) if msg == "decryption deadline exceeded"
            ),
            "expired range decrypt must reject before store reads, got {range_err:?}"
        );
        assert_eq!(store.get_opts_calls.load(Ordering::SeqCst), 0);
        assert_eq!(store.get_ranges_calls.load(Ordering::SeqCst), 0);

        // 2. Direct semaphore helpers reject expired deadlines when permits are free, yet preserve
        // Capacity classification when local queues are exhausted.
        let free_sem_err = EnvelopeCodec::acquire_bounded_permits_until(
            &codec.operations,
            1,
            Duration::from_secs(5),
            expired,
            "decryption operations",
        )
        .await
        .unwrap_err();
        assert!(
            matches!(free_sem_err, Error::Dependency(ref msg) if msg == "decryption deadline exceeded"),
            "got {free_sem_err:?}"
        );
        let free_cpu_err = codec
            .acquire_decrypt_cpu_until(expired)
            .await
            .err()
            .expect("expired free CPU must error");
        assert!(
            matches!(free_cpu_err, Error::Dependency(ref msg) if msg == "decryption deadline exceeded"),
            "got {free_cpu_err:?}"
        );

        let op_occupied = codec.operations.clone().try_acquire_owned().unwrap();
        let op_cap_err = codec
            .decrypt_bytes_until(&ctx, small_encoded, expired)
            .await
            .unwrap_err();
        assert!(
            matches!(op_cap_err, Error::Capacity(ref msg) if msg == "decryption operations"),
            "exhausted operations + expired deadline must preserve Capacity, got {op_cap_err:?}"
        );
        drop(op_occupied);

        let cpu_occupied = cpu.clone().try_acquire_owned().unwrap();
        let cpu_cap_err = codec
            .acquire_decrypt_cpu_until(expired)
            .await
            .err()
            .expect("expired exhausted CPU must return capacity error");
        assert!(
            matches!(cpu_cap_err, Error::Capacity(ref msg) if msg == "decryption CPU tasks"),
            "exhausted CPU + expired deadline must return capacity error, got {cpu_cap_err:?}"
        );
        drop(cpu_occupied);
    }

    #[derive(Debug)]
    struct DescriptorRecordingStore {
        inner: ::object_store::memory::InMemory,
        get_opts_calls: std::sync::atomic::AtomicUsize,
        get_ranges_calls: std::sync::atomic::AtomicUsize,
        recorded_ranges: std::sync::Mutex<Vec<Range<u64>>>,
    }

    impl DescriptorRecordingStore {
        fn new() -> Self {
            Self {
                inner: ::object_store::memory::InMemory::new(),
                get_opts_calls: std::sync::atomic::AtomicUsize::new(0),
                get_ranges_calls: std::sync::atomic::AtomicUsize::new(0),
                recorded_ranges: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn reset(&self) {
            use std::sync::atomic::Ordering::SeqCst;
            self.get_opts_calls.store(0, SeqCst);
            self.get_ranges_calls.store(0, SeqCst);
            self.recorded_ranges.lock().unwrap().clear();
        }
    }

    impl std::fmt::Display for DescriptorRecordingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "DescriptorRecordingStore")
        }
    }

    #[async_trait]
    impl ::object_store::ObjectStore for DescriptorRecordingStore {
        async fn put_opts(
            &self,
            location: &::object_store::path::Path,
            payload: ::object_store::PutPayload,
            opts: ::object_store::PutOptions,
        ) -> ::object_store::Result<::object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &::object_store::path::Path,
            opts: ::object_store::PutMultipartOptions,
        ) -> ::object_store::Result<Box<dyn ::object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &::object_store::path::Path,
            options: ::object_store::GetOptions,
        ) -> ::object_store::Result<::object_store::GetResult> {
            if !options.head {
                self.get_opts_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &::object_store::path::Path,
            ranges: &[Range<u64>],
        ) -> ::object_store::Result<Vec<Bytes>> {
            self.get_ranges_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.recorded_ranges
                .lock()
                .unwrap()
                .extend(ranges.iter().cloned());
            let chunks = self.inner.get_ranges(location, ranges).await?;
            Ok(chunks
                .into_iter()
                .map(|chunk| Bytes::copy_from_slice(chunk.as_ref()))
                .collect())
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                ::object_store::Result<::object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, ::object_store::Result<::object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&::object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, ::object_store::Result<::object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&::object_store::path::Path>,
        ) -> ::object_store::Result<::object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &::object_store::path::Path,
            to: &::object_store::path::Path,
            options: ::object_store::CopyOptions,
        ) -> ::object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    struct CountingDescriptorKeys {
        inner: LocalKeyManager,
        unwraps: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl KeyManager for CountingDescriptorKeys {
        async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
            self.inner.generate_data_key(context).await
        }

        async fn unwrap_data_key(
            &self,
            context: &KeyContext,
            wrapped: &WrappedKey,
        ) -> Result<SecretKey> {
            self.unwraps
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.unwrap_data_key(context, wrapped).await
        }
    }

    #[tokio::test]
    async fn envelope_range_descriptor_zero_rtt_cold_read_skips_prefix_and_chunk0_and_preserves_legacy_mode()
     {
        use ::object_store::ObjectStoreExt as _;
        use std::sync::atomic::Ordering::SeqCst;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([41; 32])).unwrap(),
        );
        let codec = EnvelopeCodec::new(keys.clone());
        let ctx = checkpoint_rerank_test_context();
        let scoped = ScopedContext {
            index: ctx.index.clone(),
            object_key: ctx.object_key.clone(),
        };
        let payload = pseudo_random_bytes(CHUNK_BYTES * 3 + 4096, 4141);
        let encoded = codec.encrypt(&ctx, &payload).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        let object_sha256: [u8; 32] = Sha256::digest(&encoded).into();
        let reference = s3v_proto::ObjectRef {
            key: ctx.object_key.clone(),
            sha256: s3v_format::encode_hex_32(&object_sha256),
            bytes: encoded.len() as u64,
        };

        // 1. Extraction produces a detached descriptor for S3SE and None for legacy S3SV.
        let descriptor = codec
            .extract_range_descriptor(&reference, payload.len() as u64, &encoded)
            .unwrap()
            .expect("S3SE object must yield descriptor");
        assert_eq!(descriptor.encoded_bytes(), encoded.len() as u64);
        assert_eq!(descriptor.plaintext_bytes(), payload.len() as u64);
        assert_eq!(descriptor.object_sha256(), object_sha256);
        assert_eq!(descriptor.header().len(), info.header_bytes as usize);

        let legacy_plain = s3v_format::layout::encode_envelope(&payload[..128]).unwrap();
        let legacy_sha: [u8; 32] = Sha256::digest(&legacy_plain).into();
        let legacy_ref = s3v_proto::ObjectRef {
            key: ctx.object_key.clone(),
            sha256: s3v_format::encode_hex_32(&legacy_sha),
            bytes: legacy_plain.len() as u64,
        };
        assert!(
            codec
                .extract_range_descriptor(&legacy_ref, 128, &legacy_plain)
                .unwrap()
                .is_none()
        );

        let store = DescriptorRecordingStore::new();
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store.put(&path, encoded.clone().into()).await.unwrap();

        // 2. Cold descriptor read strictly past chunk 0 (offset 80 KiB..82 KiB in chunk 1):
        // 0 prefix GETs, 0 chunk-0 fetches, 1 remote range GET.
        let cold_codec = EnvelopeCodec::new(keys.clone());
        let target = DescriptorRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_object_sha256: Some(object_sha256),
            expected_header_sha256: None,
            descriptor: Some(&descriptor),
            descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
        };
        let requested = 80 * 1024..82 * 1024;
        store.reset();
        let slices = cold_codec
            .open_plaintext_ranges_with_descriptor(
                &scoped,
                &store,
                &path,
                &target,
                std::slice::from_ref(&requested),
            )
            .await
            .unwrap();
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].as_ref(), &payload[80 * 1024..82 * 1024]);
        assert_eq!(
            store.get_opts_calls.load(SeqCst),
            0,
            "cold descriptor read must issue 0 prefix GETs"
        );
        assert_eq!(
            store.get_ranges_calls.load(SeqCst),
            1,
            "cold descriptor read must issue exactly 1 range GET"
        );
        let chunk0_end = u64::from(info.header_bytes) + u64::from(info.chunks[0].ciphertext_bytes);
        let spans = store.recorded_ranges.lock().unwrap().clone();
        assert_eq!(spans.len(), 1);
        assert!(
            spans[0].start >= chunk0_end,
            "cold descriptor read past chunk 0 must not fetch chunk 0 (span={:?}, chunk0_end={chunk0_end})",
            spans[0]
        );

        // 3. Cold legacy read (descriptor: None) preserves header+chunk0 probe behavior.
        let legacy_codec = EnvelopeCodec::new(keys);
        let legacy_target = DescriptorRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_object_sha256: Some(object_sha256),
            expected_header_sha256: None,
            descriptor: None,
            descriptor_provenance: RangeDescriptorProvenance::UnverifiedCaller,
        };
        store.reset();
        let legacy_slices = legacy_codec
            .open_plaintext_ranges_with_descriptor(
                &scoped,
                &store,
                &path,
                &legacy_target,
                std::slice::from_ref(&requested),
            )
            .await
            .unwrap();
        assert_eq!(legacy_slices, slices);
        assert_eq!(
            store.get_opts_calls.load(SeqCst),
            1,
            "cold legacy read without descriptor must retain header prefix probe"
        );
    }

    #[tokio::test]
    async fn envelope_range_descriptor_tight_buffer_pressure_performs_zero_header_refetches() {
        use ::object_store::ObjectStoreExt as _;
        use std::sync::atomic::Ordering::SeqCst;

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([42; 32])).unwrap(),
        );
        let prep_codec = EnvelopeCodec::new(keys.clone());
        let ctx = checkpoint_rerank_test_context();
        let scoped = ScopedContext {
            index: ctx.index.clone(),
            object_key: ctx.object_key.clone(),
        };
        let payload = pseudo_random_bytes(CHUNK_BYTES * 3 + 1024, 4242);
        let encoded = prep_codec.encrypt(&ctx, &payload).await.unwrap();
        let object_sha256: [u8; 32] = Sha256::digest(&encoded).into();
        let reference = s3v_proto::ObjectRef {
            key: ctx.object_key.clone(),
            sha256: s3v_format::encode_hex_32(&object_sha256),
            bytes: encoded.len() as u64,
        };
        let descriptor = prep_codec
            .extract_range_descriptor(&reference, payload.len() as u64, &encoded)
            .unwrap()
            .unwrap();

        // Tight range buffer: fits 1 chunk (<= 68 KiB) but is smaller than 72 KiB prefix + chunk.
        let tight_codec = EnvelopeCodec::new(keys).with_max_in_flight_range_cipher_bytes(72 * 1024);
        let store = DescriptorRecordingStore::new();
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store.put(&path, encoded.clone().into()).await.unwrap();

        let target = DescriptorRangeTarget {
            expected_bytes: encoded.len() as u64,
            expected_object_sha256: Some(object_sha256),
            expected_header_sha256: None,
            descriptor: Some(&descriptor),
            descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
        };
        let slices = tight_codec
            .open_plaintext_ranges_with_descriptor(
                &scoped,
                &store,
                &path,
                &target,
                std::slice::from_ref(&(80 * 1024..82 * 1024)),
            )
            .await
            .unwrap();
        assert_eq!(slices[0].as_ref(), &payload[80 * 1024..82 * 1024]);
        assert_eq!(
            store.get_opts_calls.load(SeqCst),
            0,
            "descriptor read under tight buffer pressure must never refetch header"
        );
        assert_eq!(store.get_ranges_calls.load(SeqCst), 1);
        assert_eq!(
            tight_codec.range_cipher_buffer_units.available_permits(),
            tight_codec.range_cipher_buffer_unit_limit
        );
    }

    #[tokio::test]
    async fn envelope_range_descriptor_fails_closed_before_kms_unwrap_and_classifies_chunk_tamper()
    {
        use ::object_store::ObjectStoreExt as _;
        use std::sync::atomic::Ordering::SeqCst;

        let keys = Arc::new(CountingDescriptorKeys {
            inner: LocalKeyManager::new("tenant".into(), "key1".into(), SecretKey::new([43; 32]))
                .unwrap(),
            unwraps: std::sync::atomic::AtomicUsize::new(0),
        });
        let codec = EnvelopeCodec::new(keys.clone());
        let ctx = checkpoint_rerank_test_context();
        let scoped = ScopedContext {
            index: ctx.index.clone(),
            object_key: ctx.object_key.clone(),
        };
        let payload = pseudo_random_bytes(CHUNK_BYTES * 2 + 2048, 4343);
        let encoded_a = codec.encrypt(&ctx, &payload).await.unwrap();
        let encoded_b = codec.encrypt(&ctx, &payload).await.unwrap();
        assert_eq!(encoded_a.len(), encoded_b.len());
        let sha_a: [u8; 32] = Sha256::digest(&encoded_a).into();
        let sha_b: [u8; 32] = Sha256::digest(&encoded_b).into();
        assert_ne!(sha_a, sha_b);

        let ref_a = s3v_proto::ObjectRef {
            key: ctx.object_key.clone(),
            sha256: s3v_format::encode_hex_32(&sha_a),
            bytes: encoded_a.len() as u64,
        };
        let ref_b = s3v_proto::ObjectRef {
            key: ctx.object_key.clone(),
            sha256: s3v_format::encode_hex_32(&sha_b),
            bytes: encoded_b.len() as u64,
        };
        let desc_a = codec
            .extract_range_descriptor(&ref_a, payload.len() as u64, &encoded_a)
            .unwrap()
            .unwrap();
        let desc_b = codec
            .extract_range_descriptor(&ref_b, payload.len() as u64, &encoded_b)
            .unwrap()
            .unwrap();

        // Another object key in same tenant for cross-scope substitution check.
        let other_ctx = KeyContext {
            index: ctx.index.clone(),
            object_key: "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000099/l1-rerank/0/0/0".into(),
        };
        let encoded_other = codec.encrypt(&other_ctx, &payload).await.unwrap();
        let sha_other: [u8; 32] = Sha256::digest(&encoded_other).into();
        let ref_other = s3v_proto::ObjectRef {
            key: other_ctx.object_key.clone(),
            sha256: s3v_format::encode_hex_32(&sha_other),
            bytes: encoded_other.len() as u64,
        };
        let desc_other_key = codec
            .extract_range_descriptor(&ref_other, payload.len() as u64, &encoded_other)
            .unwrap()
            .unwrap();
        let desc_wrong_scope_matching_sha =
            s3v_format::EnvelopeRangeDescriptor::from_verified_header(
                encoded_other.len() as u64,
                payload.len() as u64,
                sha_a,
                desc_other_key.header_bytes(),
            )
            .unwrap();

        let store = DescriptorRecordingStore::new();
        let path = ::object_store::path::Path::from(ctx.object_key.as_str());
        store.put(&path, encoded_a.clone().into()).await.unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let req_range = 80 * 1024..82 * 1024;
        let req = std::slice::from_ref(&req_range);

        // Build all invalid descriptors and assert each fails with Other(Corrupt), 0 unwraps, 0 store I/O.
        let bad_header_digest = s3v_format::EnvelopeRangeDescriptor::from_wire_parts(
            s3v_format::ENVELOPE_RANGE_DESCRIPTOR_VERSION,
            desc_a.encoded_bytes(),
            desc_a.plaintext_bytes(),
            sha_a,
            [0xEE; 32],
            desc_a.header_bytes(),
        );
        let bad_version = s3v_format::EnvelopeRangeDescriptor::from_wire_parts(
            2,
            desc_a.encoded_bytes(),
            desc_a.plaintext_bytes(),
            sha_a,
            desc_a.header_sha256(),
            desc_a.header_bytes(),
        );
        let truncated_header = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
            desc_a.encoded_bytes(),
            desc_a.plaintext_bytes(),
            sha_a,
            Bytes::copy_from_slice(&desc_a.header()[..desc_a.header().len() - 4]),
        )
        .unwrap();
        let wrong_plaintext_len = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
            desc_a.encoded_bytes(),
            desc_a.plaintext_bytes() - 1,
            sha_a,
            desc_a.header_bytes(),
        )
        .unwrap();

        let mixed_same_key_header_b_with_sha_a =
            s3v_format::EnvelopeRangeDescriptor::from_verified_header(
                desc_a.encoded_bytes(),
                desc_a.plaintext_bytes(),
                sha_a,
                desc_b.header_bytes(),
            )
            .unwrap();

        let cases: Vec<(&str, DescriptorRangeTarget<'_>)> = vec![
            (
                "tampered header_sha256",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: None,
                    descriptor: Some(&bad_header_digest),
                    descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
                },
            ),
            (
                "swapped same-length descriptor (object_sha256 mismatch)",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: None,
                    descriptor: Some(&desc_b),
                    descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
                },
            ),
            (
                "missing expected_object_sha256",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: None,
                    expected_header_sha256: None,
                    descriptor: Some(&desc_a),
                    descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
                },
            ),
            (
                "object scope mismatch",
                DescriptorRangeTarget {
                    expected_bytes: encoded_other.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: None,
                    descriptor: Some(&desc_wrong_scope_matching_sha),
                    descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
                },
            ),
            (
                "unsupported version",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: None,
                    descriptor: Some(&bad_version),
                    descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
                },
            ),
            (
                "truncated chunk directory",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: None,
                    descriptor: Some(&truncated_header),
                    descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
                },
            ),
            (
                "plaintext_bytes mismatch",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: None,
                    descriptor: Some(&wrong_plaintext_len),
                    descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
                },
            ),
            (
                "conflicting expected_header_sha256",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: Some(desc_b.header_sha256()),
                    descriptor: Some(&desc_a),
                    descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
                },
            ),
            (
                "unverified caller same-key header substitution on cold read",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: None,
                    descriptor: Some(&mixed_same_key_header_b_with_sha_a),
                    descriptor_provenance: RangeDescriptorProvenance::UnverifiedCaller,
                },
            ),
            (
                "unverified caller valid descriptor without expected_header_sha256 on cold read",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: None,
                    descriptor: Some(&desc_a),
                    descriptor_provenance: RangeDescriptorProvenance::UnverifiedCaller,
                },
            ),
            (
                "unverified caller same-key header substitution with trusted expected_header_sha256",
                DescriptorRangeTarget {
                    expected_bytes: encoded_a.len() as u64,
                    expected_object_sha256: Some(sha_a),
                    expected_header_sha256: Some(desc_a.header_sha256()),
                    descriptor: Some(&mixed_same_key_header_b_with_sha_a),
                    descriptor_provenance: RangeDescriptorProvenance::UnverifiedCaller,
                },
            ),
        ];

        for (name, target) in cases {
            keys.unwraps.store(0, SeqCst);
            store.reset();
            let err = codec
                .open_plaintext_ranges_with_descriptor_classified_until(
                    &scoped, &store, &path, &target, req, deadline,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, ClassifiedRangeError::Other(Error::Corrupt(_))),
                "{name}: expected Other(Corrupt), got {err:?}"
            );
            assert_eq!(
                keys.unwraps.load(SeqCst),
                0,
                "{name}: must fail closed before KMS unwrap"
            );
            assert_eq!(store.get_opts_calls.load(SeqCst), 0, "{name}: 0 get_opts");
            assert_eq!(
                store.get_ranges_calls.load(SeqCst),
                0,
                "{name}: 0 get_ranges"
            );
        }

        // Non-checkpoint (WAL) object key fails closed even when marked AuthenticatedCheckpoint.
        let wal_ctx = range_test_context();
        let wal_scoped = ScopedContext {
            index: wal_ctx.index.clone(),
            object_key: wal_ctx.object_key.clone(),
        };
        let encoded_wal = codec.encrypt(&wal_ctx, &payload).await.unwrap();
        let sha_wal: [u8; 32] = Sha256::digest(&encoded_wal).into();
        let ref_wal = s3v_proto::ObjectRef {
            key: wal_ctx.object_key.clone(),
            sha256: s3v_format::encode_hex_32(&sha_wal),
            bytes: encoded_wal.len() as u64,
        };
        let desc_wal = codec
            .extract_range_descriptor(&ref_wal, payload.len() as u64, &encoded_wal)
            .unwrap()
            .unwrap();
        let wal_path = ::object_store::path::Path::from(wal_ctx.object_key.as_str());
        store
            .put(&wal_path, encoded_wal.clone().into())
            .await
            .unwrap();
        let wal_target = DescriptorRangeTarget {
            expected_bytes: encoded_wal.len() as u64,
            expected_object_sha256: Some(sha_wal),
            expected_header_sha256: None,
            descriptor: Some(&desc_wal),
            descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
        };
        keys.unwraps.store(0, SeqCst);
        store.reset();
        let wal_err = codec
            .open_plaintext_ranges_with_descriptor_classified_until(
                &wal_scoped,
                &store,
                &wal_path,
                &wal_target,
                req,
                deadline,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(wal_err, ClassifiedRangeError::Other(Error::Corrupt(_))),
            "WAL key must fail closed as Other(Corrupt), got {wal_err:?}"
        );
        assert_eq!(keys.unwraps.load(SeqCst), 0);
        assert_eq!(store.get_opts_calls.load(SeqCst), 0);
        assert_eq!(store.get_ranges_calls.load(SeqCst), 0);

        // Conflicting warm verified_header_cache entry must fail closed before KMS unwrap.
        let warm_target_a = VerifiedRangeTarget {
            expected_bytes: encoded_a.len() as u64,
            expected_header_sha256: Some(desc_a.header_sha256()),
        };
        let _ = codec
            .open_plaintext_ranges_verified(&scoped, &store, &path, &warm_target_a, req)
            .await
            .unwrap();
        keys.unwraps.store(0, SeqCst);
        store.reset();
        let conflicting_warm_target = DescriptorRangeTarget {
            expected_bytes: encoded_b.len() as u64,
            expected_object_sha256: Some(sha_b),
            expected_header_sha256: None,
            descriptor: Some(&desc_b),
            descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
        };
        let warm_err = codec
            .open_plaintext_ranges_with_descriptor_classified_until(
                &scoped,
                &store,
                &path,
                &conflicting_warm_target,
                req,
                deadline,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(warm_err, ClassifiedRangeError::Other(Error::Corrupt(_))),
            "warm cache conflict must fail closed as Other(Corrupt), got {warm_err:?}"
        );
        assert_eq!(keys.unwraps.load(SeqCst), 0);
        assert_eq!(store.get_opts_calls.load(SeqCst), 0);
        assert_eq!(store.get_ranges_calls.load(SeqCst), 0);

        // AES-GCM tag tamper in requested chunk 1 must return CiphertextCorrupt.
        let info_a = inspect_envelope(&encoded_a).unwrap();
        let chunk1_end = usize::try_from(
            u64::from(info_a.header_bytes)
                + u64::from(info_a.chunks[1].offset)
                + u64::from(info_a.chunks[1].ciphertext_bytes),
        )
        .unwrap();
        let mut tampered = encoded_a.to_vec();
        tampered[chunk1_end - 1] ^= 0x01;
        store
            .put(&path, Bytes::from(tampered).into())
            .await
            .unwrap();
        let valid_target_a = DescriptorRangeTarget {
            expected_bytes: encoded_a.len() as u64,
            expected_object_sha256: Some(sha_a),
            expected_header_sha256: Some(desc_a.header_sha256()),
            descriptor: Some(&desc_a),
            descriptor_provenance: RangeDescriptorProvenance::AuthenticatedCheckpoint,
        };
        let tamper_err = codec
            .open_plaintext_ranges_with_descriptor_classified_until(
                &scoped,
                &store,
                &path,
                &valid_target_a,
                req,
                deadline,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(
                tamper_err,
                ClassifiedRangeError::CiphertextCorrupt(Error::Corrupt(_))
            ),
            "chunk AES-GCM tamper must classify as CiphertextCorrupt, got {tamper_err:?}"
        );
    }

    #[tokio::test]
    async fn dedicated_decrypt_cpu_budget_decrypts_while_shared_cpu_is_saturated() {
        let keys = Arc::new(
            LocalKeyManager::new("tenant-iso".into(), "key-1".into(), SecretKey::new([7; 32]))
                .unwrap(),
        );
        let engine_cpu = Arc::new(Semaphore::new(1));
        let decrypt_cpu = Arc::new(Semaphore::new(1));
        let codec = EnvelopeCodec::with_cpu_budget(keys, Arc::clone(&engine_cpu))
            .with_decrypt_cpu_budget(decrypt_cpu);
        let ctx = KeyContext {
            index: IndexId {
                tenant: "tenant-iso".into(),
                index: "idx-iso".into(),
            },
            object_key:
                "v1/tenants/tenant-iso/indexes/idx-iso/wal/22222222-2222-4222-8222-222222222222"
                    .into(),
        };
        let encoded = codec
            .encrypt(&ctx, b"isolated-decrypt-payload")
            .await
            .unwrap();
        // Saturate engine_cpu completely — scoring holds all permits.
        let _held = engine_cpu.acquire_owned().await.unwrap();
        let decrypted = tokio::time::timeout(
            Duration::from_millis(500),
            codec.decrypt_bytes(&ctx, encoded),
        )
        .await
        .expect("decrypt must not block on saturated engine_cpu")
        .unwrap();
        assert_eq!(decrypted.as_ref(), b"isolated-decrypt-payload");
    }
}
