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
use base64::{Engine as _, engine::general_purpose::STANDARD};
use bytes::Bytes;
use hmac::{Hmac, Mac};
use lru::LruCache;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore};
use zeroize::Zeroizing;

mod object_store;

pub const FORMAT_VERSION: u32 = 1;
pub const ENVELOPE_ALG_AES256_GCM_V1: u16 = 1;
// Reserved: `2` = hybrid ML-KEM-1024 + AES-256-GCM key wrapping (`S3SE` PQC agility).
pub const CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum EnvelopeAlgorithm {
    Aes256GcmV1 = ENVELOPE_ALG_AES256_GCM_V1,
}

impl EnvelopeAlgorithm {
    pub fn from_u16(raw: u16) -> Result<Self> {
        match raw {
            ENVELOPE_ALG_AES256_GCM_V1 => Ok(Self::Aes256GcmV1),
            _ => Err(corrupt("unsupported encrypted algorithm")),
        }
    }
}
pub const MAX_ENCRYPTED_BYTES: usize = MAX_BATCH_BYTES + 8192;
const SMALL_PAYLOAD_INLINE_BYTES: usize = 16 * 1024;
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

    /// Monotonic epoch bumped on reload/rotation so callers invalidate cached DEKs.
    fn unwrap_epoch(&self) -> u64 {
        0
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
fn parse(encoded: &[u8]) -> Result<Parsed<'_>> {
    parse_inner(encoded, false)
}
fn parse_inner(encoded: &[u8], header_only: bool) -> Result<Parsed<'_>> {
    if encoded.len() < FIXED_HEADER || encoded.len() > MAX_ENCRYPTED_BYTES {
        return Err(corrupt("encrypted envelope size"));
    }
    let mut reader = Reader {
        bytes: encoded,
        position: 0,
    };
    if reader.take(4)? != MAGIC || reader.u32()? != FORMAT_VERSION {
        return Err(corrupt("unsupported encrypted envelope version"));
    }
    let _alg = EnvelopeAlgorithm::from_u16(reader.u16()?)?;
    if reader.u16()? != 0 {
        return Err(corrupt("unsupported encrypted flags"));
    }
    let header_bytes = reader.u32()?;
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
    let expected_header =
        FIXED_HEADER + key_len + wrapped_len + context_len + count * DIRECTORY_BYTES;
    if header_bytes as usize != expected_header || expected_header > encoded.len() {
        return Err(corrupt("encrypted header length"));
    }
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
    if reader.position != expected_header
        || (!header_only && encoded.len() - expected_header != offset)
        || (header_only && encoded.len() != expected_header)
    {
        return Err(corrupt("encrypted body length"));
    }
    Ok(Parsed {
        info: EnvelopeInfo {
            format_version: FORMAT_VERSION,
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
        let parsed = parse_inner(&header, true)?;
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
        let parsed = parse_inner(&header, true)?;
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
    let parsed = parse_inner(&header, true)?;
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
fn seal(context: &KeyContext, plaintext: &[u8], key: DataKey) -> Result<Bytes> {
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
    header.extend_from_slice(&(EnvelopeAlgorithm::Aes256GcmV1 as u16).to_le_bytes());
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

#[cfg(test)]
pub(crate) type EncryptionCpuContention =
    Arc<dyn Fn(&KeyContext) -> Option<OwnedSemaphorePermit> + Send + Sync>;

pub(crate) const ENVELOPE_CPU_CONCURRENCY: usize = 4;
pub const DEFAULT_ENVELOPE_OPERATIONS: usize = 16;
pub const MAX_ENVELOPE_OPERATIONS: usize = 512;
pub const DEFAULT_DEK_CACHE_ENTRIES: usize = 4096;
pub const DEFAULT_DEK_CACHE_TTL: Duration = Duration::from_secs(60);

struct CachedDek {
    tenant: String,
    index: String,
    object_key: String,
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

    fn key_digest(context: &KeyContext, wrapped: &WrappedKey) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"s3search-dek-cache-v1\0");
        for part in [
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

pub struct EnvelopeCodec {
    #[cfg(test)]
    pub(crate) encryption_cpu_contention: Option<EncryptionCpuContention>,
    keys: Arc<dyn KeyManager>,
    operations: Arc<Semaphore>,
    cpu: Arc<Semaphore>,
    encryption_cpu_wait: Duration,
    checkpoint_encryption_cpu_wait: Option<Duration>,
    dek_cache: Arc<DekCache>,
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
            cpu,
            encryption_cpu_wait: Duration::ZERO,
            checkpoint_encryption_cpu_wait: None,
            dek_cache: Arc::new(DekCache::new(0, Duration::ZERO)),
            #[cfg(test)]
            encryption_cpu_contention: None,
        }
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

    /// Immediately evict and zeroize all cached unwrapped DEKs scoped to `tenant`.
    pub fn evict_tenant(&self, tenant: &str) -> usize {
        self.dek_cache.evict_tenant(tenant)
    }

    /// Immediately clear and zeroize all cached unwrapped DEKs.
    pub fn clear_dek_cache(&self) {
        self.dek_cache.clear();
    }

    async fn unwrap_data_key_cached(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<(SecretKey, Option<(u64, [u8; 32], Zeroizing<[u8; 32]>)>)> {
        let epoch = self.keys.unwrap_epoch();
        let digest = DekCache::key_digest(context, wrapped);
        if let Some(cached) = self.dek_cache.get(&digest, context, wrapped, epoch) {
            return Ok((cached, None));
        }
        let unwrapped = tokio::time::timeout(
            Duration::from_secs(2),
            self.keys.unwrap_data_key(context, wrapped),
        )
        .await
        .map_err(|_| Error::Dependency("key manager deadline exceeded".into()))??;
        let pending_cache = self
            .dek_cache
            .entries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
            .then(|| (epoch, digest, Zeroizing::new(*unwrapped.as_bytes())));
        Ok((unwrapped, pending_cache))
    }

    fn cache_authenticated_dek(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
        pending: Option<(u64, [u8; 32], Zeroizing<[u8; 32]>)>,
    ) {
        if let Some((epoch, digest, raw_key)) = pending {
            let key = SecretKey::new(*raw_key);
            self.dek_cache.insert(digest, context, wrapped, epoch, &key);
        }
    }

    pub fn with_operation_limit(mut self, operations: usize) -> Self {
        self.operations = Arc::new(Semaphore::new(operations.clamp(1, MAX_ENVELOPE_OPERATIONS)));
        self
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
                .unwrap_data_key_cached(context, &parsed.wrapped)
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
        let parsed = parse_inner(&header, true)?;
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
                .unwrap_data_key_cached(context, &parsed.wrapped)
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
            let key =
                tokio::time::timeout(Duration::from_secs(2), self.keys.generate_data_key(context))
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
                return seal(&context, plaintext, key);
            }
            let plaintext = Zeroizing::new(plaintext.to_vec());
            tokio::task::spawn_blocking(move || {
                let _cpu = cpu;
                seal(&context, &plaintext, key)
            })
            .await
            .map_err(|_| Error::Dependency("encryption worker failed".into()))?
        })
        .await
        .map_err(|_| Error::Dependency("encryption deadline exceeded".into()))?
    }
    pub async fn decrypt(&self, context: &KeyContext, encoded: &[u8]) -> Result<Bytes> {
        self.decrypt_inner(context, encoded, || Bytes::copy_from_slice(encoded))
            .await
    }

    pub(crate) async fn decrypt_bytes(
        &self,
        context: &KeyContext,
        encoded: Bytes,
    ) -> Result<Bytes> {
        // Clone the buffer handle only after validation and CPU admission.
        self.decrypt_inner(context, &encoded, || encoded.clone())
            .await
    }

    async fn decrypt_inner(
        &self,
        context: &KeyContext,
        encoded: &[u8],
        worker_buffer: impl FnOnce() -> Bytes,
    ) -> Result<Bytes> {
        context.validate()?;
        let _admission = self
            .operations
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("decryption operations".into()))?;
        let parsed = parse(encoded)?;
        if parsed.info.index != context.index || parsed.info.object_key != context.object_key {
            return Err(corrupt("encrypted object identity mismatch"));
        }
        let Parsed { info, wrapped, .. } = parsed;
        tokio::time::timeout(Duration::from_secs(10), async {
            let (key, pending_cache) = self.unwrap_data_key_cached(context, &wrapped).await?;
            // The operation permit bounds this queue, and the read deadline
            // includes the time spent waiting for a CPU slot.
            let cpu = s3v_query::snapshot::checkpoint_cpu_trace::acquire(
                self.cpu.clone(),
                "decrypt",
                s3v_objstore::cpu_owner_label,
            )
            .await
            .map_err(|_| Error::Dependency("decryption CPU queue closed".into()))?;
            let cpu = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
                cpu,
                "decrypt",
                s3v_objstore::cpu_owner_label,
            );
            let opened = if encoded.len().saturating_sub(info.header_bytes as usize)
                <= SMALL_PAYLOAD_INLINE_BYTES
            {
                let _cpu = cpu;
                open_encoded(&info, encoded, key)?
            } else {
                let encoded = worker_buffer();
                tokio::task::spawn_blocking(move || {
                    let _cpu = cpu;
                    open_encoded(&info, &encoded, key)
                })
                .await
                .map_err(|_| Error::Dependency("decryption worker failed".into()))??
            };
            self.cache_authenticated_dek(context, &wrapped, pending_cache);
            Ok(opened)
        })
        .await
        .map_err(|_| Error::Dependency("decryption deadline exceeded".into()))?
    }
}

fn open_encoded(info: &EnvelopeInfo, encoded: &[u8], key: SecretKey) -> Result<Bytes> {
    let (header, body) = encoded.split_at(info.header_bytes as usize);
    open(info, header, body, key)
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
        crate::query::validate_id(&IndexId {
            tenant: tenant.clone(),
            index: "key_policy".into(),
        })?;
        if !self::key_id(&key_id) {
            return Err(Error::Invalid("invalid local key identifier".into()));
        }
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
        if state.keys.len() >= 32 {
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
        if wrapped.bytes.len() != 60 {
            return Err(corrupt("local wrapped key length"));
        }
        let state = self.state.read().await;
        let kek = state
            .keys
            .get(&wrapped.key_id)
            .ok_or_else(|| Error::Dependency("required key version unavailable".into()))?;
        let wrap_nonce: [u8; 12] = wrapped.bytes[..12]
            .try_into()
            .map_err(|_| corrupt("local wrapped key length"))?;
        let plaintext = Zeroizing::new(
            cipher(kek)?
                .decrypt(
                    &Nonce::from(wrap_nonce),
                    Payload {
                        msg: &wrapped.bytes[12..],
                        aad: &wrap_aad(&scope, &wrapped.key_id),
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
    fn envelope_algorithm_accepts_aes256_gcm_v1_and_rejects_reserved_or_unknown() {
        assert_eq!(
            EnvelopeAlgorithm::from_u16(ENVELOPE_ALG_AES256_GCM_V1).unwrap(),
            EnvelopeAlgorithm::Aes256GcmV1
        );
        for unsupported in [0u16, 2u16, 99u16] {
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
}
