#![forbid(unsafe_code)]
//! Authenticated `S3SE` envelope range descriptor wire type.
//!
//! Persists the exact detached `S3SE` envelope header bytes alongside the
//! immutable object identity (`encoded_bytes`, `plaintext_bytes`,
//! `object_sha256`, `header_sha256`) so cold encrypted range reads can plan
//! ciphertext chunk spans without a prerequisite header-probe round trip.
//! Cryptographic header parsing, scope verification, and AES-GCM chunk
//! authentication remain in the crypto layer.

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use bytes::Bytes;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use sha2::{Digest, Sha256};
use std::fmt;

use crate::FormatError;

/// Current wire format version for [`EnvelopeRangeDescriptor`].
pub const ENVELOPE_RANGE_DESCRIPTOR_VERSION: u8 = 1;

/// Maximum raw `S3SE` envelope header length accepted in a descriptor.
pub const MAX_ENVELOPE_RANGE_HEADER_BYTES: usize = 8 * 1024;

/// Maximum serialized base64 length for an 8 KiB raw header (`ceil(8192 / 3) * 4`).
const MAX_ENVELOPE_RANGE_HEADER_BASE64_BYTES: usize =
    MAX_ENVELOPE_RANGE_HEADER_BYTES.div_ceil(3) * 4;

/// Authenticated immutable-object range descriptor carrying detached `S3SE` header bytes.
#[derive(Clone, PartialEq, Eq)]
pub struct EnvelopeRangeDescriptor {
    version: u8,
    encoded_bytes: u64,
    plaintext_bytes: u64,
    object_sha256: [u8; 32],
    header_sha256: [u8; 32],
    header: Bytes,
}

impl EnvelopeRangeDescriptor {
    /// Construct a descriptor from an already-validated detached `S3SE` header and object identity.
    pub fn from_verified_header(
        encoded_bytes: u64,
        plaintext_bytes: u64,
        object_sha256: [u8; 32],
        header: Bytes,
    ) -> Result<Self, FormatError> {
        if encoded_bytes == 0 {
            return Err(FormatError::Corrupt(
                "envelope range descriptor encoded_bytes must be non-zero".into(),
            ));
        }
        if header.is_empty() || header.len() > MAX_ENVELOPE_RANGE_HEADER_BYTES {
            return Err(FormatError::Corrupt(format!(
                "envelope range descriptor header length {} out of bounds (1..={})",
                header.len(),
                MAX_ENVELOPE_RANGE_HEADER_BYTES
            )));
        }
        if (header.len() as u64) > encoded_bytes {
            return Err(FormatError::Corrupt(
                "envelope range descriptor header exceeds encoded_bytes".into(),
            ));
        }
        let header_sha256: [u8; 32] = Sha256::digest(&header).into();
        Ok(Self {
            version: ENVELOPE_RANGE_DESCRIPTOR_VERSION,
            encoded_bytes,
            plaintext_bytes,
            object_sha256,
            header_sha256,
            header,
        })
    }

    /// Construct a descriptor from explicit wire fields for corruption/compatibility testing.
    pub fn from_wire_parts(
        version: u8,
        encoded_bytes: u64,
        plaintext_bytes: u64,
        object_sha256: [u8; 32],
        header_sha256: [u8; 32],
        header: Bytes,
    ) -> Self {
        Self {
            version,
            encoded_bytes,
            plaintext_bytes,
            object_sha256,
            header_sha256,
            header,
        }
    }

    /// Validate structural invariants (version, bounds, and header SHA-256 consistency).
    pub fn validate_structure(&self) -> Result<(), FormatError> {
        if self.version != ENVELOPE_RANGE_DESCRIPTOR_VERSION {
            return Err(FormatError::Corrupt(format!(
                "unsupported envelope range descriptor version {}",
                self.version
            )));
        }
        if self.encoded_bytes == 0 {
            return Err(FormatError::Corrupt(
                "envelope range descriptor encoded_bytes must be non-zero".into(),
            ));
        }
        if self.header.is_empty() || self.header.len() > MAX_ENVELOPE_RANGE_HEADER_BYTES {
            return Err(FormatError::Corrupt(format!(
                "envelope range descriptor header length {} out of bounds",
                self.header.len()
            )));
        }
        if (self.header.len() as u64) > self.encoded_bytes {
            return Err(FormatError::Corrupt(
                "envelope range descriptor header exceeds encoded_bytes".into(),
            ));
        }
        let actual_sha: [u8; 32] = Sha256::digest(&self.header).into();
        if actual_sha != self.header_sha256 {
            return Err(FormatError::Corrupt(
                "envelope range descriptor header_sha256 mismatch".into(),
            ));
        }
        Ok(())
    }

    pub fn version(&self) -> u8 {
        self.version
    }

    pub fn encoded_bytes(&self) -> u64 {
        self.encoded_bytes
    }

    pub fn plaintext_bytes(&self) -> u64 {
        self.plaintext_bytes
    }

    pub fn object_sha256(&self) -> [u8; 32] {
        self.object_sha256
    }

    pub fn header_sha256(&self) -> [u8; 32] {
        self.header_sha256
    }

    pub fn header(&self) -> &[u8] {
        self.header.as_ref()
    }

    /// Clone the detached immutable header backing without copying raw bytes.
    pub fn header_bytes(&self) -> Bytes {
        self.header.clone()
    }

    /// Estimated heap bytes owned by this descriptor (excluding stack struct size).
    pub fn heap_bytes(&self) -> usize {
        self.header.len()
    }

    /// Approximate serialized JSON size for L1 directory budgeting.
    pub fn estimated_json_bytes(&self) -> usize {
        let base64_len = self.header.len().div_ceil(3) * 4;
        // Fixed keys, version, u64 lengths, two 64-char hex digests, quotes, and punctuation.
        240 + base64_len
    }
}

/// Redacted Debug implementation: never logs raw header or wrapped DEK bytes.
impl fmt::Debug for EnvelopeRangeDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnvelopeRangeDescriptor")
            .field("version", &self.version)
            .field("encoded_bytes", &self.encoded_bytes)
            .field("plaintext_bytes", &self.plaintext_bytes)
            .field("object_sha256", &encode_hex_32(&self.object_sha256))
            .field("header_sha256", &encode_hex_32(&self.header_sha256))
            .field("header_len", &self.header.len())
            .finish()
    }
}

/// Parse a 64-character lowercase/uppercase hex SHA-256 digest into 32 bytes.
pub fn decode_hex_sha256(hex: &str) -> Option<[u8; 32]> {
    decode_hex_sha256_inner(hex, true)
}

/// Parse a 64-character strictly lowercase hex SHA-256 digest into 32 bytes.
pub fn decode_lower_hex_sha256(hex: &str) -> Option<[u8; 32]> {
    decode_hex_sha256_inner(hex, false)
}

fn decode_hex_sha256_inner(hex: &str, allow_upper: bool) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (slot, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        let hi = decode_hex_nibble(pair[0], allow_upper)?;
        let lo = decode_hex_nibble(pair[1], allow_upper)?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

/// Encode a 32-byte SHA-256 digest as 64 lowercase hexadecimal characters.
pub fn encode_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_nibble(byte: u8, allow_upper: bool) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' if allow_upper => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnvelopeRangeDescriptorWire {
    version: u8,
    encoded_bytes: u64,
    plaintext_bytes: u64,
    object_sha256: String,
    header_sha256: String,
    header_b64: String,
}

impl Serialize for EnvelopeRangeDescriptor {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let wire = EnvelopeRangeDescriptorWire {
            version: self.version,
            encoded_bytes: self.encoded_bytes,
            plaintext_bytes: self.plaintext_bytes,
            object_sha256: encode_hex_32(&self.object_sha256),
            header_sha256: encode_hex_32(&self.header_sha256),
            header_b64: BASE64_STANDARD.encode(&self.header),
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EnvelopeRangeDescriptor {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = EnvelopeRangeDescriptorWire::deserialize(deserializer)?;
        if wire.version != ENVELOPE_RANGE_DESCRIPTOR_VERSION {
            return Err(de::Error::custom(format!(
                "unsupported envelope range descriptor version {}",
                wire.version
            )));
        }
        if wire.encoded_bytes == 0 {
            return Err(de::Error::custom(
                "envelope range descriptor encoded_bytes must be non-zero",
            ));
        }
        if wire.header_b64.is_empty()
            || wire.header_b64.len() > MAX_ENVELOPE_RANGE_HEADER_BASE64_BYTES
        {
            return Err(de::Error::custom(format!(
                "envelope range descriptor base64 header length {} out of bounds",
                wire.header_b64.len()
            )));
        }
        let object_sha256 = decode_hex_sha256(&wire.object_sha256)
            .ok_or_else(|| de::Error::custom("invalid envelope range descriptor object_sha256"))?;
        let header_sha256 = decode_hex_sha256(&wire.header_sha256)
            .ok_or_else(|| de::Error::custom("invalid envelope range descriptor header_sha256"))?;
        let header_vec = BASE64_STANDARD
            .decode(&wire.header_b64)
            .map_err(|_| de::Error::custom("invalid envelope range descriptor header_b64"))?;
        if header_vec.is_empty() || header_vec.len() > MAX_ENVELOPE_RANGE_HEADER_BYTES {
            return Err(de::Error::custom(format!(
                "envelope range descriptor decoded header length {} out of bounds",
                header_vec.len()
            )));
        }
        if (header_vec.len() as u64) > wire.encoded_bytes {
            return Err(de::Error::custom(
                "envelope range descriptor header exceeds encoded_bytes",
            ));
        }
        let actual_sha: [u8; 32] = Sha256::digest(&header_vec).into();
        if actual_sha != header_sha256 {
            return Err(de::Error::custom(
                "envelope range descriptor header_sha256 mismatch",
            ));
        }
        Ok(Self {
            version: wire.version,
            encoded_bytes: wire.encoded_bytes,
            plaintext_bytes: wire.plaintext_bytes,
            object_sha256,
            header_sha256,
            header: Bytes::from(header_vec),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_range_descriptor_roundtrip_and_redacted_debug() {
        let header = Bytes::from_static(b"S3SE-secret-wrapped-dek-payload");
        let object_sha = [0xab; 32];
        let desc = EnvelopeRangeDescriptor::from_verified_header(1024, 512, object_sha, header)
            .expect("valid descriptor");
        desc.validate_structure().expect("valid structure");

        let debug = format!("{desc:?}");
        assert!(
            !debug.contains("secret-wrapped-dek"),
            "Debug must redact raw header bytes: {debug}"
        );
        assert!(debug.contains("header_len: 31"));

        let json = serde_json::to_string(&desc).expect("serialize");
        assert!(json.contains("header_b64"));
        let decoded: EnvelopeRangeDescriptor = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, desc);
    }

    #[test]
    fn envelope_range_descriptor_rejects_bad_version_oversized_and_tampered_digest() {
        let header = Bytes::from_static(b"S3SE-header");
        let desc =
            EnvelopeRangeDescriptor::from_verified_header(256, 128, [0x11; 32], header.clone())
                .unwrap();
        let raw = serde_json::to_string(&desc).unwrap();

        // Unsupported version
        let bad_ver = raw.replace("\"version\":1", "\"version\":2");
        assert!(serde_json::from_str::<EnvelopeRangeDescriptor>(&bad_ver).is_err());

        // Tampered header_sha256
        let bad_sha = EnvelopeRangeDescriptor::from_wire_parts(
            ENVELOPE_RANGE_DESCRIPTOR_VERSION,
            256,
            128,
            [0x11; 32],
            [0x22; 32],
            header,
        );
        assert!(bad_sha.validate_structure().is_err());
        let bad_sha_json = serde_json::to_string(&bad_sha).unwrap();
        assert!(serde_json::from_str::<EnvelopeRangeDescriptor>(&bad_sha_json).is_err());

        // Oversized header
        let too_big = Bytes::from(vec![0u8; MAX_ENVELOPE_RANGE_HEADER_BYTES + 1]);
        assert!(
            EnvelopeRangeDescriptor::from_verified_header(65536, 32768, [0x11; 32], too_big)
                .is_err()
        );

        // Header exceeding encoded_bytes
        assert!(
            EnvelopeRangeDescriptor::from_verified_header(
                4,
                2,
                [0x11; 32],
                Bytes::from_static(b"12345")
            )
            .is_err()
        );
    }

    #[test]
    fn hex_sha256_decoders_distinguish_case_sensitivity() {
        let digest = [0xab; 32];
        let lower = encode_hex_32(&digest);
        let upper = lower.to_ascii_uppercase();
        assert_eq!(decode_hex_sha256(&lower), Some(digest));
        assert_eq!(decode_hex_sha256(&upper), Some(digest));
        assert_eq!(decode_lower_hex_sha256(&lower), Some(digest));
        assert_eq!(decode_lower_hex_sha256(&upper), None);
        assert_eq!(decode_lower_hex_sha256("abcd"), None);
    }
}
