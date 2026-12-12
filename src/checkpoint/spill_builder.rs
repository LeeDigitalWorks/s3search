//! Encrypted streaming local spill buffer for two-level hierarchical checkpoint builds.
use super::corrupt;
use crate::{
    Error, Result,
    model::{Document, MAX_BATCH_BYTES, VersionedDocument},
};
use aes_gcm::{
    Aes256Gcm, KeyInit, Nonce,
    aead::{Aead, Payload},
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};
use zeroize::{Zeroize, Zeroizing};

pub(super) const SPILL_FLUSH_TARGET_BYTES: usize = 64 * 1024;
const MAX_SPILL_CIPHERTEXT_BYTES: usize = MAX_BATCH_BYTES + 256 * 1024;
const SPILL_AAD_TAG: &[u8] = b"S3SW_SPILL_V1";

pub(super) fn spill_io(err: std::io::Error) -> Error {
    Error::Dependency(format!("checkpoint spill I/O: {err}"))
}

pub(super) fn new_ephemeral_cipher() -> Result<(Zeroizing<[u8; 32]>, Aes256Gcm)> {
    let mut key = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut *key)
        .map_err(|_| Error::Dependency("cryptographic entropy unavailable".into()))?;
    let cipher = Aes256Gcm::new_from_slice(&*key)
        .map_err(|_| Error::Dependency("ephemeral spill cipher key size".into()))?;
    Ok((key, cipher))
}

pub(super) fn write_encrypted_frame(
    path: &Path,
    cipher: &Aes256Gcm,
    stream_id: u32,
    frame_seq: u64,
    plaintext: &[u8],
) -> Result<()> {
    let nonce_bytes = spill_nonce(stream_id, frame_seq);
    let aad = spill_aad(stream_id, frame_seq);
    let ciphertext = cipher
        .encrypt(
            &Nonce::from(nonce_bytes),
            Payload {
                msg: plaintext,
                aad: &aad,
            },
        )
        .map_err(|_| Error::Dependency("spill frame encryption failed".into()))?;
    let ct_len = u32::try_from(ciphertext.len())
        .map_err(|_| Error::Capacity("spill frame ciphertext exceeds u32".into()))?;

    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path).map_err(spill_io)?;
    file.write_all(&frame_seq.to_le_bytes()).map_err(spill_io)?;
    file.write_all(&ct_len.to_le_bytes()).map_err(spill_io)?;
    file.write_all(&ciphertext).map_err(spill_io)?;
    file.flush().map_err(spill_io)?;
    Ok(())
}

pub(super) fn read_next_encrypted_frame(
    file: &mut File,
    cipher: &Aes256Gcm,
    stream_id: u32,
    expected_seq: u64,
) -> Result<Option<Zeroizing<Vec<u8>>>> {
    let mut header = [0u8; 12];
    let read = file.read(&mut header).map_err(spill_io)?;
    if read == 0 {
        return Ok(None);
    }
    if read < header.len() {
        file.read_exact(&mut header[read..])
            .map_err(|_| corrupt("truncated spill frame header"))?;
    }
    let seq = u64::from_le_bytes(header[..8].try_into().expect("8 bytes"));
    if seq != expected_seq {
        return Err(corrupt("out-of-order or replayed spill frame"));
    }
    let ct_len = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes")) as usize;
    if ct_len == 0 || ct_len > MAX_SPILL_CIPHERTEXT_BYTES {
        return Err(corrupt("spill frame length out of bounds"));
    }
    let mut ciphertext = vec![0u8; ct_len];
    file.read_exact(&mut ciphertext)
        .map_err(|_| corrupt("truncated spill frame body"))?;
    let nonce_bytes = spill_nonce(stream_id, seq);
    let aad = spill_aad(stream_id, seq);
    let plaintext = Zeroizing::new(
        cipher
            .decrypt(
                &Nonce::from(nonce_bytes),
                Payload {
                    msg: &ciphertext,
                    aad: &aad,
                },
            )
            .map_err(|_| corrupt("spill frame authentication failed"))?,
    );
    Ok(Some(plaintext))
}

/// Isolated `0700` temporary directory for one checkpoint build; removed on drop.
pub(super) struct SpillDirGuard(PathBuf);

impl SpillDirGuard {
    pub(super) fn new(base_dir: Option<&Path>) -> Result<Self> {
        let root = base_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(std::env::temp_dir);
        if let Some(dir) = base_dir {
            std::fs::create_dir_all(dir).map_err(spill_io)?;
        }
        let path = root.join(format!("s3search-spill-{}", uuid::Uuid::new_v4()));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path).map_err(spill_io)?;
        Ok(Self(path))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for SpillDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn spill_nonce(l0: u32, frame_seq: u64) -> [u8; 12] {
    let mut nonce = [0u8; 12];
    nonce[..4].copy_from_slice(&l0.to_be_bytes());
    nonce[4..].copy_from_slice(&frame_seq.to_be_bytes());
    nonce
}

fn spill_aad(l0: u32, frame_seq: u64) -> [u8; 25] {
    let mut aad = [0u8; 25];
    aad[..SPILL_AAD_TAG.len()].copy_from_slice(SPILL_AAD_TAG);
    aad[SPILL_AAD_TAG.len()..SPILL_AAD_TAG.len() + 4].copy_from_slice(&l0.to_le_bytes());
    aad[SPILL_AAD_TAG.len() + 4..].copy_from_slice(&frame_seq.to_le_bytes());
    aad
}

pub(super) fn encode_spill_entry(
    buf: &mut Vec<u8>,
    l1: u32,
    record: &VersionedDocument,
) -> Result<()> {
    let key_bytes = record.document.key.as_bytes();
    let key_len = u32::try_from(key_bytes.len())
        .map_err(|_| Error::Invalid("spill record key exceeds u32".into()))?;
    let dim = u32::try_from(record.document.vector.len())
        .map_err(|_| Error::Invalid("spill vector dimension exceeds u32".into()))?;
    let text_bytes = record.document.text.as_deref().map(str::as_bytes);
    let text_len = match text_bytes {
        Some(bytes) => u32::try_from(bytes.len())
            .map_err(|_| Error::Invalid("spill text exceeds u32".into()))?,
        None => u32::MAX,
    };
    let meta_bytes = if record.document.metadata.is_empty() {
        Vec::new()
    } else {
        serde_json::to_vec(&record.document.metadata)?
    };
    let meta_len = u32::try_from(meta_bytes.len())
        .map_err(|_| Error::Invalid("spill metadata exceeds u32".into()))?;

    buf.extend_from_slice(&l1.to_le_bytes());
    buf.extend_from_slice(&record.sequence.to_le_bytes());
    buf.extend_from_slice(&key_len.to_le_bytes());
    buf.extend_from_slice(key_bytes);
    buf.extend_from_slice(&dim.to_le_bytes());
    for &value in &record.document.vector {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    buf.extend_from_slice(&text_len.to_le_bytes());
    if let Some(bytes) = text_bytes {
        buf.extend_from_slice(bytes);
    }
    buf.extend_from_slice(&meta_len.to_le_bytes());
    buf.extend_from_slice(&meta_bytes);
    Ok(())
}

fn take_bytes<'a>(cursor: &mut &'a [u8], len: usize) -> Result<&'a [u8]> {
    if cursor.len() < len {
        return Err(corrupt("truncated spill record entry"));
    }
    let (head, rest) = cursor.split_at(len);
    *cursor = rest;
    Ok(head)
}

fn take_u32(cursor: &mut &[u8]) -> Result<u32> {
    let bytes = take_bytes(cursor, 4)?;
    Ok(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

fn take_u64(cursor: &mut &[u8]) -> Result<u64> {
    let bytes = take_bytes(cursor, 8)?;
    Ok(u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
}

pub(super) fn decode_spill_frame(
    plaintext: &[u8],
    out: &mut Vec<(usize, VersionedDocument)>,
) -> Result<()> {
    let mut cursor = plaintext;
    while !cursor.is_empty() {
        let l1 = take_u32(&mut cursor)? as usize;
        let sequence = take_u64(&mut cursor)?;
        let key_len = take_u32(&mut cursor)? as usize;
        let key = std::str::from_utf8(take_bytes(&mut cursor, key_len)?)
            .map_err(|_| corrupt("non-utf8 spill record key"))?
            .to_owned();
        let dim = take_u32(&mut cursor)? as usize;
        let vec_bytes_len = dim
            .checked_mul(4)
            .ok_or_else(|| corrupt("spill vector dimension overflow"))?;
        let vec_bytes = take_bytes(&mut cursor, vec_bytes_len)?;
        let mut vector = Vec::with_capacity(dim);
        for chunk in vec_bytes.chunks_exact(4) {
            vector.push(f32::from_le_bytes(chunk.try_into().expect("4 bytes")));
        }
        let text_len = take_u32(&mut cursor)?;
        let text = if text_len == u32::MAX {
            None
        } else {
            let bytes = take_bytes(&mut cursor, text_len as usize)?;
            Some(
                std::str::from_utf8(bytes)
                    .map_err(|_| corrupt("non-utf8 spill record text"))?
                    .to_owned(),
            )
        };
        let meta_len = take_u32(&mut cursor)? as usize;
        let metadata: BTreeMap<String, Value> = if meta_len == 0 {
            BTreeMap::new()
        } else {
            let bytes = take_bytes(&mut cursor, meta_len)?;
            serde_json::from_slice(bytes).map_err(|_| corrupt("invalid spill record metadata"))?
        };
        out.push((
            l1,
            VersionedDocument {
                sequence,
                document: Document {
                    key,
                    vector,
                    text,
                    metadata,
                },
            },
        ));
    }
    Ok(())
}

struct PartitionBuffer {
    buffer: Zeroizing<Vec<u8>>,
    next_frame_seq: u64,
    record_count: usize,
}

impl PartitionBuffer {
    fn new() -> Self {
        Self {
            buffer: Zeroizing::new(Vec::new()),
            next_frame_seq: 0,
            record_count: 0,
        }
    }
}

struct PartitionExpectation {
    frame_count: u64,
    record_count: usize,
}

/// Encrypted partitioned local spill writer (`Aes256Gcm` with per-build ephemeral key).
pub(super) struct PartitionSpillWriter {
    guard: SpillDirGuard,
    key: Zeroizing<[u8; 32]>,
    cipher: Aes256Gcm,
    partitions: Vec<PartitionBuffer>,
}

impl PartitionSpillWriter {
    pub(super) fn new(base_dir: Option<&Path>, partition_count: usize) -> Result<Self> {
        u32::try_from(partition_count)
            .map_err(|_| Error::Invalid("spill partition count exceeds u32".into()))?;
        let guard = SpillDirGuard::new(base_dir)?;
        let (key, cipher) = new_ephemeral_cipher()?;
        let partitions = (0..partition_count)
            .map(|_| PartitionBuffer::new())
            .collect();
        Ok(Self {
            guard,
            key,
            cipher,
            partitions,
        })
    }

    pub(super) fn push(&mut self, l0: usize, l1: usize, record: &VersionedDocument) -> Result<()> {
        let l1 = u32::try_from(l1).map_err(|_| Error::Invalid("spill L1 exceeds u32".into()))?;
        let l0_u32 =
            u32::try_from(l0).map_err(|_| Error::Invalid("spill L0 exceeds u32".into()))?;
        if l0 >= self.partitions.len() {
            return Err(Error::Invalid("spill L0 partition out of bounds".into()));
        }
        {
            let part = &mut self.partitions[l0];
            if part.buffer.len() >= SPILL_FLUSH_TARGET_BYTES {
                Self::flush_partition_buffer(&self.guard, &self.cipher, l0_u32, part)?;
            }
            encode_spill_entry(&mut part.buffer, l1, record)?;
            part.record_count += 1;
            if part.buffer.len() >= SPILL_FLUSH_TARGET_BYTES {
                Self::flush_partition_buffer(&self.guard, &self.cipher, l0_u32, part)?;
            }
        }
        Ok(())
    }

    fn flush_partition_buffer(
        guard: &SpillDirGuard,
        cipher: &Aes256Gcm,
        l0: u32,
        part: &mut PartitionBuffer,
    ) -> Result<()> {
        if part.buffer.is_empty() {
            return Ok(());
        }
        let seq = part.next_frame_seq;
        part.next_frame_seq = seq
            .checked_add(1)
            .ok_or_else(|| Error::Capacity("spill frame sequence overflow".into()))?;
        let path = guard.path().join(format!("l0_{l0}.spill"));
        write_encrypted_frame(&path, cipher, l0, seq, &part.buffer[..])?;
        part.buffer.zeroize();
        Ok(())
    }

    pub(super) fn finish_all(mut self) -> Result<PartitionSpillReader> {
        let mut expectations = Vec::with_capacity(self.partitions.len());
        for (l0, part) in self.partitions.iter_mut().enumerate() {
            let l0_u32 = l0 as u32;
            Self::flush_partition_buffer(&self.guard, &self.cipher, l0_u32, part)?;
            expectations.push(PartitionExpectation {
                frame_count: part.next_frame_seq,
                record_count: part.record_count,
            });
        }
        Ok(PartitionSpillReader {
            guard: self.guard,
            _key: self.key,
            cipher: self.cipher,
            expectations,
        })
    }
}

/// Authenticated partition spill reader that decrypts and unlinks each `L0` file on read.
pub(super) struct PartitionSpillReader {
    guard: SpillDirGuard,
    _key: Zeroizing<[u8; 32]>,
    cipher: Aes256Gcm,
    expectations: Vec<PartitionExpectation>,
}

impl PartitionSpillReader {
    pub(super) fn take_partition(&mut self, l0: usize) -> Result<Vec<(usize, VersionedDocument)>> {
        let Some(expectation) = self.expectations.get_mut(l0) else {
            return Err(Error::Invalid("spill partition out of bounds".into()));
        };
        let expected_frames = expectation.frame_count;
        let expected_records = expectation.record_count;
        if expected_frames == 0 {
            if expected_records != 0 {
                return Err(corrupt("missing spill frames for non-empty partition"));
            }
            return Ok(Vec::new());
        }

        let l0_u32 =
            u32::try_from(l0).map_err(|_| Error::Invalid("spill L0 exceeds u32".into()))?;
        let path = self.guard.path().join(format!("l0_{l0}.spill"));
        let mut file = File::open(&path).map_err(|_| corrupt("missing partition spill file"))?;
        let mut records = Vec::with_capacity(expected_records);
        let mut seen_frames = 0u64;

        while let Some(plaintext) =
            read_next_encrypted_frame(&mut file, &self.cipher, l0_u32, seen_frames)?
        {
            decode_spill_frame(&plaintext, &mut records)?;
            seen_frames += 1;
        }

        drop(file);
        let _ = std::fs::remove_file(&path);
        if seen_frames != expected_frames || records.len() != expected_records {
            return Err(corrupt("spill partition frame or record count mismatch"));
        }
        expectation.frame_count = 0;
        expectation.record_count = 0;
        Ok(records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_doc(idx: usize, dim: usize, secret_tag: &str) -> VersionedDocument {
        VersionedDocument {
            sequence: (idx + 1) as u64,
            document: Document {
                key: format!("{secret_tag}-key-{idx:04}"),
                vector: (0..dim).map(|d| (idx + d) as f32 * 0.25).collect(),
                text: Some(format!("{secret_tag}-body-payload-{idx}")),
                metadata: BTreeMap::from([
                    ("part".into(), Value::from((idx % 3) as u64)),
                    (
                        "label".into(),
                        Value::String(format!("{secret_tag}-meta-{idx}")),
                    ),
                ]),
            },
        }
    }

    #[test]
    fn spill_roundtrip_encrypts_detects_tamper_and_cleans_up_on_drop() {
        let base = std::env::temp_dir().join(format!("s3v-spill-test-{}", uuid::Uuid::new_v4()));
        let mut writer = PartitionSpillWriter::new(Some(&base), 4).unwrap();
        let spill_dir = writer.guard.path().to_path_buf();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&spill_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700);
        }

        let needle = "confidential_plaintext_needle";
        let mut expected_l0 = Vec::new();
        for i in 0..160usize {
            let doc = synthetic_doc(i, 256, needle);
            if i % 2 == 0 {
                writer.push(0, i % 5, &doc).unwrap();
                expected_l0.push((i % 5, doc));
            } else {
                writer.push(2, i % 3, &doc).unwrap();
            }
        }
        // 80 * ~1.1 KiB > 64 KiB triggers automatic mid-stream encrypted frame flush before finish_all.
        assert!(spill_dir.join("l0_0.spill").exists());
        let mut reader = writer.finish_all().unwrap();
        let l0_path = spill_dir.join("l0_0.spill");
        let on_disk = std::fs::read(&l0_path).unwrap();
        assert!(
            !on_disk
                .windows(needle.len())
                .any(|window| window == needle.as_bytes()),
            "spill file on disk must never contain plaintext keys, text, or metadata"
        );
        assert!(reader.take_partition(1).unwrap().is_empty());

        // Copy spill file before reading, tamper 1 byte, and confirm Err(Error::Corrupt(_)).
        let backup = on_disk.clone();
        let mut tampered = backup.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0xff;
        std::fs::write(&l0_path, &tampered).unwrap();
        assert!(matches!(reader.take_partition(0), Err(Error::Corrupt(_))));

        // Restore truncated copy and confirm truncation fails closed with Err(Error::Corrupt(_)).
        std::fs::write(&l0_path, &backup[..backup.len() - 10]).unwrap();
        assert!(matches!(reader.take_partition(0), Err(Error::Corrupt(_))));

        // Restore valid ciphertext and confirm exact roundtrip + immediate unlink.
        std::fs::write(&l0_path, &backup).unwrap();
        let recovered = reader.take_partition(0).unwrap();
        assert_eq!(recovered, expected_l0);
        assert!(
            !l0_path.exists(),
            "spill file must unlink after take_partition"
        );

        let remaining = reader.take_partition(2).unwrap();
        assert_eq!(remaining.len(), 80);
        assert!(!spill_dir.join("l0_2.spill").exists());

        drop(reader);
        assert!(
            !spill_dir.exists(),
            "SpillDirGuard must delete directory on Drop"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
