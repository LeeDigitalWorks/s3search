use super::{
    MIN_ENTRY_CHARGE, State,
    policy::{CachedFile, Entries, ManifestEntry, ManifestQueue},
};
use s3v_format::layout::{MAX_OBJECT_BYTES, checksum};
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    ffi::OsString,
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub(super) const PERSISTENT_SUBDIR: &str = "ciphertext";
pub(super) const ENTRIES_SUBDIR: &str = "entries";
pub(super) const DIR_LOCK_FILE: &str = ".lock";
pub(super) const MANIFEST_FILE: &str = "manifest.v1";
pub(super) const MANIFEST_WAL_FILE: &str = "manifest.wal";
const MANIFEST_TEMP_PREFIX: &str = "manifest.v1.tmp";
const MANIFEST_HEADER_PREFIX: &str = "S3SEARCH_DISK_CACHE_MANIFEST\tv1\t";
const MAX_MANIFEST_BYTES: usize = 32 * 1024 * 1024;
pub(super) const MAX_PERSISTENT_ENTRIES: usize = 131_072;
pub(super) const WAL_COMPACT_OPS: usize = 256;
pub(super) const WAL_COMPACT_BYTES: usize = 4 * 1024 * 1024;

pub(super) enum WalOp {
    Insert {
        op_seq: u64,
        entry: ManifestEntry,
    },
    Remove {
        op_seq: u64,
        digest: String,
        generation: u64,
    },
}

impl WalOp {
    pub(super) fn op_seq(&self) -> u64 {
        match self {
            Self::Insert { op_seq, .. } | Self::Remove { op_seq, .. } => *op_seq,
        }
    }
}

#[derive(Default)]
pub(super) struct ManifestWriter {
    pub(super) wal_ops: usize,
    pub(super) wal_bytes: usize,
}

fn is_valid_hex_digest(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn encode_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn parse_hex_32(raw: &str) -> Option<[u8; 32]> {
    if !is_valid_hex_digest(raw) {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = raw.as_bytes();
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[idx] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn parse_optional_entry_meta<'a>(
    mut parts: impl Iterator<Item = &'a str>,
    charge: u64,
) -> Option<(Option<u64>, Option<[u8; 32]>)> {
    let Some(stored_raw) = parts.next() else {
        // Legacy 5-column manifest / 6-field WAL format without persisted metadata.
        return Some((None, None));
    };
    let header_raw = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let stored_bytes = if stored_raw == "-" {
        None
    } else {
        let n = stored_raw.parse::<u64>().ok()?;
        if n == 0
            || n > MAX_OBJECT_BYTES as u64
            || n.checked_next_multiple_of(MIN_ENTRY_CHARGE) != Some(charge)
        {
            return None;
        }
        Some(n)
    };
    let header_sha256 = if header_raw == "-" {
        None
    } else {
        stored_bytes?;
        Some(parse_hex_32(header_raw)?)
    };
    Some((stored_bytes, header_sha256))
}

pub(super) fn entry_blob_path(entries_dir: &Path, digest: &str, generation: u64) -> PathBuf {
    entries_dir.join(format!("{digest}-{generation}.blob"))
}

pub(super) fn sync_dir(dir: &Path) {
    if let Ok(handle) = File::open(dir) {
        let _ = handle.sync_all();
    }
}

fn cleanup_stale_manifest_temps(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with(MANIFEST_TEMP_PREFIX) || name_str.starts_with(".tmp") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

pub(super) fn encode_manifest(snapshot_seq: u64, snapshot: &[ManifestEntry]) -> Vec<u8> {
    let mut payload = String::with_capacity(64 + snapshot.len() * 96 + 80);
    payload.push_str(MANIFEST_HEADER_PREFIX);
    payload.push_str(&snapshot_seq.to_string());
    payload.push('\n');
    for entry in snapshot {
        payload.push_str(entry.queue.code());
        payload.push('\t');
        payload.push_str(&entry.hits.to_string());
        payload.push('\t');
        payload.push_str(&entry.digest);
        payload.push('\t');
        payload.push_str(&entry.charge.to_string());
        payload.push('\t');
        payload.push_str(&entry.generation.to_string());
        payload.push('\t');
        if let Some(stored_bytes) = entry.stored_bytes {
            payload.push_str(&stored_bytes.to_string());
        } else {
            payload.push('-');
        }
        payload.push('\t');
        if let Some(header_sha256) = entry.header_sha256.as_ref() {
            payload.push_str(&encode_hex_32(header_sha256));
        } else {
            payload.push('-');
        }
        payload.push('\n');
    }
    let digest = checksum(payload.as_bytes());
    payload.push_str("SHA256\t");
    payload.push_str(&digest);
    payload.push('\n');
    payload.into_bytes()
}

pub(super) fn parse_manifest(bytes: &[u8]) -> Option<(u64, Vec<ManifestEntry>)> {
    let text = std::str::from_utf8(bytes).ok()?;
    let without_trailing_newline = text.strip_suffix('\n')?;
    let (body_and_nl, checksum_line) = without_trailing_newline.rsplit_once('\n')?;
    let expected_checksum = checksum_line.strip_prefix("SHA256\t")?;
    if !is_valid_hex_digest(expected_checksum) {
        return None;
    }
    let body_with_nl_len = body_and_nl.len() + 1;
    if checksum(&bytes[..body_with_nl_len]) != expected_checksum {
        return None;
    }
    let full_body = &text[..body_with_nl_len];
    let (header_line, entries_body) = full_body.split_once('\n')?;
    let snapshot_seq = header_line
        .strip_prefix(MANIFEST_HEADER_PREFIX)?
        .parse::<u64>()
        .ok()?;
    let mut parsed = Vec::new();
    for line in entries_body.lines() {
        let mut parts = line.split('\t');
        let queue = ManifestQueue::parse(parts.next()?)?;
        let hits = parts.next()?.parse::<u8>().ok()?;
        let digest = parts.next()?;
        let charge = parts.next()?.parse::<u64>().ok()?;
        let generation = parts.next()?.parse::<u64>().ok()?;
        if !is_valid_hex_digest(digest)
            || charge == 0
            || !charge.is_multiple_of(MIN_ENTRY_CHARGE)
            || generation == 0
        {
            continue;
        }
        let Some((stored_bytes, header_sha256)) = parse_optional_entry_meta(parts, charge) else {
            continue;
        };
        parsed.push(ManifestEntry {
            queue,
            hits,
            digest: digest.to_owned(),
            charge,
            generation,
            stored_bytes,
            header_sha256,
        });
    }
    Some((snapshot_seq, parsed))
}

pub(super) fn encode_wal_op(op: &WalOp) -> String {
    let mut line = match op {
        WalOp::Insert { op_seq, entry } => {
            let stored = entry
                .stored_bytes
                .map_or_else(|| "-".to_owned(), |n| n.to_string());
            let header = entry
                .header_sha256
                .as_ref()
                .map_or_else(|| "-".to_owned(), encode_hex_32);
            format!(
                "+\t{op_seq}\t{}\t{}\t{}\t{}\t{}\t{stored}\t{header}",
                entry.queue.code(),
                entry.hits,
                entry.digest,
                entry.charge,
                entry.generation,
            )
        }
        WalOp::Remove {
            op_seq,
            digest,
            generation,
        } => format!("-\t{op_seq}\t{digest}\t{generation}"),
    };
    let tag = &checksum(line.as_bytes())[..16];
    line.push('\t');
    line.push_str(tag);
    line.push('\n');
    line
}

pub(super) fn parse_wal_lines(bytes: &[u8]) -> (Vec<WalOp>, bool) {
    let mut ops = Vec::new();
    let mut truncated = !bytes.is_empty() && !bytes.ends_with(b"\n");
    for raw_line in bytes.split(|b| *b == b'\n') {
        if raw_line.is_empty() {
            continue;
        }
        let Ok(line) = std::str::from_utf8(raw_line) else {
            truncated = true;
            break;
        };
        let Some((body, tag)) = line.rsplit_once('\t') else {
            truncated = true;
            break;
        };
        if tag.len() != 16
            || !tag.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            || &checksum(body.as_bytes())[..16] != tag
        {
            truncated = true;
            break;
        }
        let mut parts = body.split('\t');
        match parts.next() {
            Some("+") => {
                let Some(op_seq) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
                    truncated = true;
                    break;
                };
                let Some(queue) = parts.next().and_then(ManifestQueue::parse) else {
                    truncated = true;
                    break;
                };
                let Some(hits) = parts.next().and_then(|s| s.parse::<u8>().ok()) else {
                    truncated = true;
                    break;
                };
                let Some(digest) = parts.next() else {
                    truncated = true;
                    break;
                };
                let Some(charge) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
                    truncated = true;
                    break;
                };
                let Some(generation) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
                    truncated = true;
                    break;
                };
                if !is_valid_hex_digest(digest)
                    || charge == 0
                    || !charge.is_multiple_of(MIN_ENTRY_CHARGE)
                    || generation == 0
                {
                    truncated = true;
                    break;
                }
                let Some((stored_bytes, header_sha256)) = parse_optional_entry_meta(parts, charge)
                else {
                    truncated = true;
                    break;
                };
                ops.push(WalOp::Insert {
                    op_seq,
                    entry: ManifestEntry {
                        queue,
                        hits,
                        digest: digest.to_owned(),
                        charge,
                        generation,
                        stored_bytes,
                        header_sha256,
                    },
                });
            }
            Some("-") => {
                let Some(op_seq) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
                    truncated = true;
                    break;
                };
                let Some(digest) = parts.next() else {
                    truncated = true;
                    break;
                };
                let Some(generation) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
                    truncated = true;
                    break;
                };
                if parts.next().is_some() || !is_valid_hex_digest(digest) || generation == 0 {
                    truncated = true;
                    break;
                }
                ops.push(WalOp::Remove {
                    op_seq,
                    digest: digest.to_owned(),
                    generation,
                });
            }
            _ => {
                truncated = true;
                break;
            }
        }
    }
    (ops, truncated)
}

fn cached_blob_file_len(
    meta_cache: &mut HashMap<(String, u64), Option<u64>>,
    entries_dir: &Path,
    digest: &str,
    generation: u64,
) -> Option<u64> {
    let key = (digest.to_owned(), generation);
    if let Some(&cached) = meta_cache.get(&key) {
        return cached;
    }
    let blob_path = entry_blob_path(entries_dir, digest, generation);
    let len = std::fs::metadata(&blob_path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|meta| meta.len());
    meta_cache.insert(key, len);
    len
}

fn reloaded_blob_metadata_bytes(entry: &ManifestEntry, file_len: u64) -> Option<u64> {
    match entry.stored_bytes {
        Some(expected) => (file_len == expected).then_some(expected),
        None => (file_len > 0
            && file_len <= MAX_OBJECT_BYTES as u64
            && file_len.checked_next_multiple_of(MIN_ENTRY_CHARGE) == Some(entry.charge))
        .then_some(file_len),
    }
}

fn verify_legacy_blob_content(
    blob_path: &Path,
    expected_len: u64,
    digest: &str,
    charge: u64,
) -> bool {
    if expected_len == 0
        || expected_len > MAX_OBJECT_BYTES as u64
        || expected_len.checked_next_multiple_of(MIN_ENTRY_CHARGE) != Some(charge)
    {
        return false;
    }
    let Ok(file) = File::open(blob_path) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    if !meta.is_file() || meta.len() != expected_len {
        return false;
    }
    let mut bytes = Vec::with_capacity(expected_len as usize);
    if file
        .take(expected_len.saturating_add(1))
        .read_to_end(&mut bytes)
        .is_err()
    {
        return false;
    }
    bytes.len() as u64 == expected_len && bytes.starts_with(b"S3SE") && checksum(&bytes) == digest
}

pub(super) fn write_manifest_atomic(
    root: &Path,
    manifest_path: &Path,
    snapshot_seq: u64,
    snapshot: &[ManifestEntry],
) -> std::io::Result<()> {
    let encoded = encode_manifest(snapshot_seq, snapshot);
    let mut file = tempfile::Builder::new()
        .prefix(MANIFEST_TEMP_PREFIX)
        .tempfile_in(root)?;
    file.write_all(&encoded)?;
    file.flush()?;
    file.as_file().sync_all()?;
    super::advise_dont_need(file.as_file(), 0, encoded.len() as u64);
    file.persist(manifest_path).map_err(|err| err.error)?;
    sync_dir(root);
    Ok(())
}

pub(super) fn load_persistent_state(
    root: &Path,
    entries_dir: &Path,
    manifest_path: &Path,
    wal_path: &Path,
    capacity_bytes: u64,
    max_entries: usize,
) -> std::io::Result<(State, u64)> {
    let mut legacy_verify_calls = 0usize;
    load_persistent_state_inner(
        root,
        entries_dir,
        manifest_path,
        wal_path,
        capacity_bytes,
        max_entries,
        &mut legacy_verify_calls,
    )
}

#[cfg(test)]
pub(super) fn load_persistent_state_counting(
    root: &Path,
    entries_dir: &Path,
    manifest_path: &Path,
    wal_path: &Path,
    capacity_bytes: u64,
    max_entries: usize,
) -> std::io::Result<(State, u64, usize)> {
    let mut legacy_verify_calls = 0usize;
    let (state, next_gen) = load_persistent_state_inner(
        root,
        entries_dir,
        manifest_path,
        wal_path,
        capacity_bytes,
        max_entries,
        &mut legacy_verify_calls,
    )?;
    Ok((state, next_gen, legacy_verify_calls))
}

fn load_persistent_state_inner(
    root: &Path,
    entries_dir: &Path,
    manifest_path: &Path,
    wal_path: &Path,
    capacity_bytes: u64,
    max_entries: usize,
    legacy_verify_calls: &mut usize,
) -> std::io::Result<(State, u64)> {
    std::fs::create_dir_all(entries_dir)?;
    cleanup_stale_manifest_temps(root);

    let mut needs_compact = false;
    let mut manifest_broken = false;
    let (snapshot_seq, parsed_entries) = match File::open(manifest_path) {
        Ok(file) => {
            let mut bytes = Vec::new();
            let read_res = (&file)
                .take((MAX_MANIFEST_BYTES as u64).saturating_add(1))
                .read_to_end(&mut bytes);
            super::advise_dont_need(&file, 0, bytes.len() as u64);
            read_res?;
            if bytes.len() > MAX_MANIFEST_BYTES {
                let _ = std::fs::remove_file(manifest_path);
                let _ = std::fs::remove_file(wal_path);
                manifest_broken = true;
                (0, Vec::new())
            } else if let Some((seq, entries)) = parse_manifest(&bytes) {
                (seq, entries)
            } else {
                let _ = std::fs::remove_file(manifest_path);
                let _ = std::fs::remove_file(wal_path);
                manifest_broken = true;
                (0, Vec::new())
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => (0, Vec::new()),
        Err(err) => return Err(err),
    };

    let mut max_op_seq = snapshot_seq;
    let mut max_gen = 0u64;
    let mut entries = Entries::new(capacity_bytes);
    let mut charged = 0u64;
    let mut meta_cache: HashMap<(String, u64), Option<u64>> = HashMap::new();
    let mut legacy_candidates: BTreeSet<String> = BTreeSet::new();

    for mut entry in parsed_entries {
        max_gen = max_gen.max(entry.generation);
        let Some(file_len) = cached_blob_file_len(
            &mut meta_cache,
            entries_dir,
            &entry.digest,
            entry.generation,
        ) else {
            needs_compact = true;
            continue;
        };
        let Some(verified_bytes) = reloaded_blob_metadata_bytes(&entry, file_len) else {
            needs_compact = true;
            continue;
        };
        let is_legacy = entry.stored_bytes.is_none();
        if is_legacy {
            entry.stored_bytes = Some(verified_bytes);
            needs_compact = true;
        }
        if let Some(old) = entries.remove(&entry.digest) {
            charged -= old.charge;
            needs_compact = true;
        }
        if is_legacy {
            legacy_candidates.insert(entry.digest.clone());
        } else {
            legacy_candidates.remove(&entry.digest);
        }
        let blob_path = entry_blob_path(entries_dir, &entry.digest, entry.generation);
        charged = charged.saturating_add(entry.charge);
        entries.restore_manifest(entry, CachedFile::Persistent(blob_path), false);
    }

    if !manifest_broken {
        match File::open(wal_path) {
            Ok(file) => {
                let mut wal_bytes = Vec::new();
                let read_res = (&file)
                    .take((WAL_COMPACT_BYTES as u64).saturating_mul(2))
                    .read_to_end(&mut wal_bytes);
                super::advise_dont_need(&file, 0, wal_bytes.len() as u64);
                read_res?;
                let (ops, truncated) = parse_wal_lines(&wal_bytes);
                if truncated || wal_bytes.is_empty() || !ops.is_empty() {
                    needs_compact = true;
                }
                for op in ops {
                    match op {
                        WalOp::Insert { op_seq, mut entry } => {
                            max_op_seq = max_op_seq.max(op_seq);
                            max_gen = max_gen.max(entry.generation);
                            if op_seq <= snapshot_seq {
                                continue;
                            }
                            needs_compact = true;
                            let Some(file_len) = cached_blob_file_len(
                                &mut meta_cache,
                                entries_dir,
                                &entry.digest,
                                entry.generation,
                            ) else {
                                if entries
                                    .peek(&entry.digest)
                                    .is_some_and(|r| r.generation <= entry.generation)
                                    && let Some(old) = entries.remove(&entry.digest)
                                {
                                    charged -= old.charge;
                                    legacy_candidates.remove(&entry.digest);
                                }
                                continue;
                            };
                            let Some(verified_bytes) =
                                reloaded_blob_metadata_bytes(&entry, file_len)
                            else {
                                if entries
                                    .peek(&entry.digest)
                                    .is_some_and(|r| r.generation <= entry.generation)
                                    && let Some(old) = entries.remove(&entry.digest)
                                {
                                    charged -= old.charge;
                                    legacy_candidates.remove(&entry.digest);
                                }
                                continue;
                            };
                            let is_legacy = entry.stored_bytes.is_none();
                            if is_legacy {
                                entry.stored_bytes = Some(verified_bytes);
                            }
                            if let Some(old) = entries.remove(&entry.digest) {
                                charged -= old.charge;
                            }
                            if is_legacy {
                                legacy_candidates.insert(entry.digest.clone());
                            } else {
                                legacy_candidates.remove(&entry.digest);
                            }
                            let blob_path =
                                entry_blob_path(entries_dir, &entry.digest, entry.generation);
                            charged = charged.saturating_add(entry.charge);
                            entries.restore_manifest(
                                entry,
                                CachedFile::Persistent(blob_path),
                                false,
                            );
                        }
                        WalOp::Remove {
                            op_seq,
                            digest,
                            generation,
                        } => {
                            max_op_seq = max_op_seq.max(op_seq);
                            max_gen = max_gen.max(generation);
                            if op_seq <= snapshot_seq {
                                continue;
                            }
                            needs_compact = true;
                            if entries
                                .peek(&digest)
                                .is_some_and(|r| r.generation == generation)
                                && let Some(old) = entries.remove(&digest)
                            {
                                charged -= old.charge;
                                legacy_candidates.remove(&digest);
                            }
                        }
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }

    let mut retained_bindings = super::new_retained_bindings();
    // Enforce configured capacity and MAX_PERSISTENT_ENTRIES before full-blob legacy hashing.
    while entries.len() > max_entries || charged > capacity_bytes {
        let Some((evicted_digest, old)) = entries.evict() else {
            break;
        };
        legacy_candidates.remove(&evicted_digest);
        if old.digest_verified
            && let Some(stored_bytes) = old.stored_bytes
        {
            retained_bindings.put(
                evicted_digest,
                super::RetainedDigestBinding {
                    stored_bytes,
                    header_sha256: old.header_sha256,
                },
            );
        }
        charged -= old.charge;
        needs_compact = true;
    }

    // Verify each surviving deduplicated legacy blob once.
    for digest in legacy_candidates {
        let Some((blob_path, expected_len, charge)) = entries.peek(&digest).map(|resident| {
            (
                resident.file.to_path_buf(),
                resident.stored_bytes.unwrap_or(0),
                resident.charge,
            )
        }) else {
            continue;
        };
        *legacy_verify_calls += 1;
        if verify_legacy_blob_content(&blob_path, expected_len, &digest, charge) {
            if let Some(resident) = entries.peek_mut(&digest) {
                resident.digest_verified = true;
            }
        } else if let Some(old) = entries.remove(&digest) {
            charged -= old.charge;
            needs_compact = true;
        }
    }

    let snapshot = entries.snapshot_manifest();
    let mut live_filenames = BTreeSet::<OsString>::new();
    for entry in &snapshot {
        max_gen = max_gen.max(entry.generation);
        let blob_path = entry_blob_path(entries_dir, &entry.digest, entry.generation);
        if let Some(name) = blob_path.file_name() {
            live_filenames.insert(name.to_os_string());
        }
    }

    // Remove any orphan/stale-generation blob or crashed temp files in entries_dir.
    if let Ok(read_dir) = std::fs::read_dir(entries_dir) {
        for dir_entry in read_dir.flatten() {
            if !live_filenames.contains(&dir_entry.file_name()) {
                let _ = std::fs::remove_file(dir_entry.path());
            }
        }
    }

    if needs_compact || manifest_broken {
        write_manifest_atomic(root, manifest_path, max_op_seq, &snapshot)?;
        let _ = std::fs::remove_file(wal_path);
        sync_dir(root);
    }

    Ok((
        State {
            entries,
            retained_bindings,
            charged,
            next_op_seq: max_op_seq.saturating_add(1),
            pending_wal: VecDeque::new(),
        },
        max_gen.saturating_add(1),
    ))
}
