use super::{
    CheckpointDiskCachePolicy, MIN_ENTRY_CHARGE, State,
    policy::{CachedFile, Entries, ManifestEntry, ManifestQueue},
};
use s3v_format::layout::checksum;
use std::{
    collections::{BTreeSet, VecDeque},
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

fn encode_manifest(snapshot_seq: u64, snapshot: &[ManifestEntry]) -> Vec<u8> {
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
        payload.push('\n');
    }
    let digest = checksum(payload.as_bytes());
    payload.push_str("SHA256\t");
    payload.push_str(&digest);
    payload.push('\n');
    payload.into_bytes()
}

fn parse_manifest(bytes: &[u8]) -> Option<(u64, Vec<ManifestEntry>)> {
    let text = std::str::from_utf8(bytes).ok()?;
    let without_trailing_newline = text.strip_suffix('\n')?;
    let (body_and_nl, checksum_line) = without_trailing_newline.rsplit_once('\n')?;
    let expected_checksum = checksum_line.strip_prefix("SHA256\t")?;
    if !is_valid_hex_digest(expected_checksum) {
        return None;
    }
    let mut payload_bytes = Vec::with_capacity(body_and_nl.len() + 1);
    payload_bytes.extend_from_slice(body_and_nl.as_bytes());
    payload_bytes.push(b'\n');
    if checksum(&payload_bytes) != expected_checksum {
        return None;
    }
    let full_body = std::str::from_utf8(&payload_bytes).ok()?;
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
        if parts.next().is_some()
            || !is_valid_hex_digest(digest)
            || charge == 0
            || !charge.is_multiple_of(MIN_ENTRY_CHARGE)
            || generation == 0
        {
            continue;
        }
        parsed.push(ManifestEntry {
            queue,
            hits,
            digest: digest.to_owned(),
            charge,
            generation,
        });
    }
    Some((snapshot_seq, parsed))
}

pub(super) fn encode_wal_op(op: &WalOp) -> String {
    let mut line = match op {
        WalOp::Insert { op_seq, entry } => format!(
            "+\t{op_seq}\t{}\t{}\t{}\t{}\t{}",
            entry.queue.code(),
            entry.hits,
            entry.digest,
            entry.charge,
            entry.generation
        ),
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

fn parse_wal_lines(bytes: &[u8]) -> (Vec<WalOp>, bool) {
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
                if parts.next().is_some()
                    || !is_valid_hex_digest(digest)
                    || charge == 0
                    || !charge.is_multiple_of(MIN_ENTRY_CHARGE)
                    || generation == 0
                {
                    truncated = true;
                    break;
                }
                ops.push(WalOp::Insert {
                    op_seq,
                    entry: ManifestEntry {
                        queue,
                        hits,
                        digest: digest.to_owned(),
                        charge,
                        generation,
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
    file.persist(manifest_path).map_err(|err| err.error)?;
    sync_dir(root);
    Ok(())
}

pub(super) fn load_persistent_state(
    root: &Path,
    entries_dir: &Path,
    manifest_path: &Path,
    wal_path: &Path,
    policy: CheckpointDiskCachePolicy,
    capacity_bytes: u64,
    max_entries: usize,
) -> std::io::Result<(State, u64)> {
    std::fs::create_dir_all(entries_dir)?;
    cleanup_stale_manifest_temps(root);

    let mut needs_compact = false;
    let mut manifest_broken = false;
    let (snapshot_seq, parsed_entries) = match File::open(manifest_path) {
        Ok(file) => {
            let mut bytes = Vec::new();
            file.take((MAX_MANIFEST_BYTES as u64).saturating_add(1))
                .read_to_end(&mut bytes)?;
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
    let mut entries = Entries::new(policy, capacity_bytes);
    let mut charged = 0u64;

    for entry in parsed_entries {
        max_gen = max_gen.max(entry.generation);
        let blob_path = entry_blob_path(entries_dir, &entry.digest, entry.generation);
        if !std::fs::metadata(&blob_path).is_ok_and(|meta| meta.is_file()) {
            needs_compact = true;
            continue;
        }
        if let Some(old) = entries.remove(&entry.digest) {
            charged -= old.charge;
            needs_compact = true;
        }
        charged = charged.saturating_add(entry.charge);
        entries.restore_manifest(entry, CachedFile::Persistent(blob_path));
    }

    if !manifest_broken {
        match File::open(wal_path) {
            Ok(file) => {
                let mut wal_bytes = Vec::new();
                file.take((WAL_COMPACT_BYTES as u64).saturating_mul(2))
                    .read_to_end(&mut wal_bytes)?;
                let (ops, truncated) = parse_wal_lines(&wal_bytes);
                if truncated || wal_bytes.is_empty() || !ops.is_empty() {
                    needs_compact = true;
                }
                for op in ops {
                    match op {
                        WalOp::Insert { op_seq, entry } => {
                            max_op_seq = max_op_seq.max(op_seq);
                            max_gen = max_gen.max(entry.generation);
                            if op_seq <= snapshot_seq {
                                continue;
                            }
                            needs_compact = true;
                            let blob_path =
                                entry_blob_path(entries_dir, &entry.digest, entry.generation);
                            if !std::fs::metadata(&blob_path).is_ok_and(|meta| meta.is_file()) {
                                continue;
                            }
                            if let Some(old) = entries.remove(&entry.digest) {
                                charged -= old.charge;
                            }
                            charged = charged.saturating_add(entry.charge);
                            entries.restore_manifest(entry, CachedFile::Persistent(blob_path));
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
                            }
                        }
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }

    // Enforce configured capacity and MAX_PERSISTENT_ENTRIES on reload.
    while entries.len() > max_entries || charged > capacity_bytes {
        let Some((_, old)) = entries.evict() else {
            break;
        };
        charged -= old.charge;
        needs_compact = true;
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
            charged,
            next_op_seq: max_op_seq.saturating_add(1),
            pending_wal: VecDeque::new(),
        },
        max_gen.saturating_add(1),
    ))
}
