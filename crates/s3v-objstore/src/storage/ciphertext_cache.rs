mod persistence;
mod policy;
#[cfg(test)]
mod tests;

use super::StorageObserver;
use bytes::Bytes;
use persistence::{
    DIR_LOCK_FILE, ENTRIES_SUBDIR, MANIFEST_FILE, MANIFEST_WAL_FILE, MAX_PERSISTENT_ENTRIES,
    ManifestWriter, PERSISTENT_SUBDIR, WAL_COMPACT_BYTES, WAL_COMPACT_OPS, WalOp, encode_wal_op,
    entry_blob_path, load_persistent_state, sync_dir, write_manifest_atomic,
};
use policy::{CachedFile, Entries, ManifestEntry, Resident};
use s3v_format::layout::{MAX_OBJECT_BYTES, checksum};
use s3v_proto::ObjectRef;
use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tempfile::{NamedTempFile, TempDir};
use tokio::sync::Semaphore;

const BUDGET: u64 = 256 * 1024 * 1024;
pub(super) const DEFAULT_DISK_CONCURRENCY: usize = 8;
pub(super) const MAX_DISK_CONCURRENCY: usize = 128;
// A logical charge for small objects and the in-memory index; this is not
// actual filesystem allocation, scratch consumption, or a disk reservation.
pub(super) const MIN_ENTRY_CHARGE: u64 = 4096;
// Waiting on this optional lookup cannot consume the object-read deadline.
// An owned blocking operation can finish after its caller falls back.
const CACHE_READ_WAIT: Duration = Duration::from_millis(100);
// Hint sequential kernel readahead only when the object spans multiple 4 KiB
// pages beyond Linux's default 128 KiB readahead window, skipping the extra
// syscall on small hits.
const FADVISE_SEQUENTIAL_MIN_BYTES: u64 = 128 * 1024;

fn should_advise_sequential(len: u64) -> bool {
    len >= FADVISE_SEQUENTIAL_MIN_BYTES
}

#[cfg(target_os = "linux")]
fn advise_sequential_read(file: &File, len: u64) {
    if let Some(nonzero_len) = std::num::NonZeroU64::new(len) {
        let _ = rustix::fs::fadvise(file, 0, Some(nonzero_len), rustix::fs::Advice::Sequential);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_sequential_read(_file: &File, _len: u64) {}

// Called only for a nonzero minimum; zero bypasses the filesystem probe.
fn available_space_admits(available: u64, charge: u64, minimum: u64) -> bool {
    charge
        .checked_add(minimum)
        .is_some_and(|required| available >= required)
}

#[derive(Clone, Copy, Debug)]
pub struct CheckpointDiskCacheLimits {
    pub capacity_bytes: u64,
    /// Zero disables the advisory filesystem-space admission check.
    pub minimum_available_bytes: u64,
}

impl Default for CheckpointDiskCacheLimits {
    fn default() -> Self {
        Self {
            capacity_bytes: BUDGET,
            minimum_available_bytes: 0,
        }
    }
}

#[cfg(test)]
struct TestGate {
    entered: std::sync::mpsc::Sender<()>,
    release: tokio::sync::Mutex<tokio::sync::mpsc::UnboundedReceiver<()>>,
}

#[cfg(test)]
fn wait_for_test_gate(gate: &Option<Arc<TestGate>>) {
    if let Some(gate) = gate {
        let _ = gate.entered.send(());
        let _ = gate.release.blocking_lock().blocking_recv();
    }
}

struct State {
    entries: Entries,
    charged: u64,
    next_op_seq: u64,
    pending_wal: VecDeque<WalOp>,
}

#[derive(Debug, PartialEq)]
pub(super) enum CacheReadOutcome {
    Hit(Bytes),
    Miss,
    Missing,
    Busy,
    Corrupt,
    Timeout,
    Error,
}

impl CacheReadOutcome {
    fn label(&self) -> &'static str {
        match self {
            Self::Hit(_) => "hit",
            Self::Miss => "miss",
            Self::Missing => "missing",
            Self::Busy => "busy",
            Self::Corrupt => "corrupt",
            Self::Timeout => "timeout",
            Self::Error => "error",
        }
    }
}

pub(super) type CacheWriteStart =
    Result<tokio::task::JoinHandle<CacheWriteOutcome>, CacheWriteOutcome>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CacheWriteOutcome {
    Stored,
    Rejected,
    Oversized,
    OverCapacity,
    Busy,
    Reserve,
    SpaceError,
    Error,
}

impl CacheWriteOutcome {
    fn label(self) -> &'static str {
        match self {
            Self::Stored => "stored",
            Self::Rejected => "rejected",
            Self::Oversized => "oversized",
            Self::OverCapacity => "over_capacity",
            Self::Busy => "busy",
            Self::Reserve => "reserve",
            Self::SpaceError => "space_error",
            Self::Error => "error",
        }
    }
}

enum CacheDirectory {
    Ephemeral(TempDir),
    Persistent {
        _dir_lock: File,
        root: PathBuf,
        manifest_path: PathBuf,
        wal_path: PathBuf,
        entries_dir: PathBuf,
    },
}

impl CacheDirectory {
    fn path(&self) -> &Path {
        match self {
            Self::Ephemeral(dir) => dir.path(),
            Self::Persistent { entries_dir, .. } => entries_dir,
        }
    }

    fn is_persistent(&self) -> bool {
        matches!(self, Self::Persistent { .. })
    }
}

/// A per-API-process (ephemeral) or node-lifetime (persistent) cache of
/// immutable ciphertext. Write preflight, custody reads and deletion always use
/// the authoritative object store directly, and reads authenticate every cached
/// object against its SHA-256 digest before returning plaintext.
pub(super) struct CiphertextCache {
    state: Mutex<State>,
    manifest_writer: Mutex<ManifestWriter>,
    next_gen: AtomicU64,
    directory: CacheDirectory,
    limits: CheckpointDiskCacheLimits,
    max_entries: usize,
    observer: RwLock<Option<Arc<dyn StorageObserver>>>,
    operations: Arc<Semaphore>,
    concurrency: usize,
    #[cfg(test)]
    read_gate: Option<Arc<TestGate>>,
    #[cfg(test)]
    write_gate: Option<Arc<TestGate>>,
}

impl CiphertextCache {
    /// A nonblocking cache-index hint only. Missing, corrupt and contended
    /// entries can all report false; actual reads still authenticate the bytes.
    pub(super) fn contains(&self, reference: &ObjectRef) -> bool {
        self.state
            .try_lock()
            .ok()
            .is_some_and(|state| state.entries.peek(&reference.sha256).is_some())
    }

    #[cfg(test)]
    pub(super) fn new(
        parent: &Path,
        limits: CheckpointDiskCacheLimits,
        observer: Option<Arc<dyn StorageObserver>>,
    ) -> std::io::Result<Arc<Self>> {
        Self::new_with_options(parent, limits, observer, DEFAULT_DISK_CONCURRENCY, false)
    }

    pub(super) fn new_with_options(
        parent: &Path,
        limits: CheckpointDiskCacheLimits,
        observer: Option<Arc<dyn StorageObserver>>,
        concurrency: usize,
        persistent: bool,
    ) -> std::io::Result<Arc<Self>> {
        Self::new_with_limits_and_entries(
            parent,
            limits,
            observer,
            concurrency,
            persistent,
            MAX_PERSISTENT_ENTRIES,
        )
    }

    fn new_with_limits_and_entries(
        parent: &Path,
        limits: CheckpointDiskCacheLimits,
        observer: Option<Arc<dyn StorageObserver>>,
        concurrency: usize,
        persistent: bool,
        max_entries: usize,
    ) -> std::io::Result<Arc<Self>> {
        let concurrency = concurrency.clamp(1, MAX_DISK_CONCURRENCY);
        let max_entries = max_entries.clamp(1, MAX_PERSISTENT_ENTRIES);
        let (directory, initial_state, initial_gen) = if persistent {
            let root = parent.join(PERSISTENT_SUBDIR);
            std::fs::create_dir_all(&root)?;
            let dir_lock = OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(root.join(DIR_LOCK_FILE))?;
            dir_lock.try_lock().map_err(|err| match err {
                std::fs::TryLockError::WouldBlock => std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "persistent ciphertext cache directory is locked by another process",
                ),
                std::fs::TryLockError::Error(inner) => inner,
            })?;
            let entries_dir = root.join(ENTRIES_SUBDIR);
            let manifest_path = root.join(MANIFEST_FILE);
            let wal_path = root.join(MANIFEST_WAL_FILE);
            let (state, next_gen) = load_persistent_state(
                &root,
                &entries_dir,
                &manifest_path,
                &wal_path,
                limits.capacity_bytes,
                max_entries,
            )?;
            (
                CacheDirectory::Persistent {
                    _dir_lock: dir_lock,
                    root,
                    manifest_path,
                    wal_path,
                    entries_dir,
                },
                state,
                next_gen,
            )
        } else {
            (
                CacheDirectory::Ephemeral(
                    tempfile::Builder::new()
                        .prefix("s3search-ciphertext-")
                        .tempdir_in(parent)?,
                ),
                State {
                    entries: Entries::new(limits.capacity_bytes),
                    charged: 0,
                    next_op_seq: 1,
                    pending_wal: VecDeque::new(),
                },
                1,
            )
        };
        let cache = Arc::new(Self {
            state: Mutex::new(initial_state),
            manifest_writer: Mutex::new(ManifestWriter::default()),
            next_gen: AtomicU64::new(initial_gen),
            directory,
            limits,
            max_entries,
            observer: RwLock::new(observer),
            operations: Arc::new(Semaphore::new(concurrency)),
            concurrency,
            #[cfg(test)]
            read_gate: None,
            #[cfg(test)]
            write_gate: None,
        });
        cache.publish_state();
        Ok(cache)
    }

    fn persist_manifest_or_wal(&self) -> std::io::Result<()> {
        let CacheDirectory::Persistent {
            root,
            manifest_path,
            wal_path,
            ..
        } = &self.directory
        else {
            return Ok(());
        };
        let mut writer = self
            .manifest_writer
            .lock()
            .map_err(|_| std::io::Error::other("manifest lock poisoned"))?;
        let pending = {
            let mut state = self
                .state
                .lock()
                .map_err(|_| std::io::Error::other("cache state lock poisoned"))?;
            state.pending_wal.drain(..).collect::<Vec<_>>()
        };
        if pending.is_empty() {
            return Ok(());
        }

        let mut encoded_batch = String::new();
        for op in &pending {
            encoded_batch.push_str(&encode_wal_op(op));
        }
        let next_ops = writer.wal_ops.saturating_add(pending.len());
        let next_bytes = writer.wal_bytes.saturating_add(encoded_batch.len());

        let restore_pending = |pending: Vec<WalOp>| {
            if let Ok(mut state) = self.state.lock() {
                for op in pending.into_iter().rev() {
                    state.pending_wal.push_front(op);
                }
            }
        };

        if next_ops >= WAL_COMPACT_OPS || next_bytes >= WAL_COMPACT_BYTES || !manifest_path.exists()
        {
            let (snapshot_seq, snapshot) = {
                let state = self
                    .state
                    .lock()
                    .map_err(|_| std::io::Error::other("cache state lock poisoned"))?;
                (
                    state.next_op_seq.saturating_sub(1),
                    state.entries.snapshot_manifest(),
                )
            };
            if let Err(err) = write_manifest_atomic(root, manifest_path, snapshot_seq, &snapshot) {
                restore_pending(pending);
                return Err(err);
            }
            if let Ok(mut state) = self.state.lock() {
                while state
                    .pending_wal
                    .front()
                    .is_some_and(|op| op.op_seq() <= snapshot_seq)
                {
                    state.pending_wal.pop_front();
                }
            }
            let _ = std::fs::remove_file(wal_path);
            sync_dir(root);
            writer.wal_ops = 0;
            writer.wal_bytes = 0;
            return Ok(());
        }

        let write_result = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(wal_path)?;
            file.write_all(encoded_batch.as_bytes())?;
            file.flush()?;
            file.sync_data()?;
            Ok(())
        })();
        if let Err(err) = write_result {
            writer.wal_ops = WAL_COMPACT_OPS;
            restore_pending(pending);
            return Err(err);
        }
        writer.wal_ops = next_ops;
        writer.wal_bytes = next_bytes;
        Ok(())
    }

    fn registered_observer(&self) -> Option<Arc<dyn StorageObserver>> {
        self.observer.read().ok()?.clone()
    }

    pub(super) fn attach_observer(&self, observer: Arc<dyn StorageObserver>) {
        if let Ok(mut registered) = self.observer.write() {
            *registered = Some(observer);
        }
        self.publish_state();
    }

    fn publish_state(&self) {
        self.observe_gauge("capacity_bytes", self.limits.capacity_bytes);
        self.observe_gauge("reserve_bytes", self.limits.minimum_available_bytes);
        if let Ok(state) = self.state.lock() {
            self.observe_entry_state(&state);
        }
    }

    fn observe(&self, operation: &'static str, outcome: &'static str) {
        if let Some(observer) = self.registered_observer() {
            observer.observe_checkpoint_disk_cache(operation, outcome);
        }
    }

    fn observe_gauge(&self, kind: &'static str, value: u64) {
        if let Some(observer) = self.registered_observer() {
            observer.set_checkpoint_disk_cache_gauge(kind, value);
        }
    }

    fn observe_entry_state(&self, state: &State) {
        self.observe_gauge("entries", state.entries.len() as u64);
        self.observe_gauge("charged_bytes", state.charged);
    }

    /// Wait for the disk permits occupied at this instant. This is a test and
    /// inspection barrier, not a quiescence proof against concurrent new work.
    pub(super) async fn idle(&self) {
        if let Ok(permits) = self.operations.acquire_many(self.concurrency as u32).await {
            drop(permits);
        }
    }

    #[cfg(test)]
    pub(super) fn operations_for_test(&self) -> Arc<Semaphore> {
        self.operations.clone()
    }

    #[cfg(test)]
    pub(super) fn cached_file(&self, reference: &ObjectRef) -> Option<std::path::PathBuf> {
        self.state
            .lock()
            .ok()?
            .entries
            .peek(&reference.sha256)
            .map(|resident| resident.file.to_path_buf())
    }

    #[cfg(test)]
    pub(super) fn gate_reads_for_test(
        &mut self,
        entered: std::sync::mpsc::Sender<()>,
        release: tokio::sync::mpsc::UnboundedReceiver<()>,
    ) {
        self.read_gate = Some(Arc::new(TestGate {
            entered,
            release: tokio::sync::Mutex::new(release),
        }));
    }

    #[cfg(test)]
    pub(super) fn gate_writes_for_test(
        &mut self,
        entered: std::sync::mpsc::Sender<()>,
        release: tokio::sync::mpsc::UnboundedReceiver<()>,
    ) {
        self.write_gate = Some(Arc::new(TestGate {
            entered,
            release: tokio::sync::Mutex::new(release),
        }));
    }

    pub(super) async fn get(self: &Arc<Self>, reference: &ObjectRef) -> CacheReadOutcome {
        let cache = self.clone();
        let digest = reference.sha256.clone();
        let Ok(len) = usize::try_from(reference.bytes) else {
            self.observe("read", "error");
            return CacheReadOutcome::Error;
        };
        let Ok(permit) = self.operations.clone().try_acquire_owned() else {
            self.observe("read", "busy");
            return CacheReadOutcome::Busy;
        };
        let task = tokio::task::spawn_blocking(move || {
            // Drop order matters: `_permit` is declared before `cache` so the
            // `Arc<CiphertextCache>` (and any persistent `_dir_lock`) is always
            // dropped before releasing the semaphore permit that unblocks `idle()`.
            let _permit = permit;
            let cache = cache;
            #[cfg(test)]
            wait_for_test_gate(&cache.read_gate);
            let path = {
                let mut state = cache.state.lock().map_err(|_| ())?;
                let Some(cached) = state.entries.get(&digest) else {
                    return Ok(CacheReadOutcome::Miss);
                };
                cached.file.to_path_buf()
            };
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(CacheReadOutcome::Missing);
                }
                Err(_) => return Err(()),
            };
            let file_len = file.metadata().map_err(|_| ())?.len();
            if file_len != len as u64 {
                return Ok(CacheReadOutcome::Corrupt);
            }
            if should_advise_sequential(file_len) {
                advise_sequential_read(&file, file_len);
            }
            let mut bytes = vec![0u8; len];
            #[cfg(unix)]
            let read_result = std::os::unix::fs::FileExt::read_exact_at(&file, &mut bytes, 0);
            #[cfg(not(unix))]
            let read_result = {
                let mut file = file;
                std::io::Read::read_exact(&mut file, &mut bytes)
            };
            match read_result {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                    return Ok(CacheReadOutcome::Corrupt);
                }
                Err(_) => return Err(()),
            }
            if checksum(&bytes) == digest {
                Ok(CacheReadOutcome::Hit(Bytes::from(bytes)))
            } else {
                Ok(CacheReadOutcome::Corrupt)
            }
        });
        let outcome = match tokio::time::timeout(CACHE_READ_WAIT, task).await {
            Ok(result) => result.unwrap_or(Err(())).unwrap_or(CacheReadOutcome::Error),
            Err(_) => CacheReadOutcome::Timeout,
        };
        self.observe("read", outcome.label());
        outcome
    }

    pub(super) fn start_insert(
        self: &Arc<Self>,
        reference: &ObjectRef,
        encoded: Bytes,
    ) -> CacheWriteStart {
        // Cache ciphertext-framed objects only, never unencrypted or unknown frames.
        if !encoded.starts_with(b"S3SE") {
            self.observe("write", CacheWriteOutcome::Rejected.label());
            return Err(CacheWriteOutcome::Rejected);
        }
        if encoded.len() > MAX_OBJECT_BYTES {
            self.observe("write", CacheWriteOutcome::Oversized.label());
            return Err(CacheWriteOutcome::Oversized);
        }
        let cache = self.clone();
        let digest = reference.sha256.clone();
        let Ok(permit) = self.operations.clone().try_acquire_owned() else {
            self.observe("write", CacheWriteOutcome::Busy.label());
            return Err(CacheWriteOutcome::Busy);
        };
        let task = tokio::task::spawn_blocking(move || {
            // Drop order matters: `_permit` is declared before `cache` so the
            // `Arc<CiphertextCache>` (and any persistent `_dir_lock`) is always
            // dropped before releasing the semaphore permit that unblocks `idle()`.
            let _permit = permit;
            let cache = cache;
            let charge = (encoded.len() as u64).next_multiple_of(MIN_ENTRY_CHARGE);
            if charge > cache.limits.capacity_bytes {
                return CacheWriteOutcome::OverCapacity;
            }
            // This is only an admission heuristic. Other processes, temporary-file
            // overhead and allocations larger than the logical charge can consume
            // space after this observation and make the subsequent write fail.
            if cache.limits.minimum_available_bytes > 0 {
                match fs2::available_space(cache.directory.path()) {
                    Ok(available) => {
                        if !available_space_admits(
                            available,
                            charge,
                            cache.limits.minimum_available_bytes,
                        ) {
                            return CacheWriteOutcome::Reserve;
                        }
                    }
                    Err(_) => return CacheWriteOutcome::SpaceError,
                }
            }
            // Stage and flush the immutable ciphertext temp file completely outside
            // cache.state so disk I/O never blocks concurrent cache lookups or commits.
            let mut file = match NamedTempFile::new_in(cache.directory.path()) {
                Ok(file) => file,
                Err(_) => {
                    cache.observe("write", CacheWriteOutcome::Error.label());
                    return CacheWriteOutcome::Error;
                }
            };
            if file.write_all(&encoded).is_err() || file.flush().is_err() {
                cache.observe("write", CacheWriteOutcome::Error.label());
                return CacheWriteOutcome::Error;
            }
            let (pending, blob_gen) = if cache.directory.is_persistent() {
                if file.as_file().sync_data().is_err() {
                    cache.observe("write", CacheWriteOutcome::Error.label());
                    return CacheWriteOutcome::Error;
                }
                let generation = cache.next_gen.fetch_add(1, Ordering::Relaxed);
                let target_path = entry_blob_path(cache.directory.path(), &digest, generation);
                if file.persist(&target_path).is_err() {
                    cache.observe("write", CacheWriteOutcome::Error.label());
                    return CacheWriteOutcome::Error;
                }
                sync_dir(cache.directory.path());
                (CachedFile::Persistent(target_path), generation)
            } else {
                (CachedFile::Ephemeral(file.into_temp_path()), 0)
            };
            #[cfg(test)]
            wait_for_test_gate(&cache.write_gate);
            let (outcome, removed_files) = {
                let mut state = match cache.state.lock() {
                    Ok(state) => state,
                    Err(_) => {
                        cache.observe("write", CacheWriteOutcome::Error.label());
                        return CacheWriteOutcome::Error;
                    }
                };
                // Repair a missing or corrupt file on the next authoritative read.
                let mut removed = Vec::new();
                let mut wal_ops = Vec::new();
                let outcome = (|| {
                    if let Some(old) = state.entries.remove(&digest) {
                        state.charged -= old.charge;
                        let op_seq = state.next_op_seq;
                        state.next_op_seq = state.next_op_seq.saturating_add(1);
                        wal_ops.push(WalOp::Remove {
                            op_seq,
                            digest: digest.clone(),
                            generation: old.generation,
                        });
                        removed.push(old.file);
                        cache.observe("eviction", "replacement");
                    }
                    while state.charged > cache.limits.capacity_bytes - charge
                        || (cache.directory.is_persistent()
                            && state.entries.len() >= cache.max_entries)
                    {
                        let Some((evicted_digest, old)) = state.entries.evict() else {
                            return CacheWriteOutcome::Error;
                        };
                        state.charged -= old.charge;
                        let op_seq = state.next_op_seq;
                        state.next_op_seq = state.next_op_seq.saturating_add(1);
                        wal_ops.push(WalOp::Remove {
                            op_seq,
                            digest: evicted_digest,
                            generation: old.generation,
                        });
                        removed.push(old.file);
                        cache.observe("eviction", "capacity");
                    }
                    state.charged = state.charged.saturating_add(charge);
                    let resident = Resident::new(pending, charge, blob_gen);
                    let queue = state.entries.insert(digest.clone(), resident);
                    if cache.directory.is_persistent() {
                        let op_seq = state.next_op_seq;
                        state.next_op_seq = state.next_op_seq.saturating_add(1);
                        wal_ops.push(WalOp::Insert {
                            op_seq,
                            entry: ManifestEntry {
                                queue,
                                hits: 0,
                                digest,
                                charge,
                                generation: blob_gen,
                            },
                        });
                        state.pending_wal.extend(wal_ops);
                    }
                    CacheWriteOutcome::Stored
                })();
                cache.observe_entry_state(&state);
                (outcome, removed)
            };
            for old_file in removed_files {
                if let CachedFile::Persistent(path) = old_file {
                    let _ = std::fs::remove_file(path);
                }
            }
            if outcome == CacheWriteOutcome::Stored && cache.persist_manifest_or_wal().is_err() {
                cache.observe("write", CacheWriteOutcome::Error.label());
                return CacheWriteOutcome::Error;
            }
            cache.observe("write", outcome.label());
            outcome
        });
        Ok(task)
    }

    /// Await an insertion for tests or callers requiring a completion barrier.
    /// Object reads use `start_insert` directly and never await this operation.
    #[cfg(test)]
    pub(super) async fn insert(
        self: &Arc<Self>,
        reference: &ObjectRef,
        encoded: Bytes,
    ) -> CacheWriteOutcome {
        match self.start_insert(reference, encoded) {
            Ok(task) => task.await.unwrap_or(CacheWriteOutcome::Error),
            Err(outcome) => outcome,
        }
    }
}
