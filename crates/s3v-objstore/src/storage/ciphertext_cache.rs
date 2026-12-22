mod persistence;
mod policy;
#[cfg(test)]
mod tests;

use super::StorageObserver;
use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt, stream::BoxStream};
use lru::LruCache;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, GetResultPayload, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
    path::Path as ObjectPath,
};
use persistence::{
    DIR_LOCK_FILE, ENTRIES_SUBDIR, MANIFEST_FILE, MANIFEST_WAL_FILE, MAX_PERSISTENT_ENTRIES,
    ManifestWriter, PERSISTENT_SUBDIR, WAL_COMPACT_BYTES, WAL_COMPACT_OPS, WalOp, encode_wal_op,
    entry_blob_path, load_persistent_state, sync_dir, write_manifest_atomic,
};
use policy::{CachedFile, DigestKey, Entries, ManifestEntry, Resident, parse_digest_hex};
use s3v_format::layout::{MAX_OBJECT_BYTES, checksum};
use s3v_proto::ObjectRef;
use std::{
    collections::{HashMap, VecDeque},
    fs::{File, OpenOptions},
    io::Write,
    num::NonZeroUsize,
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
    time::Duration,
};
use tempfile::{NamedTempFile, TempDir};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const BUDGET: u64 = 256 * 1024 * 1024;
pub(super) const MAX_PENDING_DISK_WRITE_BYTES: u64 = 128 * 1024 * 1024;
pub(super) const DEFAULT_DISK_CONCURRENCY: usize = 8;
pub(super) const MAX_DISK_CONCURRENCY: usize = 128;
// A logical charge for small objects and the in-memory index; this is not
// actual filesystem allocation, scratch consumption, or a disk reservation.
pub(super) const MIN_ENTRY_CHARGE: u64 = 4096;
// Waiting on this optional lookup cannot consume the object-read deadline.
// An owned blocking operation can finish after its caller falls back.
#[cfg(debug_assertions)]
const CACHE_READ_WAIT: Duration = Duration::from_millis(1_000);
#[cfg(not(debug_assertions))]
const CACHE_READ_WAIT: Duration = Duration::from_millis(100);
const BUSY_SLOT_WAIT_MAX: Duration = Duration::from_millis(25);
const DISK_RANGE_BUFFER_UNIT_BYTES: usize = 4096;
const DEFAULT_MAX_IN_FLIGHT_DISK_RANGE_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_MAX_IN_FLIGHT_DISK_RANGE_UNITS: usize =
    DEFAULT_MAX_IN_FLIGHT_DISK_RANGE_BYTES / DISK_RANGE_BUFFER_UNIT_BYTES;
const RETAINED_BINDING_METADATA_BYTES: usize =
    std::mem::size_of::<DigestKey>() + std::mem::size_of::<RetainedDigestBinding>() + 32;

#[cfg(target_os = "linux")]
fn kernel_page_size() -> u64 {
    static PAGE_SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        u64::try_from(rustix::param::page_size())
            .ok()
            .filter(|&p| p > 0 && p.is_power_of_two())
            .unwrap_or(4096)
    })
}

// Linux `mm/fadvise.c` ignores sub-page partial ranges on `POSIX_FADV_DONTNEED`,
// so align outward to kernel page boundaries or small reads stay in the page cache.
#[cfg(any(target_os = "linux", test))]
fn page_aligned_dont_need_range_with(offset: u64, len: u64, page_size: u64) -> Option<(u64, u64)> {
    if len == 0 || page_size == 0 {
        return None;
    }
    let aligned_start = if page_size.is_power_of_two() {
        offset & !(page_size - 1)
    } else {
        (offset / page_size) * page_size
    };
    let end = offset.saturating_add(len);
    let aligned_end = end.checked_next_multiple_of(page_size).unwrap_or(u64::MAX);
    let aligned_len = aligned_end.saturating_sub(aligned_start);
    (aligned_len > 0).then_some((aligned_start, aligned_len))
}

#[cfg(any(target_os = "linux", test))]
fn coalesce_page_aligned_ranges(specs: &[(u64, usize)], page_size: u64) -> Vec<(u64, u64)> {
    let mut aligned: Vec<(u64, u64)> = specs
        .iter()
        .filter_map(|&(offset, len)| {
            page_aligned_dont_need_range_with(offset, len as u64, page_size)
        })
        .collect();
    if aligned.is_empty() {
        return aligned;
    }
    aligned.sort_unstable_by_key(|&(start, _)| start);
    let mut coalesced: Vec<(u64, u64)> = Vec::with_capacity(aligned.len());
    for (start, len) in aligned {
        let end = start.saturating_add(len);
        if let Some((prev_start, prev_len)) = coalesced.last_mut() {
            let prev_end = prev_start.saturating_add(*prev_len);
            if start <= prev_end {
                let new_end = prev_end.max(end);
                *prev_len = new_end.saturating_sub(*prev_start);
                continue;
            }
        }
        coalesced.push((start, len));
    }
    coalesced
}

#[cfg(target_os = "linux")]
pub(super) fn advise_random(file: &File) {
    let _ = rustix::fs::fadvise(file, 0, None, rustix::fs::Advice::Random);
}

#[cfg(not(target_os = "linux"))]
pub(super) fn advise_random(_file: &File) {}

#[cfg(target_os = "linux")]
pub(super) fn advise_dont_need(
    file: &File,
    offset: u64,
    len: u64,
    metrics: Option<&dyn StorageObserver>,
    operation: &'static str,
) {
    if let Some((aligned_start, aligned_len)) =
        page_aligned_dont_need_range_with(offset, len, kernel_page_size())
    {
        let ok = rustix::fs::fadvise(
            file,
            aligned_start,
            std::num::NonZeroU64::new(aligned_len),
            rustix::fs::Advice::DontNeed,
        )
        .is_ok();
        if let Some(metrics) = metrics {
            metrics.observe_disk_cache_fadvise(operation, aligned_len, ok);
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn advise_dont_need(
    _file: &File,
    _offset: u64,
    _len: u64,
    _metrics: Option<&dyn StorageObserver>,
    _operation: &'static str,
) {
}

#[cfg(target_os = "linux")]
fn advise_coalesced_dont_need(
    file: &File,
    specs: &[(u64, usize)],
    metrics: Option<&dyn StorageObserver>,
    operation: &'static str,
) {
    for (aligned_start, aligned_len) in coalesce_page_aligned_ranges(specs, kernel_page_size()) {
        let ok = rustix::fs::fadvise(
            file,
            aligned_start,
            std::num::NonZeroU64::new(aligned_len),
            rustix::fs::Advice::DontNeed,
        )
        .is_ok();
        if let Some(metrics) = metrics {
            metrics.observe_disk_cache_fadvise(operation, aligned_len, ok);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_coalesced_dont_need(
    _file: &File,
    _specs: &[(u64, usize)],
    _metrics: Option<&dyn StorageObserver>,
    _operation: &'static str,
) {
}

fn finish_blob_write(
    file: &File,
    encoded_len: u64,
    metrics: Option<&dyn StorageObserver>,
    mode: &'static str,
) -> std::io::Result<()> {
    let started = std::time::Instant::now();
    file.sync_data()?;
    let writeback = started.elapsed();
    advise_dont_need(file, 0, encoded_len, metrics, "write");
    if let Some(metrics) = metrics {
        metrics.observe_disk_cache_write(mode, encoded_len, writeback);
    }
    Ok(())
}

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

/// Bounded in-memory defense-in-depth retaining `(stored_bytes, header_sha256)` across
/// recent resident evictions and retries. Cold remote sparse reads without a cached
/// resident or retained binding remain governed by `BlobStore::get_plaintext_ranges`'s
/// `S3SE` key/size/chunk-MAC authentication contract until manifest-level header digests
/// are introduced in a future format wave.
pub(super) const MAX_RETAINED_BINDINGS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RetainedDigestBinding {
    pub(super) stored_bytes: u64,
    pub(super) header_sha256: Option<[u8; 32]>,
}

pub(super) fn new_retained_bindings() -> LruCache<DigestKey, RetainedDigestBinding> {
    LruCache::new(NonZeroUsize::new(MAX_RETAINED_BINDINGS).expect("non-zero capacity"))
}

struct State {
    entries: Entries,
    retained_bindings: LruCache<DigestKey, RetainedDigestBinding>,
    charged: u64,
    next_op_seq: u64,
    pending_wal: VecDeque<WalOp>,
}

impl State {
    fn estimated_metadata_bytes(&self) -> usize {
        self.entries.estimated_metadata_bytes().saturating_add(
            self.retained_bindings
                .len()
                .saturating_mul(RETAINED_BINDING_METADATA_BYTES),
        )
    }
}

struct PendingWriteGuard {
    cache: Arc<CiphertextCache>,
    bytes: u64,
}

impl PendingWriteGuard {
    fn try_acquire(cache: &Arc<CiphertextCache>, bytes: u64) -> Option<Self> {
        let mut current = cache.pending_write_bytes.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(bytes)?;
            if next > MAX_PENDING_DISK_WRITE_BYTES {
                return None;
            }
            match cache.pending_write_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let guard = Self {
                        cache: Arc::clone(cache),
                        bytes,
                    };
                    guard.cache.observe_dirty_bytes();
                    return Some(guard);
                }
                Err(observed) => current = observed,
            }
        }
    }
}

impl Drop for PendingWriteGuard {
    fn drop(&mut self) {
        self.cache
            .pending_write_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.cache.observe_dirty_bytes();
        }));
    }
}

#[cfg(test)]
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

#[derive(Debug, PartialEq)]
pub(super) enum VerifiedCacheRead {
    Hit { bytes: Bytes, resident_id: u64 },
    LengthMismatch { bytes: Bytes, resident_id: u64 },
    Miss,
    Missing { resident_id: Option<u64> },
    Busy,
    Corrupt { resident_id: Option<u64> },
    Timeout,
    Error,
}

impl VerifiedCacheRead {
    fn label(&self) -> &'static str {
        match self {
            Self::Hit { .. } => "hit",
            Self::LengthMismatch { .. } | Self::Miss => "miss",
            Self::Missing { .. } => "missing",
            Self::Busy => "busy",
            Self::Corrupt { .. } => "corrupt",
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
    resident_ids: Mutex<HashMap<DigestKey, u64>>,
    manifest_writer: Mutex<ManifestWriter>,
    next_gen: AtomicU64,
    next_resident_id: AtomicU64,
    pending_write_bytes: AtomicU64,
    directory: CacheDirectory,
    limits: CheckpointDiskCacheLimits,
    max_entries: usize,
    observer: RwLock<Option<Arc<dyn StorageObserver>>>,
    operations: Arc<Semaphore>,
    concurrency: usize,
    // Separate bounded write semaphore so background NVMe fills cannot starve
    // foreground disk-cache reads during cold bursts.
    write_operations: Arc<Semaphore>,
    write_concurrency: usize,
    // Dedicated cancellation-safe ciphertext memory bound for blocking disk range reads
    // (including detached workers after caller timeout/cancellation).
    range_buffer_units: Arc<Semaphore>,
    range_buffer_unit_limit: usize,
    #[cfg(test)]
    read_gate: Option<Arc<TestGate>>,
    #[cfg(test)]
    open_gate: Option<Arc<TestGate>>,
    #[cfg(test)]
    write_gate: Option<Arc<TestGate>>,
    #[cfg(test)]
    read_wait_override: Option<Duration>,
}

impl CiphertextCache {
    /// A nonblocking cache-index hint only. Missing, corrupt and contended
    /// entries can all report false; actual reads still authenticate the bytes.
    pub(super) fn contains(&self, reference: &ObjectRef) -> bool {
        let Some(digest) = parse_digest_hex(&reference.sha256) else {
            return false;
        };
        self.state
            .try_lock()
            .ok()
            .is_some_and(|state| state.entries.peek(&digest).is_some())
    }

    pub(super) fn contains_digest(&self, reference: &ObjectRef) -> bool {
        let Some(digest) = parse_digest_hex(&reference.sha256) else {
            return false;
        };
        self.state
            .lock()
            .ok()
            .is_some_and(|state| state.entries.peek(&digest).is_some())
    }

    pub(super) fn busy_wait_deadline(deadline: tokio::time::Instant) -> tokio::time::Instant {
        deadline.min(tokio::time::Instant::now() + BUSY_SLOT_WAIT_MAX)
    }

    pub(super) async fn acquire_busy_slot(
        &self,
        deadline: tokio::time::Instant,
    ) -> Option<OwnedSemaphorePermit> {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return None;
        }
        let busy_deadline = deadline.min(now + BUSY_SLOT_WAIT_MAX);
        tokio::time::timeout_at(busy_deadline, self.operations.clone().acquire_owned())
            .await
            .ok()?
            .ok()
    }

    pub(super) fn max_concurrent_operations(&self) -> usize {
        self.concurrency
            .min(self.operations.available_permits().max(1))
    }

    pub(super) fn mark_digest_verified(
        &self,
        digest: &str,
        expected_resident_id: u64,
        verified_bytes: u64,
        header_sha256: Option<[u8; 32]>,
    ) {
        let Some(digest) = parse_digest_hex(digest) else {
            return;
        };
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let Ok(ids) = self.resident_ids.lock() else {
            return;
        };
        if ids.get(&digest).copied() != Some(expected_resident_id) {
            return;
        }
        if let Some(resident) = state.entries.peek_mut(&digest) {
            resident.stored_bytes = Some(verified_bytes);
            resident.header_sha256 = header_sha256;
            resident.digest_verified = true;
        }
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
        let write_concurrency = (concurrency / 2).clamp(1, 32);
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
                observer.as_deref(),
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
                    retained_bindings: new_retained_bindings(),
                    charged: 0,
                    next_op_seq: 1,
                    pending_wal: VecDeque::new(),
                },
                1,
            )
        };
        let next_resident_id = AtomicU64::new(1);
        let mut resident_ids = HashMap::new();
        for entry in initial_state.entries.snapshot_manifest() {
            let id = next_resident_id.fetch_add(1, Ordering::Relaxed);
            resident_ids.insert(entry.digest, id);
        }
        let cache = Arc::new(Self {
            state: Mutex::new(initial_state),
            resident_ids: Mutex::new(resident_ids),
            manifest_writer: Mutex::new(ManifestWriter::default()),
            next_gen: AtomicU64::new(initial_gen),
            next_resident_id,
            pending_write_bytes: AtomicU64::new(0),
            directory,
            limits,
            max_entries,
            observer: RwLock::new(observer),
            operations: Arc::new(Semaphore::new(concurrency)),
            concurrency,
            write_operations: Arc::new(Semaphore::new(write_concurrency)),
            write_concurrency,
            range_buffer_units: Arc::new(Semaphore::new(DEFAULT_MAX_IN_FLIGHT_DISK_RANGE_UNITS)),
            range_buffer_unit_limit: DEFAULT_MAX_IN_FLIGHT_DISK_RANGE_UNITS,
            #[cfg(test)]
            read_gate: None,
            #[cfg(test)]
            open_gate: None,
            #[cfg(test)]
            write_gate: None,
            #[cfg(test)]
            read_wait_override: None,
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
            let observer = self.registered_observer();
            if let Err(err) = write_manifest_atomic(
                root,
                manifest_path,
                snapshot_seq,
                &snapshot,
                observer.as_deref(),
            ) {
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
            let file_len = file
                .metadata()
                .map(|m| m.len())
                .unwrap_or(encoded_batch.len() as u64);
            let observer = self.registered_observer();
            advise_dont_need(&file, 0, file_len, observer.as_deref(), "wal_write");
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
        let Some(observer) = self.registered_observer() else {
            return;
        };
        observer.set_checkpoint_disk_cache_gauge("capacity_bytes", self.limits.capacity_bytes);
        observer
            .set_checkpoint_disk_cache_gauge("reserve_bytes", self.limits.minimum_available_bytes);
        if let Ok(state) = self.state.lock() {
            self.observe_entry_state_with(&observer, &state);
        }
    }

    pub(super) fn observe(&self, operation: &'static str, outcome: &'static str) {
        if let Some(observer) = self.registered_observer() {
            observer.observe_checkpoint_disk_cache(operation, outcome);
        }
    }

    fn observe_dirty_bytes(&self) {
        if let Some(observer) = self.registered_observer() {
            observer.set_disk_cache_dirty_bytes(self.pending_write_bytes.load(Ordering::Acquire));
        }
    }

    fn observe_insert_bypass(&self, reason: &'static str) {
        if let Some(observer) = self.registered_observer() {
            observer.observe_disk_cache_insert_bypass(reason);
        }
    }

    fn observe_entry_state(&self, state: &State) {
        let Some(observer) = self.registered_observer() else {
            return;
        };
        self.observe_entry_state_with(&observer, state);
    }

    fn observe_entry_state_with(&self, observer: &Arc<dyn StorageObserver>, state: &State) {
        observer.set_checkpoint_disk_cache_gauge("entries", state.entries.len() as u64);
        observer.set_checkpoint_disk_cache_gauge("charged_bytes", state.charged);
        observer.set_checkpoint_disk_cache_gauge(
            "metadata_bytes",
            state.estimated_metadata_bytes() as u64,
        );
        observer.set_checkpoint_disk_cache_gauge("ghost_entries", state.entries.ghost_len() as u64);
    }

    /// Wait for the disk permits occupied at this instant. This is a test and
    /// inspection barrier, not a quiescence proof against concurrent new work.
    pub(super) async fn idle(&self) {
        if let Ok(permits) = self.operations.acquire_many(self.concurrency as u32).await {
            drop(permits);
        }
        if let Ok(permits) = self
            .write_operations
            .acquire_many(self.write_concurrency as u32)
            .await
        {
            drop(permits);
        }
    }

    #[cfg(test)]
    pub(super) fn operations_for_test(&self) -> Arc<Semaphore> {
        self.operations.clone()
    }

    #[cfg(test)]
    pub(super) fn write_operations_for_test(&self) -> Arc<Semaphore> {
        self.write_operations.clone()
    }

    #[cfg(test)]
    pub(super) fn cached_file(&self, reference: &ObjectRef) -> Option<std::path::PathBuf> {
        let digest = parse_digest_hex(&reference.sha256)?;
        self.state
            .lock()
            .ok()?
            .entries
            .peek(&digest)
            .map(|resident| resident.file.to_path_buf())
    }

    fn read_wait(&self) -> Duration {
        #[cfg(test)]
        if let Some(wait) = self.read_wait_override {
            return wait;
        }
        CACHE_READ_WAIT
    }

    #[cfg(test)]
    pub(super) fn resident_id(&self, reference: &ObjectRef) -> Option<u64> {
        let digest = parse_digest_hex(&reference.sha256)?;
        self.resident_ids.lock().ok()?.get(&digest).copied()
    }

    #[cfg(test)]
    pub(super) fn gate_opens_for_test(
        &mut self,
        entered: std::sync::mpsc::Sender<()>,
        release: tokio::sync::mpsc::UnboundedReceiver<()>,
    ) {
        self.open_gate = Some(Arc::new(TestGate {
            entered,
            release: tokio::sync::Mutex::new(release),
        }));
    }

    #[cfg(test)]
    pub(super) fn set_read_wait_for_test(&mut self, wait: Duration) {
        self.read_wait_override = Some(wait);
    }

    #[cfg(test)]
    pub(super) fn set_range_buffer_unit_limit_for_test(&mut self, units: usize) {
        self.range_buffer_unit_limit = units;
        self.range_buffer_units = Arc::new(Semaphore::new(units));
    }

    #[cfg(test)]
    pub(super) fn available_range_buffer_units(&self) -> usize {
        self.range_buffer_units.available_permits()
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

    #[cfg(test)]
    pub(super) async fn get(self: &Arc<Self>, reference: &ObjectRef) -> CacheReadOutcome {
        match self.get_verified(reference).await {
            VerifiedCacheRead::Hit { bytes, .. } => CacheReadOutcome::Hit(bytes),
            VerifiedCacheRead::LengthMismatch { .. } | VerifiedCacheRead::Corrupt { .. } => {
                CacheReadOutcome::Corrupt
            }
            VerifiedCacheRead::Miss => CacheReadOutcome::Miss,
            VerifiedCacheRead::Missing { .. } => CacheReadOutcome::Missing,
            VerifiedCacheRead::Busy => CacheReadOutcome::Busy,
            VerifiedCacheRead::Timeout => CacheReadOutcome::Timeout,
            VerifiedCacheRead::Error => CacheReadOutcome::Error,
        }
    }

    pub(super) async fn get_verified(self: &Arc<Self>, reference: &ObjectRef) -> VerifiedCacheRead {
        let Some(digest) = parse_digest_hex(&reference.sha256) else {
            self.observe("read", "miss");
            return VerifiedCacheRead::Miss;
        };
        let Ok(permit) = self.operations.clone().try_acquire_owned() else {
            self.observe("read", "busy");
            return VerifiedCacheRead::Busy;
        };
        self.get_verified_inner(digest, reference.bytes, permit)
            .await
    }

    pub(super) async fn get_verified_with_permit(
        self: &Arc<Self>,
        reference: &ObjectRef,
        permit: OwnedSemaphorePermit,
    ) -> VerifiedCacheRead {
        let Some(digest) = parse_digest_hex(&reference.sha256) else {
            drop(permit);
            self.observe("read", "miss");
            return VerifiedCacheRead::Miss;
        };
        self.get_verified_inner(digest, reference.bytes, permit)
            .await
    }

    async fn get_verified_inner(
        self: &Arc<Self>,
        digest: DigestKey,
        expected_ref_bytes: u64,
        permit: OwnedSemaphorePermit,
    ) -> VerifiedCacheRead {
        let cache = self.clone();
        let task = tokio::task::spawn_blocking(move || {
            // Drop order matters: `_permit` is declared before `cache` so the
            // `Arc<CiphertextCache>` (and any persistent `_dir_lock`) is always
            // dropped before releasing the semaphore permit that unblocks `idle()`.
            let _permit = permit;
            let cache = cache;
            #[cfg(test)]
            wait_for_test_gate(&cache.read_gate);
            let (path, resident_id) = {
                let mut state = cache.state.lock().map_err(|_| ())?;
                let ids = cache.resident_ids.lock().map_err(|_| ())?;
                let Some(cached) = state.entries.get(&digest) else {
                    return Ok(VerifiedCacheRead::Miss);
                };
                let Some(&resident_id) = ids.get(&digest) else {
                    return Ok(VerifiedCacheRead::Miss);
                };
                (cached.file.to_path_buf(), resident_id)
            };
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(VerifiedCacheRead::Missing {
                        resident_id: Some(resident_id),
                    });
                }
                Err(_) => return Err(()),
            };
            let file_len = file.metadata().map_err(|_| ())?.len();
            if file_len == 0 || file_len > MAX_OBJECT_BYTES as u64 {
                return Ok(VerifiedCacheRead::Corrupt {
                    resident_id: Some(resident_id),
                });
            }
            let Ok(read_len) = usize::try_from(file_len) else {
                return Ok(VerifiedCacheRead::Corrupt {
                    resident_id: Some(resident_id),
                });
            };
            advise_random(&file);
            let mut bytes = vec![0u8; read_len];
            #[cfg(unix)]
            let read_result = std::os::unix::fs::FileExt::read_exact_at(&file, &mut bytes, 0);
            #[cfg(not(unix))]
            let read_result = {
                let mut reader = &file;
                std::io::Read::read_exact(&mut reader, &mut bytes)
            };
            let observer = cache.registered_observer();
            advise_dont_need(&file, 0, file_len, observer.as_deref(), "read");
            match read_result {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                    return Ok(VerifiedCacheRead::Corrupt {
                        resident_id: Some(resident_id),
                    });
                }
                Err(_) => return Err(()),
            }
            if file.metadata().map_err(|_| ())?.len() != file_len {
                return Ok(VerifiedCacheRead::Corrupt {
                    resident_id: Some(resident_id),
                });
            }
            if parse_digest_hex(&checksum(&bytes)) != Some(digest) {
                return Ok(VerifiedCacheRead::Corrupt {
                    resident_id: Some(resident_id),
                });
            }
            if file_len == expected_ref_bytes {
                Ok(VerifiedCacheRead::Hit {
                    bytes: Bytes::from(bytes),
                    resident_id,
                })
            } else {
                Ok(VerifiedCacheRead::LengthMismatch {
                    bytes: Bytes::from(bytes),
                    resident_id,
                })
            }
        });
        let outcome = match tokio::time::timeout(self.read_wait(), task).await {
            Ok(result) => result
                .unwrap_or(Err(()))
                .unwrap_or(VerifiedCacheRead::Error),
            Err(_) => VerifiedCacheRead::Timeout,
        };
        self.observe("read", outcome.label());
        outcome
    }

    pub(super) async fn invalidate_corrupt_resident(
        self: &Arc<Self>,
        digest: &str,
        expected_resident_id: u64,
    ) {
        let Some(digest) = parse_digest_hex(digest) else {
            return;
        };
        let Ok(permit) = self.operations.clone().try_acquire_owned() else {
            return;
        };
        let removed = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            let Ok(mut ids) = self.resident_ids.lock() else {
                return;
            };
            if ids.get(&digest).copied() != Some(expected_resident_id) {
                return;
            }
            let Some(old) = state.entries.remove(&digest) else {
                ids.remove(&digest);
                return;
            };
            ids.remove(&digest);
            let (wal_op, file) =
                remove_entry_locked(&mut state, digest, old, self.directory.is_persistent());
            if let Some(op) = wal_op {
                state.pending_wal.push_back(op);
            }
            self.observe("eviction", "corrupt");
            self.observe_entry_state(&state);
            file
        };
        let cache = Arc::clone(self);
        let task = tokio::task::spawn_blocking(move || {
            // Drop order matters: `_permit` is declared before `cache` so the
            // `Arc<CiphertextCache>` (and any persistent `_dir_lock`) is always
            // dropped before releasing the semaphore permit that unblocks `idle()`.
            let _permit = permit;
            let cache = cache;
            unlink_cached_file(removed);
            if cache.directory.is_persistent() {
                let _ = cache.persist_manifest_or_wal();
            }
        });
        let _ = tokio::time::timeout(self.read_wait(), task).await;
    }

    pub(super) async fn open_for_range_reads(
        self: &Arc<Self>,
        reference: &ObjectRef,
        require_header_sha256: bool,
    ) -> OpenRangeReadOutcome {
        self.open_for_range_reads_inner(reference, require_header_sha256, None)
            .await
    }

    pub(super) async fn open_for_range_reads_with_permit(
        self: &Arc<Self>,
        reference: &ObjectRef,
        require_header_sha256: bool,
        permit: OwnedSemaphorePermit,
    ) -> OpenRangeReadOutcome {
        self.open_for_range_reads_inner(reference, require_header_sha256, Some(permit))
            .await
    }

    async fn open_for_range_reads_inner(
        self: &Arc<Self>,
        reference: &ObjectRef,
        require_header_sha256: bool,
        permit: Option<OwnedSemaphorePermit>,
    ) -> OpenRangeReadOutcome {
        let Some(digest) = parse_digest_hex(&reference.sha256) else {
            self.observe("read", "miss");
            return OpenRangeReadOutcome::Miss(None);
        };
        let (path, stored_bytes, header_sha256, resident_id) = {
            let Ok(mut state) = self.state.lock() else {
                self.observe("read", "error");
                return OpenRangeReadOutcome::Error(None);
            };
            let Some(peeked) = state.entries.peek(&digest) else {
                self.observe("read", "miss");
                let Some(&binding) = state.retained_bindings.get(&digest) else {
                    return OpenRangeReadOutcome::Miss(None);
                };
                if binding.stored_bytes != reference.bytes {
                    return OpenRangeReadOutcome::LengthMismatch;
                }
                if let Some(header_sha256) = binding.header_sha256 {
                    return OpenRangeReadOutcome::Miss(Some(header_sha256));
                }
                if require_header_sha256 {
                    return OpenRangeReadOutcome::RequireVerifiedWholeRead;
                }
                return OpenRangeReadOutcome::Miss(None);
            };
            let Ok(ids) = self.resident_ids.lock() else {
                self.observe("read", "error");
                return OpenRangeReadOutcome::Error(None);
            };
            let resident_id = ids.get(&digest).copied();
            if !peeked.digest_verified {
                return OpenRangeReadOutcome::LegacyFallback(resident_id);
            }
            let Some(stored_bytes) = peeked.stored_bytes else {
                return OpenRangeReadOutcome::LegacyFallback(resident_id);
            };
            if stored_bytes != reference.bytes {
                self.observe("read", "miss");
                return OpenRangeReadOutcome::LengthMismatch;
            }
            if require_header_sha256 && peeked.header_sha256.is_none() {
                return OpenRangeReadOutcome::LegacyFallback(resident_id);
            }
            let Some(cached) = state.entries.get(&digest) else {
                self.observe("read", "miss");
                return OpenRangeReadOutcome::Miss(None);
            };
            let header_sha256 = cached.header_sha256;
            let path = cached.file.to_path_buf();
            let Some(resident_id) = resident_id else {
                self.observe("read", "miss");
                return OpenRangeReadOutcome::Miss(header_sha256);
            };
            (path, stored_bytes, header_sha256, resident_id)
        };
        let permit = match permit {
            Some(permit) => permit,
            None => match self.operations.clone().try_acquire_owned() {
                Ok(permit) => permit,
                Err(_) => {
                    self.observe("read", "busy");
                    return OpenRangeReadOutcome::Busy(header_sha256);
                }
            },
        };
        let cache = Arc::clone(self);
        enum OpenStep {
            Opened(File),
            Missing,
            Corrupt,
            Error,
        }
        let task = tokio::task::spawn_blocking(move || {
            // Drop order matters: `_permit` is declared before `cache` so the
            // `Arc<CiphertextCache>` (and any persistent `_dir_lock`) is always
            // dropped before releasing the semaphore permit that unblocks `idle()`.
            let _permit = permit;
            let _cache = cache;
            #[cfg(test)]
            wait_for_test_gate(&_cache.open_gate);
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    return OpenStep::Missing;
                }
                Err(_) => return OpenStep::Error,
            };
            let Ok(meta) = file.metadata() else {
                return OpenStep::Error;
            };
            if meta.len() != stored_bytes {
                return OpenStep::Corrupt;
            }
            advise_random(&file);
            OpenStep::Opened(file)
        });
        let step = match tokio::time::timeout(self.read_wait(), task).await {
            Ok(Ok(step)) => step,
            Ok(Err(_)) => {
                self.observe("read", "error");
                return OpenRangeReadOutcome::Error(header_sha256);
            }
            Err(_) => {
                self.observe("read", "timeout");
                return OpenRangeReadOutcome::Timeout(header_sha256);
            }
        };
        match step {
            OpenStep::Opened(file) => OpenRangeReadOutcome::Hit(DiskRangeBackend {
                cache: Arc::clone(self),
                file: Arc::new(file),
                #[cfg(not(unix))]
                seek_lock: Arc::new(Mutex::new(())),
                expected_bytes: stored_bytes,
                header_sha256,
                resident_id,
                bytes_read: Arc::new(AtomicU64::new(0)),
                last_failure: Arc::new(AtomicU8::new(LocalDiskFailure::None as u8)),
            }),
            OpenStep::Missing => {
                self.invalidate_corrupt_resident(&reference.sha256, resident_id)
                    .await;
                self.observe("read", "missing");
                OpenRangeReadOutcome::Missing(header_sha256)
            }
            OpenStep::Corrupt => {
                self.invalidate_corrupt_resident(&reference.sha256, resident_id)
                    .await;
                self.observe("read", "corrupt");
                OpenRangeReadOutcome::Corrupt(header_sha256)
            }
            OpenStep::Error => {
                self.observe("read", "error");
                OpenRangeReadOutcome::Error(header_sha256)
            }
        }
    }

    pub(super) fn start_insert(
        self: &Arc<Self>,
        reference: &ObjectRef,
        encoded: Bytes,
        header_sha256: Option<[u8; 32]>,
    ) -> CacheWriteStart {
        // Cache ciphertext-framed objects only, never unencrypted or unknown frames.
        if !encoded.starts_with(b"S3SE") {
            self.observe("write", CacheWriteOutcome::Rejected.label());
            return Err(CacheWriteOutcome::Rejected);
        }
        if encoded.len() > MAX_OBJECT_BYTES {
            self.observe("write", CacheWriteOutcome::Oversized.label());
            self.observe_insert_bypass("oversized");
            return Err(CacheWriteOutcome::Oversized);
        }
        let Some(digest) = parse_digest_hex(&reference.sha256) else {
            self.observe("write", CacheWriteOutcome::Rejected.label());
            return Err(CacheWriteOutcome::Rejected);
        };
        let cache = self.clone();
        let Ok(permit) = self.write_operations.clone().try_acquire_owned() else {
            self.observe("write", CacheWriteOutcome::Busy.label());
            self.observe_insert_bypass("busy");
            return Err(CacheWriteOutcome::Busy);
        };
        let Some(write_guard) = PendingWriteGuard::try_acquire(self, encoded.len() as u64) else {
            self.observe("write", CacheWriteOutcome::Busy.label());
            self.observe_insert_bypass("dirty_budget");
            return Err(CacheWriteOutcome::Busy);
        };
        let task = tokio::task::spawn_blocking(move || {
            // Drop order matters: `_write_guard` drops first (clearing dirty bytes),
            // then `cache`, and finally `_permit` (unblocking `idle()`).
            let _permit = permit;
            let cache = cache;
            let _write_guard = write_guard;
            let charge = (encoded.len() as u64).next_multiple_of(MIN_ENTRY_CHARGE);
            if charge > cache.limits.capacity_bytes {
                cache.observe("write", CacheWriteOutcome::OverCapacity.label());
                cache.observe_insert_bypass("over_capacity");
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
                            cache.observe("write", CacheWriteOutcome::Reserve.label());
                            cache.observe_insert_bypass("reserve");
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
            let observer = cache.registered_observer();
            let mode = if cache.directory.is_persistent() {
                "persistent"
            } else {
                "ephemeral"
            };
            if finish_blob_write(
                file.as_file(),
                encoded.len() as u64,
                observer.as_deref(),
                mode,
            )
            .is_err()
            {
                cache.observe("write", CacheWriteOutcome::Error.label());
                return CacheWriteOutcome::Error;
            }
            let (pending, blob_gen) = if cache.directory.is_persistent() {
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
                let mut ids = match cache.resident_ids.lock() {
                    Ok(ids) => ids,
                    Err(_) => {
                        cache.observe("write", CacheWriteOutcome::Error.label());
                        return CacheWriteOutcome::Error;
                    }
                };
                // Repair a missing or corrupt file on the next authoritative read.
                let mut removed = Vec::new();
                let mut wal_ops = Vec::new();
                let persistent = cache.directory.is_persistent();
                let outcome = (|| {
                    if let Some(old) = state.entries.remove(&digest) {
                        ids.remove(&digest);
                        let (wal_op, file) =
                            remove_entry_locked(&mut state, digest, old, persistent);
                        wal_ops.extend(wal_op);
                        removed.push(file);
                        cache.observe("eviction", "replacement");
                    }
                    while state.charged > cache.limits.capacity_bytes - charge
                        || (persistent && state.entries.len() >= cache.max_entries)
                    {
                        let Some((evicted_digest, old)) = state.entries.evict() else {
                            return CacheWriteOutcome::Error;
                        };
                        ids.remove(&evicted_digest);
                        let (wal_op, file) =
                            remove_entry_locked(&mut state, evicted_digest, old, persistent);
                        wal_ops.extend(wal_op);
                        removed.push(file);
                        cache.observe("eviction", "capacity");
                    }
                    state.charged = state.charged.saturating_add(charge);
                    let stored_bytes = encoded.len() as u64;
                    let resident =
                        Resident::new(pending, stored_bytes, header_sha256, charge, blob_gen);
                    let queue = state.entries.insert(digest, resident);
                    state.retained_bindings.pop(&digest);
                    let resident_id = cache.next_resident_id.fetch_add(1, Ordering::Relaxed);
                    ids.insert(digest, resident_id);
                    if persistent {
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
                                stored_bytes: Some(stored_bytes),
                                header_sha256,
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
                unlink_cached_file(old_file);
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
        match self.start_insert(reference, encoded, None) {
            Ok(task) => task.await.unwrap_or(CacheWriteOutcome::Error),
            Err(outcome) => outcome,
        }
    }
}

fn remove_entry_locked(
    state: &mut State,
    digest: DigestKey,
    old: Resident,
    persistent: bool,
) -> (Option<WalOp>, CachedFile) {
    state.charged = state.charged.saturating_sub(old.charge);
    if old.digest_verified
        && let Some(stored_bytes) = old.stored_bytes
    {
        state.retained_bindings.put(
            digest,
            RetainedDigestBinding {
                stored_bytes,
                header_sha256: old.header_sha256,
            },
        );
    }
    let wal_op = if persistent {
        let op_seq = state.next_op_seq;
        state.next_op_seq = state.next_op_seq.saturating_add(1);
        Some(WalOp::Remove {
            op_seq,
            digest,
            generation: old.generation,
        })
    } else {
        None
    };
    (wal_op, old.file)
}

fn unlink_cached_file(file: CachedFile) {
    if let CachedFile::Persistent(path) = file {
        let _ = std::fs::remove_file(path);
    }
}

#[derive(Debug)]
pub(super) enum OpenRangeReadOutcome {
    Hit(DiskRangeBackend),
    LegacyFallback(Option<u64>),
    RequireVerifiedWholeRead,
    LengthMismatch,
    Miss(Option<[u8; 32]>),
    Busy(Option<[u8; 32]>),
    Timeout(Option<[u8; 32]>),
    Missing(Option<[u8; 32]>),
    Corrupt(Option<[u8; 32]>),
    Error(Option<[u8; 32]>),
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LocalDiskFailure {
    None = 0,
    Busy = 1,
    Timeout = 2,
    Missing = 3,
    Corrupt = 4,
    Io = 5,
    InvalidRequest = 6,
}

impl LocalDiskFailure {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Busy,
            2 => Self::Timeout,
            3 => Self::Missing,
            4 => Self::Corrupt,
            5 => Self::Io,
            6 => Self::InvalidRequest,
            _ => Self::None,
        }
    }
}

#[derive(Debug)]
enum DiskRangeError {
    Busy,
    Timeout,
    Missing,
    Truncated,
    InvalidRange { start: u64, end: u64, expected: u64 },
    LengthOverflow,
    Io(std::io::ErrorKind),
    JoinFailed,
}

impl std::fmt::Display for DiskRangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy => f.write_str("checkpoint disk cache busy"),
            Self::Timeout => f.write_str("checkpoint disk cache read timed out"),
            Self::Missing => f.write_str("cached ciphertext file missing"),
            Self::Truncated => f.write_str("cached ciphertext file truncated or length mismatch"),
            Self::InvalidRange {
                start,
                end,
                expected,
            } => write!(
                f,
                "invalid cached ciphertext range {start}..{end} for {expected}-byte object"
            ),
            Self::LengthOverflow => f.write_str("cached ciphertext range length overflow"),
            Self::Io(kind) => write!(f, "cached ciphertext read failed: {kind:?}"),
            Self::JoinFailed => f.write_str("cached ciphertext read task failed"),
        }
    }
}

impl std::error::Error for DiskRangeError {}

fn not_implemented(operation: &str) -> object_store::Error {
    object_store::Error::NotImplemented {
        operation: operation.to_owned(),
        implementer: "DiskRangeBackend".to_owned(),
    }
}

fn disk_range_error(location: &ObjectPath, error: DiskRangeError) -> object_store::Error {
    let _ = location;
    object_store::Error::Generic {
        store: "checkpoint_disk_cache",
        source: Box::new(error),
    }
}

fn read_range_specs(
    file: &File,
    #[cfg(not(unix))] seek_lock: &Mutex<()>,
    specs: &[(u64, usize)],
    bytes_read: &AtomicU64,
    metrics: Option<&dyn StorageObserver>,
) -> std::result::Result<Vec<Bytes>, DiskRangeError> {
    let mut out = Vec::with_capacity(specs.len());
    let mut attempted = 0usize;
    let read_all = (|| -> std::result::Result<(), DiskRangeError> {
        for &(start, len) in specs {
            attempted += 1;
            if len == 0 {
                out.push(Bytes::new());
                continue;
            }
            let mut buf = vec![0u8; len];
            #[cfg(unix)]
            let read_res = std::os::unix::fs::FileExt::read_exact_at(file, &mut buf, start);
            #[cfg(not(unix))]
            let read_res = {
                use std::io::{Read, Seek, SeekFrom};
                let _guard = seek_lock
                    .lock()
                    .map_err(|_| DiskRangeError::Io(std::io::ErrorKind::Other))?;
                let mut reader = file;
                reader
                    .seek(SeekFrom::Start(start))
                    .and_then(|_| reader.read_exact(&mut buf))
            };
            match read_res {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                    return Err(DiskRangeError::Truncated);
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    return Err(DiskRangeError::Missing);
                }
                Err(err) => return Err(DiskRangeError::Io(err.kind())),
            }
            bytes_read.fetch_add(len as u64, Ordering::Relaxed);
            out.push(Bytes::from(buf));
        }
        Ok(())
    })();
    // Release pages for every slice attempted so far, including any partially-populated failing slice.
    advise_coalesced_dont_need(file, &specs[..attempted], metrics, "range_read");
    read_all?;
    Ok(out)
}

/// Positional read-only `ObjectStore` adapter over an opened cached NVMe ciphertext file.
pub(super) struct DiskRangeBackend {
    cache: Arc<CiphertextCache>,
    file: Arc<File>,
    #[cfg(not(unix))]
    seek_lock: Arc<Mutex<()>>,
    expected_bytes: u64,
    header_sha256: Option<[u8; 32]>,
    resident_id: u64,
    bytes_read: Arc<AtomicU64>,
    last_failure: Arc<AtomicU8>,
}

impl std::fmt::Debug for DiskRangeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskRangeBackend")
            .field("expected_bytes", &self.expected_bytes)
            .field("resident_id", &self.resident_id)
            .field("bytes_read", &self.bytes_read())
            .field("failure_kind", &self.failure_kind())
            .finish()
    }
}

impl std::fmt::Display for DiskRangeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DiskRangeBackend")
    }
}

impl DiskRangeBackend {
    pub(super) fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    pub(super) fn resident_id(&self) -> u64 {
        self.resident_id
    }

    pub(super) fn header_sha256(&self) -> Option<[u8; 32]> {
        self.header_sha256
    }

    pub(super) fn failure_kind(&self) -> LocalDiskFailure {
        LocalDiskFailure::from_u8(self.last_failure.load(Ordering::Acquire))
    }

    fn set_failure(&self, kind: LocalDiskFailure) {
        self.last_failure.store(kind as u8, Ordering::Release);
    }

    async fn read_ranges_inner(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.set_failure(LocalDiskFailure::None);
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let mut specs = Vec::with_capacity(ranges.len());
        let mut total_bytes = 0usize;
        let max_batch = MAX_OBJECT_BYTES.saturating_mul(4);
        for range in ranges {
            if range.start > range.end || range.end > self.expected_bytes {
                self.set_failure(LocalDiskFailure::InvalidRequest);
                return Err(disk_range_error(
                    location,
                    DiskRangeError::InvalidRange {
                        start: range.start,
                        end: range.end,
                        expected: self.expected_bytes,
                    },
                ));
            }
            let len_u64 = range.end - range.start;
            let len = usize::try_from(len_u64).map_err(|_| {
                self.set_failure(LocalDiskFailure::InvalidRequest);
                disk_range_error(location, DiskRangeError::LengthOverflow)
            })?;
            total_bytes = total_bytes
                .checked_add(len)
                .filter(|&sum| sum <= max_batch)
                .ok_or_else(|| {
                    self.set_failure(LocalDiskFailure::InvalidRequest);
                    disk_range_error(location, DiskRangeError::LengthOverflow)
                })?;
            specs.push((range.start, len));
        }

        let Ok(permit) = self.cache.operations.clone().try_acquire_owned() else {
            self.set_failure(LocalDiskFailure::Busy);
            return Err(disk_range_error(location, DiskRangeError::Busy));
        };
        let buffer_units = total_bytes.div_ceil(DISK_RANGE_BUFFER_UNIT_BYTES);
        let buffer_permit = if buffer_units > 0 {
            let Ok(units) = u32::try_from(buffer_units) else {
                self.set_failure(LocalDiskFailure::InvalidRequest);
                return Err(disk_range_error(location, DiskRangeError::LengthOverflow));
            };
            if buffer_units > self.cache.range_buffer_unit_limit {
                self.set_failure(LocalDiskFailure::Busy);
                return Err(disk_range_error(location, DiskRangeError::Busy));
            }
            let Ok(buf_permit) = self
                .cache
                .range_buffer_units
                .clone()
                .try_acquire_many_owned(units)
            else {
                self.set_failure(LocalDiskFailure::Busy);
                return Err(disk_range_error(location, DiskRangeError::Busy));
            };
            Some(buf_permit)
        } else {
            None
        };
        let cache = Arc::clone(&self.cache);
        let file = Arc::clone(&self.file);
        #[cfg(not(unix))]
        let seek_lock = Arc::clone(&self.seek_lock);
        let expected_bytes = self.expected_bytes;
        let bytes_read = Arc::clone(&self.bytes_read);

        struct DiskRangeReadOutput {
            // Field drop order ensures allocated ciphertext buffers drop BEFORE releasing
            // the disk range buffer reservation, `_cache`, and the concurrency `_permit`.
            result: std::result::Result<Vec<Bytes>, DiskRangeError>,
            _buffer_permit: Option<tokio::sync::OwnedSemaphorePermit>,
            _cache: Arc<CiphertextCache>,
            _permit: tokio::sync::OwnedSemaphorePermit,
        }

        let task = tokio::task::spawn_blocking(move || -> DiskRangeReadOutput {
            let result = (|| -> std::result::Result<Vec<Bytes>, DiskRangeError> {
                #[cfg(test)]
                wait_for_test_gate(&cache.read_gate);
                let file_len = file
                    .metadata()
                    .map_err(|err| {
                        if err.kind() == std::io::ErrorKind::NotFound {
                            DiskRangeError::Missing
                        } else {
                            DiskRangeError::Io(err.kind())
                        }
                    })?
                    .len();
                if file_len != expected_bytes {
                    return Err(DiskRangeError::Truncated);
                }
                let observer = cache.registered_observer();
                read_range_specs(
                    &file,
                    #[cfg(not(unix))]
                    &seek_lock,
                    &specs,
                    &bytes_read,
                    observer.as_deref(),
                )
            })();
            DiskRangeReadOutput {
                result,
                _buffer_permit: buffer_permit,
                _cache: cache,
                _permit: permit,
            }
        });

        match tokio::time::timeout(self.cache.read_wait(), task).await {
            Ok(Ok(DiskRangeReadOutput {
                result: Ok(slices), ..
            })) => Ok(slices),
            Ok(Ok(DiskRangeReadOutput {
                result: Err(err), ..
            })) => {
                let kind = match &err {
                    DiskRangeError::Busy => LocalDiskFailure::Busy,
                    DiskRangeError::Timeout => LocalDiskFailure::Timeout,
                    DiskRangeError::Missing => LocalDiskFailure::Missing,
                    DiskRangeError::Truncated => LocalDiskFailure::Corrupt,
                    DiskRangeError::InvalidRange { .. } | DiskRangeError::LengthOverflow => {
                        LocalDiskFailure::InvalidRequest
                    }
                    DiskRangeError::Io(_) | DiskRangeError::JoinFailed => LocalDiskFailure::Io,
                };
                self.set_failure(kind);
                Err(disk_range_error(location, err))
            }
            Ok(Err(_)) => {
                self.set_failure(LocalDiskFailure::Io);
                Err(disk_range_error(location, DiskRangeError::JoinFailed))
            }
            Err(_) => {
                self.set_failure(LocalDiskFailure::Timeout);
                Err(disk_range_error(location, DiskRangeError::Timeout))
            }
        }
    }
}

#[async_trait]
impl ObjectStore for DiskRangeBackend {
    async fn put_opts(
        &self,
        _location: &ObjectPath,
        _payload: PutPayload,
        _opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        Err(not_implemented("put_opts"))
    }

    async fn put_multipart_opts(
        &self,
        _location: &ObjectPath,
        _opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(not_implemented("put_multipart_opts"))
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.set_failure(LocalDiskFailure::None);
        if options.head
            || options.if_match.is_some()
            || options.if_none_match.is_some()
            || options.if_modified_since.is_some()
            || options.if_unmodified_since.is_some()
            || options.version.is_some()
        {
            return Err(not_implemented("get_opts"));
        }
        let range = match options.range {
            Some(GetRange::Bounded(range)) => range,
            Some(GetRange::Offset(start)) => {
                if start >= self.expected_bytes {
                    self.set_failure(LocalDiskFailure::InvalidRequest);
                    return Err(disk_range_error(
                        location,
                        DiskRangeError::InvalidRange {
                            start,
                            end: self.expected_bytes,
                            expected: self.expected_bytes,
                        },
                    ));
                }
                start..self.expected_bytes
            }
            Some(GetRange::Suffix(len)) => {
                self.expected_bytes.saturating_sub(len)..self.expected_bytes
            }
            None => 0..self.expected_bytes,
        };
        let bytes = self
            .read_ranges_inner(location, std::slice::from_ref(&range))
            .await?
            .into_iter()
            .next()
            .unwrap_or_default();
        Ok(GetResult {
            payload: GetResultPayload::Stream(Box::pin(futures::stream::once(
                async move { Ok(bytes) },
            ))),
            meta: ObjectMeta {
                location: location.clone(),
                last_modified: Default::default(),
                size: self.expected_bytes,
                e_tag: None,
                version: None,
            },
            range,
            attributes: Default::default(),
            extensions: Default::default(),
        })
    }

    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.read_ranges_inner(location, ranges).await
    }

    fn delete_stream(
        &self,
        _locations: BoxStream<'static, object_store::Result<ObjectPath>>,
    ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
        futures::stream::once(async { Err(not_implemented("delete_stream")) }).boxed()
    }

    fn list(
        &self,
        _prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        futures::stream::once(async { Err(not_implemented("list")) }).boxed()
    }

    fn list_with_offset(
        &self,
        _prefix: Option<&ObjectPath>,
        _offset: &ObjectPath,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        futures::stream::once(async { Err(not_implemented("list_with_offset")) }).boxed()
    }

    async fn list_with_delimiter(
        &self,
        _prefix: Option<&ObjectPath>,
    ) -> object_store::Result<ListResult> {
        Err(not_implemented("list_with_delimiter"))
    }

    async fn copy_opts(
        &self,
        _from: &ObjectPath,
        _to: &ObjectPath,
        _options: CopyOptions,
    ) -> object_store::Result<()> {
        Err(not_implemented("copy_opts"))
    }

    async fn rename_opts(
        &self,
        _from: &ObjectPath,
        _to: &ObjectPath,
        _options: RenameOptions,
    ) -> object_store::Result<()> {
        Err(not_implemented("rename_opts"))
    }
}

#[cfg(test)]
mod page_alignment_tests {
    use super::{coalesce_page_aligned_ranges, page_aligned_dont_need_range_with};

    #[test]
    fn page_aligned_dont_need_range_table() {
        struct Case {
            name: &'static str,
            offset: u64,
            len: u64,
            page_size: u64,
            expected: Option<(u64, u64)>,
        }

        let cases = [
            Case {
                name: "zero_len_at_zero_4k",
                offset: 0,
                len: 0,
                page_size: 4096,
                expected: None,
            },
            Case {
                name: "zero_len_at_nonzero_4k",
                offset: 123,
                len: 0,
                page_size: 4096,
                expected: None,
            },
            Case {
                name: "zero_len_at_page_boundary_4k",
                offset: 4096,
                len: 0,
                page_size: 4096,
                expected: None,
            },
            Case {
                name: "zero_page_size",
                offset: 0,
                len: 80,
                page_size: 0,
                expected: None,
            },
            Case {
                name: "subpage_at_zero_4k",
                offset: 0,
                len: 80,
                page_size: 4096,
                expected: Some((0, 4096)),
            },
            Case {
                name: "subpage_interior_4k",
                offset: 100,
                len: 1536,
                page_size: 4096,
                expected: Some((0, 4096)),
            },
            Case {
                name: "cross_page_boundary_4k",
                offset: 4090,
                len: 20,
                page_size: 4096,
                expected: Some((0, 8192)),
            },
            Case {
                name: "exact_page_4k",
                offset: 4096,
                len: 4096,
                page_size: 4096,
                expected: Some((4096, 4096)),
            },
            Case {
                name: "overflow_saturation_4k",
                offset: u64::MAX - 10,
                len: 20,
                page_size: 4096,
                expected: Some((u64::MAX - 4095, 4095)),
            },
            Case {
                name: "subpage_interior_16k",
                offset: 5000,
                len: 1024,
                page_size: 16 * 1024,
                expected: Some((0, 16 * 1024)),
            },
            Case {
                name: "cross_page_boundary_16k",
                offset: 16 * 1024 - 8,
                len: 16,
                page_size: 16 * 1024,
                expected: Some((0, 32 * 1024)),
            },
            Case {
                name: "exact_page_16k",
                offset: 16 * 1024,
                len: 16 * 1024,
                page_size: 16 * 1024,
                expected: Some((16 * 1024, 16 * 1024)),
            },
            Case {
                name: "subpage_interior_64k",
                offset: 20_000,
                len: 4096,
                page_size: 64 * 1024,
                expected: Some((0, 64 * 1024)),
            },
            Case {
                name: "cross_page_boundary_64k",
                offset: 64 * 1024 - 1,
                len: 2,
                page_size: 64 * 1024,
                expected: Some((0, 128 * 1024)),
            },
            Case {
                name: "exact_page_64k",
                offset: 64 * 1024,
                len: 64 * 1024,
                page_size: 64 * 1024,
                expected: Some((64 * 1024, 64 * 1024)),
            },
            Case {
                name: "non_power_of_two_fallback",
                offset: 1500,
                len: 1000,
                page_size: 1000,
                expected: Some((1000, 2000)),
            },
        ];

        for case in cases {
            assert_eq!(
                page_aligned_dont_need_range_with(case.offset, case.len, case.page_size),
                case.expected,
                "case {} failed for offset={}, len={}, page_size={}",
                case.name,
                case.offset,
                case.len,
                case.page_size
            );
        }
    }

    #[test]
    fn coalesce_page_aligned_ranges_table() {
        struct Case {
            name: &'static str,
            specs: &'static [(u64, usize)],
            page_size: u64,
            expected: &'static [(u64, u64)],
        }

        let cases = [
            Case {
                name: "empty_specs",
                specs: &[],
                page_size: 4096,
                expected: &[],
            },
            Case {
                name: "all_zero_len_skipped",
                specs: &[(0, 0), (4096, 0), (9000, 0)],
                page_size: 4096,
                expected: &[],
            },
            Case {
                name: "zero_len_skipped_with_non_empty",
                specs: &[(0, 0), (100, 200), (8192, 0)],
                page_size: 4096,
                expected: &[(0, 4096)],
            },
            Case {
                name: "same_page_ranges_merge",
                specs: &[(100, 50), (2000, 100)],
                page_size: 4096,
                expected: &[(0, 4096)],
            },
            Case {
                name: "adjacent_pages_merge_unsorted",
                specs: &[(4096, 128), (0, 64)],
                page_size: 4096,
                expected: &[(0, 8192)],
            },
            Case {
                name: "overlapping_multi_page_merge",
                specs: &[(3000, 2000), (4000, 5000)],
                page_size: 4096,
                expected: &[(0, 12288)],
            },
            Case {
                name: "disjoint_ranges_stay_separate",
                specs: &[(8192, 100), (0, 100), (20_000, 100)],
                page_size: 4096,
                expected: &[(0, 4096), (8192, 4096), (16384, 4096)],
            },
            Case {
                name: "adjacent_merge_16k",
                specs: &[(0, 100), (16 * 1024, 100)],
                page_size: 16 * 1024,
                expected: &[(0, 32 * 1024)],
            },
            Case {
                name: "disjoint_16k",
                specs: &[(0, 100), (32 * 1024, 100)],
                page_size: 16 * 1024,
                expected: &[(0, 16 * 1024), (32 * 1024, 16 * 1024)],
            },
            Case {
                name: "shared_page_merge_64k",
                specs: &[(100, 64), (50_000, 128)],
                page_size: 64 * 1024,
                expected: &[(0, 64 * 1024)],
            },
        ];

        for case in cases {
            assert_eq!(
                coalesce_page_aligned_ranges(case.specs, case.page_size),
                case.expected,
                "case {} failed for page_size={}",
                case.name,
                case.page_size
            );
        }
    }
}
