#[cfg(feature = "lexical-search")]
use super::{TextArchive, TextFile, is_valid_archive_filename};
#[cfg(feature = "lexical-search")]
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
#[cfg(feature = "lexical-search")]
use tantivy::directory::{
    Directory, DirectoryLock, FileHandle, Lock, OwnedBytes, RamDirectory, WatchCallback,
    WatchHandle, WritePtr,
    error::{DeleteError, LockError, OpenReadError, OpenWriteError},
};

#[cfg(feature = "lexical-search")]
pub(super) const LEXICAL_PACK_MARKER_FILE: &str = ".s3search_lexical_ready.json";
#[cfg(feature = "lexical-search")]
const LEXICAL_PACK_MARKER_VERSION: u32 = 1;
#[cfg(feature = "lexical-search")]
pub const DEFAULT_LEXICAL_CACHE_MAX_BYTES: u64 = 512 * 1024 * 1024;
#[cfg(feature = "lexical-search")]
pub(super) const DEFAULT_LEXICAL_TENANT: &str = "_default";

pub(super) fn tenant_lexical_dir(root: &Path, tenant: &str) -> PathBuf {
    let hex = s3v_format::encode_hex_lower(&Sha256::digest(tenant.as_bytes()));
    root.join(&hex[..32])
}

static LEXICAL_CACHE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static LEXICAL_PURGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const MAX_PENDING_LEXICAL_PURGES: usize = 64;
const MAX_PENDING_RESCAN_ROOTS: usize = 32;
const MAX_LEXICAL_PURGE_ATTEMPTS: u32 = 5;

struct PendingLexicalPurge {
    path: PathBuf,
    attempts: u32,
}

enum PurgeWork {
    Dir(PendingLexicalPurge),
    RescanRoot(PathBuf),
}

struct LexicalPurgeQueue {
    pending: std::collections::VecDeque<PendingLexicalPurge>,
    rescan_roots: std::collections::VecDeque<PathBuf>,
    worker_alive: bool,
    in_flight: usize,
}

static LEXICAL_PURGE_QUEUE: std::sync::Mutex<LexicalPurgeQueue> =
    std::sync::Mutex::new(LexicalPurgeQueue {
        pending: std::collections::VecDeque::new(),
        rescan_roots: std::collections::VecDeque::new(),
        worker_alive: false,
        in_flight: 0,
    });
static LEXICAL_PURGE_WORK_CV: std::sync::Condvar = std::sync::Condvar::new();
static LEXICAL_PURGE_IDLE_CV: std::sync::Condvar = std::sync::Condvar::new();

struct ResetPurgeWorkerAlive {
    active: bool,
}

impl Drop for ResetPurgeWorkerAlive {
    fn drop(&mut self) {
        if self.active {
            let mut queue = LEXICAL_PURGE_QUEUE
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            queue.worker_alive = false;
            queue.in_flight = 0;
            LEXICAL_PURGE_IDLE_CV.notify_all();
        }
    }
}

fn is_purging_dir_name(name: &std::ffi::OsStr) -> bool {
    name.to_str().is_some_and(|s| s.starts_with(".purging-"))
}

fn finish_lexical_purge_step() {
    let mut queue = LEXICAL_PURGE_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    queue.in_flight = queue.in_flight.saturating_sub(1);
    if queue.pending.is_empty() && queue.rescan_roots.is_empty() && queue.in_flight == 0 {
        LEXICAL_PURGE_IDLE_CV.notify_all();
    }
}

fn enqueue_rescan_root_locked(queue: &mut LexicalPurgeQueue, root: PathBuf) {
    if queue.rescan_roots.iter().any(|existing| existing == &root) {
        return;
    }
    if queue.rescan_roots.len() >= MAX_PENDING_RESCAN_ROOTS {
        queue.rescan_roots.pop_front();
    }
    queue.rescan_roots.push_back(root);
}

fn sweep_purging_dirs_in_root(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        if is_purging_dir_name(&entry.file_name()) {
            let path = entry.path();
            if path.is_dir() && std::fs::remove_dir_all(&path).is_err() {
                let mut queue = LEXICAL_PURGE_QUEUE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                enqueue_pending_purge_locked(
                    &mut queue,
                    root,
                    PendingLexicalPurge { path, attempts: 1 },
                );
            }
        }
    }
}

fn enqueue_pending_purge_locked(
    queue: &mut LexicalPurgeQueue,
    root: &Path,
    item: PendingLexicalPurge,
) {
    if queue
        .pending
        .iter()
        .any(|existing| existing.path == item.path)
    {
        return;
    }
    if queue.pending.len() >= MAX_PENDING_LEXICAL_PURGES {
        enqueue_rescan_root_locked(queue, root.to_path_buf());
        return;
    }
    queue.pending.push_back(item);
}

fn lexical_purge_worker_loop() {
    let _guard = ResetPurgeWorkerAlive { active: true };
    loop {
        let work = {
            let mut queue = LEXICAL_PURGE_QUEUE
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(item) = queue.pending.pop_front() {
                    queue.in_flight = queue.in_flight.saturating_add(1);
                    break PurgeWork::Dir(item);
                }
                if let Some(root) = queue.rescan_roots.pop_front() {
                    queue.in_flight = queue.in_flight.saturating_add(1);
                    break PurgeWork::RescanRoot(root);
                }
                if queue.in_flight == 0 {
                    LEXICAL_PURGE_IDLE_CV.notify_all();
                }
                queue = LEXICAL_PURGE_WORK_CV
                    .wait(queue)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

        match work {
            PurgeWork::Dir(mut item) => {
                if let Err(err) = std::fs::remove_dir_all(&item.path)
                    && err.kind() != std::io::ErrorKind::NotFound
                {
                    item.attempts = item.attempts.saturating_add(1);
                    if item.attempts < MAX_LEXICAL_PURGE_ATTEMPTS {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                        let root = item
                            .path
                            .parent()
                            .map(Path::to_path_buf)
                            .unwrap_or_else(|| item.path.clone());
                        let mut queue = LEXICAL_PURGE_QUEUE
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        enqueue_pending_purge_locked(&mut queue, &root, item);
                    }
                }
                finish_lexical_purge_step();
            }
            PurgeWork::RescanRoot(root) => {
                sweep_purging_dirs_in_root(&root);
                finish_lexical_purge_step();
            }
        }
    }
}

fn ensure_lexical_purge_worker_locked(queue: &mut LexicalPurgeQueue) -> bool {
    if queue.worker_alive {
        return true;
    }
    match std::thread::Builder::new()
        .name("s3search-lexical-purge".into())
        .spawn(lexical_purge_worker_loop)
    {
        Ok(_) => {
            queue.worker_alive = true;
            true
        }
        Err(_) => false,
    }
}

#[cfg(feature = "lexical-search")]
fn schedule_purging_dir_cleanup(path: PathBuf) {
    let mut queue = LEXICAL_PURGE_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| path.clone());
    if !ensure_lexical_purge_worker_locked(&mut queue) {
        return;
    }
    enqueue_pending_purge_locked(&mut queue, &root, PendingLexicalPurge { path, attempts: 0 });
    LEXICAL_PURGE_WORK_CV.notify_one();
}

#[cfg(test)]
pub(crate) fn wait_for_lexical_cache_purges_blocking_for_test() {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut queue = LEXICAL_PURGE_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    while !(queue.pending.is_empty() && queue.rescan_roots.is_empty() && queue.in_flight == 0) {
        let now = std::time::Instant::now();
        let remaining = deadline.saturating_duration_since(now);
        assert!(
            !remaining.is_zero(),
            "timed out waiting for off-thread lexical purge worker"
        );
        let (next_queue, timeout) = LEXICAL_PURGE_IDLE_CV
            .wait_timeout(queue, remaining)
            .unwrap_or_else(|e| e.into_inner());
        queue = next_queue;
        assert!(
            !timeout.timed_out()
                || (queue.pending.is_empty()
                    && queue.rescan_roots.is_empty()
                    && queue.in_flight == 0),
            "timed out waiting for off-thread lexical purge worker"
        );
    }
}

#[cfg(test)]
pub(crate) async fn wait_for_lexical_cache_purges_for_test() {
    let _ = tokio::task::spawn_blocking(wait_for_lexical_cache_purges_blocking_for_test).await;
}

fn rename_tenant_dir_for_purge(root: &Path, tenant: &str) -> Option<PathBuf> {
    let tenant_dir = tenant_lexical_dir(root, tenant);
    let _guard = LEXICAL_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !tenant_dir.exists() {
        return None;
    }
    let pid = std::process::id();
    for _ in 0..8 {
        let seq = LEXICAL_PURGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let purging_dir = root.join(format!(".purging-{pid}-{seq}"));
        match std::fs::rename(&tenant_dir, &purging_dir) {
            Ok(()) => return Some(purging_dir),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
                ) =>
            {
                continue;
            }
            Err(_) => return Some(tenant_dir),
        }
    }
    Some(tenant_dir)
}

/// Remove all staged disk-backed lexical packs owned by `tenant`.
pub(crate) fn purge_tenant_lexical_cache(root: &Path, tenant: &str) {
    let Some(purging_dir) = rename_tenant_dir_for_purge(root, tenant) else {
        return;
    };
    let mut queue = LEXICAL_PURGE_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !ensure_lexical_purge_worker_locked(&mut queue) {
        drop(queue);
        let _ = std::fs::remove_dir_all(&purging_dir);
        return;
    }
    enqueue_pending_purge_locked(
        &mut queue,
        root,
        PendingLexicalPurge {
            path: purging_dir,
            attempts: 0,
        },
    );
    LEXICAL_PURGE_WORK_CV.notify_one();
}

#[cfg(feature = "lexical-search")]
#[derive(Clone)]
pub(super) enum TextDirectory {
    Ram(RamDirectory),
    Disk(DiskDirectory),
}

#[cfg(feature = "lexical-search")]
impl TextDirectory {
    pub(super) fn total_mem_bytes(&self) -> usize {
        match self {
            Self::Ram(ram) => ram.total_mem_usage(),
            Self::Disk(_) => 0,
        }
    }

    pub(super) fn atomic_read(
        &self,
        path: &Path,
    ) -> std::result::Result<Vec<u8>, tantivy::directory::error::OpenReadError> {
        match self {
            Self::Ram(ram) => ram.atomic_read(path),
            Self::Disk(disk) => disk.atomic_read(path),
        }
    }

    pub(super) fn exists(
        &self,
        path: &Path,
    ) -> std::result::Result<bool, tantivy::directory::error::OpenReadError> {
        match self {
            Self::Ram(ram) => ram.exists(path),
            Self::Disk(disk) => disk.exists(path),
        }
    }

    pub(super) fn is_disk_backed(&self) -> bool {
        matches!(self, Self::Disk(_))
    }
}

#[cfg(feature = "lexical-search")]
#[derive(Debug, Clone)]
pub(super) struct DiskDirectory {
    root: PathBuf,
}

#[cfg(feature = "lexical-search")]
impl DiskDirectory {
    pub(super) fn open(root: PathBuf) -> Self {
        Self { root }
    }

    fn resolve_relative_file(&self, path: &Path) -> std::result::Result<PathBuf, OpenReadError> {
        let mut components = path.components();
        let Some(std::path::Component::Normal(name)) = components.next() else {
            return Err(OpenReadError::FileDoesNotExist(path.to_path_buf()));
        };
        if components.next().is_some() {
            return Err(OpenReadError::FileDoesNotExist(path.to_path_buf()));
        }
        let Some(name_str) = name.to_str() else {
            return Err(OpenReadError::FileDoesNotExist(path.to_path_buf()));
        };
        if !is_valid_archive_filename(name_str) {
            return Err(OpenReadError::FileDoesNotExist(path.to_path_buf()));
        }
        Ok(self.root.join(name))
    }
}

#[cfg(feature = "lexical-search")]
#[derive(Debug)]
struct DiskFileHandle {
    file: std::fs::File,
    len: usize,
}

#[cfg(feature = "lexical-search")]
impl tantivy::HasLen for DiskFileHandle {
    fn len(&self) -> usize {
        self.len
    }
}

#[cfg(feature = "lexical-search")]
#[async_trait::async_trait]
impl FileHandle for DiskFileHandle {
    fn read_bytes(&self, range: std::ops::Range<usize>) -> std::io::Result<OwnedBytes> {
        if range.start > self.len || range.end > self.len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "read range exceeds file length",
            ));
        }
        let len = range.end.saturating_sub(range.start);
        if len == 0 {
            return Ok(OwnedBytes::empty());
        }
        let mut buf = vec![0u8; len];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(&mut buf, range.start as u64)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek};
            let mut file = self.file.try_clone()?;
            file.seek(std::io::SeekFrom::Start(range.start as u64))?;
            file.read_exact(&mut buf)?;
        }
        Ok(OwnedBytes::new(buf))
    }
}

#[cfg(feature = "lexical-search")]
impl Directory for DiskDirectory {
    fn get_file_handle(
        &self,
        path: &Path,
    ) -> std::result::Result<std::sync::Arc<dyn FileHandle>, OpenReadError> {
        let full = self.resolve_relative_file(path)?;
        let file = std::fs::File::open(&full).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                OpenReadError::FileDoesNotExist(path.to_path_buf())
            } else {
                OpenReadError::wrap_io_error(err, path.to_path_buf())
            }
        })?;
        let raw_len = file
            .metadata()
            .map_err(|err| OpenReadError::wrap_io_error(err, path.to_path_buf()))?
            .len();
        let len = usize::try_from(raw_len).map_err(|_| {
            OpenReadError::wrap_io_error(
                std::io::Error::new(std::io::ErrorKind::InvalidData, "file size overflow"),
                path.to_path_buf(),
            )
        })?;
        Ok(std::sync::Arc::new(DiskFileHandle { file, len }))
    }

    fn delete(&self, path: &Path) -> std::result::Result<(), DeleteError> {
        Err(DeleteError::IoError {
            io_error: std::sync::Arc::new(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "read-only lexical directory",
            )),
            filepath: path.to_path_buf(),
        })
    }

    fn exists(&self, path: &Path) -> std::result::Result<bool, OpenReadError> {
        match self.resolve_relative_file(path) {
            Ok(full) => match std::fs::symlink_metadata(&full) {
                Ok(meta) => Ok(meta.is_file()),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
                Err(err) => Err(OpenReadError::wrap_io_error(err, path.to_path_buf())),
            },
            Err(OpenReadError::FileDoesNotExist(_)) => Ok(false),
            Err(err) => Err(err),
        }
    }

    fn open_write(&self, path: &Path) -> std::result::Result<WritePtr, OpenWriteError> {
        Err(OpenWriteError::wrap_io_error(
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "read-only lexical directory",
            ),
            path.to_path_buf(),
        ))
    }

    fn atomic_read(&self, path: &Path) -> std::result::Result<Vec<u8>, OpenReadError> {
        let full = self.resolve_relative_file(path)?;
        std::fs::read(&full).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                OpenReadError::FileDoesNotExist(path.to_path_buf())
            } else {
                OpenReadError::wrap_io_error(err, path.to_path_buf())
            }
        })
    }

    fn atomic_write(&self, _path: &Path, _data: &[u8]) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "read-only lexical directory",
        ))
    }

    fn sync_directory(&self) -> std::io::Result<()> {
        Ok(())
    }

    fn watch(&self, _watch_callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        Ok(WatchHandle::empty())
    }

    fn acquire_lock(&self, _lock: &Lock) -> std::result::Result<DirectoryLock, LockError> {
        Ok(DirectoryLock::from(Box::new(())))
    }
}

#[cfg(feature = "lexical-search")]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct LexicalPackFileDigest {
    name: String,
    len: u64,
    sha256: String,
}

#[cfg(feature = "lexical-search")]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct LexicalPackMarker {
    version: u32,
    pack_sha256: String,
    files: Vec<LexicalPackFileDigest>,
}

#[cfg(feature = "lexical-search")]
fn sha256_hex(bytes: &[u8]) -> String {
    s3v_format::encode_hex_lower(&Sha256::digest(bytes))
}

#[cfg(feature = "lexical-search")]
fn archive_pack_digest(
    sorted_files: &[&TextFile],
    format_version: u32,
) -> (String, Vec<LexicalPackFileDigest>) {
    let mut hasher = Sha256::new();
    hasher.update(format_version.to_le_bytes());
    hasher.update((sorted_files.len() as u64).to_le_bytes());
    let mut digests = Vec::with_capacity(sorted_files.len());
    for file in sorted_files {
        let file_sha = sha256_hex(&file.bytes);
        hasher.update((file.name.len() as u64).to_le_bytes());
        hasher.update(file.name.as_bytes());
        hasher.update((file.bytes.len() as u64).to_le_bytes());
        hasher.update(file_sha.as_bytes());
        digests.push(LexicalPackFileDigest {
            name: file.name.clone(),
            len: file.bytes.len() as u64,
            sha256: file_sha,
        });
    }
    (s3v_format::encode_hex_lower(&hasher.finalize()), digests)
}

#[cfg(feature = "lexical-search")]
fn sha256_file_hex(path: &Path) -> std::io::Result<(u64, String)> {
    use std::io::Read;
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "lexical pack entry is not a regular file",
        ));
    }
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        total = total.saturating_add(read as u64);
        hasher.update(&buf[..read]);
    }
    Ok((total, s3v_format::encode_hex_lower(&hasher.finalize())))
}

#[cfg(feature = "lexical-search")]
fn verify_staged_pack_dir(
    pack_dir: &Path,
    expected_digests: &[LexicalPackFileDigest],
    pack_sha256: &str,
) -> bool {
    let Ok(marker_bytes) = std::fs::read(pack_dir.join(LEXICAL_PACK_MARKER_FILE)) else {
        return false;
    };
    let Ok(marker) = serde_json::from_slice::<LexicalPackMarker>(&marker_bytes) else {
        return false;
    };
    if marker.version != LEXICAL_PACK_MARKER_VERSION
        || marker.pack_sha256 != pack_sha256
        || marker.files != expected_digests
    {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(pack_dir) else {
        return false;
    };
    if entries.count() != expected_digests.len() + 1 {
        return false;
    }
    for expected in expected_digests {
        let Ok((len, disk_sha)) = sha256_file_hex(&pack_dir.join(&expected.name)) else {
            return false;
        };
        if len != expected.len || disk_sha != expected.sha256 {
            return false;
        }
    }
    true
}

#[cfg(feature = "lexical-search")]
fn sync_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::fs::File::open(path)?.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

#[cfg(feature = "lexical-search")]
pub(super) fn dir_total_bytes(dir: &Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        }
    }
    Ok(total)
}

#[cfg(feature = "lexical-search")]
fn dir_tree_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        } else if meta.is_dir() {
            total = total.saturating_add(dir_tree_bytes(&entry.path()));
        }
    }
    total
}

#[cfg(feature = "lexical-search")]
fn touch_marker_mtime(pack_dir: &Path) {
    if let Ok(file) = std::fs::OpenOptions::new()
        .write(true)
        .open(pack_dir.join(LEXICAL_PACK_MARKER_FILE))
    {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

#[cfg(feature = "lexical-search")]
fn evict_lexical_cache_to_budget_locked(
    _lock: &std::sync::MutexGuard<'_, ()>,
    root: &Path,
    keep_dir: &Path,
    needed_bytes: u64,
    max_total_bytes: u64,
) -> bool {
    if needed_bytes > max_total_bytes {
        return false;
    }
    let mut staged: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let mut total_bytes = 0u64;
    let Ok(tenants) = std::fs::read_dir(root) else {
        return true;
    };
    for tenant_entry in tenants.flatten() {
        let tenant_path = tenant_entry.path();
        if !tenant_path.is_dir() {
            continue;
        }
        if is_purging_dir_name(&tenant_entry.file_name()) {
            // Pending purges still occupy disk until deleted off-thread; charge their bytes
            // against the physical budget and ensure they are scheduled for cleanup.
            total_bytes = total_bytes.saturating_add(dir_tree_bytes(&tenant_path));
            schedule_purging_dir_cleanup(tenant_path);
            continue;
        }
        let Ok(packs) = std::fs::read_dir(&tenant_path) else {
            continue;
        };
        for pack_entry in packs.flatten() {
            let pack_path = pack_entry.path();
            if !pack_path.is_dir() {
                continue;
            }
            let is_staging = pack_entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with(".staging-"));
            let dir_mtime = pack_entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if is_staging {
                // Clean up abandoned staging dirs (>5m old).
                if dir_mtime
                    .elapsed()
                    .is_ok_and(|age| age > std::time::Duration::from_secs(300))
                {
                    let _ = std::fs::remove_dir_all(&pack_path);
                }
                continue;
            }
            if pack_path == keep_dir {
                continue;
            }
            let lru_mtime = pack_path
                .join(LEXICAL_PACK_MARKER_FILE)
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(dir_mtime);
            let bytes = dir_total_bytes(&pack_path).unwrap_or(0);
            total_bytes = total_bytes.saturating_add(bytes);
            staged.push((lru_mtime, bytes, pack_path));
        }
    }
    if total_bytes.saturating_add(needed_bytes) <= max_total_bytes {
        return true;
    }
    staged.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
    for (_, bytes, pack_path) in staged {
        if total_bytes.saturating_add(needed_bytes) <= max_total_bytes {
            break;
        }
        if std::fs::remove_dir_all(&pack_path).is_ok() {
            total_bytes = total_bytes.saturating_sub(bytes);
        }
    }
    total_bytes.saturating_add(needed_bytes) <= max_total_bytes
}

#[cfg(feature = "lexical-search")]
pub(super) fn ensure_staged_pack_dir_with_limit(
    cache_dir: &Path,
    tenant: &str,
    archive: &TextArchive,
    max_total_bytes: u64,
) -> Option<PathBuf> {
    let mut sorted_files: Vec<&TextFile> = archive.files.iter().collect();
    sorted_files.sort_by(|a, b| a.name.cmp(&b.name));
    let (pack_sha256, file_digests) = archive_pack_digest(&sorted_files, archive.format_version);
    let pack_bytes: u64 = sorted_files.iter().map(|f| f.bytes.len() as u64).sum();
    if pack_bytes > max_total_bytes {
        return None;
    }

    // Hold LEXICAL_CACHE_LOCK across budget enforcement, staging, and rename so concurrent
    // writers cannot independently admit packs past max_total_bytes or race with tenant purge.
    let guard = LEXICAL_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tenant_dir = tenant_lexical_dir(cache_dir, tenant);
    if std::fs::create_dir_all(&tenant_dir).is_err() {
        return None;
    }
    let pack_dir = tenant_dir.join(&pack_sha256);
    if pack_dir.exists() {
        if verify_staged_pack_dir(&pack_dir, &file_digests, &pack_sha256) {
            touch_marker_mtime(&pack_dir);
            let _ = evict_lexical_cache_to_budget_locked(
                &guard,
                cache_dir,
                &pack_dir,
                pack_bytes,
                max_total_bytes,
            );
            return Some(pack_dir);
        }
        let _ = std::fs::remove_dir_all(&pack_dir);
    }

    if !evict_lexical_cache_to_budget_locked(
        &guard,
        cache_dir,
        &pack_dir,
        pack_bytes,
        max_total_bytes,
    ) {
        return None;
    }

    for _attempt in 0..2 {
        let staging = tempfile::Builder::new()
            .prefix(".staging-")
            .tempdir_in(&tenant_dir)
            .ok()?;
        let write_ok = (|| -> std::io::Result<()> {
            use std::io::Write;
            for file in &sorted_files {
                let mut f = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(staging.path().join(&file.name))?;
                f.write_all(&file.bytes)?;
                f.sync_all()?;
            }
            let marker = LexicalPackMarker {
                version: LEXICAL_PACK_MARKER_VERSION,
                pack_sha256: pack_sha256.clone(),
                files: file_digests.clone(),
            };
            let marker_bytes = serde_json::to_vec(&marker).map_err(std::io::Error::other)?;
            let mut marker_file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(staging.path().join(LEXICAL_PACK_MARKER_FILE))?;
            marker_file.write_all(&marker_bytes)?;
            marker_file.sync_all()?;
            sync_dir(staging.path())
        })();
        if write_ok.is_err() {
            return None;
        }
        let staging_path = staging.keep();
        match std::fs::rename(&staging_path, &pack_dir) {
            Ok(()) => {
                let _ = sync_dir(&tenant_dir);
                if verify_staged_pack_dir(&pack_dir, &file_digests, &pack_sha256) {
                    return Some(pack_dir);
                }
                let _ = std::fs::remove_dir_all(&pack_dir);
            }
            Err(_) => {
                let _ = std::fs::remove_dir_all(&staging_path);
                if pack_dir.exists() {
                    if verify_staged_pack_dir(&pack_dir, &file_digests, &pack_sha256) {
                        touch_marker_mtime(&pack_dir);
                        return Some(pack_dir);
                    }
                    let _ = std::fs::remove_dir_all(&pack_dir);
                } else {
                    return None;
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn purge_tenant_lexical_cache_renames_and_cleans_up_outside_tokio() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tenant_dir = tenant_lexical_dir(tmp.path(), "tenant-sync-purge");
        std::fs::create_dir_all(tenant_dir.join("pack-1")).unwrap();
        std::fs::write(tenant_dir.join("pack-1/data.bin"), b"payload").unwrap();

        purge_tenant_lexical_cache(tmp.path(), "tenant-sync-purge");

        assert!(!tenant_dir.exists());
        wait_for_lexical_cache_purges_blocking_for_test();
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn purge_tenant_lexical_cache_offloads_and_drains_under_tokio() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tenant_dir = tenant_lexical_dir(tmp.path(), "tenant-async-purge");
        std::fs::create_dir_all(tenant_dir.join("pack-1")).unwrap();
        std::fs::write(tenant_dir.join("pack-1/data.bin"), b"payload").unwrap();

        purge_tenant_lexical_cache(tmp.path(), "tenant-async-purge");

        assert!(!tenant_dir.exists());
        wait_for_lexical_cache_purges_for_test().await;
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
    }

    #[cfg(feature = "lexical-search")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn purge_ignores_purging_dirs_in_budget_and_handles_concurrent_rename_recreate() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();

        // A `.purging-*` sibling dir still consumes physical disk until deleted, so it must
        // count toward physical budget AND be scheduled for cleanup on eviction scans.
        let stale_purging = root.join(".purging-stale-999");
        std::fs::create_dir_all(stale_purging.join("fake-pack")).unwrap();
        std::fs::write(stale_purging.join("fake-pack/blob.bin"), vec![1u8; 4096]).unwrap();

        let make_file = |name: &str, size: usize| TextFile {
            name: name.into(),
            bytes: vec![b'a'; size],
        };
        let archive = TextArchive {
            format_version: 1,
            files: vec![make_file("seg.idx", 512)],
        };
        let keep_dir = root.join("unused-keep");
        {
            let guard = LEXICAL_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                !evict_lexical_cache_to_budget_locked(&guard, root, &keep_dir, 512, 1024),
                "`.purging-*` dirs still occupying disk must count against physical byte cap"
            );
        }
        wait_for_lexical_cache_purges_for_test().await;
        assert!(
            !stale_purging.exists(),
            "abandoned `.purging-*` dir scheduled during budget check must be cleaned up"
        );

        let staged = ensure_staged_pack_dir_with_limit(root, "tenant-race", &archive, 1024)
            .expect("staging should succeed once `.purging-*` dir finishes draining");
        assert!(staged.exists());

        // Exercise > MAX_PENDING_LEXICAL_PURGES queue overflow + rescan sweep alongside recreate.
        for i in 0..(MAX_PENDING_LEXICAL_PURGES + 8) {
            let dir = tenant_lexical_dir(root, &format!("overflow-tenant-{i}"));
            std::fs::create_dir_all(dir.join("pack")).unwrap();
            std::fs::write(dir.join("pack/data.bin"), b"overflow").unwrap();
            purge_tenant_lexical_cache(root, &format!("overflow-tenant-{i}"));
        }
        wait_for_lexical_cache_purges_for_test().await;
        let leftover_overflow = std::fs::read_dir(root).unwrap().flatten().any(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with(".purging-"))
        });
        assert!(!leftover_overflow);

        // Exercise concurrent purge + immediate recreate across multiple iterations.
        for round in 0..8 {
            let tenant = format!("tenant-concurrent-{}", round % 2);
            let a = archive.clone();
            let root_purge = root.to_path_buf();
            let root_stage = root.to_path_buf();
            let tenant_purge = tenant.clone();
            let tenant_stage = tenant.clone();
            let ((), staged_res) = tokio::join!(
                async move { purge_tenant_lexical_cache(&root_purge, &tenant_purge) },
                async move { ensure_staged_pack_dir_with_limit(&root_stage, &tenant_stage, &a, 4096) },
            );
            assert!(
                staged_res.is_some(),
                "concurrent purge + recreate round {round} must succeed"
            );
        }

        purge_tenant_lexical_cache(root, "tenant-concurrent-0");
        purge_tenant_lexical_cache(root, "tenant-concurrent-1");
        assert!(!tenant_lexical_dir(root, "tenant-concurrent-0").exists());
        assert!(!tenant_lexical_dir(root, "tenant-concurrent-1").exists());
        wait_for_lexical_cache_purges_for_test().await;
        let has_active_purging = std::fs::read_dir(root)
            .unwrap()
            .flatten()
            .any(|entry| is_purging_dir_name(&entry.file_name()));
        assert!(!has_active_purging);
    }
}
