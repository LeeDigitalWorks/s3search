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
#[cfg(test)]
std::thread_local! {
    static THREAD_HOLDS_LEXICAL_LOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct LexicalCacheLockGuard {
    guard: Option<std::sync::MutexGuard<'static, ()>>,
}

impl std::ops::Deref for LexicalCacheLockGuard {
    type Target = std::sync::MutexGuard<'static, ()>;

    fn deref(&self) -> &Self::Target {
        self.guard.as_ref().expect("lexical cache lock held")
    }
}

impl Drop for LexicalCacheLockGuard {
    fn drop(&mut self) {
        let _ = self.guard.take();
        #[cfg(test)]
        THREAD_HOLDS_LEXICAL_LOCK.with(|held| held.set(false));
    }
}

fn lock_lexical_cache() -> LexicalCacheLockGuard {
    #[cfg(test)]
    assert!(
        !THREAD_HOLDS_LEXICAL_LOCK.with(|held| held.get()),
        "LEXICAL_CACHE_LOCK re-entered on thread already holding it"
    );
    let guard = LEXICAL_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(test)]
    THREAD_HOLDS_LEXICAL_LOCK.with(|held| held.set(true));
    LexicalCacheLockGuard { guard: Some(guard) }
}

static LEXICAL_PURGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const MAX_PENDING_LEXICAL_PURGES: usize = 64;
const MAX_PENDING_RESCAN_ROOTS: usize = 32;
const MAX_LEXICAL_PURGE_ATTEMPTS: u32 = 5;
const MAX_LEXICAL_RESCAN_PASSES: u32 = MAX_LEXICAL_PURGE_ATTEMPTS;

struct PendingLexicalPurge {
    path: PathBuf,
    attempts: u32,
}

struct PendingRescanRoot {
    root: PathBuf,
    pass: u32,
}

enum PurgeWork {
    Dir(PendingLexicalPurge),
    RescanRoot(PendingRescanRoot),
    Fence(u64),
}

struct LexicalPurgeQueue {
    pending: std::collections::VecDeque<PendingLexicalPurge>,
    rescan_roots: std::collections::VecDeque<PendingRescanRoot>,
    fence_requested: u64,
    fence_completed: u64,
    worker_alive: bool,
    in_flight: usize,
}

static LEXICAL_PURGE_QUEUE: std::sync::Mutex<LexicalPurgeQueue> =
    std::sync::Mutex::new(LexicalPurgeQueue {
        pending: std::collections::VecDeque::new(),
        rescan_roots: std::collections::VecDeque::new(),
        fence_requested: 0,
        fence_completed: 0,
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
            queue.fence_completed = queue.fence_requested;
            LEXICAL_PURGE_IDLE_CV.notify_all();
        }
    }
}

fn is_purging_dir_name(name: &std::ffi::OsStr) -> bool {
    name.to_str().is_some_and(|s| s.starts_with(".purging-"))
}

#[cfg(feature = "lexical-search")]
fn is_staging_dir_name(name: &std::ffi::OsStr) -> bool {
    name.to_str().is_some_and(|s| s.starts_with(".staging-"))
}

#[cfg(feature = "lexical-search")]
fn is_evicting_dir_name(name: &std::ffi::OsStr) -> bool {
    name.to_str().is_some_and(|s| s.starts_with(".evicting-"))
}

#[cfg(feature = "lexical-search")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DirIdentity(#[cfg(unix)] (u64, u64), #[cfg(not(unix))] ());

#[cfg(feature = "lexical-search")]
fn dir_identity(path: &Path) -> Option<DirIdentity> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::metadata(path).ok()?;
        Some(DirIdentity((meta.dev(), meta.ino())))
    }
    #[cfg(not(unix))]
    {
        std::fs::metadata(path).ok().map(|_| DirIdentity(()))
    }
}

#[cfg(all(feature = "lexical-search", unix))]
#[derive(Debug)]
pub(super) struct PinnedPackDir {
    _handle: std::fs::File,
    identity: DirIdentity,
}

#[cfg(all(feature = "lexical-search", unix))]
impl PartialEq for PinnedPackDir {
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
    }
}

#[cfg(all(feature = "lexical-search", unix))]
impl Eq for PinnedPackDir {}

#[cfg(all(feature = "lexical-search", unix))]
fn pin_pack_dir(path: &Path) -> Option<PinnedPackDir> {
    use std::os::unix::fs::MetadataExt;
    let handle = std::fs::File::open(path).ok()?;
    let meta = handle.metadata().ok()?;
    Some(PinnedPackDir {
        _handle: handle,
        identity: DirIdentity((meta.dev(), meta.ino())),
    })
}

#[cfg(feature = "lexical-search")]
fn detach_dir_for_cleanup(root: &Path, dir: &Path, detached: &mut DetachedDirs) -> bool {
    let pid = std::process::id();
    for _ in 0..8 {
        let seq = LEXICAL_PURGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let evicting_dir = root.join(format!(".evicting-{pid}-{seq}"));
        match std::fs::rename(dir, &evicting_dir) {
            Ok(()) => {
                detached.push(root, evicting_dir);
                return true;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return true,
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
                ) =>
            {
                continue;
            }
            Err(_) => return false,
        }
    }
    false
}

#[cfg(feature = "lexical-search")]
fn normalize_lexical_cache_root(root: &Path) -> std::io::Result<PathBuf> {
    let abs = if root.is_absolute() {
        root.to_path_buf()
    } else {
        std::path::absolute(root)?
    };
    let mut cur = abs.as_path();
    let mut missing_tail = Vec::new();
    loop {
        match std::fs::canonicalize(cur) {
            Ok(mut canonical) => {
                for component in missing_tail.into_iter().rev() {
                    canonical.push(component);
                }
                return Ok(canonical);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let Some(name) = cur.file_name() else {
                    return Ok(abs);
                };
                missing_tail.push(name.to_os_string());
                let Some(parent) = cur.parent() else {
                    return Ok(abs);
                };
                cur = parent;
            }
            Err(err) => return Err(err),
        }
    }
}

#[cfg(feature = "lexical-search")]
fn lexical_cache_root_key(root: &Path) -> PathBuf {
    normalize_lexical_cache_root(root).unwrap_or_else(|_| root.to_path_buf())
}

#[cfg(feature = "lexical-search")]
type ActiveEvictingCleanupMap = std::collections::HashMap<PathBuf, usize>;

#[cfg(feature = "lexical-search")]
static ACTIVE_EVICTING_CLEANUPS: std::sync::LazyLock<(
    std::sync::Mutex<ActiveEvictingCleanupMap>,
    std::sync::Condvar,
)> = std::sync::LazyLock::new(|| {
    (
        std::sync::Mutex::new(std::collections::HashMap::new()),
        std::sync::Condvar::new(),
    )
});

#[cfg(feature = "lexical-search")]
struct ActiveEvictingCleanupGuard {
    root_key: PathBuf,
}

#[cfg(feature = "lexical-search")]
impl ActiveEvictingCleanupGuard {
    fn enter(root: &Path) -> Self {
        let root_key = lexical_cache_root_key(root);
        let (lock, _) = &*ACTIVE_EVICTING_CLEANUPS;
        let mut counts = lock.lock().unwrap_or_else(|e| e.into_inner());
        *counts.entry(root_key.clone()).or_insert(0) += 1;
        Self { root_key }
    }
}

#[cfg(feature = "lexical-search")]
impl Drop for ActiveEvictingCleanupGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*ACTIVE_EVICTING_CLEANUPS;
        let mut counts = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = counts.get_mut(&self.root_key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                counts.remove(&self.root_key);
            }
        }
        cv.notify_all();
    }
}

#[cfg(feature = "lexical-search")]
fn active_evicting_cleanup_count(root: &Path) -> usize {
    let key = lexical_cache_root_key(root);
    let (lock, _) = &*ACTIVE_EVICTING_CLEANUPS;
    lock.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .copied()
        .unwrap_or(0)
}

#[cfg(feature = "lexical-search")]
struct DetachedDirs {
    dirs: Vec<PathBuf>,
    guard: Option<ActiveEvictingCleanupGuard>,
}

#[cfg(feature = "lexical-search")]
impl DetachedDirs {
    fn new() -> Self {
        Self {
            dirs: Vec::new(),
            guard: None,
        }
    }

    fn is_empty(&self) -> bool {
        self.dirs.is_empty()
    }

    fn push(&mut self, root: &Path, evicting_dir: PathBuf) {
        // Register active cleanup ownership while LEXICAL_CACHE_LOCK is still held so no
        // racing worker observes the detached dir before the guard becomes visible.
        if self.guard.is_none() {
            self.guard = Some(ActiveEvictingCleanupGuard::enter(root));
        }
        self.dirs.push(evicting_dir);
    }

    fn cleanup(self) {
        let Self { dirs, guard } = self;
        for dir in dirs {
            if let Err(err) = std::fs::remove_dir_all(&dir)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                schedule_purging_dir_cleanup(dir);
            }
        }
        drop(guard);
    }
}

#[cfg(feature = "lexical-search")]
fn wait_briefly_for_active_evicting_cleanups(root: &Path, observed: usize) {
    let root_key = lexical_cache_root_key(root);
    let (lock, cv) = &*ACTIVE_EVICTING_CLEANUPS;
    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    let current = guard.get(&root_key).copied().unwrap_or(0);
    if current > 0 && current == observed {
        let _ = cv.wait_timeout(guard, std::time::Duration::from_millis(100));
    }
}

#[cfg(feature = "lexical-search")]
#[derive(Default)]
struct RootStagingReservations {
    total_reserved_bytes: u64,
    active_dir_names: std::collections::HashSet<std::ffi::OsString>,
    generation: u64,
}

#[cfg(feature = "lexical-search")]
type StagingReservationMap = std::collections::HashMap<PathBuf, RootStagingReservations>;

#[cfg(feature = "lexical-search")]
static STAGING_RESERVATIONS: std::sync::LazyLock<(
    std::sync::Mutex<StagingReservationMap>,
    std::sync::Condvar,
)> = std::sync::LazyLock::new(|| {
    (
        std::sync::Mutex::new(std::collections::HashMap::new()),
        std::sync::Condvar::new(),
    )
});

#[cfg(feature = "lexical-search")]
struct StagingReservationGuard {
    root_key: PathBuf,
    staging_dir_name: std::ffi::OsString,
    reserved_bytes: u64,
}

#[cfg(feature = "lexical-search")]
impl Drop for StagingReservationGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*STAGING_RESERVATIONS;
        let mut map = lock.lock().unwrap_or_else(|e| e.into_inner());
        let remove_root = if let Some(entry) = map.get_mut(&self.root_key) {
            entry.total_reserved_bytes = entry
                .total_reserved_bytes
                .saturating_sub(self.reserved_bytes);
            entry.active_dir_names.remove(&self.staging_dir_name);
            entry.generation = entry.generation.wrapping_add(1);
            entry.total_reserved_bytes == 0 && entry.active_dir_names.is_empty()
        } else {
            false
        };
        if remove_root {
            map.remove(&self.root_key);
        }
        cv.notify_all();
    }
}

#[cfg(feature = "lexical-search")]
struct ReservedStagingDir {
    // Drop `dir` before `reservation` so `.staging-*` is removed from disk before its
    // reservation and ownership entry are released.
    dir: tempfile::TempDir,
    reservation: StagingReservationGuard,
}

#[cfg(feature = "lexical-search")]
impl ReservedStagingDir {
    fn into_parts(self) -> (tempfile::TempDir, StagingReservationGuard) {
        (self.dir, self.reservation)
    }
}

#[cfg(feature = "lexical-search")]
fn reserve_staging_locked(
    _lock: &std::sync::MutexGuard<'_, ()>,
    root_key: &Path,
    reserved_bytes: u64,
    staging_dir_name: std::ffi::OsString,
) -> StagingReservationGuard {
    let root_buf = root_key.to_path_buf();
    let (lock, _) = &*STAGING_RESERVATIONS;
    let mut map = lock.lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(root_buf.clone()).or_default();
    entry.total_reserved_bytes = entry.total_reserved_bytes.saturating_add(reserved_bytes);
    entry.active_dir_names.insert(staging_dir_name.clone());
    StagingReservationGuard {
        root_key: root_buf,
        staging_dir_name,
        reserved_bytes,
    }
}

#[cfg(feature = "lexical-search")]
fn staging_reservation_snapshot(
    root_key: &Path,
) -> (u64, std::collections::HashSet<std::ffi::OsString>, u64) {
    let key = lexical_cache_root_key(root_key);
    let (lock, _) = &*STAGING_RESERVATIONS;
    let map = lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = map.get(&key) {
        (
            entry.total_reserved_bytes,
            entry.active_dir_names.clone(),
            entry.generation,
        )
    } else {
        (0, std::collections::HashSet::new(), 0)
    }
}

#[cfg(feature = "lexical-search")]
fn wait_briefly_for_staging_reservations(
    root_key: &Path,
    observed_gen: u64,
    timeout: std::time::Duration,
) {
    if timeout.is_zero() {
        return;
    }
    let key = lexical_cache_root_key(root_key);
    let (lock, cv) = &*STAGING_RESERVATIONS;
    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    let should_wait = guard
        .get(&key)
        .is_some_and(|entry| entry.total_reserved_bytes > 0 && entry.generation == observed_gen);
    if should_wait {
        let _ = cv.wait_timeout(guard, timeout);
    }
}

#[cfg(all(test, feature = "lexical-search"))]
static ACTIVE_STAGING_WORKERS: std::sync::LazyLock<(std::sync::Mutex<usize>, std::sync::Condvar)> =
    std::sync::LazyLock::new(|| (std::sync::Mutex::new(0), std::sync::Condvar::new()));

#[cfg(all(test, feature = "lexical-search"))]
struct ActiveStagingWorkerGuard;

#[cfg(all(test, feature = "lexical-search"))]
impl ActiveStagingWorkerGuard {
    fn enter() -> Self {
        let (lock, _) = &*ACTIVE_STAGING_WORKERS;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
        Self
    }
}

#[cfg(all(test, feature = "lexical-search"))]
impl Drop for ActiveStagingWorkerGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*ACTIVE_STAGING_WORKERS;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            cv.notify_all();
        }
    }
}

#[cfg(all(test, feature = "lexical-search"))]
pub(crate) async fn wait_for_staging_workers_idle_for_test() {
    tokio::task::spawn_blocking(|| {
        let (lock, cv) = &*ACTIVE_STAGING_WORKERS;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *count > 0 {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for lexical staging worker cleanup"
            );
            let (next_count, timeout) = cv
                .wait_timeout(count, remaining)
                .unwrap_or_else(|e| e.into_inner());
            count = next_count;
            assert!(
                !timeout.timed_out() || *count == 0,
                "timed out waiting for lexical staging worker cleanup"
            );
        }
    })
    .await
    .expect("staging worker idle wait panicked");
}

fn is_purge_queue_idle_locked(queue: &LexicalPurgeQueue) -> bool {
    queue.pending.is_empty()
        && queue.rescan_roots.is_empty()
        && queue.fence_completed >= queue.fence_requested
        && queue.in_flight == 0
}

fn finish_lexical_purge_step() {
    let mut queue = LEXICAL_PURGE_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    queue.in_flight = queue.in_flight.saturating_sub(1);
    if is_purge_queue_idle_locked(&queue) {
        LEXICAL_PURGE_IDLE_CV.notify_all();
    }
}

fn enqueue_rescan_root_locked(queue: &mut LexicalPurgeQueue, root: PathBuf, pass: u32) {
    if pass >= MAX_LEXICAL_RESCAN_PASSES {
        return;
    }
    if let Some(existing) = queue
        .rescan_roots
        .iter_mut()
        .find(|existing| existing.root == root)
    {
        existing.pass = existing.pass.max(pass);
        return;
    }
    if queue.rescan_roots.len() >= MAX_PENDING_RESCAN_ROOTS {
        queue.rescan_roots.pop_front();
    }
    queue
        .rescan_roots
        .push_back(PendingRescanRoot { root, pass });
}

fn sweep_purging_dirs_in_root_with_remover(
    pending: &PendingRescanRoot,
    enqueue_failed: &mut impl FnMut(PendingLexicalPurge, u32),
    remove_dir: &mut impl FnMut(&Path) -> std::io::Result<()>,
) {
    let next_pass = pending.pass.saturating_add(1);
    if next_pass >= MAX_LEXICAL_RESCAN_PASSES {
        return;
    }
    let Ok(entries) = std::fs::read_dir(&pending.root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let should_sweep = is_purging_dir_name(&name) || {
            #[cfg(feature = "lexical-search")]
            {
                is_evicting_dir_name(&name)
                    && (active_evicting_cleanup_count(&pending.root) == 0
                        || entry
                            .metadata()
                            .and_then(|m| m.modified())
                            .ok()
                            .and_then(|mtime| mtime.elapsed().ok())
                            .is_some_and(|age| age > std::time::Duration::from_secs(300)))
            }
            #[cfg(not(feature = "lexical-search"))]
            {
                false
            }
        };
        if should_sweep {
            let path = entry.path();
            if path.is_dir()
                && let Err(err) = remove_dir(&path)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                enqueue_failed(
                    PendingLexicalPurge {
                        path,
                        attempts: next_pass,
                    },
                    next_pass,
                );
            }
        }
    }
}

fn enqueue_pending_purge_locked(
    queue: &mut LexicalPurgeQueue,
    root: &Path,
    item: PendingLexicalPurge,
    overflow_rescan_pass: u32,
) {
    if item.attempts >= MAX_LEXICAL_PURGE_ATTEMPTS {
        return;
    }
    if queue
        .pending
        .iter()
        .any(|existing| existing.path == item.path)
    {
        return;
    }
    if queue.pending.len() >= MAX_PENDING_LEXICAL_PURGES {
        enqueue_rescan_root_locked(queue, root.to_path_buf(), overflow_rescan_pass);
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
                if queue.fence_completed < queue.fence_requested {
                    let target = queue.fence_requested;
                    queue.in_flight = queue.in_flight.saturating_add(1);
                    break PurgeWork::Fence(target);
                }
                if let Some(item) = queue.pending.pop_front() {
                    queue.in_flight = queue.in_flight.saturating_add(1);
                    break PurgeWork::Dir(item);
                }
                if let Some(rescan) = queue.rescan_roots.pop_front() {
                    queue.in_flight = queue.in_flight.saturating_add(1);
                    break PurgeWork::RescanRoot(rescan);
                }
                if is_purge_queue_idle_locked(&queue) {
                    LEXICAL_PURGE_IDLE_CV.notify_all();
                }
                queue = LEXICAL_PURGE_WORK_CV
                    .wait(queue)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

        match work {
            PurgeWork::Fence(target) => {
                // Acquire LEXICAL_CACHE_LOCK outside LEXICAL_PURGE_QUEUE so lock order stays
                // LEXICAL_CACHE_LOCK -> LEXICAL_PURGE_QUEUE everywhere.
                synchronize_lexical_cache_fence();
                let mut queue = LEXICAL_PURGE_QUEUE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                queue.fence_completed = queue.fence_completed.max(target);
                queue.in_flight = queue.in_flight.saturating_sub(1);
                if is_purge_queue_idle_locked(&queue) {
                    LEXICAL_PURGE_IDLE_CV.notify_all();
                }
            }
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
                        let overflow_pass = item.attempts;
                        enqueue_pending_purge_locked(&mut queue, &root, item, overflow_pass);
                    }
                }
                finish_lexical_purge_step();
            }
            PurgeWork::RescanRoot(pending) => {
                sweep_purging_dirs_in_root_with_remover(
                    &pending,
                    &mut |item, overflow_pass| {
                        let mut queue = LEXICAL_PURGE_QUEUE
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        enqueue_pending_purge_locked(
                            &mut queue,
                            &pending.root,
                            item,
                            overflow_pass,
                        );
                    },
                    &mut |path| std::fs::remove_dir_all(path),
                );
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
    enqueue_pending_purge_locked(
        &mut queue,
        &root,
        PendingLexicalPurge { path, attempts: 0 },
        0,
    );
    LEXICAL_PURGE_WORK_CV.notify_one();
}

#[cfg(test)]
pub(crate) fn wait_for_lexical_cache_purges_blocking_for_test() {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut queue = LEXICAL_PURGE_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    while !is_purge_queue_idle_locked(&queue) {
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
            !timeout.timed_out() || is_purge_queue_idle_locked(&queue),
            "timed out waiting for off-thread lexical purge worker"
        );
    }
}

#[cfg(test)]
pub(crate) async fn wait_for_lexical_cache_purges_for_test() {
    tokio::task::spawn_blocking(wait_for_lexical_cache_purges_blocking_for_test)
        .await
        .expect("lexical purge idle wait panicked");
}

fn rename_tenant_dir_for_purge(root: &Path, tenant: &str) -> Option<PathBuf> {
    let tenant_dir = tenant_lexical_dir(root, tenant);
    let _guard = lock_lexical_cache();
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

#[cfg(test)]
static LEXICAL_FENCE_ATTEMPTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Serialize physical-index retirement against in-flight lexical disk staging
/// commits so no pack can be renamed into the cache after the barrier completes.
fn synchronize_lexical_cache_fence() {
    #[cfg(test)]
    LEXICAL_FENCE_ATTEMPTS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let _guard = lock_lexical_cache();
}

fn schedule_lexical_cache_fence_on_queue(
    queue: &mut LexicalPurgeQueue,
    ensure_worker: impl FnOnce(&mut LexicalPurgeQueue) -> bool,
) -> bool {
    queue.fence_requested = queue.fence_requested.saturating_add(1);
    ensure_worker(queue)
}

/// Schedule a coalesced off-thread `LEXICAL_CACHE_LOCK` barrier for physical-index
/// retirement so async request handlers never block on unrelated lexical disk I/O.
pub(crate) fn schedule_lexical_cache_fence() {
    let mut queue = LEXICAL_PURGE_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if schedule_lexical_cache_fence_on_queue(&mut queue, ensure_lexical_purge_worker_locked) {
        LEXICAL_PURGE_WORK_CV.notify_one();
    }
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
        0,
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
    verify_staged_pack_dir_with_hook(pack_dir, expected_digests, pack_sha256, || {})
}

#[cfg(feature = "lexical-search")]
fn verify_staged_pack_dir_with_hook(
    pack_dir: &Path,
    expected_digests: &[LexicalPackFileDigest],
    pack_sha256: &str,
    before_hash: impl FnOnce(),
) -> bool {
    #[cfg(test)]
    assert!(
        !THREAD_HOLDS_LEXICAL_LOCK.with(|held| held.get()),
        "verify_staged_pack_dir must not run while holding LEXICAL_CACHE_LOCK"
    );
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
    before_hash();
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
pub(super) fn dir_tree_bytes(dir: &Path) -> std::io::Result<u64> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(err),
    };
    let mut total = 0u64;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        let meta = match entry.metadata() {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        } else if meta.is_dir() {
            total = total.saturating_add(dir_tree_bytes(&entry.path())?);
        }
    }
    Ok(total)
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BudgetCheckOutcome {
    Fits,
    OverBudget,
    AccountingError,
}

#[cfg(feature = "lexical-search")]
struct BudgetScanParams<'a> {
    root: &'a Path,
    keep_dir: &'a Path,
    needed_bytes: u64,
    self_reserved_bytes: u64,
    max_total_bytes: u64,
}

#[cfg(feature = "lexical-search")]
fn account_unowned_staging_dir(
    root: &Path,
    staging_path: &Path,
    dir_mtime: std::time::SystemTime,
    is_active_owned: bool,
    total_bytes: &mut u64,
    detached: &mut DetachedDirs,
) -> Result<(), BudgetCheckOutcome> {
    if is_active_owned {
        return Ok(());
    }
    let bytes = match dir_tree_bytes(staging_path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err(BudgetCheckOutcome::AccountingError),
    };
    *total_bytes = total_bytes.saturating_add(bytes);
    if dir_mtime
        .elapsed()
        .is_ok_and(|age| age > std::time::Duration::from_secs(300))
    {
        let _ = detach_dir_for_cleanup(root, staging_path, detached);
    }
    Ok(())
}

#[cfg(all(test, feature = "lexical-search"))]
fn evict_lexical_cache_to_budget_locked(
    lock: &std::sync::MutexGuard<'_, ()>,
    root: &Path,
    keep_dir: &Path,
    needed_bytes: u64,
    max_total_bytes: u64,
    detached: &mut DetachedDirs,
) -> BudgetCheckOutcome {
    evict_lexical_cache_with_reservation_locked(
        lock,
        BudgetScanParams {
            root,
            keep_dir,
            needed_bytes,
            self_reserved_bytes: 0,
            max_total_bytes,
        },
        detached,
    )
}

#[cfg(feature = "lexical-search")]
fn evict_lexical_cache_with_reservation_locked(
    lock: &std::sync::MutexGuard<'_, ()>,
    params: BudgetScanParams<'_>,
    detached: &mut DetachedDirs,
) -> BudgetCheckOutcome {
    evict_lexical_cache_to_budget_locked_with_meta(lock, params, detached, &|path| {
        std::fs::symlink_metadata(path)
    })
}

/// Scans `params.root` under `LEXICAL_CACHE_LOCK` and detaches oldest LRU packs if needed to fit
/// `params.needed_bytes` within `params.max_total_bytes`.
///
/// The budget bounds visible cache-directory entries under `params.root` (resident packs, active
/// pre-write staging reservations, unowned `.staging-*`, and detached `.evicting-*` / `.purging-*`
/// directories awaiting deletion). On Unix, already-opened `TextIndex` readers retain valid file
/// descriptors across LRU eviction (separately bounded by `TextIndexCache`) until dropped.
#[cfg(feature = "lexical-search")]
fn evict_lexical_cache_to_budget_locked_with_meta(
    _lock: &std::sync::MutexGuard<'_, ()>,
    params: BudgetScanParams<'_>,
    detached: &mut DetachedDirs,
    read_meta: &dyn Fn(&Path) -> std::io::Result<std::fs::Metadata>,
) -> BudgetCheckOutcome {
    if params.needed_bytes > params.max_total_bytes {
        return BudgetCheckOutcome::OverBudget;
    }
    let Ok(root_key) = normalize_lexical_cache_root(params.root) else {
        return BudgetCheckOutcome::AccountingError;
    };
    let (reserved_total, active_staging_dir_names, _) = staging_reservation_snapshot(&root_key);
    let other_reserved_bytes = reserved_total.saturating_sub(params.self_reserved_bytes);
    let mut staged: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let mut total_bytes = other_reserved_bytes;
    let tenants = match std::fs::read_dir(params.root) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return if total_bytes.saturating_add(params.needed_bytes) <= params.max_total_bytes {
                BudgetCheckOutcome::Fits
            } else {
                BudgetCheckOutcome::OverBudget
            };
        }
        Err(_) => return BudgetCheckOutcome::AccountingError,
    };
    for tenant_entry in tenants {
        let tenant_entry = match tenant_entry {
            Ok(entry) => entry,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return BudgetCheckOutcome::AccountingError,
        };
        let tenant_path = tenant_entry.path();
        let tenant_meta = match read_meta(&tenant_path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return BudgetCheckOutcome::AccountingError,
        };
        if !tenant_meta.is_dir() {
            continue;
        }
        let tenant_name = tenant_entry.file_name();
        if is_purging_dir_name(&tenant_name) {
            // Pending purges still occupy cache-directory space until deleted off-thread; charge
            // their bytes against the cache-directory budget and ensure they are scheduled for cleanup.
            let bytes = match dir_tree_bytes(&tenant_path) {
                Ok(bytes) => bytes,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return BudgetCheckOutcome::AccountingError,
            };
            total_bytes = total_bytes.saturating_add(bytes);
            schedule_purging_dir_cleanup(tenant_path);
            continue;
        }
        if is_evicting_dir_name(&tenant_name) {
            // Detached `.evicting-*` dirs still count in cache-directory scans until cleanup finishes;
            // charge their bytes toward the cache-directory budget and hand stale/orphaned ones to the purge worker.
            let bytes = match dir_tree_bytes(&tenant_path) {
                Ok(bytes) => bytes,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return BudgetCheckOutcome::AccountingError,
            };
            total_bytes = total_bytes.saturating_add(bytes);
            let expired = tenant_meta
                .modified()
                .ok()
                .and_then(|mtime| mtime.elapsed().ok())
                .is_some_and(|age| age > std::time::Duration::from_secs(300));
            if expired || active_evicting_cleanup_count(&root_key) == 0 {
                schedule_purging_dir_cleanup(tenant_path);
            }
            continue;
        }
        if is_staging_dir_name(&tenant_name) {
            let dir_mtime = tenant_meta
                .modified()
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if let Err(outcome) = account_unowned_staging_dir(
                params.root,
                &tenant_path,
                dir_mtime,
                active_staging_dir_names.contains(&tenant_name),
                &mut total_bytes,
                detached,
            ) {
                return outcome;
            }
            continue;
        }
        let packs = match std::fs::read_dir(&tenant_path) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return BudgetCheckOutcome::AccountingError,
        };
        for pack_entry in packs {
            let pack_entry = match pack_entry {
                Ok(entry) => entry,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return BudgetCheckOutcome::AccountingError,
            };
            let pack_path = pack_entry.path();
            let pack_meta = match read_meta(&pack_path) {
                Ok(meta) => meta,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return BudgetCheckOutcome::AccountingError,
            };
            if !pack_meta.is_dir() {
                continue;
            }
            let dir_mtime = pack_meta
                .modified()
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if is_staging_dir_name(&pack_entry.file_name()) {
                if let Err(outcome) = account_unowned_staging_dir(
                    params.root,
                    &pack_path,
                    dir_mtime,
                    false,
                    &mut total_bytes,
                    detached,
                ) {
                    return outcome;
                }
                continue;
            }
            if pack_path == params.keep_dir {
                continue;
            }
            let lru_mtime = pack_path
                .join(LEXICAL_PACK_MARKER_FILE)
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(dir_mtime);
            let bytes = match dir_total_bytes(&pack_path) {
                Ok(bytes) => bytes,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return BudgetCheckOutcome::AccountingError,
            };
            total_bytes = total_bytes.saturating_add(bytes);
            staged.push((lru_mtime, bytes, pack_path));
        }
    }
    if total_bytes.saturating_add(params.needed_bytes) <= params.max_total_bytes {
        return BudgetCheckOutcome::Fits;
    }
    staged.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
    let mut freed_pending = 0u64;
    for (_, bytes, pack_path) in staged {
        if total_bytes
            .saturating_sub(freed_pending)
            .saturating_add(params.needed_bytes)
            <= params.max_total_bytes
        {
            break;
        }
        if detach_dir_for_cleanup(params.root, &pack_path, detached) {
            freed_pending = freed_pending.saturating_add(bytes);
        }
    }
    if total_bytes.saturating_add(params.needed_bytes) <= params.max_total_bytes {
        BudgetCheckOutcome::Fits
    } else {
        BudgetCheckOutcome::OverBudget
    }
}

#[cfg(feature = "lexical-search")]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct StagedPack {
    pub(super) path: PathBuf,
    #[cfg(unix)]
    pub(super) pinned_dir: Option<PinnedPackDir>,
}

#[cfg(feature = "lexical-search")]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum StagePackOutcome {
    Staged(StagedPack),
    SkippedBudgetOrIo,
    AbortedByFence,
}

#[cfg(feature = "lexical-search")]
pub(super) fn detach_failed_pack_if_unchanged(cache_dir: &Path, staged: StagedPack) {
    #[cfg(unix)]
    {
        let Some(pinned) = staged.pinned_dir else {
            return;
        };
        let mut detached = DetachedDirs::new();
        {
            let _guard = lock_lexical_cache();
            if dir_identity(&staged.path) == Some(pinned.identity) {
                let _ = detach_dir_for_cleanup(cache_dir, &staged.path, &mut detached);
            }
        }
        // Drop the open directory handle before deleting the detached directory off-lock.
        drop(pinned);
        detached.cleanup();
    }
    #[cfg(not(unix))]
    {
        let _ = (cache_dir, staged);
    }
}

#[cfg(all(test, feature = "lexical-search"))]
pub(super) fn ensure_staged_pack_dir_with_limit(
    cache_dir: &Path,
    tenant: &str,
    archive: &TextArchive,
    max_total_bytes: u64,
) -> Option<PathBuf> {
    match ensure_staged_pack_dir_with_limit_if(cache_dir, tenant, archive, max_total_bytes, &|| {
        true
    }) {
        StagePackOutcome::Staged(staged) => Some(staged.path),
        StagePackOutcome::SkippedBudgetOrIo | StagePackOutcome::AbortedByFence => None,
    }
}

#[cfg(all(test, feature = "lexical-search"))]
type StageBeforeRenameHookMap =
    std::sync::Mutex<std::collections::HashMap<String, Box<dyn FnOnce() + Send>>>;

#[cfg(all(test, feature = "lexical-search"))]
static TEST_STAGE_BEFORE_RENAME_HOOKS: std::sync::LazyLock<StageBeforeRenameHookMap> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

#[cfg(all(test, feature = "lexical-search"))]
pub(crate) struct StageBeforeRenameHookGuard {
    tenant: String,
}

#[cfg(all(test, feature = "lexical-search"))]
impl Drop for StageBeforeRenameHookGuard {
    fn drop(&mut self) {
        TEST_STAGE_BEFORE_RENAME_HOOKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.tenant);
    }
}

#[cfg(all(test, feature = "lexical-search"))]
pub(crate) fn install_stage_before_rename_hook_for_test(
    tenant: impl Into<String>,
    hook: impl FnOnce() + Send + 'static,
) -> StageBeforeRenameHookGuard {
    let tenant = tenant.into();
    TEST_STAGE_BEFORE_RENAME_HOOKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(tenant.clone(), Box::new(hook));
    StageBeforeRenameHookGuard { tenant }
}

#[cfg(all(test, feature = "lexical-search"))]
fn run_stage_before_rename_hook_for_test(tenant: &str) {
    let hook = TEST_STAGE_BEFORE_RENAME_HOOKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(tenant);
    if let Some(hook) = hook {
        hook();
    }
}

/// Stages `archive` into `cache_dir` for `tenant` if `max_total_bytes` can accommodate it.
///
/// `max_total_bytes` caps visible cache-directory entry bytes under `cache_dir` (resident packs,
/// active pre-write staging reservations, unowned `.staging-*`, and detached `.evicting-*` /
/// `.purging-*` directories awaiting deletion). On Unix, already-opened `TextIndex` readers retain
/// open file descriptors across LRU eviction (separately bounded by `TextIndexCache`) until dropped.
#[cfg(feature = "lexical-search")]
pub(super) fn ensure_staged_pack_dir_with_limit_if(
    cache_dir: &Path,
    tenant: &str,
    archive: &TextArchive,
    max_total_bytes: u64,
    should_stage: &dyn Fn() -> bool,
) -> StagePackOutcome {
    ensure_staged_pack_dir_with_limit_if_with_hook(
        cache_dir,
        tenant,
        archive,
        max_total_bytes,
        should_stage,
        || {
            #[cfg(test)]
            run_stage_before_rename_hook_for_test(tenant);
        },
    )
}

#[cfg(feature = "lexical-search")]
struct StageHooks<D, W, A, B> {
    during_verify: Option<D>,
    before_stage_write: Option<W>,
    after_stage_before_lock: Option<A>,
    before_rename: Option<B>,
}

#[cfg(feature = "lexical-search")]
fn ensure_staged_pack_dir_with_limit_if_with_hook(
    cache_dir: &Path,
    tenant: &str,
    archive: &TextArchive,
    max_total_bytes: u64,
    should_stage: &dyn Fn() -> bool,
    before_rename: impl FnOnce(),
) -> StagePackOutcome {
    ensure_staged_pack_dir_with_limit_if_with_hooks(
        cache_dir,
        tenant,
        archive,
        max_total_bytes,
        should_stage,
        StageHooks {
            during_verify: Some(|| {}),
            before_stage_write: Some(|| {}),
            after_stage_before_lock: Some(|| {}),
            before_rename: Some(before_rename),
        },
    )
}

#[cfg(feature = "lexical-search")]
struct VerifyPackTarget {
    identity: Option<DirIdentity>,
    #[cfg(unix)]
    pinned_dir: Option<PinnedPackDir>,
}

#[cfg(feature = "lexical-search")]
fn capture_verify_pack_target(path: &Path) -> Option<VerifyPackTarget> {
    #[cfg(unix)]
    {
        let pinned = pin_pack_dir(path)?;
        let identity = Some(pinned.identity);
        Some(VerifyPackTarget {
            identity,
            pinned_dir: Some(pinned),
        })
    }
    #[cfg(not(unix))]
    {
        let id = dir_identity(path)?;
        Some(VerifyPackTarget { identity: Some(id) })
    }
}

#[cfg(feature = "lexical-search")]
struct VerifyExistingPackParams<'a> {
    cache_dir: &'a Path,
    pack_dir: &'a Path,
    file_digests: &'a [LexicalPackFileDigest],
    pack_sha256: &'a str,
    pack_bytes: u64,
    max_total_bytes: u64,
    should_stage: &'a dyn Fn() -> bool,
}

#[cfg(feature = "lexical-search")]
fn verify_or_detach_existing_pack<B: FnOnce()>(
    params: VerifyExistingPackParams<'_>,
    target: VerifyPackTarget,
    during_verify: impl FnOnce(),
    before_rename: &mut Option<B>,
) -> Option<StagePackOutcome> {
    let verified = verify_staged_pack_dir_with_hook(
        params.pack_dir,
        params.file_digests,
        params.pack_sha256,
        during_verify,
    );
    if verified && target.identity.is_some() && dir_identity(params.pack_dir) == target.identity {
        if let Some(outcome) = confirm_existing_pack_under_lock(
            params.cache_dir,
            params.pack_dir,
            target.identity,
            params.pack_bytes,
            params.max_total_bytes,
            params.should_stage,
            before_rename,
        ) {
            return Some(outcome);
        }
    } else if !verified {
        #[cfg(unix)]
        if let Some(pinned) = target.pinned_dir {
            let mut detached = DetachedDirs::new();
            {
                let _guard = lock_lexical_cache();
                if dir_identity(params.pack_dir) == Some(pinned.identity) {
                    let _ =
                        detach_dir_for_cleanup(params.cache_dir, params.pack_dir, &mut detached);
                }
            }
            drop(pinned);
            detached.cleanup();
        }
    }
    None
}

#[cfg(feature = "lexical-search")]
enum ReserveStep {
    Reserved(ReservedStagingDir),
    Aborted,
    CleanupAndRetry,
    WaitEvictingAndRetry(usize),
    WaitStagingAndRetry(u64),
    BudgetFull,
    IoError,
    VerifyExisting(Option<VerifyPackTarget>),
}

#[cfg(feature = "lexical-search")]
struct RenamedPack {
    #[cfg(unix)]
    pinned_dir: Option<PinnedPackDir>,
}

#[cfg(feature = "lexical-search")]
enum CommitStep {
    Aborted,
    CleanupAndRetry,
    WaitEvictingAndRetry(usize),
    WaitStagingAndRetry(u64),
    BudgetFull,
    IoError,
    VerifyExisting(Option<VerifyPackTarget>),
    Renamed(RenamedPack),
    RenameFailed(PathBuf, StagingReservationGuard),
}

#[cfg(feature = "lexical-search")]
fn confirm_existing_pack_under_lock<B: FnOnce()>(
    cache_dir: &Path,
    pack_dir: &Path,
    expected_id: Option<DirIdentity>,
    pack_bytes: u64,
    max_total_bytes: u64,
    should_stage: &dyn Fn() -> bool,
    before_rename: &mut Option<B>,
) -> Option<StagePackOutcome> {
    confirm_existing_pack_under_lock_with_meta(
        cache_dir,
        pack_dir,
        expected_id,
        pack_bytes,
        max_total_bytes,
        should_stage,
        before_rename,
        &|path| std::fs::symlink_metadata(path),
    )
}

#[cfg(feature = "lexical-search")]
#[allow(clippy::too_many_arguments)]
fn confirm_existing_pack_under_lock_with_meta<B: FnOnce()>(
    cache_dir: &Path,
    pack_dir: &Path,
    expected_id: Option<DirIdentity>,
    pack_bytes: u64,
    max_total_bytes: u64,
    should_stage: &dyn Fn() -> bool,
    before_rename: &mut Option<B>,
    read_meta: &dyn Fn(&Path) -> std::io::Result<std::fs::Metadata>,
) -> Option<StagePackOutcome> {
    let mut detached = DetachedDirs::new();
    let outcome = {
        let guard = lock_lexical_cache();
        if expected_id.is_some() && dir_identity(pack_dir) == expected_id {
            match evict_lexical_cache_to_budget_locked_with_meta(
                &guard,
                BudgetScanParams {
                    root: cache_dir,
                    keep_dir: pack_dir,
                    needed_bytes: pack_bytes,
                    self_reserved_bytes: 0,
                    max_total_bytes,
                },
                &mut detached,
                read_meta,
            ) {
                BudgetCheckOutcome::AccountingError => Some(StagePackOutcome::SkippedBudgetOrIo),
                BudgetCheckOutcome::Fits | BudgetCheckOutcome::OverBudget => {
                    if let Some(hook) = before_rename.take() {
                        hook();
                    }
                    if !should_stage() {
                        Some(StagePackOutcome::AbortedByFence)
                    } else {
                        touch_marker_mtime(pack_dir);
                        #[cfg(unix)]
                        let pinned_dir =
                            pin_pack_dir(pack_dir).filter(|p| Some(p.identity) == expected_id);
                        Some(StagePackOutcome::Staged(StagedPack {
                            path: pack_dir.to_path_buf(),
                            #[cfg(unix)]
                            pinned_dir,
                        }))
                    }
                }
            }
        } else {
            None
        }
    };
    detached.cleanup();
    outcome
}

#[cfg(all(test, feature = "lexical-search"))]
type AfterRenameUnlockedHook<'a> = Box<dyn FnOnce(&Path) + 'a>;

#[cfg(all(test, feature = "lexical-search"))]
#[derive(Default)]
struct PostRenameHooks<'a> {
    after_create_dir: Option<Box<dyn FnOnce() + 'a>>,
    after_rename_locked: Option<Box<dyn FnOnce() + 'a>>,
    after_rename_unlocked: Option<AfterRenameUnlockedHook<'a>>,
}

#[cfg(feature = "lexical-search")]
fn ensure_staged_pack_dir_with_limit_if_with_hooks<
    D: FnOnce(),
    W: FnOnce(),
    A: FnOnce(),
    B: FnOnce(),
>(
    cache_dir: &Path,
    tenant: &str,
    archive: &TextArchive,
    max_total_bytes: u64,
    should_stage: &dyn Fn() -> bool,
    hooks: StageHooks<D, W, A, B>,
) -> StagePackOutcome {
    ensure_staged_pack_dir_with_limit_if_with_all_hooks(
        cache_dir,
        tenant,
        archive,
        max_total_bytes,
        should_stage,
        hooks,
        #[cfg(test)]
        PostRenameHooks::default(),
    )
}

#[cfg(feature = "lexical-search")]
fn ensure_staged_pack_dir_with_limit_if_with_all_hooks<
    D: FnOnce(),
    W: FnOnce(),
    A: FnOnce(),
    B: FnOnce(),
>(
    cache_dir: &Path,
    tenant: &str,
    archive: &TextArchive,
    max_total_bytes: u64,
    should_stage: &dyn Fn() -> bool,
    mut hooks: StageHooks<D, W, A, B>,
    #[cfg(test)] mut post_hooks: PostRenameHooks<'_>,
) -> StagePackOutcome {
    #[cfg(test)]
    let _active_worker_guard = ActiveStagingWorkerGuard::enter();

    if !should_stage() {
        return StagePackOutcome::AbortedByFence;
    }
    let mut sorted_files: Vec<&TextFile> = archive.files.iter().collect();
    sorted_files.sort_by(|a, b| a.name.cmp(&b.name));
    let (pack_sha256, file_digests) = archive_pack_digest(&sorted_files, archive.format_version);
    let marker = LexicalPackMarker {
        version: LEXICAL_PACK_MARKER_VERSION,
        pack_sha256: pack_sha256.clone(),
        files: file_digests.clone(),
    };
    let Ok(marker_bytes) = serde_json::to_vec(&marker) else {
        return StagePackOutcome::SkippedBudgetOrIo;
    };
    let payload_bytes: u64 = sorted_files.iter().map(|f| f.bytes.len() as u64).sum();
    let pack_bytes = payload_bytes.saturating_add(marker_bytes.len() as u64);
    if pack_bytes > max_total_bytes {
        return StagePackOutcome::SkippedBudgetOrIo;
    }
    let tenant_dir = tenant_lexical_dir(cache_dir, tenant);
    let pack_dir = tenant_dir.join(&pack_sha256);

    // Phase 1: verify any pre-existing pack outside LEXICAL_CACHE_LOCK, then confirm briefly under lock.
    let during_verify_hook = &mut hooks.during_verify;
    if let Some(target) = capture_verify_pack_target(&pack_dir)
        && let Some(outcome) = verify_or_detach_existing_pack(
            VerifyExistingPackParams {
                cache_dir,
                pack_dir: &pack_dir,
                file_digests: &file_digests,
                pack_sha256: &pack_sha256,
                pack_bytes,
                max_total_bytes,
                should_stage,
            },
            target,
            || {
                if let Some(hook) = during_verify_hook.take() {
                    hook();
                }
            },
            &mut hooks.before_rename,
        )
    {
        return outcome;
    }
    {
        let _guard = lock_lexical_cache();
        if !should_stage() {
            return StagePackOutcome::AbortedByFence;
        }
        if std::fs::create_dir_all(cache_dir).is_err() {
            return StagePackOutcome::SkippedBudgetOrIo;
        }
    }

    let Ok(root_key) = normalize_lexical_cache_root(cache_dir) else {
        return StagePackOutcome::SkippedBudgetOrIo;
    };

    for _attempt in 0..2 {
        // Reserve cache-directory budget before writing any Phase 2 bytes into `.staging-*` so
        // concurrent writers cannot exceed `max_total_bytes` under `cache_dir`.
        let mut reserved: Option<ReservedStagingDir> = None;
        let mut verify_existing_before_stage: Option<Option<VerifyPackTarget>> = None;
        let reserve_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut cleanup_rounds = 0usize;
        for _reserve_round in 0..512 {
            let mut detached = DetachedDirs::new();
            let step = {
                let guard = lock_lexical_cache();
                if !should_stage() {
                    ReserveStep::Aborted
                } else if pack_dir.exists() {
                    ReserveStep::VerifyExisting(capture_verify_pack_target(&pack_dir))
                } else {
                    match evict_lexical_cache_with_reservation_locked(
                        &guard,
                        BudgetScanParams {
                            root: cache_dir,
                            keep_dir: &pack_dir,
                            needed_bytes: pack_bytes,
                            self_reserved_bytes: 0,
                            max_total_bytes,
                        },
                        &mut detached,
                    ) {
                        BudgetCheckOutcome::AccountingError => ReserveStep::IoError,
                        BudgetCheckOutcome::OverBudget => {
                            if !detached.is_empty() {
                                ReserveStep::CleanupAndRetry
                            } else {
                                let active = active_evicting_cleanup_count(&root_key);
                                if active > 0 {
                                    ReserveStep::WaitEvictingAndRetry(active)
                                } else {
                                    let (other_reserved, _, res_gen) =
                                        staging_reservation_snapshot(&root_key);
                                    if other_reserved > 0 {
                                        ReserveStep::WaitStagingAndRetry(res_gen)
                                    } else {
                                        ReserveStep::BudgetFull
                                    }
                                }
                            }
                        }
                        BudgetCheckOutcome::Fits => {
                            if std::fs::create_dir_all(cache_dir).is_err() {
                                ReserveStep::IoError
                            } else if let Ok(dir) = tempfile::Builder::new()
                                .prefix(".staging-")
                                .tempdir_in(cache_dir)
                            {
                                let Some(staging_name) = dir.path().file_name() else {
                                    drop(dir);
                                    return StagePackOutcome::SkippedBudgetOrIo;
                                };
                                let reservation = reserve_staging_locked(
                                    &guard,
                                    &root_key,
                                    pack_bytes,
                                    staging_name.to_os_string(),
                                );
                                ReserveStep::Reserved(ReservedStagingDir { dir, reservation })
                            } else {
                                ReserveStep::IoError
                            }
                        }
                    }
                }
            };
            detached.cleanup();
            match step {
                ReserveStep::Reserved(r) => {
                    reserved = Some(r);
                    break;
                }
                ReserveStep::CleanupAndRetry => {
                    cleanup_rounds += 1;
                    let now = std::time::Instant::now();
                    if cleanup_rounds >= 64 || now >= reserve_deadline {
                        return StagePackOutcome::SkippedBudgetOrIo;
                    }
                    if cleanup_rounds >= 8 {
                        std::thread::sleep(
                            reserve_deadline
                                .saturating_duration_since(now)
                                .min(std::time::Duration::from_millis(1)),
                        );
                    } else {
                        std::thread::yield_now();
                    }
                    continue;
                }
                ReserveStep::WaitEvictingAndRetry(observed) => {
                    if std::time::Instant::now() >= reserve_deadline {
                        return StagePackOutcome::SkippedBudgetOrIo;
                    }
                    wait_briefly_for_active_evicting_cleanups(cache_dir, observed);
                    continue;
                }
                ReserveStep::WaitStagingAndRetry(observed_gen) => {
                    let now = std::time::Instant::now();
                    if now >= reserve_deadline {
                        return StagePackOutcome::SkippedBudgetOrIo;
                    }
                    wait_briefly_for_staging_reservations(
                        &root_key,
                        observed_gen,
                        reserve_deadline
                            .saturating_duration_since(now)
                            .min(std::time::Duration::from_millis(50)),
                    );
                    continue;
                }
                ReserveStep::Aborted => return StagePackOutcome::AbortedByFence,
                ReserveStep::BudgetFull | ReserveStep::IoError => {
                    return StagePackOutcome::SkippedBudgetOrIo;
                }
                ReserveStep::VerifyExisting(target) => {
                    verify_existing_before_stage = Some(target);
                    break;
                }
            }
        }
        if let Some(target_opt) = verify_existing_before_stage {
            if let Some(target) = target_opt
                && let Some(outcome) = verify_or_detach_existing_pack(
                    VerifyExistingPackParams {
                        cache_dir,
                        pack_dir: &pack_dir,
                        file_digests: &file_digests,
                        pack_sha256: &pack_sha256,
                        pack_bytes,
                        max_total_bytes,
                        should_stage,
                    },
                    target,
                    || {},
                    &mut hooks.before_rename,
                )
            {
                return outcome;
            }
            continue;
        }
        let Some(reserved_dir) = reserved else {
            return StagePackOutcome::SkippedBudgetOrIo;
        };

        // Phase 2: write files and fsync outside LEXICAL_CACHE_LOCK into the reserved `.staging-*`
        // tempdir so slow disk writes neither block unrelated tenants/purges nor recreate tenant_dir.
        if let Some(hook) = hooks.before_stage_write.take() {
            hook();
        }
        if !should_stage() {
            drop(reserved_dir);
            return StagePackOutcome::AbortedByFence;
        }
        let mut aborted_early = false;
        let write_ok = (|| -> std::io::Result<()> {
            use std::io::Write;
            let staging_dir = reserved_dir.dir.path();
            for file in &sorted_files {
                if !should_stage() {
                    aborted_early = true;
                    return Ok(());
                }
                let mut f = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(staging_dir.join(&file.name))?;
                f.write_all(&file.bytes)?;
                f.sync_all()?;
            }
            if !should_stage() {
                aborted_early = true;
                return Ok(());
            }
            let mut marker_file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(staging_dir.join(LEXICAL_PACK_MARKER_FILE))?;
            marker_file.write_all(&marker_bytes)?;
            marker_file.sync_all()?;
            sync_dir(staging_dir)
        })();
        if aborted_early {
            drop(reserved_dir);
            return StagePackOutcome::AbortedByFence;
        }
        if write_ok.is_err() {
            drop(reserved_dir);
            return StagePackOutcome::SkippedBudgetOrIo;
        }
        let Ok(staged_bytes) = dir_total_bytes(reserved_dir.dir.path()) else {
            drop(reserved_dir);
            return StagePackOutcome::SkippedBudgetOrIo;
        };
        if !verify_staged_pack_dir(reserved_dir.dir.path(), &file_digests, &pack_sha256) {
            drop(reserved_dir);
            return StagePackOutcome::SkippedBudgetOrIo;
        }
        if let Some(hook) = hooks.after_stage_before_lock.take() {
            hook();
        }
        if !should_stage() {
            drop(reserved_dir);
            return StagePackOutcome::AbortedByFence;
        }

        // Phase 3: evict detached packs outside LEXICAL_CACHE_LOCK until cache-directory budget fits,
        // then run the final fence check and atomic rename under a brief lock.
        let mut reserved = Some(reserved_dir);
        let mut commit_step = CommitStep::BudgetFull;
        let commit_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut commit_cleanup_rounds = 0usize;
        for _budget_round in 0..256 {
            let mut detached = DetachedDirs::new();
            let step = {
                let guard = lock_lexical_cache();
                if !should_stage() {
                    CommitStep::Aborted
                } else if pack_dir.exists() {
                    CommitStep::VerifyExisting(capture_verify_pack_target(&pack_dir))
                } else {
                    match evict_lexical_cache_with_reservation_locked(
                        &guard,
                        BudgetScanParams {
                            root: cache_dir,
                            keep_dir: &pack_dir,
                            needed_bytes: staged_bytes,
                            self_reserved_bytes: pack_bytes,
                            max_total_bytes,
                        },
                        &mut detached,
                    ) {
                        BudgetCheckOutcome::AccountingError => CommitStep::IoError,
                        BudgetCheckOutcome::OverBudget => {
                            if !detached.is_empty() {
                                CommitStep::CleanupAndRetry
                            } else {
                                let active = active_evicting_cleanup_count(&root_key);
                                if active > 0 {
                                    CommitStep::WaitEvictingAndRetry(active)
                                } else {
                                    let (reserved_total, _, res_gen) =
                                        staging_reservation_snapshot(&root_key);
                                    if reserved_total.saturating_sub(pack_bytes) > 0 {
                                        CommitStep::WaitStagingAndRetry(res_gen)
                                    } else {
                                        CommitStep::BudgetFull
                                    }
                                }
                            }
                        }
                        BudgetCheckOutcome::Fits => {
                            if let Some(hook) = hooks.before_rename.take() {
                                hook();
                            }
                            if !should_stage() {
                                CommitStep::Aborted
                            } else if std::fs::create_dir_all(&tenant_dir).is_err() {
                                CommitStep::IoError
                            } else {
                                #[cfg(test)]
                                if let Some(hook) = post_hooks.after_create_dir.take() {
                                    hook();
                                }
                                if !should_stage() {
                                    let _ = std::fs::remove_dir(&tenant_dir);
                                    CommitStep::Aborted
                                } else {
                                    let (dir, reservation) = reserved
                                        .take()
                                        .expect("staging reservation present")
                                        .into_parts();
                                    let staging_path = dir.keep();
                                    match std::fs::rename(&staging_path, &pack_dir) {
                                        Ok(()) => {
                                            drop(reservation);
                                            #[cfg(unix)]
                                            let pinned_dir = pin_pack_dir(&pack_dir);
                                            #[cfg(test)]
                                            if let Some(hook) =
                                                post_hooks.after_rename_locked.take()
                                            {
                                                hook();
                                            }
                                            if !should_stage() {
                                                #[cfg(unix)]
                                                let same_pack =
                                                    pinned_dir.as_ref().is_some_and(|p| {
                                                        dir_identity(&pack_dir) == Some(p.identity)
                                                    });
                                                #[cfg(not(unix))]
                                                let same_pack = false;
                                                if same_pack {
                                                    let _ = detach_dir_for_cleanup(
                                                        cache_dir,
                                                        &pack_dir,
                                                        &mut detached,
                                                    );
                                                    let _ = std::fs::remove_dir(&tenant_dir);
                                                }
                                                #[cfg(unix)]
                                                drop(pinned_dir);
                                                CommitStep::Aborted
                                            } else {
                                                CommitStep::Renamed(RenamedPack {
                                                    #[cfg(unix)]
                                                    pinned_dir,
                                                })
                                            }
                                        }
                                        Err(_) => {
                                            CommitStep::RenameFailed(staging_path, reservation)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };
            detached.cleanup();
            match step {
                CommitStep::CleanupAndRetry => {
                    commit_cleanup_rounds += 1;
                    let now = std::time::Instant::now();
                    if commit_cleanup_rounds >= 64 || now >= commit_deadline {
                        commit_step = CommitStep::BudgetFull;
                        break;
                    }
                    if commit_cleanup_rounds >= 8 {
                        std::thread::sleep(
                            commit_deadline
                                .saturating_duration_since(now)
                                .min(std::time::Duration::from_millis(1)),
                        );
                    } else {
                        std::thread::yield_now();
                    }
                    continue;
                }
                CommitStep::WaitEvictingAndRetry(observed) => {
                    if std::time::Instant::now() >= commit_deadline {
                        commit_step = CommitStep::BudgetFull;
                        break;
                    }
                    wait_briefly_for_active_evicting_cleanups(cache_dir, observed);
                    continue;
                }
                CommitStep::WaitStagingAndRetry(observed_gen) => {
                    let now = std::time::Instant::now();
                    if now >= commit_deadline {
                        commit_step = CommitStep::BudgetFull;
                        break;
                    }
                    wait_briefly_for_staging_reservations(
                        &root_key,
                        observed_gen,
                        commit_deadline
                            .saturating_duration_since(now)
                            .min(std::time::Duration::from_millis(25)),
                    );
                    continue;
                }
                other => {
                    commit_step = other;
                    break;
                }
            }
        }

        match commit_step {
            CommitStep::Aborted => {
                drop(reserved);
                return StagePackOutcome::AbortedByFence;
            }
            CommitStep::CleanupAndRetry
            | CommitStep::WaitEvictingAndRetry(_)
            | CommitStep::WaitStagingAndRetry(_)
            | CommitStep::BudgetFull
            | CommitStep::IoError => {
                drop(reserved);
                return StagePackOutcome::SkippedBudgetOrIo;
            }
            CommitStep::VerifyExisting(target_opt) => {
                drop(reserved);
                if let Some(target) = target_opt
                    && let Some(outcome) = verify_or_detach_existing_pack(
                        VerifyExistingPackParams {
                            cache_dir,
                            pack_dir: &pack_dir,
                            file_digests: &file_digests,
                            pack_sha256: &pack_sha256,
                            pack_bytes,
                            max_total_bytes,
                            should_stage,
                        },
                        target,
                        || {},
                        &mut hooks.before_rename,
                    )
                {
                    return outcome;
                }
            }
            CommitStep::Renamed(renamed) => {
                #[cfg(not(unix))]
                let _ = renamed;
                let _ = sync_dir(&tenant_dir);
                #[cfg(test)]
                if let Some(hook) = post_hooks.after_rename_unlocked.take() {
                    hook(&pack_dir);
                }
                let staged = StagedPack {
                    path: pack_dir,
                    #[cfg(unix)]
                    pinned_dir: renamed.pinned_dir,
                };
                if !should_stage() {
                    detach_failed_pack_if_unchanged(cache_dir, staged);
                    let _guard = lock_lexical_cache();
                    let _ = std::fs::remove_dir(&tenant_dir);
                    return StagePackOutcome::AbortedByFence;
                }
                return StagePackOutcome::Staged(staged);
            }
            CommitStep::RenameFailed(staging_path, reservation) => {
                let _ = std::fs::remove_dir(&tenant_dir);
                let _ = std::fs::remove_dir_all(&staging_path);
                drop(reservation);
                if let Some(target) = capture_verify_pack_target(&pack_dir) {
                    if let Some(outcome) = verify_or_detach_existing_pack(
                        VerifyExistingPackParams {
                            cache_dir,
                            pack_dir: &pack_dir,
                            file_digests: &file_digests,
                            pack_sha256: &pack_sha256,
                            pack_bytes,
                            max_total_bytes,
                            should_stage,
                        },
                        target,
                        || {},
                        &mut hooks.before_rename,
                    ) {
                        return outcome;
                    }
                } else {
                    return StagePackOutcome::SkippedBudgetOrIo;
                }
            }
        }
    }
    StagePackOutcome::SkippedBudgetOrIo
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

        // A `.purging-*` sibling dir still occupies cache-directory space until deleted, so it must
        // count toward the cache-directory budget AND be scheduled for cleanup on eviction scans.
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
        let mut detached = DetachedDirs::new();
        {
            let guard = LEXICAL_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                evict_lexical_cache_to_budget_locked(
                    &guard,
                    root,
                    &keep_dir,
                    512,
                    1024,
                    &mut detached,
                ),
                BudgetCheckOutcome::OverBudget,
                "`.purging-*` dirs still present must count against cache-directory byte cap"
            );
        }
        detached.cleanup();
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

    #[cfg(feature = "lexical-search")]
    #[test]
    fn staged_pack_dir_fenced_against_purge_prevents_recreation() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let tenant = "tenant-fenced-stage";
        let tenant_dir = tenant_lexical_dir(root, tenant);
        std::fs::create_dir_all(tenant_dir.join("old-pack")).unwrap();
        std::fs::write(tenant_dir.join("old-pack/data.bin"), b"stale").unwrap();
        purge_tenant_lexical_cache(root, tenant);
        wait_for_lexical_cache_purges_blocking_for_test();
        assert!(!tenant_dir.exists());

        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'x'; 256],
            }],
        };

        let valid = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let valid_worker = std::sync::Arc::clone(&valid);
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_worker = std::sync::Arc::clone(&calls);
        let root_worker = root.to_path_buf();
        let archive_worker = archive.clone();

        // Synchronize inside call 1 (pre-lock check) so the worker deterministically passes the
        // initial check, advances, and blocks on LEXICAL_CACHE_LOCK while the main thread holds it,
        // then flips `valid = false` before releasing the lock so call 2 triggers AbortedByFence.
        let passed_first_check = std::sync::Arc::new(std::sync::Barrier::new(2));
        let passed_first_check_w = std::sync::Arc::clone(&passed_first_check);
        let lock_guard = LEXICAL_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let worker = std::thread::spawn(move || {
            ensure_staged_pack_dir_with_limit_if(
                &root_worker,
                tenant,
                &archive_worker,
                64 * 1024,
                &|| {
                    let call_idx =
                        calls_worker.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    if call_idx == 1 {
                        passed_first_check_w.wait();
                        true
                    } else {
                        valid_worker.load(std::sync::atomic::Ordering::SeqCst)
                    }
                },
            )
        });

        passed_first_check.wait();
        valid.store(false, std::sync::atomic::Ordering::SeqCst);
        drop(lock_guard);

        assert_eq!(worker.join().unwrap(), StagePackOutcome::AbortedByFence);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(
            !tenant_dir.exists(),
            "fenced staging worker must not recreate purged tenant lexical cache directory"
        );
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn staging_aborts_before_rename_and_cleans_tempdir_when_fence_flips() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let tenant = "tenant-stage-abort-tempdir";
        let tenant_dir = tenant_lexical_dir(root, tenant);
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'x'; 256],
            }],
        };

        let allow_stage = std::sync::atomic::AtomicBool::new(true);
        let mut saw_staging_dir = false;
        let outcome = ensure_staged_pack_dir_with_limit_if_with_hook(
            root,
            tenant,
            &archive,
            64 * 1024,
            &|| allow_stage.load(std::sync::atomic::Ordering::SeqCst),
            || {
                assert!(
                    !tenant_dir.exists(),
                    "unsynchronized staging must not pre-create tenant dir before commit"
                );
                let entries: Vec<String> = std::fs::read_dir(root)
                    .unwrap()
                    .filter_map(Result::ok)
                    .filter_map(|entry| entry.file_name().into_string().ok())
                    .collect();
                assert_eq!(entries.len(), 1);
                assert!(
                    entries[0].starts_with(".staging-"),
                    "expected written .staging-* directory under cache root prior to rename, got {entries:?}"
                );
                saw_staging_dir = true;
                allow_stage.store(false, std::sync::atomic::Ordering::SeqCst);
            },
        );

        assert!(saw_staging_dir);
        assert_eq!(outcome, StagePackOutcome::AbortedByFence);
        let remaining: Vec<_> = std::fs::read_dir(root)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect();
        assert!(
            remaining.is_empty(),
            "aborted staging must remove staging tempdir without creating tenant/pack dirs: {remaining:?}"
        );
        assert!(!tenant_dir.exists());
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn physical_retirement_schedules_nonblocking_lexical_fence_against_active_staging() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let tenant = "tenant-retire-during-stage";
        let tenant_dir = tenant_lexical_dir(root, tenant);
        let id = crate::model::IndexId {
            tenant: tenant.into(),
            index: "phys-shard-1".into(),
        };
        let metadata = std::sync::Arc::new(crate::metadata::memory::MemoryMetadata::new());
        let blobs = std::sync::Arc::new(crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = std::sync::Arc::new(
            crate::engine::Engine::with_limits(
                metadata,
                blobs,
                crate::engine::EngineLimits::default(),
            )
            .unwrap()
            .with_lexical_cache_dir(root),
        );
        let fill_epoch = engine.current_index_eviction_epoch(&id);

        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'x'; 256],
            }],
        };

        let tenant_ep_before = engine.current_tenant_eviction_epoch(tenant);
        let before_attempts = LEXICAL_FENCE_ATTEMPTS.load(std::sync::atomic::Ordering::SeqCst);
        let (fence_requested_tx, fence_requested_rx) = std::sync::mpsc::channel();
        let outcome = ensure_staged_pack_dir_with_limit_if_with_hook(
            root,
            tenant,
            &archive,
            64 * 1024,
            &|| engine.current_index_eviction_epoch(&id) == fill_epoch,
            || {
                let requested_before = LEXICAL_PURGE_QUEUE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .fence_requested;
                // Call production physical retirement directly from the thread holding
                // LEXICAL_CACHE_LOCK: it must return immediately without deadlocking or blocking
                // while scheduling the off-thread fence on the purge worker.
                engine.evict_retired_physical_index_cache(&id);
                assert_ne!(
                    engine.current_index_eviction_epoch(&id),
                    fill_epoch,
                    "physical retirement must advance per-index epoch synchronously"
                );
                assert_eq!(
                    engine.current_tenant_eviction_epoch(tenant),
                    tenant_ep_before,
                    "physical retirement must not bump tenant eviction epoch"
                );
                let queue = LEXICAL_PURGE_QUEUE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                assert!(
                    queue.fence_requested > requested_before,
                    "physical retirement must schedule an off-thread lexical cache fence"
                );
                let _ = fence_requested_tx.send(queue.fence_requested);
            },
        );

        let target_fence = fence_requested_rx.recv().unwrap();
        assert_eq!(outcome, StagePackOutcome::AbortedByFence);
        assert!(!tenant_dir.exists());
        wait_for_lexical_cache_purges_blocking_for_test();
        assert!(
            LEXICAL_FENCE_ATTEMPTS.load(std::sync::atomic::Ordering::SeqCst) > before_attempts,
            "off-thread purge worker must acquire LEXICAL_CACHE_LOCK via synchronize_lexical_cache_fence"
        );
        assert!(
            LEXICAL_PURGE_QUEUE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .fence_completed
                >= target_fence
        );
        let remaining: Vec<_> = std::fs::read_dir(root)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect();
        assert!(
            remaining.is_empty(),
            "aborted staging must neither rename pack into cache nor leave staging tempdirs: {remaining:?}"
        );
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn staging_writes_and_syncs_outside_lexical_cache_lock() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let tenant = "tenant-stage-unlocked";
        let tenant_dir = tenant_lexical_dir(root, tenant);
        let id = crate::model::IndexId {
            tenant: tenant.into(),
            index: "phys-shard-unlocked".into(),
        };
        let metadata = std::sync::Arc::new(crate::metadata::memory::MemoryMetadata::new());
        let blobs = std::sync::Arc::new(crate::storage::ObjectStoreBlob::new(std::sync::Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = std::sync::Arc::new(
            crate::engine::Engine::with_limits(
                metadata,
                blobs,
                crate::engine::EngineLimits::default(),
            )
            .unwrap()
            .with_lexical_cache_dir(root),
        );
        let fill_epoch = engine.current_index_eviction_epoch(&id);
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'x'; 256],
            }],
        };

        let mut verified_unlocked = false;
        let outcome = ensure_staged_pack_dir_with_limit_if_with_hooks(
            root,
            tenant,
            &archive,
            64 * 1024,
            &|| engine.current_index_eviction_epoch(&id) == fill_epoch,
            StageHooks {
                during_verify: Some(|| {}),
                before_stage_write: Some(|| {}),
                after_stage_before_lock: Some(|| {
                    assert!(
                        !THREAD_HOLDS_LEXICAL_LOCK.with(|held| held.get()),
                        "staging file writes and fsync must run without holding LEXICAL_CACHE_LOCK"
                    );
                    {
                        let _other = lock_lexical_cache();
                    }
                    assert!(
                        !tenant_dir.exists(),
                        "unsynchronized staging must not create tenant directory prior to commit lock"
                    );
                    let has_staging = std::fs::read_dir(root)
                        .unwrap()
                        .flatten()
                        .any(|entry| is_staging_dir_name(&entry.file_name()));
                    assert!(
                        has_staging,
                        "expected staged .staging-* dir under cache root"
                    );
                    verified_unlocked = true;
                    engine.evict_retired_physical_index_cache(&id);
                }),
                before_rename: Some(|| {}),
            },
        );

        assert!(verified_unlocked);
        assert_eq!(outcome, StagePackOutcome::AbortedByFence);
        assert!(!tenant_dir.exists());
        wait_for_lexical_cache_purges_blocking_for_test();
        assert_eq!(std::fs::read_dir(root).unwrap().count(), 0);
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn cancellation_after_budget_eviction_aborts_before_rename() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let old_archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "old.idx".into(),
                bytes: vec![b'o'; 512],
            }],
        };
        let new_archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "new.idx".into(),
                bytes: vec![b'n'; 512],
            }],
        };
        let cap = 1024;
        let old_pack =
            ensure_staged_pack_dir_with_limit(root, "tenant-old-evict", &old_archive, cap)
                .expect("old pack should fit within cap");
        assert!(old_pack.exists());

        let tenant = "tenant-cancel-post-budget";
        let tenant_dir = tenant_lexical_dir(root, tenant);
        let allow_stage = std::sync::atomic::AtomicBool::new(true);
        let mut hook_ran = false;
        let outcome = ensure_staged_pack_dir_with_limit_if_with_hook(
            root,
            tenant,
            &new_archive,
            cap,
            &|| allow_stage.load(std::sync::atomic::Ordering::SeqCst),
            || {
                assert!(
                    !old_pack.exists(),
                    "before_rename must run after budget eviction detached old pack"
                );
                assert!(
                    !tenant_dir.exists(),
                    "target tenant dir must not exist before final fence check"
                );
                hook_ran = true;
                allow_stage.store(false, std::sync::atomic::Ordering::SeqCst);
            },
        );

        assert!(hook_ran);
        assert_eq!(outcome, StagePackOutcome::AbortedByFence);
        assert!(!tenant_dir.exists());
        assert!(
            std::fs::read_dir(root)
                .unwrap()
                .flatten()
                .all(|entry| !is_staging_dir_name(&entry.file_name())
                    && !is_evicting_dir_name(&entry.file_name())),
            "aborted staging must clean up both staging and detached eviction dirs"
        );
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn unrelated_cache_operations_proceed_during_pack_verification() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let archive_a = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "a.idx".into(),
                bytes: vec![b'a'; 256],
            }],
        };
        let archive_b = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "b.idx".into(),
                bytes: vec![b'b'; 256],
            }],
        };
        let pack_a =
            ensure_staged_pack_dir_with_limit(root, "tenant-verify-a", &archive_a, 64 * 1024)
                .expect("initial pack A staging must succeed");
        assert!(pack_a.exists());

        let (verify_entered_tx, verify_entered_rx) = std::sync::mpsc::channel();
        let (verify_release_tx, verify_release_rx) = std::sync::mpsc::channel();
        let root_a = root.to_path_buf();
        let archive_a_worker = archive_a.clone();
        let worker_a = std::thread::spawn(move || {
            ensure_staged_pack_dir_with_limit_if_with_hooks(
                &root_a,
                "tenant-verify-a",
                &archive_a_worker,
                64 * 1024,
                &|| true,
                StageHooks {
                    during_verify: Some(|| {
                        assert!(
                            !THREAD_HOLDS_LEXICAL_LOCK.with(|held| held.get()),
                            "during_verify must run inside verify_staged_pack_dir without holding LEXICAL_CACHE_LOCK"
                        );
                        let _ = verify_entered_tx.send(());
                        verify_release_rx.recv().unwrap();
                    }),
                    before_stage_write: Some(|| {}),
                    after_stage_before_lock: Some(|| {}),
                    before_rename: Some(|| {}),
                },
            )
        });

        verify_entered_rx.recv().unwrap();

        let (other_done_tx, other_done_rx) = std::sync::mpsc::channel();
        let root_b = root.to_path_buf();
        let worker_b = std::thread::spawn(move || {
            let staged_b = ensure_staged_pack_dir_with_limit(
                &root_b,
                "tenant-verify-b",
                &archive_b,
                64 * 1024,
            );
            assert!(staged_b.is_some());
            purge_tenant_lexical_cache(&root_b, "tenant-verify-b");
            let _ = other_done_tx.send(());
        });
        assert_eq!(
            other_done_rx.recv_timeout(std::time::Duration::from_secs(2)),
            Ok(()),
            "unrelated staging and purge must complete while tenant A verifies existing pack"
        );
        worker_b.join().unwrap();

        let _ = verify_release_tx.send(());
        let worker_a_outcome = worker_a.join().unwrap();
        assert!(matches!(
            worker_a_outcome,
            StagePackOutcome::Staged(StagedPack {
                ref path,
                #[cfg(unix)]
                pinned_dir: Some(_),
            }) if path == &pack_a
        ));
        wait_for_lexical_cache_purges_blocking_for_test();
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn evicting_dir_counts_toward_budget_and_is_cleaned_up_off_thread() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let other_root_tmp = tempfile::TempDir::new().unwrap();
        let other_root = other_root_tmp.path();
        let _other_cleanup_guard = ActiveEvictingCleanupGuard::enter(other_root);
        assert_eq!(active_evicting_cleanup_count(other_root), 1);
        assert_eq!(
            active_evicting_cleanup_count(root),
            0,
            "active `.evicting-*` cleanup on an unrelated root must not mask orphan detection on this root"
        );

        let stale_evicting = root.join(".evicting-stale-999");
        std::fs::create_dir_all(&stale_evicting).unwrap();
        std::fs::write(stale_evicting.join("blob.bin"), vec![1u8; 4096]).unwrap();

        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'e'; 512],
            }],
        };
        let keep_dir = root.join("unused-keep");
        let mut detached = DetachedDirs::new();
        {
            let guard = lock_lexical_cache();
            assert_eq!(
                evict_lexical_cache_to_budget_locked(
                    &guard,
                    root,
                    &keep_dir,
                    512,
                    1024,
                    &mut detached,
                ),
                BudgetCheckOutcome::OverBudget,
                "`.evicting-*` dirs still present must count against cache-directory byte cap"
            );
        }
        detached.cleanup();
        wait_for_lexical_cache_purges_blocking_for_test();
        assert!(
            !stale_evicting.exists(),
            "stale `.evicting-*` dir scheduled during budget check must be cleaned up"
        );
        // Detaching a directory must arm ActiveEvictingCleanupGuard before releasing LEXICAL_CACHE_LOCK.
        let dummy_pack = tenant_lexical_dir(root, "tenant-detach-guard").join("pack-dummy");
        std::fs::create_dir_all(&dummy_pack).unwrap();
        let mut dummy_detached = DetachedDirs::new();
        {
            let _guard = lock_lexical_cache();
            assert!(detach_dir_for_cleanup(
                root,
                &dummy_pack,
                &mut dummy_detached
            ));
            assert_eq!(
                active_evicting_cleanup_count(root),
                1,
                "cleanup guard must be visible under LEXICAL_CACHE_LOCK as soon as detach succeeds"
            );
        }
        assert_eq!(active_evicting_cleanup_count(root), 1);
        dummy_detached.cleanup();
        assert_eq!(active_evicting_cleanup_count(root), 0);

        let staged =
            ensure_staged_pack_dir_with_limit(root, "tenant-after-evicting", &archive, 1024)
                .expect("staging should succeed once `.evicting-*` dir finishes draining");
        assert!(staged.exists());
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn pack_budget_charges_marker_bytes_and_rejects_oversized_total() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'm'; 512],
            }],
        };

        assert!(
            ensure_staged_pack_dir_with_limit(root, "tenant-marker-cap", &archive, 600).is_none(),
            "pack whose payload + marker exceeds max_total_bytes must be rejected"
        );
        assert_eq!(std::fs::read_dir(root).unwrap().count(), 0);

        let staged = ensure_staged_pack_dir_with_limit(root, "tenant-marker-cap", &archive, 1024)
            .expect("pack fitting payload + marker must stage cleanly");
        let actual_bytes = dir_total_bytes(&staged).unwrap();
        assert!(actual_bytes > 600 && actual_bytes <= 1024);
    }

    #[test]
    fn purge_queue_overflow_with_persistent_failures_terminates() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let total_dirs = MAX_PENDING_LEXICAL_PURGES + 5;
        let mut dirs = Vec::with_capacity(total_dirs);
        for i in 0..total_dirs {
            let dir = root.join(format!(".purging-persist-{i}"));
            std::fs::create_dir_all(&dir).unwrap();
            dirs.push(dir);
        }

        let mut queue = LexicalPurgeQueue {
            pending: std::collections::VecDeque::new(),
            rescan_roots: std::collections::VecDeque::new(),
            fence_requested: 0,
            fence_completed: 0,
            worker_alive: true,
            in_flight: 0,
        };
        for dir in &dirs {
            enqueue_pending_purge_locked(
                &mut queue,
                root,
                PendingLexicalPurge {
                    path: dir.clone(),
                    attempts: 0,
                },
                0,
            );
        }
        assert_eq!(queue.pending.len(), MAX_PENDING_LEXICAL_PURGES);
        assert_eq!(queue.rescan_roots.len(), 1);

        let mut steps = 0usize;
        let max_steps = 2_000usize;
        while !is_purge_queue_idle_locked(&queue) {
            steps += 1;
            assert!(
                steps <= max_steps,
                "persistent deletion failures across queue overflow must terminate boundedly"
            );
            if let Some(mut item) = queue.pending.pop_front() {
                item.attempts = item.attempts.saturating_add(1);
                let overflow_pass = item.attempts;
                enqueue_pending_purge_locked(&mut queue, root, item, overflow_pass);
            } else if let Some(rescan) = queue.rescan_roots.pop_front() {
                sweep_purging_dirs_in_root_with_remover(
                    &rescan,
                    &mut |item, overflow_pass| {
                        enqueue_pending_purge_locked(&mut queue, &rescan.root, item, overflow_pass);
                    },
                    &mut |_| Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied)),
                );
            }
        }
        assert!(is_purge_queue_idle_locked(&queue));
        assert!(queue.pending.is_empty());
        assert!(queue.rescan_roots.is_empty());
    }

    #[test]
    fn schedule_lexical_cache_fence_remains_nonblocking_when_worker_spawn_fails() {
        let _lock = lock_lexical_cache();
        let mut queue = LexicalPurgeQueue {
            pending: std::collections::VecDeque::new(),
            rescan_roots: std::collections::VecDeque::new(),
            fence_requested: 0,
            fence_completed: 0,
            worker_alive: false,
            in_flight: 0,
        };
        assert!(!schedule_lexical_cache_fence_on_queue(&mut queue, |_| {
            false
        }));
        assert_eq!(queue.fence_requested, 1);
        assert_eq!(queue.fence_completed, 0);
        assert!(schedule_lexical_cache_fence_on_queue(&mut queue, |q| {
            q.worker_alive = true;
            true
        }));
        assert_eq!(queue.fence_requested, 2);
        assert_eq!(queue.fence_completed, 0);
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn eviction_scan_fails_closed_on_directory_metadata_error() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let tenant_a = root.join("tenant-a");
        let pack_a = tenant_a.join("pack-1");
        let tenant_b = root.join("tenant-b");
        let pack_b = tenant_b.join("pack-2");
        std::fs::create_dir_all(&pack_a).unwrap();
        std::fs::create_dir_all(&pack_b).unwrap();
        std::fs::write(pack_a.join("seg.idx"), vec![b'a'; 256]).unwrap();
        std::fs::write(pack_b.join("seg.idx"), vec![b'b'; 256]).unwrap();

        let keep_dir = root.join("unused-keep");
        {
            let guard = lock_lexical_cache();
            let mut detached = DetachedDirs::new();
            let err_tenant = tenant_a.clone();
            assert_eq!(
                evict_lexical_cache_to_budget_locked_with_meta(
                    &guard,
                    BudgetScanParams {
                        root,
                        keep_dir: &keep_dir,
                        needed_bytes: 256,
                        self_reserved_bytes: 0,
                        max_total_bytes: 4096,
                    },
                    &mut detached,
                    &|path| {
                        if path == err_tenant {
                            Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
                        } else {
                            std::fs::symlink_metadata(path)
                        }
                    },
                ),
                BudgetCheckOutcome::AccountingError,
                "permission error stating tenant directory must fail closed"
            );

            let err_pack = pack_b.clone();
            assert_eq!(
                evict_lexical_cache_to_budget_locked_with_meta(
                    &guard,
                    BudgetScanParams {
                        root,
                        keep_dir: &keep_dir,
                        needed_bytes: 256,
                        self_reserved_bytes: 0,
                        max_total_bytes: 4096,
                    },
                    &mut detached,
                    &|path| {
                        if path == err_pack {
                            Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
                        } else {
                            std::fs::symlink_metadata(path)
                        }
                    },
                ),
                BudgetCheckOutcome::AccountingError,
                "permission error stating pack directory must fail closed"
            );

            let missing_pack = pack_b.clone();
            assert_eq!(
                evict_lexical_cache_to_budget_locked_with_meta(
                    &guard,
                    BudgetScanParams {
                        root,
                        keep_dir: &keep_dir,
                        needed_bytes: 256,
                        self_reserved_bytes: 0,
                        max_total_bytes: 4096,
                    },
                    &mut detached,
                    &|path| {
                        if path == missing_pack {
                            Err(std::io::Error::from(std::io::ErrorKind::NotFound))
                        } else {
                            std::fs::symlink_metadata(path)
                        }
                    },
                ),
                BudgetCheckOutcome::Fits,
                "concurrently removed entry returning NotFound must be skipped cleanly"
            );
        }

        // Confirming an existing pack must also fail closed on AccountingError.
        let mut no_hook = Some(|| {});
        let id = dir_identity(&pack_a);
        let confirm_err_tenant = tenant_b.clone();
        assert_eq!(
            confirm_existing_pack_under_lock_with_meta(
                root,
                &pack_a,
                id,
                256,
                4096,
                &|| true,
                &mut no_hook,
                &|path| {
                    if path == confirm_err_tenant {
                        Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
                    } else {
                        std::fs::symlink_metadata(path)
                    }
                },
            ),
            Some(StagePackOutcome::SkippedBudgetOrIo),
            "confirming an existing pack must fail closed when budget accounting hits an I/O error"
        );
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn concurrent_staging_reservations_bound_peak_disk_occupancy() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let archive_a = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'a'; 4096],
            }],
        };
        let archive_b = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'b'; 4096],
            }],
        };
        // Fit one staged pack (~4450 bytes including marker), never two concurrently (~8900 bytes).
        let cap = 5600u64;

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let root_a = root.to_path_buf();
        let worker_a = std::thread::spawn(move || {
            ensure_staged_pack_dir_with_limit_if_with_hooks(
                &root_a,
                "tenant-res-a",
                &archive_a,
                cap,
                &|| true,
                StageHooks {
                    during_verify: Some(|| {}),
                    before_stage_write: Some(|| {}),
                    after_stage_before_lock: Some(|| {
                        let _ = entered_tx.send(());
                        release_rx.recv().unwrap();
                    }),
                    before_rename: Some(|| {}),
                },
            )
        });

        entered_rx.recv().unwrap();
        assert!(
            dir_tree_bytes(root).unwrap() <= cap,
            "cache-directory occupancy must stay within cap while staging is paused on disk"
        );

        // While worker A holds its reservation and Phase 2 bytes on disk, worker B must not even
        // enter Phase 2 writes (before_stage_write) or push occupancy over `cap`.
        let worker_b_entered_phase2 = Arc::new(AtomicBool::new(false));
        let worker_b_entered_flag = Arc::clone(&worker_b_entered_phase2);
        let outcome_b = ensure_staged_pack_dir_with_limit_if_with_hooks(
            root,
            "tenant-res-b",
            &archive_b,
            cap,
            &|| true,
            StageHooks {
                during_verify: Some(|| {}),
                before_stage_write: Some(move || {
                    worker_b_entered_flag.store(true, Ordering::SeqCst);
                }),
                after_stage_before_lock: Some(|| {}),
                before_rename: Some(|| {}),
            },
        );
        assert_eq!(outcome_b, StagePackOutcome::SkippedBudgetOrIo);
        assert!(
            !worker_b_entered_phase2.load(Ordering::SeqCst),
            "worker exceeding available reservation budget must be rejected before Phase 2 disk writes"
        );
        assert!(
            dir_tree_bytes(root).unwrap() <= cap,
            "peak cache-directory occupancy must stay within cap during concurrent staging"
        );

        let _ = release_tx.send(());
        assert!(matches!(
            worker_a.join().unwrap(),
            StagePackOutcome::Staged(_)
        ));
        let (reserved_after_ok, dirs_after_ok, _) = staging_reservation_snapshot(root);
        assert_eq!(reserved_after_ok, 0);
        assert!(dirs_after_ok.is_empty());

        // Cancellation during before_stage_write must abort cleanly and release the reservation.
        let abort_tmp = tempfile::TempDir::new().unwrap();
        let abort_root = abort_tmp.path();
        let abort_allow = Arc::new(AtomicBool::new(true));
        let abort_allow_hook = Arc::clone(&abort_allow);
        let abort_outcome = ensure_staged_pack_dir_with_limit_if_with_hooks(
            abort_root,
            "tenant-res-abort",
            &archive_b,
            cap,
            &move || abort_allow.load(Ordering::SeqCst),
            StageHooks {
                during_verify: Some(|| {}),
                before_stage_write: Some(move || {
                    abort_allow_hook.store(false, Ordering::SeqCst);
                }),
                after_stage_before_lock: Some(|| {}),
                before_rename: Some(|| {}),
            },
        );
        assert_eq!(abort_outcome, StagePackOutcome::AbortedByFence);
        let (reserved_after_abort, dirs_after_abort, _) = staging_reservation_snapshot(abort_root);
        assert_eq!(reserved_after_abort, 0);
        assert!(dirs_after_abort.is_empty());
        assert!(
            !std::fs::read_dir(abort_root)
                .unwrap()
                .flatten()
                .any(|e| is_staging_dir_name(&e.file_name())),
            "aborted staging must not leave .staging-* directories behind"
        );

        // Failed Phase 3 rename must release the reservation and remove `.staging-*`.
        #[cfg(unix)]
        {
            let fail_tmp = tempfile::TempDir::new().unwrap();
            let fail_root = fail_tmp.path();
            let mut fail_files: Vec<&TextFile> = archive_b.files.iter().collect();
            fail_files.sort_by(|a, b| a.name.cmp(&b.name));
            let (fail_sha, _) = archive_pack_digest(&fail_files, archive_b.format_version);
            let fail_tenant_dir = tenant_lexical_dir(fail_root, "tenant-res-rename-fail");
            let fail_pack_dir = fail_tenant_dir.join(&fail_sha);
            let fail_missing_target = fail_root.join("missing-symlink-target");
            let fail_outcome = ensure_staged_pack_dir_with_limit_if_with_hooks(
                fail_root,
                "tenant-res-rename-fail",
                &archive_b,
                cap,
                &|| true,
                StageHooks {
                    during_verify: Some(|| {}),
                    before_stage_write: Some(|| {}),
                    after_stage_before_lock: Some(|| {}),
                    before_rename: Some(move || {
                        std::fs::create_dir_all(&fail_tenant_dir).unwrap();
                        std::os::unix::fs::symlink(&fail_missing_target, &fail_pack_dir).unwrap();
                    }),
                },
            );
            assert_eq!(fail_outcome, StagePackOutcome::SkippedBudgetOrIo);
            let (reserved_after_fail, dirs_after_fail, _) = staging_reservation_snapshot(fail_root);
            assert_eq!(reserved_after_fail, 0);
            assert!(dirs_after_fail.is_empty());
            assert!(
                !std::fs::read_dir(fail_root)
                    .unwrap()
                    .flatten()
                    .any(|e| is_staging_dir_name(&e.file_name())),
                "failed rename must clean up `.staging-*` directories"
            );
        }

        // Unowned fresh `.staging-*` directories must also be charged toward cache-directory budget.
        let unowned_staging = root.join(".staging-abandoned-999");
        std::fs::create_dir_all(&unowned_staging).unwrap();
        std::fs::write(unowned_staging.join("blob.bin"), vec![b'u'; 4096]).unwrap();
        assert_eq!(
            ensure_staged_pack_dir_with_limit_if(root, "tenant-res-c", &archive_b, cap, &|| true,),
            StagePackOutcome::SkippedBudgetOrIo,
            "unowned fresh `.staging-*` directory must count against cache-directory budget"
        );
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn relative_cache_root_tracks_staging_reservations_without_double_charging() {
        let tmp = tempfile::TempDir::new().unwrap();
        let cwd = std::env::current_dir().unwrap();
        let canonical_cwd = std::fs::canonicalize(&cwd).unwrap();
        let canonical_target = std::fs::canonicalize(tmp.path()).unwrap();

        let mut rel_root = PathBuf::new();
        for comp in canonical_cwd.components() {
            if matches!(comp, std::path::Component::Normal(_)) {
                rel_root.push("..");
            }
        }
        for comp in canonical_target.components() {
            if let std::path::Component::Normal(part) = comp {
                rel_root.push(part);
            }
        }
        assert!(!rel_root.is_absolute());
        assert_eq!(
            normalize_lexical_cache_root(&rel_root).unwrap(),
            normalize_lexical_cache_root(tmp.path()).unwrap()
        );

        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'r'; 4096],
            }],
        };
        // Fits exactly one ~4450-byte pack, fails in Phase 3 if double-charged.
        let cap = 5600u64;
        let staged = ensure_staged_pack_dir_with_limit(&rel_root, "tenant-rel", &archive, cap)
            .expect("relative cache root must not double-charge own reservation");
        assert!(staged.exists());
        let (reserved, active_names, _) = staging_reservation_snapshot(&rel_root);
        assert_eq!(reserved, 0);
        assert!(active_names.is_empty());
    }

    #[cfg(all(feature = "lexical-search", unix))]
    #[test]
    fn failed_pack_open_cleanup_preserves_replacement_pack() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'p'; 512],
            }],
        };

        let StagePackOutcome::Staged(first) = ensure_staged_pack_dir_with_limit_if(
            root,
            "tenant-replace",
            &archive,
            64 * 1024,
            &|| true,
        ) else {
            panic!("expected initial pack staging to succeed");
        };
        assert!(first.pinned_dir.is_some());
        let stale_identity = first.pinned_dir.as_ref().unwrap().identity;
        let pack_path = first.path.clone();

        // While `first` holds an open directory handle (`pinned_dir`), remove and recreate
        // `pack_path`; Unix guarantees the new replacement directory gets a distinct (dev, ino).
        std::fs::remove_dir_all(&pack_path).unwrap();
        std::fs::create_dir_all(&pack_path).unwrap();
        std::fs::write(pack_path.join("replacement.bin"), b"fresh-pack").unwrap();
        let replacement_id = dir_identity(&pack_path);
        assert!(replacement_id.is_some());
        assert_ne!(replacement_id, Some(stale_identity));

        // Stale pinned identity from failed open must NOT remove the newer replacement pack.
        detach_failed_pack_if_unchanged(root, first);
        assert!(
            pack_path.exists() && dir_identity(&pack_path) == replacement_id,
            "failed open with stale pinned identity must preserve valid replacement pack"
        );

        // Matching pinned identity must detach and remove the directory cleanly.
        let matching = StagedPack {
            path: pack_path.clone(),
            pinned_dir: pin_pack_dir(&pack_path),
        };
        assert!(matching.pinned_dir.is_some());
        detach_failed_pack_if_unchanged(root, matching);
        assert!(
            !pack_path.exists(),
            "failed open with matching pinned identity must detach and remove broken pack"
        );
    }

    #[cfg(all(feature = "lexical-search", unix))]
    #[test]
    fn corrupt_verification_cleanup_preserves_replacement_pack() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path();
        let backup_tmp = tempfile::TempDir::new().unwrap();
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'p'; 512],
            }],
        };

        let backup_pack = ensure_staged_pack_dir_with_limit(
            backup_tmp.path(),
            "tenant-verify-replace",
            &archive,
            64 * 1024,
        )
        .unwrap();
        let StagePackOutcome::Staged(initial) = ensure_staged_pack_dir_with_limit_if(
            root,
            "tenant-verify-replace",
            &archive,
            64 * 1024,
            &|| true,
        ) else {
            panic!("expected initial pack staging to succeed");
        };
        let pack_path = initial.path.clone();
        let initial_id = initial.pinned_dir.as_ref().unwrap().identity;
        drop(initial);

        // 1. Direct verification failure cleanup must skip detach when `pack_path` is replaced
        //    during `during_verify` while the stale `PinnedPackDir` handle remains open.
        let mut sorted_files: Vec<&TextFile> = archive.files.iter().collect();
        sorted_files.sort_by(|a, b| a.name.cmp(&b.name));
        let (pack_sha256, file_digests) =
            archive_pack_digest(&sorted_files, archive.format_version);
        let stale_target = capture_verify_pack_target(&pack_path).unwrap();
        let replace_path = pack_path.clone();
        let mut no_hook = Some(|| {});
        let mut replaced_id_during_fail = None;
        let verify_res = verify_or_detach_existing_pack(
            VerifyExistingPackParams {
                cache_dir: root,
                pack_dir: &pack_path,
                file_digests: &file_digests,
                pack_sha256: &pack_sha256,
                pack_bytes: 1024,
                max_total_bytes: 64 * 1024,
                should_stage: &|| true,
            },
            stale_target,
            || {
                std::fs::remove_dir_all(&replace_path).unwrap();
                std::fs::create_dir_all(&replace_path).unwrap();
                std::fs::write(replace_path.join("replacement-only.bin"), b"fresh").unwrap();
                replaced_id_during_fail = dir_identity(&replace_path);
            },
            &mut no_hook,
        );
        assert!(verify_res.is_none());
        assert_ne!(replaced_id_during_fail, Some(initial_id));
        assert!(
            pack_path.exists()
                && dir_identity(&pack_path) == replaced_id_during_fail
                && pack_path.join("replacement-only.bin").exists(),
            "stale failed verification cleanup must not detach replacement directory"
        );

        // 2. End-to-end Phase 1 verification with concurrent valid replacement succeeds cleanly.
        std::fs::remove_dir_all(&pack_path).unwrap();
        std::fs::create_dir_all(&pack_path).unwrap();
        for entry in std::fs::read_dir(&backup_pack).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), pack_path.join(entry.file_name())).unwrap();
        }
        std::fs::write(pack_path.join("seg.idx"), vec![b'z'; 512]).unwrap();
        let old_id = dir_identity(&pack_path).unwrap();
        let swap_path = pack_path.clone();
        let swap_src = backup_pack.clone();
        let mut expected_replacement_id = None;
        let outcome = ensure_staged_pack_dir_with_limit_if_with_hooks(
            root,
            "tenant-verify-replace",
            &archive,
            64 * 1024,
            &|| true,
            StageHooks {
                during_verify: Some(|| {
                    std::fs::remove_dir_all(&swap_path).unwrap();
                    std::fs::rename(&swap_src, &swap_path).unwrap();
                    expected_replacement_id = dir_identity(&swap_path);
                }),
                before_stage_write: Some(|| {}),
                after_stage_before_lock: Some(|| {}),
                before_rename: Some(|| {}),
            },
        );
        assert_ne!(expected_replacement_id, Some(old_id));
        let StagePackOutcome::Staged(staged) = outcome else {
            panic!("expected staging to succeed with replacement directory, got {outcome:?}");
        };
        assert_eq!(staged.path, pack_path);
        assert_eq!(
            staged.pinned_dir.as_ref().map(|p| p.identity),
            expected_replacement_id
        );
        assert_eq!(dir_identity(&pack_path), expected_replacement_id);
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn lexical_staging_reconciles_cancellation_after_rename_without_removing_replacement() {
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "seg.idx".into(),
                bytes: vec![b'q'; 512],
            }],
        };
        let mut sorted_files: Vec<&TextFile> = archive.files.iter().collect();
        sorted_files.sort_by(|a, b| a.name.cmp(&b.name));
        let (pack_sha256, _) = archive_pack_digest(&sorted_files, archive.format_version);

        // Subcase A0: cancellation lands immediately after tenant directory creation before rename.
        let tmp_created = tempfile::TempDir::new().unwrap();
        let allow_created = std::sync::atomic::AtomicBool::new(true);
        let outcome_created = ensure_staged_pack_dir_with_limit_if_with_all_hooks(
            tmp_created.path(),
            "tenant-cancel-create-dir",
            &archive,
            64 * 1024,
            &|| allow_created.load(std::sync::atomic::Ordering::Acquire),
            StageHooks {
                during_verify: None::<fn()>,
                before_stage_write: None::<fn()>,
                after_stage_before_lock: None::<fn()>,
                before_rename: None::<fn()>,
            },
            PostRenameHooks {
                after_create_dir: Some(Box::new(|| {
                    allow_created.store(false, std::sync::atomic::Ordering::Release);
                })),
                after_rename_locked: None,
                after_rename_unlocked: None,
            },
        );
        assert_eq!(outcome_created, StagePackOutcome::AbortedByFence);
        let created_tenant_dir = tenant_lexical_dir(tmp_created.path(), "tenant-cancel-create-dir");
        assert!(
            !created_tenant_dir.join(&pack_sha256).exists(),
            "pack cancelled after create_dir_all before rename must never be staged"
        );
        assert!(
            !created_tenant_dir.exists(),
            "empty tenant dir must be removed when cancelled right after create_dir_all"
        );

        // Subcase A: cancellation lands right after rename while LEXICAL_CACHE_LOCK is still held.
        let tmp_locked = tempfile::TempDir::new().unwrap();
        let allow_locked = std::sync::atomic::AtomicBool::new(true);
        let outcome_locked = ensure_staged_pack_dir_with_limit_if_with_all_hooks(
            tmp_locked.path(),
            "tenant-cancel-locked",
            &archive,
            64 * 1024,
            &|| allow_locked.load(std::sync::atomic::Ordering::Acquire),
            StageHooks {
                during_verify: None::<fn()>,
                before_stage_write: None::<fn()>,
                after_stage_before_lock: None::<fn()>,
                before_rename: None::<fn()>,
            },
            PostRenameHooks {
                after_create_dir: None,
                after_rename_locked: Some(Box::new(|| {
                    allow_locked.store(false, std::sync::atomic::Ordering::Release);
                })),
                after_rename_unlocked: None,
            },
        );
        assert_eq!(outcome_locked, StagePackOutcome::AbortedByFence);
        #[cfg(unix)]
        {
            let locked_tenant_dir = tenant_lexical_dir(tmp_locked.path(), "tenant-cancel-locked");
            let locked_pack_dir = locked_tenant_dir.join(&pack_sha256);
            assert!(
                !locked_pack_dir.exists(),
                "pack cancelled right after locked rename must be detached and removed"
            );
            assert!(
                !locked_tenant_dir.exists(),
                "empty tenant dir must also be cleaned after locked post-rename cancellation"
            );
        }

        // Subcase B (Unix): cancellation lands after rename unlocks while original pack is still present.
        #[cfg(unix)]
        {
            let tmp_orig_unlocked = tempfile::TempDir::new().unwrap();
            let allow_orig_unlocked = std::sync::atomic::AtomicBool::new(true);
            let outcome_orig_unlocked = ensure_staged_pack_dir_with_limit_if_with_all_hooks(
                tmp_orig_unlocked.path(),
                "tenant-cancel-orig-unlocked",
                &archive,
                64 * 1024,
                &|| allow_orig_unlocked.load(std::sync::atomic::Ordering::Acquire),
                StageHooks {
                    during_verify: None::<fn()>,
                    before_stage_write: None::<fn()>,
                    after_stage_before_lock: None::<fn()>,
                    before_rename: None::<fn()>,
                },
                PostRenameHooks {
                    after_create_dir: None,
                    after_rename_locked: None,
                    after_rename_unlocked: Some(Box::new(|_pack_path| {
                        allow_orig_unlocked.store(false, std::sync::atomic::Ordering::Release);
                    })),
                },
            );
            assert_eq!(outcome_orig_unlocked, StagePackOutcome::AbortedByFence);
            let orig_tenant_dir =
                tenant_lexical_dir(tmp_orig_unlocked.path(), "tenant-cancel-orig-unlocked");
            assert!(
                !orig_tenant_dir.join(&pack_sha256).exists(),
                "original pack cancelled after rename unlock must be detached and removed"
            );
            assert!(
                !orig_tenant_dir.exists(),
                "empty tenant dir must be removed after unlocked post-rename cancellation"
            );
        }

        // Subcase C (Unix): cancellation lands after rename unlocks, after another pack replaces the path.
        #[cfg(unix)]
        {
            let tmp_unlocked = tempfile::TempDir::new().unwrap();
            let allow_unlocked = std::sync::atomic::AtomicBool::new(true);
            let mut replacement_id = None;
            let outcome_unlocked = ensure_staged_pack_dir_with_limit_if_with_all_hooks(
                tmp_unlocked.path(),
                "tenant-cancel-unlocked",
                &archive,
                64 * 1024,
                &|| allow_unlocked.load(std::sync::atomic::Ordering::Acquire),
                StageHooks {
                    during_verify: None::<fn()>,
                    before_stage_write: None::<fn()>,
                    after_stage_before_lock: None::<fn()>,
                    before_rename: None::<fn()>,
                },
                PostRenameHooks {
                    after_create_dir: None,
                    after_rename_locked: None,
                    after_rename_unlocked: Some(Box::new(|pack_path| {
                        std::fs::remove_dir_all(pack_path).unwrap();
                        std::fs::create_dir_all(pack_path).unwrap();
                        std::fs::write(pack_path.join("replacement.bin"), b"keep-me").unwrap();
                        replacement_id = dir_identity(pack_path);
                        allow_unlocked.store(false, std::sync::atomic::Ordering::Release);
                    })),
                },
            );
            assert_eq!(outcome_unlocked, StagePackOutcome::AbortedByFence);
            let unlocked_pack_dir =
                tenant_lexical_dir(tmp_unlocked.path(), "tenant-cancel-unlocked")
                    .join(&pack_sha256);
            assert!(replacement_id.is_some());
            assert_eq!(dir_identity(&unlocked_pack_dir), replacement_id);
            assert_eq!(
                std::fs::read(unlocked_pack_dir.join("replacement.bin")).unwrap(),
                b"keep-me",
                "post-rename cancellation cleanup must never remove a replacement pack"
            );
        }
    }
}
