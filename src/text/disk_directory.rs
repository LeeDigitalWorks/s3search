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

/// Remove all staged disk-backed lexical packs owned by `tenant`.
pub(crate) fn purge_tenant_lexical_cache(root: &Path, tenant: &str) {
    let _guard = LEXICAL_CACHE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _ = std::fs::remove_dir_all(tenant_lexical_dir(root, tenant));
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
