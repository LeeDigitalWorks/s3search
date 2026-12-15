//! Bounded secret reads under an operator-controlled, descriptor-pinned mount.
use crate::{Error, Result};
use std::path::Path;
use zeroize::Zeroizing;

fn invalid() -> Error {
    Error::Invalid("unsafe or unavailable private secret projection".into())
}

#[cfg(unix)]
mod unix {
    use super::*;
    use std::{
        ffi::{CStr, CString},
        fs::{File, OpenOptions},
        io::{self, Read},
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::fs::{MetadataExt, OpenOptionsExt},
        },
        sync::Arc,
    };

    #[derive(Clone)]
    pub(crate) struct ProjectedSecretRoot(Arc<File>);

    #[cfg(target_os = "linux")]
    fn read_only_mount(file: &File) -> bool {
        let mut status = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: fstatvfs initializes status on success for the live descriptor.
        let success = unsafe { libc::fstatvfs(file.as_raw_fd(), status.as_mut_ptr()) } == 0;
        success && unsafe { status.assume_init() }.f_flag & libc::ST_RDONLY != 0
    }

    #[cfg(not(target_os = "linux"))]
    fn read_only_mount(_: &File) -> bool {
        false
    }

    fn trusted_directory(file: &File) -> Result<()> {
        let metadata = file.metadata().map_err(|_| invalid())?;
        // SAFETY: both calls take no arguments and read process credentials.
        let (uid, gid) = unsafe { (libc::geteuid(), libc::getegid()) };
        // Kubelet mounts the root as read-only even when its tmpfs directory
        // mode is 03777. Require kernel mount flags in that case.
        let writable = metadata.mode() & 0o022 != 0;
        let trusted_projection =
            metadata.uid() == 0 && metadata.gid() == gid && read_only_mount(file);
        if !metadata.is_dir()
            || (metadata.uid() != 0 && metadata.uid() != uid)
            || (writable && !trusted_projection)
        {
            return Err(invalid());
        }
        Ok(())
    }

    fn open_at(dir: &File, name: &CStr, extra_flags: libc::c_int) -> io::Result<File> {
        // SAFETY: the root descriptor and NUL-terminated name remain live for openat.
        let fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY
                    | libc::O_CLOEXEC
                    | libc::O_NOFOLLOW
                    | libc::O_NONBLOCK
                    | extra_flags,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: openat returned an owned descriptor that no other File owns.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    fn read_link_at(dir: &File, name: &CStr) -> Result<Vec<u8>> {
        let mut target = [0u8; 512];
        // SAFETY: both arguments stay live and readlinkat writes at most target.len() bytes.
        let length = unsafe {
            libc::readlinkat(
                dir.as_raw_fd(),
                name.as_ptr(),
                target.as_mut_ptr().cast(),
                target.len(),
            )
        };
        if length < 0 || length as usize >= target.len() {
            return Err(invalid());
        }
        Ok(target[..length as usize].to_vec())
    }

    #[derive(Clone, Copy)]
    pub(crate) enum BoundedReadError {
        LimitExceeded,
        Io,
    }

    pub(crate) fn read_bounded_file(
        mut file: File,
        expected_len: u64,
        limit: usize,
    ) -> std::result::Result<Zeroizing<Vec<u8>>, BoundedReadError> {
        if expected_len > limit as u64 {
            return Err(BoundedReadError::LimitExceeded);
        }
        // Preallocate from metadata.len() (+1 byte to observe EOF in a single pass
        // without std::io::Read::read_to_end growing and leaving unzeroized copies).
        let max_buf = limit.saturating_add(1);
        let prealloc = usize::try_from(expected_len)
            .unwrap_or(limit)
            .saturating_add(1)
            .min(max_buf);
        let mut bytes = Zeroizing::new(Vec::with_capacity(prealloc));
        bytes.resize(prealloc, 0);
        let mut total = 0usize;
        loop {
            if total == bytes.len() {
                if total > limit || bytes.len() >= max_buf {
                    return Err(BoundedReadError::LimitExceeded);
                }
                // File grew concurrently after fstat; copy into a fresh Zeroizing
                // buffer so the previous buffer is zeroized before deallocation.
                let next_cap = bytes.len().saturating_mul(2).min(max_buf);
                let mut grown = Zeroizing::new(Vec::with_capacity(next_cap));
                grown.resize(next_cap, 0);
                grown[..total].copy_from_slice(&bytes[..total]);
                bytes = grown;
            }
            match file.read(&mut bytes[total..]) {
                Ok(0) => break,
                Ok(n) => {
                    total += n;
                    if total > limit {
                        return Err(BoundedReadError::LimitExceeded);
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(BoundedReadError::Io),
            }
        }
        bytes.truncate(total);
        Ok(bytes)
    }

    fn read_checked(file: File, limit: usize) -> Result<Zeroizing<Vec<u8>>> {
        let metadata = file.metadata().map_err(|_| invalid())?;
        // SAFETY: both calls take no arguments and read process credentials.
        let (uid, gid) = unsafe { (libc::geteuid(), libc::getegid()) };
        let mode = metadata.mode() & 0o7777;
        let private = metadata.uid() == uid && matches!(mode, 0o400 | 0o600);
        let projected = (metadata.uid() == 0 || metadata.uid() == uid)
            && metadata.gid() == gid
            && mode == 0o440;
        if !metadata.is_file() || (!private && !projected) || metadata.len() > limit as u64 {
            return Err(invalid());
        }
        read_bounded_file(file, metadata.len(), limit).map_err(|_| invalid())
    }

    fn read_projection(root: &File, name: &CStr, limit: usize) -> Result<Zeroizing<Vec<u8>>> {
        let target = read_link_at(root, name)?;
        if target.strip_prefix(b"..data/") != Some(name.to_bytes()) {
            return Err(invalid());
        }
        let version = read_link_at(root, c"..data")?;
        let suffix = version.strip_prefix(b"..").ok_or_else(invalid)?;
        if !suffix.first().is_some_and(u8::is_ascii_digit)
            || !suffix
                .iter()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'_' | b'.'))
        {
            return Err(invalid());
        }
        let version = CString::new(version).map_err(|_| invalid())?;
        let directory = open_at(root, &version, libc::O_DIRECTORY).map_err(|_| invalid())?;
        trusted_directory(&directory)?;
        let file = open_at(&directory, name, 0).map_err(|_| invalid())?;
        read_checked(file, limit)
    }

    impl ProjectedSecretRoot {
        pub(crate) fn open(path: &Path) -> Result<Self> {
            if !path.is_absolute() {
                return Err(invalid());
            }
            let directory = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(path)
                .map_err(|_| invalid())?;
            trusted_directory(&directory)?;
            Ok(Self(Arc::new(directory)))
        }

        pub(crate) async fn read(
            &self,
            filename: &str,
            limit: usize,
        ) -> Result<Zeroizing<Vec<u8>>> {
            if filename.is_empty()
                || filename.len() > 255
                || filename.starts_with('.')
                || !filename
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
            {
                return Err(invalid());
            }
            let name = CString::new(filename).map_err(|_| invalid())?;
            let root = self.0.clone();
            tokio::task::spawn_blocking(move || match open_at(&root, &name, 0) {
                Ok(file) => read_checked(file, limit),
                Err(error) if error.raw_os_error() == Some(libc::ELOOP) => {
                    read_projection(&root, &name, limit)
                }
                Err(_) => Err(invalid()),
            })
            .await
            .map_err(|_| invalid())?
        }
    }
}

#[cfg(unix)]
pub(crate) use unix::{BoundedReadError, ProjectedSecretRoot, read_bounded_file};

#[cfg(not(unix))]
#[derive(Clone)]
pub(crate) struct ProjectedSecretRoot;

#[cfg(not(unix))]
impl ProjectedSecretRoot {
    pub(crate) fn open(_: &Path) -> Result<Self> {
        Err(invalid())
    }

    pub(crate) async fn read(&self, _: &str, _: usize) -> Result<Zeroizing<Vec<u8>>> {
        Err(invalid())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{
        fs,
        os::unix::fs::{PermissionsExt, symlink},
    };

    #[tokio::test]
    async fn reads_private_files_and_kubernetes_projection_without_escaping_mount() {
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("private"), b"key").unwrap();
        fs::set_permissions(
            root.path().join("private"),
            fs::Permissions::from_mode(0o600),
        )
        .unwrap();
        let version = root.path().join("..2026_11_27_12_01_02.000000000");
        fs::create_dir(&version).unwrap();
        let projected = version.join("projected");
        fs::write(&projected, b"profile").unwrap();
        fs::set_permissions(&projected, fs::Permissions::from_mode(0o440)).unwrap();
        symlink(version.file_name().unwrap(), root.path().join("..data")).unwrap();
        symlink("..data/projected", root.path().join("projected")).unwrap();
        symlink("private", root.path().join("alias")).unwrap();

        let reader = ProjectedSecretRoot::open(root.path()).unwrap();
        assert_eq!(&**reader.read("private", 4).await.unwrap(), b"key");
        assert_eq!(&**reader.read("projected", 7).await.unwrap(), b"profile");
        assert!(reader.read("projected", 6).await.is_err());
        assert!(reader.read("alias", 4).await.is_err());
        assert!(reader.read("../private", 4).await.is_err());

        let next = root.path().join("..2026_11_27_12_01_03.000000000");
        fs::create_dir(&next).unwrap();
        let replacement = next.join("projected");
        fs::write(&replacement, b"rotated").unwrap();
        fs::set_permissions(&replacement, fs::Permissions::from_mode(0o440)).unwrap();
        symlink(next.file_name().unwrap(), root.path().join("..data_tmp")).unwrap();
        fs::rename(root.path().join("..data_tmp"), root.path().join("..data")).unwrap();
        assert_eq!(&**reader.read("projected", 7).await.unwrap(), b"rotated");

        fs::remove_file(root.path().join("..data")).unwrap();
        symlink(&version, root.path().join("..data")).unwrap();
        assert!(reader.read("projected", 7).await.is_err());
        fs::set_permissions(
            root.path().join("private"),
            fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        assert!(reader.read("private", 4).await.is_err());
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o777)).unwrap();
        assert!(ProjectedSecretRoot::open(root.path()).is_err());
    }

    #[tokio::test]
    async fn read_checked_preallocates_without_reallocation_and_rejects_oversize() {
        let root = tempfile::tempdir().unwrap();
        for (name, bytes) in [("empty", Vec::new()), ("exact", vec![0x5a; 4096])] {
            let path = root.path().join(name);
            fs::write(&path, &bytes).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        }
        let over_path = root.path().join("over");
        fs::write(&over_path, vec![0x5a; 4097]).unwrap();
        fs::set_permissions(&over_path, fs::Permissions::from_mode(0o600)).unwrap();

        let reader = ProjectedSecretRoot::open(root.path()).unwrap();
        let empty = reader.read("empty", 4096).await.unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.capacity(), 1);

        let exact = reader.read("exact", 4096).await.unwrap();
        assert_eq!(exact.len(), 4096);
        assert_eq!(exact.capacity(), 4097);

        assert!(reader.read("over", 4096).await.is_err());
    }
}
