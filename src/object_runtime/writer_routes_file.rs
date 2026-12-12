//! Load one operator-published assignment snapshot outside request handling.
use crate::{
    Error, Result,
    api::writer_routes::{
        PlacementSnapshot, PlacementSource, PlacementUpdate, WriterMtlsConfig, WriterRoutes,
    },
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    os::unix::fs::{FileTypeExt, PermissionsExt},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixListener,
    sync::watch,
};

/// Read the running API's drain acknowledgement from its private socket.
pub(super) async fn print_status() -> Result<()> {
    let path = super::required("S3SEARCH_WRITER_ROUTES_STATUS_SOCKET")?;
    let read = async {
        let stream = tokio::net::UnixStream::connect(path).await?;
        let mut body = String::new();
        stream.take(1025).read_to_string(&mut body).await?;
        Ok::<_, std::io::Error>(body)
    };
    let body = tokio::time::timeout(Duration::from_secs(2), read)
        .await
        .map_err(|_| Error::Dependency("writer route status timed out".into()))?
        .map_err(|_| Error::Dependency("writer route status unavailable".into()))?;
    if body.len() > 1024 || !body.ends_with('\n') {
        return Err(Error::Dependency("invalid writer route status".into()));
    }
    print!("{body}");
    Ok(())
}

/// A fresh socket connection proves the responding process is still running.
/// The supervisor gives each participant its own private socket directory.
struct StatusSocket {
    listener: UnixListener,
    _lock: File,
    process: uuid::Uuid,
    owner: String,
}

impl StatusSocket {
    fn bind(path: &Path, owner: String) -> Result<Self> {
        if !path.is_absolute() {
            return Err(Error::Invalid(
                "writer route status socket must use an absolute path".into(),
            ));
        }
        let unavailable = |_| Error::Dependency("writer route status socket unavailable".into());
        let mut lock_name = path.as_os_str().to_owned();
        lock_name.push(".lock");
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(lock_name)
            .map_err(unavailable)?;
        lock.try_lock()
            .map_err(|_| Error::Dependency("writer route status socket already owned".into()))?;
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_socket() => {
                std::fs::remove_file(path).map_err(unavailable)?
            }
            Ok(_) => {
                return Err(Error::Invalid(
                    "writer route status path is not a socket".into(),
                ));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(unavailable(err)),
        }
        let listener = UnixListener::bind(path).map_err(unavailable)?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(unavailable)?;
        Ok(Self {
            listener,
            _lock: lock,
            process: uuid::Uuid::new_v4(),
            owner,
        })
    }

    async fn serve(self, applied: watch::Receiver<(u64, String)>) {
        loop {
            let Ok((mut stream, _)) = self.listener.accept().await else {
                tokio::time::sleep(Duration::from_secs(1)).await;
                continue;
            };
            let (revision, digest) = applied.borrow().clone();
            let mut body = serde_json::json!({"process": self.process, "owner": self.owner,
                "revision": revision, "sha256": digest})
            .to_string();
            body.push('\n');
            let _ = tokio::time::timeout(Duration::from_secs(1), stream.write_all(body.as_bytes()))
                .await;
        }
    }
}

pub(super) struct WriterRoutesFile {
    path: PathBuf,
    document: String,
    last_observed: tokio::sync::Mutex<String>,
    status: Option<StatusSocket>,
    applied: watch::Sender<(u64, String)>,
    pub(super) routes: Arc<WriterRoutes>,
}

pub(super) fn default_paused_requests(requests: usize) -> usize {
    if requests <= 1 {
        0
    } else {
        (requests / 4).max(1)
    }
}

pub(super) fn paused_requests_limit(requests: usize) -> Result<usize> {
    super::integer(
        "S3SEARCH_WRITER_PAUSED_REQUESTS",
        0..=requests,
        default_paused_requests(requests),
    )
}

impl WriterRoutesFile {
    #[allow(dead_code)]
    pub(super) async fn open(path: PathBuf, requests: usize) -> Result<Self> {
        Self::open_with_mtls(path, requests, None).await
    }

    pub(super) async fn open_with_mtls(
        path: PathBuf,
        requests: usize,
        mtls: Option<WriterMtlsConfig>,
    ) -> Result<Self> {
        let document = Self::read(&path).await?;
        let limit = paused_requests_limit(requests)?;
        let snapshot = PlacementSnapshot::from_json(&document)?;
        let revision = snapshot.revision;
        let routes = Arc::new(WriterRoutes::from_placement(snapshot, limit, mtls)?);
        let applied = watch::channel((
            revision,
            s3v_format::encode_hex_lower(&Sha256::digest(document.as_bytes())),
        ))
        .0;
        let status = match super::optional("S3SEARCH_WRITER_ROUTES_STATUS_SOCKET")? {
            Some(path) => Some(StatusSocket::bind(
                Path::new(&path),
                super::required("S3SEARCH_API_WRITER_OWNER")?,
            )?),
            None => None,
        };
        Ok(Self {
            path,
            applied,
            status,
            last_observed: tokio::sync::Mutex::new(document.clone()),
            document,
            routes,
        })
    }

    async fn read(path: &std::path::Path) -> Result<String> {
        let unreadable = |_| Error::Dependency("unable to read writer routes file".into());
        let file = tokio::fs::File::open(path).await.map_err(unreadable)?;
        if !file.metadata().await.map_err(unreadable)?.is_file() {
            return Err(Error::Invalid(
                "writer routes must be a regular file".into(),
            ));
        }
        let mut doc = String::new();
        file.take(1024 * 1024 + 1)
            .read_to_string(&mut doc)
            .await
            .map_err(unreadable)?;
        if doc.len() > 1024 * 1024 {
            return Err(Error::Invalid("writer route document exceeds 1 MiB".into()));
        }
        Ok(doc)
    }

    async fn refresh(&mut self) -> Result<()> {
        let doc = Self::read(&self.path).await?;
        if doc != self.document {
            let started = std::time::Instant::now();
            let snapshot = PlacementSnapshot::from_json(&doc)?;
            let revision = self
                .routes
                .apply_placement_update(PlacementUpdate::Snapshot(snapshot))
                .await?;
            crate::observability::emit_operational_log(
                "info",
                "writer_routes_applied",
                "writer routes applied",
                serde_json::json!({
                    "revision": revision,
                    "drain_us": started.elapsed().as_micros(),
                }),
            );
            self.applied.send_replace((
                revision,
                s3v_format::encode_hex_lower(&Sha256::digest(doc.as_bytes())),
            ));
            *self.last_observed.get_mut() = doc.clone();
            self.document = doc;
        }
        Ok(())
    }

    pub(super) async fn watch(mut self) {
        if let Some(status) = self.status.take() {
            let applied = self.applied.subscribe();
            tokio::join!(self.reload_loop(), status.serve(applied));
        } else {
            self.reload_loop().await;
        }
    }

    async fn reload_loop(&mut self) {
        let mut failed = false;
        #[cfg(target_os = "linux")]
        let mut events = self
            .path
            .parent()
            .and_then(|dir| projection_events(dir).ok());
        loop {
            wait_for_change(
                #[cfg(target_os = "linux")]
                &mut events,
            )
            .await;
            match self.refresh().await {
                Err(_) if !failed => {
                    eprintln!("writer route reload failed; retaining the last accepted revision");
                    failed = true;
                }
                Ok(()) if failed => {
                    eprintln!("writer route file is valid again");
                    failed = false;
                }
                _ => {}
            }
        }
    }
}

#[async_trait::async_trait]
impl PlacementSource for WriterRoutesFile {
    async fn snapshot(&self) -> Result<PlacementUpdate> {
        let doc = Self::read(&self.path).await?;
        Ok(PlacementUpdate::Snapshot(PlacementSnapshot::from_json(
            &doc,
        )?))
    }

    async fn next_update(&self) -> Result<Option<PlacementUpdate>> {
        #[cfg(target_os = "linux")]
        let mut events = self
            .path
            .parent()
            .and_then(|dir| projection_events(dir).ok());
        loop {
            wait_for_change(
                #[cfg(target_os = "linux")]
                &mut events,
            )
            .await;
            let doc = Self::read(&self.path).await?;
            let mut last = self.last_observed.lock().await;
            if doc != *last {
                let snapshot = PlacementSnapshot::from_json(&doc)?;
                *last = doc;
                return Ok(Some(PlacementUpdate::Snapshot(snapshot)));
            }
        }
    }
}

async fn wait_for_change(
    #[cfg(target_os = "linux")] events: &mut Option<tokio::io::unix::AsyncFd<std::os::fd::OwnedFd>>,
) {
    #[cfg(target_os = "linux")]
    if let Some(fd) = events {
        // Kubelet swaps the ..data symlink in the parent directory.
        // Keep polling as a backstop for missed events and replaced mounts.
        if let Ok(Err(_)) =
            tokio::time::timeout(Duration::from_secs(1), projection_changed(fd)).await
        {
            *events = None;
        }
    } else {
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    #[cfg(not(target_os = "linux"))]
    tokio::time::sleep(Duration::from_secs(1)).await;
}

#[cfg(target_os = "linux")]
fn projection_events(
    dir: &Path,
) -> std::io::Result<tokio::io::unix::AsyncFd<std::os::fd::OwnedFd>> {
    use rustix::fs::inotify::{self, CreateFlags, WatchFlags};
    let fd = inotify::init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC)?;
    inotify::add_watch(&fd, dir, WatchFlags::MOVED_TO | WatchFlags::CLOSE_WRITE)?;
    // SAFETY: `fd` is a valid, freshly initialized `OwnedFd` whose ownership is
    // transferred exclusively to `AsyncFd`, so it remains open and refers to the
    // same inotify instance for the entire lifetime of the registration.
    unsafe { tokio::io::unix::AsyncFd::register(fd) }.map_err(Into::into)
}

#[cfg(target_os = "linux")]
async fn projection_changed(
    fd: &tokio::io::unix::AsyncFd<std::os::fd::OwnedFd>,
) -> std::io::Result<()> {
    fd.async_io(tokio::io::Interest::READABLE, |fd| {
        let mut buf = [0u8; 4096];
        rustix::io::read(fd, &mut buf[..])
            .map(|_| ())
            .map_err(Into::into)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn wakes_on_projected_volume_symlink_swap() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        for (version, contents) in [("v1", "first"), ("v2", "second")] {
            let destination = dir.path().join(version);
            std::fs::create_dir(&destination).unwrap();
            std::fs::write(destination.join("routes.json"), contents).unwrap();
        }
        symlink("v1", dir.path().join("..data")).unwrap();
        symlink("..data/routes.json", dir.path().join("routes.json")).unwrap();
        symlink("v2", dir.path().join("..next")).unwrap();
        let events = projection_events(dir.path()).unwrap();
        std::fs::rename(dir.path().join("..next"), dir.path().join("..data")).unwrap();
        tokio::time::timeout(Duration::from_secs(1), projection_changed(&events))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            WriterRoutesFile::read(&dir.path().join("routes.json"))
                .await
                .unwrap(),
            "second"
        );
    }

    #[tokio::test]
    async fn status_socket_reports_live_incarnation_and_applied_bytes() {
        async fn read(path: &Path) -> serde_json::Value {
            let mut stream = tokio::net::UnixStream::connect(path).await.unwrap();
            let mut body = String::new();
            stream.read_to_string(&mut body).await.unwrap();
            serde_json::from_str(&body).unwrap()
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("status.sock");
        let (tx, rx) = watch::channel((1, "first".to_owned()));
        let socket = StatusSocket::bind(&path, "writer-a".into()).unwrap();
        assert!(StatusSocket::bind(&path, "writer-a".into()).is_err());
        let task = tokio::spawn(socket.serve(rx));
        let before = read(&path).await;
        assert_eq!(before["owner"], "writer-a");
        tx.send_replace((2, "second".into()));
        let after = read(&path).await;
        assert_eq!(after["process"], before["process"]);
        assert_eq!(after["sha256"], "second");
        task.abort();
        assert!(task.await.is_err());
        let replacement = StatusSocket::bind(&path, "writer-a".into()).unwrap();
        assert_ne!(
            replacement.process.to_string(),
            before["process"].as_str().unwrap()
        );
    }

    #[tokio::test]
    async fn reload_preserves_prior_revision_across_partial_and_stale_updates() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("routes.json");
        let initial = r#"{"revision":1,"assignments":[]}"#;
        tokio::fs::write(&path, initial).await.unwrap();
        let mut file = WriterRoutesFile::open(path.clone(), 16).await.unwrap();
        tokio::fs::write(&path, "{").await.unwrap();
        assert!(file.refresh().await.is_err());
        let next = initial.replace(":1", ":2");
        tokio::fs::write(&path, &next).await.unwrap();
        file.refresh().await.unwrap();
        tokio::fs::write(&path, initial).await.unwrap();
        assert!(file.refresh().await.is_err());
        assert_eq!(file.document, next);
    }

    #[tokio::test(start_paused = true)]
    async fn placement_source_reads_initial_snapshot_and_observes_next_file_revision() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("routes.json");
        let doc_1 = r#"{"revision":1,"assignments":[]}"#;
        let doc_2 = r#"{"revision":2,"assignments":[]}"#;
        tokio::fs::write(&path, doc_1).await.unwrap();
        let file = WriterRoutesFile::open(path.clone(), 16).await.unwrap();
        let mirror = WriterRoutes::empty_with_mtls(4, None).unwrap();

        assert_eq!(mirror.sync_from(&file).await.unwrap(), 1);
        tokio::fs::write(&path, doc_2).await.unwrap();
        assert_eq!(mirror.step_from(&file).await.unwrap(), Some(2));
        assert_eq!(mirror.revision(), 2);
    }
}
