//! Local interlock for a planned promotion. Only the operator can write the
//! activation, quiesce and drain markers. The API publishes each proof.
use crate::{Error, Result};
use std::{
    future::Future,
    path::PathBuf,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::time::Instant;

const POLL: Duration = Duration::from_millis(100);

pub(super) struct WriterHandoff {
    root: PathBuf,
}

impl WriterHandoff {
    pub(super) fn new(root: PathBuf) -> Result<Self> {
        if !root.is_absolute() {
            return Err(Error::Invalid(
                "writer handoff directory must be absolute".into(),
            ));
        }
        Ok(Self { root })
    }

    async fn marked(&self, name: &str) -> Result<bool> {
        match tokio::fs::metadata(self.root.join(name)).await {
            Ok(marker) if marker.is_dir() => Ok(true),
            Ok(_) => Err(Error::Dependency("invalid writer handoff marker".into())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(_) => Err(Error::Dependency(
                "writer handoff marker read failed".into(),
            )),
        }
    }

    async fn mark(&self, name: &str) -> Result<()> {
        match tokio::fs::create_dir(self.root.join(name)).await {
            Ok(()) => Ok(()),
            Err(error)
                if error.kind() == std::io::ErrorKind::AlreadyExists
                    && self.marked(name).await? =>
            {
                Ok(())
            }
            Err(_) => Err(Error::Dependency(
                "writer handoff marker write failed".into(),
            )),
        }
    }

    pub(super) async fn reset_active(&self) -> Result<()> {
        // The marker means this process bound its signed listener. A
        // container restart reuses the volume but cannot reuse that proof.
        match tokio::fs::remove_dir(self.root.join("active")).await {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(_) => Err(Error::Dependency(
                "writer active marker reset failed".into(),
            )),
        }
    }

    pub(super) async fn wait_for_activation(&self) -> Result<()> {
        self.mark("protocol-2").await?;
        self.mark("prepared").await?;
        loop {
            // The incumbent owns a quiesce request in its original process.
            // A restart must not begin maintenance or manufacture new proof.
            if self.marked("activate").await?
                && !self.marked("quiesce").await?
                && !self.marked("drain").await?
            {
                return Ok(());
            }
            tokio::time::sleep(POLL).await;
        }
    }

    pub(super) async fn mark_active(&self) -> Result<()> {
        self.mark("active").await
    }

    pub(super) async fn quiesce_then_wait_for_drain(
        &self,
        stop_maintenance: impl Future<Output = Result<()>>,
    ) -> Result<()> {
        loop {
            self.require_no_early_drain().await?;
            if self.marked("quiesce").await? {
                break;
            }
            tokio::time::sleep(POLL).await;
        }
        let started = Instant::now();
        self.observe("writer_maintenance_quiesce_started", started, None);
        let result = stop_maintenance.await;
        self.observe(
            "writer_maintenance_quiesce_finished",
            started,
            Some(result.is_ok()),
        );
        result?;
        self.require_no_early_drain().await?;
        self.mark("maintenance-quiesced").await?;

        while !self.marked("drain").await? {
            tokio::time::sleep(POLL).await;
        }
        Ok(())
    }

    async fn require_no_early_drain(&self) -> Result<()> {
        if self.marked("drain").await? {
            return Err(Error::Dependency(
                "writer drain preceded maintenance proof".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn observe(&self, event: &'static str, started: Instant, success: Option<bool>) {
        let level = if success == Some(false) {
            "warn"
        } else {
            "info"
        };
        crate::observability::emit_operational_log(
            level,
            event,
            event,
            serde_json::json!({
                "api_version": 1,
                "event": event,
                "unix_time_ms": SystemTime::now().duration_since(UNIX_EPOCH)
                    .ok().map(|elapsed| elapsed.as_millis()),
                "elapsed_ms": started.elapsed().as_millis(),
                "ok": success,
            }),
        );
    }

    pub(super) async fn mark_retired(&self) -> Result<()> {
        if !self.marked("maintenance-quiesced").await? || !self.marked("drain").await? {
            return Err(Error::Dependency(
                "writer retirement lacks maintenance or drain proof".into(),
            ));
        }
        self.mark("retired").await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn pending_and_retired_pods_cannot_activate_after_restart() {
        let volume = tempfile::tempdir().unwrap();
        let root = volume.path();
        let handoff = WriterHandoff::new(root.into()).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(250), handoff.wait_for_activation())
                .await
                .is_err()
        );
        assert!(root.join("prepared").is_dir());
        assert!(!root.join("active").exists());
        assert!(handoff.mark_retired().await.is_err());
        tokio::fs::create_dir(root.join("activate")).await.unwrap();
        handoff.wait_for_activation().await.unwrap();
        handoff.mark_active().await.unwrap();
        tokio::fs::create_dir(root.join("quiesce")).await.unwrap();
        let reopened = WriterHandoff::new(root.into()).unwrap();
        reopened.reset_active().await.unwrap();
        assert!(!root.join("active").exists());
        assert!(
            tokio::time::timeout(Duration::from_millis(250), reopened.wait_for_activation())
                .await
                .is_err()
        );
        assert!(!root.join("maintenance-quiesced").exists());
        tokio::fs::create_dir(root.join("drain")).await.unwrap();
        assert!(
            handoff
                .quiesce_then_wait_for_drain(std::future::ready(Ok(())))
                .await
                .is_err()
        );
        assert!(handoff.mark_retired().await.is_err());
        assert!(!root.join("retired").exists());
    }

    #[tokio::test]
    async fn incumbent_accepts_requests_until_maintenance_has_joined() {
        use crate::api::http::ApiServer;
        use std::sync::Arc;
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpStream,
            sync::Notify,
        };

        let volume = tempfile::tempdir().unwrap();
        let root = volume.path();
        let handoff = WriterHandoff::new(root.into()).unwrap();
        tokio::fs::create_dir(root.join("activate")).await.unwrap();
        handoff.wait_for_activation().await.unwrap();
        let server = ApiServer::bind_router(
            "127.0.0.1:0".parse().unwrap(),
            true,
            axum::Router::new().route("/", axum::routing::post(|| async { "accepted" })),
        )
        .await
        .unwrap();
        handoff.mark_active().await.unwrap();

        let entered = Arc::new(Notify::new());
        let finish = Arc::new(Notify::new());
        let stage = {
            let gate = WriterHandoff::new(root.into()).unwrap();
            let entered = entered.clone();
            let finish = finish.clone();
            tokio::spawn(async move {
                gate.quiesce_then_wait_for_drain(async {
                    entered.notify_one();
                    finish.notified().await;
                    Ok(())
                })
                .await
            })
        };
        tokio::fs::create_dir(root.join("quiesce")).await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), entered.notified())
            .await
            .unwrap();
        let mut client = TcpStream::connect(server.local_addr()).await.unwrap();
        client
            .write_all(b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
            .await
            .unwrap();
        let mut response = String::new();
        tokio::time::timeout(Duration::from_secs(2), client.read_to_string(&mut response))
            .await
            .unwrap()
            .unwrap();
        assert!(response.ends_with("accepted"));
        assert!(!root.join("maintenance-quiesced").exists());
        assert!(!stage.is_finished());

        finish.notify_one();
        tokio::time::timeout(Duration::from_secs(2), async {
            while !handoff.marked("maintenance-quiesced").await.unwrap() {
                tokio::time::sleep(POLL).await;
            }
        })
        .await
        .unwrap();
        assert!(!stage.is_finished());
        tokio::fs::create_dir(root.join("drain")).await.unwrap();
        stage.await.unwrap().unwrap();
        server.shutdown_for_handoff().await.unwrap();
        handoff.mark_retired().await.unwrap();

        let reopened = WriterHandoff::new(root.into()).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(250), reopened.wait_for_activation())
                .await
                .is_err()
        );
        assert!(root.join("retired").is_dir());
    }

    #[tokio::test]
    async fn failed_maintenance_does_not_publish_either_proof() {
        let volume = tempfile::tempdir().unwrap();
        let root = volume.path();
        let handoff = WriterHandoff::new(root.into()).unwrap();
        tokio::fs::create_dir(root.join("quiesce")).await.unwrap();
        assert!(
            handoff
                .quiesce_then_wait_for_drain(std::future::ready(Err(Error::Dependency(
                    "test maintenance failure".into(),
                ))))
                .await
                .is_err()
        );
        assert!(!root.join("maintenance-quiesced").exists());
        assert!(!root.join("retired").exists());
    }
}
