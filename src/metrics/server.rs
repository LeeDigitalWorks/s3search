use super::Metrics;
use crate::{Error, Result};
use futures::future::BoxFuture;
use std::{
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{OnceCell, Semaphore, oneshot},
    task::{JoinHandle, JoinSet},
};

const HTTP_CONCURRENCY: usize = 8;
pub(super) const HEADER_LIMIT: usize = 4096;
const HTTP_DEADLINE: Duration = Duration::from_secs(2);
type SharedProbe = Arc<Mutex<Option<Arc<OnceCell<bool>>>>>;

struct ProbeSlotGuard {
    slot: SharedProbe,
    cell: Arc<OnceCell<bool>>,
}

impl Drop for ProbeSlotGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slot.lock()
            && guard
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &self.cell))
        {
            *guard = None;
        }
    }
}

async fn run_readiness_probe(check: Readiness, inflight: &SharedProbe) -> bool {
    let (cell, _leader_guard) = {
        let mut guard = inflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.as_ref() {
            (Arc::clone(existing), None)
        } else {
            let cell = Arc::new(OnceCell::new());
            *guard = Some(Arc::clone(&cell));
            (
                Arc::clone(&cell),
                Some(ProbeSlotGuard {
                    slot: Arc::clone(inflight),
                    cell,
                }),
            )
        }
    };
    let result = tokio::time::timeout(Duration::from_secs(1), async {
        *cell
            .get_or_init(|| async {
                matches!(
                    tokio::time::timeout(Duration::from_secs(1), check()).await,
                    Ok(Ok(()))
                )
            })
            .await
    })
    .await;
    matches!(result, Ok(true))
}

pub struct MetricsServer {
    address: SocketAddr,
    ready: Arc<AtomicBool>,
    draining: Arc<AtomicBool>,
    stop: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}
pub(crate) type Readiness = Arc<dyn Fn() -> BoxFuture<'static, Result<()>> + Send + Sync>;

impl MetricsServer {
    pub async fn bind(address: SocketAddr, metrics: Arc<Metrics>) -> Result<Self> {
        Self::bind_with_readiness(address, metrics, None).await
    }

    pub(crate) async fn bind_with_readiness(
        address: SocketAddr,
        metrics: Arc<Metrics>,
        readiness: Option<Readiness>,
    ) -> Result<Self> {
        Self::bind_with_options(address, metrics, readiness, true).await
    }

    pub(crate) async fn bind_with_options(
        address: SocketAddr,
        metrics: Arc<Metrics>,
        readiness: Option<Readiness>,
        prometheus_enabled: bool,
    ) -> Result<Self> {
        Self::bind_with_options_and_ready(address, metrics, readiness, prometheus_enabled, true)
            .await
    }

    pub(crate) async fn bind_with_options_and_ready(
        address: SocketAddr,
        metrics: Arc<Metrics>,
        readiness: Option<Readiness>,
        prometheus_enabled: bool,
        initial_ready: bool,
    ) -> Result<Self> {
        if readiness.is_some() && !address.ip().is_loopback() {
            return Err(Error::Invalid(
                "readiness listener must use loopback".into(),
            ));
        }
        let listener = TcpListener::bind(address)
            .await
            .map_err(|_| Error::Dependency("metrics listener bind failed".into()))?;
        let address = listener
            .local_addr()
            .map_err(|_| Error::Dependency("metrics listener address failed".into()))?;
        let ready = Arc::new(AtomicBool::new(initial_ready));
        let draining = Arc::new(AtomicBool::new(false));
        let (stop, mut stopped) = oneshot::channel();
        let task = tokio::spawn({
            let ready = Arc::clone(&ready);
            let draining = Arc::clone(&draining);
            async move {
                let permits = Arc::new(Semaphore::new(HTTP_CONCURRENCY));
                let inflight_probe: SharedProbe = Arc::new(Mutex::new(None));
                let mut clients = JoinSet::new();
                loop {
                    tokio::select! {biased;
                        _=&mut stopped=>break,
                        Some(_)=clients.join_next(),if !clients.is_empty()=>{},
                        accepted=listener.accept()=>{
                            let Ok((mut socket,_))=accepted else {break;};
                            // JoinSet also stays bounded when completed tasks have not yet been reaped.
                            if clients.len()>=HTTP_CONCURRENCY {let _=tokio::time::timeout(HTTP_DEADLINE,response(&mut socket,"503 Service Unavailable","text/plain; charset=utf-8",b"busy\n")).await;continue;}
                            let Ok(permit)=permits.clone().try_acquire_owned() else {continue;};
                            let metrics=metrics.clone();
                            let readiness=readiness.clone();
                            let inflight_probe=Arc::clone(&inflight_probe);
                            let ready=Arc::clone(&ready);
                            let draining=Arc::clone(&draining);
                            clients.spawn(async move {
                                let _permit=permit;
                                let _=tokio::time::timeout(HTTP_DEADLINE,serve(socket,metrics,readiness,inflight_probe,ready,draining,prometheus_enabled)).await;
                            });
                        }
                    }
                }
                clients.abort_all();
                while clients.join_next().await.is_some() {}
            }
        });
        Ok(Self {
            address,
            ready,
            draining,
            stop: Some(stop),
            task: Some(task),
        })
    }
    pub(crate) fn set_ready(&self, ready: bool) {
        self.ready.store(ready, Ordering::SeqCst);
    }
    pub(crate) fn start_draining(&self) {
        self.draining.store(true, Ordering::SeqCst);
    }
    pub fn local_addr(&self) -> SocketAddr {
        self.address
    }
    pub async fn shutdown(mut self) -> Result<()> {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(task) = self.task.take() {
            task.await
                .map_err(|_| Error::Dependency("metrics shutdown failed".into()))?;
        }
        Ok(())
    }
}
impl Drop for MetricsServer {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}
pub(super) fn classify_request(
    bytes: &[u8],
) -> std::result::Result<&str, (&'static str, &'static [u8])> {
    let header =
        std::str::from_utf8(bytes).map_err(|_| ("400 Bad Request", b"bad request\n".as_slice()))?;
    let line = header.split("\r\n").next().unwrap_or("");
    let parts: Vec<_> = line.split(' ').collect();
    if parts.len() != 3 || !matches!(parts[2], "HTTP/1.0" | "HTTP/1.1") {
        return Err(("400 Bad Request", b"bad request\n"));
    }
    if parts[0] != "GET" {
        return Err(("405 Method Not Allowed", b"GET required\n"));
    }
    Ok(parts[1])
}
async fn serve(
    mut socket: TcpStream,
    metrics: Arc<Metrics>,
    readiness: Option<Readiness>,
    inflight_probe: SharedProbe,
    ready: Arc<AtomicBool>,
    draining: Arc<AtomicBool>,
    prometheus_enabled: bool,
) -> std::io::Result<()> {
    let mut header = [0_u8; HEADER_LIMIT];
    let mut length = 0;
    loop {
        if length == HEADER_LIMIT {
            return response(
                &mut socket,
                "431 Request Header Fields Too Large",
                "text/plain; charset=utf-8",
                b"headers too large\n",
            )
            .await;
        }
        let n = socket.read(&mut header[length..]).await?;
        if n == 0 {
            return Ok(());
        }
        length += n;
        if header[..length].windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let path = match classify_request(&header[..length]) {
        Ok(path) => path,
        Err((status, body)) => {
            return response(&mut socket, status, "text/plain; charset=utf-8", body).await;
        }
    };
    let (status, body): (&str, &[u8]) = match (path, readiness) {
        ("/metrics", _) if prometheus_enabled => return serve_metrics(&mut socket, &metrics).await,
        ("/livez" | "/healthz", _) => ("200 OK", b"live\n"),
        ("/readyz", Some(check)) => {
            if draining.load(Ordering::SeqCst) {
                ("503 Service Unavailable", b"draining\n")
            } else if !ready.load(Ordering::SeqCst) {
                ("503 Service Unavailable", b"unready\n")
            } else if run_readiness_probe(check, &inflight_probe).await {
                ("200 OK", b"ready\n")
            } else {
                ("503 Service Unavailable", b"unready\n")
            }
        }
        _ => ("404 Not Found", b"not found\n"),
    };
    response(&mut socket, status, "text/plain; charset=utf-8", body).await
}

async fn serve_metrics(socket: &mut TcpStream, metrics: &Metrics) -> std::io::Result<()> {
    match metrics.encode() {
        Ok(bytes) => response(socket, "200 OK", prometheus::TEXT_FORMAT, &bytes).await,
        Err(_) => {
            response(
                socket,
                "500 Internal Server Error",
                "text/plain; charset=utf-8",
                b"metrics unavailable\n",
            )
            .await
        }
    }
}
async fn response(
    socket: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    socket.write_all(header.as_bytes()).await?;
    socket.write_all(body).await?;
    socket.shutdown().await
}
