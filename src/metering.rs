//! Non-blocking usage metering and bounded billing sinks.
//!
//! Request paths only enqueue via [`UsageMeter::record`] (`try_send`); sink I/O,
//! retries, and JSONL disk flushes run exclusively on the background worker.
use crate::{Error, Result, config::server::MeteringSection, metrics::Metrics, quota::QuotaUsage};
use async_trait::async_trait;
use bytes::Bytes;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::Write as _,
    net::{Ipv4Addr, Ipv6Addr},
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};
use url::{Host, Url};

pub const SURFACE_S3VECTORS: &str = "s3vectors";
pub const SURFACE_NATIVE: &str = "native";
pub const CONSISTENCY_STRONG: &str = "strong";
pub const CONSISTENCY_EVENTUAL: &str = "eventual";

const WEBHOOK_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const WEBHOOK_TOTAL_TIMEOUT: Duration = Duration::from_secs(15);
const WEBHOOK_MAX_ATTEMPTS: usize = 3;
const WEBHOOK_RETRY_BASE_MS: u64 = 25;

fn next_splitmix64() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};

    static PRNG_STATE: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);
    let mut x = PRNG_STATE.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn full_jitter_backoff(cap: Duration) -> Duration {
    let cap_ns = u64::try_from(cap.as_nanos()).unwrap_or(u64::MAX);
    if cap_ns == 0 {
        return Duration::ZERO;
    }
    let delay_ns = ((u128::from(next_splitmix64()) * u128::from(cap_ns)) >> 64) as u64;
    Duration::from_nanos(delay_ns)
}

fn webhook_retry_cap(attempt: usize) -> Duration {
    if attempt == 0 {
        return Duration::ZERO;
    }
    let shift = u32::try_from((attempt - 1).min(10)).unwrap_or(10);
    Duration::from_millis(WEBHOOK_RETRY_BASE_MS.saturating_mul(1_u64 << shift))
}

fn webhook_retry_backoff(attempt: usize) -> Duration {
    full_jitter_backoff(webhook_retry_cap(attempt))
}

/// Single billable/metered operation or storage snapshot event.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UsageEvent {
    pub event_id: String,
    pub timestamp_ms: u64,
    pub tenant_id: String,
    pub index_id: Option<String>,
    pub api_surface: &'static str,
    pub operation: &'static str,
    pub status_code: u16,
    pub written_bytes: u64,
    pub written_vectors: u64,
    pub queried_bytes: u64,
    pub scanned_vectors: u64,
    pub lexical_docs_scored: u64,
    pub consistency: &'static str,
    pub storage_logical_bytes: Option<u64>,
}

/// Computes a deterministic SHA-256 hex `event_id` scoped to `(request_id, operation, chunk_or_item)`.
pub fn deterministic_event_id(request_id: &str, operation: &str, chunk_or_item: usize) -> String {
    let mut hash = Sha256::new();
    hash.update(b"s3search/usage-event/v1");
    hash.update((request_id.len() as u64).to_le_bytes());
    hash.update(request_id.as_bytes());
    hash.update((operation.len() as u64).to_le_bytes());
    hash.update(operation.as_bytes());
    hash.update((chunk_or_item as u64).to_le_bytes());
    hex(&hash.finalize())
}

pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| u64::try_from(elapsed.as_millis()).ok())
        .unwrap_or(0)
}

#[async_trait]
pub trait MeteringSink: Send + Sync {
    async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()>;
}

/// Appends newline-delimited JSON [`UsageEvent`] records via `spawn_blocking`.
pub struct JsonlFileSink {
    path: PathBuf,
}

impl JsonlFileSink {
    pub fn new(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if path.as_os_str().is_empty() || path.to_str().is_some_and(|text| text.trim().is_empty()) {
            return Err(Error::Invalid(
                "metering JSONL path must not be empty".into(),
            ));
        }
        Ok(Self { path })
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

#[async_trait]
impl MeteringSink for JsonlFileSink {
    async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let mut encoded = Vec::with_capacity(events.len() * 256);
        for event in events {
            serde_json::to_writer(&mut encoded, event)
                .map_err(|err| Error::Invalid(format!("failed to encode usage event: {err}")))?;
            encoded.push(b'\n');
        }
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|err| {
                    Error::Dependency(format!(
                        "failed to prepare metering directory {}: {err}",
                        parent.display()
                    ))
                })?;
            }
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .map_err(|err| {
                    Error::Dependency(format!(
                        "failed to open metering JSONL file {}: {err}",
                        path.display()
                    ))
                })?;
            file.write_all(&encoded).map_err(|err| {
                Error::Dependency(format!("failed to write metering JSONL: {err}"))
            })?;
            file.flush().map_err(|err| {
                Error::Dependency(format!("failed to flush metering JSONL: {err}"))
            })?;
            file.sync_data().map_err(|err| {
                Error::Dependency(format!("failed to sync metering JSONL: {err}"))
            })?;
            Ok(())
        })
        .await
        .map_err(|_| Error::Dependency("metering JSONL write task failed".into()))?
    }
}

#[derive(Serialize)]
struct WebhookBatchPayload<'a> {
    events: &'a [UsageEvent],
}

/// Delivers JSON event batches to an `https://` or loopback `http://` billing webhook.
pub struct HttpWebhookSink {
    url: String,
    client: reqwest::Client,
}

impl HttpWebhookSink {
    pub fn new(url: &str) -> Result<Self> {
        let parsed = Url::parse(url)
            .map_err(|_| Error::Invalid("metering webhook_url must be a valid URL".into()))?;
        if !matches!(parsed.scheme(), "http" | "https") || parsed.host().is_none() {
            return Err(Error::Invalid(
                "metering webhook_url must use http:// or https:// with a host".into(),
            ));
        }
        if !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.fragment().is_some()
        {
            return Err(Error::Invalid(
                "metering webhook_url must not contain credentials or fragments".into(),
            ));
        }
        if parsed.scheme() != "https" && !is_loopback_host(&parsed) {
            return Err(Error::Invalid(
                "metering webhook_url must use https unless targeting a loopback host".into(),
            ));
        }
        let client = reqwest::Client::builder()
            .tls_version_min(reqwest::tls::Version::TLS_1_3)
            .timeout(WEBHOOK_REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|err| Error::Dependency(format!("failed to build webhook client: {err}")))?;
        Ok(Self {
            url: parsed.to_string(),
            client,
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }
}

#[async_trait]
impl MeteringSink for HttpWebhookSink {
    async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let body = Bytes::from(
            serde_json::to_vec(&WebhookBatchPayload { events })
                .map_err(|err| Error::Invalid(format!("failed to encode webhook batch: {err}")))?,
        );
        let idempotency_key = hex(&Sha256::digest(&body));

        tokio::time::timeout(WEBHOOK_TOTAL_TIMEOUT, async {
            let mut last_err = None;
            for attempt in 0..WEBHOOK_MAX_ATTEMPTS {
                if attempt > 0 {
                    tokio::time::sleep(webhook_retry_backoff(attempt)).await;
                }
                let response = self
                    .client
                    .post(&self.url)
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .header("Idempotency-Key", &idempotency_key)
                    .body(body.clone())
                    .send()
                    .await;
                match response {
                    Ok(resp) if resp.status().is_success() => return Ok(()),
                    Ok(resp) => {
                        let status = resp.status();
                        let err = Error::Dependency(format!(
                            "metering webhook returned HTTP {}",
                            status.as_u16()
                        ));
                        if status.is_client_error()
                            && status.as_u16() != 408
                            && status.as_u16() != 429
                        {
                            return Err(err);
                        }
                        last_err = Some(err);
                    }
                    Err(err) => {
                        last_err = Some(Error::Dependency(format!(
                            "metering webhook request failed: {err}"
                        )));
                    }
                }
            }
            Err(last_err.unwrap_or_else(|| Error::Dependency("metering webhook failed".into())))
        })
        .await
        .map_err(|_| Error::Dependency("metering webhook timed out".into()))?
    }
}

pub const DEFAULT_MAX_SEEN_EVENT_IDS_PER_TENANT: usize = 16_384;
pub const MAX_SEEN_EVENT_IDS_PER_TENANT: usize = 65_536;

/// Aggregated per-tenant usage metrics with `event_id` deduplication.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct TenantUsageRollup {
    pub events: u64,
    pub operations: u64,
    pub operation_counts: BTreeMap<String, u64>,
    pub written_bytes: u64,
    pub written_vectors: u64,
    pub queried_bytes: u64,
    pub scanned_vectors: u64,
    pub lexical_docs_scored: u64,
    pub latest_storage_logical_bytes: Option<u64>,
    pub seen_event_ids: BTreeSet<String>,
}

#[derive(Default)]
struct RollupEntry {
    rollup: TenantUsageRollup,
    seen_order: VecDeque<String>,
}

/// Thread-safe in-memory rollup sink deduplicating repeated `event_id` deliveries
/// within a bounded per-tenant FIFO window.
pub struct InMemoryRollupSink {
    max_seen_event_ids: usize,
    tenants: Mutex<BTreeMap<String, RollupEntry>>,
}

impl Default for InMemoryRollupSink {
    fn default() -> Self {
        Self::with_max_seen_event_ids(DEFAULT_MAX_SEEN_EVENT_IDS_PER_TENANT)
    }
}

impl InMemoryRollupSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_seen_event_ids(max_seen_event_ids: usize) -> Self {
        Self {
            max_seen_event_ids: max_seen_event_ids.min(MAX_SEEN_EVENT_IDS_PER_TENANT),
            tenants: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn snapshot(&self) -> BTreeMap<String, TenantUsageRollup> {
        self.tenants
            .lock()
            .expect("rollup sink lock poisoned")
            .iter()
            .map(|(tenant, entry)| (tenant.clone(), entry.rollup.clone()))
            .collect()
    }

    pub fn tenant(&self, tenant_id: &str) -> Option<TenantUsageRollup> {
        self.tenants
            .lock()
            .expect("rollup sink lock poisoned")
            .get(tenant_id)
            .map(|entry| entry.rollup.clone())
    }
}

#[async_trait]
impl MeteringSink for InMemoryRollupSink {
    async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()> {
        let mut guard = self.tenants.lock().expect("rollup sink lock poisoned");
        for event in events {
            let entry = guard.entry(event.tenant_id.clone()).or_default();
            if self.max_seen_event_ids > 0 {
                if entry.rollup.seen_event_ids.contains(&event.event_id) {
                    continue;
                }
                while entry.rollup.seen_event_ids.len() >= self.max_seen_event_ids {
                    let Some(evicted) = entry.seen_order.pop_front() else {
                        break;
                    };
                    entry.rollup.seen_event_ids.remove(&evicted);
                }
                entry.rollup.seen_event_ids.insert(event.event_id.clone());
                entry.seen_order.push_back(event.event_id.clone());
            }
            entry.rollup.events = entry.rollup.events.saturating_add(1);
            if event.operation != "storage_snapshot" {
                entry.rollup.operations = entry.rollup.operations.saturating_add(1);
            }
            *entry
                .rollup
                .operation_counts
                .entry(event.operation.to_owned())
                .or_insert(0) += 1;
            entry.rollup.written_bytes = entry
                .rollup
                .written_bytes
                .saturating_add(event.written_bytes);
            entry.rollup.written_vectors = entry
                .rollup
                .written_vectors
                .saturating_add(event.written_vectors);
            entry.rollup.queried_bytes = entry
                .rollup
                .queried_bytes
                .saturating_add(event.queried_bytes);
            entry.rollup.scanned_vectors = entry
                .rollup
                .scanned_vectors
                .saturating_add(event.scanned_vectors);
            entry.rollup.lexical_docs_scored = entry
                .rollup
                .lexical_docs_scored
                .saturating_add(event.lexical_docs_scored);
            if let Some(storage_bytes) = event.storage_logical_bytes {
                entry.rollup.latest_storage_logical_bytes = Some(storage_bytes);
            }
        }
        Ok(())
    }
}

/// Bounded asynchronous usage meter using non-blocking `try_send` on request threads.
pub struct UsageMeter {
    sender: RwLock<Option<mpsc::Sender<UsageEvent>>>,
    flush_tx: mpsc::Sender<oneshot::Sender<()>>,
    worker: tokio::sync::Mutex<Option<JoinHandle<()>>>,
    metrics: Arc<Metrics>,
}

impl UsageMeter {
    pub fn new(
        sink: Arc<dyn MeteringSink>,
        metrics: Arc<Metrics>,
        batch_size: usize,
        queue_capacity: usize,
        flush_interval: Duration,
    ) -> Result<Self> {
        if batch_size == 0 || queue_capacity == 0 || flush_interval.is_zero() {
            return Err(Error::Invalid(
                "metering batch_size, queue_capacity, and flush_interval must be positive".into(),
            ));
        }
        let (tx, rx) = mpsc::channel(queue_capacity);
        let (flush_tx, flush_rx) = mpsc::channel(16);
        let worker_metrics = metrics.clone();
        let handle = tokio::spawn(run_flusher(
            sink,
            worker_metrics,
            rx,
            flush_rx,
            batch_size,
            flush_interval,
        ));
        Ok(Self {
            sender: RwLock::new(Some(tx)),
            flush_tx,
            worker: tokio::sync::Mutex::new(Some(handle)),
            metrics,
        })
    }

    /// Builds a [`UsageMeter`] from `ServerConfig.metering` when `enabled == true`.
    pub fn from_metering_config(
        cfg: &MeteringSection,
        metrics: Arc<Metrics>,
    ) -> Result<Option<Arc<Self>>> {
        if !cfg.enabled {
            return Ok(None);
        }
        let sink: Arc<dyn MeteringSink> = match cfg.sink.as_str() {
            "jsonl" => {
                let path = cfg.jsonl_path.as_deref().ok_or_else(|| {
                    Error::Invalid(
                        "metering.jsonl_path is required when metering.sink is jsonl".into(),
                    )
                })?;
                Arc::new(JsonlFileSink::new(path)?)
            }
            "webhook" => {
                let url = cfg.webhook_url.as_deref().ok_or_else(|| {
                    Error::Invalid(
                        "metering.webhook_url is required when metering.sink is webhook".into(),
                    )
                })?;
                Arc::new(HttpWebhookSink::new(url)?)
            }
            _ => {
                return Err(Error::Invalid(
                    "metering.enabled requires metering.sink to be jsonl or webhook".into(),
                ));
            }
        };
        let meter = Self::new(
            sink,
            metrics,
            cfg.batch_size,
            cfg.queue_capacity,
            Duration::from_millis(cfg.flush_interval_ms),
        )?;
        Ok(Some(Arc::new(meter)))
    }

    /// Enqueues a single [`UsageEvent`] without blocking; drops and counts on backpressure.
    pub fn record(&self, event: UsageEvent) {
        let guard = self.sender.read().expect("metering sender lock poisoned");
        let sent = guard
            .as_ref()
            .is_some_and(|sender| sender.try_send(event).is_ok());
        drop(guard);
        if !sent {
            self.metrics.observe_metering_dropped();
        }
    }

    /// Emits a point-in-time durable quota usage snapshot for billing reconciliation.
    pub fn emit_storage_snapshot(
        &self,
        tenant: &str,
        index: &str,
        usage: &QuotaUsage,
        api_surface: &'static str,
    ) {
        let timestamp_ms = now_unix_ms();
        let scope = format!(
            "{tenant}:{index}:{timestamp_ms}:{}:{}",
            usage.indexes, usage.live_records
        );
        self.record(UsageEvent {
            event_id: deterministic_event_id(
                &scope,
                "storage_snapshot",
                usize::try_from(usage.logical_bytes).unwrap_or(usize::MAX),
            ),
            timestamp_ms,
            tenant_id: tenant.to_owned(),
            index_id: Some(index.to_owned()),
            api_surface,
            operation: "storage_snapshot",
            status_code: 200,
            written_bytes: 0,
            written_vectors: 0,
            queried_bytes: 0,
            scanned_vectors: 0,
            lexical_docs_scored: 0,
            consistency: CONSISTENCY_STRONG,
            storage_logical_bytes: Some(usage.logical_bytes),
        });
    }

    /// Flushes all currently queued events through the background worker.
    pub async fn flush(&self) -> Result<()> {
        let (ack_tx, ack_rx) = oneshot::channel();
        if self.flush_tx.send(ack_tx).await.is_err() {
            return Ok(());
        }
        let _ = ack_rx.await;
        Ok(())
    }

    /// Closes the queue, flushes every remaining buffered event, and awaits worker exit.
    pub async fn shutdown(&self) -> Result<()> {
        {
            let mut guard = self.sender.write().expect("metering sender lock poisoned");
            *guard = None;
        }
        if let Some(handle) = self.worker.lock().await.take() {
            handle
                .await
                .map_err(|_| Error::Dependency("metering background task failed".into()))?;
        }
        Ok(())
    }
}

impl Drop for UsageMeter {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.sender.write() {
            *guard = None;
        }
    }
}

async fn emit_chunks(
    sink: &Arc<dyn MeteringSink>,
    metrics: &Arc<Metrics>,
    buffer: &mut Vec<UsageEvent>,
    batch_size: usize,
) {
    while !buffer.is_empty() {
        let end = buffer.len().min(batch_size);
        let chunk: Vec<UsageEvent> = buffer.drain(..end).collect();
        match sink.emit_batch(&chunk).await {
            Ok(()) => metrics.observe_metering_emitted(chunk.len() as u64),
            Err(_) => metrics.observe_metering_flush_error(),
        }
    }
}

async fn run_flusher(
    sink: Arc<dyn MeteringSink>,
    metrics: Arc<Metrics>,
    mut rx: mpsc::Receiver<UsageEvent>,
    mut flush_rx: mpsc::Receiver<oneshot::Sender<()>>,
    batch_size: usize,
    flush_interval: Duration,
) {
    let mut buffer = Vec::with_capacity(batch_size);
    let mut next_flush: Option<tokio::time::Instant> = None;

    loop {
        if buffer.len() >= batch_size {
            emit_chunks(&sink, &metrics, &mut buffer, batch_size).await;
            next_flush = None;
            continue;
        }

        tokio::select! {
            maybe_event = rx.recv() => {
                match maybe_event {
                    Some(event) => {
                        if buffer.is_empty() {
                            next_flush = Some(tokio::time::Instant::now() + flush_interval);
                        }
                        buffer.push(event);
                        while buffer.len() < batch_size {
                            match rx.try_recv() {
                                Ok(more) => buffer.push(more),
                                Err(_) => break,
                            }
                        }
                        if buffer.len() >= batch_size {
                            emit_chunks(&sink, &metrics, &mut buffer, batch_size).await;
                            next_flush = None;
                        }
                    }
                    None => {
                        emit_chunks(&sink, &metrics, &mut buffer, batch_size).await;
                        while let Ok(ack) = flush_rx.try_recv() {
                            let _ = ack.send(());
                        }
                        return;
                    }
                }
            }
            Some(ack) = flush_rx.recv() => {
                while let Ok(event) = rx.try_recv() {
                    buffer.push(event);
                }
                emit_chunks(&sink, &metrics, &mut buffer, batch_size).await;
                next_flush = None;
                let _ = ack.send(());
            }
            _ = async {
                match next_flush {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                emit_chunks(&sink, &metrics, &mut buffer, batch_size).await;
                next_flush = None;
            }
        }
    }
}

fn is_loopback_host(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip == Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(ip)) => ip == Ipv6Addr::LOCALHOST,
        None => false,
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_event(tenant: &str, event_id: &str) -> UsageEvent {
        UsageEvent {
            event_id: event_id.into(),
            timestamp_ms: 1_000,
            tenant_id: tenant.into(),
            index_id: Some("default".into()),
            api_surface: SURFACE_NATIVE,
            operation: "query",
            status_code: 200,
            written_bytes: 0,
            written_vectors: 0,
            queried_bytes: 128,
            scanned_vectors: 4,
            lexical_docs_scored: 0,
            consistency: CONSISTENCY_STRONG,
            storage_logical_bytes: None,
        }
    }

    #[tokio::test]
    async fn in_memory_rollup_sink_bounds_seen_event_ids_with_fifo_eviction() {
        let sink = InMemoryRollupSink::with_max_seen_event_ids(3);
        let events = vec![
            synthetic_event("t1", "e1"),
            synthetic_event("t1", "e2"),
            synthetic_event("t1", "e2"), // deduped within window
            synthetic_event("t1", "e3"),
            synthetic_event("t1", "e4"), // evicts e1
        ];
        sink.emit_batch(&events).await.unwrap();
        let rollup = sink.tenant("t1").unwrap();
        assert_eq!(rollup.events, 4);
        assert_eq!(rollup.seen_event_ids.len(), 3);
        assert!(!rollup.seen_event_ids.contains("e1"));
        assert!(rollup.seen_event_ids.contains("e2"));
        assert!(rollup.seen_event_ids.contains("e3"));
        assert!(rollup.seen_event_ids.contains("e4"));

        // Re-emitting an evicted id increments again while keeping the bound at 3.
        sink.emit_batch(&[synthetic_event("t1", "e1")])
            .await
            .unwrap();
        let updated = sink.tenant("t1").unwrap();
        assert_eq!(updated.events, 5);
        assert_eq!(updated.seen_event_ids.len(), 3);
        assert!(!updated.seen_event_ids.contains("e2"));
        assert!(updated.seen_event_ids.contains("e1"));
    }

    #[test]
    fn webhook_retry_backoff_uses_full_jitter_within_cap() {
        assert_eq!(full_jitter_backoff(Duration::ZERO), Duration::ZERO);
        assert_eq!(webhook_retry_backoff(0), Duration::ZERO);
        for attempt in 1..WEBHOOK_MAX_ATTEMPTS {
            let cap = webhook_retry_cap(attempt);
            let mut seen = BTreeSet::new();
            for _ in 0..64 {
                let delay = webhook_retry_backoff(attempt);
                assert!(
                    delay < cap,
                    "attempt {attempt}: delay {delay:?} must be strictly below cap {cap:?}"
                );
                seen.insert(delay);
            }
            assert!(
                seen.len() > 1,
                "attempt {attempt}: backoff should jitter across samples"
            );
        }
    }
}
