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
    fs::{self, OpenOptions},
    io::Write as _,
    net::{Ipv4Addr, Ipv6Addr},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    sync::{Notify, mpsc, oneshot},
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
const FLUSH_BATCH_MAX_ATTEMPTS: usize = 4;
const FLUSH_RETRY_BASE_MS: u64 = 5;
const SINK_EMIT_TIMEOUT: Duration = Duration::from_secs(30);
const SINK_BREAKER_COOLDOWN: Duration = Duration::from_secs(5);

fn retry_cap(base_ms: u64, attempt: usize) -> Duration {
    if attempt == 0 {
        return Duration::ZERO;
    }
    let shift = u32::try_from((attempt - 1).min(10)).unwrap_or(10);
    Duration::from_millis(base_ms.saturating_mul(1_u64 << shift))
}

fn webhook_retry_cap(attempt: usize) -> Duration {
    retry_cap(WEBHOOK_RETRY_BASE_MS, attempt)
}

fn webhook_retry_backoff(attempt: usize) -> Duration {
    s3v_proto::full_jitter_duration(webhook_retry_cap(attempt))
}

fn flush_retry_backoff(attempt: usize) -> Duration {
    s3v_proto::full_jitter_duration(retry_cap(FLUSH_RETRY_BASE_MS, attempt))
}

fn add_optional_u64(target: &mut Option<u64>, sample: Option<u64>) {
    if let Some(value) = sample {
        *target = Some(target.unwrap_or(0).saturating_add(value));
    }
}

fn is_retryable_sink_error(err: &Error) -> bool {
    !matches!(
        err,
        Error::Invalid(_) | Error::Unsupported(_) | Error::UnknownOutcome
    )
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
    #[serde(default)]
    pub physical_gets: Option<u64>,
    #[serde(default)]
    pub storage_bytes_read: Option<u64>,
    #[serde(default)]
    pub cache_hits: Option<u64>,
    #[serde(default)]
    pub reranked_rows: Option<u64>,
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
    s3v_format::encode_hex_lower(&hash.finalize())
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
    write_lock: Arc<tokio::sync::Mutex<()>>,
    #[cfg(test)]
    fail_sync_once: Arc<AtomicBool>,
}

impl JsonlFileSink {
    pub fn new(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if path.as_os_str().is_empty() || path.to_str().is_some_and(|text| text.trim().is_empty()) {
            return Err(Error::Invalid(
                "metering JSONL path must not be empty".into(),
            ));
        }
        Ok(Self {
            path,
            write_lock: Arc::new(tokio::sync::Mutex::new(())),
            #[cfg(test)]
            fail_sync_once: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    #[cfg(test)]
    pub(crate) fn arm_sync_failure_once(&self) {
        self.fail_sync_once.store(true, Ordering::SeqCst);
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
        #[cfg(test)]
        let fail_sync_once = Arc::clone(&self.fail_sync_once);
        // Acquire before spawn_blocking and move the owned guard inside so any timed-out
        // blocking write continues serializing subsequent writes until disk I/O finishes.
        let write_guard = Arc::clone(&self.write_lock).lock_owned().await;
        tokio::task::spawn_blocking(move || -> Result<()> {
            let _guard = write_guard;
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
            // Post-open I/O failures may have already written bytes to disk; return
            // UnknownOutcome so callers never retry and duplicate already-appended events.
            file.write_all(&encoded)
                .map_err(|_| Error::UnknownOutcome)?;
            file.flush().map_err(|_| Error::UnknownOutcome)?;
            let sync_result: std::io::Result<()> = {
                #[cfg(test)]
                {
                    if fail_sync_once.swap(false, Ordering::SeqCst) {
                        Err(std::io::Error::other("injected sync failure"))
                    } else {
                        file.sync_data()
                    }
                }
                #[cfg(not(test))]
                {
                    file.sync_data()
                }
            };
            sync_result.map_err(|_| Error::UnknownOutcome)?;
            Ok(())
        })
        .await
        .map_err(|_| Error::UnknownOutcome)?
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
        let idempotency_key = s3v_format::encode_hex_lower(&Sha256::digest(&body));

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
    pub physical_gets: Option<u64>,
    pub storage_bytes_read: Option<u64>,
    pub cache_hits: Option<u64>,
    pub reranked_rows: Option<u64>,
    pub observed_io_events: u64,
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
        if events.is_empty() {
            return Ok(());
        }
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
            if event.physical_gets.is_some()
                || event.storage_bytes_read.is_some()
                || event.cache_hits.is_some()
                || event.reranked_rows.is_some()
            {
                entry.rollup.observed_io_events = entry.rollup.observed_io_events.saturating_add(1);
            }
            add_optional_u64(&mut entry.rollup.physical_gets, event.physical_gets);
            add_optional_u64(
                &mut entry.rollup.storage_bytes_read,
                event.storage_bytes_read,
            );
            add_optional_u64(&mut entry.rollup.cache_hits, event.cache_hits);
            add_optional_u64(&mut entry.rollup.reranked_rows, event.reranked_rows);
        }
        Ok(())
    }
}

/// Snapshot of [`UsageMeter`] enqueue, emission, drop, retry, and sink error counters.
///
/// Live concurrent snapshots guarantee
/// `submitted >= emitted + dropped_queue_full + dropped_closed + dropped_sink_events + ambiguous_sink_events`;
/// exact equality holds at quiescent boundaries (after [`UsageMeter::flush`] without concurrent
/// writers, or post-[`UsageMeter::shutdown`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct UsageMeterStats {
    pub submitted: u64,
    pub emitted: u64,
    pub dropped_queue_full: u64,
    pub dropped_closed: u64,
    pub sink_errors: u64,
    pub retried_batches: u64,
    pub dropped_sink_events: u64,
    pub ambiguous_sink_events: u64,
}

#[derive(Default)]
struct UsageMeterCounters {
    submitted: AtomicU64,
    emitted: AtomicU64,
    dropped_queue_full: AtomicU64,
    dropped_closed: AtomicU64,
    sink_errors: AtomicU64,
    retried_batches: AtomicU64,
    dropped_sink_events: AtomicU64,
    ambiguous_sink_events: AtomicU64,
}

impl UsageMeterCounters {
    fn snapshot(&self) -> UsageMeterStats {
        // Load all terminal outcome counters before `submitted` (SeqCst) so live concurrent
        // snapshots never observe an emitted or dropped event ahead of its submission count.
        let emitted = self.emitted.load(Ordering::SeqCst);
        let dropped_queue_full = self.dropped_queue_full.load(Ordering::SeqCst);
        let dropped_closed = self.dropped_closed.load(Ordering::SeqCst);
        let sink_errors = self.sink_errors.load(Ordering::SeqCst);
        let retried_batches = self.retried_batches.load(Ordering::SeqCst);
        let dropped_sink_events = self.dropped_sink_events.load(Ordering::SeqCst);
        let ambiguous_sink_events = self.ambiguous_sink_events.load(Ordering::SeqCst);
        let submitted = self.submitted.load(Ordering::SeqCst);
        UsageMeterStats {
            submitted,
            emitted,
            dropped_queue_full,
            dropped_closed,
            sink_errors,
            retried_batches,
            dropped_sink_events,
            ambiguous_sink_events,
        }
    }
}

#[cfg(test)]
type AfterFlushDequeueHook = Arc<dyn Fn() + Send + Sync>;

/// Bounded asynchronous usage meter using non-blocking `try_send` on request threads.
pub struct UsageMeter {
    sender: mpsc::Sender<UsageEvent>,
    closed: Arc<AtomicBool>,
    shutdown_notify: Arc<Notify>,
    flush_tx: mpsc::Sender<oneshot::Sender<()>>,
    worker: tokio::sync::Mutex<Option<JoinHandle<()>>>,
    metrics: Arc<Metrics>,
    counters: Arc<UsageMeterCounters>,
    #[cfg(test)]
    after_flush_dequeue_hook: Arc<Mutex<Option<AfterFlushDequeueHook>>>,
}

impl UsageMeter {
    pub fn new(
        sink: Arc<dyn MeteringSink>,
        metrics: Arc<Metrics>,
        batch_size: usize,
        queue_capacity: usize,
        flush_interval: Duration,
    ) -> Result<Self> {
        Self::new_with_breaker_cooldown(
            sink,
            metrics,
            batch_size,
            queue_capacity,
            flush_interval,
            SINK_BREAKER_COOLDOWN,
        )
    }

    fn new_with_breaker_cooldown(
        sink: Arc<dyn MeteringSink>,
        metrics: Arc<Metrics>,
        batch_size: usize,
        queue_capacity: usize,
        flush_interval: Duration,
        breaker_cooldown: Duration,
    ) -> Result<Self> {
        if batch_size == 0 || queue_capacity == 0 || flush_interval.is_zero() {
            return Err(Error::Invalid(
                "metering batch_size, queue_capacity, and flush_interval must be positive".into(),
            ));
        }
        let (tx, rx) = mpsc::channel(queue_capacity);
        let (flush_tx, flush_rx) = mpsc::channel(16);
        let closed = Arc::new(AtomicBool::new(false));
        let shutdown_notify = Arc::new(Notify::new());
        let worker_metrics = metrics.clone();
        let counters = Arc::new(UsageMeterCounters::default());
        let worker_counters = counters.clone();
        #[cfg(test)]
        let after_flush_dequeue_hook: Arc<Mutex<Option<AfterFlushDequeueHook>>> =
            Arc::new(Mutex::new(None));
        #[cfg(test)]
        let worker_dequeue_hook = after_flush_dequeue_hook.clone();
        let handle = tokio::spawn(run_flusher(
            sink,
            worker_metrics,
            worker_counters,
            rx,
            flush_rx,
            closed.clone(),
            shutdown_notify.clone(),
            batch_size,
            queue_capacity,
            flush_interval,
            breaker_cooldown,
            #[cfg(test)]
            worker_dequeue_hook,
        ));
        Ok(Self {
            sender: tx,
            closed,
            shutdown_notify,
            flush_tx,
            worker: tokio::sync::Mutex::new(Some(handle)),
            metrics,
            counters,
            #[cfg(test)]
            after_flush_dequeue_hook,
        })
    }

    #[cfg(test)]
    fn set_after_flush_dequeue_hook(&self, hook: Option<AfterFlushDequeueHook>) {
        *self
            .after_flush_dequeue_hook
            .lock()
            .expect("after_flush_dequeue_hook lock") = hook;
    }

    /// Returns a point-in-time snapshot of metering counters.
    ///
    /// Live concurrent calls guarantee
    /// `submitted >= emitted + dropped_queue_full + dropped_closed + dropped_sink_events + ambiguous_sink_events`;
    /// exact equality holds at quiescent boundaries (`flush()` without concurrent writers or
    /// post-`shutdown()`).
    pub fn stats(&self) -> UsageMeterStats {
        self.counters.snapshot()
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
        // Increment submitted before checking closed / try_send so
        // submitted >= emitted + dropped_* holds for concurrent stats() snapshots.
        self.counters.submitted.fetch_add(1, Ordering::SeqCst);
        let drop_reason = if self.closed.load(Ordering::Acquire) {
            Some(&self.counters.dropped_closed)
        } else {
            match self.sender.try_send(event) {
                Ok(()) => None,
                Err(mpsc::error::TrySendError::Full(_)) => Some(&self.counters.dropped_queue_full),
                Err(mpsc::error::TrySendError::Closed(_)) => Some(&self.counters.dropped_closed),
            }
        };
        if let Some(counter) = drop_reason {
            counter.fetch_add(1, Ordering::SeqCst);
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
            physical_gets: None,
            storage_bytes_read: None,
            cache_hits: None,
            reranked_rows: None,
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

    fn trigger_shutdown(&self) {
        if !self.closed.swap(true, Ordering::SeqCst) {
            self.shutdown_notify.notify_one();
        }
    }

    /// Closes the queue, flushes every remaining buffered event, and awaits worker exit.
    pub async fn shutdown(&self) -> Result<()> {
        self.trigger_shutdown();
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
        self.trigger_shutdown();
    }
}

struct SinkCircuitBreaker {
    open_until: Option<tokio::time::Instant>,
    cooldown: Duration,
}

impl SinkCircuitBreaker {
    fn new(cooldown: Duration) -> Self {
        Self {
            open_until: None,
            cooldown,
        }
    }

    fn is_open(&self, now: tokio::time::Instant) -> bool {
        self.open_until.is_some_and(|until| until > now)
    }

    fn is_half_open(&self, now: tokio::time::Instant) -> bool {
        self.open_until.is_some_and(|until| until <= now)
    }

    fn trip(&mut self, now: tokio::time::Instant) {
        self.open_until = Some(now + self.cooldown);
    }

    fn reset(&mut self) {
        self.open_until = None;
    }
}

async fn emit_chunks(
    sink: &Arc<dyn MeteringSink>,
    metrics: &Arc<Metrics>,
    counters: &Arc<UsageMeterCounters>,
    buffer: &mut Vec<UsageEvent>,
    batch_size: usize,
    breaker: &mut SinkCircuitBreaker,
) {
    while !buffer.is_empty() {
        let end = buffer.len().min(batch_size);
        let chunk: Vec<UsageEvent> = buffer.drain(..end).collect();
        let now = tokio::time::Instant::now();
        if breaker.is_open(now) {
            counters
                .dropped_sink_events
                .fetch_add(chunk.len() as u64, Ordering::SeqCst);
            metrics.observe_metering_flush_error();
            continue;
        }

        let half_open = breaker.is_half_open(now);
        let max_attempts = if half_open {
            1
        } else {
            FLUSH_BATCH_MAX_ATTEMPTS
        };
        let mut retried = false;
        let mut delivered = false;
        let mut exhausted_retryable = false;
        let mut saw_unknown_outcome = false;

        for attempt in 0..max_attempts {
            if attempt > 0 {
                if !retried {
                    counters.retried_batches.fetch_add(1, Ordering::SeqCst);
                    retried = true;
                }
                let backoff = flush_retry_backoff(attempt);
                if !backoff.is_zero() {
                    tokio::time::sleep(backoff).await;
                }
            }
            let emit_result =
                match tokio::time::timeout(SINK_EMIT_TIMEOUT, sink.emit_batch(&chunk)).await {
                    Ok(res) => res,
                    Err(_) => Err(Error::UnknownOutcome),
                };
            match emit_result {
                Ok(()) => {
                    let count = chunk.len() as u64;
                    counters.emitted.fetch_add(count, Ordering::SeqCst);
                    metrics.observe_metering_emitted(count);
                    delivered = true;
                    breaker.reset();
                    break;
                }
                Err(err) => {
                    counters.sink_errors.fetch_add(1, Ordering::SeqCst);
                    if matches!(err, Error::UnknownOutcome) {
                        saw_unknown_outcome = true;
                        exhausted_retryable = false;
                        break;
                    }
                    if !is_retryable_sink_error(&err) {
                        exhausted_retryable = false;
                        break;
                    }
                    exhausted_retryable = true;
                }
            }
        }

        if !delivered {
            let count = chunk.len() as u64;
            if saw_unknown_outcome {
                counters
                    .ambiguous_sink_events
                    .fetch_add(count, Ordering::SeqCst);
            } else {
                counters
                    .dropped_sink_events
                    .fetch_add(count, Ordering::SeqCst);
            }
            metrics.observe_metering_flush_error();
            if exhausted_retryable || saw_unknown_outcome || half_open {
                breaker.trip(tokio::time::Instant::now());
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn drain_and_shutdown(
    sink: &Arc<dyn MeteringSink>,
    metrics: &Arc<Metrics>,
    counters: &Arc<UsageMeterCounters>,
    rx: &mut mpsc::Receiver<UsageEvent>,
    flush_rx: &mut mpsc::Receiver<oneshot::Sender<()>>,
    buffer: &mut Vec<UsageEvent>,
    batch_size: usize,
    queue_capacity: usize,
    breaker: &mut SinkCircuitBreaker,
) {
    rx.close();
    flush_rx.close();
    for _ in 0..=queue_capacity {
        let Some(event) = rx.recv().await else {
            break;
        };
        buffer.push(event);
        if buffer.len() >= batch_size {
            emit_chunks(sink, metrics, counters, buffer, batch_size, breaker).await;
        }
    }
    emit_chunks(sink, metrics, counters, buffer, batch_size, breaker).await;
    while let Some(ack) = flush_rx.recv().await {
        let _ = ack.send(());
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_flusher(
    sink: Arc<dyn MeteringSink>,
    metrics: Arc<Metrics>,
    counters: Arc<UsageMeterCounters>,
    mut rx: mpsc::Receiver<UsageEvent>,
    mut flush_rx: mpsc::Receiver<oneshot::Sender<()>>,
    closed: Arc<AtomicBool>,
    shutdown_notify: Arc<Notify>,
    batch_size: usize,
    queue_capacity: usize,
    flush_interval: Duration,
    breaker_cooldown: Duration,
    #[cfg(test)] after_flush_dequeue_hook: Arc<Mutex<Option<AfterFlushDequeueHook>>>,
) {
    let mut buffer = Vec::with_capacity(batch_size);
    let mut next_flush: Option<tokio::time::Instant> = None;
    let mut breaker = SinkCircuitBreaker::new(breaker_cooldown);

    loop {
        if closed.load(Ordering::SeqCst) {
            drain_and_shutdown(
                &sink,
                &metrics,
                &counters,
                &mut rx,
                &mut flush_rx,
                &mut buffer,
                batch_size,
                queue_capacity,
                &mut breaker,
            )
            .await;
            return;
        }

        if buffer.len() >= batch_size {
            emit_chunks(
                &sink,
                &metrics,
                &counters,
                &mut buffer,
                batch_size,
                &mut breaker,
            )
            .await;
            next_flush = None;
            continue;
        }

        tokio::select! {
            biased;
            _ = shutdown_notify.notified() => {
                drain_and_shutdown(
                    &sink,
                    &metrics,
                    &counters,
                    &mut rx,
                    &mut flush_rx,
                    &mut buffer,
                    batch_size,
                    queue_capacity,
                    &mut breaker,
                )
                .await;
                return;
            }
            Some(ack) = flush_rx.recv() => {
                for _ in 0..queue_capacity {
                    match rx.try_recv() {
                        Ok(event) => {
                            buffer.push(event);
                            #[cfg(test)]
                            {
                                let hook = after_flush_dequeue_hook
                                    .lock()
                                    .expect("after_flush_dequeue_hook lock")
                                    .clone();
                                if let Some(hook) = hook {
                                    hook();
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                emit_chunks(
                    &sink,
                    &metrics,
                    &counters,
                    &mut buffer,
                    batch_size,
                    &mut breaker,
                )
                .await;
                next_flush = None;
                let _ = ack.send(());
            }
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
                            emit_chunks(
                                &sink,
                                &metrics,
                                &counters,
                                &mut buffer,
                                batch_size,
                                &mut breaker,
                            )
                            .await;
                            next_flush = None;
                        }
                    }
                    None => {
                        drain_and_shutdown(
                            &sink,
                            &metrics,
                            &counters,
                            &mut rx,
                            &mut flush_rx,
                            &mut buffer,
                            batch_size,
                            queue_capacity,
                            &mut breaker,
                        )
                        .await;
                        return;
                    }
                }
            }
            _ = async {
                match next_flush {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                emit_chunks(
                    &sink,
                    &metrics,
                    &counters,
                    &mut buffer,
                    batch_size,
                    &mut breaker,
                )
                .await;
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::sync::atomic::AtomicUsize;
    use tokio::sync::{Barrier, Notify};

    const TEST_TIMEOUT: Duration = Duration::from_secs(2);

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
            physical_gets: None,
            storage_bytes_read: None,
            cache_hits: None,
            reranked_rows: None,
        }
    }

    struct GatedSink {
        gate_armed: AtomicBool,
        entered: Arc<Notify>,
        release: Arc<Notify>,
        calls: AtomicUsize,
        post_flush_gate_from_call: AtomicUsize,
        post_flush_release: Arc<Notify>,
        delivered: Mutex<Vec<UsageEvent>>,
    }

    impl GatedSink {
        fn new() -> (Self, Arc<Notify>, Arc<Notify>) {
            let entered = Arc::new(Notify::new());
            let release = Arc::new(Notify::new());
            (
                Self {
                    gate_armed: AtomicBool::new(true),
                    entered: entered.clone(),
                    release: release.clone(),
                    calls: AtomicUsize::new(0),
                    post_flush_gate_from_call: AtomicUsize::new(0),
                    post_flush_release: Arc::new(Notify::new()),
                    delivered: Mutex::new(Vec::new()),
                },
                entered,
                release,
            )
        }

        fn arm_post_flush_gate(&self, from_call: usize) -> Arc<Notify> {
            self.post_flush_gate_from_call
                .store(from_call, Ordering::SeqCst);
            Arc::clone(&self.post_flush_release)
        }

        fn disarm_post_flush_gate(&self) {
            self.post_flush_gate_from_call.store(0, Ordering::SeqCst);
            self.post_flush_release.notify_waiters();
        }

        fn delivered_len(&self) -> usize {
            self.delivered.lock().expect("delivered lock").len()
        }

        fn delivered_ids(&self) -> Vec<String> {
            self.delivered
                .lock()
                .expect("delivered lock")
                .iter()
                .map(|event| event.event_id.clone())
                .collect()
        }
    }

    #[async_trait]
    impl MeteringSink for GatedSink {
        async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()> {
            let call_num = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            if self.gate_armed.swap(false, Ordering::SeqCst) {
                self.entered.notify_one();
                self.release.notified().await;
            }
            let gate_from = self.post_flush_gate_from_call.load(Ordering::SeqCst);
            if gate_from > 0 && call_num >= gate_from {
                loop {
                    let notified = self.post_flush_release.notified();
                    let current_gate = self.post_flush_gate_from_call.load(Ordering::SeqCst);
                    if current_gate == 0 || call_num < current_gate {
                        break;
                    }
                    notified.await;
                }
            }
            self.delivered
                .lock()
                .expect("delivered lock")
                .extend_from_slice(events);
            Ok(())
        }
    }

    enum FailureMode {
        Transient { fail_attempts: usize },
        Persistent,
        NonRetryableInvalid,
    }

    struct FailingTestSink {
        mode: FailureMode,
        attempts: AtomicUsize,
        first_failure_seen: Arc<Notify>,
        delivered: Mutex<Vec<UsageEvent>>,
    }

    impl FailingTestSink {
        fn new(mode: FailureMode) -> (Self, Arc<Notify>) {
            let first_failure_seen = Arc::new(Notify::new());
            (
                Self {
                    mode,
                    attempts: AtomicUsize::new(0),
                    first_failure_seen: first_failure_seen.clone(),
                    delivered: Mutex::new(Vec::new()),
                },
                first_failure_seen,
            )
        }

        fn attempts(&self) -> usize {
            self.attempts.load(Ordering::SeqCst)
        }

        fn delivered_ids(&self) -> Vec<String> {
            self.delivered
                .lock()
                .expect("delivered lock")
                .iter()
                .map(|event| event.event_id.clone())
                .collect()
        }
    }

    #[async_trait]
    impl MeteringSink for FailingTestSink {
        async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()> {
            let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
            match self.mode {
                FailureMode::Transient { fail_attempts } => {
                    if attempt < fail_attempts {
                        if attempt == 0 {
                            self.first_failure_seen.notify_one();
                        }
                        return Err(Error::Dependency("transient sink outage".into()));
                    }
                    self.delivered
                        .lock()
                        .expect("delivered lock")
                        .extend_from_slice(events);
                    Ok(())
                }
                FailureMode::Persistent => {
                    if attempt == 0 {
                        self.first_failure_seen.notify_one();
                    }
                    Err(Error::Dependency("persistent sink outage".into()))
                }
                FailureMode::NonRetryableInvalid => {
                    if attempt == 0 {
                        self.first_failure_seen.notify_one();
                    }
                    Err(Error::Invalid("malformed sink payload".into()))
                }
            }
        }
    }

    #[tokio::test]
    async fn queue_overflow_under_blocked_sink_never_blocks_and_flushes_remaining_events() {
        let metrics = Arc::new(Metrics::default());
        let (sink, entered, release) = GatedSink::new();
        let sink = Arc::new(sink);
        let queue_capacity = 4;
        let batch_size = 2;
        let meter = UsageMeter::new(
            sink.clone(),
            metrics.clone(),
            batch_size,
            queue_capacity,
            Duration::from_secs(60),
        )
        .unwrap();

        // First event is dequeued by the worker, triggering flush_interval or batch? With batch_size=2,
        // send two events so batch_size is reached immediately and emit_batch blocks on the Notify gate.
        meter.record(synthetic_event("t1", "e-0"));
        meter.record(synthetic_event("t1", "e-1"));
        tokio::time::timeout(TEST_TIMEOUT, entered.notified())
            .await
            .expect("flusher must enter emit_batch");

        // Now the worker is stalled inside emit_batch and the bounded queue (cap=4) is empty.
        // Flood 10 more events; first 4 enqueue, remaining 6 drop immediately without stalling.
        for idx in 2..12 {
            meter.record(synthetic_event("t1", &format!("e-{idx}")));
        }

        let mid_stats = meter.stats();
        assert_eq!(mid_stats.submitted, 12);
        assert_eq!(mid_stats.dropped_queue_full, 6);
        assert_eq!(mid_stats.dropped_closed, 0);
        assert_eq!(mid_stats.emitted, 0);
        assert_eq!(metrics.metering_dropped_events(), 6);

        // Release the blocked sink and confirm all 6 non-dropped events flush cleanly with zero loss.
        release.notify_one();
        tokio::time::timeout(TEST_TIMEOUT, meter.flush())
            .await
            .expect("flush must complete within timeout")
            .unwrap();
        tokio::time::timeout(TEST_TIMEOUT, meter.shutdown())
            .await
            .expect("shutdown must complete within timeout")
            .unwrap();

        let final_stats = meter.stats();
        assert!(final_stats.dropped_queue_full > 0);
        assert_eq!(final_stats.submitted, 12);
        assert_eq!(final_stats.emitted, 6);
        assert_eq!(
            final_stats.submitted,
            final_stats.emitted + final_stats.dropped_queue_full
        );
        assert_eq!(final_stats.dropped_closed, 0);
        assert_eq!(final_stats.sink_errors, 0);
        assert_eq!(
            sink.delivered_ids(),
            vec!["e-0", "e-1", "e-2", "e-3", "e-4", "e-5"]
        );
        assert_eq!(metrics.metering_emitted_events(), 6);
        assert_eq!(metrics.metering_dropped_events(), 6);
        assert_eq!(metrics.metering_flush_errors(), 0);

        // Recording after shutdown drops via dropped_closed without blocking.
        meter.record(synthetic_event("t1", "e-after-close"));
        let post_close = meter.stats();
        assert_eq!(post_close.submitted, 13);
        assert_eq!(post_close.dropped_closed, 1);
        assert_eq!(metrics.metering_dropped_events(), 7);
    }

    #[tokio::test]
    async fn transient_sink_outage_recovers_via_retry_with_zero_event_loss() {
        let metrics = Arc::new(Metrics::default());
        let (sink, first_failure_seen) =
            FailingTestSink::new(FailureMode::Transient { fail_attempts: 2 });
        let sink = Arc::new(sink);
        let meter =
            UsageMeter::new(sink.clone(), metrics.clone(), 3, 8, Duration::from_secs(60)).unwrap();

        for idx in 0..4 {
            meter.record(synthetic_event("t-retry", &format!("ev-{idx}")));
        }
        // First 3 events reach batch_size=3 immediately and trigger the initial failing attempt.
        tokio::time::timeout(TEST_TIMEOUT, first_failure_seen.notified())
            .await
            .expect("initial sink failure observed");

        tokio::time::timeout(TEST_TIMEOUT, meter.flush())
            .await
            .expect("flush must recover after transient sink failures")
            .unwrap();
        tokio::time::timeout(TEST_TIMEOUT, meter.shutdown())
            .await
            .expect("shutdown must complete after recovery")
            .unwrap();

        let stats = meter.stats();
        assert_eq!(stats.submitted, 4);
        assert_eq!(stats.emitted, 4);
        assert_eq!(stats.dropped_queue_full, 0);
        assert_eq!(stats.dropped_closed, 0);
        assert_eq!(stats.dropped_sink_events, 0);
        assert_eq!(stats.sink_errors, 2);
        assert_eq!(stats.retried_batches, 1);
        assert_eq!(sink.attempts(), 4); // 2 failed + 1 recovered for batch 1, 1 for batch 2
        assert_eq!(sink.delivered_ids(), vec!["ev-0", "ev-1", "ev-2", "ev-3"]);
        assert_eq!(metrics.metering_emitted_events(), 4);
        assert_eq!(metrics.metering_flush_errors(), 0);
    }

    #[tokio::test]
    async fn persistent_sink_outage_bounds_retries_and_shutdown_does_not_hang() {
        let metrics = Arc::new(Metrics::default());
        let (sink, first_failure_seen) = FailingTestSink::new(FailureMode::Persistent);
        let sink = Arc::new(sink);
        let meter = UsageMeter::new(
            sink.clone(),
            metrics.clone(),
            2,
            16,
            Duration::from_secs(60),
        )
        .unwrap();

        for idx in 0..5 {
            meter.record(synthetic_event("t-outage", &format!("outage-{idx}")));
        }
        tokio::time::timeout(TEST_TIMEOUT, first_failure_seen.notified())
            .await
            .expect("persistent failure observed");

        tokio::time::timeout(TEST_TIMEOUT, meter.shutdown())
            .await
            .expect("shutdown must terminate boundedly during persistent sink outage")
            .unwrap();

        let stats = meter.stats();
        assert_eq!(stats.submitted, 5);
        assert_eq!(stats.emitted, 0);
        assert_eq!(stats.dropped_queue_full, 0);
        assert_eq!(stats.dropped_closed, 0);
        assert_eq!(stats.dropped_sink_events, 5);
        assert!(stats.sink_errors >= FLUSH_BATCH_MAX_ATTEMPTS as u64);
        assert!(stats.retried_batches >= 1);
        assert_eq!(
            stats.submitted,
            stats.emitted
                + stats.dropped_queue_full
                + stats.dropped_closed
                + stats.dropped_sink_events
        );
        assert_eq!(metrics.metering_emitted_events(), 0);
        assert_eq!(metrics.metering_flush_errors(), 3);
        assert!(sink.delivered_ids().is_empty());

        // Non-retryable Error::Invalid must fail immediately without retrying.
        let invalid_metrics = Arc::new(Metrics::default());
        let (invalid_sink, _) = FailingTestSink::new(FailureMode::NonRetryableInvalid);
        let invalid_sink = Arc::new(invalid_sink);
        let invalid_meter = UsageMeter::new(
            invalid_sink.clone(),
            invalid_metrics.clone(),
            2,
            4,
            Duration::from_secs(60),
        )
        .unwrap();
        invalid_meter.record(synthetic_event("t-invalid", "bad-0"));
        invalid_meter.record(synthetic_event("t-invalid", "bad-1"));
        tokio::time::timeout(TEST_TIMEOUT, invalid_meter.shutdown())
            .await
            .expect("invalid shutdown")
            .unwrap();
        let invalid_stats = invalid_meter.stats();
        assert_eq!(invalid_sink.attempts(), 1);
        assert_eq!(invalid_stats.retried_batches, 0);
        assert_eq!(invalid_stats.sink_errors, 1);
        assert_eq!(invalid_stats.dropped_sink_events, 2);
        assert_eq!(invalid_metrics.metering_flush_errors(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn flush_drains_boundedly_under_concurrent_producer_load() {
        let metrics = Arc::new(Metrics::default());
        let (sink, entered, release) = GatedSink::new();
        let sink = Arc::new(sink);
        // batch_size = 4, queue_capacity = 8 => explicit flush() can drain at most 2 batches
        // (calls #2 and #3 = 8 events) beyond paused batch 1 (call #1 = 4 events).
        let _post_flush_release = sink.arm_post_flush_gate(4);
        let meter = Arc::new(
            UsageMeter::new(sink.clone(), metrics, 4, 8, Duration::from_secs(60)).unwrap(),
        );
        let replenish_count = Arc::new(AtomicUsize::new(0));
        let hook_meter = meter.clone();
        let hook_replenishes = replenish_count.clone();
        // Deterministically replenish rx inside flush's dequeue loop so an unbounded drain
        // would pull > queue_capacity items (8), stall on call #4, and fail.
        meter.set_after_flush_dequeue_hook(Some(Arc::new(move || {
            let n = hook_replenishes.load(Ordering::SeqCst);
            if n < 24 {
                hook_replenishes.fetch_add(1, Ordering::SeqCst);
                hook_meter.record(synthetic_event("t-load", &format!("replenish-{n}")));
            }
        })));
        let barrier = Arc::new(Barrier::new(2));
        let producer_queued = Arc::new(Notify::new());
        let stop = Arc::new(AtomicBool::new(false));

        // Fill batch 1 so the flusher pauses inside GatedSink::emit_batch.
        for idx in 0..4 {
            meter.record(synthetic_event("t-load", &format!("init-{idx}")));
        }
        tokio::time::timeout(TEST_TIMEOUT, entered.notified())
            .await
            .expect("flusher must pause in batch 1");

        // Start flush() while GatedSink is paused; polling once enqueues ack_tx in flush_rx.
        let flush_fut = meter.flush();
        tokio::pin!(flush_fut);
        let mut flush_completed_early = false;
        tokio::select! {
            biased;
            res = &mut flush_fut => {
                res.unwrap();
                flush_completed_early = true;
            }
            _ = std::future::ready(()) => {}
        }
        assert!(
            !flush_completed_early,
            "flush must wait while GatedSink holds batch 1"
        );

        let producer_meter = meter.clone();
        let producer_barrier = barrier.clone();
        let producer_queued_notify = producer_queued.clone();
        let producer_stop = stop.clone();
        let producer = tokio::spawn(async move {
            producer_barrier.wait().await;
            // Flood > queue_capacity while flush() is waiting and GatedSink is paused.
            for idx in 0..16 {
                producer_meter.record(synthetic_event("t-load", &format!("overlap-{idx}")));
            }
            producer_queued_notify.notify_one();

            // Uncapped concurrent producer: only stops after flush() returns, so an unbounded
            // drain loop would stall on GatedSink's call #4 gate or spin until timeout.
            let mut idx = 0usize;
            while !producer_stop.load(Ordering::Acquire) {
                producer_meter.record(synthetic_event("t-load", &format!("load-{idx}")));
                idx += 1;
                tokio::task::yield_now().await;
            }
        });

        barrier.wait().await;
        tokio::time::timeout(TEST_TIMEOUT, producer_queued.notified())
            .await
            .expect("producer must saturate queue while flush is running");

        let live = meter.stats();
        assert!(live.dropped_queue_full > 0);
        assert!(
            live.submitted
                >= live.emitted
                    + live.dropped_queue_full
                    + live.dropped_closed
                    + live.dropped_sink_events
                    + live.ambiguous_sink_events
        );

        // Release batch 1 while call #4 remains gated: flush() must pop exactly queue_capacity (8)
        // queued events despite synchronous replenishment on each dequeue, finishing with <= 12
        // delivered events while the concurrent producer is still running.
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(5), &mut flush_fut)
            .await
            .expect("flush must drain boundedly even under continuous producer load")
            .unwrap();
        let delivered_at_flush = sink.delivered_len();
        assert_eq!(
            replenish_count.load(Ordering::SeqCst),
            8,
            "explicit flush must pop at most queue_capacity (8) events under synchronous replenishment"
        );
        assert_eq!(
            delivered_at_flush, 12,
            "explicit flush must deliver exactly batch_size + queue_capacity (4 + 8 = 12), delivered {delivered_at_flush}"
        );

        meter.set_after_flush_dequeue_hook(None);
        stop.store(true, Ordering::Release);
        sink.disarm_post_flush_gate();
        tokio::time::timeout(TEST_TIMEOUT, producer)
            .await
            .expect("producer join")
            .unwrap();
        tokio::time::timeout(TEST_TIMEOUT, meter.shutdown())
            .await
            .expect("shutdown join")
            .unwrap();

        let stats = meter.stats();
        assert!(stats.emitted >= 4);
        assert!(stats.dropped_queue_full > 0);
        assert_eq!(sink.delivered_ids().len() as u64, stats.emitted);
        assert_eq!(
            stats.submitted,
            stats.emitted
                + stats.dropped_queue_full
                + stats.dropped_closed
                + stats.dropped_sink_events
                + stats.ambiguous_sink_events
        );
    }

    enum BreakerSinkBehavior {
        RetryableOutage,
        HealthyThenFailNext { remaining_failures: usize },
        TimeoutOnFirstThenHealthy,
        UnknownOutcomeOnceThenHealthy,
    }

    struct BreakerControlSink {
        behavior: Mutex<BreakerSinkBehavior>,
        calls: AtomicUsize,
        delivered: Mutex<Vec<UsageEvent>>,
    }

    impl BreakerControlSink {
        fn new(behavior: BreakerSinkBehavior) -> Self {
            Self {
                behavior: Mutex::new(behavior),
                calls: AtomicUsize::new(0),
                delivered: Mutex::new(Vec::new()),
            }
        }

        fn set_behavior(&self, behavior: BreakerSinkBehavior) {
            *self.behavior.lock().expect("behavior lock") = behavior;
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        fn delivered_ids(&self) -> Vec<String> {
            self.delivered
                .lock()
                .expect("delivered lock")
                .iter()
                .map(|event| event.event_id.clone())
                .collect()
        }
    }

    #[async_trait]
    impl MeteringSink for BreakerControlSink {
        async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()> {
            let call_idx = self.calls.fetch_add(1, Ordering::SeqCst);
            let mut should_hang = false;
            let outcome = {
                let mut guard = self.behavior.lock().expect("behavior lock");
                match &mut *guard {
                    BreakerSinkBehavior::RetryableOutage => {
                        Err(Error::Dependency("persistent sink outage".into()))
                    }
                    BreakerSinkBehavior::HealthyThenFailNext { remaining_failures } => {
                        if *remaining_failures > 0 {
                            *remaining_failures -= 1;
                            Err(Error::Dependency("transient sink failure".into()))
                        } else {
                            Ok(())
                        }
                    }
                    BreakerSinkBehavior::TimeoutOnFirstThenHealthy => {
                        if call_idx == 0 {
                            should_hang = true;
                        }
                        Ok(())
                    }
                    BreakerSinkBehavior::UnknownOutcomeOnceThenHealthy => {
                        if call_idx == 0 {
                            Err(Error::UnknownOutcome)
                        } else {
                            Ok(())
                        }
                    }
                }
            };
            if should_hang {
                std::future::pending::<()>().await;
                unreachable!()
            }
            outcome?;
            self.delivered
                .lock()
                .expect("delivered lock")
                .extend_from_slice(events);
            Ok(())
        }
    }

    #[tokio::test]
    async fn persistent_outage_across_batches_trips_breaker_and_half_open_recovers() {
        tokio::time::pause();
        let metrics = Arc::new(Metrics::default());
        let sink = Arc::new(BreakerControlSink::new(
            BreakerSinkBehavior::RetryableOutage,
        ));
        let meter = UsageMeter::new(
            sink.clone(),
            metrics.clone(),
            2,
            16,
            Duration::from_secs(60),
        )
        .unwrap();

        // Send 3 separate full batches during outage: only batch 1 hits emit_batch (4 attempts);
        // batches 2 and 3 fail fast while the breaker is open.
        for batch in 0..3 {
            meter.record(synthetic_event("t-brk", &format!("b{batch}-0")));
            meter.record(synthetic_event("t-brk", &format!("b{batch}-1")));
            meter.flush().await.unwrap();
        }

        let outage_stats = meter.stats();
        assert_eq!(sink.calls(), FLUSH_BATCH_MAX_ATTEMPTS);
        assert_eq!(outage_stats.sink_errors, FLUSH_BATCH_MAX_ATTEMPTS as u64);
        assert_eq!(outage_stats.retried_batches, 1);
        assert_eq!(outage_stats.dropped_sink_events, 6);
        assert_eq!(outage_stats.ambiguous_sink_events, 0);
        assert_eq!(outage_stats.emitted, 0);
        assert_eq!(metrics.metering_flush_errors(), 3);

        // After cooldown, a failing half-open probe gets max_attempts=1 and re-opens the breaker.
        tokio::time::advance(SINK_BREAKER_COOLDOWN + Duration::from_millis(1)).await;
        meter.record(synthetic_event("t-brk", "probe-fail-0"));
        meter.record(synthetic_event("t-brk", "probe-fail-1"));
        meter.flush().await.unwrap();
        assert_eq!(sink.calls(), FLUSH_BATCH_MAX_ATTEMPTS + 1);

        // Immediately following batch fails fast without probing the sink.
        meter.record(synthetic_event("t-brk", "reopen-drop-0"));
        meter.record(synthetic_event("t-brk", "reopen-drop-1"));
        meter.flush().await.unwrap();
        assert_eq!(sink.calls(), FLUSH_BATCH_MAX_ATTEMPTS + 1);
        assert_eq!(meter.stats().dropped_sink_events, 10);

        // After another cooldown, half-open probe succeeds and restores full-health retries.
        sink.set_behavior(BreakerSinkBehavior::HealthyThenFailNext {
            remaining_failures: 0,
        });
        tokio::time::advance(SINK_BREAKER_COOLDOWN + Duration::from_millis(1)).await;
        meter.record(synthetic_event("t-brk", "probe-ok-0"));
        meter.record(synthetic_event("t-brk", "probe-ok-1"));
        meter.flush().await.unwrap();
        assert_eq!(sink.calls(), FLUSH_BATCH_MAX_ATTEMPTS + 2);
        assert_eq!(meter.stats().emitted, 2);

        // Subsequent batch sees a transient error and recovers via full retry budget (> 1 attempt).
        sink.set_behavior(BreakerSinkBehavior::HealthyThenFailNext {
            remaining_failures: 2,
        });
        meter.record(synthetic_event("t-brk", "healthy-0"));
        meter.record(synthetic_event("t-brk", "healthy-1"));
        meter.shutdown().await.unwrap();

        let final_stats = meter.stats();
        assert_eq!(sink.calls(), FLUSH_BATCH_MAX_ATTEMPTS + 5);
        assert_eq!(final_stats.emitted, 4);
        assert_eq!(final_stats.dropped_sink_events, 10);
        assert_eq!(final_stats.retried_batches, 2);
        assert_eq!(
            sink.delivered_ids(),
            vec!["probe-ok-0", "probe-ok-1", "healthy-0", "healthy-1"]
        );
        assert_eq!(
            final_stats.submitted,
            final_stats.emitted
                + final_stats.dropped_queue_full
                + final_stats.dropped_closed
                + final_stats.dropped_sink_events
                + final_stats.ambiguous_sink_events
        );
    }

    #[tokio::test]
    async fn ambiguous_timeout_does_not_retry_counts_ambiguous_and_opens_breaker() {
        tokio::time::pause();

        // 1. SINK_EMIT_TIMEOUT expiry maps to Error::UnknownOutcome without retry and opens breaker.
        let metrics = Arc::new(Metrics::default());
        let sink = Arc::new(BreakerControlSink::new(
            BreakerSinkBehavior::TimeoutOnFirstThenHealthy,
        ));
        let meter = UsageMeter::new(
            sink.clone(),
            metrics.clone(),
            2,
            16,
            Duration::from_secs(60),
        )
        .unwrap();

        meter.record(synthetic_event("t-ambig", "timeout-0"));
        meter.record(synthetic_event("t-ambig", "timeout-1"));
        meter.flush().await.unwrap();

        let after_timeout = meter.stats();
        assert_eq!(sink.calls(), 1);
        assert_eq!(after_timeout.retried_batches, 0);
        assert_eq!(after_timeout.sink_errors, 1);
        assert_eq!(after_timeout.ambiguous_sink_events, 2);
        assert_eq!(after_timeout.dropped_sink_events, 0);
        assert_eq!(after_timeout.emitted, 0);
        assert_eq!(metrics.metering_flush_errors(), 1);

        // Next batch fails fast into dropped_sink_events while breaker is open.
        meter.record(synthetic_event("t-ambig", "fastfail-0"));
        meter.record(synthetic_event("t-ambig", "fastfail-1"));
        meter.flush().await.unwrap();
        let while_open = meter.stats();
        assert_eq!(sink.calls(), 1);
        assert_eq!(while_open.ambiguous_sink_events, 2);
        assert_eq!(while_open.dropped_sink_events, 2);
        assert_eq!(metrics.metering_flush_errors(), 2);

        // After cooldown, half-open probe succeeds and emits cleanly.
        tokio::time::advance(SINK_BREAKER_COOLDOWN + Duration::from_millis(1)).await;
        meter.record(synthetic_event("t-ambig", "ok-0"));
        meter.record(synthetic_event("t-ambig", "ok-1"));
        meter.shutdown().await.unwrap();

        let final_stats = meter.stats();
        assert_eq!(sink.calls(), 2);
        assert_eq!(final_stats.retried_batches, 0);
        assert_eq!(final_stats.ambiguous_sink_events, 2);
        assert_eq!(final_stats.dropped_sink_events, 2);
        assert_eq!(final_stats.emitted, 2);
        assert_eq!(
            final_stats.submitted,
            final_stats.emitted
                + final_stats.dropped_queue_full
                + final_stats.dropped_closed
                + final_stats.dropped_sink_events
                + final_stats.ambiguous_sink_events
        );

        // 2. Explicit Error::UnknownOutcome from sink also skips retries and opens breaker.
        let explicit_metrics = Arc::new(Metrics::default());
        let explicit_sink = Arc::new(BreakerControlSink::new(
            BreakerSinkBehavior::UnknownOutcomeOnceThenHealthy,
        ));
        let explicit_meter = UsageMeter::new(
            explicit_sink.clone(),
            explicit_metrics.clone(),
            2,
            8,
            Duration::from_secs(60),
        )
        .unwrap();
        for idx in 0..4 {
            explicit_meter.record(synthetic_event("t-explicit", &format!("exp-{idx}")));
        }
        explicit_meter.shutdown().await.unwrap();
        let explicit_stats = explicit_meter.stats();
        assert_eq!(explicit_sink.calls(), 1);
        assert_eq!(explicit_stats.retried_batches, 0);
        assert_eq!(explicit_stats.sink_errors, 1);
        assert_eq!(explicit_stats.ambiguous_sink_events, 2);
        assert_eq!(explicit_stats.dropped_sink_events, 2);
        assert_eq!(explicit_stats.emitted, 0);
        assert_eq!(explicit_metrics.metering_flush_errors(), 2);
        assert_eq!(
            explicit_stats.submitted,
            explicit_stats.emitted
                + explicit_stats.dropped_queue_full
                + explicit_stats.dropped_closed
                + explicit_stats.dropped_sink_events
                + explicit_stats.ambiguous_sink_events
        );
    }

    #[tokio::test]
    async fn jsonl_file_sink_serializes_overlapping_and_concurrent_writes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("serialized.jsonl");
        let sink = Arc::new(JsonlFileSink::new(&path).unwrap());

        // 1. Holding write_lock (simulating an in-flight timed-out blocking write) blocks the next
        // emit_batch until the in-flight write releases the lock.
        let held = Arc::clone(&sink.write_lock).lock_owned().await;
        let blocked_sink = Arc::clone(&sink);
        let writer = tokio::spawn(async move {
            blocked_sink
                .emit_batch(&[synthetic_event("t-lock", "held-0")])
                .await
        });
        tokio::task::yield_now().await;
        assert!(
            !path.exists(),
            "emit_batch must wait on write_lock before touching the JSONL file"
        );
        drop(held);
        tokio::time::timeout(TEST_TIMEOUT, writer)
            .await
            .expect("writer completes once lock releases")
            .unwrap()
            .unwrap();

        // 2. Concurrent multi-task emit_batch calls append complete, non-interleaved JSONL lines.
        let mut handles = Vec::new();
        for task_id in 0..8usize {
            let task_sink = Arc::clone(&sink);
            handles.push(tokio::spawn(async move {
                let batch: Vec<UsageEvent> = (0..10)
                    .map(|idx| synthetic_event("t-conc", &format!("t{task_id}-e{idx}")))
                    .collect();
                task_sink.emit_batch(&batch).await.unwrap();
            }));
        }
        for handle in handles {
            tokio::time::timeout(TEST_TIMEOUT, handle)
                .await
                .expect("concurrent writer task")
                .unwrap();
        }

        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).expect("non-interleaved valid JSONL line"))
            .collect();
        assert_eq!(lines.len(), 81);
        assert_eq!(lines[0]["event_id"], Value::String("held-0".into()));
    }

    #[tokio::test]
    async fn drop_without_explicit_shutdown_drains_queued_events() {
        let metrics = Arc::new(Metrics::default());
        let sink = Arc::new(InMemoryRollupSink::new());
        let meter =
            UsageMeter::new(sink.clone(), metrics.clone(), 4, 8, Duration::from_secs(60)).unwrap();
        meter.record(synthetic_event("t-drop", "d-0"));
        meter.record(synthetic_event("t-drop", "d-1"));
        drop(meter);

        // Give the background flusher task a bounded moment to process the drop notification.
        let deadline = tokio::time::Instant::now() + TEST_TIMEOUT;
        loop {
            if sink.tenant("t-drop").is_some_and(|r| r.events == 2) {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "worker must drain queued events on Drop"
            );
            tokio::task::yield_now().await;
        }
        assert_eq!(metrics.metering_emitted_events(), 2);
    }

    #[tokio::test]
    async fn replay_deduplication_and_jsonl_roundtrip_persistence() {
        // 1. deterministic_event_id stability and domain separation.
        let id_a1 = deterministic_event_id("req-replay-1", "query", 0);
        let id_a2 = deterministic_event_id("req-replay-1", "query", 0);
        let id_b = deterministic_event_id("req-replay-1", "query", 1);
        let id_boundary_1 = deterministic_event_id("ab", "c", 0);
        let id_boundary_2 = deterministic_event_id("a", "bc", 0);
        assert_eq!(id_a1, id_a2);
        assert_ne!(id_a1, id_b);
        assert_ne!(id_boundary_1, id_boundary_2);

        // 2. Replay deduplication across flushed & restarted meters sharing InMemoryRollupSink.
        let rollup_sink = Arc::new(InMemoryRollupSink::new());
        let metrics = Arc::new(Metrics::default());
        let ev1 = UsageEvent {
            event_id: deterministic_event_id("req-100", "upsert", 0),
            written_bytes: 512,
            written_vectors: 2,
            queried_bytes: 0,
            scanned_vectors: 0,
            operation: "upsert",
            ..synthetic_event("tenant-replay", "unused")
        };
        let ev2 = UsageEvent {
            event_id: deterministic_event_id("req-101", "query", 0),
            queried_bytes: 256,
            scanned_vectors: 8,
            lexical_docs_scored: 3,
            ..synthetic_event("tenant-replay", "unused")
        };

        let meter_a = UsageMeter::new(
            rollup_sink.clone(),
            metrics.clone(),
            2,
            8,
            Duration::from_secs(60),
        )
        .unwrap();
        meter_a.record(ev1.clone());
        meter_a.record(ev1.clone()); // in-batch duplicate
        meter_a.record(ev2.clone());
        tokio::time::timeout(TEST_TIMEOUT, meter_a.shutdown())
            .await
            .expect("meter_a shutdown")
            .unwrap();

        // Simulate replayed delivery through a second meter instance.
        let meter_b =
            UsageMeter::new(rollup_sink.clone(), metrics, 2, 8, Duration::from_secs(60)).unwrap();
        meter_b.record(ev1.clone());
        meter_b.record(ev2.clone());
        tokio::time::timeout(TEST_TIMEOUT, meter_b.shutdown())
            .await
            .expect("meter_b shutdown")
            .unwrap();

        let rollup = rollup_sink.tenant("tenant-replay").expect("tenant rollup");
        assert_eq!(rollup.events, 2);
        assert_eq!(rollup.operations, 2);
        assert_eq!(rollup.operation_counts.get("upsert"), Some(&1));
        assert_eq!(rollup.operation_counts.get("query"), Some(&1));
        assert_eq!(rollup.written_bytes, 512);
        assert_eq!(rollup.written_vectors, 2);
        assert_eq!(rollup.queried_bytes, 256);
        assert_eq!(rollup.scanned_vectors, 8);
        assert_eq!(rollup.lexical_docs_scored, 3);

        // 3. JsonlFileSink round-trip persistence & append across meter lifecycles.
        let dir = tempfile::tempdir().unwrap();
        let jsonl_path = dir.path().join("metering").join("events.jsonl");

        let jsonl_sink_1 = Arc::new(JsonlFileSink::new(&jsonl_path).unwrap());
        let jsonl_metrics_1 = Arc::new(Metrics::default());
        let jsonl_meter_1 = UsageMeter::new(
            jsonl_sink_1,
            jsonl_metrics_1.clone(),
            2,
            8,
            Duration::from_secs(60),
        )
        .unwrap();
        jsonl_meter_1.record(ev1.clone());
        jsonl_meter_1.emit_storage_snapshot(
            "tenant-replay",
            "default",
            &QuotaUsage {
                indexes: 1,
                live_records: 2,
                logical_bytes: 1024,
                reserved_physical_bytes: 2048,
                maintenance_reserved_physical_bytes: 0,
            },
            SURFACE_NATIVE,
        );
        tokio::time::timeout(TEST_TIMEOUT, jsonl_meter_1.flush())
            .await
            .expect("jsonl flush")
            .unwrap();
        tokio::time::timeout(TEST_TIMEOUT, jsonl_meter_1.shutdown())
            .await
            .expect("jsonl shutdown")
            .unwrap();
        assert_eq!(jsonl_meter_1.stats().submitted, 2);
        assert_eq!(jsonl_meter_1.stats().emitted, 2);
        assert_eq!(jsonl_meter_1.stats().sink_errors, 0);

        let jsonl_sink_2 = Arc::new(JsonlFileSink::new(&jsonl_path).unwrap());
        let jsonl_meter_2 = UsageMeter::new(
            jsonl_sink_2,
            Arc::new(Metrics::default()),
            2,
            8,
            Duration::from_secs(60),
        )
        .unwrap();
        jsonl_meter_2.record(ev2.clone());
        tokio::time::timeout(TEST_TIMEOUT, jsonl_meter_2.shutdown())
            .await
            .expect("jsonl shutdown 2")
            .unwrap();

        let content = std::fs::read_to_string(&jsonl_path).unwrap();
        let parsed: Vec<Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid JSONL line"))
            .collect();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0]["event_id"], Value::String(ev1.event_id));
        assert_eq!(parsed[0]["operation"], Value::String("upsert".into()));
        assert_eq!(parsed[0]["written_bytes"], serde_json::json!(512));
        assert_eq!(
            parsed[1]["operation"],
            Value::String("storage_snapshot".into())
        );
        assert_eq!(parsed[1]["storage_logical_bytes"], serde_json::json!(1024));
        assert_eq!(parsed[2]["event_id"], Value::String(ev2.event_id));
        assert_eq!(parsed[2]["queried_bytes"], serde_json::json!(256));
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
        assert_eq!(
            s3v_proto::full_jitter_duration(Duration::ZERO),
            Duration::ZERO
        );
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

    #[tokio::test]
    async fn jsonl_sync_failure_after_append_does_not_retry_or_duplicate() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sync-fail.jsonl");
        let sink = Arc::new(JsonlFileSink::new(&path).unwrap());
        sink.arm_sync_failure_once();

        let metrics = Arc::new(Metrics::default());
        let meter =
            UsageMeter::new(sink.clone(), metrics.clone(), 2, 8, Duration::from_secs(60)).unwrap();

        meter.record(synthetic_event("t-sync", "sync-e1"));
        meter.record(synthetic_event("t-sync", "sync-e2"));
        meter.record(synthetic_event("t-sync", "sync-e3"));
        meter.record(synthetic_event("t-sync", "sync-e4"));
        tokio::time::timeout(TEST_TIMEOUT, meter.shutdown())
            .await
            .expect("shutdown join")
            .unwrap();

        let stats = meter.stats();
        assert_eq!(stats.submitted, 4);
        assert_eq!(stats.emitted, 0);
        assert_eq!(
            stats.retried_batches, 0,
            "post-append sync failure must return UnknownOutcome and never retry"
        );
        assert_eq!(stats.sink_errors, 1);
        assert_eq!(stats.ambiguous_sink_events, 2);
        assert_eq!(
            stats.dropped_sink_events, 2,
            "second batch must fail fast while breaker is open"
        );
        assert_eq!(metrics.metering_flush_errors(), 2);

        let lines: Vec<String> = fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(
            lines.len(),
            2,
            "appended batch must appear exactly once on disk without duplicate retries: {lines:?}"
        );
        let parsed_ids: Vec<String> = lines
            .iter()
            .map(|line| {
                let value: Value = serde_json::from_str(line).unwrap();
                value["event_id"].as_str().unwrap().to_owned()
            })
            .collect();
        assert_eq!(parsed_ids, vec!["sync-e1", "sync-e2"]);
    }

    #[tokio::test]
    async fn rollup_preserves_unobserved_none_vs_zero_and_sums_observed_io_counters() {
        let sink = InMemoryRollupSink::new();

        // 1. All unobserved events remain None (distinct from Some(0)).
        let unobs = synthetic_event("t-unobs", "u-1");
        sink.emit_batch(&[unobs]).await.unwrap();
        let r_unobs = sink.tenant("t-unobs").unwrap();
        assert_eq!(r_unobs.physical_gets, None);
        assert_eq!(r_unobs.storage_bytes_read, None);
        assert_eq!(r_unobs.cache_hits, None);
        assert_eq!(r_unobs.reranked_rows, None);
        assert_eq!(r_unobs.observed_io_events, 0);

        // 2. Explicit zero activity is preserved as Some(0).
        let zero = UsageEvent {
            physical_gets: Some(0),
            storage_bytes_read: Some(0),
            cache_hits: Some(0),
            reranked_rows: Some(0),
            ..synthetic_event("t-zero", "z-1")
        };
        sink.emit_batch(&[zero]).await.unwrap();
        let r_zero = sink.tenant("t-zero").unwrap();
        assert_eq!(r_zero.physical_gets, Some(0));
        assert_eq!(r_zero.storage_bytes_read, Some(0));
        assert_eq!(r_zero.cache_hits, Some(0));
        assert_eq!(r_zero.reranked_rows, Some(0));
        assert_eq!(r_zero.observed_io_events, 1);

        // 3. Mixed None + observed events sum only observed values and deduplicate event_id.
        let m1 = UsageEvent {
            physical_gets: Some(3),
            storage_bytes_read: Some(4096),
            cache_hits: Some(1),
            reranked_rows: Some(12),
            ..synthetic_event("t-mix", "m-1")
        };
        let m2 = synthetic_event("t-mix", "m-2"); // unobserved None
        let m3 = UsageEvent {
            physical_gets: Some(2),
            storage_bytes_read: Some(1024),
            cache_hits: Some(4),
            reranked_rows: Some(8),
            ..synthetic_event("t-mix", "m-3")
        };
        sink.emit_batch(&[m1.clone(), m1, m2, m3]).await.unwrap();
        let r_mix = sink.tenant("t-mix").unwrap();
        assert_eq!(r_mix.events, 3);
        assert_eq!(r_mix.physical_gets, Some(5));
        assert_eq!(r_mix.storage_bytes_read, Some(5120));
        assert_eq!(r_mix.cache_hits, Some(5));
        assert_eq!(r_mix.reranked_rows, Some(20));
        assert_eq!(r_mix.observed_io_events, 2);

        // Wire JSON preserves null for unobserved None vs 0 for explicit zero.
        let unobs_json: Value = serde_json::to_value(synthetic_event("t-json", "j-1")).unwrap();
        assert!(unobs_json["physical_gets"].is_null());
        assert!(unobs_json["storage_bytes_read"].is_null());
        assert!(unobs_json["cache_hits"].is_null());
        assert!(unobs_json["reranked_rows"].is_null());
    }
}
