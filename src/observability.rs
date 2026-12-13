//! Configurable structured observability export pipeline.
//!
//! Supports zero-overhead noop mode, structured stdout JSON lines, OpenSearch `_bulk` /
//! generic HTTP NDJSON shipping, and OTLP/HTTP trace span export for OSS, managed, and
//! enterprise deployments. Request paths only enqueue via [`ObservabilityPipeline::record`]
//! (`try_send`); formatting and HTTP retries run exclusively on a background task.
use crate::{Error, Result, config::server::ObservabilitySection, metrics::Metrics};
use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    io::Write as _,
    net::{Ipv4Addr, Ipv6Addr},
    sync::{Arc, Mutex, RwLock, Weak},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};
use url::{Host, Url};

pub const OBSERVABILITY_AUTH_HEADER_ENV: &str = "S3SEARCH_OBSERVABILITY_AUTH_HEADER";

const SINK_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const SINK_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const SINK_POOL_MAX_IDLE_PER_HOST: usize = 4;
const SINK_TOTAL_TIMEOUT: Duration = Duration::from_secs(15);
const SINK_MAX_ATTEMPTS: usize = 3;
const SINK_RETRY_BASE_MS: u64 = 25;
const MAX_SINK_RESPONSE_BYTES: usize = 1024 * 1024;
static GLOBAL_PIPELINE: RwLock<Option<Weak<ObservabilityPipeline>>> = RwLock::new(None);

/// Install the process-wide observability pipeline for operational logging helpers.
pub fn install_global(pipeline: &Arc<ObservabilityPipeline>) {
    if let Ok(mut slot) = GLOBAL_PIPELINE.write() {
        *slot = Some(Arc::downgrade(pipeline));
    }
}

/// Emit a structured operational log line routed through the active global
/// [`ObservabilityPipeline`] when enabled, or formatted JSON to stderr as fallback.
pub fn emit_operational_log(
    level: &'static str,
    event_type: &'static str,
    message: impl Into<String>,
    fields: serde_json::Value,
) {
    let message = message.into();
    let pipeline = GLOBAL_PIPELINE
        .read()
        .ok()
        .and_then(|slot| slot.as_ref().and_then(Weak::upgrade))
        .filter(|pipeline| pipeline.is_enabled());
    if let Some(pipeline) = pipeline {
        let mut attributes = BTreeMap::new();
        if let serde_json::Value::Object(map) = fields {
            for (k, v) in map {
                attributes.insert(k, v);
            }
        }
        pipeline.record(ObservabilityEvent {
            timestamp_ms: ObservabilityEvent::now_ms(),
            service: "s3search".into(),
            level: level.into(),
            event_type: event_type.into(),
            tenant_id: None,
            index_id: None,
            trace_id: None,
            span_id: None,
            duration_ms: None,
            status_code: None,
            message,
            attributes,
        });
        return;
    }
    eprintln!(
        "{}",
        serde_json::json!({
            "api_version": 1,
            "level": level,
            "event": event_type,
            "message": message,
            "fields": fields,
        })
    );
}

/// Single structured operational log/span event emitted on hot or background paths.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ObservabilityEvent {
    pub timestamp_ms: u64,
    pub service: String,
    pub level: String,
    pub event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub span_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_code: Option<u16>,
    pub message: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, serde_json::Value>,
}

impl ObservabilityEvent {
    pub fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }

    pub fn info(
        service: impl Into<String>,
        event_type: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            timestamp_ms: Self::now_ms(),
            service: service.into(),
            level: "info".into(),
            event_type: event_type.into(),
            tenant_id: None,
            index_id: None,
            trace_id: None,
            span_id: None,
            duration_ms: None,
            status_code: None,
            message: message.into(),
            attributes: BTreeMap::new(),
        }
    }
}

/// Destination for batches of [`ObservabilityEvent`].
#[async_trait]
pub trait ObservabilitySink: Send + Sync {
    async fn emit_batch(&self, events: &[ObservabilityEvent]) -> Result<()>;
}

/// Emits one JSON line per event to `stdout`.
#[derive(Debug, Default)]
pub struct StdoutJsonSink;

#[async_trait]
impl ObservabilitySink for StdoutJsonSink {
    async fn emit_batch(&self, events: &[ObservabilityEvent]) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let mut buf = Vec::with_capacity(events.len() * 256);
        for event in events {
            serde_json::to_writer(&mut buf, event).map_err(|err| {
                Error::Invalid(format!("failed to serialize observability event: {err}"))
            })?;
            buf.push(b'\n');
        }
        tokio::task::spawn_blocking(move || -> Result<()> {
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(&buf).map_err(|err| {
                Error::Dependency(format!("stdout observability write failed: {err}"))
            })?;
            stdout.flush().map_err(|err| {
                Error::Dependency(format!("stdout observability flush failed: {err}"))
            })
        })
        .await
        .map_err(|_| Error::Dependency("stdout observability write task failed".into()))?
    }
}

/// Ships event batches to OpenSearch `_bulk` (`application/x-ndjson`) or an HTTP NDJSON collector.
pub struct OpenSearchBulkSink {
    endpoint: String,
    index_prefix: String,
    ndjson_only: bool,
    auth_header: Option<(HeaderName, HeaderValue)>,
    client: reqwest::Client,
}

impl OpenSearchBulkSink {
    pub fn new(
        base_url: &str,
        index_prefix: impl Into<String>,
        auth_header: Option<String>,
    ) -> Result<Self> {
        let auth_header = auth_header.map(zeroize::Zeroizing::new);
        Self::build(
            base_url,
            index_prefix.into(),
            false,
            auth_header.as_deref().map(String::as_str),
        )
    }

    pub fn new_http_ndjson(
        url: &str,
        index_prefix: impl Into<String>,
        auth_header: Option<String>,
    ) -> Result<Self> {
        let auth_header = auth_header.map(zeroize::Zeroizing::new);
        Self::build(
            url,
            index_prefix.into(),
            true,
            auth_header.as_deref().map(String::as_str),
        )
    }

    fn build(
        raw_url: &str,
        index_prefix: String,
        ndjson_only: bool,
        auth_header: Option<&str>,
    ) -> Result<Self> {
        let parsed = validate_sink_url("observability.opensearch_url", raw_url)?;
        if index_prefix.trim().is_empty() {
            return Err(Error::Invalid(
                "observability.opensearch_index_prefix must not be empty".into(),
            ));
        }
        let endpoint = if ndjson_only {
            parsed.to_string()
        } else {
            let trimmed = parsed.as_str().trim_end_matches('/');
            if trimmed.ends_with("/_bulk") {
                trimmed.to_string()
            } else {
                format!("{trimmed}/_bulk")
            }
        };
        let auth_header = parse_auth_header(auth_header)?;
        Ok(Self {
            endpoint,
            index_prefix,
            ndjson_only,
            auth_header,
            client: build_sink_http_client()?,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    fn encode_body(&self, events: &[ObservabilityEvent]) -> Result<Bytes> {
        let mut out = String::with_capacity(events.len() * 320);
        for event in events {
            if !self.ndjson_only {
                let date_suffix = format_utc_date(event.timestamp_ms);
                let _ = writeln!(
                    out,
                    r#"{{"index":{{"_index":"{}-{}"}}}}"#,
                    self.index_prefix, date_suffix
                );
            }
            let line = serde_json::to_string(event).map_err(|err| {
                Error::Invalid(format!("failed to serialize observability event: {err}"))
            })?;
            out.push_str(&line);
            out.push('\n');
        }
        Ok(Bytes::from(out))
    }
}

#[async_trait]
impl ObservabilitySink for OpenSearchBulkSink {
    async fn emit_batch(&self, events: &[ObservabilityEvent]) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let body = self.encode_body(events)?;
        let resp_body = post_with_retries(
            &self.client,
            &self.endpoint,
            "application/x-ndjson",
            self.auth_header.as_ref(),
            body,
            "observability OpenSearch sink",
        )
        .await?;
        if !self.ndjson_only
            && !resp_body.is_empty()
            && let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&resp_body)
            && parsed.get("errors").and_then(|v| v.as_bool()) == Some(true)
        {
            return Err(Error::Dependency(
                "observability OpenSearch _bulk response reported item errors".into(),
            ));
        }
        Ok(())
    }
}

/// Ships event batches as OTLP/HTTP JSON (`ExportTraceServiceRequest`) spans.
pub struct OtlpHttpSink {
    endpoint: String,
    service_name: String,
    auth_header: Option<(HeaderName, HeaderValue)>,
    client: reqwest::Client,
}

impl OtlpHttpSink {
    pub fn new(
        endpoint: &str,
        service_name: impl Into<String>,
        auth_header: Option<String>,
    ) -> Result<Self> {
        let auth_header = auth_header.map(zeroize::Zeroizing::new);
        Self::build_with_auth(
            endpoint,
            service_name.into(),
            auth_header.as_deref().map(String::as_str),
        )
    }

    fn build_with_auth(
        endpoint: &str,
        service_name: String,
        auth_header: Option<&str>,
    ) -> Result<Self> {
        let parsed = validate_sink_url("observability.otlp_endpoint", endpoint)?;
        if service_name.trim().is_empty() {
            return Err(Error::Invalid(
                "observability.service_name must not be empty".into(),
            ));
        }
        Ok(Self {
            endpoint: parsed.to_string(),
            service_name,
            auth_header: parse_auth_header(auth_header)?,
            client: build_sink_http_client()?,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    fn encode_otlp_payload(&self, events: &[ObservabilityEvent]) -> Result<Bytes> {
        let spans: Vec<serde_json::Value> = events
            .iter()
            .enumerate()
            .map(|(idx, event)| {
                let start_ns = u128::from(event.timestamp_ms) * 1_000_000;
                let dur_ns = u128::from(event.duration_ms.unwrap_or(0)) * 1_000_000;
                let end_ns = start_ns + dur_ns;
                let trace_id = normalize_hex_id(
                    event.trace_id.as_deref(),
                    &format!("{}:{idx}:{}", event.service, event.timestamp_ms),
                    32,
                );
                let span_id = normalize_hex_id(
                    event.span_id.as_deref(),
                    &format!("{}:{idx}:{}", event.event_type, event.timestamp_ms),
                    16,
                );
                let mut attrs = vec![
                    otlp_kv("s3search.event_type", &event.event_type),
                    otlp_kv("s3search.level", &event.level),
                    otlp_kv("s3search.message", &event.message),
                ];
                if let Some(tenant) = &event.tenant_id {
                    attrs.push(otlp_kv("s3search.tenant_id", tenant));
                }
                if let Some(index_id) = &event.index_id {
                    attrs.push(otlp_kv("s3search.index_id", index_id));
                }
                if let Some(code) = event.status_code {
                    attrs.push(serde_json::json!({
                        "key": "http.status_code",
                        "value": { "intValue": code.to_string() }
                    }));
                }
                for (k, v) in &event.attributes {
                    let rendered = match v {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    attrs.push(otlp_kv(k, &rendered));
                }
                serde_json::json!({
                    "traceId": trace_id,
                    "spanId": span_id,
                    "name": event.event_type,
                    "kind": 1,
                    "startTimeUnixNano": start_ns.to_string(),
                    "endTimeUnixNano": end_ns.to_string(),
                    "attributes": attrs,
                })
            })
            .collect();

        let body = serde_json::json!({
            "resourceSpans": [{
                "resource": {
                    "attributes": [
                        otlp_kv("service.name", &self.service_name),
                        otlp_kv("service.version", env!("CARGO_PKG_VERSION")),
                    ]
                },
                "scopeSpans": [{
                    "scope": {
                        "name": "s3search.observability",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "spans": spans,
                }]
            }]
        });
        serde_json::to_vec(&body)
            .map(Bytes::from)
            .map_err(|err| Error::Invalid(format!("failed to serialize OTLP batch: {err}")))
    }
}

#[async_trait]
impl ObservabilitySink for OtlpHttpSink {
    async fn emit_batch(&self, events: &[ObservabilityEvent]) -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let body = self.encode_otlp_payload(events)?;
        let _ = post_with_retries(
            &self.client,
            &self.endpoint,
            "application/json",
            self.auth_header.as_ref(),
            body,
            "observability OTLP sink",
        )
        .await?;
        Ok(())
    }
}

/// Forwards every event batch to multiple configured sinks.
pub struct FanoutSink {
    sinks: Vec<Arc<dyn ObservabilitySink>>,
}

impl FanoutSink {
    pub fn new(sinks: Vec<Arc<dyn ObservabilitySink>>) -> Self {
        Self { sinks }
    }
}

#[async_trait]
impl ObservabilitySink for FanoutSink {
    async fn emit_batch(&self, events: &[ObservabilityEvent]) -> Result<()> {
        if events.is_empty() || self.sinks.is_empty() {
            return Ok(());
        }
        let mut first_err: Option<Error> = None;
        for sink in &self.sinks {
            if let Err(err) = sink.emit_batch(events).await
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Non-blocking bounded channel feeding a single background batch flusher.
pub struct ObservabilityPipeline {
    tx: Mutex<Option<mpsc::Sender<ObservabilityEvent>>>,
    flush_tx: Option<mpsc::Sender<oneshot::Sender<()>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
    metrics: Arc<Metrics>,
}

impl ObservabilityPipeline {
    pub fn noop(metrics: Arc<Metrics>) -> Self {
        Self {
            tx: Mutex::new(None),
            flush_tx: None,
            handle: Mutex::new(None),
            metrics,
        }
    }

    pub fn new(
        sink: Arc<dyn ObservabilitySink>,
        metrics: Arc<Metrics>,
        queue_capacity: usize,
        batch_size: usize,
        flush_interval: Duration,
    ) -> Result<Self> {
        if queue_capacity == 0 || batch_size == 0 || queue_capacity < batch_size {
            return Err(Error::Invalid(
                "observability queue_capacity and batch_size must be positive with queue_capacity >= batch_size"
                    .into(),
            ));
        }
        let (tx, rx) = mpsc::channel(queue_capacity);
        let (flush_tx, flush_rx) = mpsc::channel(16);
        let worker_metrics = Arc::clone(&metrics);
        let handle = tokio::spawn(run_flusher(
            sink,
            worker_metrics,
            rx,
            flush_rx,
            batch_size,
            flush_interval,
        ));
        Ok(Self {
            tx: Mutex::new(Some(tx)),
            flush_tx: Some(flush_tx),
            handle: Mutex::new(Some(handle)),
            metrics,
        })
    }

    pub fn from_config(cfg: &ObservabilitySection, metrics: Arc<Metrics>) -> Result<Self> {
        cfg.validate()?;
        let auth_header = std::env::var(OBSERVABILITY_AUTH_HEADER_ENV)
            .ok()
            .map(zeroize::Zeroizing::new)
            .filter(|v| !v.trim().is_empty());

        let mut sinks: Vec<Arc<dyn ObservabilitySink>> = Vec::new();
        match cfg.log_sink.as_str() {
            "none" => {}
            "stdout_json" => sinks.push(Arc::new(StdoutJsonSink)),
            "opensearch_bulk" => {
                let url = cfg.opensearch_url.as_deref().ok_or_else(|| {
                    Error::Invalid("observability.opensearch_url is required".into())
                })?;
                sinks.push(Arc::new(OpenSearchBulkSink::build(
                    url,
                    cfg.opensearch_index_prefix.clone(),
                    false,
                    auth_header.as_deref().map(String::as_str),
                )?));
            }
            "http_ndjson" => {
                let url = cfg.opensearch_url.as_deref().ok_or_else(|| {
                    Error::Invalid("observability.opensearch_url is required".into())
                })?;
                sinks.push(Arc::new(OpenSearchBulkSink::build(
                    url,
                    cfg.opensearch_index_prefix.clone(),
                    true,
                    auth_header.as_deref().map(String::as_str),
                )?));
            }
            other => {
                return Err(Error::Invalid(format!(
                    "unsupported observability.log_sink {other}"
                )));
            }
        }
        if let Some(otlp_url) = cfg.otlp_endpoint.as_deref() {
            sinks.push(Arc::new(OtlpHttpSink::build_with_auth(
                otlp_url,
                cfg.service_name.clone(),
                auth_header.as_deref().map(String::as_str),
            )?));
        }

        if sinks.is_empty() {
            return Ok(Self::noop(metrics));
        }
        let sink: Arc<dyn ObservabilitySink> = if sinks.len() == 1 {
            sinks.remove(0)
        } else {
            Arc::new(FanoutSink::new(sinks))
        };
        Self::new(
            sink,
            metrics,
            cfg.queue_capacity,
            cfg.batch_size,
            Duration::from_millis(cfg.flush_interval_ms),
        )
    }

    pub fn is_enabled(&self) -> bool {
        self.tx
            .lock()
            .expect("observability tx lock poisoned")
            .is_some()
    }

    /// Non-blocking enqueue from API or worker code; drops are counted in Prometheus metrics.
    pub fn record(&self, event: ObservabilityEvent) {
        let sender = {
            let guard = self.tx.lock().expect("observability tx lock poisoned");
            guard.as_ref().cloned()
        };
        let Some(tx) = sender else {
            return;
        };
        match tx.try_send(event) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.metrics.record_observability_dropped(1);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.metrics.record_observability_dropped(1);
            }
        }
    }

    pub async fn flush(&self) {
        let Some(flush_tx) = &self.flush_tx else {
            return;
        };
        let (ack_tx, ack_rx) = oneshot::channel();
        if flush_tx.send(ack_tx).await.is_ok() {
            let _ = ack_rx.await;
        }
    }

    pub async fn shutdown(&self) {
        {
            let mut guard = self.tx.lock().expect("observability tx lock poisoned");
            guard.take();
        }
        let handle = self
            .handle
            .lock()
            .expect("observability handle lock poisoned")
            .take();
        if let Some(handle) = handle {
            let _ = handle.await;
        }
    }
}

async fn emit_chunks(
    sink: &Arc<dyn ObservabilitySink>,
    metrics: &Arc<Metrics>,
    buffer: &mut Vec<ObservabilityEvent>,
    batch_size: usize,
) {
    while !buffer.is_empty() {
        let end = buffer.len().min(batch_size);
        let chunk: Vec<ObservabilityEvent> = buffer.drain(..end).collect();
        match sink.emit_batch(&chunk).await {
            Ok(()) => metrics.record_observability_emitted(chunk.len() as u64),
            Err(_) => metrics.record_observability_flush_error(),
        }
    }
}

async fn run_flusher(
    sink: Arc<dyn ObservabilitySink>,
    metrics: Arc<Metrics>,
    mut rx: mpsc::Receiver<ObservabilityEvent>,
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

fn build_sink_http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .tls_version_min(reqwest::tls::Version::TLS_1_3)
        .connect_timeout(SINK_CONNECT_TIMEOUT)
        .pool_max_idle_per_host(SINK_POOL_MAX_IDLE_PER_HOST)
        .timeout(SINK_REQUEST_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .build()
        .map_err(|err| Error::Dependency(format!("failed to build observability client: {err}")))
}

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

fn sink_retry_cap(attempt: usize) -> Duration {
    if attempt == 0 {
        return Duration::ZERO;
    }
    let shift = u32::try_from((attempt - 1).min(10)).unwrap_or(10);
    Duration::from_millis(SINK_RETRY_BASE_MS.saturating_mul(1_u64 << shift))
}

fn sink_retry_backoff(attempt: usize) -> Duration {
    full_jitter_backoff(sink_retry_cap(attempt))
}

fn validate_sink_url(name: &str, raw: &str) -> Result<Url> {
    let parsed =
        Url::parse(raw).map_err(|_| Error::Invalid(format!("{name} must be a valid URL")))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host().is_none() {
        return Err(Error::Invalid(format!(
            "{name} must be an http:// or https:// URL with a host"
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() || parsed.fragment().is_some() {
        return Err(Error::Invalid(format!(
            "{name} must not contain inline credentials or fragments"
        )));
    }
    if parsed.scheme() != "https" && !is_loopback_host(&parsed) {
        return Err(Error::Invalid(format!(
            "{name} must use https unless targeting a loopback host"
        )));
    }
    Ok(parsed)
}

fn is_loopback_host(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip == Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(ip)) => ip == Ipv6Addr::LOCALHOST,
        None => false,
    }
}

fn parse_auth_header(raw: Option<&str>) -> Result<Option<(HeaderName, HeaderValue)>> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let mut value = HeaderValue::from_str(text).map_err(|_| {
        Error::Invalid(format!(
            "{OBSERVABILITY_AUTH_HEADER_ENV} must be a valid HTTP header value"
        ))
    })?;
    value.set_sensitive(true);
    Ok(Some((AUTHORIZATION, value)))
}

async fn read_bounded_sink_response(
    mut resp: reqwest::Response,
    label: &'static str,
) -> Result<Bytes> {
    if resp
        .content_length()
        .is_some_and(|len| len > MAX_SINK_RESPONSE_BYTES as u64)
    {
        return Err(Error::Dependency(format!(
            "{label} response exceeds {MAX_SINK_RESPONSE_BYTES} byte limit"
        )));
    }
    let mut out = BytesMut::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|err| Error::Dependency(format!("{label} response read failed: {err}")))?
    {
        if out.len().saturating_add(chunk.len()) > MAX_SINK_RESPONSE_BYTES {
            return Err(Error::Dependency(format!(
                "{label} response exceeds {MAX_SINK_RESPONSE_BYTES} byte limit"
            )));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out.freeze())
}

async fn post_with_retries(
    client: &reqwest::Client,
    url: &str,
    content_type: &'static str,
    auth_header: Option<&(HeaderName, HeaderValue)>,
    body: Bytes,
    label: &'static str,
) -> Result<Bytes> {
    tokio::time::timeout(SINK_TOTAL_TIMEOUT, async {
        let mut last_err = None;
        for attempt in 0..SINK_MAX_ATTEMPTS {
            if attempt > 0 {
                tokio::time::sleep(sink_retry_backoff(attempt)).await;
            }
            let mut req = client
                .post(url)
                .header(CONTENT_TYPE, content_type)
                .body(body.clone());
            if let Some((name, val)) = auth_header {
                req = req.header(name, val);
            }
            match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    return read_bounded_sink_response(resp, label).await;
                }
                Ok(resp) => {
                    let status = resp.status();
                    let err =
                        Error::Dependency(format!("{label} returned HTTP {}", status.as_u16()));
                    if status.is_client_error() && status.as_u16() != 408 && status.as_u16() != 429
                    {
                        return Err(err);
                    }
                    last_err = Some(err);
                }
                Err(err) => {
                    last_err = Some(Error::Dependency(format!("{label} request failed: {err}")));
                }
            }
        }
        Err(last_err.unwrap_or_else(|| Error::Dependency(format!("{label} delivery failed"))))
    })
    .await
    .map_err(|_| Error::Dependency(format!("{label} delivery timed out")))?
}

fn otlp_kv(key: &str, value: &str) -> serde_json::Value {
    serde_json::json!({
        "key": key,
        "value": { "stringValue": value }
    })
}

fn normalize_hex_id(raw: Option<&str>, seed: &str, hex_len: usize) -> String {
    if let Some(candidate) = raw
        && candidate.len() == hex_len
        && candidate.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return candidate.to_ascii_lowercase();
    }
    let digest = Sha256::digest(seed.as_bytes());
    let mut out = String::with_capacity(hex_len);
    for byte in digest.iter().take(hex_len / 2) {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn format_utc_date(timestamp_ms: u64) -> String {
    let days = (timestamp_ms / 86_400_000) as i64;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}.{m:02}.{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        body::Bytes as AxumBytes,
        http::{HeaderMap, StatusCode},
        routing::post,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener;

    #[test]
    fn validates_https_and_rejects_non_loopback_plaintext() {
        assert!(matches!(
            OpenSearchBulkSink::new("http://opensearch.prod.internal:9200", "s3search", None),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            OtlpHttpSink::new("http://otel.prod.internal:4318/v1/traces", "s3search", None),
            Err(Error::Invalid(_))
        ));
        assert!(
            OpenSearchBulkSink::new("https://opensearch.prod.internal:9200", "s3search", None)
                .is_ok()
        );
        assert!(OtlpHttpSink::new("http://127.0.0.1:4318/v1/traces", "s3search", None).is_ok());
    }

    #[tokio::test]
    async fn opensearch_bulk_and_otlp_loopback_delivery_with_auth_and_retries() {
        #[derive(Default)]
        struct Captured {
            bulk_attempts: AtomicUsize,
            bulk_bodies: Mutex<Vec<String>>,
            bulk_auth: Mutex<Vec<Option<String>>>,
            otlp_bodies: Mutex<Vec<serde_json::Value>>,
            otlp_auth: Mutex<Vec<Option<String>>>,
        }

        let captured = Arc::new(Captured::default());
        let bulk_state = Arc::clone(&captured);
        let otlp_state = Arc::clone(&captured);

        let app = Router::new()
            .route(
                "/_bulk",
                post(move |headers: HeaderMap, body: AxumBytes| {
                    let state = Arc::clone(&bulk_state);
                    async move {
                        let attempt = state.bulk_attempts.fetch_add(1, Ordering::SeqCst);
                        state.bulk_auth.lock().unwrap().push(
                            headers
                                .get(AUTHORIZATION)
                                .and_then(|v| v.to_str().ok())
                                .map(ToString::to_string),
                        );
                        if attempt == 0 {
                            return (StatusCode::SERVICE_UNAVAILABLE, "retry").into_response();
                        }
                        state
                            .bulk_bodies
                            .lock()
                            .unwrap()
                            .push(String::from_utf8(body.to_vec()).expect("utf8 ndjson"));
                        (StatusCode::OK, r#"{"errors":false}"#).into_response()
                    }
                }),
            )
            .route(
                "/v1/traces",
                post(move |headers: HeaderMap, body: AxumBytes| {
                    let state = Arc::clone(&otlp_state);
                    async move {
                        state.otlp_auth.lock().unwrap().push(
                            headers
                                .get(AUTHORIZATION)
                                .and_then(|v| v.to_str().ok())
                                .map(ToString::to_string),
                        );
                        let parsed: serde_json::Value =
                            serde_json::from_slice(&body).expect("valid otlp json");
                        state.otlp_bodies.lock().unwrap().push(parsed);
                        StatusCode::OK
                    }
                }),
            );

        use axum::response::IntoResponse;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let metrics = Arc::new(Metrics::default());
        let os_sink = Arc::new(
            OpenSearchBulkSink::new(
                &format!("http://{addr}"),
                "enterprise-events",
                Some("Bearer test-token-123".into()),
            )
            .unwrap(),
        );
        let otlp_sink = Arc::new(
            OtlpHttpSink::new(
                &format!("http://{addr}/v1/traces"),
                "s3search-api",
                Some("Bearer test-token-123".into()),
            )
            .unwrap(),
        );
        let pipeline = ObservabilityPipeline::new(
            Arc::new(FanoutSink::new(vec![os_sink, otlp_sink])),
            Arc::clone(&metrics),
            8,
            4,
            Duration::from_millis(50),
        )
        .unwrap();

        let mut ev = ObservabilityEvent::info("s3search-api", "query", "vector search ok");
        ev.timestamp_ms = 1_735_689_600_000; // 2025-01-01T00:00:00Z
        ev.tenant_id = Some("tenant-alpha".into());
        ev.status_code = Some(200);
        ev.duration_ms = Some(12);
        pipeline.record(ev);
        pipeline.shutdown().await;
        server.abort();

        assert_eq!(metrics.observability_emitted_events(), 1);
        assert_eq!(metrics.observability_flush_errors(), 0);
        assert_eq!(captured.bulk_attempts.load(Ordering::SeqCst), 2);
        let bulk_bodies = captured.bulk_bodies.lock().unwrap();
        assert_eq!(bulk_bodies.len(), 1);
        assert!(
            bulk_bodies[0].contains(r#"{"index":{"_index":"enterprise-events-2025.01.01"}}"#),
            "bulk body={}",
            bulk_bodies[0]
        );
        assert!(bulk_bodies[0].contains("tenant-alpha"));
        assert_eq!(
            captured.bulk_auth.lock().unwrap()[1].as_deref(),
            Some("Bearer test-token-123")
        );

        let otlp_bodies = captured.otlp_bodies.lock().unwrap();
        assert_eq!(otlp_bodies.len(), 1);
        assert!(otlp_bodies[0].get("resourceSpans").is_some());
        assert_eq!(
            captured.otlp_auth.lock().unwrap()[0].as_deref(),
            Some("Bearer test-token-123")
        );
    }

    #[tokio::test]
    async fn bounded_queue_drops_record_in_prometheus_metrics() {
        struct SlowSink;
        #[async_trait]
        impl ObservabilitySink for SlowSink {
            async fn emit_batch(&self, _events: &[ObservabilityEvent]) -> Result<()> {
                tokio::time::sleep(Duration::from_millis(100)).await;
                Ok(())
            }
        }

        let metrics = Arc::new(Metrics::default());
        let pipeline = ObservabilityPipeline::new(
            Arc::new(SlowSink),
            Arc::clone(&metrics),
            1,
            1,
            Duration::from_millis(100),
        )
        .unwrap();

        for i in 0..32 {
            pipeline.record(ObservabilityEvent::info(
                "s3search",
                "query",
                format!("ev-{i}"),
            ));
        }
        assert!(metrics.observability_dropped_events() > 0);
        pipeline.shutdown().await;
    }

    #[tokio::test]
    async fn operational_log_routes_through_installed_global_pipeline_and_clears_on_drop() {
        #[derive(Default)]
        struct CaptureSink {
            events: Mutex<Vec<ObservabilityEvent>>,
        }
        #[async_trait]
        impl ObservabilitySink for CaptureSink {
            async fn emit_batch(&self, events: &[ObservabilityEvent]) -> Result<()> {
                self.events.lock().unwrap().extend(events.iter().cloned());
                Ok(())
            }
        }

        let sink = Arc::new(CaptureSink::default());
        let pipeline = Arc::new(
            ObservabilityPipeline::new(
                sink.clone(),
                Arc::new(Metrics::default()),
                16,
                4,
                Duration::from_millis(50),
            )
            .unwrap(),
        );
        install_global(&pipeline);
        emit_operational_log(
            "warn",
            "op_test_event",
            "test operational message",
            serde_json::json!({"stage": "unit"}),
        );
        pipeline.flush().await;
        {
            let recorded = sink.events.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].level, "warn");
            assert_eq!(recorded[0].event_type, "op_test_event");
            assert_eq!(recorded[0].message, "test operational message");
            assert_eq!(
                recorded[0].attributes.get("stage"),
                Some(&serde_json::json!("unit"))
            );
        }
        pipeline.shutdown().await;
        drop(pipeline);
        // Weak reference clears automatically without holding the closed pipeline alive.
        emit_operational_log("info", "after_drop", "fallback path", serde_json::json!({}));

        let (name, value) = parse_auth_header(Some("Bearer secret-obs-token"))
            .unwrap()
            .unwrap();
        assert_eq!(name, AUTHORIZATION);
        assert!(value.is_sensitive());
    }

    #[tokio::test]
    async fn oversized_sink_response_is_rejected_by_streaming_cap() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        for chunked in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut req_buf = [0_u8; 4096];
                let _ = socket.read(&mut req_buf).await;
                if chunked {
                    let _ = socket
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                        )
                        .await;
                    let chunk = vec![b'a'; 64 * 1024];
                    let chunk_hdr = format!("{:x}\r\n", chunk.len());
                    for _ in 0..17 {
                        let _ = socket.write_all(chunk_hdr.as_bytes()).await;
                        let _ = socket.write_all(&chunk).await;
                        let _ = socket.write_all(b"\r\n").await;
                    }
                    let _ = socket.write_all(b"0\r\n\r\n").await;
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        MAX_SINK_RESPONSE_BYTES + 1
                    );
                    let _ = socket.write_all(header.as_bytes()).await;
                }
            });

            let sink =
                OpenSearchBulkSink::new(&format!("http://{addr}"), "test-prefix", None).unwrap();
            let err = sink
                .emit_batch(&[ObservabilityEvent::info("s3search", "query", "ok")])
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::Dependency(ref msg) if msg.contains("byte limit")),
                "chunked={chunked}: unexpected err={err:?}"
            );
            server.abort();
        }
    }

    #[test]
    fn sink_retry_backoff_uses_full_jitter_within_cap() {
        assert_eq!(full_jitter_backoff(Duration::ZERO), Duration::ZERO);
        assert_eq!(sink_retry_backoff(0), Duration::ZERO);
        for attempt in 1..SINK_MAX_ATTEMPTS {
            let cap = sink_retry_cap(attempt);
            let mut seen = std::collections::BTreeSet::new();
            for _ in 0..64 {
                let delay = sink_retry_backoff(attempt);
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
        assert!(build_sink_http_client().is_ok());
    }
}
