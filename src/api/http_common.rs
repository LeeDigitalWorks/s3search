//! Shared HTTP transport, admission, header validation, and error primitives.
use crate::{
    Error, Result,
    api::{
        ApiResponse,
        auth::CredentialBinding,
        fifo_put_trace, report_read_unavailable,
        resolver::{LocalLookup, LookupError, TenantContext, TenantResolver},
    },
    policy::TenantStatus,
    storage::query::VECTOR_QUERY_REQUEST_DEADLINE,
};
use axum::{
    Router,
    body::{Body, HttpBody},
    http::{HeaderValue, Request, Response, StatusCode, Version, request::Parts},
    response::IntoResponse,
};
use bytes::Bytes;
use hyper::service::{Service, service_fn};
use hyper_util::{
    rt::{TokioExecutor, TokioIo, TokioTimer},
    service::TowerToHyperService,
};
use std::{
    future::Future,
    io,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    net::{TcpSocket, TcpStream},
    sync::{Semaphore, SemaphorePermit, oneshot, watch},
    task::{JoinHandle, JoinSet},
};

pub(in crate::api) const MAX_HEADERS: usize = 64;
pub(in crate::api) const MAX_HEADER_BYTES: usize = 16 * 1024;
pub(in crate::api) const MAX_BODY_BYTES: usize = 1024 * 1024;
pub(in crate::api) const DEFAULT_CONNECTIONS: usize = 64;
pub(in crate::api) const DEFAULT_REQUESTS: usize = 16;
// Directory-cold requests retain this permit through dispatch. The remaining
// HTTP capacity is available to requests that can resolve entirely in memory.
pub(in crate::api) const DEFAULT_COLD_REQUESTS: usize = DEFAULT_REQUESTS / 2;
// Absorb transient contention before reading a query body; never extend the
// directory queue or the number of buffered request bodies.
pub(in crate::api) const DEFAULT_WAITING_QUERIES: usize = 8;
pub(in crate::api) const QUERY_ADMISSION_WAIT: Duration = Duration::from_millis(4);
pub(in crate::api) const REQUEST_DEADLINE: Duration = Duration::from_secs(30);
pub(super) const HEADER_DEADLINE: Duration = Duration::from_secs(5);
pub(super) const CONNECTION_MAX_AGE: Duration = Duration::from_secs(300);
pub(super) const CONNECTION_MAX_AGE_MIN: Duration =
    Duration::from_millis(CONNECTION_MAX_AGE.as_millis() as u64 * 85 / 100);
pub(super) const CONNECTION_MAX_AGE_MAX: Duration =
    Duration::from_millis(CONNECTION_MAX_AGE.as_millis() as u64 * 115 / 100);
const CONNECTION_DRAIN_DEADLINE: Duration = Duration::from_secs(35);
const ACCEPT_RETRY_MS: [u64; 5] = [25, 50, 100, 200, 400];

pub(super) fn jittered_connection_max_age() -> Duration {
    let min_ms = CONNECTION_MAX_AGE_MIN.as_millis() as u64;
    let max_ms = CONNECTION_MAX_AGE_MAX.as_millis() as u64;
    let span_ms = max_ms - min_ms + 1;
    let offset_ms = ((u128::from(s3v_proto::next_jitter_u64()) * u128::from(span_ms)) >> 64) as u64;
    Duration::from_millis(min_ms + offset_ms)
}

pub(super) async fn accept_with_retry<T, F: Future<Output = io::Result<T>>>(
    mut accept: impl FnMut() -> F,
) -> io::Result<T> {
    for backoff in ACCEPT_RETRY_MS {
        if let Ok(connection) = accept().await {
            return Ok(connection);
        }
        tokio::time::sleep(Duration::from_millis(backoff)).await;
    }
    accept().await
}

#[derive(Clone, Copy)]
pub(crate) struct HttpLimits {
    pub connections: usize,
    pub requests: usize,
    pub reserved_vector_reads: usize,
    pub cold_requests: usize,
    pub waiting_queries: usize,
}

impl Default for HttpLimits {
    fn default() -> Self {
        Self {
            connections: DEFAULT_CONNECTIONS,
            requests: DEFAULT_REQUESTS,
            reserved_vector_reads: 2,
            cold_requests: DEFAULT_COLD_REQUESTS,
            waiting_queries: DEFAULT_WAITING_QUERIES,
        }
    }
}

impl HttpLimits {
    pub(crate) const CONNECTION_CAP: usize = 16_384;
    pub(crate) const REQUEST_CAP: usize = 1_024;

    pub(crate) fn validate(self) -> Result<Self> {
        if self.requests > self.connections {
            return Err(Error::Invalid(
                "HTTP request limit exceeds connection capacity".into(),
            ));
        }
        if self.reserved_vector_reads >= self.requests {
            return Err(Error::Invalid(
                "read reservation must leave capacity for writes".into(),
            ));
        }
        if self.waiting_queries > self.connections {
            return Err(Error::Invalid(
                "query waiting limit exceeds connection capacity".into(),
            ));
        }
        if !(1..self.requests).contains(&self.cold_requests) {
            return Err(Error::Invalid(format!(
                "cold limit must be between 1 and {}",
                self.requests - 1
            )));
        }
        Ok(self)
    }
}

/// Internal admission cause carried on the response for in-process observers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HttpCapacityRejection {
    Busy,
    QueueFull,
    WaitExpired,
}

#[derive(Clone)]
pub(in crate::api) struct HttpAdmission {
    requests: Arc<Semaphore>,
    non_read_requests: Arc<Semaphore>,
    cold_requests: Arc<Semaphore>,
    waiting_queries: Arc<Semaphore>,
}

impl HttpAdmission {
    pub(in crate::api) fn new(limits: HttpLimits) -> Self {
        Self {
            requests: Arc::new(Semaphore::new(limits.requests)),
            non_read_requests: Arc::new(Semaphore::new(
                limits.requests - limits.reserved_vector_reads,
            )),
            cold_requests: Arc::new(Semaphore::new(limits.cold_requests)),
            waiting_queries: Arc::new(Semaphore::new(limits.waiting_queries)),
        }
    }

    pub(in crate::api) async fn admit(
        &self,
        vector_read: bool,
    ) -> std::result::Result<
        (SemaphorePermit<'_>, Option<SemaphorePermit<'_>>),
        HttpCapacityRejection,
    > {
        let non_read = if vector_read {
            None
        } else {
            Some(
                self.non_read_requests
                    .try_acquire()
                    .map_err(|_| HttpCapacityRejection::Busy)?,
            )
        };
        if let Ok(permit) = self.requests.try_acquire() {
            return Ok((permit, non_read));
        }
        if !vector_read {
            return Err(HttpCapacityRejection::Busy);
        }
        let _waiting = self
            .waiting_queries
            .try_acquire()
            .map_err(|_| HttpCapacityRejection::QueueFull)?;
        tokio::time::timeout(QUERY_ADMISSION_WAIT, self.requests.acquire())
            .await
            .map_err(|_| HttpCapacityRejection::WaitExpired)?
            .map(|permit| (permit, None))
            .map_err(|_| HttpCapacityRejection::Busy)
    }

    pub(in crate::api) async fn admit_or_reject(
        &self,
        vector_read: bool,
        request_id: &str,
    ) -> std::result::Result<(SemaphorePermit<'_>, Option<SemaphorePermit<'_>>), Box<Response<Body>>>
    {
        self.admit(vector_read).await.map_err(|reason| {
            let mut rejection = failure_with_id(
                429,
                "TooManyRequestsException",
                "request capacity exhausted",
                request_id,
            );
            rejection.extensions_mut().insert(reason);
            Box::new(rejection)
        })
    }

    pub(in crate::api) fn cold(&self) -> ColdPermit<'_> {
        ColdPermit {
            admission: self,
            permit: None,
        }
    }
}

pub(in crate::api) struct ColdPermit<'a> {
    admission: &'a HttpAdmission,
    permit: Option<SemaphorePermit<'a>>,
}

impl<'a> ColdPermit<'a> {
    pub(in crate::api) fn admit(&mut self) -> bool {
        if self.permit.is_none() {
            self.permit = self.admission.cold_requests.try_acquire().ok();
        }
        self.permit.is_some()
    }
}

pub(super) async fn serve_connection(
    socket: TcpStream,
    app: Router,
    keep_alive: bool,
    mut draining: watch::Receiver<bool>,
) -> bool {
    let mut builder = hyper_util::server::conn::auto::Builder::new(TokioExecutor::new());
    builder
        .http1()
        .keep_alive(keep_alive)
        .max_headers(MAX_HEADERS)
        .max_buf_size(128 * 1024)
        .timer(TokioTimer::new())
        .header_read_timeout(HEADER_DEADLINE);
    builder
        .http2()
        .timer(TokioTimer::new())
        .adaptive_window(true)
        .max_frame_size(32 * 1024)
        .max_header_list_size(MAX_HEADER_BYTES as u32)
        .keep_alive_interval(Some(Duration::from_secs(15)))
        .keep_alive_timeout(Duration::from_secs(10));
    let service = TowerToHyperService::new(app);
    let service = service_fn(move |mut request: Request<hyper::body::Incoming>| {
        fifo_put_trace::Ingress::capture(&mut request);
        service.call(request)
    });
    let connection = builder.serve_connection(TokioIo::new(socket), service);
    let max_age = jittered_connection_max_age();
    tokio::pin!(connection);
    tokio::select! {
        _ = &mut connection => return true,
        _ = draining.changed() => {},
        _ = tokio::time::sleep(max_age) => {},
    }
    // Stop accepting requests on this socket and give any active response time to finish.
    connection.as_mut().graceful_shutdown();
    tokio::time::timeout(CONNECTION_DRAIN_DEADLINE, connection)
        .await
        .is_ok()
}

pub(in crate::api) struct WireResponse {
    pub(in crate::api) status: u16,
    pub(in crate::api) body: Bytes,
    pub(in crate::api) error_code: Option<&'static str>,
    pub(in crate::api) request_id: String,
    pub(in crate::api) resource_id: Option<String>,
    pub(in crate::api) retry_after_ms: Option<u64>,
}

pub(in crate::api) fn wire_response(result: WireResponse) -> Response<Body> {
    let mut response = (
        StatusCode::from_u16(result.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        Body::from(result.body),
    )
        .into_response();
    let headers = response.headers_mut();
    headers.insert("content-type", HeaderValue::from_static("application/json"));
    if let Ok(value) = result.request_id.parse() {
        headers.insert("x-amzn-requestid", value);
    }
    if let Some(resource_id) = result.resource_id
        && let Ok(value) = resource_id.parse()
    {
        headers.insert("x-s3search-resource-id", value);
    }
    if let Some(delay) = result.retry_after_ms {
        let seconds = delay.saturating_add(999) / 1000;
        if let Ok(value) = seconds.max(1).to_string().parse() {
            headers.insert("retry-after", value);
        }
    }
    if let Some(code) = result.error_code {
        headers.insert("x-amzn-errortype", HeaderValue::from_static(code));
    }
    response
}

impl From<ApiResponse> for WireResponse {
    fn from(result: ApiResponse) -> Self {
        Self {
            status: result.status,
            body: Bytes::from(serde_json::to_vec(&result.body).unwrap_or_else(|_| b"{}".to_vec())),
            error_code: result.error_code,
            request_id: result.request_id,
            resource_id: result.resource_id,
            retry_after_ms: result.retry_after_ms,
        }
    }
}

pub(in crate::api) fn wire_error(
    status: u16,
    code: &'static str,
    message: &str,
    request_id: String,
) -> WireResponse {
    let body = Bytes::from(
        serde_json::to_vec(&serde_json::json!({"message": message}))
            .expect("static error message serializes"),
    );
    WireResponse {
        status,
        body,
        error_code: Some(code),
        request_id,
        resource_id: None,
        retry_after_ms: None,
    }
}

pub(in crate::api) fn failure_with_id(
    status: u16,
    code: &'static str,
    message: &str,
    request_id: &str,
) -> Response<Body> {
    wire_response(wire_error(status, code, message, request_id.to_owned()))
}

pub(in crate::api) fn cold_overload(request_id: &str) -> Response<Body> {
    failure_with_id(
        429,
        "TooManyRequestsException",
        "cold request capacity exhausted",
        request_id,
    )
}

pub(in crate::api) fn resolver_capacity_exhausted(request_id: &str) -> Response<Body> {
    failure_with_id(
        429,
        "TooManyRequestsException",
        "tenant continuity capacity exhausted",
        request_id,
    )
}

pub(in crate::api) fn resolver_unavailable(
    operation: &str,
    stage: &'static str,
    request_id: &str,
) -> Response<Body> {
    report_read_unavailable(operation, request_id, stage, "directory_dependency");
    failure_with_id(
        503,
        "ServiceUnavailableException",
        "tenant resolver unavailable",
        request_id,
    )
}

pub(in crate::api) struct ValidatedHeaders<'a> {
    headers: &'a axum::http::HeaderMap,
    extra_host: Option<&'a str>,
}

impl<'a> ValidatedHeaders<'a> {
    pub(in crate::api) fn headers(&self) -> &'a axum::http::HeaderMap {
        self.headers
    }

    pub(in crate::api) fn extra_host(&self) -> Option<&'a str> {
        self.extra_host
    }

    pub(in crate::api) fn to_owned_pairs(&self) -> Vec<(String, String)> {
        let mut headers =
            Vec::with_capacity(self.headers.len() + usize::from(self.extra_host.is_some()));
        for (name, value) in self.headers.iter() {
            headers.push((
                name.as_str().to_owned(),
                value.to_str().expect("validated header value").to_owned(),
            ));
        }
        if let Some(host) = self.extra_host {
            headers.push(("host".to_owned(), host.to_owned()));
        }
        headers
    }
}

pub(in crate::api) fn validate_request_headers<'a>(
    parts: &'a Parts,
    request_id: &str,
) -> std::result::Result<ValidatedHeaders<'a>, Box<Response<Body>>> {
    let authority = if parts.version == Version::HTTP_2 {
        match (parts.uri.scheme(), parts.uri.authority()) {
            (Some(scheme), Some(authority))
                if matches!(scheme.as_str(), "http" | "https")
                    && !authority.as_str().is_empty()
                    && !authority.as_str().contains('@') =>
            {
                Some(authority.as_str())
            }
            (None, None) => None,
            _ => {
                return Err(Box::new(failure_with_id(
                    403,
                    "AccessDeniedException",
                    "request authentication denied",
                    request_id,
                )));
            }
        }
    } else if parts.uri.scheme().is_some() || parts.uri.authority().is_some() {
        return Err(Box::new(failure_with_id(
            403,
            "AccessDeniedException",
            "request authentication denied",
            request_id,
        )));
    } else {
        None
    };

    let has_host_header = parts.headers.contains_key(axum::http::header::HOST);
    let extra_host = authority.filter(|_| !has_host_header);
    let header_count = parts.headers.len() + usize::from(extra_host.is_some());
    let header_bytes = parts
        .headers
        .iter()
        .try_fold(0usize, |total, (name, value)| {
            total
                .checked_add(name.as_str().len())?
                .checked_add(value.len())
        })
        .and_then(|total| match extra_host {
            Some(host) => total.checked_add("host".len())?.checked_add(host.len()),
            None => Some(total),
        });
    if header_count > MAX_HEADERS || header_bytes.is_none_or(|size| size > MAX_HEADER_BYTES) {
        return Err(Box::new(failure_with_id(
            400,
            "ValidationException",
            "headers exceed supported limits",
            request_id,
        )));
    }

    if parts.headers.values().any(|value| value.to_str().is_err()) {
        return Err(Box::new(failure_with_id(
            400,
            "ValidationException",
            "invalid header encoding",
            request_id,
        )));
    }

    if let Some(authority) = authority
        && has_host_header
    {
        let mismatch = parts
            .headers
            .get_all(axum::http::header::HOST)
            .iter()
            .any(|value| {
                !value
                    .to_str()
                    .expect("validated header value")
                    .eq_ignore_ascii_case(authority)
            });
        if mismatch {
            return Err(Box::new(failure_with_id(
                403,
                "AccessDeniedException",
                "request authentication denied",
                request_id,
            )));
        }
    }

    Ok(ValidatedHeaders {
        headers: &parts.headers,
        extra_host,
    })
}

pub(in crate::api) fn validate_and_collect_headers(
    parts: &Parts,
    request_id: &str,
) -> std::result::Result<Vec<(String, String)>, Box<Response<Body>>> {
    validate_request_headers(parts, request_id).map(|validated| validated.to_owned_pairs())
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::api) enum BodyReadError {
    TooLarge,
    Invalid,
}

pub(in crate::api) async fn read_bounded_body(
    body: Body,
    limit: usize,
) -> std::result::Result<Bytes, BodyReadError> {
    let size_hint_lower = body.size_hint().lower();
    if size_hint_lower > limit as u64 {
        return Err(BodyReadError::TooLarge);
    }
    let hinted_capacity = usize::try_from(size_hint_lower).unwrap_or(limit).min(limit);
    let mut stream = body.into_data_stream();
    let mut single_chunk: Option<Bytes> = None;
    let mut out: Option<Vec<u8>> = None;

    while let Some(chunk) = futures::StreamExt::next(&mut stream).await {
        let chunk = chunk.map_err(|_| BodyReadError::Invalid)?;
        if chunk.is_empty() {
            continue;
        }
        if let Some(buf) = out.as_mut() {
            let Some(next_len) = buf.len().checked_add(chunk.len()) else {
                return Err(BodyReadError::TooLarge);
            };
            if next_len > limit {
                return Err(BodyReadError::TooLarge);
            }
            buf.extend_from_slice(&chunk);
        } else if let Some(first) = single_chunk.take() {
            let Some(next_len) = first.len().checked_add(chunk.len()) else {
                return Err(BodyReadError::TooLarge);
            };
            if next_len > limit {
                return Err(BodyReadError::TooLarge);
            }
            let mut buf = Vec::with_capacity(hinted_capacity.max(next_len).min(limit));
            buf.extend_from_slice(&first);
            buf.extend_from_slice(&chunk);
            out = Some(buf);
        } else {
            if chunk.len() > limit {
                return Err(BodyReadError::TooLarge);
            }
            single_chunk = Some(chunk);
        }
    }

    if let Some(buf) = out {
        Ok(Bytes::from(buf))
    } else {
        Ok(single_chunk.unwrap_or_default())
    }
}

pub(in crate::api) fn auth_clock_now(
    operation: &str,
    request_id: &str,
) -> std::result::Result<i64, Box<Response<Body>>> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|time| i64::try_from(time.as_secs()).ok())
        .ok_or_else(|| {
            report_read_unavailable(operation, request_id, "authentication", "clock_unavailable");
            Box::new(failure_with_id(
                503,
                "ServiceUnavailableException",
                "authentication clock unavailable",
                request_id,
            ))
        })
}

fn lookup_denied_response(status: TenantStatus, request_id: &str) -> Response<Body> {
    let message = match status {
        TenantStatus::Suspended => "tenant suspended",
        TenantStatus::WriteBlocked => "tenant writes blocked",
        TenantStatus::ReadOnly => "tenant read-only",
        TenantStatus::Active => "request authentication denied",
    };
    failure_with_id(403, "AccessDeniedException", message, request_id)
}

pub(in crate::api) async fn resolve_credential(
    resolver: &dyn TenantResolver,
    cold: &mut ColdPermit<'_>,
    access_key: &str,
    operation: &str,
    request_id: &str,
) -> std::result::Result<Option<Arc<CredentialBinding>>, Box<Response<Body>>> {
    match resolver.local_credential(access_key) {
        LocalLookup::Ready(binding) => Ok(binding),
        LocalLookup::NeedsDirectory if !cold.admit() => Err(Box::new(cold_overload(request_id))),
        LocalLookup::NeedsDirectory => resolver.credential(access_key).await.map_err(|err| {
            Box::new(match err {
                LookupError::Denied(status) => lookup_denied_response(status, request_id),
                LookupError::Capacity => resolver_capacity_exhausted(request_id),
                LookupError::Busy | LookupError::Unavailable => {
                    resolver_unavailable(operation, "resolve_credential", request_id)
                }
            })
        }),
    }
}

pub(in crate::api) async fn resolve_serving_context(
    resolver: &dyn TenantResolver,
    cold: &mut ColdPermit<'_>,
    tenant: &str,
    operation: &str,
    request_id: &str,
) -> std::result::Result<Arc<TenantContext>, Box<Response<Body>>> {
    let resolved = match resolver.local_context(tenant) {
        LocalLookup::Ready(context) => Ok(context),
        LocalLookup::NeedsDirectory if !cold.admit() => {
            return Err(Box::new(cold_overload(request_id)));
        }
        LocalLookup::NeedsDirectory => resolver.serving_context(tenant).await,
    };
    match resolved {
        Ok(Some(context)) if context.tenant() == tenant => Ok(context),
        Ok(_) => Err(Box::new(failure_with_id(
            403,
            "AccessDeniedException",
            "request authentication denied",
            request_id,
        ))),
        Err(LookupError::Denied(status)) => {
            Err(Box::new(lookup_denied_response(status, request_id)))
        }
        Err(LookupError::Capacity) => Err(Box::new(resolver_capacity_exhausted(request_id))),
        Err(LookupError::Busy | LookupError::Unavailable) => Err(Box::new(resolver_unavailable(
            operation,
            "resolve_tenant",
            request_id,
        ))),
    }
}

pub(in crate::api) async fn observe_traced_dispatch<F>(
    metrics: &crate::metrics::Metrics,
    ingress: Option<fifo_put_trace::Ingress>,
    request_id: &str,
    run: F,
) -> Response<Body>
where
    F: Future<Output = Response<Body>>,
{
    let observation = metrics.start_api();
    let response = if let Some(ingress) = ingress {
        fifo_put_trace::request(ingress, request_id.to_owned(), Box::pin(run)).await
    } else {
        run.await
    };
    observation.finish(response.status().as_u16());
    response
}

pub(in crate::api) async fn await_with_request_deadline<F>(
    vector_read: bool,
    deadline: tokio::time::Instant,
    dispatch: F,
) -> Option<Response<Body>>
where
    F: Future<Output = Response<Body>>,
{
    let result = if vector_read {
        tokio::time::timeout_at(
            deadline,
            VECTOR_QUERY_REQUEST_DEADLINE.scope(deadline, dispatch),
        )
        .await
    } else {
        tokio::time::timeout_at(deadline, dispatch).await
    };
    match result {
        Ok(result) if !vector_read || tokio::time::Instant::now() < deadline => Some(result),
        _ => None,
    }
}

pub(in crate::api) fn request_timeout_response(
    vector_read: bool,
    request_id: &str,
) -> Response<Body> {
    if vector_read {
        failure_with_id(
            408,
            "RequestTimeoutException",
            "query deadline exceeded",
            request_id,
        )
    } else {
        // Cancellation cannot prove a mutation failed; clients must reconcile state.
        failure_with_id(
            408,
            "RequestTimeoutException",
            "request timed out; mutation outcome may be unknown",
            request_id,
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) enum HttpBind {
    Loopback,
    Pod,
}

impl HttpBind {
    pub(crate) fn from_flags(local: bool, pod: bool) -> Result<Self> {
        match (local, pod) {
            (true, false) => Ok(Self::Loopback),
            (false, true) => Ok(Self::Pod),
            _ => Err(Error::Invalid(
                "enable exactly one of local or Pod-network HTTP for the signed API".into(),
            )),
        }
    }
}

/// Bounded HTTP listener. Pod-network serving is available only to the signed API.
pub struct ApiServer {
    address: SocketAddr,
    pub(super) stop: Option<oneshot::Sender<()>>,
    listener_loss: oneshot::Receiver<()>,
    pub(super) task: Option<JoinHandle<Result<bool>>>,
}

impl ApiServer {
    pub async fn bind(
        address: SocketAddr,
        allow_local_http: bool,
        api: Arc<crate::api::Api>,
        verifier: Arc<crate::api::auth::SigV4Verifier>,
    ) -> Result<Self> {
        Self::bind_listener(
            address,
            HttpBind::from_flags(allow_local_http, false)?,
            super::router(api, verifier),
            true,
            DEFAULT_CONNECTIONS,
        )
        .await
    }

    pub(crate) async fn bind_signed(
        address: SocketAddr,
        scope: HttpBind,
        metrics: Arc<crate::metrics::Metrics>,
        verifier: Arc<crate::api::auth::SigV4Verifier>,
        resolver: Arc<dyn TenantResolver>,
        limits: HttpLimits,
        read_only: bool,
    ) -> Result<Self> {
        let app = super::router_with_limits(metrics, verifier, resolver, limits, read_only);
        Self::bind_listener(address, scope, app, true, limits.connections).await
    }

    /// Shared bounded loopback listener; each service owns its independent handler capacity.
    pub(crate) async fn bind_router(
        address: SocketAddr,
        allow_local_http: bool,
        app: Router,
    ) -> Result<Self> {
        Self::bind_listener(
            address,
            HttpBind::from_flags(allow_local_http, false)?,
            app,
            false,
            DEFAULT_CONNECTIONS,
        )
        .await
    }

    pub(crate) async fn bind_listener(
        address: SocketAddr,
        scope: HttpBind,
        app: Router,
        keep_alive: bool,
        connection_limit: usize,
    ) -> Result<Self> {
        if matches!(scope, HttpBind::Loopback) && !address.ip().is_loopback() {
            return Err(Error::Invalid(
                "API HTTP requires explicit loopback development opt-in".into(),
            ));
        }
        let socket = match address {
            SocketAddr::V4(_) => TcpSocket::new_v4(),
            SocketAddr::V6(_) => TcpSocket::new_v6(),
        }
        .map_err(|_| Error::Dependency("API listen failed".into()))?;
        socket
            .set_reuseaddr(true)
            .map_err(|_| Error::Dependency("API listen failed".into()))?;
        socket
            .bind(address)
            .map_err(|_| Error::Dependency("API listen failed".into()))?;
        let listener = socket
            .listen(1024)
            .map_err(|_| Error::Dependency("API listen failed".into()))?;
        let address = listener
            .local_addr()
            .map_err(|_| Error::Dependency("API address unavailable".into()))?;
        let (stop, mut stopping) = oneshot::channel();
        let (stopped_accepting, listener_loss) = oneshot::channel();
        let task = tokio::spawn(async move {
            let (drain, _) = watch::channel(false);
            let capacity = Arc::new(Semaphore::new(connection_limit));
            let mut connections = JoinSet::new();
            let accept_result = 'accepting: loop {
                // Reap connection tasks without resetting an in-progress accept backoff.
                let accept = accept_with_retry(|| listener.accept());
                tokio::pin!(accept);
                let connection = loop {
                    tokio::select! {
                        _ = &mut stopping => break 'accepting Ok(()),
                        _ = connections.join_next(), if !connections.is_empty() => {},
                        connection = &mut accept => break connection,
                    }
                };
                let Ok((socket, _)) = connection else {
                    break Err(Error::Dependency("API accept failed".into()));
                };
                // Count completed-but-not-yet-reaped tasks as well as active sockets.
                if connections.len() >= connection_limit {
                    continue;
                }
                let Ok(permit) = capacity.clone().try_acquire_owned() else {
                    continue;
                };
                if socket.set_nodelay(true).is_err() {
                    continue;
                }
                let app = app.clone();
                let draining = drain.subscribe();
                connections.spawn(async move {
                    let _permit = permit;
                    serve_connection(socket, app, keep_alive, draining).await
                });
            };
            drop(listener);
            drain.send_replace(true);
            let _ = stopped_accepting.send(());
            // Bound drain; cancelled writes remain governed by durable outcome reconciliation.
            let drained = match tokio::time::timeout(CONNECTION_DRAIN_DEADLINE, async {
                let mut clean = true;
                while let Some(result) = connections.join_next().await {
                    clean &= result.unwrap_or(false);
                }
                clean
            })
            .await
            {
                Ok(clean) => clean,
                Err(_) => {
                    connections.abort_all();
                    while connections.join_next().await.is_some() {}
                    false
                }
            };
            accept_result.map(|()| drained)
        });
        Ok(Self {
            address,
            stop: Some(stop),
            listener_loss,
            task: Some(task),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.address
    }

    /// Resolves when the listening socket closes or its owner exits unexpectedly.
    /// Connection draining can still be in progress.
    pub(crate) async fn wait_for_listener_loss(&mut self) {
        let _ = (&mut self.listener_loss).await;
    }

    pub async fn shutdown(self) -> Result<()> {
        if self.drain().await? {
            Ok(())
        } else {
            Err(Error::Dependency(
                "HTTP drain did not finish cleanly".into(),
            ))
        }
    }

    pub(crate) async fn shutdown_for_handoff(self) -> Result<()> {
        if self.drain().await? {
            Ok(())
        } else {
            Err(Error::Dependency(
                "writer handoff HTTP drain did not finish".into(),
            ))
        }
    }

    async fn drain(mut self) -> Result<bool> {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        self.task
            .take()
            .expect("server task")
            .await
            .map_err(|_| Error::Dependency("API task failed".into()))?
    }
}

impl Drop for ApiServer {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api::{
            Api, ApiConfig,
            resolver::{CachedTenantResolver, LookupResult},
        },
        catalog::MemoryCatalog,
        engine::Engine,
        metadata::memory::MemoryMetadata,
        storage::ObjectStoreBlob,
    };
    use async_trait::async_trait;
    use object_store::memory::InMemory;
    use std::sync::Mutex;

    struct StatusResolver {
        credential_err: Option<LookupError>,
        context_err: Option<LookupError>,
    }

    #[async_trait]
    impl TenantResolver for StatusResolver {
        async fn credential(&self, _key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
            match self.credential_err {
                Some(err) => Err(err),
                None => Ok(None),
            }
        }

        async fn serving_context(&self, _tenant: &str) -> LookupResult<Option<Arc<TenantContext>>> {
            match self.context_err {
                Some(err) => Err(err),
                None => Ok(None),
            }
        }
    }

    fn dummy_api() -> Arc<Api> {
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let metadata = Arc::new(MemoryMetadata::new());
        let engine = Arc::new(Engine::new(metadata.clone(), blobs));
        let catalog = Arc::new(MemoryCatalog::new(metadata));
        Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "writer".into(),
                },
            )
            .unwrap(),
        )
    }

    async fn read_body_json(response: Response<Body>) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn lookup_error_denied_maps_to_403_and_unavailable_or_busy_map_to_503() {
        let admission = HttpAdmission::new(HttpLimits::default());
        for (status, expected_msg) in [
            (TenantStatus::Suspended, "tenant suspended"),
            (TenantStatus::WriteBlocked, "tenant writes blocked"),
            (TenantStatus::ReadOnly, "tenant read-only"),
        ] {
            let resolver = StatusResolver {
                credential_err: Some(LookupError::Denied(status)),
                context_err: Some(LookupError::Denied(status)),
            };
            let mut cold = admission.cold();
            let Err(cred_resp) =
                resolve_credential(&resolver, &mut cold, "ak-1", "Op", "req-1").await
            else {
                panic!("expected 403 credential error");
            };
            assert_eq!(cred_resp.status(), StatusCode::FORBIDDEN);
            assert_eq!(
                cred_resp.headers().get("x-amzn-errortype").unwrap(),
                "AccessDeniedException"
            );
            assert_eq!(read_body_json(*cred_resp).await["message"], expected_msg);

            let Err(ctx_resp) =
                resolve_serving_context(&resolver, &mut cold, "tenant-a", "Op", "req-2").await
            else {
                panic!("expected 403 serving context error");
            };
            assert_eq!(ctx_resp.status(), StatusCode::FORBIDDEN);
            assert_eq!(
                ctx_resp.headers().get("x-amzn-errortype").unwrap(),
                "AccessDeniedException"
            );
            assert_eq!(read_body_json(*ctx_resp).await["message"], expected_msg);
        }

        for transient in [LookupError::Unavailable, LookupError::Busy] {
            let resolver = StatusResolver {
                credential_err: Some(transient),
                context_err: Some(transient),
            };
            let mut cold = admission.cold();
            let Err(cred_resp) =
                resolve_credential(&resolver, &mut cold, "ak-1", "Op", "req-3").await
            else {
                panic!("expected 503 credential error");
            };
            assert_eq!(cred_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                cred_resp.headers().get("x-amzn-errortype").unwrap(),
                "ServiceUnavailableException"
            );

            let Err(ctx_resp) =
                resolve_serving_context(&resolver, &mut cold, "tenant-a", "Op", "req-4").await
            else {
                panic!("expected 503 serving context error");
            };
            assert_eq!(ctx_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                ctx_resp.headers().get("x-amzn-errortype").unwrap(),
                "ServiceUnavailableException"
            );
        }

        let cap_resolver = StatusResolver {
            credential_err: Some(LookupError::Capacity),
            context_err: Some(LookupError::Capacity),
        };
        let mut cold = admission.cold();
        let Err(cred_cap) =
            resolve_credential(&cap_resolver, &mut cold, "ak-1", "Op", "req-cap-1").await
        else {
            panic!("expected 429 credential error");
        };
        assert_eq!(cred_cap.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            cred_cap.headers().get("x-amzn-errortype").unwrap(),
            "TooManyRequestsException"
        );
        assert_eq!(
            read_body_json(*cred_cap).await["message"],
            "tenant continuity capacity exhausted"
        );

        let Err(ctx_cap) =
            resolve_serving_context(&cap_resolver, &mut cold, "tenant-a", "Op", "req-cap-2").await
        else {
            panic!("expected 429 serving context error");
        };
        assert_eq!(ctx_cap.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            ctx_cap.headers().get("x-amzn-errortype").unwrap(),
            "TooManyRequestsException"
        );
        assert_eq!(
            read_body_json(*ctx_cap).await["message"],
            "tenant continuity capacity exhausted"
        );
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn directory_continuity_capacity_exhaustion_returns_429_and_records_capacity_metric() {
        use crate::{
            api::directory::{
                DirectorySource, MountedSigningSecrets, ProductionTenantResolver, TenantAssignment,
                TenantContextFactory,
            },
            config::keys::{DirectoryKeys, KeyContinuityBudgets},
            crypto::TenantKeyProvider,
            metrics::Metrics,
        };
        use object_store::{ObjectStoreExt, memory::InMemory, path::Path as ObjectPath};
        use std::os::unix::fs::PermissionsExt;

        struct DirectoryKeysFactory {
            keys: Arc<DirectoryKeys>,
            api: Arc<Api>,
        }

        #[async_trait]
        impl TenantContextFactory for DirectoryKeysFactory {
            async fn serving_context(
                &self,
                assignment: &TenantAssignment,
            ) -> LookupResult<Option<Arc<TenantContext>>> {
                self.keys
                    .manager(&assignment.tenant)
                    .await
                    .map_err(|err| match err {
                        Error::Capacity(_) => LookupError::Capacity,
                        _ => LookupError::Unavailable,
                    })?;
                Ok(Some(Arc::new(TenantContext::new(
                    assignment.tenant.clone(),
                    self.api.clone(),
                ))))
            }
        }

        let keys_dir = tempfile::tempdir().unwrap();
        let signing_dir = tempfile::tempdir().unwrap();
        let write_profile = |tenant: &str, key_id: &str, fill: u8| {
            let tmp = keys_dir.path().join(format!("{tenant}.tmp"));
            let hex_key: String = std::iter::repeat_n(format!("{fill:02x}"), 32).collect();
            let payload = serde_json::json!({
                "provider": "self_managed",
                "format_version": 1,
                "tenants": [{
                    "tenant": tenant,
                    "current_key_id": key_id,
                    "keys": [{
                        "key_id": key_id,
                        "key_hex": hex_key,
                    }],
                }],
            })
            .to_string();
            std::fs::write(&tmp, payload.as_bytes()).unwrap();
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600)).unwrap();
            std::fs::rename(&tmp, keys_dir.path().join(format!("{tenant}.json"))).unwrap();
        };
        write_profile("tenant-a", "v1", 0x11);
        write_profile("tenant-b", "v1", 0x22);

        let directory_store = Arc::new(InMemory::new());
        for (tenant, bucket) in [("tenant-a", "bucket-a"), ("tenant-b", "bucket-b")] {
            directory_store
                .put(
                    &ObjectPath::from(format!("dir/tenants/{tenant}.json")),
                    serde_json::json!({
                        "format_version": 1,
                        "tenant": tenant,
                        "bucket": bucket,
                        "namespace": "serving",
                        "revision": 1,
                        "enabled": true,
                    })
                    .to_string()
                    .into(),
                )
                .await
                .unwrap();
        }
        let directory = Arc::new(DirectorySource::new(directory_store, "dir").unwrap());
        let signing = MountedSigningSecrets::new(signing_dir.path().to_path_buf()).unwrap();
        let keys = Arc::new(
            DirectoryKeys::with_continuity_budgets(
                keys_dir.path(),
                KeyContinuityBudgets {
                    max_tenants: 1,
                    max_keys_per_tenant: 64,
                    max_bytes: 2 * 1024 * 1024,
                },
            )
            .unwrap(),
        );
        let factory = Arc::new(DirectoryKeysFactory {
            keys: Arc::clone(&keys),
            api: dummy_api(),
        });
        let resolver = CachedTenantResolver::new(
            Arc::new(ProductionTenantResolver::new(directory, signing, factory)),
            2,
            2,
            1024 * 1024,
            Duration::from_secs(30),
            Duration::from_secs(1),
        )
        .unwrap();

        let admission = HttpAdmission::new(HttpLimits::default());
        let metrics = Metrics::default();

        // Warm tenant-a: succeeds with 200 OK.
        let ok_response = observe_traced_dispatch(&metrics, None, "req-ok", async {
            let mut cold = admission.cold();
            match resolve_serving_context(
                &resolver,
                &mut cold,
                "tenant-a",
                "QueryVectors",
                "req-ok",
            )
            .await
            {
                Ok(ctx) => {
                    assert_eq!(ctx.tenant(), "tenant-a");
                    Response::builder()
                        .status(StatusCode::OK)
                        .body(Body::empty())
                        .unwrap()
                }
                Err(resp) => *resp,
            }
        })
        .await;
        assert_eq!(ok_response.status(), StatusCode::OK);

        // Request tenant-b: DirectoryKeys continuity budget (max_tenants=1) is exhausted.
        // Must surface HTTP 429 TooManyRequestsException and increment outcome="capacity" (not 503).
        let cap_response = observe_traced_dispatch(&metrics, None, "req-cap", async {
            let mut cold = admission.cold();
            match resolve_serving_context(
                &resolver,
                &mut cold,
                "tenant-b",
                "QueryVectors",
                "req-cap",
            )
            .await
            {
                Ok(_) => panic!("expected continuity capacity exhaustion"),
                Err(resp) => *resp,
            }
        })
        .await;
        assert_eq!(cap_response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            cap_response.headers().get("x-amzn-errortype").unwrap(),
            "TooManyRequestsException"
        );
        assert_eq!(
            read_body_json(cap_response).await["message"],
            "tenant continuity capacity exhausted"
        );

        let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(
            rendered.contains("s3search_api_requests_total{outcome=\"capacity\"} 1\n"),
            "missing capacity metric in:\n{rendered}"
        );
        assert!(
            rendered.contains("s3search_api_requests_total{outcome=\"dependency\"} 0\n"),
            "unexpected dependency (503) metric in:\n{rendered}"
        );

        // Continuity state for tenant-a remains intact after tenant-b rollback:
        // mutating tenant-a's v1 key material fails closed after TTL expiry, while restoring
        // original v1 succeeds.
        tokio::time::advance(Duration::from_secs(30)).await;
        write_profile("tenant-a", "v1", 0x99);
        assert!(matches!(
            keys.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));
        write_profile("tenant-a", "v1", 0x11);
        assert!(
            TenantKeyProvider::manager(keys.as_ref(), "tenant-a")
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn suspended_status_evicts_cached_tenant_and_returns_403_via_http_common() {
        struct ToggleResolver {
            api: Arc<Api>,
            suspended: std::sync::atomic::AtomicBool,
        }

        #[async_trait]
        impl TenantResolver for ToggleResolver {
            async fn credential(&self, _key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
                if self.suspended.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(LookupError::Denied(TenantStatus::Suspended));
                }
                Ok(None)
            }

            async fn serving_context(
                &self,
                tenant: &str,
            ) -> LookupResult<Option<Arc<TenantContext>>> {
                if self.suspended.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(LookupError::Denied(TenantStatus::Suspended));
                }
                Ok(Some(Arc::new(TenantContext::new(
                    tenant.into(),
                    self.api.clone(),
                ))))
            }
        }

        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let evicted_hook = evicted.clone();
        let source = Arc::new(ToggleResolver {
            api: dummy_api(),
            suspended: std::sync::atomic::AtomicBool::new(false),
        });
        let cached = CachedTenantResolver::new(
            source.clone(),
            2,
            2,
            1024 * 1024,
            Duration::from_secs(30),
            Duration::from_secs(1),
        )
        .unwrap()
        .with_eviction_hook(Arc::new(move |tenant| {
            evicted_hook.lock().unwrap().push(tenant.to_owned());
        }));

        let admission = HttpAdmission::new(HttpLimits::default());
        let mut cold = admission.cold();
        assert_eq!(
            resolve_serving_context(&cached, &mut cold, "tenant-a", "Op", "req-1")
                .await
                .unwrap()
                .tenant(),
            "tenant-a"
        );
        assert!(evicted.lock().unwrap().is_empty());

        source
            .suspended
            .store(true, std::sync::atomic::Ordering::Release);
        cached.invalidate_tenant("tenant-a");
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_owned()]);

        let mut cold = admission.cold();
        let err = match resolve_serving_context(&cached, &mut cold, "tenant-a", "Op", "req-2").await
        {
            Ok(_) => panic!("expected 403 error response"),
            Err(err) => err,
        };
        assert_eq!(err.status(), StatusCode::FORBIDDEN);
        assert_eq!(read_body_json(*err).await["message"], "tenant suspended");
        assert_eq!(evicted.lock().unwrap().len(), 2);
    }

    struct ScriptedBody {
        chunks: std::collections::VecDeque<std::result::Result<Bytes, io::Error>>,
        hint: hyper::body::SizeHint,
    }

    impl ScriptedBody {
        fn new(
            chunks: impl IntoIterator<Item = std::result::Result<Bytes, io::Error>>,
            hint: hyper::body::SizeHint,
        ) -> Self {
            Self {
                chunks: chunks.into_iter().collect(),
                hint,
            }
        }
    }

    impl HttpBody for ScriptedBody {
        type Data = Bytes;
        type Error = io::Error;

        fn poll_frame(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<std::result::Result<hyper::body::Frame<Self::Data>, Self::Error>>>
        {
            std::task::Poll::Ready(
                self.chunks
                    .pop_front()
                    .map(|res| res.map(hyper::body::Frame::data)),
            )
        }

        fn size_hint(&self) -> hyper::body::SizeHint {
            self.hint
        }
    }

    #[tokio::test]
    async fn read_bounded_body_single_frame_uses_zero_copy_fast_path() {
        let empty = read_bounded_body(Body::empty(), 64).await.unwrap();
        assert!(empty.is_empty());

        let payload = Bytes::from(vec![b'a'; 128]);
        let expected_ptr = payload.as_ptr();
        let read = read_bounded_body(Body::from(payload), 128).await.unwrap();
        assert_eq!(read.len(), 128);
        assert_eq!(read.as_ptr(), expected_ptr);

        let single_with_leading_empty = Bytes::from(vec![b'b'; 64]);
        let expected_ptr = single_with_leading_empty.as_ptr();
        let body = Body::new(ScriptedBody::new(
            [
                Ok(Bytes::new()),
                Ok(single_with_leading_empty),
                Ok(Bytes::new()),
            ],
            hyper::body::SizeHint::default(),
        ));
        let read = read_bounded_body(body, 64).await.unwrap();
        assert_eq!(read.len(), 64);
        assert_eq!(read.as_ptr(), expected_ptr);
    }

    #[tokio::test]
    async fn read_bounded_body_multi_frame_and_content_length_preallocation() {
        let chunks = vec![
            Ok(Bytes::from_static(b"hello ")),
            Ok(Bytes::new()),
            Ok(Bytes::from_static(b"world!")),
        ];
        let unknown_len_body =
            Body::new(ScriptedBody::new(chunks, hyper::body::SizeHint::default()));
        let read = read_bounded_body(unknown_len_body, 12).await.unwrap();
        assert_eq!(&read[..], b"hello world!");

        let hinted_chunks = vec![
            Ok(Bytes::from(vec![b'x'; 70_000])),
            Ok(Bytes::from(vec![b'y'; 70_000])),
        ];
        let mut exact_hint = hyper::body::SizeHint::new();
        exact_hint.set_lower(140_000);
        exact_hint.set_upper(140_000);
        let hinted_body = Body::new(ScriptedBody::new(hinted_chunks, exact_hint));
        let read = read_bounded_body(hinted_body, 140_000).await.unwrap();
        assert_eq!(read.len(), 140_000);
        assert!(read[..70_000].iter().all(|&b| b == b'x'));
        assert!(read[70_000..].iter().all(|&b| b == b'y'));
    }

    #[tokio::test]
    async fn read_bounded_body_enforces_limit_on_single_multi_and_spoofed_frames() {
        // Spoofed Content-Length larger than limit is rejected immediately.
        let mut oversized_hint = hyper::body::SizeHint::new();
        oversized_hint.set_lower(65);
        oversized_hint.set_upper(65);
        let body = Body::new(ScriptedBody::new(
            [Err(io::Error::other("should not poll"))],
            oversized_hint,
        ));
        assert_eq!(
            read_bounded_body(body, 64).await,
            Err(BodyReadError::TooLarge)
        );

        // Single oversized frame with missing Content-Length is rejected.
        let single_over = Body::new(ScriptedBody::new(
            [Ok(Bytes::from(vec![b'z'; 65]))],
            hyper::body::SizeHint::default(),
        ));
        assert_eq!(
            read_bounded_body(single_over, 64).await,
            Err(BodyReadError::TooLarge)
        );

        // Multi-frame body exceeding limit even when Content-Length is spoofed smaller.
        let mut spoofed_small = hyper::body::SizeHint::new();
        spoofed_small.set_lower(4);
        spoofed_small.set_upper(4);
        let multi_over = Body::new(ScriptedBody::new(
            [
                Ok(Bytes::from(vec![b'a'; 32])),
                Ok(Bytes::from(vec![b'b'; 33])),
            ],
            spoofed_small,
        ));
        assert_eq!(
            read_bounded_body(multi_over, 64).await,
            Err(BodyReadError::TooLarge)
        );

        // Stream transport error maps to BodyReadError::Invalid.
        let errored = Body::new(ScriptedBody::new(
            [
                Ok(Bytes::from_static(b"ok")),
                Err(io::Error::other("reset")),
            ],
            hyper::body::SizeHint::default(),
        ));
        assert_eq!(
            read_bounded_body(errored, 64).await,
            Err(BodyReadError::Invalid)
        );
    }
}
