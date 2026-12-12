//! Bounded, opt-in timing for signed PutVectors through the FIFO.
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    future::Future,
    sync::OnceLock,
    time::Instant,
};

use axum::{
    body::Body,
    http::{Request, Response},
};
use serde_json::json;
use uuid::Uuid;

tokio::task_local! {
    static TRACE: Trace;
}

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("S3SEARCH_FIFO_PUT_TRACE").as_deref() == Ok("1"))
}

/// Hyper calls the service after parsing the request headers. Capture that
/// boundary before the request enters the Axum router.
#[derive(Clone)]
pub(super) struct Ingress {
    started: Instant,
    unix_started_ms: Option<u128>,
    envoy_request_id: Option<Uuid>,
}

impl Ingress {
    fn now<B>(request: &Request<B>) -> Self {
        Self {
            started: Instant::now(),
            unix_started_ms: crate::read_trace::unix_time_ms(),
            envoy_request_id: envoy_request_id(request),
        }
    }

    pub(super) fn capture<B>(request: &mut Request<B>) {
        if request_enabled(request) {
            let ingress = Self::now(request);
            request.extensions_mut().insert(ingress);
        }
    }

    pub(super) fn take<B>(request: &mut Request<B>) -> Option<Self> {
        request_enabled(request).then(|| {
            request
                .extensions_mut()
                .remove()
                .unwrap_or_else(|| Self::now(request))
        })
    }
}

fn request_enabled<B>(request: &Request<B>) -> bool {
    request.method() == "POST" && request.uri().path() == "/PutVectors" && enabled()
}

fn envoy_request_id<B>(request: &Request<B>) -> Option<Uuid> {
    let mut ids = request.headers().get_all("x-request-id").iter();
    let id = ids.next()?.as_bytes();
    if id.len() != 36 || ids.next().is_some() {
        return None;
    }
    Uuid::try_parse_ascii(id).ok()
}

struct Trace {
    ingress: Ingress,
    request_id: RefCell<String>,
    status: Cell<Option<u16>>,
    phases: RefCell<Vec<(&'static str, Instant)>>,
}

impl Drop for Trace {
    fn drop(&mut self) {
        let elapsed_us = self.ingress.started.elapsed().as_micros();
        let unix_time_ms = crate::read_trace::unix_time_ms();
        let phases: BTreeMap<_, _> = self
            .phases
            .get_mut()
            .iter()
            .map(|&(name, at)| (name, at.duration_since(self.ingress.started).as_micros()))
            .collect();
        eprintln!(
            "{}",
            json!({
                "api_version": 1,
                "event": "fifo_put_request_timing",
                "request_id": self.request_id.get_mut(),
                "application_request_id": self.request_id.get_mut(),
                "envoy_request_id": self.ingress.envoy_request_id,
                "status": self.status.get(),
                "unix_started_ms": self.ingress.unix_started_ms,
                "unix_time_ms": unix_time_ms,
                "elapsed_us": elapsed_us,
                "phase_end_us": phases,
            })
        );
    }
}

pub(super) async fn request(
    ingress: Ingress,
    request_id: String,
    run: impl Future<Output = Response<Body>>,
) -> Response<Body> {
    TRACE
        .scope(
            Trace {
                ingress,
                request_id: RefCell::new(request_id),
                status: Cell::new(None),
                phases: RefCell::new(Vec::with_capacity(16)),
            },
            async {
                let response = run.await;
                TRACE.with(|trace| trace.status.set(Some(response.status().as_u16())));
                response
            },
        )
        .await
}

pub(super) fn bind_receipt(request_id: &str) {
    let _ = TRACE.try_with(|trace| request_id.clone_into(&mut trace.request_id.borrow_mut()));
}

pub(super) fn mark(phase: &'static str) {
    let _ = TRACE.try_with(|trace| record(trace, phase, Instant::now()));
}

pub(super) fn mark_enqueued(at: Instant) {
    let _ = TRACE.try_with(|trace| record(trace, "fifo_enqueued", at));
}

fn record(trace: &Trace, phase: &'static str, at: Instant) {
    let mut phases = trace.phases.borrow_mut();
    if phases.len() < 16 {
        phases.push((phase, at));
    }
}
