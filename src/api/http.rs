//! Bounded signed API HTTP transport. Authentication precedes business dispatch.
#[path = "http_common.rs"]
pub(super) mod http_common;

use crate::{
    Result,
    api::{
        Api,
        auth::{SigV4Verifier, SignedRequest},
        fifo_put_trace,
        resolver::{FileTenantResolver, TenantResolver},
    },
    engine::Principal,
};
use axum::{
    Router,
    body::Body,
    extract::State,
    http::{Request, Response},
    routing::any,
};
pub use http_common::{ApiServer, HttpCapacityRejection};
pub(super) use http_common::{
    DEFAULT_COLD_REQUESTS, DEFAULT_REQUESTS, DEFAULT_WAITING_QUERIES, WireResponse, wire_error,
};
use http_common::{
    HttpAdmission, MAX_BODY_BYTES, REQUEST_DEADLINE, auth_clock_now, await_with_request_deadline,
    failure_with_id, observe_traced_dispatch, read_bounded_body, request_timeout_response,
    resolve_credential, resolve_serving_context, validate_and_collect_headers, wire_response,
};
pub(crate) use http_common::{HttpBind, HttpLimits};
use std::sync::Arc;

#[derive(Clone)]
struct HttpState {
    read_only: bool,
    verifier: Arc<SigV4Verifier>,
    resolver: Arc<dyn TenantResolver>,
    admission: HttpAdmission,
    metrics: Arc<crate::metrics::Metrics>,
}

async fn dispatch(State(state): State<HttpState>, mut request: Request<Body>) -> Response<Body> {
    let ingress = fifo_put_trace::Ingress::take(&mut request);
    let metrics = state.metrics.clone();
    let receipt = super::writer_routes::has_hop(request.headers())
        .then(|| super::writer_routes::WriteReceipt::new(request.headers()));
    let request_id = receipt.as_ref().map_or_else(
        || uuid::Uuid::new_v4().to_string(),
        |receipt| receipt.id.clone(),
    );
    let run = dispatch_inner(state, request, request_id.clone(), receipt);
    observe_traced_dispatch(&metrics, ingress, &request_id, run).await
}

async fn dispatch_inner(
    state: HttpState,
    request: Request<Body>,
    mut request_id: String,
    mut receipt: Option<super::writer_routes::WriteReceipt>,
) -> Response<Body> {
    fifo_put_trace::mark("dispatch_started");
    let deadline = tokio::time::Instant::now() + REQUEST_DEADLINE;
    let query = request.method() == "POST" && request.uri().path() == "/QueryVectors";
    let vector_read =
        query || (request.method() == "POST" && request.uri().path() == "/GetVectors");
    let _permit = match state
        .admission
        .admit_or_reject(vector_read, &request_id)
        .await
    {
        Ok(permit) => permit,
        Err(rejection) => return *rejection,
    };
    fifo_put_trace::mark("http_admitted");
    let dispatch = async {
        let (parts, body) = request.into_parts();
        let operation = parts
            .uri
            .path()
            .strip_prefix('/')
            .unwrap_or(parts.uri.path());
        let headers = match validate_and_collect_headers(&parts, &request_id) {
            Ok(headers) => headers,
            Err(response) => return *response,
        };
        fifo_put_trace::mark("headers_validated");
        let body_limit = if parts.method == "POST" && parts.uri.path() == "/PutVectors" {
            super::MAX_PUT_VECTORS_BODY_BYTES
        } else {
            MAX_BODY_BYTES
        };
        let Ok(body) = read_bounded_body(body, body_limit).await else {
            return failure_with_id(
                400,
                "ValidationException",
                "invalid or oversized request body",
                &request_id,
            );
        };
        fifo_put_trace::mark("body_buffered");
        let now = match auth_clock_now(operation, &request_id) {
            Ok(now) => now,
            Err(response) => return *response,
        };
        let target = parts
            .uri
            .path_and_query()
            .map_or("/", |target| target.as_str());
        let signing = state.verifier.prepare(
            SignedRequest {
                method: parts.method.as_str(),
                target,
                headers: &headers,
                body: &body,
            },
            now,
        );
        let Ok(signing) = signing else {
            return failure_with_id(
                403,
                "AccessDeniedException",
                "request authentication denied",
                &request_id,
            );
        };
        fifo_put_trace::mark("sigv4_prepared");
        let mut cold = state.admission.cold();
        let binding = match resolve_credential(
            state.resolver.as_ref(),
            &mut cold,
            &signing.access_key,
            operation,
            &request_id,
        )
        .await
        {
            Ok(binding) => binding,
            Err(response) => return *response,
        };
        fifo_put_trace::mark("credential_resolved");
        let Ok(authenticated) = state.verifier.authenticate(&signing, binding.as_deref()) else {
            return failure_with_id(
                403,
                "AccessDeniedException",
                "request authentication denied",
                &request_id,
            );
        };
        fifo_put_trace::mark("sigv4_verified");
        if state.read_only
            && !(parts.method == "POST"
                && matches!(parts.uri.path(), "/QueryVectors" | "/GetVectors"))
        {
            return failure_with_id(
                403,
                "AccessDeniedException",
                "operation requires the writer",
                &request_id,
            );
        }
        let serving = match resolve_serving_context(
            state.resolver.as_ref(),
            &mut cold,
            &authenticated.tenant,
            operation,
            &request_id,
        )
        .await
        {
            Ok(serving) => serving,
            Err(response) => return *response,
        };
        fifo_put_trace::mark("tenant_resolved");
        state
            .resolver
            .authenticated_use(&authenticated.access_key, &authenticated.tenant);
        let Ok(principal) = Principal::local(authenticated.tenant) else {
            return failure_with_id(
                403,
                "AccessDeniedException",
                "request authentication denied",
                &request_id,
            );
        };
        let expected = headers
            .iter()
            .find(|(name, _)| name == "x-s3search-expected-resource-id")
            .map(|(_, value)| value.as_str());
        let idempotency_key = headers
            .iter()
            .find(|(name, _)| name == "x-s3search-idempotency-key")
            .map(|(_, value)| value.as_str());
        let api = serving.api();
        let translated = if parts.uri.path().starts_with("/tags/") {
            match translate_tag_request(parts.method.as_str(), &parts.uri, &body) {
                Ok(pair) => Some(pair),
                Err(message) => {
                    return failure_with_id(400, "ValidationException", message, &request_id);
                }
            }
        } else {
            None
        };
        let (dispatch_op, dispatch_body): (&str, &[u8]) = match &translated {
            Some((op, bytes)) => (op, bytes.as_slice()),
            None => (parts.uri.path(), &body),
        };
        if api.writer_routes.is_some()
            && matches!(operation, "PutVectors" | "DeleteVectors")
            && receipt.is_none()
        {
            let bound = super::writer_routes::WriteReceipt::new(&parts.headers);
            request_id.clone_from(&bound.id);
            fifo_put_trace::bind_receipt(&request_id);
            receipt = Some(bound);
        }
        let dispatch = Box::pin(api.dispatch_authenticated_wire_with_id(
            &principal,
            &authenticated.access_key,
            dispatch_op,
            dispatch_body,
            expected,
            idempotency_key,
            request_id.clone(),
        ));
        fifo_put_trace::mark("api_dispatched");
        let hop = super::writer_routes::has_hop(&parts.headers);
        if matches!(operation, "PutVectors" | "DeleteVectors")
            && let (Some(receipt), Some(routes)) = (&receipt, &api.writer_routes)
        {
            use super::writer_routes::{Destination, WRITE_TARGET};
            let routed = match api
                .destination(&principal, &body, &parts.headers, receipt)
                .await
            {
                Ok(Destination::Local(id, predecessor, permit)) => {
                    return wire_response(
                        WRITE_TARGET
                            .scope((id, predecessor, permit), dispatch)
                            .await,
                    );
                }
                Ok(Destination::Forward(assignment, _permit)) => {
                    routes
                        .forward(assignment, operation, body.clone(), &parts.headers, receipt)
                        .await
                }
                Err(failure) => Err(failure),
            };
            return routed.unwrap_or_else(|failure| {
                failure_with_id(failure.status, failure.code, failure.message, &request_id)
            });
        }
        if hop {
            return failure_with_id(
                503,
                "ServiceUnavailableException",
                "writer assignment unavailable",
                &request_id,
            );
        }
        wire_response(dispatch.await)
    };
    await_with_request_deadline(vector_read, deadline, dispatch)
        .await
        .unwrap_or_else(|| request_timeout_response(vector_read, &request_id))
}

fn translate_tag_request(
    method: &str,
    uri: &axum::http::Uri,
    body: &[u8],
) -> std::result::Result<(&'static str, Vec<u8>), &'static str> {
    let raw_arn = uri
        .path()
        .strip_prefix("/tags/")
        .ok_or("Invalid tag path")?;
    if raw_arn.is_empty() || raw_arn.contains('/') {
        return Err("Invalid resource ARN path");
    }
    let arn = super::auth::decode_percent_utf8(raw_arn)
        .map_err(|_| "Invalid percent-encoding in resource ARN")?;
    match method {
        "POST" => {
            if uri.query().is_some() {
                return Err("Unexpected query parameters on TagResource");
            }
            let super::StrictValue(parsed) = serde_json::from_slice::<super::StrictValue>(body)
                .map_err(|_| "Malformed JSON or duplicate object member")?;
            let serde_json::Value::Object(mut obj) = parsed else {
                return Err("Request body must be a JSON object");
            };
            if let Some(existing) = obj.get("resourceArn")
                && existing.as_str() != Some(arn.as_str())
            {
                return Err("Conflicting resourceArn in path and body");
            }
            obj.insert("resourceArn".into(), serde_json::Value::String(arn));
            let bytes = serde_json::to_vec(&serde_json::Value::Object(obj))
                .map_err(|_| "Invalid JSON body")?;
            Ok(("TagResource", bytes))
        }
        "GET" => {
            if uri.query().is_some() || !body.is_empty() {
                return Err("ListTagsForResource requires empty body and no query parameters");
            }
            let bytes = serde_json::to_vec(&serde_json::json!({ "resourceArn": arn }))
                .map_err(|_| "Invalid resource ARN")?;
            Ok(("ListTagsForResource", bytes))
        }
        "DELETE" => {
            if !body.is_empty() {
                return Err("UntagResource body must be empty");
            }
            let query = uri
                .query()
                .filter(|q| !q.is_empty())
                .ok_or("UntagResource requires tagKeys query parameter")?;
            let mut tag_keys = Vec::new();
            for pair in query.split('&') {
                let (raw_k, raw_v) = pair
                    .split_once('=')
                    .ok_or("Invalid query parameter in UntagResource")?;
                let key = super::auth::decode_percent_utf8(raw_k)
                    .map_err(|_| "Invalid percent-encoding in query key")?;
                if key != "tagKeys" {
                    return Err("Unsupported query parameter in UntagResource");
                }
                let val = super::auth::decode_percent_utf8(raw_v)
                    .map_err(|_| "Invalid percent-encoding in tagKeys value")?;
                if val.is_empty() {
                    return Err("Empty tagKey in UntagResource query");
                }
                tag_keys.push(val);
            }
            if tag_keys.is_empty() {
                return Err("UntagResource requires at least one tagKeys parameter");
            }
            let bytes = serde_json::to_vec(&serde_json::json!({
                "resourceArn": arn,
                "tagKeys": tag_keys,
            }))
            .map_err(|_| "Invalid UntagResource parameters")?;
            Ok(("UntagResource", bytes))
        }
        _ => Err("Unsupported HTTP method for tags resource"),
    }
}

pub fn router(api: Arc<Api>, verifier: Arc<SigV4Verifier>) -> Router {
    let resolver = Arc::new(FileTenantResolver::new(verifier.clone(), api.clone()));
    router_with_resolver(api.metrics(), verifier, resolver)
}

pub fn router_with_resolver(
    metrics: Arc<crate::metrics::Metrics>,
    verifier: Arc<SigV4Verifier>,
    resolver: Arc<dyn TenantResolver>,
) -> Router {
    router_with_cold_limit(metrics, verifier, resolver, DEFAULT_COLD_REQUESTS)
        .expect("default cold admission limit is within HTTP capacity")
}

/// Sets the number of requests allowed to wait on directory resolution and
/// dispatch cold. Keep at least one HTTP permit available for resident lookups.
pub fn router_with_cold_limit(
    metrics: Arc<crate::metrics::Metrics>,
    verifier: Arc<SigV4Verifier>,
    resolver: Arc<dyn TenantResolver>,
    cold_limit: usize,
) -> Result<Router> {
    router_with_admission_limits(
        metrics,
        verifier,
        resolver,
        cold_limit,
        DEFAULT_WAITING_QUERIES,
    )
}

/// Configures cold requests and the bounded queue before query body buffering.
/// A zero-length queue rejects immediately when all request permits are held.
pub fn router_with_admission_limits(
    metrics: Arc<crate::metrics::Metrics>,
    verifier: Arc<SigV4Verifier>,
    resolver: Arc<dyn TenantResolver>,
    cold_limit: usize,
    waiting_limit: usize,
) -> Result<Router> {
    let limits = HttpLimits {
        cold_requests: cold_limit,
        waiting_queries: waiting_limit,
        ..HttpLimits::default()
    }
    .validate()?;
    Ok(router_with_limits(
        metrics, verifier, resolver, limits, false,
    ))
}

fn router_with_limits(
    metrics: Arc<crate::metrics::Metrics>,
    verifier: Arc<SigV4Verifier>,
    resolver: Arc<dyn TenantResolver>,
    limits: HttpLimits,
    read_only: bool,
) -> Router {
    Router::new().fallback(any(dispatch)).with_state(HttpState {
        read_only,
        metrics,
        verifier,
        resolver,
        admission: HttpAdmission::new(limits),
    })
}

#[cfg(test)]
use http_common::{
    CONNECTION_MAX_AGE, DEFAULT_CONNECTIONS, HEADER_DEADLINE, accept_with_retry, serve_connection,
};
#[cfg(test)]
mod tests;
