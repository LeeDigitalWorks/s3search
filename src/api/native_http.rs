//! Versioned Native Namespace + Hybrid / Text Search HTTP adapter.
//!
//! Strictly separate from AWS S3 Vectors compatibility ([`super::s3vectors`])
//! while sharing [`Api`], `ObjectCatalog`, `Direct-WAL Pure Object Store`, and `SigV4Verifier`.
use crate::{
    Error, Result,
    api::{
        AdmissionWorkloadClass, Api, MAX_PUT_VECTORS_BODY_BYTES, admission_response,
        auth::{
            BearerAction, BearerScope, SigV4Verifier, SignedRequest, decode_percent_utf8,
            is_native_documents_upsert_path,
        },
        fifo_put_trace,
        http::http_common::{
            ApiServer, BodyReadError, DEFAULT_COLD_REQUESTS, DEFAULT_CONNECTIONS, DEFAULT_REQUESTS,
            DEFAULT_WAITING_QUERIES, HttpAdmission, HttpBind, HttpLimits, MAX_BODY_BYTES,
            REQUEST_DEADLINE, WireResponse, auth_clock_now, await_with_request_deadline,
            failure_with_id, observe_traced_dispatch, read_bounded_body, request_timeout_response,
            resolve_credential, resolve_serving_context, validate_request_headers, wire_response,
        },
        memory::{
            MemoryApi, MemoryDeleteRequest, MemoryFetchRequest, MemoryInput, MemoryKind,
            MemoryRecallHit, MemoryRecallRequest, MemoryRecallResponse, MemoryRecord,
            MemorySupersedeRequest, MemoryUpsertRequest,
        },
        native::{
            DEFAULT_INDEX_NAME, FacetBucket, NamespaceRef, NativeApi, NativeApiLimits,
            NativeDeleteRequest, NativeGetRequest, NativeQueryBatchItem, NativeQueryMode,
            NativeQueryOptions, NativeQueryRequest, NativeQueryResponse, NativeUpsertRequest,
            lexical_search_enabled,
        },
        resolver::{FileTenantResolver, TenantResolver},
    },
    catalog::IndexRecord,
    engine::{Principal, ReadConsistency, validate_read_consistency},
    model::{Document, FORMAT_VERSION, IndexSchema, MAX_BATCH_BYTES, Metric},
    text::FusionStrategy,
};
use axum::{
    Router,
    body::Body,
    extract::State,
    http::{Method, Request, Response},
    routing::any,
};
use bytes::Bytes;
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{
        self, DeserializeOwned, DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess,
        Visitor,
    },
};
use serde_json::Value;
use std::{
    borrow::Cow,
    cell::Cell,
    collections::{BTreeMap, HashSet},
    net::SocketAddr,
    sync::{Arc, atomic::AtomicU64},
    time::Instant,
};

/// Content type for binary vector query requests on `POST /v1/namespaces/{namespace}/query`.
pub const NATIVE_BINARY_QUERY_CONTENT_TYPE: &str = "application/vnd.s3search.query+bin";
/// Magic header prefix and version byte for binary vector query request payloads.
pub const BINARY_QUERY_MAGIC: &[u8; 5] = b"S3QB\x01";

const BINARY_QUERY_HEADER_BYTES: usize = 13;

#[derive(Clone)]
struct NativeHttpState {
    read_only: bool,
    native_limits: NativeApiLimits,
    verifier: Arc<SigV4Verifier>,
    resolver: Arc<dyn TenantResolver>,
    admission: HttpAdmission,
    metrics: Arc<crate::metrics::Metrics>,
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
    let limits = HttpLimits {
        cold_requests: DEFAULT_COLD_REQUESTS,
        waiting_queries: DEFAULT_WAITING_QUERIES,
        requests: DEFAULT_REQUESTS,
        connections: DEFAULT_CONNECTIONS,
        ..HttpLimits::default()
    };
    router_with_limits(metrics, verifier, resolver, limits, false)
}

pub(crate) fn router_with_limits(
    metrics: Arc<crate::metrics::Metrics>,
    verifier: Arc<SigV4Verifier>,
    resolver: Arc<dyn TenantResolver>,
    limits: HttpLimits,
    read_only: bool,
) -> Router {
    router_with_limits_and_native(
        metrics,
        verifier,
        resolver,
        limits,
        NativeApiLimits::default(),
        read_only,
    )
}

pub(crate) fn router_with_limits_and_native(
    metrics: Arc<crate::metrics::Metrics>,
    verifier: Arc<SigV4Verifier>,
    resolver: Arc<dyn TenantResolver>,
    limits: HttpLimits,
    native_limits: NativeApiLimits,
    read_only: bool,
) -> Router {
    Router::new()
        .fallback(any(dispatch))
        .with_state(NativeHttpState {
            read_only,
            native_limits,
            metrics,
            verifier,
            resolver,
            admission: HttpAdmission::new(limits),
        })
}

/// Bounded HTTP listener serving the Native Namespace + Hybrid / Text Search API.
pub struct NativeApiServer(ApiServer);

impl NativeApiServer {
    pub async fn bind(
        address: SocketAddr,
        allow_local_http: bool,
        api: Arc<Api>,
        verifier: Arc<SigV4Verifier>,
    ) -> Result<Self> {
        ApiServer::bind_listener(
            address,
            HttpBind::from_flags(allow_local_http, false)?,
            router(api, verifier),
            true,
            DEFAULT_CONNECTIONS,
        )
        .await
        .map(Self)
    }

    pub async fn bind_read_only(
        address: SocketAddr,
        allow_local_http: bool,
        api: Arc<Api>,
        verifier: Arc<SigV4Verifier>,
    ) -> Result<Self> {
        let resolver = Arc::new(FileTenantResolver::new(verifier.clone(), api.clone()));
        let limits = HttpLimits::default();
        Self::bind_signed(
            address,
            HttpBind::from_flags(allow_local_http, false)?,
            api.metrics(),
            verifier,
            resolver,
            limits,
            NativeApiLimits::default(),
            true,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn bind_signed(
        address: SocketAddr,
        scope: HttpBind,
        metrics: Arc<crate::metrics::Metrics>,
        verifier: Arc<SigV4Verifier>,
        resolver: Arc<dyn TenantResolver>,
        limits: HttpLimits,
        native_limits: NativeApiLimits,
        read_only: bool,
    ) -> Result<Self> {
        let app = router_with_limits_and_native(
            metrics,
            verifier,
            resolver,
            limits,
            native_limits,
            read_only,
        );
        ApiServer::bind_listener(address, scope, app, true, limits.connections)
            .await
            .map(Self)
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.0.local_addr()
    }

    pub(crate) async fn wait_for_listener_loss(&mut self) {
        self.0.wait_for_listener_loss().await;
    }

    pub async fn shutdown(self) -> Result<()> {
        self.0.shutdown().await
    }

    pub(crate) async fn shutdown_for_handoff(self) -> Result<()> {
        self.0.shutdown_for_handoff().await
    }
}

fn is_native_vector_read(method: &Method, path: &str) -> bool {
    if method != Method::POST {
        return false;
    }
    let Some(rest) = path.strip_prefix("/v1/namespaces/") else {
        return false;
    };
    let Some((_, action)) = rest.split_once('/') else {
        return false;
    };
    matches!(
        action,
        "query" | "queries" | "documents:fetch" | "documents%3Afetch"
    )
}

fn unauthorized_bearer(request_id: &str) -> Response<Body> {
    let mut response = failure_with_id(
        401,
        "UnauthorizedException",
        "missing or invalid bearer token",
        request_id,
    );
    response.headers_mut().insert(
        axum::http::header::WWW_AUTHENTICATE,
        axum::http::HeaderValue::from_static("Bearer"),
    );
    response
}

fn is_bearer_authorization(value: &str) -> bool {
    value.len() >= 6
        && value[..6].eq_ignore_ascii_case("bearer")
        && (value.len() == 6 || value.as_bytes()[6].is_ascii_whitespace())
}

async fn dispatch(
    State(state): State<NativeHttpState>,
    mut request: Request<Body>,
) -> Response<Body> {
    let ingress = fifo_put_trace::Ingress::take(&mut request);
    let metrics = state.metrics.clone();
    let request_id = uuid::Uuid::new_v4().to_string();
    let run = dispatch_inner(state, request, request_id.clone());
    observe_traced_dispatch(&metrics, ingress, &request_id, run).await
}

async fn dispatch_inner(
    state: NativeHttpState,
    request: Request<Body>,
    request_id: String,
) -> Response<Body> {
    let deadline = tokio::time::Instant::now() + REQUEST_DEADLINE;
    let vector_read = is_native_vector_read(request.method(), request.uri().path());
    let _permit = match state
        .admission
        .admit_or_reject(vector_read, &request_id)
        .await
    {
        Ok(permit) => permit,
        Err(rejection) => return *rejection,
    };
    let dispatch = async {
        let (parts, body) = request.into_parts();
        let operation = parts
            .uri
            .path()
            .strip_prefix('/')
            .unwrap_or(parts.uri.path());
        let validated_headers = match validate_request_headers(&parts, &request_id) {
            Ok(headers) => headers,
            Err(response) => return *response,
        };
        let body_limit =
            if parts.method == Method::POST && is_native_documents_upsert_path(parts.uri.path()) {
                MAX_PUT_VECTORS_BODY_BYTES
            } else {
                MAX_BODY_BYTES
            };
        let body = match read_bounded_body(body, body_limit).await {
            Ok(body) => body,
            Err(BodyReadError::TooLarge) => {
                return failure_with_id(
                    413,
                    "PayloadTooLargeException",
                    "request body exceeds maximum size",
                    &request_id,
                );
            }
            Err(BodyReadError::Invalid) => {
                return failure_with_id(
                    400,
                    "ValidationException",
                    "invalid request body",
                    &request_id,
                );
            }
        };
        let now = match auth_clock_now(operation, &request_id) {
            Ok(now) => now,
            Err(response) => return *response,
        };
        let target = parts
            .uri
            .path_and_query()
            .map_or("/", |target| target.as_str());
        let mut cold = state.admission.cold();
        let mut auth_headers = parts
            .headers
            .get_all(axum::http::header::AUTHORIZATION)
            .iter();
        let first_auth = auth_headers.next();
        let second_auth = auth_headers.next();
        let authenticated = match (first_auth, second_auth) {
            (None, _) => return unauthorized_bearer(&request_id),
            (Some(auth_value), None) if auth_value.to_str().is_ok_and(is_bearer_authorization) => {
                let Ok(authenticated) = state
                    .verifier
                    .verify_native_bearer_headers_with_extra_host_at(
                        validated_headers.headers(),
                        validated_headers.extra_host(),
                        now,
                    )
                else {
                    return unauthorized_bearer(&request_id);
                };
                authenticated
            }
            _ => {
                let headers = validated_headers.to_owned_pairs();
                let signing = state.verifier.prepare_native(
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
                let Ok(authenticated) = state.verifier.authenticate(&signing, binding.as_deref())
                else {
                    return failure_with_id(
                        403,
                        "AccessDeniedException",
                        "request authentication denied",
                        &request_id,
                    );
                };
                authenticated
            }
        };
        let route = match parse_native_route(&parts.method, &parts.uri, state.native_limits) {
            Ok(route) => route,
            Err(failure) => {
                return failure_with_id(
                    failure.status,
                    failure.code,
                    failure.message.as_ref(),
                    &request_id,
                );
            }
        };
        if let Some(scope) = &authenticated.scope {
            if !scope.allows_action(route.required_bearer_action()) {
                return failure_with_id(
                    403,
                    "AccessDeniedException",
                    "credential scope denies this operation",
                    &request_id,
                );
            }
            if let Some(namespace) = route.namespace() {
                if !scope.allows_namespace(namespace) {
                    return failure_with_id(
                        403,
                        "AccessDeniedException",
                        "credential scope denies this namespace",
                        &request_id,
                    );
                }
            } else if let NativeRoute::ListNamespaces { prefix, .. } = &route
                && let Some(requested) = prefix.as_deref()
                && !scope.can_match_prefix(requested)
            {
                return failure_with_id(
                    403,
                    "AccessDeniedException",
                    "credential scope denies this namespace",
                    &request_id,
                );
            }
        }
        if state.read_only && !route.is_read_only() {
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
        let content_type = parts
            .headers
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok());
        let admission_context = if serving.api().admission_enabled() {
            if let Some(max_units) = route.fast_max_estimated_units()
                && let Err(err) = serving.api().check_admission_concurrency(
                    &principal,
                    &authenticated.access_key,
                    route.budget_class(),
                    route.fast_workload_class(),
                    max_units,
                )
            {
                return wire_response(admission_response(err, request_id.clone()).into());
            }
            let (workload, estimated_units, query_include_extra) =
                classify_and_estimate_native_request(&route, content_type, &body);
            let work_kind = route.work_kind();
            match serving.api().admit_budget_weighted_estimated(
                &principal,
                &authenticated.access_key,
                route.budget_class(),
                workload,
                estimated_units,
            ) {
                Ok(permit) => permit.map(|p| {
                    (
                        super::AdmissionReconcileGuard::new_with_workload(
                            p,
                            serving.api().metrics(),
                            workload.label(),
                        ),
                        workload,
                        work_kind,
                        query_include_extra,
                    )
                }),
                Err(err) => {
                    if matches!(
                        err,
                        crate::admission::AdmissionError::Blocked
                            | crate::admission::AdmissionError::CredentialRevoked
                    ) {
                        serving.api().evict_tenant_cache(principal.tenant());
                    }
                    return wire_response(admission_response(err, request_id.clone()).into());
                }
            }
        } else {
            None
        };
        let idempotency_key = parts
            .headers
            .get("idempotency-key")
            .and_then(|value| value.to_str().ok());
        let shard_hint = resolve_shard_hint(&parts.headers, &principal, &route);
        let native = NativeApi::new(serving.shared_api()).with_limits(state.native_limits);
        let io_tenant: std::sync::Arc<str> = std::sync::Arc::from(principal.tenant());
        let is_query_route = matches!(
            route,
            NativeRoute::QueryNamespace(_)
                | NativeRoute::QueryBatchNamespace(_)
                | NativeRoute::RecallMemories(_)
        );
        let result = if let Some((reconcile_guard, workload, work_kind, query_include_extra)) =
            admission_context
        {
            if !route.is_read_only()
                && let Err(err) = serving.api().check_write_cell_placement(principal.tenant())
            {
                reconcile_guard.finish(1);
                return wire_response(super::Api::error_response(request_id.clone(), err).into());
            }
            let io_owner = if reconcile_guard.used_borrowed_slot() {
                s3v_objstore::IoOwner::HotQuery
            } else {
                s3v_objstore::IoOwner::QuietQuery
            };
            let run = Box::pin(super::ACTIVE_WORK_ACCOUNTING.scope(
                reconcile_guard.work_handle(),
                super::scope_active_request_resources(
                    reconcile_guard.resource_handle(),
                    Box::pin(execute_route(
                        native,
                        principal,
                        authenticated.scope.as_ref(),
                        route,
                        RoutePayload {
                            body: &body,
                            content_type,
                            idempotency_key,
                        },
                        request_id.clone(),
                    )),
                ),
            ));
            let request_contended = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let request_started = std::time::Instant::now();
            let wire_res = s3v_objstore::with_io_tenant(
                Arc::clone(&io_tenant),
                s3v_objstore::with_io_contention_tracker(
                    Arc::clone(&request_contended),
                    s3v_query::snapshot::with_cpu_tenant(
                        io_tenant,
                        s3v_query::snapshot::with_cpu_contention_tracker(
                            Arc::clone(&request_contended),
                            async {
                                if is_query_route {
                                    s3v_objstore::with_io_owner(io_owner, run).await
                                } else {
                                    run.await
                                }
                            },
                        ),
                    ),
                ),
            )
            .await;
            let request_elapsed = request_started.elapsed();
            if work_kind == NativeWorkKind::Query
                && (200..300).contains(&wire_res.status)
                && serde_json::from_slice::<NativeQueryHitsLenPeek>(&wire_res.body)
                    .is_ok_and(|peek| peek.hits == 0)
            {
                reconcile_guard.resource_handle().mark_result_empty();
            }
            let actual_units = actual_native_work_units(
                work_kind,
                wire_res.status,
                &wire_res.body,
                reconcile_guard.estimated_units(),
                workload,
                content_type,
                &body,
                query_include_extra,
            );
            let resources = reconcile_guard.finish_with_downstream_outcome_and_resources(
                actual_units,
                crate::admission::DownstreamOutcome::from_http_status_and_contention(
                    wire_res.status,
                    request_contended.load(std::sync::atomic::Ordering::Relaxed),
                ),
            );
            serving.api().metrics().observe_request_resources(
                workload.label(),
                &resources,
                request_elapsed,
            );
            wire_res
        } else {
            if !route.is_read_only()
                && let Err(err) = serving.api().check_write_cell_placement(principal.tenant())
            {
                return wire_response(super::Api::error_response(request_id.clone(), err).into());
            }
            let run = Box::pin(execute_route(
                native,
                principal,
                authenticated.scope.as_ref(),
                route,
                RoutePayload {
                    body: &body,
                    content_type,
                    idempotency_key,
                },
                request_id.clone(),
            ));
            s3v_objstore::with_io_tenant(
                Arc::clone(&io_tenant),
                s3v_query::snapshot::with_cpu_tenant(io_tenant, async {
                    if is_query_route {
                        s3v_objstore::with_io_owner(s3v_objstore::IoOwner::HotQuery, run).await
                    } else {
                        run.await
                    }
                }),
            )
            .await
        };
        let mut response = wire_response(result);
        if let Some(hint) = shard_hint
            && let Ok(value) = axum::http::HeaderValue::from_str(&hint)
        {
            response
                .headers_mut()
                .insert("x-s3search-shard-hint", value);
        }
        response
    };
    await_with_request_deadline(vector_read, deadline, dispatch)
        .await
        .unwrap_or_else(|| request_timeout_response(vector_read, &request_id))
}

enum NativeRoute {
    ListNamespaces {
        prefix: Option<String>,
        max_results: usize,
        next_token: Option<String>,
    },
    CreateNamespace(String),
    GetNamespace(String),
    DeleteNamespace(String),
    HintCacheWarm(String),
    PublishFreshness(String),
    UpsertDocuments(String),
    DeleteDocuments(String),
    FetchDocuments(String),
    QueryNamespace(String),
    QueryBatchNamespace(String),
    UpsertMemories(String),
    RecallMemories(String),
    SupersedeMemory(String),
    FetchMemories(String),
    DeleteMemories(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeWorkKind {
    Query,
    QueryBatch,
    RecallMemories,
    FetchDocuments,
    FetchMemories,
    Mutation,
    Admin,
}

impl NativeRoute {
    fn fast_workload_class(&self) -> AdmissionWorkloadClass {
        match self {
            Self::QueryNamespace(_) | Self::QueryBatchNamespace(_) => {
                AdmissionWorkloadClass::VectorQuery
            }
            Self::RecallMemories(_) => AdmissionWorkloadClass::FilteredOrHybridQuery,
            Self::ListNamespaces { .. }
            | Self::GetNamespace(_)
            | Self::HintCacheWarm(_)
            | Self::FetchDocuments(_)
            | Self::FetchMemories(_) => AdmissionWorkloadClass::PointRead,
            Self::UpsertDocuments(_)
            | Self::DeleteDocuments(_)
            | Self::UpsertMemories(_)
            | Self::SupersedeMemory(_)
            | Self::DeleteMemories(_) => AdmissionWorkloadClass::Mutation { batch_len: 1 },
            Self::CreateNamespace(_) | Self::DeleteNamespace(_) | Self::PublishFreshness(_) => {
                AdmissionWorkloadClass::Admin
            }
        }
    }

    /// Upper bound on estimated work units for routes safe to fast-reject on concurrency
    /// before parsing the body. `None` defers to `admit_estimated` so weight-limit errors
    /// (`WeightExceedsLimit` 400) are never masked by `429`.
    fn fast_max_estimated_units(&self) -> Option<u64> {
        match self {
            Self::QueryNamespace(_) | Self::FetchDocuments(_) | Self::FetchMemories(_) => Some(16),
            Self::RecallMemories(_) => Some(AdmissionWorkloadClass::FilteredOrHybridQuery.units()),
            Self::ListNamespaces { .. } | Self::GetNamespace(_) | Self::HintCacheWarm(_) => {
                Some(AdmissionWorkloadClass::PointRead.units())
            }
            Self::CreateNamespace(_) | Self::DeleteNamespace(_) | Self::PublishFreshness(_) => {
                Some(AdmissionWorkloadClass::Admin.units())
            }
            Self::QueryBatchNamespace(_)
            | Self::UpsertDocuments(_)
            | Self::DeleteDocuments(_)
            | Self::UpsertMemories(_)
            | Self::SupersedeMemory(_)
            | Self::DeleteMemories(_) => None,
        }
    }

    fn work_kind(&self) -> NativeWorkKind {
        match self {
            Self::QueryNamespace(_) => NativeWorkKind::Query,
            Self::QueryBatchNamespace(_) => NativeWorkKind::QueryBatch,
            Self::RecallMemories(_) => NativeWorkKind::RecallMemories,
            Self::FetchDocuments(_) => NativeWorkKind::FetchDocuments,
            Self::FetchMemories(_) => NativeWorkKind::FetchMemories,
            Self::UpsertDocuments(_)
            | Self::DeleteDocuments(_)
            | Self::UpsertMemories(_)
            | Self::SupersedeMemory(_)
            | Self::DeleteMemories(_) => NativeWorkKind::Mutation,
            Self::ListNamespaces { .. }
            | Self::CreateNamespace(_)
            | Self::GetNamespace(_)
            | Self::DeleteNamespace(_)
            | Self::HintCacheWarm(_)
            | Self::PublishFreshness(_) => NativeWorkKind::Admin,
        }
    }

    fn is_read_only(&self) -> bool {
        matches!(
            self,
            Self::ListNamespaces { .. }
                | Self::GetNamespace(_)
                | Self::HintCacheWarm(_)
                | Self::FetchDocuments(_)
                | Self::QueryNamespace(_)
                | Self::QueryBatchNamespace(_)
                | Self::RecallMemories(_)
                | Self::FetchMemories(_)
        )
    }

    fn required_bearer_action(&self) -> BearerAction {
        match self {
            Self::ListNamespaces { .. } => BearerAction::NamespaceList,
            Self::GetNamespace(_) => BearerAction::NamespaceRead,
            Self::CreateNamespace(_) => BearerAction::NamespaceCreate,
            Self::DeleteNamespace(_) => BearerAction::NamespaceDelete,
            Self::QueryNamespace(_)
            | Self::QueryBatchNamespace(_)
            | Self::RecallMemories(_)
            | Self::HintCacheWarm(_) => BearerAction::Query,
            Self::FetchDocuments(_) | Self::FetchMemories(_) => BearerAction::Fetch,
            Self::UpsertDocuments(_)
            | Self::UpsertMemories(_)
            | Self::SupersedeMemory(_)
            | Self::PublishFreshness(_) => BearerAction::Upsert,
            Self::DeleteDocuments(_) | Self::DeleteMemories(_) => BearerAction::Delete,
        }
    }

    fn budget_class(&self) -> crate::policy::BudgetClass {
        use crate::policy::BudgetClass as B;
        match self {
            Self::ListNamespaces { .. }
            | Self::GetNamespace(_)
            | Self::HintCacheWarm(_)
            | Self::FetchDocuments(_)
            | Self::QueryNamespace(_)
            | Self::QueryBatchNamespace(_)
            | Self::RecallMemories(_)
            | Self::FetchMemories(_) => B::Query,
            Self::UpsertDocuments(_)
            | Self::DeleteDocuments(_)
            | Self::UpsertMemories(_)
            | Self::SupersedeMemory(_)
            | Self::DeleteMemories(_) => B::Write,
            Self::CreateNamespace(_) | Self::DeleteNamespace(_) | Self::PublishFreshness(_) => {
                B::Admin
            }
        }
    }

    fn namespace(&self) -> Option<&str> {
        match self {
            Self::ListNamespaces { .. } => None,
            Self::HintCacheWarm(ns)
            | Self::PublishFreshness(ns)
            | Self::CreateNamespace(ns)
            | Self::GetNamespace(ns)
            | Self::DeleteNamespace(ns)
            | Self::UpsertDocuments(ns)
            | Self::DeleteDocuments(ns)
            | Self::FetchDocuments(ns)
            | Self::QueryNamespace(ns)
            | Self::QueryBatchNamespace(ns)
            | Self::UpsertMemories(ns)
            | Self::RecallMemories(ns)
            | Self::SupersedeMemory(ns)
            | Self::FetchMemories(ns)
            | Self::DeleteMemories(ns) => Some(ns.as_str()),
        }
    }
}

struct RouteFailure {
    status: u16,
    code: &'static str,
    message: Cow<'static, str>,
}

fn route_invalid(message: impl Into<Cow<'static, str>>) -> RouteFailure {
    RouteFailure {
        status: 400,
        code: "ValidationException",
        message: message.into(),
    }
}

fn parse_native_route(
    method: &Method,
    uri: &axum::http::Uri,
    limits: NativeApiLimits,
) -> std::result::Result<NativeRoute, RouteFailure> {
    let path = uri.path();
    if path == "/v1/namespaces" {
        if method != Method::GET {
            return Err(RouteFailure {
                status: 405,
                code: "MethodNotAllowedException",
                message: Cow::Borrowed("Method not allowed for /v1/namespaces"),
            });
        }
        let (prefix, max_results, next_token) = parse_list_query(uri.query(), limits)?;
        return Ok(NativeRoute::ListNamespaces {
            prefix,
            max_results,
            next_token,
        });
    }
    let Some(rest) = path.strip_prefix("/v1/namespaces/") else {
        return Err(RouteFailure {
            status: 404,
            code: "NotFoundException",
            message: Cow::Borrowed("Route not found"),
        });
    };
    if rest.is_empty() {
        return Err(route_invalid("Invalid namespace path"));
    }
    let mut segments = Vec::new();
    for raw in rest.split('/') {
        if raw.is_empty() || segments.len() >= 2 {
            return Err(RouteFailure {
                status: 404,
                code: "NotFoundException",
                message: Cow::Borrowed("Route not found"),
            });
        }
        let decoded =
            decode_percent_utf8(raw).map_err(|_| route_invalid("Invalid percent-encoding"))?;
        if decoded.is_empty() || matches!(decoded.as_str(), "." | "..") {
            return Err(route_invalid("Invalid path segment"));
        }
        segments.push(decoded);
    }
    if uri.query().is_some() {
        return Err(route_invalid("Unexpected query parameters"));
    }
    match segments.as_slice() {
        [namespace] => match *method {
            Method::PUT => Ok(NativeRoute::CreateNamespace(namespace.clone())),
            Method::GET => Ok(NativeRoute::GetNamespace(namespace.clone())),
            Method::DELETE => Ok(NativeRoute::DeleteNamespace(namespace.clone())),
            _ => Err(RouteFailure {
                status: 405,
                code: "MethodNotAllowedException",
                message: Cow::Borrowed("Method not allowed for namespace resource"),
            }),
        },
        [namespace, action] => match action.as_str() {
            "hint_cache_warm" => {
                if method != Method::GET {
                    return Err(RouteFailure {
                        status: 405,
                        code: "MethodNotAllowedException",
                        message: Cow::Borrowed("GET required for hint_cache_warm"),
                    });
                }
                Ok(NativeRoute::HintCacheWarm(namespace.clone()))
            }
            "freshness:publish" => {
                if method != Method::POST {
                    return Err(RouteFailure {
                        status: 405,
                        code: "MethodNotAllowedException",
                        message: Cow::Borrowed("POST required for freshness:publish"),
                    });
                }
                Ok(NativeRoute::PublishFreshness(namespace.clone()))
            }
            "documents" | "documents:delete" | "documents:fetch" | "query" | "queries"
            | "memories" | "memories:recall" | "memories:supersede" | "memories:fetch"
            | "memories:delete" => {
                if method != Method::POST {
                    return Err(RouteFailure {
                        status: 405,
                        code: "MethodNotAllowedException",
                        message: Cow::Borrowed("POST required for namespace action"),
                    });
                }
                match action.as_str() {
                    "documents" => Ok(NativeRoute::UpsertDocuments(namespace.clone())),
                    "documents:delete" => Ok(NativeRoute::DeleteDocuments(namespace.clone())),
                    "documents:fetch" => Ok(NativeRoute::FetchDocuments(namespace.clone())),
                    "query" => Ok(NativeRoute::QueryNamespace(namespace.clone())),
                    "queries" => Ok(NativeRoute::QueryBatchNamespace(namespace.clone())),
                    "memories" => Ok(NativeRoute::UpsertMemories(namespace.clone())),
                    "memories:recall" => Ok(NativeRoute::RecallMemories(namespace.clone())),
                    "memories:supersede" => Ok(NativeRoute::SupersedeMemory(namespace.clone())),
                    "memories:fetch" => Ok(NativeRoute::FetchMemories(namespace.clone())),
                    "memories:delete" => Ok(NativeRoute::DeleteMemories(namespace.clone())),
                    _ => unreachable!(),
                }
            }
            _ => Err(RouteFailure {
                status: 404,
                code: "NotFoundException",
                message: Cow::Borrowed("Route not found"),
            }),
        },
        _ => Err(RouteFailure {
            status: 404,
            code: "NotFoundException",
            message: Cow::Borrowed("Route not found"),
        }),
    }
}

fn parse_list_query(
    raw_query: Option<&str>,
    limits: NativeApiLimits,
) -> std::result::Result<(Option<String>, usize, Option<String>), RouteFailure> {
    let Some(query) = raw_query else {
        return Ok((None, limits.default_list_namespaces_limit, None));
    };
    if query.is_empty() {
        return Err(route_invalid("Empty query string"));
    }
    let mut prefix = None;
    let mut max_results = None;
    let mut next_token = None;
    for pair in query.split('&') {
        let (raw_k, raw_v) = pair
            .split_once('=')
            .ok_or_else(|| route_invalid("Malformed query parameter"))?;
        let key = decode_percent_utf8(raw_k)
            .map_err(|_| route_invalid("Invalid percent-encoding in query key"))?;
        let val = decode_percent_utf8(raw_v)
            .map_err(|_| route_invalid("Invalid percent-encoding in query value"))?;
        match key.as_str() {
            "prefix" => {
                if prefix.replace(val).is_some() {
                    return Err(route_invalid("Duplicate prefix parameter"));
                }
            }
            "max_results" => {
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| route_invalid("Invalid max_results parameter"))?;
                if !(1..=limits.max_list_namespaces_limit).contains(&parsed) {
                    return Err(route_invalid(format!(
                        "max_results must be between 1 and {}",
                        limits.max_list_namespaces_limit
                    )));
                }
                if max_results.replace(parsed).is_some() {
                    return Err(route_invalid("Duplicate max_results parameter"));
                }
            }
            "next_token" => {
                if val.is_empty() {
                    return Err(route_invalid("Empty next_token parameter"));
                }
                if next_token.replace(val).is_some() {
                    return Err(route_invalid("Duplicate next_token parameter"));
                }
            }
            _ => return Err(route_invalid("Unsupported query parameter")),
        }
    }
    Ok((
        prefix,
        max_results.unwrap_or(limits.default_list_namespaces_limit),
        next_token,
    ))
}

fn default_true() -> bool {
    true
}

fn default_mode() -> WireQueryMode {
    WireQueryMode::Vector
}

fn default_rrf_k() -> usize {
    crate::text::RRF_CONSTANT
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VectorConfigBody {
    dimension: usize,
    metric: Metric,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateNamespaceBody {
    vector: VectorConfigBody,
    #[serde(default)]
    non_filterable_metadata_keys: Vec<String>,
    #[serde(default = "default_true")]
    #[allow(dead_code)]
    text_enabled: bool,
    #[serde(default)]
    shard_count: Option<usize>,
    #[serde(default)]
    shard_routing: Option<crate::catalog::ShardRouting>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDocument {
    key: String,
    vector: Vec<f32>,
    #[serde(default)]
    metadata: BTreeMap<String, Value>,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpsertDocumentsBody {
    documents: Vec<WireDocument>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteDocumentsBody {
    keys: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FetchDocumentsBody {
    keys: Vec<String>,
    #[serde(default = "default_true")]
    include_vector: bool,
    #[serde(default = "default_true")]
    include_metadata: bool,
    #[serde(default)]
    include_text: bool,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum WireQueryMode {
    Vector,
    Lexical,
    Hybrid,
}

impl From<WireQueryMode> for NativeQueryMode {
    fn from(mode: WireQueryMode) -> Self {
        match mode {
            WireQueryMode::Vector => Self::Vector,
            WireQueryMode::Lexical => Self::Lexical,
            WireQueryMode::Hybrid => Self::Hybrid,
        }
    }
}

impl From<NativeQueryMode> for WireQueryMode {
    fn from(mode: NativeQueryMode) -> Self {
        match mode {
            NativeQueryMode::Vector => Self::Vector,
            NativeQueryMode::Lexical => Self::Lexical,
            NativeQueryMode::Hybrid => Self::Hybrid,
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum WireFusion {
    Rrf {
        #[serde(default = "default_rrf_k")]
        k: usize,
    },
    Linear {
        alpha: f64,
    },
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum WireConsistency {
    Strong,
    Eventual,
}

impl From<ReadConsistency> for WireConsistency {
    fn from(value: ReadConsistency) -> Self {
        match value {
            ReadConsistency::Strong => Self::Strong,
            ReadConsistency::Eventual { .. } => Self::Eventual,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryBody {
    #[serde(default = "default_mode")]
    mode: WireQueryMode,
    #[serde(default)]
    vector: Option<Vec<f32>>,
    #[serde(default)]
    text_query: Option<String>,
    #[serde(default)]
    text_fields: Option<BTreeMap<String, f64>>,
    top_k: usize,
    #[serde(default)]
    filter: Option<Value>,
    #[serde(default)]
    fusion: Option<WireFusion>,
    #[serde(default)]
    consistency: Option<WireConsistency>,
    #[serde(default)]
    max_staleness_ms: Option<u64>,
    #[serde(default)]
    include_vector: bool,
    #[serde(default)]
    include_metadata: bool,
    #[serde(default)]
    include_text: bool,
    #[serde(default)]
    facets: Vec<String>,
    #[serde(default)]
    explain: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryBatchBody {
    #[serde(default)]
    consistency: Option<WireConsistency>,
    #[serde(default)]
    max_staleness_ms: Option<u64>,
    queries: Vec<QueryBody>,
}

#[derive(Serialize)]
struct WireFetchedDocument {
    key: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    vector: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
}

#[derive(Serialize)]
struct WireQueryHit {
    key: String,
    score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    distance: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lexical_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vector_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vector_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lexical_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vector: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
}

#[derive(Serialize)]
struct WireNamespaceDescriptor<'a> {
    namespace: &'a str,
    dimension: usize,
    metric: Metric,
    non_filterable_metadata_keys: &'a [String],
    lexical_search_enabled: bool,
    shard_count: usize,
    shard_routing: crate::catalog::ShardRouting,
}

#[derive(Serialize)]
struct WireListNamespacesBody<'a> {
    namespaces: Vec<WireNamespaceDescriptor<'a>>,
    next_token: Option<String>,
}

#[derive(Serialize)]
struct WireUpsertBody {
    upserted: usize,
}

#[derive(Serialize)]
struct WireDeleteBody {
    deleted: usize,
}

#[derive(Serialize)]
struct WireEmptyBody {}

#[derive(Serialize)]
struct WireFetchDocumentsBody {
    documents: Vec<WireFetchedDocument>,
}

#[derive(Serialize)]
struct WireQueryBody {
    mode: WireQueryMode,
    metric: Metric,
    consistency: WireConsistency,
    snapshot_age_ms: u64,
    hits: Vec<WireQueryHit>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    facets: BTreeMap<String, Vec<FacetBucket>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    explain: Option<Box<s3v_query::snapshot::QueryExplain>>,
}

#[derive(Serialize)]
struct WireQueryBatchBody {
    consistency: WireConsistency,
    snapshot_age_ms: u64,
    results: Vec<WireQueryBody>,
}

fn default_importance() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MemoryInputBody {
    id: String,
    #[serde(default)]
    kind: MemoryKind,
    text: String,
    vector: Vec<f32>,
    agent_id: String,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    created_at_ms: Option<i64>,
    #[serde(default)]
    valid_at_ms: Option<i64>,
    #[serde(default)]
    expires_at_ms: Option<i64>,
    #[serde(default = "default_importance")]
    importance: f64,
    #[serde(default)]
    metadata: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpsertMemoriesBody {
    memories: Vec<MemoryInputBody>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecallMemoriesBody {
    #[serde(default)]
    agent_id: Option<String>,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    mode: Option<WireQueryMode>,
    #[serde(default)]
    query_vector: Option<Vec<f32>>,
    #[serde(default)]
    text_query: Option<String>,
    #[serde(default)]
    text_fields: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    pinned_limit: Option<usize>,
    #[serde(default)]
    as_of_ms: Option<i64>,
    #[serde(default)]
    half_life_ms: Option<f64>,
    #[serde(default)]
    filter: Option<Value>,
    #[serde(default)]
    fusion: Option<WireFusion>,
    #[serde(default)]
    consistency: Option<WireConsistency>,
    #[serde(default)]
    max_staleness_ms: Option<u64>,
    #[serde(default)]
    include_vector: bool,
    #[serde(default = "default_true")]
    include_metadata: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SupersedeMemoryBody {
    target_id: String,
    replacement: MemoryInputBody,
    #[serde(default)]
    invalidated_at_ms: Option<i64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FetchMemoriesBody {
    ids: Vec<String>,
    #[serde(default)]
    include_vector: bool,
    #[serde(default = "default_true")]
    include_metadata: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteMemoriesBody {
    ids: Vec<String>,
}

#[derive(Serialize)]
struct WireMemoryRecord {
    id: String,
    kind: MemoryKind,
    active: bool,
    text: String,
    agent_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    user_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<String>,
    created_at_ms: i64,
    valid_at_ms: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    expires_at_ms: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    superseded_by: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invalidated_at_ms: Option<i64>,
    importance: f64,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    metadata: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vector: Option<Vec<f32>>,
}

#[derive(Serialize)]
struct WireMemoryRecallHit {
    #[serde(flatten)]
    record: WireMemoryRecord,
    score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    distance: Option<f64>,
    effective_score: f64,
}

#[derive(Serialize)]
struct WireRecallMemoriesResponse {
    mode: WireQueryMode,
    metric: Metric,
    consistency: WireConsistency,
    snapshot_age_ms: u64,
    as_of_ms: i64,
    prefix_digest: String,
    routing_affinity_key: String,
    stable_prefix_memories: Vec<WireMemoryRecallHit>,
    dynamic_suffix_memories: Vec<WireMemoryRecallHit>,
}

#[derive(Serialize)]
struct WireSupersedeMemoryResponse {
    superseded_id: String,
    replacement_id: String,
    invalidated_at_ms: i64,
}

#[derive(Serialize)]
struct WireFetchMemoriesResponse {
    memories: Vec<WireMemoryRecord>,
}

fn wire_memory_record(record: MemoryRecord) -> WireMemoryRecord {
    WireMemoryRecord {
        id: record.id,
        kind: record.kind,
        active: record.active,
        text: record.text,
        agent_id: record.agent_id,
        user_id: record.user_id,
        session_id: record.session_id,
        created_at_ms: record.created_at_ms,
        valid_at_ms: record.valid_at_ms,
        expires_at_ms: record.expires_at_ms,
        superseded_by: record.superseded_by,
        invalidated_at_ms: record.invalidated_at_ms,
        importance: record.importance,
        metadata: record.metadata,
        vector: record.vector,
    }
}

fn wire_memory_hit(hit: MemoryRecallHit) -> WireMemoryRecallHit {
    WireMemoryRecallHit {
        record: wire_memory_record(hit.record),
        score: hit.score,
        distance: hit.distance,
        effective_score: hit.effective_score,
    }
}

fn wire_recall_body(resp: MemoryRecallResponse) -> WireRecallMemoriesResponse {
    WireRecallMemoriesResponse {
        mode: WireQueryMode::from(resp.mode),
        metric: resp.metric,
        consistency: WireConsistency::from(resp.consistency),
        snapshot_age_ms: resp.snapshot_age_ms,
        as_of_ms: resp.as_of_ms,
        prefix_digest: resp.prefix_digest,
        routing_affinity_key: resp.routing_affinity_key,
        stable_prefix_memories: resp
            .stable_prefix_memories
            .into_iter()
            .map(wire_memory_hit)
            .collect(),
        dynamic_suffix_memories: resp
            .dynamic_suffix_memories
            .into_iter()
            .map(wire_memory_hit)
            .collect(),
    }
}

fn memory_input_from_body(body: MemoryInputBody) -> MemoryInput {
    MemoryInput {
        id: body.id,
        kind: body.kind,
        text: body.text,
        vector: body.vector,
        agent_id: body.agent_id,
        user_id: body.user_id,
        session_id: body.session_id,
        created_at_ms: body.created_at_ms,
        valid_at_ms: body.valid_at_ms,
        expires_at_ms: body.expires_at_ms,
        importance: body.importance,
        metadata: body.metadata,
    }
}

fn parse_wire_consistency(
    consistency: Option<WireConsistency>,
    max_staleness_ms: Option<u64>,
    default_eventual_max_staleness_ms: u64,
) -> std::result::Result<ReadConsistency, RouteFailure> {
    match (consistency, max_staleness_ms) {
        (None | Some(WireConsistency::Strong), None) => Ok(ReadConsistency::Strong),
        (None | Some(WireConsistency::Strong), Some(_)) => Err(route_invalid(
            "max_staleness_ms requires consistency=eventual",
        )),
        (Some(WireConsistency::Eventual), ms) => {
            let max_staleness_ms = ms.unwrap_or(default_eventual_max_staleness_ms);
            let parsed = ReadConsistency::Eventual { max_staleness_ms };
            validate_read_consistency(parsed)
                .map_err(|_| route_invalid("max_staleness_ms must be between 100 and 30000"))?;
            Ok(parsed)
        }
    }
}

struct BuiltQueryItem {
    request: NativeQueryRequest,
    text_fields: Option<BTreeMap<String, f64>>,
    facets: Vec<String>,
    explain: bool,
}

fn build_query_item(
    ns_ref: NamespaceRef,
    parsed: QueryBody,
    request_id: &str,
) -> std::result::Result<BuiltQueryItem, WireResponse> {
    if parsed
        .vector
        .as_ref()
        .is_some_and(|vector| vector.iter().any(|value| !value.is_finite()))
    {
        return Err(route_error_response(
            route_invalid("Query vector values must be finite"),
            request_id.to_owned(),
        ));
    }
    let filter = match parsed
        .filter
        .as_ref()
        .map(super::s3vectors::parse_filter_value)
        .transpose()
    {
        Ok(filter) => filter,
        Err(failure) => {
            return Err(native_wire_error(
                failure.status,
                failure.code,
                failure.message,
                request_id.to_owned(),
            ));
        }
    };
    let fusion = match parsed.fusion {
        Some(WireFusion::Rrf { k }) => FusionStrategy::Rrf { k },
        Some(WireFusion::Linear { alpha }) => FusionStrategy::Linear { alpha },
        None => FusionStrategy::default(),
    };
    Ok(BuiltQueryItem {
        request: NativeQueryRequest {
            namespace: ns_ref,
            mode: parsed.mode.into(),
            vector: parsed.vector,
            text_query: parsed.text_query,
            top_k: parsed.top_k,
            filter,
            fusion,
            include_vector: parsed.include_vector,
            include_metadata: parsed.include_metadata,
            include_text: parsed.include_text,
        },
        text_fields: parsed.text_fields,
        facets: parsed.facets,
        explain: parsed.explain,
    })
}

fn wire_query_body(resp: NativeQueryResponse) -> WireQueryBody {
    let hits: Vec<WireQueryHit> = resp
        .hits
        .into_iter()
        .map(|hit| WireQueryHit {
            key: hit.key,
            score: hit.score,
            distance: hit.distance,
            lexical_rank: hit.lexical_rank,
            vector_rank: hit.vector_rank,
            vector_score: hit.vector_score,
            lexical_score: hit.lexical_score,
            vector: hit.vector,
            metadata: hit.metadata,
            text: hit.text,
        })
        .collect();
    WireQueryBody {
        mode: WireQueryMode::from(resp.mode),
        metric: resp.metric,
        consistency: WireConsistency::from(resp.consistency),
        snapshot_age_ms: resp.snapshot_age_ms,
        hits,
        facets: resp.facets,
        explain: resp.explain,
    }
}

struct StrictJsonDeserializer<'a, D> {
    inner: D,
    duplicate_key: &'a Cell<bool>,
}

macro_rules! forward_strict_deserialize {
    ($($method:ident($($arg:ident: $ty:ty),*)),* $(,)?) => {
        $(
            fn $method<V: Visitor<'de>>(
                self,
                $($arg: $ty,)*
                visitor: V,
            ) -> std::result::Result<V::Value, Self::Error> {
                self.inner.$method($($arg,)* visitor)
            }
        )*
    };
}

impl<'de, 'a, D: Deserializer<'de>> Deserializer<'de> for StrictJsonDeserializer<'a, D> {
    type Error = D::Error;

    forward_strict_deserialize!(
        deserialize_bool(),
        deserialize_i8(),
        deserialize_i16(),
        deserialize_i32(),
        deserialize_i64(),
        deserialize_i128(),
        deserialize_u8(),
        deserialize_u16(),
        deserialize_u32(),
        deserialize_u64(),
        deserialize_u128(),
        deserialize_f32(),
        deserialize_f64(),
        deserialize_char(),
        deserialize_str(),
        deserialize_string(),
        deserialize_bytes(),
        deserialize_byte_buf(),
        deserialize_unit(),
        deserialize_unit_struct(name: &'static str),
        deserialize_identifier(),
    );

    fn deserialize_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_any(StrictVisitor {
            inner: visitor,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_option<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_option(StrictVisitor {
            inner: visitor,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_newtype_struct(
            name,
            StrictVisitor {
                inner: visitor,
                duplicate_key: self.duplicate_key,
            },
        )
    }

    fn deserialize_seq<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_seq(StrictVisitor {
            inner: visitor,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_tuple(
            len,
            StrictVisitor {
                inner: visitor,
                duplicate_key: self.duplicate_key,
            },
        )
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        len: usize,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_tuple_struct(
            name,
            len,
            StrictVisitor {
                inner: visitor,
                duplicate_key: self.duplicate_key,
            },
        )
    }

    fn deserialize_map<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_map(StrictVisitor {
            inner: visitor,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_struct(
            name,
            fields,
            StrictVisitor {
                inner: visitor,
                duplicate_key: self.duplicate_key,
            },
        )
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_enum(
            name,
            variants,
            StrictVisitor {
                inner: visitor,
                duplicate_key: self.duplicate_key,
            },
        )
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        // Drive nested object/array visitors even on ignored values so duplicate keys cannot hide.
        self.inner.deserialize_any(StrictVisitor {
            inner: visitor,
            duplicate_key: self.duplicate_key,
        })
    }

    fn is_human_readable(&self) -> bool {
        self.inner.is_human_readable()
    }
}

struct StrictVisitor<'a, V> {
    inner: V,
    duplicate_key: &'a Cell<bool>,
}

macro_rules! forward_strict_visit {
    ($($method:ident($ty:ty)),* $(,)?) => {
        $(
            fn $method<E: de::Error>(self, v: $ty) -> std::result::Result<Self::Value, E> {
                self.inner.$method(v)
            }
        )*
    };
}

impl<'de, 'a, V: Visitor<'de>> Visitor<'de> for StrictVisitor<'a, V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.inner.expecting(f)
    }

    forward_strict_visit!(
        visit_bool(bool),
        visit_i8(i8),
        visit_i16(i16),
        visit_i32(i32),
        visit_i64(i64),
        visit_i128(i128),
        visit_u8(u8),
        visit_u16(u16),
        visit_u32(u32),
        visit_u64(u64),
        visit_u128(u128),
        visit_f32(f32),
        visit_f64(f64),
        visit_char(char),
        visit_str(&str),
        visit_borrowed_str(&'de str),
        visit_string(String),
        visit_bytes(&[u8]),
        visit_borrowed_bytes(&'de [u8]),
        visit_byte_buf(Vec<u8>),
    );

    fn visit_none<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        self.inner.visit_none()
    }

    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        self.inner.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        self.inner.visit_some(StrictJsonDeserializer {
            inner: deserializer,
            duplicate_key: self.duplicate_key,
        })
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        self.inner.visit_newtype_struct(StrictJsonDeserializer {
            inner: deserializer,
            duplicate_key: self.duplicate_key,
        })
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> std::result::Result<Self::Value, A::Error> {
        self.inner.visit_seq(StrictSeqAccess {
            inner: seq,
            duplicate_key: self.duplicate_key,
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> std::result::Result<Self::Value, A::Error> {
        self.inner.visit_map(StrictMapAccess {
            inner: map,
            seen: HashSet::new(),
            duplicate_key: self.duplicate_key,
        })
    }

    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> std::result::Result<Self::Value, A::Error> {
        self.inner.visit_enum(StrictEnumAccess {
            inner: data,
            duplicate_key: self.duplicate_key,
        })
    }
}

struct StrictSeed<'a, T> {
    inner: T,
    duplicate_key: &'a Cell<bool>,
}

impl<'de, 'a, T: DeserializeSeed<'de>> DeserializeSeed<'de> for StrictSeed<'a, T> {
    type Value = T::Value;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        self.inner.deserialize(StrictJsonDeserializer {
            inner: deserializer,
            duplicate_key: self.duplicate_key,
        })
    }
}

struct StrictSeqAccess<'a, A> {
    inner: A,
    duplicate_key: &'a Cell<bool>,
}

impl<'de, 'a, A: SeqAccess<'de>> SeqAccess<'de> for StrictSeqAccess<'a, A> {
    type Error = A::Error;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> std::result::Result<Option<T::Value>, Self::Error> {
        self.inner.next_element_seed(StrictSeed {
            inner: seed,
            duplicate_key: self.duplicate_key,
        })
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}

struct StrictEnumAccess<'a, A> {
    inner: A,
    duplicate_key: &'a Cell<bool>,
}

impl<'de, 'a, A: EnumAccess<'de>> EnumAccess<'de> for StrictEnumAccess<'a, A> {
    type Error = A::Error;
    type Variant = StrictVariantAccess<'a, A::Variant>;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> std::result::Result<(V::Value, Self::Variant), Self::Error> {
        let (value, variant) = self.inner.variant_seed(StrictSeed {
            inner: seed,
            duplicate_key: self.duplicate_key,
        })?;
        Ok((
            value,
            StrictVariantAccess {
                inner: variant,
                duplicate_key: self.duplicate_key,
            },
        ))
    }
}

struct StrictVariantAccess<'a, V> {
    inner: V,
    duplicate_key: &'a Cell<bool>,
}

impl<'de, 'a, V: VariantAccess<'de>> VariantAccess<'de> for StrictVariantAccess<'a, V> {
    type Error = V::Error;

    fn unit_variant(self) -> std::result::Result<(), Self::Error> {
        self.inner.unit_variant()
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> std::result::Result<T::Value, Self::Error> {
        self.inner.newtype_variant_seed(StrictSeed {
            inner: seed,
            duplicate_key: self.duplicate_key,
        })
    }

    fn tuple_variant<U: Visitor<'de>>(
        self,
        len: usize,
        visitor: U,
    ) -> std::result::Result<U::Value, Self::Error> {
        self.inner.tuple_variant(
            len,
            StrictVisitor {
                inner: visitor,
                duplicate_key: self.duplicate_key,
            },
        )
    }

    fn struct_variant<U: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: U,
    ) -> std::result::Result<U::Value, Self::Error> {
        self.inner.struct_variant(
            fields,
            StrictVisitor {
                inner: visitor,
                duplicate_key: self.duplicate_key,
            },
        )
    }
}

struct StrictMapAccess<'a, A> {
    inner: A,
    seen: HashSet<String>,
    duplicate_key: &'a Cell<bool>,
}

impl<'de, 'a, A: MapAccess<'de>> MapAccess<'de> for StrictMapAccess<'a, A> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> std::result::Result<Option<K::Value>, Self::Error> {
        self.inner.next_key_seed(KeyCaptureSeed {
            inner: seed,
            seen: &mut self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.next_value_seed(StrictSeed {
            inner: seed,
            duplicate_key: self.duplicate_key,
        })
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}

struct KeyCaptureSeed<'a, K> {
    inner: K,
    seen: &'a mut HashSet<String>,
    duplicate_key: &'a Cell<bool>,
}

impl<'de, 'a, K: DeserializeSeed<'de>> DeserializeSeed<'de> for KeyCaptureSeed<'a, K> {
    type Value = K::Value;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        self.inner.deserialize(KeyCaptureDeserializer {
            inner: deserializer,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }
}

struct KeyCaptureDeserializer<'a, D> {
    inner: D,
    seen: &'a mut HashSet<String>,
    duplicate_key: &'a Cell<bool>,
}

impl<'de, 'a, D: Deserializer<'de>> Deserializer<'de> for KeyCaptureDeserializer<'a, D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_any(KeyCaptureVisitor {
            inner: visitor,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_str<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_str(KeyCaptureVisitor {
            inner: visitor,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_string<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_string(KeyCaptureVisitor {
            inner: visitor,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_identifier<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_identifier(KeyCaptureVisitor {
            inner: visitor,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_bytes<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_bytes(KeyCaptureVisitor {
            inner: visitor,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_byte_buf(KeyCaptureVisitor {
            inner: visitor,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_ignored_any(KeyCaptureVisitor {
            inner: visitor,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_option<V: Visitor<'de>>(
        self,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_option(KeyCaptureVisitor {
            inner: visitor,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_newtype_struct(
            name,
            KeyCaptureVisitor {
                inner: visitor,
                seen: self.seen,
                duplicate_key: self.duplicate_key,
            },
        )
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> std::result::Result<V::Value, Self::Error> {
        self.inner.deserialize_enum(
            name,
            variants,
            KeyCaptureVisitor {
                inner: visitor,
                seen: self.seen,
                duplicate_key: self.duplicate_key,
            },
        )
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char unit unit_struct
        seq tuple tuple_struct map struct
    }
}

struct KeyCaptureVisitor<'a, V> {
    inner: V,
    seen: &'a mut HashSet<String>,
    duplicate_key: &'a Cell<bool>,
}

fn record_object_key<E: de::Error>(
    seen: &mut HashSet<String>,
    duplicate_key: &Cell<bool>,
    key: &str,
) -> std::result::Result<(), E> {
    if !seen.insert(key.to_owned()) {
        duplicate_key.set(true);
        return Err(E::custom("duplicate JSON member"));
    }
    Ok(())
}

impl<'de, 'a, V: Visitor<'de>> Visitor<'de> for KeyCaptureVisitor<'a, V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.inner.expecting(f)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
        record_object_key::<E>(self.seen, self.duplicate_key, v)?;
        self.inner.visit_str(v)
    }

    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> std::result::Result<Self::Value, E> {
        record_object_key::<E>(self.seen, self.duplicate_key, v)?;
        self.inner.visit_borrowed_str(v)
    }

    fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
        if self.seen.contains(&v) {
            self.duplicate_key.set(true);
            return Err(E::custom("duplicate JSON member"));
        }
        self.seen.insert(v.clone());
        self.inner.visit_string(v)
    }

    fn visit_bytes<E: de::Error>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
        if let Ok(key) = std::str::from_utf8(v) {
            record_object_key::<E>(self.seen, self.duplicate_key, key)?;
        }
        self.inner.visit_bytes(v)
    }

    fn visit_borrowed_bytes<E: de::Error>(
        self,
        v: &'de [u8],
    ) -> std::result::Result<Self::Value, E> {
        if let Ok(key) = std::str::from_utf8(v) {
            record_object_key::<E>(self.seen, self.duplicate_key, key)?;
        }
        self.inner.visit_borrowed_bytes(v)
    }

    fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> std::result::Result<Self::Value, E> {
        if let Ok(key) = std::str::from_utf8(&v) {
            record_object_key::<E>(self.seen, self.duplicate_key, key)?;
        }
        self.inner.visit_byte_buf(v)
    }

    fn visit_some<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        self.inner.visit_some(KeyCaptureDeserializer {
            inner: deserializer,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        self.inner.visit_newtype_struct(KeyCaptureDeserializer {
            inner: deserializer,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }

    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> std::result::Result<Self::Value, A::Error> {
        self.inner.visit_enum(KeyCaptureEnumAccess {
            inner: data,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }
}

struct KeyCaptureEnumAccess<'a, A> {
    inner: A,
    seen: &'a mut HashSet<String>,
    duplicate_key: &'a Cell<bool>,
}

impl<'de, 'a, A: EnumAccess<'de>> EnumAccess<'de> for KeyCaptureEnumAccess<'a, A> {
    type Error = A::Error;
    type Variant = A::Variant;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> std::result::Result<(V::Value, Self::Variant), Self::Error> {
        self.inner.variant_seed(KeyCaptureSeed {
            inner: seed,
            seen: self.seen,
            duplicate_key: self.duplicate_key,
        })
    }
}

fn parse_strict_json<T: DeserializeOwned>(body: &[u8]) -> std::result::Result<T, RouteFailure> {
    let mut de = serde_json::Deserializer::from_slice(body);
    let duplicate_key = Cell::new(false);
    let value = T::deserialize(StrictJsonDeserializer {
        inner: &mut de,
        duplicate_key: &duplicate_key,
    })
    .map_err(|err| {
        if duplicate_key.get() || !matches!(err.classify(), serde_json::error::Category::Data) {
            route_invalid("Malformed JSON body")
        } else {
            route_invalid("Invalid JSON request schema")
        }
    })?;
    de.end().map_err(|_| route_invalid("Malformed JSON body"))?;
    Ok(value)
}

fn is_binary_query_content_type(content_type: Option<&str>) -> bool {
    content_type.is_some_and(|raw| {
        let media_type = raw.split(';').next().unwrap_or(raw).trim();
        media_type.eq_ignore_ascii_case(NATIVE_BINARY_QUERY_CONTENT_TYPE)
    })
}

fn extract_query_meta_slice<'a>(content_type: Option<&str>, body: &'a [u8]) -> &'a [u8] {
    if !is_binary_query_content_type(content_type) {
        return body;
    }
    if body.len() < BINARY_QUERY_HEADER_BYTES || &body[..5] != BINARY_QUERY_MAGIC {
        return &[];
    }
    let meta_json_len = u32::from_le_bytes([body[5], body[6], body[7], body[8]]) as usize;
    match BINARY_QUERY_HEADER_BYTES.checked_add(meta_json_len) {
        Some(meta_end) if meta_end <= body.len() => &body[BINARY_QUERY_HEADER_BYTES..meta_end],
        _ => &[],
    }
}

#[derive(Deserialize)]
struct NativeQueryAdmissionPeek {
    #[serde(default)]
    mode: Option<super::QueryModePeek>,
    #[serde(default)]
    filter: Option<serde::de::IgnoredAny>,
    #[serde(
        default,
        rename = "facets",
        deserialize_with = "super::deserialize_seq_non_empty"
    )]
    facets_non_empty: bool,
    #[serde(default)]
    text_query: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    include_metadata: bool,
    #[serde(default)]
    include_vector: bool,
    // Retained strictly to preserve Serde duplicate-key rejection on `vector`/`query_vector`
    // before full request deserialization runs.
    #[serde(default, rename = "query_vector")]
    _query_vector: Option<serde::de::IgnoredAny>,
    #[serde(default, rename = "vector")]
    _vector: Option<serde::de::IgnoredAny>,
}

fn deserialize_query_batch_units<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<usize, D::Error> {
    struct QueryBatchUnitsVisitor;

    impl<'de> Visitor<'de> for QueryBatchUnitsVisitor {
        type Value = usize;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of query objects")
        }

        fn visit_seq<A: SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut total_units = 0usize;
            while let Some(query) = seq.next_element::<NativeQueryAdmissionPeek>()? {
                let units = usize::try_from(classify_query_peek(&query).units()).unwrap_or(1);
                total_units = total_units.saturating_add(units);
            }
            Ok(total_units)
        }
    }

    deserializer.deserialize_seq(QueryBatchUnitsVisitor)
}

#[derive(Deserialize)]
struct NativeQueryBatchWorkloadPeek {
    #[serde(default, deserialize_with = "deserialize_query_batch_units")]
    queries: usize,
}

#[derive(Deserialize)]
struct NativeUpsertDocumentsPeek {
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    documents: usize,
}

#[derive(Deserialize)]
struct NativeDeleteDocumentsPeek {
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    keys: usize,
}

#[derive(Deserialize)]
struct NativeUpsertMemoriesPeek {
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    memories: usize,
}

#[derive(Deserialize)]
struct NativeIdsPeek {
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    ids: usize,
}

fn classify_query_peek(peek: &NativeQueryAdmissionPeek) -> AdmissionWorkloadClass {
    let effective_lexical_or_hybrid =
        matches!(peek.mode, Some(super::QueryModePeek::LexicalOrHybrid))
            || (peek.mode.is_none() && peek.text_query.is_some());
    if peek.filter.is_some() || peek.facets_non_empty || effective_lexical_or_hybrid {
        AdmissionWorkloadClass::FilteredOrHybridQuery
    } else {
        AdmissionWorkloadClass::VectorQuery
    }
}

fn classify_and_estimate_query_meta(meta_json: &[u8]) -> (AdmissionWorkloadClass, u64, bool) {
    if let Ok(peek) = serde_json::from_slice::<NativeQueryAdmissionPeek>(meta_json) {
        let workload = classify_query_peek(&peek);
        let base = workload.units();
        let top_k_extra = peek.top_k.unwrap_or(10).saturating_sub(10).div_ceil(25) as u64;
        let include_extra = peek.include_metadata || peek.include_vector;
        (
            workload,
            (base + top_k_extra + u64::from(include_extra)).clamp(1, 16),
            include_extra,
        )
    } else {
        let workload = AdmissionWorkloadClass::VectorQuery;
        (workload, workload.units(), false)
    }
}

fn classify_and_estimate_native_request(
    route: &NativeRoute,
    content_type: Option<&str>,
    body: &[u8],
) -> (AdmissionWorkloadClass, u64, Option<bool>) {
    match route {
        NativeRoute::QueryNamespace(_) => {
            let (workload, estimated, include_extra) =
                classify_and_estimate_query_meta(extract_query_meta_slice(content_type, body));
            (workload, estimated, Some(include_extra))
        }
        _ => {
            let workload = classify_native_workload(route, content_type, body);
            let estimated_units = estimate_native_work_units(route, content_type, body, workload);
            (workload, estimated_units, None)
        }
    }
}

fn classify_native_workload(
    route: &NativeRoute,
    content_type: Option<&str>,
    body: &[u8],
) -> AdmissionWorkloadClass {
    match route {
        NativeRoute::ListNamespaces { .. }
        | NativeRoute::GetNamespace(_)
        | NativeRoute::HintCacheWarm(_)
        | NativeRoute::FetchDocuments(_)
        | NativeRoute::FetchMemories(_) => AdmissionWorkloadClass::PointRead,
        NativeRoute::QueryNamespace(_) => {
            classify_and_estimate_query_meta(extract_query_meta_slice(content_type, body)).0
        }
        // `memories:recall` always constructs and executes filtered episodic (+ optional pinned) queries.
        NativeRoute::RecallMemories(_) => AdmissionWorkloadClass::FilteredOrHybridQuery,
        NativeRoute::QueryBatchNamespace(_) => {
            let total_units = serde_json::from_slice::<NativeQueryBatchWorkloadPeek>(body)
                .map_or(1usize, |peek| peek.queries.max(1));
            AdmissionWorkloadClass::BatchQuery(total_units)
        }
        NativeRoute::UpsertDocuments(_) => {
            let batch_len = serde_json::from_slice::<NativeUpsertDocumentsPeek>(body)
                .map_or(1, |peek| peek.documents);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        NativeRoute::DeleteDocuments(_) => {
            let batch_len = serde_json::from_slice::<NativeDeleteDocumentsPeek>(body)
                .map_or(1, |peek| peek.keys);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        NativeRoute::UpsertMemories(_) => {
            let batch_len = serde_json::from_slice::<NativeUpsertMemoriesPeek>(body)
                .map_or(1, |peek| peek.memories);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        NativeRoute::SupersedeMemory(_) => AdmissionWorkloadClass::Mutation { batch_len: 1 },
        NativeRoute::DeleteMemories(_) => {
            let batch_len =
                serde_json::from_slice::<NativeIdsPeek>(body).map_or(1, |peek| peek.ids);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        NativeRoute::CreateNamespace(_)
        | NativeRoute::DeleteNamespace(_)
        | NativeRoute::PublishFreshness(_) => AdmissionWorkloadClass::Admin,
    }
}

#[derive(Deserialize)]
struct NativeQueryHitsLenPeek {
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    hits: usize,
}

#[derive(Deserialize)]
struct NativeFetchDocsLenPeek {
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    documents: usize,
}

#[derive(Deserialize)]
struct NativeFetchMemoriesLenPeek {
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    memories: usize,
}

#[derive(Deserialize)]
struct NativeRecallMemoriesLenPeek {
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    stable_prefix_memories: usize,
    #[serde(default, deserialize_with = "super::deserialize_seq_len")]
    dynamic_suffix_memories: usize,
}

struct QueryBatchHitsVisitor;

impl<'de> Visitor<'de> for QueryBatchHitsVisitor {
    type Value = usize;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a sequence of query results")
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut total_hits = 0usize;
        while let Some(item) = seq.next_element::<NativeQueryHitsLenPeek>()? {
            total_hits = total_hits.saturating_add(item.hits);
        }
        Ok(total_hits)
    }
}

fn deserialize_native_batch_hits_len<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<usize, D::Error> {
    deserializer.deserialize_seq(QueryBatchHitsVisitor)
}

#[derive(Deserialize)]
struct NativeQueryBatchResultsLenPeek {
    #[serde(default, deserialize_with = "deserialize_native_batch_hits_len")]
    results: usize,
}

fn estimate_native_work_units(
    route: &NativeRoute,
    content_type: Option<&str>,
    body: &[u8],
    workload: AdmissionWorkloadClass,
) -> u64 {
    match route {
        NativeRoute::QueryNamespace(_) => {
            classify_and_estimate_query_meta(extract_query_meta_slice(content_type, body)).1
        }
        NativeRoute::FetchDocuments(_) => {
            let batch_len = serde_json::from_slice::<NativeDeleteDocumentsPeek>(body)
                .map_or(1, |peek| peek.keys);
            u64::try_from(batch_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16)
        }
        NativeRoute::FetchMemories(_) => {
            let batch_len =
                serde_json::from_slice::<NativeIdsPeek>(body).map_or(1, |peek| peek.ids);
            u64::try_from(batch_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16)
        }
        _ => workload.units(),
    }
}

#[allow(clippy::too_many_arguments)]
fn actual_native_work_units(
    work_kind: NativeWorkKind,
    status: u16,
    response_body: &[u8],
    estimated_units: u64,
    workload: AdmissionWorkloadClass,
    content_type: Option<&str>,
    request_body: &[u8],
    query_include_extra: Option<bool>,
) -> u64 {
    if (400..500).contains(&status) {
        return 1;
    }
    if status >= 500 {
        return estimated_units.max(1);
    }
    match work_kind {
        NativeWorkKind::Query => {
            let hits_len = serde_json::from_slice::<NativeQueryHitsLenPeek>(response_body)
                .map_or(0, |peek| peek.hits);
            if hits_len == 0 {
                return 1;
            }
            let base = if workload == AdmissionWorkloadClass::FilteredOrHybridQuery {
                2u64
            } else {
                1u64
            };
            let hit_cost = hits_len.saturating_sub(10).div_ceil(25) as u64;
            let include_extra = query_include_extra.unwrap_or_else(|| {
                let meta = extract_query_meta_slice(content_type, request_body);
                serde_json::from_slice::<NativeQueryAdmissionPeek>(meta)
                    .ok()
                    .is_some_and(|peek| peek.include_metadata || peek.include_vector)
            });
            (base + hit_cost + u64::from(include_extra)).clamp(1, 16)
        }
        NativeWorkKind::RecallMemories => {
            let hits_len = serde_json::from_slice::<NativeRecallMemoriesLenPeek>(response_body)
                .map_or(0, |peek| {
                    peek.stable_prefix_memories
                        .saturating_add(peek.dynamic_suffix_memories)
                });
            if hits_len == 0 {
                1
            } else {
                (2 + hits_len.saturating_sub(10).div_ceil(25) as u64).clamp(1, 16)
            }
        }
        NativeWorkKind::QueryBatch => {
            let hits_len = serde_json::from_slice::<NativeQueryBatchResultsLenPeek>(response_body)
                .map_or(0, |peek| peek.results);
            if hits_len == 0 {
                1
            } else {
                estimated_units.max(1)
            }
        }
        NativeWorkKind::FetchDocuments => {
            let docs_len = serde_json::from_slice::<NativeFetchDocsLenPeek>(response_body)
                .map_or(0, |peek| peek.documents);
            u64::try_from(docs_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16)
        }
        NativeWorkKind::FetchMemories => {
            let mem_len = serde_json::from_slice::<NativeFetchMemoriesLenPeek>(response_body)
                .map_or(0, |peek| peek.memories);
            u64::try_from(mem_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16)
        }
        NativeWorkKind::Mutation => estimated_units.max(1),
        NativeWorkKind::Admin => 1,
    }
}

/// Encodes a binary vector query payload (`S3QB\x01`) from JSON metadata and an `f32` vector.
pub fn encode_binary_query_body(
    meta_json: &[u8],
    vector: &[f32],
) -> std::result::Result<Vec<u8>, &'static str> {
    if vector.len() > s3v_format::MAX_DIMENSION {
        return Err("query vector exceeds maximum dimension");
    }
    if vector.iter().any(|value| !value.is_finite()) {
        return Err("query vector values must be finite");
    }
    let meta_json_len =
        u32::try_from(meta_json.len()).map_err(|_| "metadata JSON exceeds u32 length")?;
    let vec_len = u32::try_from(vector.len()).map_err(|_| "query vector exceeds u32 length")?;
    let vec_bytes = vector
        .len()
        .checked_mul(4)
        .ok_or("binary query payload length overflow")?;
    let total_len = BINARY_QUERY_HEADER_BYTES
        .checked_add(meta_json.len())
        .and_then(|len| len.checked_add(vec_bytes))
        .ok_or("binary query payload length overflow")?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(BINARY_QUERY_MAGIC);
    out.extend_from_slice(&meta_json_len.to_le_bytes());
    out.extend_from_slice(&vec_len.to_le_bytes());
    out.extend_from_slice(meta_json);
    for value in vector {
        out.extend_from_slice(&value.to_le_bytes());
    }
    Ok(out)
}

fn parse_binary_query_body(body: &[u8]) -> std::result::Result<QueryBody, RouteFailure> {
    if body.len() < BINARY_QUERY_HEADER_BYTES || &body[..5] != BINARY_QUERY_MAGIC {
        return Err(route_invalid("Invalid binary query header"));
    }
    let meta_json_len = u32::from_le_bytes([body[5], body[6], body[7], body[8]]) as usize;
    let vec_len = u32::from_le_bytes([body[9], body[10], body[11], body[12]]) as usize;
    if vec_len > s3v_format::MAX_DIMENSION {
        return Err(route_invalid(
            "Binary query vector exceeds maximum dimension",
        ));
    }
    let vec_bytes = vec_len
        .checked_mul(4)
        .ok_or_else(|| route_invalid("Invalid binary query length"))?;
    let meta_end = BINARY_QUERY_HEADER_BYTES
        .checked_add(meta_json_len)
        .ok_or_else(|| route_invalid("Invalid binary query length"))?;
    let expected_len = meta_end
        .checked_add(vec_bytes)
        .ok_or_else(|| route_invalid("Invalid binary query length"))?;
    if expected_len != body.len() {
        return Err(route_invalid("Binary query payload length mismatch"));
    }
    let mut parsed: QueryBody = parse_strict_json(&body[BINARY_QUERY_HEADER_BYTES..meta_end])?;
    if parsed.vector.is_some() && vec_len > 0 {
        return Err(route_invalid(
            "Query vector must not be supplied in both JSON metadata and binary payload",
        ));
    }
    if vec_len > 0 {
        parsed.vector = Some(
            s3v_format::decode_columnar_vector_slice(
                &body[meta_end..],
                vec_len,
                s3v_format::VectorStoragePrecision::F32,
            )
            .map_err(|_| route_invalid("Query vector values must be finite"))?,
        );
    }
    Ok(parsed)
}

fn namespace_ref(namespace: String) -> NamespaceRef {
    NamespaceRef {
        namespace,
        index: DEFAULT_INDEX_NAME.to_owned(),
    }
}

fn is_valid_shard_hint(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

fn resolve_shard_hint<'a>(
    headers: &'a axum::http::HeaderMap,
    principal: &Principal,
    route: &NativeRoute,
) -> Option<Cow<'a, str>> {
    headers
        .get("x-s3search-shard-hint")
        .and_then(|value| value.to_str().ok())
        .filter(|value| is_valid_shard_hint(value))
        .map(Cow::Borrowed)
        .or_else(|| shard_hint_for_route(principal, route).map(Cow::Owned))
}

fn shard_hint_for_route(principal: &Principal, route: &NativeRoute) -> Option<String> {
    route
        .namespace()
        .map(|namespace| format!("{}:{namespace}", principal.tenant()))
}

fn namespace_descriptor(record: &IndexRecord) -> WireNamespaceDescriptor<'_> {
    WireNamespaceDescriptor {
        namespace: &record.bucket,
        dimension: record.schema.dimension,
        metric: record.schema.metric,
        non_filterable_metadata_keys: &record.non_filterable_metadata_keys,
        lexical_search_enabled: lexical_search_enabled(),
        shard_count: record.shard_count(),
        shard_routing: record.shard_routing,
    }
}

const CAPACITY_429_LOG_BURST: u64 = 5;
const CAPACITY_429_LOG_SAMPLE_EVERY: u64 = 256;
static CAPACITY_429_LOG_COUNT: AtomicU64 = AtomicU64::new(0);

/// Allowlist mapper for operational 500 diagnostics. Never forwards dynamic error
/// text (which may include document keys, JSON snippets, or secrets) to logs.
fn classify_internal_error_reason(error: &Error) -> Option<&'static str> {
    match error {
        Error::Json(_) => Some("json_decode_error"),
        Error::Corrupt(msg) => Some(match msg.as_str() {
            "record page length disagrees with manifest" => "record_page_length_mismatch",
            "canonical byte limit" => "canonical_byte_limit",
            "packed vector page scope" => "packed_page_scope",
            "invalid packed vector page format" => "packed_page_format_invalid",
            "packed vector page exceeds 1 MiB" => "packed_page_oversized",
            "empty packed vector page" => "packed_page_empty",
            "packed vector size overflow" => "packed_vector_size_overflow",
            "truncated packed vector" => "packed_vector_truncated",
            "truncated packed header length" => "packed_header_length_truncated",
            "truncated packed header" => "packed_header_truncated",
            "packed record count overflow" => "packed_record_count_overflow",
            "packed record header size overflow" => "packed_record_header_overflow",
            "invalid canonical record" => "invalid_canonical_record",
            "record page range disagrees with contents" => "record_page_range_mismatch",
            "canonical keys or sequences are not unique/ordered" => "canonical_order_invalid",
            "committed object is missing" => "missing_committed_object",
            "unreferenced centroid object" => "unreferenced_centroid_object",
            "duplicate compact candidate key" => "duplicate_compact_candidate_key",
            "invalid query record" => "invalid_query_record",
            "WAL digest or length mismatch" => "wal_digest_mismatch",
            "candidate bundle missing selected centroid" => "candidate_bundle_missing_centroid",
            "checkpoint duplicate centroid record identity" => {
                "checkpoint_duplicate_centroid_identity"
            }
            "checkpoint centroid byte limit" => "checkpoint_centroid_byte_limit",
            "corrupt cached rerank metadata" => "corrupt_cached_rerank_metadata",
            "query member missing" => "query_member_missing",
            "deferred shard context missing" => "deferred_shard_context_missing",
            // compact_search.rs
            "duplicate compact candidate sequence" => "duplicate_compact_candidate_sequence",
            "compact candidate disagrees with canonical record" => {
                "compact_candidate_canonical_mismatch"
            }
            "duplicate or unsorted key in compact rerank page" => "compact_rerank_page_unsorted",
            "compact candidate ordinal disagrees with verified rerank row" => {
                "compact_candidate_ordinal_mismatch"
            }
            "compact candidate cluster index exceeds u16 range" => "compact_cluster_index_overflow",
            "compact candidate cluster index collides with sentinel" => {
                "compact_cluster_index_sentinel"
            }
            "compact candidate page count exceeds ordinal range" => "compact_page_count_overflow",
            "posting filter cluster index out of bounds" => "posting_filter_cluster_oob",
            "posting filter page count disagrees with cluster pages" => {
                "posting_filter_page_count_mismatch"
            }
            "posting filter page range out of bounds" => "posting_filter_page_range_oob",
            "posting filter page offset disagrees with cluster posting_row_offsets" => {
                "posting_filter_page_offset_mismatch"
            }
            "posting filter row count disagrees with cluster rerank metadata" => {
                "posting_filter_rerank_row_mismatch"
            }
            "posting filter row count disagrees with cluster filter hints" => {
                "posting_filter_hint_row_mismatch"
            }
            "posting filter index row count disagrees with posting page" => {
                "posting_filter_posting_row_mismatch"
            }
            // winner_materialization.rs
            "duplicate winner key" => "winner_duplicate_key",
            "ready winner identity mismatch" => "winner_ready_identity_mismatch",
            "ready winner failed validation" => "winner_ready_validation_failed",
            "cached winner identity mismatch" => "winner_cached_identity_mismatch",
            "cached winner materialized identity mismatch" => "winner_cached_materialized_mismatch",
            "cached winner failed validation" => "winner_cached_validation_failed",
            "columnar winner sequence mismatch" => "winner_columnar_sequence_mismatch",
            "columnar winner scope or dimension mismatch" => "winner_columnar_scope_mismatch",
            "columnar winner row_in_page out of page bounds" => "winner_columnar_row_oob",
            "duplicate winner record during materialization" => "winner_duplicate_materialized",
            "winner metadata response length mismatch" => "winner_metadata_length_mismatch",
            "columnar winner record failed validation" => "winner_columnar_validation_failed",
            // read_cache.rs & packed_search.rs
            "corrupt cached rerank text" => "corrupt_cached_rerank_text",
            "duplicate canonical sequence across pages" => "duplicate_canonical_sequence_pages",
            // protected_view.rs
            "checkpoint lacks hierarchical IVF directory for posting filters" => {
                "posting_filter_missing_hier_dir"
            }
            "hierarchical L0 partition out of bounds for posting filters" => {
                "posting_filter_l0_oob"
            }
            "hierarchical L1 posting filter metadata bounds invalid" => {
                "posting_filter_l1_bounds_invalid"
            }
            "hierarchical L1 posting filter row count overflow" => "posting_filter_l1_row_overflow",
            "hierarchical L1 posting filter row count mismatch" => "posting_filter_l1_row_mismatch",
            "hierarchical L1 posting filter layout digest mismatch" => {
                "posting_filter_l1_layout_digest"
            }
            "hierarchical L1 posting filter plaintext length mismatch" => {
                "posting_filter_l1_plaintext_len"
            }
            "decoded posting filter index disagrees with directory metadata" => {
                "posting_filter_dir_meta_mismatch"
            }
            "decoded posting filter cluster layout disagrees with directory" => {
                "posting_filter_dir_layout_mismatch"
            }
            // s3v-objstore/src/storage/ops.rs & cipher.rs
            "object length or checksum mismatch" => "object_length_or_checksum_mismatch",
            "object reference length mismatch" => "object_reference_length_mismatch",
            "object exceeds format size limit" => "object_exceeds_format_size",
            "object stream exceeds format size limit" => "object_stream_exceeds_format_size",
            "envelope range descriptor mismatch" => "envelope_range_descriptor_mismatch",
            "envelope range descriptor encoded_bytes mismatch" => {
                "envelope_range_encoded_bytes_mismatch"
            }
            "invalid envelope range descriptor" => "invalid_envelope_range_descriptor",
            "decrypted range count mismatch" => "decrypted_range_count_mismatch",
            "range descriptor supplied for unencrypted blob store" => {
                "range_descriptor_unencrypted_store"
            }
            "range descriptor supplied for non-encrypted object" => {
                "range_descriptor_non_encrypted_object"
            }
            "range descriptor requires a protected checkpoint object key" => {
                "range_descriptor_unprotected_key"
            }
            "range descriptor supplied for unsupported cipher" => {
                "range_descriptor_unsupported_cipher"
            }
            other if other.starts_with("corrupt posting filter index:") => {
                "corrupt_posting_filter_index"
            }
            other if other.starts_with("checkpoint ") => "checkpoint_format_corrupt",
            other if other.starts_with("envelope range descriptor ") => {
                "envelope_range_descriptor_corrupt"
            }
            other if other.starts_with("compacted checkpoint identity mismatch:") => {
                "compacted_checkpoint_identity_mismatch"
            }
            other if other.starts_with("invalid WAL") || other.starts_with("WAL ") => {
                "wal_format_corrupt"
            }
            other if other.starts_with("invalid ") => "format_invalid_corrupt",
            other if other.starts_with("truncated ") => "format_truncated_corrupt",
            _ => "corrupt_unspecified",
        }),
        _ => None,
    }
}

fn native_error_response(
    error: Error,
    request_id: String,
    mutation_conflict: bool,
) -> WireResponse {
    let diagnostic_reason = classify_internal_error_reason(&error);
    let (status, code, message) = match error {
        Error::Unsupported(message) => (501, "NotImplementedException", message),
        Error::Invalid(_) => (400, "ValidationException", "Invalid native request"),
        Error::QuotaExceeded(_) => (
            400,
            "ServiceQuotaExceededException",
            "Durable quota exceeded",
        ),
        Error::NotFound => (404, "NotFoundException", "Resource not found"),
        Error::AlreadyExists | Error::RecoveryProtected => {
            (409, "ConflictException", "Resource or writer conflict")
        }
        Error::IdempotencyConflict => (
            409,
            "IdempotencyConflictException",
            "Idempotency key conflicts with an earlier request",
        ),
        Error::GenerationConflict => {
            if mutation_conflict {
                (
                    409,
                    "IdempotencyConflictException",
                    "Idempotency key conflicts with an earlier request",
                )
            } else {
                (409, "ConflictException", "Resource or writer conflict")
            }
        }
        Error::Unauthorized => (403, "AccessDeniedException", "Access denied"),
        Error::PolicyDenied => (
            403,
            "AccessDeniedException",
            "Tenant policy denies this mutation",
        ),
        Error::UnknownOutcome => (
            408,
            "RequestTimeoutException",
            "Request outcome unknown; reconcile current state before retrying",
        ),
        Error::Capacity(_) => (
            429,
            "TooManyRequestsException",
            "Service capacity exceeded; retry shortly",
        ),
        Error::Fenced | Error::LeaseExpired => (
            503,
            "ServiceUnavailableException",
            "Writer lease fenced or expired",
        ),
        Error::ObjectStorage { .. } => (
            503,
            "ServiceUnavailableException",
            "Backing object storage temporarily unavailable",
        ),
        Error::Dependency(_) => (
            503,
            "ServiceUnavailableException",
            "Upstream dependency temporarily unavailable",
        ),
        #[cfg(feature = "lexical-search")]
        Error::TextIndex { .. } => (
            503,
            "ServiceUnavailableException",
            "Lexical index temporarily unavailable",
        ),
        Error::Corrupt(_) | Error::Json(_) => (
            500,
            "InternalServerException",
            "Committed state could not be verified",
        ),
    };
    if status >= 500
        || (status == 429
            && crate::diag::sample_burst_log(
                &CAPACITY_429_LOG_COUNT,
                CAPACITY_429_LOG_BURST,
                CAPACITY_429_LOG_SAMPLE_EVERY,
            )
            .is_some())
    {
        let mut fields = serde_json::json!({
            "status": status,
            "code": code,
            "request_id": request_id,
        });
        if let Some(reason) = diagnostic_reason {
            fields["reason"] = serde_json::Value::String(reason.to_owned());
        }
        crate::observability::emit_operational_log(
            if status >= 500 { "error" } else { "warn" },
            "native_http_error",
            message,
            fields,
        );
    }
    native_wire_error(status, code, message, request_id)
}

fn route_error_response(failure: RouteFailure, request_id: String) -> WireResponse {
    native_wire_error(
        failure.status,
        failure.code,
        failure.message.as_ref(),
        request_id,
    )
}

#[derive(Serialize)]
struct WireErrorBody<'a> {
    message: &'a str,
}

fn serialize_json_with_capacity<T: Serialize + ?Sized>(
    body: &T,
    capacity_hint: usize,
) -> std::result::Result<Vec<u8>, serde_json::Error> {
    let mut buf = Vec::with_capacity(capacity_hint);
    serde_json::to_writer(&mut buf, body)?;
    Ok(buf)
}

fn native_wire_error(
    status: u16,
    code: &'static str,
    message: &str,
    request_id: String,
) -> WireResponse {
    let capacity_hint = message.len().saturating_add(32).min(MAX_BATCH_BYTES);
    let body = Bytes::from(
        serialize_json_with_capacity(&WireErrorBody { message }, capacity_hint)
            .expect("error message serializes"),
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

fn estimate_json_value_bytes(value: &Value, depth: usize) -> usize {
    if depth == 0 {
        return 32;
    }
    match value {
        Value::Null => 4,
        Value::Bool(true) => 4,
        Value::Bool(false) => 5,
        Value::Number(_) => 12,
        Value::String(s) => s.len().saturating_add(4),
        Value::Array(items) => items.iter().fold(2usize, |acc, item| {
            acc.saturating_add(estimate_json_value_bytes(item, depth - 1))
                .saturating_add(1)
        }),
        Value::Object(map) => map.iter().fold(2usize, |acc, (key, val)| {
            acc.saturating_add(key.len())
                .saturating_add(4)
                .saturating_add(estimate_json_value_bytes(val, depth - 1))
        }),
    }
}

fn estimate_metadata_bytes(metadata: &BTreeMap<String, Value>) -> usize {
    metadata.iter().fold(2usize, |acc, (key, val)| {
        acc.saturating_add(key.len())
            .saturating_add(4)
            .saturating_add(estimate_json_value_bytes(val, 8))
    })
}

fn estimate_string_bytes(value: &str) -> usize {
    value
        .len()
        .saturating_add(value.len() / 16)
        .saturating_add(4)
}

fn estimate_vector_bytes(vector: &[f32]) -> usize {
    vector.len().saturating_mul(13).saturating_add(2)
}

fn estimate_fetched_document_bytes(doc: &WireFetchedDocument) -> usize {
    let mut bytes = 16usize.saturating_add(doc.key.len());
    if let Some(vector) = &doc.vector {
        bytes = bytes
            .saturating_add(12)
            .saturating_add(estimate_vector_bytes(vector));
    }
    if let Some(metadata) = &doc.metadata {
        bytes = bytes
            .saturating_add(14)
            .saturating_add(estimate_metadata_bytes(metadata));
    }
    if let Some(text) = &doc.text {
        bytes = bytes
            .saturating_add(10)
            .saturating_add(estimate_string_bytes(text));
    }
    bytes
}

fn estimate_fetch_documents_body_bytes(body: &WireFetchDocumentsBody) -> usize {
    body.documents
        .iter()
        .fold(20usize, |acc, doc| {
            acc.saturating_add(estimate_fetched_document_bytes(doc))
        })
        .min(MAX_BATCH_BYTES)
}

fn estimate_query_hit_bytes(hit: &WireQueryHit) -> usize {
    let mut bytes = 48usize.saturating_add(hit.key.len());
    if hit.distance.is_some() {
        bytes = bytes.saturating_add(32);
    }
    if hit.lexical_rank.is_some() {
        bytes = bytes.saturating_add(20);
    }
    if hit.vector_rank.is_some() {
        bytes = bytes.saturating_add(20);
    }
    if hit.vector_score.is_some() {
        bytes = bytes.saturating_add(34);
    }
    if hit.lexical_score.is_some() {
        bytes = bytes.saturating_add(34);
    }
    if let Some(vector) = &hit.vector {
        bytes = bytes
            .saturating_add(12)
            .saturating_add(estimate_vector_bytes(vector));
    }
    if let Some(metadata) = &hit.metadata {
        bytes = bytes
            .saturating_add(14)
            .saturating_add(estimate_metadata_bytes(metadata));
    }
    if let Some(text) = &hit.text {
        bytes = bytes
            .saturating_add(10)
            .saturating_add(estimate_string_bytes(text));
    }
    bytes
}

fn estimate_query_body_unclamped(body: &WireQueryBody) -> usize {
    let mut bytes = body.hits.iter().fold(112usize, |acc, hit| {
        acc.saturating_add(estimate_query_hit_bytes(hit))
    });
    if !body.facets.is_empty() {
        bytes = body
            .facets
            .iter()
            .fold(bytes.saturating_add(14), |acc, (field, buckets)| {
                let buckets_bytes = buckets.iter().fold(2usize, |bacc, bucket| {
                    bacc.saturating_add(24)
                        .saturating_add(estimate_json_value_bytes(&bucket.value, 4))
                });
                acc.saturating_add(field.len())
                    .saturating_add(6)
                    .saturating_add(buckets_bytes)
            });
    }
    if let Some(explain) = &body.explain {
        bytes = bytes
            .saturating_add(1024)
            .saturating_add(explain.plan.shard_decisions.len().saturating_mul(96));
    }
    bytes
}

fn estimate_query_body_bytes(body: &WireQueryBody) -> usize {
    estimate_query_body_unclamped(body).min(MAX_BATCH_BYTES)
}

fn estimate_query_batch_body_bytes(body: &WireQueryBatchBody) -> usize {
    body.results
        .iter()
        .fold(64usize, |acc, result| {
            acc.saturating_add(estimate_query_body_unclamped(result))
        })
        .min(MAX_BATCH_BYTES)
}

fn estimate_namespace_descriptor_bytes(desc: &WireNamespaceDescriptor<'_>) -> usize {
    desc.non_filterable_metadata_keys
        .iter()
        .fold(192usize.saturating_add(desc.namespace.len()), |acc, key| {
            acc.saturating_add(key.len()).saturating_add(4)
        })
        .min(MAX_BATCH_BYTES)
}

fn estimate_list_namespaces_body_bytes(body: &WireListNamespacesBody<'_>) -> usize {
    let token_bytes = body
        .next_token
        .as_ref()
        .map_or(4, |token| token.len().saturating_add(4));
    body.namespaces
        .iter()
        .fold(32usize.saturating_add(token_bytes), |acc, ns| {
            acc.saturating_add(estimate_namespace_descriptor_bytes(ns))
        })
        .min(MAX_BATCH_BYTES)
}

fn estimate_memory_record_bytes(record: &WireMemoryRecord) -> usize {
    let mut bytes = 176usize
        .saturating_add(record.id.len())
        .saturating_add(record.agent_id.len())
        .saturating_add(estimate_string_bytes(&record.text));
    if let Some(user_id) = &record.user_id {
        bytes = bytes.saturating_add(16).saturating_add(user_id.len());
    }
    if let Some(session_id) = &record.session_id {
        bytes = bytes.saturating_add(16).saturating_add(session_id.len());
    }
    if record.expires_at_ms.is_some() {
        bytes = bytes.saturating_add(28);
    }
    if let Some(superseded_by) = &record.superseded_by {
        bytes = bytes.saturating_add(20).saturating_add(superseded_by.len());
    }
    if record.invalidated_at_ms.is_some() {
        bytes = bytes.saturating_add(32);
    }
    if !record.metadata.is_empty() {
        bytes = bytes
            .saturating_add(14)
            .saturating_add(estimate_metadata_bytes(&record.metadata));
    }
    if let Some(vector) = &record.vector {
        bytes = bytes
            .saturating_add(12)
            .saturating_add(estimate_vector_bytes(vector));
    }
    bytes
}

fn estimate_recall_memories_body_bytes(body: &WireRecallMemoriesResponse) -> usize {
    let base = 224usize
        .saturating_add(body.prefix_digest.len())
        .saturating_add(body.routing_affinity_key.len());
    let stable = body.stable_prefix_memories.iter().fold(base, |acc, hit| {
        acc.saturating_add(84)
            .saturating_add(estimate_memory_record_bytes(&hit.record))
    });
    body.dynamic_suffix_memories
        .iter()
        .fold(stable, |acc, hit| {
            acc.saturating_add(84)
                .saturating_add(estimate_memory_record_bytes(&hit.record))
        })
        .min(MAX_BATCH_BYTES)
}

fn estimate_fetch_memories_body_bytes(body: &WireFetchMemoriesResponse) -> usize {
    body.memories
        .iter()
        .fold(20usize, |acc, record| {
            acc.saturating_add(estimate_memory_record_bytes(record))
        })
        .min(MAX_BATCH_BYTES)
}

fn ok_response<T: Serialize>(
    status: u16,
    body: &T,
    capacity_hint: usize,
    request_id: String,
) -> WireResponse {
    match serialize_json_with_capacity(body, capacity_hint) {
        Ok(bytes) if bytes.len() <= MAX_BATCH_BYTES => WireResponse {
            status,
            body: Bytes::from(bytes),
            error_code: None,
            request_id,
            resource_id: None,
            retry_after_ms: None,
        },
        _ => native_wire_error(
            400,
            "ValidationException",
            "Response exceeds 1 MiB; request fewer vectors or fields",
            request_id,
        ),
    }
}

const RESPONSE_ENCODE_SENTINEL: u64 = u64::MAX;
const RESPONSE_ENCODE_SLOT_WIDTH: usize = 20; // Decimal digits in u64::MAX.
const RESPONSE_ENCODE_SUFFIX: &[u8] = br#","response_encode":18446744073709551615}}}}"#;
const RESPONSE_ENCODE_TRAILING_BRACES: usize = 4;

struct BoundedVecWriter {
    buf: Vec<u8>,
    max_len: usize,
    overflowed: bool,
}

impl BoundedVecWriter {
    fn new(capacity_hint: usize, max_len: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity_hint.min(max_len)),
            max_len,
            overflowed: false,
        }
    }
}

impl std::io::Write for BoundedVecWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let remaining = self.max_len.saturating_sub(self.buf.len());
        if data.len() > remaining {
            self.overflowed = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "serialized response exceeds maximum allowed size",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn patch_explain_response_encode_slot(buf: &mut [u8], encode_us: u64) -> bool {
    if !buf.ends_with(RESPONSE_ENCODE_SUFFIX) {
        return false;
    }
    let slot_end = buf.len() - RESPONSE_ENCODE_TRAILING_BRACES;
    let slot_start = slot_end - RESPONSE_ENCODE_SLOT_WIDTH;
    // Right-align digits with leading ASCII spaces so byte length stays constant
    // and RFC 8259 whitespace-after-colon validity is preserved.
    let mut tmp = [b' '; RESPONSE_ENCODE_SLOT_WIDTH];
    let mut value = encode_us;
    let mut pos = RESPONSE_ENCODE_SLOT_WIDTH;
    if value == 0 {
        pos -= 1;
        tmp[pos] = b'0';
    } else {
        while value > 0 {
            pos -= 1;
            tmp[pos] = b'0' + (value % 10) as u8;
            value /= 10;
        }
    }
    buf[slot_start..slot_end].copy_from_slice(&tmp);
    true
}

fn ok_response_with_explain_encode_timing(
    status: u16,
    body: &mut WireQueryBody,
    capacity_hint: usize,
    request_id: String,
) -> WireResponse {
    let Some(explain) = body.explain.as_deref_mut() else {
        return ok_response(
            status,
            &*body,
            capacity_hint.min(MAX_BATCH_BYTES),
            request_id,
        );
    };
    explain.observed.timings_us.response_encode = RESPONSE_ENCODE_SENTINEL;
    let encode_started = Instant::now();
    let mut writer = BoundedVecWriter::new(capacity_hint, MAX_BATCH_BYTES);
    let serialized = serde_json::to_writer(&mut writer, &*body);
    let encode_us =
        s3v_query::snapshot::explain::saturating_u64_us(encode_started.elapsed().as_micros());
    if serialized.is_err() {
        if let Some(explain) = body.explain.as_deref_mut() {
            explain.observed.timings_us.response_encode = 0;
        }
        return if writer.overflowed {
            native_wire_error(
                400,
                "ValidationException",
                "Response exceeds 1 MiB; request fewer vectors or fields",
                request_id,
            )
        } else {
            native_wire_error(
                500,
                "InternalServerException",
                "Failed to serialize explain response",
                request_id,
            )
        };
    }
    if !patch_explain_response_encode_slot(&mut writer.buf, encode_us) {
        if let Some(explain) = body.explain.as_deref_mut() {
            explain.observed.timings_us.response_encode = 0;
        }
        return native_wire_error(
            500,
            "InternalServerException",
            "Failed to encode explain response timing",
            request_id,
        );
    }
    if let Some(explain) = body.explain.as_deref_mut() {
        explain.observed.timings_us.response_encode = encode_us;
    }
    WireResponse {
        status,
        body: Bytes::from(writer.buf),
        error_code: None,
        request_id,
        resource_id: None,
        retry_after_ms: None,
    }
}

struct RoutePayload<'a> {
    body: &'a [u8],
    content_type: Option<&'a str>,
    idempotency_key: Option<&'a str>,
}

async fn execute_route(
    native: NativeApi,
    principal: Principal,
    bearer_scope: Option<&BearerScope>,
    route: NativeRoute,
    payload: RoutePayload<'_>,
    request_id: String,
) -> WireResponse {
    let RoutePayload {
        body,
        content_type,
        idempotency_key,
    } = payload;
    match route {
        NativeRoute::ListNamespaces {
            prefix,
            max_results,
            next_token,
        } => {
            if !body.is_empty() {
                return route_error_response(
                    route_invalid("GET request body must be empty"),
                    request_id,
                );
            }
            let scope_filter = bearer_scope
                .map(BearerScope::bucket_scope_filter)
                .unwrap_or_default();
            match native
                .list_namespaces_scoped(
                    &principal,
                    prefix.as_deref(),
                    max_results,
                    next_token.as_deref(),
                    scope_filter,
                )
                .await
            {
                Ok((records, next_token)) => {
                    let wire_body = WireListNamespacesBody {
                        namespaces: records.iter().map(namespace_descriptor).collect(),
                        next_token,
                    };
                    let capacity_hint = estimate_list_namespaces_body_bytes(&wire_body);
                    ok_response(200, &wire_body, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::CreateNamespace(namespace) => {
            let parsed: CreateNamespaceBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let schema = IndexSchema {
                version: FORMAT_VERSION,
                dimension: parsed.vector.dimension,
                metric: parsed.vector.metric,
            };
            let ns_ref = namespace_ref(namespace);
            match native
                .create_namespace_with_options(
                    &principal,
                    &ns_ref,
                    &schema,
                    parsed.non_filterable_metadata_keys,
                    parsed.shard_count,
                    parsed.shard_routing.unwrap_or_default(),
                )
                .await
            {
                Ok(record) => {
                    let descriptor = namespace_descriptor(&record);
                    let capacity_hint = estimate_namespace_descriptor_bytes(&descriptor);
                    ok_response(201, &descriptor, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::GetNamespace(namespace) => {
            if !body.is_empty() {
                return route_error_response(
                    route_invalid("GET request body must be empty"),
                    request_id,
                );
            }
            let ns_ref = namespace_ref(namespace);
            match native.get_namespace(&principal, &ns_ref).await {
                Ok(record) => {
                    let descriptor = namespace_descriptor(&record);
                    let capacity_hint = estimate_namespace_descriptor_bytes(&descriptor);
                    ok_response(200, &descriptor, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::HintCacheWarm(namespace) => {
            if !body.is_empty() {
                return route_error_response(
                    route_invalid("GET request body must be empty"),
                    request_id,
                );
            }
            let ns_ref = namespace_ref(namespace);
            match native.hint_cache_warm(&principal, &ns_ref).await {
                Ok(result) => {
                    let capacity_hint = 96usize.saturating_add(result.namespace.len());
                    ok_response(200, &result, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::PublishFreshness(namespace) => {
            if !body.is_empty() {
                return route_error_response(
                    route_invalid("POST request body must be empty"),
                    request_id,
                );
            }
            let ns_ref = namespace_ref(namespace);
            match native
                .publish_freshness_authority(&principal, &ns_ref)
                .await
            {
                Ok(result) => {
                    let capacity_hint = 160usize.saturating_add(result.namespace.len());
                    ok_response(200, &result, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::DeleteNamespace(namespace) => {
            if !body.is_empty() {
                return route_error_response(
                    route_invalid("DELETE request body must be empty"),
                    request_id,
                );
            }
            let ns_ref = namespace_ref(namespace);
            match native.delete_namespace(&principal, &ns_ref).await {
                Ok(()) => ok_response(200, &WireEmptyBody {}, 8, request_id),
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::UpsertDocuments(namespace) => {
            let parsed: UpsertDocumentsBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            if parsed
                .documents
                .iter()
                .any(|doc| doc.vector.iter().any(|value| !value.is_finite()))
            {
                return route_error_response(
                    route_invalid("Vector values must be finite"),
                    request_id,
                );
            }
            let count = parsed.documents.len();
            let documents = parsed
                .documents
                .into_iter()
                .map(|doc| Document {
                    key: doc.key,
                    vector: doc.vector,
                    metadata: doc.metadata,
                    text: doc.text,
                })
                .collect();
            let ns_ref = namespace_ref(namespace);
            match native
                .upsert(
                    &principal,
                    NativeUpsertRequest {
                        namespace: ns_ref,
                        documents,
                        idempotency_key: idempotency_key.map(str::to_owned),
                    },
                )
                .await
            {
                Ok(()) => ok_response(200, &WireUpsertBody { upserted: count }, 32, request_id),
                Err(error) => native_error_response(error, request_id, true),
            }
        }
        NativeRoute::DeleteDocuments(namespace) => {
            let parsed: DeleteDocumentsBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let count = parsed.keys.len();
            let ns_ref = namespace_ref(namespace);
            match native
                .delete(
                    &principal,
                    NativeDeleteRequest {
                        namespace: ns_ref,
                        keys: parsed.keys,
                        idempotency_key: idempotency_key.map(str::to_owned),
                    },
                )
                .await
            {
                Ok(()) => ok_response(200, &WireDeleteBody { deleted: count }, 32, request_id),
                Err(error) => native_error_response(error, request_id, true),
            }
        }
        NativeRoute::FetchDocuments(namespace) => {
            let parsed: FetchDocumentsBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let ns_ref = namespace_ref(namespace);
            let include_vector = parsed.include_vector;
            let include_metadata = parsed.include_metadata;
            let include_text = parsed.include_text;
            match native
                .get(
                    &principal,
                    NativeGetRequest {
                        namespace: ns_ref,
                        keys: parsed.keys,
                        include_vector,
                        include_metadata,
                        include_text,
                    },
                )
                .await
            {
                Ok(documents) => {
                    let wire_docs: Vec<WireFetchedDocument> = documents
                        .into_iter()
                        .map(|doc| WireFetchedDocument {
                            key: doc.key,
                            vector: include_vector.then_some(doc.vector),
                            metadata: include_metadata.then_some(doc.metadata),
                            text: if include_text { doc.text } else { None },
                        })
                        .collect();
                    let wire_body = WireFetchDocumentsBody {
                        documents: wire_docs,
                    };
                    let capacity_hint = estimate_fetch_documents_body_bytes(&wire_body);
                    ok_response(200, &wire_body, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::QueryNamespace(namespace) => {
            let decode_started = Instant::now();
            let parsed: QueryBody = if is_binary_query_content_type(content_type) {
                match parse_binary_query_body(body) {
                    Ok(parsed) => parsed,
                    Err(failure) => return route_error_response(failure, request_id),
                }
            } else {
                match parse_strict_json(body) {
                    Ok(parsed) => parsed,
                    Err(failure) => return route_error_response(failure, request_id),
                }
            };
            let request_decode_us = parsed.explain.then(|| {
                s3v_query::snapshot::explain::saturating_u64_us(
                    decode_started.elapsed().as_micros(),
                )
            });
            let consistency = match parse_wire_consistency(
                parsed.consistency,
                parsed.max_staleness_ms,
                native.limits().default_eventual_max_staleness_ms,
            ) {
                Ok(consistency) => consistency,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let ns_ref = namespace_ref(namespace);
            let built = match build_query_item(ns_ref, parsed, &request_id) {
                Ok(built) => built,
                Err(response) => return response,
            };
            match native
                .query_with_options(
                    &principal,
                    built.request,
                    NativeQueryOptions {
                        text_fields: built.text_fields,
                        consistency,
                        facets: built.facets,
                        explain: built.explain,
                    },
                )
                .await
            {
                Ok(resp) => {
                    let mut wire_body = wire_query_body(resp);
                    let capacity_hint = estimate_query_body_bytes(&wire_body);
                    if let Some(explain) = wire_body.explain.as_deref_mut() {
                        explain.observed.timings_us.request_decode = request_decode_us.unwrap_or(0);
                        ok_response_with_explain_encode_timing(
                            200,
                            &mut wire_body,
                            capacity_hint,
                            request_id,
                        )
                    } else {
                        ok_response(200, &wire_body, capacity_hint, request_id)
                    }
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::QueryBatchNamespace(namespace) => {
            let parsed: QueryBatchBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let max_query_batch = native.limits().max_query_batch;
            if !(1..=max_query_batch).contains(&parsed.queries.len()) {
                return route_error_response(
                    route_invalid(format!(
                        "Batch queries must contain between 1 and {max_query_batch} items"
                    )),
                    request_id,
                );
            }
            let consistency = match parse_wire_consistency(
                parsed.consistency,
                parsed.max_staleness_ms,
                native.limits().default_eventual_max_staleness_ms,
            ) {
                Ok(consistency) => consistency,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let ns_ref = namespace_ref(namespace);
            let mut items = Vec::with_capacity(parsed.queries.len());
            for item in parsed.queries {
                if item.consistency.is_some() || item.max_staleness_ms.is_some() {
                    return route_error_response(
                        route_invalid("Batch item must inherit top-level consistency"),
                        request_id,
                    );
                }
                if item.explain {
                    return route_error_response(
                        route_invalid("explain is not supported on batch queries"),
                        request_id,
                    );
                }
                let built = match build_query_item(ns_ref.clone(), item, &request_id) {
                    Ok(built) => built,
                    Err(response) => return response,
                };
                items.push(NativeQueryBatchItem {
                    request: built.request,
                    text_fields: built.text_fields,
                    facets: built.facets,
                });
            }
            match native
                .query_batch(&principal, &ns_ref, items, consistency)
                .await
            {
                Ok(batch) => {
                    let wire_body = WireQueryBatchBody {
                        consistency: WireConsistency::from(batch.consistency),
                        snapshot_age_ms: batch.snapshot_age_ms,
                        results: batch.results.into_iter().map(wire_query_body).collect(),
                    };
                    let capacity_hint = estimate_query_batch_body_bytes(&wire_body);
                    ok_response(200, &wire_body, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::UpsertMemories(namespace) => {
            let parsed: UpsertMemoriesBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let memories = parsed
                .memories
                .into_iter()
                .map(memory_input_from_body)
                .collect();
            let memory_api = MemoryApi::from_native(native);
            match memory_api
                .upsert_memories(
                    &principal,
                    MemoryUpsertRequest {
                        namespace: namespace_ref(namespace),
                        memories,
                        idempotency_key: idempotency_key.map(str::to_owned),
                    },
                )
                .await
            {
                Ok(upserted) => ok_response(200, &WireUpsertBody { upserted }, 32, request_id),
                Err(error) => native_error_response(error, request_id, true),
            }
        }
        NativeRoute::RecallMemories(namespace) => {
            let parsed: RecallMemoriesBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            if parsed
                .query_vector
                .as_ref()
                .is_some_and(|vector| vector.iter().any(|value| !value.is_finite()))
            {
                return route_error_response(
                    route_invalid("Query vector values must be finite"),
                    request_id,
                );
            }
            let limits = native.limits();
            let consistency = match parse_wire_consistency(
                parsed.consistency,
                parsed.max_staleness_ms,
                limits.default_eventual_max_staleness_ms,
            ) {
                Ok(consistency) => consistency,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let filter = match parsed
                .filter
                .as_ref()
                .map(super::s3vectors::parse_filter_value)
                .transpose()
            {
                Ok(filter) => filter,
                Err(failure) => {
                    return native_wire_error(
                        failure.status,
                        failure.code,
                        failure.message,
                        request_id,
                    );
                }
            };
            let fusion = match parsed.fusion {
                Some(WireFusion::Rrf { k }) => FusionStrategy::Rrf { k },
                Some(WireFusion::Linear { alpha }) => FusionStrategy::Linear { alpha },
                None => FusionStrategy::default(),
            };
            let memory_api = MemoryApi::from_native(native);
            match memory_api
                .recall_memories(
                    &principal,
                    MemoryRecallRequest {
                        namespace: namespace_ref(namespace),
                        agent_id: parsed.agent_id,
                        user_id: parsed.user_id,
                        session_id: parsed.session_id,
                        mode: parsed.mode.map(NativeQueryMode::from),
                        query_vector: parsed.query_vector,
                        text_query: parsed.text_query,
                        text_fields: parsed.text_fields,
                        top_k: parsed.top_k.unwrap_or(limits.default_episodic_top_k),
                        pinned_limit: parsed.pinned_limit.unwrap_or(limits.default_pinned_limit),
                        as_of_ms: parsed.as_of_ms,
                        half_life_ms: parsed.half_life_ms,
                        filter,
                        fusion,
                        consistency,
                        include_vector: parsed.include_vector,
                        include_metadata: parsed.include_metadata,
                    },
                )
                .await
            {
                Ok(resp) => {
                    let wire_body = wire_recall_body(resp);
                    let capacity_hint = estimate_recall_memories_body_bytes(&wire_body);
                    ok_response(200, &wire_body, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::SupersedeMemory(namespace) => {
            let parsed: SupersedeMemoryBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let memory_api = MemoryApi::from_native(native);
            match memory_api
                .supersede_memory(
                    &principal,
                    MemorySupersedeRequest {
                        namespace: namespace_ref(namespace),
                        target_id: parsed.target_id,
                        replacement: memory_input_from_body(parsed.replacement),
                        invalidated_at_ms: parsed.invalidated_at_ms,
                        idempotency_key: idempotency_key.map(str::to_owned),
                    },
                )
                .await
            {
                Ok(resp) => {
                    let capacity_hint = 96usize
                        .saturating_add(resp.superseded_id.len())
                        .saturating_add(resp.replacement_id.len())
                        .min(MAX_BATCH_BYTES);
                    ok_response(
                        200,
                        &WireSupersedeMemoryResponse {
                            superseded_id: resp.superseded_id,
                            replacement_id: resp.replacement_id,
                            invalidated_at_ms: resp.invalidated_at_ms,
                        },
                        capacity_hint,
                        request_id,
                    )
                }
                Err(error) => native_error_response(error, request_id, true),
            }
        }
        NativeRoute::FetchMemories(namespace) => {
            let parsed: FetchMemoriesBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let memory_api = MemoryApi::from_native(native);
            match memory_api
                .fetch_memories(
                    &principal,
                    MemoryFetchRequest {
                        namespace: namespace_ref(namespace),
                        ids: parsed.ids,
                        include_vector: parsed.include_vector,
                        include_metadata: parsed.include_metadata,
                    },
                )
                .await
            {
                Ok(memories) => {
                    let wire_body = WireFetchMemoriesResponse {
                        memories: memories.into_iter().map(wire_memory_record).collect(),
                    };
                    let capacity_hint = estimate_fetch_memories_body_bytes(&wire_body);
                    ok_response(200, &wire_body, capacity_hint, request_id)
                }
                Err(error) => native_error_response(error, request_id, false),
            }
        }
        NativeRoute::DeleteMemories(namespace) => {
            let parsed: DeleteMemoriesBody = match parse_strict_json(body) {
                Ok(parsed) => parsed,
                Err(failure) => return route_error_response(failure, request_id),
            };
            let deleted = parsed.ids.len();
            let memory_api = MemoryApi::from_native(native);
            match memory_api
                .delete_memories(
                    &principal,
                    MemoryDeleteRequest {
                        namespace: namespace_ref(namespace),
                        ids: parsed.ids,
                        idempotency_key: idempotency_key.map(str::to_owned),
                    },
                )
                .await
            {
                Ok(()) => ok_response(200, &WireDeleteBody { deleted }, 32, request_id),
                Err(error) => native_error_response(error, request_id, true),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_error_response_separates_capacity_429_from_storage_dependency_503() {
        let cap = native_error_response(
            Error::Capacity("CPU operations".into()),
            "req-cap".into(),
            false,
        );
        assert_eq!(cap.status, 429);
        assert_eq!(cap.error_code, Some("TooManyRequestsException"));

        let storage = native_error_response(
            Error::ObjectStorage {
                category: "throttled",
                source: object_store::Error::Generic {
                    store: "test",
                    source: Box::new(std::io::Error::other("slow down")),
                },
            },
            "req-s3".into(),
            false,
        );
        assert_eq!(storage.status, 503);
        assert_eq!(storage.error_code, Some("ServiceUnavailableException"));

        let durable_quota = native_error_response(
            Error::QuotaExceeded("catalog capacity exceeded"),
            "req-quota".into(),
            false,
        );
        assert_eq!(durable_quota.status, 400);
        assert_eq!(
            durable_quota.error_code,
            Some("ServiceQuotaExceededException")
        );
    }

    #[test]
    fn route_and_consistency_respect_custom_native_api_limits() {
        let limits = NativeApiLimits {
            default_list_namespaces_limit: 12,
            max_list_namespaces_limit: 20,
            default_eventual_max_staleness_ms: 4_500,
            ..NativeApiLimits::default()
        };
        let uri_default: axum::http::Uri = "/v1/namespaces".parse().unwrap();
        let Ok(NativeRoute::ListNamespaces { max_results, .. }) =
            parse_native_route(&Method::GET, &uri_default, limits)
        else {
            panic!("expected ListNamespaces route");
        };
        assert_eq!(max_results, 12);

        let uri_over: axum::http::Uri = "/v1/namespaces?max_results=21".parse().unwrap();
        assert!(parse_native_route(&Method::GET, &uri_over, limits).is_err());

        assert_eq!(
            parse_wire_consistency(
                Some(WireConsistency::Eventual),
                None,
                limits.default_eventual_max_staleness_ms,
            )
            .ok(),
            Some(ReadConsistency::Eventual {
                max_staleness_ms: 4_500
            })
        );
    }

    #[test]
    fn create_namespace_body_accepts_optional_shard_count_and_emits_shard_hint() {
        let with_shards: CreateNamespaceBody =
            parse_strict_json(br#"{"vector":{"dimension":8,"metric":"cosine"},"shard_count":16}"#)
                .ok()
                .expect("parse with shard_count");
        assert_eq!(with_shards.shard_count, Some(16));

        let default_shards: CreateNamespaceBody =
            parse_strict_json(br#"{"vector":{"dimension":8,"metric":"euclidean"}}"#)
                .ok()
                .expect("parse default shard_count");
        assert_eq!(default_shards.shard_count, None);

        let principal = Principal::local("tenant-a".into()).unwrap();
        let route = NativeRoute::QueryNamespace("ns-1".into());
        assert_eq!(
            shard_hint_for_route(&principal, &route).as_deref(),
            Some("tenant-a:ns-1")
        );
    }

    #[test]
    fn resolve_shard_hint_accepts_safe_hints_and_rejects_untrusted_characters_or_oversized() {
        use axum::http::{HeaderMap, HeaderName, HeaderValue};

        let principal = Principal::local("tenant-a".into()).unwrap();
        let route = NativeRoute::QueryNamespace("ns-1".into());

        let valid_cases = ["tenant-a:ns-1:index_0.main", &"a".repeat(128)];
        for hint in valid_cases {
            let mut headers = HeaderMap::new();
            headers.insert(
                HeaderName::from_static("x-s3search-shard-hint"),
                HeaderValue::from_str(hint).unwrap(),
            );
            assert_eq!(
                resolve_shard_hint(&headers, &principal, &route).as_deref(),
                Some(hint),
                "expected valid hint {hint:?} to be accepted"
            );
        }

        let rejected_cases = [
            "",
            "tenant-a:ns-1;evil=1",
            "tenant-a:\"quoted\"",
            "<script>alert(1)</script>",
            "tenant-a ns-1",
            "tenant-a/ns-1",
            &"a".repeat(129),
        ];
        for hint in rejected_cases {
            let mut headers = HeaderMap::new();
            headers.insert(
                HeaderName::from_static("x-s3search-shard-hint"),
                HeaderValue::from_str(hint).unwrap(),
            );
            assert_eq!(
                resolve_shard_hint(&headers, &principal, &route).as_deref(),
                Some("tenant-a:ns-1"),
                "expected untrusted hint {hint:?} to fall back to computed route hint"
            );
        }

        let mut non_utf8_headers = HeaderMap::new();
        non_utf8_headers.insert(
            HeaderName::from_static("x-s3search-shard-hint"),
            HeaderValue::from_bytes(b"tenant-a\xffns-1").unwrap(),
        );
        assert_eq!(
            resolve_shard_hint(&non_utf8_headers, &principal, &route).as_deref(),
            Some("tenant-a:ns-1"),
            "expected non-UTF-8 hint to fall back to computed route hint"
        );

        let list_route = NativeRoute::ListNamespaces {
            prefix: None,
            max_results: 10,
            next_token: None,
        };
        let mut bad_headers = HeaderMap::new();
        bad_headers.insert(
            HeaderName::from_static("x-s3search-shard-hint"),
            HeaderValue::from_static("bad;hint"),
        );
        assert_eq!(
            resolve_shard_hint(&bad_headers, &principal, &list_route),
            None
        );
    }

    fn assert_strict_json_error<T: DeserializeOwned>(
        body: &[u8],
        expected_message: &str,
        case: &str,
    ) {
        match parse_strict_json::<T>(body) {
            Ok(_) => panic!("{case}: expected error {expected_message:?}, got Ok"),
            Err(failure) => {
                assert_eq!(failure.status, 400, "{case}");
                assert_eq!(failure.code, "ValidationException", "{case}");
                assert_eq!(failure.message.as_ref(), expected_message, "{case}");
            }
        }
    }

    #[test]
    fn parse_strict_json_rejects_duplicate_keys_at_all_nesting_levels() {
        let duplicate_cases: &[(&str, &[u8], &str)] = &[
            (
                "top_level_create_namespace",
                br#"{"vector":{"dimension":8,"metric":"cosine"},"vector":{"dimension":4,"metric":"cosine"}}"#,
                "create_namespace",
            ),
            (
                "nested_struct_vector_config",
                br#"{"vector":{"dimension":8,"dimension":16,"metric":"cosine"}}"#,
                "create_namespace",
            ),
            (
                "escaped_duplicate_key",
                br#"{"vector":{"dimension":8,"\u0064imension":16,"metric":"cosine"}}"#,
                "create_namespace",
            ),
            (
                "array_element_struct_duplicate_upsert_docs",
                br#"{"documents":[{"key":"d1","vector":[1.0,0.0]},{"key":"d2","key":"d3","vector":[0.0,1.0]}]}"#,
                "upsert_docs",
            ),
            (
                "nested_metadata_value_object_duplicate",
                br#"{"documents":[{"key":"d1","vector":[1.0],"metadata":{"nested":{"a":1,"a":2}}}]}"#,
                "upsert_docs",
            ),
            (
                "nested_metadata_array_of_objects_duplicate",
                br#"{"documents":[{"key":"d1","vector":[1.0],"metadata":{"items":[{"x":1},{"y":2,"y":3}]}}]}"#,
                "upsert_docs",
            ),
            (
                "query_filter_nested_duplicate_in_array",
                br#"{"top_k":5,"vector":[1.0],"filter":{"$and":[{"tag":"a","tag":"b"}]}}"#,
                "query",
            ),
            (
                "tagged_enum_fusion_duplicate_tag",
                br#"{"top_k":5,"vector":[1.0],"fusion":{"type":"rrf","k":60,"type":"linear"}}"#,
                "query",
            ),
            (
                "tagged_enum_fusion_duplicate_field",
                br#"{"top_k":5,"vector":[1.0],"fusion":{"type":"rrf","k":60,"k":10}}"#,
                "query",
            ),
            (
                "tagged_enum_fusion_nested_extra_duplicate",
                br#"{"top_k":5,"vector":[1.0],"fusion":{"type":"rrf","extra":{"a":1,"a":2}}}"#,
                "query",
            ),
            (
                "query_batch_nested_item_duplicate",
                br#"{"queries":[{"top_k":5,"vector":[1.0]},{"top_k":5,"top_k":10,"vector":[1.0]}]}"#,
                "query_batch",
            ),
            (
                "supersede_memory_nested_replacement_metadata_duplicate",
                br#"{"target_id":"m1","replacement":{"id":"m2","text":"hi","vector":[1.0],"agent_id":"a1","metadata":{"k":{"p":1,"p":2}}}}"#,
                "supersede_memory",
            ),
        ];

        for &(case, body, kind) in duplicate_cases {
            match kind {
                "create_namespace" => assert_strict_json_error::<CreateNamespaceBody>(
                    body,
                    "Malformed JSON body",
                    case,
                ),
                "upsert_docs" => assert_strict_json_error::<UpsertDocumentsBody>(
                    body,
                    "Malformed JSON body",
                    case,
                ),
                "query" => assert_strict_json_error::<QueryBody>(body, "Malformed JSON body", case),
                "query_batch" => {
                    assert_strict_json_error::<QueryBatchBody>(body, "Malformed JSON body", case)
                }
                "supersede_memory" => assert_strict_json_error::<SupersedeMemoryBody>(
                    body,
                    "Malformed JSON body",
                    case,
                ),
                other => unreachable!("unexpected test kind {other}"),
            }
        }
    }

    #[test]
    fn parse_strict_json_maps_schema_syntax_and_trailing_errors_accurately() {
        // Schema errors -> "Invalid JSON request schema"
        assert_strict_json_error::<CreateNamespaceBody>(
            br#"{}"#,
            "Invalid JSON request schema",
            "missing_required_field",
        );
        assert_strict_json_error::<CreateNamespaceBody>(
            br#"{"vector":{"dimension":8,"metric":"cosine"},"unexpected":true}"#,
            "Invalid JSON request schema",
            "unknown_field",
        );
        assert_strict_json_error::<CreateNamespaceBody>(
            br#"{"vector":{"dimension":"eight","metric":"cosine"}}"#,
            "Invalid JSON request schema",
            "wrong_field_type",
        );
        assert_strict_json_error::<CreateNamespaceBody>(
            br#"{"vector":{"dimension":8,"metric":"dot"}}"#,
            "Invalid JSON request schema",
            "invalid_enum_variant",
        );
        assert_strict_json_error::<QueryBody>(
            br#"{"top_k":5,"fusion":{"type":"rrf","unknown":1}}"#,
            "Invalid JSON request schema",
            "tagged_enum_unknown_field",
        );
        assert_strict_json_error::<QueryBody>(
            br#"{"top_k":5,"fusion":{"type":"bogus"}}"#,
            "Invalid JSON request schema",
            "tagged_enum_unknown_variant",
        );

        // Syntax / EOF / trailing garbage -> "Malformed JSON body"
        assert_strict_json_error::<CreateNamespaceBody>(b"", "Malformed JSON body", "empty_body");
        assert_strict_json_error::<CreateNamespaceBody>(
            br#"{"vector":{"dimension":8"#,
            "Malformed JSON body",
            "truncated_json",
        );
        assert_strict_json_error::<CreateNamespaceBody>(
            br#"{"vector":}"#,
            "Malformed JSON body",
            "syntax_error",
        );
        assert_strict_json_error::<DeleteDocumentsBody>(
            br#"{"keys":["k1",]}"#,
            "Malformed JSON body",
            "trailing_comma",
        );
        assert_strict_json_error::<DeleteDocumentsBody>(
            b"{\xff}",
            "Malformed JSON body",
            "invalid_utf8",
        );
        assert_strict_json_error::<DeleteDocumentsBody>(
            br#"{"keys":["k1"]} trailing"#,
            "Malformed JSON body",
            "trailing_garbage",
        );
        assert_strict_json_error::<DeleteDocumentsBody>(
            br#"{"keys":["k1"]}{}"#,
            "Malformed JSON body",
            "trailing_object",
        );

        // Valid complex payloads succeed (including whitespace around JSON, nested Value, tagged enum)
        let query: QueryBody = parse_strict_json(
            br#"  {"mode":"hybrid","vector":[1.0,2.0],"text_query":"hello","top_k":10,"filter":{"$and":[{"env":"prod"},{"score":{"$gte":1}}]},"fusion":{"type":"linear","alpha":0.7},"consistency":"eventual","max_staleness_ms":500,"facets":["env"]}  "#,
        )
        .ok()
        .expect("valid complex query");
        assert_eq!(query.top_k, 10);
        assert!(
            matches!(query.fusion, Some(WireFusion::Linear { alpha }) if (alpha - 0.7).abs() < f64::EPSILON)
        );
    }

    #[test]
    fn capacity_429_log_sampler_bounds_burst_and_samples_thereafter() {
        let counter = AtomicU64::new(0);
        let mut logged = Vec::new();
        for _ in 0..=512 {
            if let Some(count) = crate::diag::sample_burst_log(
                &counter,
                CAPACITY_429_LOG_BURST,
                CAPACITY_429_LOG_SAMPLE_EVERY,
            ) {
                logged.push(count);
            }
        }
        assert_eq!(logged, vec![1, 2, 3, 4, 5, 256, 512]);
    }

    #[test]
    fn serialize_json_with_capacity_matches_to_vec_and_preserves_preallocation() {
        let empty = WireEmptyBody {};
        let empty_bytes = serialize_json_with_capacity(&empty, 8).unwrap();
        assert_eq!(empty_bytes, serde_json::to_vec(&empty).unwrap());
        assert_eq!(empty_bytes.capacity(), 8);

        let upsert = WireUpsertBody { upserted: 42 };
        let upsert_bytes = serialize_json_with_capacity(&upsert, 32).unwrap();
        assert_eq!(upsert_bytes, serde_json::to_vec(&upsert).unwrap());
        assert_eq!(upsert_bytes.capacity(), 32);

        let error_msg = "Validation failed for \"filter\" field";
        let err_resp = native_wire_error(400, "ValidationException", error_msg, "req-err".into());
        assert_eq!(err_resp.status, 400);
        assert_eq!(err_resp.error_code, Some("ValidationException"));
        assert_eq!(
            err_resp.body.as_ref(),
            serde_json::to_vec(&serde_json::json!({ "message": error_msg }))
                .unwrap()
                .as_slice()
        );

        let vector: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.013_579).collect();
        let mut metadata = BTreeMap::new();
        metadata.insert("env".into(), Value::String("prod".into()));
        metadata.insert("rank".into(), Value::from(7));
        metadata.insert("tags".into(), serde_json::json!(["alpha", "beta"]));

        let fetched = WireFetchDocumentsBody {
            documents: (0..12)
                .map(|i| WireFetchedDocument {
                    key: format!("doc-{i:04}"),
                    vector: Some(vector.clone()),
                    metadata: Some(metadata.clone()),
                    text: Some(format!("document body text for entry {i}")),
                })
                .collect(),
        };
        let fetch_hint = estimate_fetch_documents_body_bytes(&fetched);
        let fetch_bytes = serialize_json_with_capacity(&fetched, fetch_hint).unwrap();
        assert_eq!(fetch_bytes, serde_json::to_vec(&fetched).unwrap());
        assert_eq!(
            fetch_bytes.capacity(),
            fetch_hint,
            "fetch serialization should not reallocate past hint ({} > {})",
            fetch_bytes.len(),
            fetch_hint
        );

        let mut facets = BTreeMap::new();
        facets.insert(
            "env".into(),
            vec![FacetBucket {
                value: Value::String("prod".into()),
                count: 16,
            }],
        );
        let query_body = WireQueryBody {
            mode: WireQueryMode::Hybrid,
            metric: Metric::Cosine,
            consistency: WireConsistency::Strong,
            snapshot_age_ms: 12,
            hits: (0..16)
                .map(|i| WireQueryHit {
                    key: format!("hit-{i:04}"),
                    score: 0.987_654 - (i as f64) * 0.01,
                    distance: Some(0.012_345 + (i as f64) * 0.01),
                    lexical_rank: Some(i + 1),
                    vector_rank: Some(i + 1),
                    vector_score: Some(0.95),
                    lexical_score: Some(0.88),
                    vector: Some(vector.clone()),
                    metadata: Some(metadata.clone()),
                    text: Some(format!("matched text snippet {i}")),
                })
                .collect(),
            facets,
            explain: None,
        };
        let query_hint = estimate_query_body_bytes(&query_body);
        let query_bytes = serialize_json_with_capacity(&query_body, query_hint).unwrap();
        assert_eq!(query_bytes, serde_json::to_vec(&query_body).unwrap());
        assert_eq!(
            query_bytes.capacity(),
            query_hint,
            "query serialization should not reallocate past hint ({} > {})",
            query_bytes.len(),
            query_hint
        );

        let batch = WireQueryBatchBody {
            consistency: WireConsistency::Eventual,
            snapshot_age_ms: 25,
            results: vec![query_body],
        };
        let batch_hint = estimate_query_batch_body_bytes(&batch);
        let batch_bytes = serialize_json_with_capacity(&batch, batch_hint).unwrap();
        assert_eq!(batch_bytes, serde_json::to_vec(&batch).unwrap());
        assert_eq!(batch_bytes.capacity(), batch_hint);

        let ok = ok_response(200, &fetched, fetch_hint, "req-ok".into());
        assert_eq!(ok.status, 200);
        assert_eq!(ok.error_code, None);
        assert_eq!(ok.body.as_ref(), fetch_bytes.as_slice());

        let oversized = WireFetchDocumentsBody {
            documents: vec![WireFetchedDocument {
                key: "oversized".into(),
                vector: None,
                metadata: None,
                text: Some("x".repeat(MAX_BATCH_BYTES + 64)),
            }],
        };
        let oversized_resp = ok_response(
            200,
            &oversized,
            estimate_fetch_documents_body_bytes(&oversized),
            "req-big".into(),
        );
        assert_eq!(oversized_resp.status, 400);
        assert_eq!(oversized_resp.error_code, Some("ValidationException"));
        assert_eq!(
            oversized_resp.body.as_ref(),
            serde_json::to_vec(&serde_json::json!({
                "message": "Response exceeds 1 MiB; request fewer vectors or fields"
            }))
            .unwrap()
            .as_slice()
        );
    }

    #[test]
    fn single_pass_explain_encode_timing_patches_slot_and_enforces_limit() {
        use s3v_query::snapshot::{ExplainTimingsUs, QueryExplain, QueryExplainCollector};

        let make_explain = |request_decode: u64| {
            let mut explain = QueryExplainCollector::new().finish();
            explain.observed.timings_us.request_decode = request_decode;
            explain.observed.timings_us.total = 1234;
            explain.observed.timings_us.shard_probe = 900;
            explain
        };

        // Include a decoy `"response_encode":` inside hit text and metadata to confirm
        // patching targets only the trailing explain timings slot.
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "payload".into(),
            Value::String(r#"{"response_encode":18446744073709551615}}}}"#.into()),
        );
        let mut body = WireQueryBody {
            mode: WireQueryMode::Vector,
            metric: Metric::Cosine,
            consistency: WireConsistency::Strong,
            snapshot_age_ms: 5,
            hits: vec![WireQueryHit {
                key: "hit-0".into(),
                score: 0.9,
                distance: Some(0.1),
                lexical_rank: None,
                vector_rank: Some(1),
                vector_score: None,
                lexical_score: None,
                vector: None,
                metadata: Some(metadata),
                text: Some(r#","response_encode":18446744073709551615}}}}"#.into()),
            }],
            facets: BTreeMap::new(),
            explain: Some(Box::new(make_explain(77))),
        };

        let hint = estimate_query_body_bytes(&body);
        let resp = ok_response_with_explain_encode_timing(200, &mut body, hint, "req-exp".into());
        assert_eq!(resp.status, 200);
        assert_eq!(resp.error_code, None);
        assert!(resp.body.len() <= MAX_BATCH_BYTES);

        let parsed: Value = serde_json::from_slice(&resp.body).expect("valid RFC 8259 JSON");
        let parsed_explain: QueryExplain =
            serde_json::from_value(parsed["explain"].clone()).expect("deserialize QueryExplain");
        let expected_encode_us = body
            .explain
            .as_deref()
            .unwrap()
            .observed
            .timings_us
            .response_encode;
        assert_eq!(
            parsed_explain.observed.timings_us.response_encode,
            expected_encode_us
        );
        assert_eq!(parsed_explain.observed.timings_us.request_decode, 77);
        assert_eq!(
            parsed_explain,
            *body.explain.as_deref().unwrap(),
            "patched JSON explain must match updated body.explain verbatim"
        );
        assert_eq!(
            parsed["hits"][0]["text"],
            r#","response_encode":18446744073709551615}}}}"#
        );
        assert_eq!(
            parsed["hits"][0]["metadata"]["payload"],
            r#"{"response_encode":18446744073709551615}}}}"#
        );

        // Verify slot patching preserves exact byte length and parses identically for boundary values.
        for &value in &[0u64, 1, 42, 999_999, u64::MAX] {
            let mut slot_body = WireQueryBody {
                mode: WireQueryMode::Vector,
                metric: Metric::Cosine,
                consistency: WireConsistency::Strong,
                snapshot_age_ms: 0,
                hits: vec![],
                facets: BTreeMap::new(),
                explain: Some(Box::new({
                    let mut e = make_explain(13);
                    e.observed.timings_us.response_encode = RESPONSE_ENCODE_SENTINEL;
                    e
                })),
            };
            let mut raw = serde_json::to_vec(&slot_body).unwrap();
            let orig_len = raw.len();
            assert!(patch_explain_response_encode_slot(&mut raw, value));
            assert_eq!(
                raw.len(),
                orig_len,
                "slot width must remain fixed for {value}"
            );
            slot_body
                .explain
                .as_deref_mut()
                .unwrap()
                .observed
                .timings_us
                .response_encode = value;
            let got: Value = serde_json::from_slice(&raw).unwrap();
            let got_timings: ExplainTimingsUs =
                serde_json::from_value(got["explain"]["observed"]["timings_us"].clone()).unwrap();
            assert_eq!(
                got_timings,
                slot_body.explain.as_deref().unwrap().observed.timings_us
            );
        }

        // Reject responses that do not end with the sentinel suffix without mutating bytes.
        let mut bad_buf =
            br#"{"explain":{"observed":{"timings_us":{"response_encode":0}}}}"#.to_vec();
        let bad_orig = bad_buf.clone();
        assert!(!patch_explain_response_encode_slot(&mut bad_buf, 9));
        assert_eq!(bad_buf, bad_orig);

        // Enforce MAX_BATCH_BYTES exactly at and 1 byte above the limit.
        let mut base_body = WireQueryBody {
            mode: WireQueryMode::Vector,
            metric: Metric::Cosine,
            consistency: WireConsistency::Strong,
            snapshot_age_ms: 0,
            hits: vec![WireQueryHit {
                key: "pad".into(),
                score: 1.0,
                distance: Some(0.0),
                lexical_rank: None,
                vector_rank: None,
                vector_score: None,
                lexical_score: None,
                vector: None,
                metadata: None,
                text: Some(String::new()),
            }],
            facets: BTreeMap::new(),
            explain: Some(Box::new({
                let mut e = make_explain(5);
                e.observed.timings_us.response_encode = RESPONSE_ENCODE_SENTINEL;
                e
            })),
        };
        let empty_text_len = serde_json::to_vec(&base_body).unwrap().len();
        let exact_pad = MAX_BATCH_BYTES - empty_text_len;
        base_body.hits[0].text = Some("a".repeat(exact_pad));
        let at_limit = ok_response_with_explain_encode_timing(
            200,
            &mut base_body,
            MAX_BATCH_BYTES,
            "req-exact".into(),
        );
        assert_eq!(at_limit.status, 200);
        assert_eq!(at_limit.body.len(), MAX_BATCH_BYTES);
        let at_limit_json: Value = serde_json::from_slice(&at_limit.body).unwrap();
        assert_eq!(
            at_limit_json["explain"]["observed"]["timings_us"]["response_encode"].as_u64(),
            Some(
                base_body
                    .explain
                    .as_deref()
                    .unwrap()
                    .observed
                    .timings_us
                    .response_encode
            )
        );

        base_body.hits[0].text = Some("a".repeat(exact_pad + 1));
        let over_limit = ok_response_with_explain_encode_timing(
            200,
            &mut base_body,
            MAX_BATCH_BYTES,
            "req-over".into(),
        );
        assert_eq!(over_limit.status, 400);
        assert_eq!(over_limit.error_code, Some("ValidationException"));
        assert_eq!(
            base_body
                .explain
                .as_deref()
                .unwrap()
                .observed
                .timings_us
                .response_encode,
            0,
            "sentinel must be cleared when serialization exceeds MAX_BATCH_BYTES"
        );
    }

    #[tokio::test]
    async fn borrowed_header_map_auth_handles_bearer_duplicates_oversized_and_sigv4_fallback() {
        use crate::{
            api::{
                ApiConfig,
                auth::{BearerCredential, LocalCredential},
            },
            catalog::MemoryCatalog,
            engine::Engine,
            metadata::memory::MemoryMetadata,
            storage::ObjectStoreBlob,
        };
        use axum::http::HeaderValue;
        use hmac::{Hmac, KeyInit, Mac};
        use object_store::memory::InMemory;
        use sha2::{Digest, Sha256};
        use tower::ServiceExt;

        let token = "s3s_live_kid1_secretvalue123456";
        let access_key = "ak-native-fallback";
        let secret_key = "0123456789abcdef0123456789abcdef";
        let region = "us-west-2";

        let verifier = Arc::new(
            SigV4Verifier::new(
                region.into(),
                vec![LocalCredential {
                    access_key: access_key.into(),
                    secret_key: secret_key.into(),
                    tenant: "tenant-a".into(),
                }],
            )
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "kid1".into(),
                token.into(),
                "tenant-a".into(),
            )])
            .unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let metadata = Arc::new(MemoryMetadata::new());
        let engine = Arc::new(Engine::new(metadata.clone(), blobs));
        let catalog = Arc::new(MemoryCatalog::new(metadata));
        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: region.into(),
                    account_id: "000000000000".into(),
                    writer_owner: "writer".into(),
                },
            )
            .unwrap(),
        );
        let app = router(api, verifier);

        // 1. Valid Bearer request succeeds with borrowed HeaderMap auth.
        let req = Request::builder()
            .method("GET")
            .uri("/v1/namespaces")
            .header("host", "localhost")
            .header("authorization", format!("Bearer {token}"))
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 200);

        // 2. Invalid Bearer token -> 401.
        let req = Request::builder()
            .method("GET")
            .uri("/v1/namespaces")
            .header("host", "localhost")
            .header("authorization", "Bearer s3s_live_kid1_wrongsecret12345")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 401);

        // 3. Duplicate non-auth header with Bearer -> 401 (Bearer verifier rejects Malformed).
        let req = Request::builder()
            .method("GET")
            .uri("/v1/namespaces")
            .header("host", "localhost")
            .header("x-dup", "a")
            .header("x-dup", "b")
            .header("authorization", format!("Bearer {token}"))
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 401);

        // 4. Duplicate Authorization header falls through to SigV4 and is rejected with 403.
        let req = Request::builder()
            .method("GET")
            .uri("/v1/namespaces")
            .header("host", "localhost")
            .header("authorization", format!("Bearer {token}"))
            .header("authorization", format!("Bearer {token}"))
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 403);

        // 5. Oversized headers -> 400 ValidationException.
        let req = Request::builder()
            .method("GET")
            .uri("/v1/namespaces")
            .header("host", "localhost")
            .header("x-1", "a".repeat(4096))
            .header("x-2", "b".repeat(4096))
            .header("x-3", "c".repeat(4096))
            .header("x-4", "d".repeat(4096))
            .header("authorization", format!("Bearer {token}"))
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 400);

        // 6. Non-UTF-8 header value -> 400 ValidationException.
        let mut req = Request::builder()
            .method("GET")
            .uri("/v1/namespaces")
            .header("host", "localhost")
            .header("authorization", format!("Bearer {token}"))
            .body(Body::empty())
            .unwrap();
        req.headers_mut()
            .insert("x-bad", HeaderValue::from_bytes(b"bad\xffval").unwrap());
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 400);

        // 7. Valid SigV4 fallback request succeeds with 200.
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        let dt = time::OffsetDateTime::from_unix_timestamp(now_secs).unwrap();
        let amz_date = format!(
            "{:04}{:02}{:02}T{:02}{:02}{:02}Z",
            dt.year(),
            dt.month() as u8,
            dt.day(),
            dt.hour(),
            dt.minute(),
            dt.second()
        );
        let day = &amz_date[..8];
        let payload_hash: String = Sha256::digest(b"")
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let canonical_request = format!(
            "GET\n/v1/namespaces\n\nhost:localhost\nx-amz-date:{amz_date}\n\nhost;x-amz-date\n{payload_hash}"
        );
        let canonical_hash: String = Sha256::digest(canonical_request.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let scope = format!("{day}/{region}/s3search/aws4_request");
        let to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{canonical_hash}");
        let hmac = |key: &[u8], data: &[u8]| -> [u8; 32] {
            let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
            mac.update(data);
            mac.finalize().into_bytes().into()
        };
        let k_date = hmac(format!("AWS4{secret_key}").as_bytes(), day.as_bytes());
        let k_region = hmac(&k_date, region.as_bytes());
        let k_service = hmac(&k_region, b"s3search");
        let k_signing = hmac(&k_service, b"aws4_request");
        let sig: String = hmac(&k_signing, to_sign.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let auth_header = format!(
            "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders=host;x-amz-date, Signature={sig}"
        );
        let req = Request::builder()
            .method("GET")
            .uri("/v1/namespaces")
            .header("host", "localhost")
            .header("x-amz-date", &amz_date)
            .header("authorization", auth_header)
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), 200);
    }

    fn build_binary_query_frame_raw(
        magic: &[u8],
        meta_json_len: u32,
        vec_len: u32,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut frame = Vec::with_capacity(magic.len() + 8 + payload.len());
        frame.extend_from_slice(magic);
        frame.extend_from_slice(&meta_json_len.to_le_bytes());
        frame.extend_from_slice(&vec_len.to_le_bytes());
        frame.extend_from_slice(payload);
        frame
    }

    fn sign_native_sigv4_post(
        path: &str,
        content_type: &str,
        body: &[u8],
        region: &str,
        access_key: &str,
        secret_key: &str,
    ) -> (String, String) {
        use hmac::{Hmac, KeyInit, Mac};
        use sha2::{Digest, Sha256};

        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        let dt = time::OffsetDateTime::from_unix_timestamp(now_secs).unwrap();
        let amz_date = format!(
            "{:04}{:02}{:02}T{:02}{:02}{:02}Z",
            dt.year(),
            dt.month() as u8,
            dt.day(),
            dt.hour(),
            dt.minute(),
            dt.second()
        );
        let day = &amz_date[..8];
        let payload_hash = s3v_format::encode_hex_lower(&Sha256::digest(body));
        let canonical_request = format!(
            "POST\n{path}\n\ncontent-type:{content_type}\nhost:localhost\nx-amz-date:{amz_date}\n\ncontent-type;host;x-amz-date\n{payload_hash}"
        );
        let canonical_hash =
            s3v_format::encode_hex_lower(&Sha256::digest(canonical_request.as_bytes()));
        let scope = format!("{day}/{region}/s3search/aws4_request");
        let to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{canonical_hash}");
        let hmac = |key: &[u8], data: &[u8]| -> [u8; 32] {
            let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
            mac.update(data);
            mac.finalize().into_bytes().into()
        };
        let k_date = hmac(format!("AWS4{secret_key}").as_bytes(), day.as_bytes());
        let k_region = hmac(&k_date, region.as_bytes());
        let k_service = hmac(&k_region, b"s3search");
        let k_signing = hmac(&k_service, b"aws4_request");
        let sig = s3v_format::encode_hex_lower(&hmac(&k_signing, to_sign.as_bytes()));
        let auth_header = format!(
            "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders=content-type;host;x-amz-date, Signature={sig}"
        );
        (amz_date, auth_header)
    }

    #[test]
    fn binary_query_codec_roundtrip_and_content_type_matching() {
        let meta = br#"{"mode":"vector","top_k":7,"filter":{"env":"prod"},"include_metadata":true,"facets":["env"]}"#;
        let vec_in = [0.25_f32, -1.5, 0.0, 42.125];
        let encoded = encode_binary_query_body(meta, &vec_in).expect("encode binary query");
        assert_eq!(&encoded[..5], BINARY_QUERY_MAGIC);
        assert_eq!(encoded.len(), 13 + meta.len() + vec_in.len() * 4);

        let decoded = parse_binary_query_body(&encoded)
            .ok()
            .expect("decode valid binary query");
        assert_eq!(decoded.top_k, 7);
        assert!(decoded.include_metadata);
        assert_eq!(decoded.facets, vec!["env"]);
        assert!(!decoded.explain);
        assert_eq!(decoded.vector.as_deref(), Some(vec_in.as_slice()));

        let explain_meta = br#"{"mode":"vector","top_k":4,"explain":true}"#;
        let explain_encoded =
            encode_binary_query_body(explain_meta, &vec_in).expect("encode explain binary query");
        let explain_decoded = parse_binary_query_body(&explain_encoded)
            .ok()
            .expect("decode explain binary query");
        assert!(explain_decoded.explain);
        assert_eq!(explain_decoded.vector.as_deref(), Some(vec_in.as_slice()));

        let unknown_meta = br#"{"mode":"vector","top_k":4,"explain":true,"unexpected_field":1}"#;
        let unknown_encoded =
            encode_binary_query_body(unknown_meta, &vec_in).expect("encode unknown field");
        assert!(
            parse_binary_query_body(&unknown_encoded).is_err(),
            "unknown fields must be rejected even when explain=true"
        );

        let lexical_meta = br#"{"mode":"lexical","text_query":"hello","top_k":3}"#;
        let lexical_encoded =
            encode_binary_query_body(lexical_meta, &[]).expect("encode vec_len=0");
        let lexical_decoded = parse_binary_query_body(&lexical_encoded)
            .ok()
            .expect("decode vec_len=0");
        assert_eq!(lexical_decoded.text_query.as_deref(), Some("hello"));
        assert!(lexical_decoded.vector.is_none());

        let json_vec_meta = br#"{"top_k":2,"vector":[1.0,2.0]}"#;
        let json_vec_encoded =
            encode_binary_query_body(json_vec_meta, &[]).expect("encode json vec with vec_len=0");
        let json_vec_decoded = parse_binary_query_body(&json_vec_encoded)
            .ok()
            .expect("decode json vec with vec_len=0");
        assert_eq!(
            json_vec_decoded.vector.as_deref(),
            Some([1.0_f32, 2.0].as_slice())
        );

        assert!(
            encode_binary_query_body(meta, &vec![0.0_f32; s3v_format::MAX_DIMENSION + 1]).is_err()
        );
        assert!(encode_binary_query_body(meta, &[1.0, f32::NAN]).is_err());
        assert!(encode_binary_query_body(meta, &[f32::INFINITY]).is_err());
        assert!(encode_binary_query_body(meta, &[f32::NEG_INFINITY]).is_err());

        let content_type_cases: &[(&str, Option<&str>, bool)] = &[
            ("exact", Some(NATIVE_BINARY_QUERY_CONTENT_TYPE), true),
            (
                "uppercase",
                Some("APPLICATION/VND.S3SEARCH.QUERY+BIN"),
                true,
            ),
            (
                "trimmed_with_params",
                Some("  Application/Vnd.S3search.Query+Bin ; charset=utf-8 "),
                true,
            ),
            ("json", Some("application/json"), false),
            (
                "json_params",
                Some("application/json; charset=utf-8"),
                false,
            ),
            ("none", None, false),
            ("empty", Some(""), false),
            (
                "different_subtype",
                Some("application/vnd.s3search.query+binary"),
                false,
            ),
        ];
        for &(case, header, expected) in content_type_cases {
            assert_eq!(
                is_binary_query_content_type(header),
                expected,
                "content-type case {case}"
            );
        }
    }

    #[test]
    fn parse_binary_query_body_rejects_malformed_frames() {
        let valid_meta = br#"{"top_k":5}"#;
        let valid_vec = [1.0_f32, -2.0_f32];
        let valid_frame = encode_binary_query_body(valid_meta, &valid_vec).unwrap();

        let mut bad_magic = valid_frame.clone();
        bad_magic[4] = 0x02;

        let mut trailing_bytes = valid_frame.clone();
        trailing_bytes.push(0x00);

        let mut truncated_vec = valid_frame.clone();
        truncated_vec.pop();

        let mut nan_frame = valid_frame.clone();
        let nan_offset = nan_frame.len() - 4;
        nan_frame[nan_offset..].copy_from_slice(&f32::NAN.to_le_bytes());

        let mut pos_inf_frame = valid_frame.clone();
        let inf_offset = pos_inf_frame.len() - 4;
        pos_inf_frame[inf_offset..].copy_from_slice(&f32::INFINITY.to_le_bytes());

        let mut neg_inf_frame = valid_frame.clone();
        let ninf_offset = neg_inf_frame.len() - 4;
        neg_inf_frame[ninf_offset..].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());

        let dup_meta = br#"{"top_k":5,"vector":[1.0,2.0]}"#;
        let mut dup_payload = Vec::with_capacity(dup_meta.len() + 8);
        dup_payload.extend_from_slice(dup_meta);
        dup_payload.extend_from_slice(&1.0_f32.to_le_bytes());
        dup_payload.extend_from_slice(&2.0_f32.to_le_bytes());
        let dup_vec_frame = build_binary_query_frame_raw(
            BINARY_QUERY_MAGIC,
            dup_meta.len() as u32,
            2,
            &dup_payload,
        );

        let bad_json_meta = br#"{"top_k":}"#;
        let bad_json_frame = build_binary_query_frame_raw(
            BINARY_QUERY_MAGIC,
            bad_json_meta.len() as u32,
            0,
            bad_json_meta,
        );

        let dup_json_meta = br#"{"top_k":5,"top_k":6}"#;
        let dup_json_frame = build_binary_query_frame_raw(
            BINARY_QUERY_MAGIC,
            dup_json_meta.len() as u32,
            0,
            dup_json_meta,
        );

        let over_dim = (s3v_format::MAX_DIMENSION + 1) as u32;
        let over_dim_payload = vec![0u8; valid_meta.len() + (over_dim as usize) * 4];
        let mut over_dim_frame = build_binary_query_frame_raw(
            BINARY_QUERY_MAGIC,
            valid_meta.len() as u32,
            over_dim,
            &over_dim_payload,
        );
        over_dim_frame[13..13 + valid_meta.len()].copy_from_slice(valid_meta);

        let cases: &[(&str, Vec<u8>, Option<&str>)] = &[
            ("empty", Vec::new(), None),
            ("truncated_header_5", b"S3QB\x01".to_vec(), None),
            ("truncated_header_12", vec![0u8; 12], None),
            ("bad_magic", bad_magic, None),
            (
                "meta_json_len_overflow_u32_max",
                build_binary_query_frame_raw(BINARY_QUERY_MAGIC, u32::MAX, 0, valid_meta),
                None,
            ),
            (
                "meta_json_len_past_eof",
                build_binary_query_frame_raw(BINARY_QUERY_MAGIC, 64, 0, valid_meta),
                None,
            ),
            ("vec_len_exceeds_max_dimension", over_dim_frame, None),
            (
                "vec_len_u32_max_overflow",
                build_binary_query_frame_raw(
                    BINARY_QUERY_MAGIC,
                    valid_meta.len() as u32,
                    u32::MAX,
                    valid_meta,
                ),
                None,
            ),
            ("trailing_bytes", trailing_bytes, None),
            ("truncated_vector_bytes", truncated_vec, None),
            (
                "invalid_meta_json_syntax",
                bad_json_frame,
                Some("Malformed JSON body"),
            ),
            (
                "duplicate_json_key_in_meta",
                dup_json_frame,
                Some("Malformed JSON body"),
            ),
            (
                "nan_in_vector",
                nan_frame,
                Some("Query vector values must be finite"),
            ),
            (
                "pos_inf_in_vector",
                pos_inf_frame,
                Some("Query vector values must be finite"),
            ),
            (
                "neg_inf_in_vector",
                neg_inf_frame,
                Some("Query vector values must be finite"),
            ),
            (
                "duplicate_json_and_binary_vector",
                dup_vec_frame,
                Some("Query vector must not be supplied in both JSON metadata and binary payload"),
            ),
        ];

        for (case, payload, expected_msg) in cases {
            match parse_binary_query_body(payload) {
                Ok(_) => panic!("{case}: expected 400 ValidationException, got Ok"),
                Err(failure) => {
                    assert_eq!(failure.status, 400, "{case}");
                    assert_eq!(failure.code, "ValidationException", "{case}");
                    if let Some(msg) = expected_msg {
                        assert_eq!(failure.message.as_ref(), *msg, "{case}");
                    }
                }
            }
        }
    }

    fn build_test_f32_vector(dim: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(dim);
        for i in 0..dim {
            let v = match i % 8 {
                0 => -0.0_f32,
                1 => 0.0_f32,
                2 => f32::from_bits(0x0000_0005), // positive subnormal
                3 => f32::from_bits(0x8000_0007), // negative subnormal
                4 => f32::MIN_POSITIVE,
                5 => -f32::MIN_POSITIVE,
                _ => {
                    let mag = (((i * 29 + 7) % 100) as f32 + 1.0) * 0.03125;
                    if i % 2 == 0 { mag } else { -mag }
                }
            };
            out.push(v);
        }
        out
    }

    #[test]
    fn parse_binary_query_body_table_driven_roundtrip_bit_parity() {
        let meta = br#"{"mode":"vector","top_k":10}"#;
        let mut cases: Vec<(String, Vec<f32>)> = vec![
            ("dim_1_normal".to_owned(), vec![1.375_f32]),
            ("dim_1_neg_zero".to_owned(), vec![-0.0_f32]),
            (
                "dim_1_pos_subnormal".to_owned(),
                vec![f32::from_bits(0x0000_0001)],
            ),
            (
                "dim_1_neg_subnormal".to_owned(),
                vec![f32::from_bits(0x8000_0003)],
            ),
        ];
        for &dim in &[7_usize, 8, 9, 13, 128, 768, 1536, 4096] {
            cases.push((format!("dim_{dim}_mixed"), build_test_f32_vector(dim)));
        }

        for (case, vec_in) in &cases {
            let encoded = encode_binary_query_body(meta, vec_in)
                .unwrap_or_else(|e| panic!("{case}: encode failed: {e}"));
            let decoded = parse_binary_query_body(&encoded)
                .unwrap_or_else(|e| panic!("{case}: parse failed: {}", e.message));
            assert_eq!(decoded.top_k, 10, "{case}");
            let vec_out = decoded
                .vector
                .as_deref()
                .unwrap_or_else(|| panic!("{case}: expected Some(vector)"));
            assert_eq!(vec_out.len(), vec_in.len(), "{case}");
            let expected_bits: Vec<u32> = vec_in.iter().map(|v| v.to_bits()).collect();
            let actual_bits: Vec<u32> = vec_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits, "{case}: bit-for-bit parity");
        }
    }

    #[test]
    fn parse_binary_query_body_table_driven_non_finite_chunk_offsets() {
        let meta = br#"{"top_k":5}"#;
        let non_finite_values: &[(&str, f32)] = &[
            ("nan", f32::NAN),
            ("quiet_nan_payload", f32::from_bits(0x7fc0_1234)),
            ("signaling_nan", f32::from_bits(0x7f80_0001)),
            ("pos_inf", f32::INFINITY),
            ("neg_inf", f32::NEG_INFINITY),
        ];

        struct Case {
            name: String,
            dim: usize,
            bad_idx: usize,
            bad_val: f32,
        }

        let mut cases = Vec::new();
        for &(val_name, bad_val) in non_finite_values {
            // dim = 1 covers tail-only path (0 full 8-lane chunks, 1 tail element).
            cases.push(Case {
                name: format!("dim1_tail0_{val_name}"),
                dim: 1,
                bad_idx: 0,
                bad_val,
            });
            // dim = 13 covers all 8-lane chunk offsets 0..8 and all 5 tail positions 8..13.
            for idx in 0..13 {
                let kind = if idx < 8 { "chunk0" } else { "tail" };
                cases.push(Case {
                    name: format!("dim13_{kind}_idx{idx}_{val_name}"),
                    dim: 13,
                    bad_idx: idx,
                    bad_val,
                });
            }
            // Also probe multi-chunk boundaries at 768d.
            for idx in [0_usize, 7, 8, 759, 760, 767] {
                cases.push(Case {
                    name: format!("dim768_idx{idx}_{val_name}"),
                    dim: 768,
                    bad_idx: idx,
                    bad_val,
                });
            }
        }

        for case in &cases {
            let valid_vec = build_test_f32_vector(case.dim);
            let mut frame = encode_binary_query_body(meta, &valid_vec).unwrap();
            let vec_start = BINARY_QUERY_HEADER_BYTES + meta.len();
            let byte_offset = vec_start + case.bad_idx * 4;
            frame[byte_offset..byte_offset + 4].copy_from_slice(&case.bad_val.to_le_bytes());

            match parse_binary_query_body(&frame) {
                Ok(_) => panic!("{}: expected 400 ValidationException, got Ok", case.name),
                Err(failure) => {
                    assert_eq!(failure.status, 400, "{}", case.name);
                    assert_eq!(failure.code, "ValidationException", "{}", case.name);
                    assert_eq!(
                        failure.message.as_ref(),
                        "Query vector values must be finite",
                        "{}",
                        case.name
                    );
                }
            }
        }
    }

    fn baseline_parse_binary_query_body_scalar(
        body: &[u8],
    ) -> std::result::Result<QueryBody, RouteFailure> {
        if body.len() < BINARY_QUERY_HEADER_BYTES || &body[..5] != BINARY_QUERY_MAGIC {
            return Err(route_invalid("Invalid binary query header"));
        }
        let meta_json_len = u32::from_le_bytes([body[5], body[6], body[7], body[8]]) as usize;
        let vec_len = u32::from_le_bytes([body[9], body[10], body[11], body[12]]) as usize;
        if vec_len > s3v_format::MAX_DIMENSION {
            return Err(route_invalid(
                "Binary query vector exceeds maximum dimension",
            ));
        }
        let vec_bytes = vec_len
            .checked_mul(4)
            .ok_or_else(|| route_invalid("Invalid binary query length"))?;
        let meta_end = BINARY_QUERY_HEADER_BYTES
            .checked_add(meta_json_len)
            .ok_or_else(|| route_invalid("Invalid binary query length"))?;
        let expected_len = meta_end
            .checked_add(vec_bytes)
            .ok_or_else(|| route_invalid("Invalid binary query length"))?;
        if expected_len != body.len() {
            return Err(route_invalid("Binary query payload length mismatch"));
        }
        let mut parsed: QueryBody = parse_strict_json(&body[BINARY_QUERY_HEADER_BYTES..meta_end])?;
        if parsed.vector.is_some() && vec_len > 0 {
            return Err(route_invalid(
                "Query vector must not be supplied in both JSON metadata and binary payload",
            ));
        }
        if vec_len > 0 {
            let mut vec = Vec::with_capacity(vec_len);
            for chunk in body[meta_end..].chunks_exact(4) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !val.is_finite() {
                    return Err(route_invalid("Query vector values must be finite"));
                }
                vec.push(val);
            }
            parsed.vector = Some(vec);
        }
        Ok(parsed)
    }

    #[test]
    #[ignore = "Release microbenchmark comparing scalar chunks_exact(4) vs chunked SIMD parse_binary_query_body across 128d/768d/1536d/4096d"]
    fn binary_query_parse_f32_simd_microbench() {
        use std::{hint::black_box, time::Instant};

        let meta = br#"{"mode":"vector","top_k":10}"#;
        let dims = [128_usize, 768, 1536, 4096];

        println!(
            "{:>5} {:>10} {:>12} {:>12} {:>8}",
            "dim", "iters", "scalar_ns", "simd_ns", "speedup"
        );

        for &dim in &dims {
            let vec_in = build_test_f32_vector(dim);
            let frame = encode_binary_query_body(meta, &vec_in).unwrap();

            // Parity check before timing.
            let base = baseline_parse_binary_query_body_scalar(&frame)
                .ok()
                .unwrap();
            let opt = parse_binary_query_body(&frame).ok().unwrap();
            assert_eq!(
                base.vector
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                opt.vector
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
            );

            let iters: usize = match dim {
                128 => 200_000,
                768 => 100_000,
                1536 => 50_000,
                _ => 20_000,
            };

            // Warmup.
            for _ in 0..1000 {
                black_box(
                    baseline_parse_binary_query_body_scalar(black_box(&frame))
                        .ok()
                        .unwrap(),
                );
                black_box(parse_binary_query_body(black_box(&frame)).ok().unwrap());
            }

            let t0 = Instant::now();
            for _ in 0..iters {
                let parsed = baseline_parse_binary_query_body_scalar(black_box(&frame))
                    .ok()
                    .unwrap();
                black_box(parsed);
            }
            let scalar_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                let parsed = parse_binary_query_body(black_box(&frame)).ok().unwrap();
                black_box(parsed);
            }
            let simd_ns = t1.elapsed().as_nanos() as f64 / iters as f64;

            println!(
                "{:>5} {:>10} {:>9.1} ns {:>9.1} ns {:>7.2}x",
                dim,
                iters,
                scalar_ns,
                simd_ns,
                scalar_ns / simd_ns,
            );
        }
    }

    #[tokio::test]
    async fn binary_query_http_router_matches_json_with_bearer_and_sigv4() {
        use crate::{
            api::{
                ApiConfig,
                auth::{BearerCredential, LocalCredential},
            },
            catalog::MemoryCatalog,
            engine::Engine,
            metadata::memory::MemoryMetadata,
            storage::ObjectStoreBlob,
        };
        use axum::body::to_bytes;
        use object_store::memory::InMemory;
        use tower::ServiceExt;

        let token = "s3s_live_kid1_secretvalue123456";
        let access_key = "ak-binary-query";
        let secret_key = "0123456789abcdef0123456789abcdef";
        let region = "us-west-2";

        let verifier = Arc::new(
            SigV4Verifier::new(
                region.into(),
                vec![LocalCredential {
                    access_key: access_key.into(),
                    secret_key: secret_key.into(),
                    tenant: "tenant-a".into(),
                }],
            )
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "kid1".into(),
                token.into(),
                "tenant-a".into(),
            )])
            .unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let metadata = Arc::new(MemoryMetadata::new());
        let engine = Arc::new(Engine::new(metadata.clone(), blobs));
        let catalog = Arc::new(MemoryCatalog::new(metadata));
        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: region.into(),
                    account_id: "000000000000".into(),
                    writer_owner: "writer".into(),
                },
            )
            .unwrap(),
        );
        let app = router(api, verifier);

        let ns = "bin-query-ns";
        let create_body = br#"{"vector":{"dimension":768,"metric":"cosine"}}"#;
        let create_req = Request::builder()
            .method("PUT")
            .uri(format!("/v1/namespaces/{ns}"))
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {token}"))
            .body(Body::from(create_body.as_slice()))
            .unwrap();
        let create_resp = app.clone().oneshot(create_req).await.unwrap();
        assert_eq!(create_resp.status(), 201);

        let dim = 768usize;
        let make_vec = |seed: usize| -> Vec<f32> {
            (0..dim)
                .map(|i| (((i + seed * 13) % 97) as f32 - 48.0) * 0.015_625)
                .collect()
        };
        let docs = serde_json::json!({
            "documents": [
                { "key": "doc-a", "vector": make_vec(1), "metadata": { "env": "prod", "tier": 1 } },
                { "key": "doc-b", "vector": make_vec(2), "metadata": { "env": "dev", "tier": 1 } },
                { "key": "doc-c", "vector": make_vec(3), "metadata": { "env": "prod", "tier": 2 } },
                { "key": "doc-d", "vector": make_vec(4), "metadata": { "env": "prod", "tier": 3 } },
            ]
        });
        let upsert_bytes = serde_json::to_vec(&docs).unwrap();
        let upsert_req = Request::builder()
            .method("POST")
            .uri(format!("/v1/namespaces/{ns}/documents"))
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {token}"))
            .body(Body::from(upsert_bytes))
            .unwrap();
        let upsert_resp = app.clone().oneshot(upsert_req).await.unwrap();
        assert_eq!(upsert_resp.status(), 200);

        let query_vec = make_vec(1);
        let filter = serde_json::json!({ "env": "prod" });
        let json_query_bytes = serde_json::to_vec(&serde_json::json!({
            "mode": "vector",
            "vector": query_vec,
            "top_k": 3,
            "filter": filter,
            "include_metadata": true,
            "include_vector": false,
        }))
        .unwrap();
        let query_path = format!("/v1/namespaces/{ns}/query");

        // 1. JSON baseline query (Bearer).
        let json_req = Request::builder()
            .method("POST")
            .uri(&query_path)
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {token}"))
            .body(Body::from(json_query_bytes))
            .unwrap();
        let json_resp = app.clone().oneshot(json_req).await.unwrap();
        assert_eq!(json_resp.status(), 200);
        let json_resp_bytes = to_bytes(json_resp.into_body(), usize::MAX).await.unwrap();
        let baseline: Value = serde_json::from_slice(&json_resp_bytes).unwrap();
        let baseline_hits = baseline["hits"].as_array().expect("hits array");
        assert_eq!(baseline_hits.len(), 3);
        assert_eq!(baseline_hits[0]["key"], "doc-a");
        assert!(baseline_hits.iter().all(|h| h["metadata"]["env"] == "prod"));

        // Build binary payload with 768d vector in binary trailer and filter in JSON metadata.
        let bin_meta = serde_json::to_vec(&serde_json::json!({
            "mode": "vector",
            "top_k": 3,
            "filter": filter,
            "include_metadata": true,
            "include_vector": false,
        }))
        .unwrap();
        let bin_body = encode_binary_query_body(&bin_meta, &query_vec).unwrap();

        // 2. Binary query (Bearer, exact content-type).
        let bin_bearer_req = Request::builder()
            .method("POST")
            .uri(&query_path)
            .header("host", "localhost")
            .header("content-type", NATIVE_BINARY_QUERY_CONTENT_TYPE)
            .header("authorization", format!("Bearer {token}"))
            .body(Body::from(bin_body.clone()))
            .unwrap();
        let bin_bearer_resp = app.clone().oneshot(bin_bearer_req).await.unwrap();
        assert_eq!(bin_bearer_resp.status(), 200);
        let bin_bearer_bytes = to_bytes(bin_bearer_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let bin_bearer_val: Value = serde_json::from_slice(&bin_bearer_bytes).unwrap();
        assert_eq!(bin_bearer_val["hits"], baseline["hits"]);
        assert_eq!(bin_bearer_val["mode"], baseline["mode"]);
        assert_eq!(bin_bearer_val["metric"], baseline["metric"]);

        // 3. Binary query (Bearer, uppercase + media-type parameter).
        let bin_param_req = Request::builder()
            .method("POST")
            .uri(&query_path)
            .header("host", "localhost")
            .header(
                "content-type",
                "  APPLICATION/VND.S3SEARCH.QUERY+BIN ; charset=utf-8 ",
            )
            .header("authorization", format!("Bearer {token}"))
            .body(Body::from(bin_body.clone()))
            .unwrap();
        let bin_param_resp = app.clone().oneshot(bin_param_req).await.unwrap();
        assert_eq!(bin_param_resp.status(), 200);
        let bin_param_bytes = to_bytes(bin_param_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let bin_param_val: Value = serde_json::from_slice(&bin_param_bytes).unwrap();
        assert_eq!(bin_param_val["hits"], baseline["hits"]);

        // 4. Binary query (SigV4 signing raw binary body + content-type).
        let (amz_date, sigv4_auth) = sign_native_sigv4_post(
            &query_path,
            NATIVE_BINARY_QUERY_CONTENT_TYPE,
            &bin_body,
            region,
            access_key,
            secret_key,
        );
        let bin_sigv4_req = Request::builder()
            .method("POST")
            .uri(&query_path)
            .header("host", "localhost")
            .header("content-type", NATIVE_BINARY_QUERY_CONTENT_TYPE)
            .header("x-amz-date", &amz_date)
            .header("authorization", &sigv4_auth)
            .body(Body::from(bin_body.clone()))
            .unwrap();
        let bin_sigv4_resp = app.clone().oneshot(bin_sigv4_req).await.unwrap();
        assert_eq!(bin_sigv4_resp.status(), 200);
        let bin_sigv4_bytes = to_bytes(bin_sigv4_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let bin_sigv4_val: Value = serde_json::from_slice(&bin_sigv4_bytes).unwrap();
        assert_eq!(bin_sigv4_val["hits"], baseline["hits"]);
        assert_eq!(bin_sigv4_val["mode"], baseline["mode"]);
        assert_eq!(bin_sigv4_val["metric"], baseline["metric"]);

        // 5. SigV4 rejects tampered binary body with 403.
        let mut tampered_body = bin_body.clone();
        let last = tampered_body.len() - 1;
        tampered_body[last] ^= 0x01;
        let tampered_req = Request::builder()
            .method("POST")
            .uri(&query_path)
            .header("host", "localhost")
            .header("content-type", NATIVE_BINARY_QUERY_CONTENT_TYPE)
            .header("x-amz-date", &amz_date)
            .header("authorization", &sigv4_auth)
            .body(Body::from(tampered_body))
            .unwrap();
        let tampered_resp = app.clone().oneshot(tampered_req).await.unwrap();
        assert_eq!(tampered_resp.status(), 403);

        // 6. Malformed binary payload over HTTP returns 400 ValidationException.
        let dup_meta = br#"{"top_k":3,"vector":[1.0]}"#;
        let mut dup_payload = Vec::with_capacity(dup_meta.len() + 4);
        dup_payload.extend_from_slice(dup_meta);
        dup_payload.extend_from_slice(&1.0_f32.to_le_bytes());
        let dup_body = build_binary_query_frame_raw(
            BINARY_QUERY_MAGIC,
            dup_meta.len() as u32,
            1,
            &dup_payload,
        );
        let bad_req = Request::builder()
            .method("POST")
            .uri(&query_path)
            .header("host", "localhost")
            .header("content-type", NATIVE_BINARY_QUERY_CONTENT_TYPE)
            .header("authorization", format!("Bearer {token}"))
            .body(Body::from(dup_body))
            .unwrap();
        let bad_resp = app.oneshot(bad_req).await.unwrap();
        assert_eq!(bad_resp.status(), 400);
    }

    #[test]
    fn native_workload_classification_table() {
        let s3qb_unfiltered = encode_binary_query_body(br#"{"top_k":10}"#, &[1.0, 2.0]).unwrap();
        let s3qb_filtered = encode_binary_query_body(
            br#"{"top_k":10,"filter":{"tenant_tag":"alpha"}}"#,
            &[1.0, 2.0],
        )
        .unwrap();
        let s3qb_malformed = build_binary_query_frame_raw(BINARY_QUERY_MAGIC, u32::MAX, 2, b"{}");
        let docs_64 = serde_json::to_vec(&serde_json::json!({
            "documents": (0..64).map(|i| serde_json::json!({"id": format!("k{i}")})).collect::<Vec<_>>()
        }))
        .unwrap();
        let docs_500 = serde_json::to_vec(&serde_json::json!({
            "documents": (0..500).map(|i| serde_json::json!({"id": format!("k{i}")})).collect::<Vec<_>>()
        }))
        .unwrap();
        let keys_16 = serde_json::to_vec(&serde_json::json!({
            "keys": (0..16).map(|i| format!("k{i}")).collect::<Vec<_>>()
        }))
        .unwrap();
        let keys_64 = serde_json::to_vec(&serde_json::json!({
            "keys": (0..64).map(|i| format!("k{i}")).collect::<Vec<_>>()
        }))
        .unwrap();
        let batch_5 = serde_json::to_vec(&serde_json::json!({
            "queries": vec![serde_json::json!({"top_k": 5}); 5]
        }))
        .unwrap();
        let batch_24 = serde_json::to_vec(&serde_json::json!({
            "queries": vec![serde_json::json!({"top_k": 5}); 24]
        }))
        .unwrap();

        struct Case<'a> {
            name: &'static str,
            route: NativeRoute,
            content_type: Option<&'static str>,
            body: &'a [u8],
            expected_label: &'static str,
            expected_units: u64,
        }

        let ns = "ns".to_string();
        let cases = [
            Case {
                name: "json_unfiltered_vector_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"vector":[1.0,2.0],"top_k":10}"#,
                expected_label: "vector_query",
                expected_units: 1,
            },
            Case {
                name: "json_filtered_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"vector":[1.0,2.0],"top_k":10,"filter":{"tag":"a"}}"#,
                expected_label: "filtered_or_hybrid_query",
                expected_units: 4,
            },
            Case {
                name: "json_hybrid_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"mode":"hybrid","vector":[1.0,2.0],"text_query":"hi","top_k":10}"#,
                expected_label: "filtered_or_hybrid_query",
                expected_units: 4,
            },
            Case {
                name: "json_lexical_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"mode":"lexical","text_query":"hi","top_k":10}"#,
                expected_label: "filtered_or_hybrid_query",
                expected_units: 4,
            },
            Case {
                name: "json_faceted_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"vector":[1.0,2.0],"top_k":10,"facets":["tag"]}"#,
                expected_label: "filtered_or_hybrid_query",
                expected_units: 4,
            },
            Case {
                name: "s3qb_unfiltered_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_unfiltered,
                expected_label: "vector_query",
                expected_units: 1,
            },
            Case {
                name: "s3qb_filtered_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_filtered,
                expected_label: "filtered_or_hybrid_query",
                expected_units: 4,
            },
            Case {
                name: "s3qb_malformed_fallback",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_malformed,
                expected_label: "vector_query",
                expected_units: 1,
            },
            Case {
                name: "json_malformed_query_fallback",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: b"{not-json",
                expected_label: "vector_query",
                expected_units: 1,
            },
            Case {
                name: "query_batch_5",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: &batch_5,
                expected_label: "batch_query",
                expected_units: 5,
            },
            Case {
                name: "query_batch_1_filtered",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[{"vector":[1.0],"filter":["tier","Eq","gold"]}]}"#,
                expected_label: "batch_query",
                expected_units: 4,
            },
            Case {
                name: "query_batch_1_hybrid_inferred",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[{"vector":[1.0],"text_query":"hello"}]}"#,
                expected_label: "batch_query",
                expected_units: 4,
            },
            Case {
                name: "query_batch_2_vectors",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[{"vector":[1.0]},{"vector":[0.5]}]}"#,
                expected_label: "batch_query",
                expected_units: 2,
            },
            Case {
                name: "query_batch_5_filtered_capped_at_16",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[{"filter":["a","Eq",1]},{"filter":["a","Eq",2]},{"filter":["a","Eq",3]},{"filter":["a","Eq",4]},{"filter":["a","Eq",5]}]}"#,
                expected_label: "batch_query",
                expected_units: 16,
            },
            Case {
                name: "recall_memories_vector_and_text_always_filtered_or_hybrid",
                route: NativeRoute::RecallMemories(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"query_vector":[1.0],"text_query":"hello"}"#,
                expected_label: "filtered_or_hybrid_query",
                expected_units: 4,
            },
            Case {
                name: "recall_memories_vector_only_always_filtered_or_hybrid",
                route: NativeRoute::RecallMemories(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"query_vector":[1.0]}"#,
                expected_label: "filtered_or_hybrid_query",
                expected_units: 4,
            },
            Case {
                name: "query_batch_capped_at_16",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: &batch_24,
                expected_label: "batch_query",
                expected_units: 16,
            },
            Case {
                name: "upsert_64_docs",
                route: NativeRoute::UpsertDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: &docs_64,
                expected_label: "mutation",
                expected_units: 4,
            },
            Case {
                name: "upsert_500_docs_capped_at_16",
                route: NativeRoute::UpsertDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: &docs_500,
                expected_label: "mutation",
                expected_units: 16,
            },
            Case {
                name: "delete_16_docs_weight_1",
                route: NativeRoute::DeleteDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: &keys_16,
                expected_label: "mutation",
                expected_units: 1,
            },
            Case {
                name: "delete_64_docs_weight_4",
                route: NativeRoute::DeleteDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: &keys_64,
                expected_label: "mutation",
                expected_units: 4,
            },
            Case {
                name: "fetch_documents_point_read",
                route: NativeRoute::FetchDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"keys":["k1"]}"#,
                expected_label: "point_read",
                expected_units: 1,
            },
            Case {
                name: "delete_namespace_admin",
                route: NativeRoute::DeleteNamespace(ns),
                content_type: None,
                body: b"",
                expected_label: "admin",
                expected_units: 1,
            },
        ];

        for case in cases {
            let class = classify_native_workload(&case.route, case.content_type, case.body);
            assert_eq!(class.label(), case.expected_label, "case {}", case.name);
            assert_eq!(class.units(), case.expected_units, "case {}", case.name);
        }
    }

    #[test]
    fn native_workload_classification_all_routes_and_edge_cases() {
        let s3qb_unfiltered = encode_binary_query_body(br#"{"top_k":10}"#, &[1.0, 2.0]).unwrap();
        let s3qb_filtered = encode_binary_query_body(
            br#"{"top_k":10,"filter":{"tenant_tag":"alpha"}}"#,
            &[1.0, 2.0],
        )
        .unwrap();
        let s3qb_hybrid = encode_binary_query_body(
            br#"{"mode":"hybri\u0064","text_query":"hi","top_k":10}"#,
            &[1.0, 2.0],
        )
        .unwrap();
        let s3qb_facets =
            encode_binary_query_body(br#"{"top_k":10,"facets":["tag"]}"#, &[1.0, 2.0]).unwrap();
        let s3qb_empty_facets =
            encode_binary_query_body(br#"{"top_k":10,"facets":[]}"#, &[1.0, 2.0]).unwrap();
        let s3qb_dups =
            encode_binary_query_body(br#"{"mode":"hybrid","vector":[1],"vector":[2]}"#, &[1.0])
                .unwrap();
        let s3qb_bad_magic = build_binary_query_frame_raw(b"NOPE\x01", 2, 1, b"{}\0\0\0\0");
        let s3qb_truncated = build_binary_query_frame_raw(BINARY_QUERY_MAGIC, 100, 1, b"{}");

        let batch_100 = serde_json::to_vec(&serde_json::json!({
            "queries": vec![serde_json::json!({"vector": [1.0]}); 100]
        }))
        .unwrap();
        let docs_1024 = serde_json::to_vec(&serde_json::json!({
            "documents": (0..1024).map(|i| serde_json::json!({"id": format!("d{i}")})).collect::<Vec<_>>()
        }))
        .unwrap();
        let keys_1024 = serde_json::to_vec(&serde_json::json!({
            "keys": (0..1024).map(|i| format!("k{i}")).collect::<Vec<_>>()
        }))
        .unwrap();
        let memories_17 = serde_json::to_vec(&serde_json::json!({
            "memories": vec![serde_json::json!({"id": "m"}); 17]
        }))
        .unwrap();
        let memories_300 = serde_json::to_vec(&serde_json::json!({
            "memories": vec![serde_json::json!({"id": "m"}); 300]
        }))
        .unwrap();
        let ids_17 = serde_json::to_vec(&serde_json::json!({
            "ids": vec!["m"; 17]
        }))
        .unwrap();
        let ids_300 = serde_json::to_vec(&serde_json::json!({
            "ids": vec!["m"; 300]
        }))
        .unwrap();

        struct Case<'a> {
            name: &'static str,
            route: NativeRoute,
            content_type: Option<&'static str>,
            body: &'a [u8],
            expected_class: AdmissionWorkloadClass,
            expected_units: u64,
        }

        let ns = "ns".to_string();
        let cases = [
            // PointRead routes
            Case {
                name: "list_namespaces_point_read",
                route: NativeRoute::ListNamespaces {
                    prefix: None,
                    max_results: 100,
                    next_token: None,
                },
                content_type: None,
                body: b"",
                expected_class: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_namespace_point_read",
                route: NativeRoute::GetNamespace(ns.clone()),
                content_type: None,
                body: b"",
                expected_class: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "hint_cache_warm_point_read",
                route: NativeRoute::HintCacheWarm(ns.clone()),
                content_type: None,
                body: b"",
                expected_class: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "publish_freshness_admin",
                route: NativeRoute::PublishFreshness(ns.clone()),
                content_type: None,
                body: b"",
                expected_class: AdmissionWorkloadClass::Admin,
                expected_units: 1,
            },
            Case {
                name: "fetch_documents_point_read",
                route: NativeRoute::FetchDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"keys":["k1"]}"#,
                expected_class: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "fetch_memories_point_read",
                route: NativeRoute::FetchMemories(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"ids":["m1"]}"#,
                expected_class: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            // QueryNamespace JSON edge cases
            Case {
                name: "json_escaped_lexical_mode",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"mode":"lexic\u0061l","text_query":"hi"}"#,
                expected_class: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            Case {
                name: "json_escaped_hybrid_mode",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"mode":"hybri\u0064","vector":[1.0],"text_query":"hi"}"#,
                expected_class: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            Case {
                name: "json_explicit_vector_mode_ignores_text_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"mode":"vector","vector":[1.0],"text_query":"hi"}"#,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "json_null_mode_with_text_query_is_hybrid",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"mode":null,"vector":[1.0],"text_query":"hi"}"#,
                expected_class: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            Case {
                name: "json_null_text_query_and_null_filter_is_vector",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"vector":[1.0],"filter":null,"text_query":null,"facets":[]}"#,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "json_null_facets_falls_back_to_vector",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"vector":[1.0],"facets":null,"filter":{"tag":"a"}}"#,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "json_empty_body_falls_back_to_vector",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: b"",
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            // QueryNamespace S3QB binary variants
            Case {
                name: "s3qb_unfiltered",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_unfiltered,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "s3qb_filtered",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_filtered,
                expected_class: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            Case {
                name: "s3qb_hybrid_escaped",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_hybrid,
                expected_class: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            Case {
                name: "s3qb_facets",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_facets,
                expected_class: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            Case {
                name: "s3qb_empty_facets",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_empty_facets,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "s3qb_bad_magic_fallback",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_bad_magic,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "s3qb_truncated_fallback",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some(NATIVE_BINARY_QUERY_CONTENT_TYPE),
                body: &s3qb_truncated,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            // RecallMemories
            Case {
                name: "recall_memories",
                route: NativeRoute::RecallMemories(ns.clone()),
                content_type: Some("application/json"),
                body: b"{}",
                expected_class: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            // QueryBatchNamespace
            Case {
                name: "query_batch_empty",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[]}"#,
                expected_class: AdmissionWorkloadClass::BatchQuery(1),
                expected_units: 1,
            },
            Case {
                name: "query_batch_missing_field",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: b"{}",
                expected_class: AdmissionWorkloadClass::BatchQuery(1),
                expected_units: 1,
            },
            Case {
                name: "query_batch_null_fallback",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":null}"#,
                expected_class: AdmissionWorkloadClass::BatchQuery(1),
                expected_units: 1,
            },
            Case {
                name: "query_batch_malformed_fallback",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[{"vector":[1.0]},"#,
                expected_class: AdmissionWorkloadClass::BatchQuery(1),
                expected_units: 1,
            },
            Case {
                name: "query_batch_invalid_element_fallback",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[{"vector":[1.0]},123]}"#,
                expected_class: AdmissionWorkloadClass::BatchQuery(1),
                expected_units: 1,
            },
            Case {
                name: "query_batch_mixed_queries",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[{"vector":[1.0]},{"filter":["a","Eq",1]},{"mode":"lexic\u0061l","text_query":"hi"},{"facets":["tag"]}]}"#,
                expected_class: AdmissionWorkloadClass::BatchQuery(13),
                expected_units: 13,
            },
            Case {
                name: "query_batch_large_100_capped_at_16",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: &batch_100,
                expected_class: AdmissionWorkloadClass::BatchQuery(100),
                expected_units: 16,
            },
            // UpsertDocuments
            Case {
                name: "upsert_documents_empty",
                route: NativeRoute::UpsertDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"documents":[]}"#,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "upsert_documents_missing",
                route: NativeRoute::UpsertDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: b"{}",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "upsert_documents_null_fallback",
                route: NativeRoute::UpsertDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"documents":null}"#,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "upsert_documents_malformed_fallback",
                route: NativeRoute::UpsertDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: b"{bad",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "upsert_documents_large_1024",
                route: NativeRoute::UpsertDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: &docs_1024,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1024 },
                expected_units: 16,
            },
            // DeleteDocuments
            Case {
                name: "delete_documents_empty",
                route: NativeRoute::DeleteDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"keys":[]}"#,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "delete_documents_missing",
                route: NativeRoute::DeleteDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: b"{}",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "delete_documents_null_fallback",
                route: NativeRoute::DeleteDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"keys":null}"#,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "delete_documents_malformed_fallback",
                route: NativeRoute::DeleteDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: b"{bad",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "delete_documents_large_1024",
                route: NativeRoute::DeleteDocuments(ns.clone()),
                content_type: Some("application/json"),
                body: &keys_1024,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1024 },
                expected_units: 16,
            },
            // UpsertMemories
            Case {
                name: "upsert_memories_empty",
                route: NativeRoute::UpsertMemories(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"memories":[]}"#,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "upsert_memories_missing",
                route: NativeRoute::UpsertMemories(ns.clone()),
                content_type: Some("application/json"),
                body: b"{}",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "upsert_memories_null_fallback",
                route: NativeRoute::UpsertMemories(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"memories":null}"#,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "upsert_memories_malformed_fallback",
                route: NativeRoute::UpsertMemories(ns.clone()),
                content_type: Some("application/json"),
                body: b"{bad",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "upsert_memories_17",
                route: NativeRoute::UpsertMemories(ns.clone()),
                content_type: Some("application/json"),
                body: &memories_17,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 17 },
                expected_units: 2,
            },
            Case {
                name: "upsert_memories_300",
                route: NativeRoute::UpsertMemories(ns.clone()),
                content_type: Some("application/json"),
                body: &memories_300,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 300 },
                expected_units: 16,
            },
            // SupersedeMemory
            Case {
                name: "supersede_memory",
                route: NativeRoute::SupersedeMemory(ns.clone()),
                content_type: Some("application/json"),
                body: b"{}",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            // DeleteMemories
            Case {
                name: "delete_memories_empty",
                route: NativeRoute::DeleteMemories(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"ids":[]}"#,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "delete_memories_missing",
                route: NativeRoute::DeleteMemories(ns.clone()),
                content_type: Some("application/json"),
                body: b"{}",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "delete_memories_null_fallback",
                route: NativeRoute::DeleteMemories(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"ids":null}"#,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "delete_memories_malformed_fallback",
                route: NativeRoute::DeleteMemories(ns.clone()),
                content_type: Some("application/json"),
                body: b"{bad",
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "delete_memories_17",
                route: NativeRoute::DeleteMemories(ns.clone()),
                content_type: Some("application/json"),
                body: &ids_17,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 17 },
                expected_units: 2,
            },
            Case {
                name: "delete_memories_300",
                route: NativeRoute::DeleteMemories(ns.clone()),
                content_type: Some("application/json"),
                body: &ids_300,
                expected_class: AdmissionWorkloadClass::Mutation { batch_len: 300 },
                expected_units: 16,
            },
            Case {
                name: "query_duplicate_vector_falls_back_to_vector_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"mode":"hybrid","vector":[1.0],"vector":[2.0]}"#,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_duplicate_query_vector_falls_back_to_vector_query",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"filter":{"k":"v"},"query_vector":[1.0],"query_vector":[2.0]}"#,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_s3qb_duplicate_vector_meta_falls_back",
                route: NativeRoute::QueryNamespace(ns.clone()),
                content_type: Some("application/vnd.s3search.query+bin"),
                body: &s3qb_dups,
                expected_class: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_batch_duplicate_vector_falls_back_to_one",
                route: NativeRoute::QueryBatchNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: br#"{"queries":[{"mode":"hybrid","vector":[1],"vector":[2]}]}"#,
                expected_class: AdmissionWorkloadClass::BatchQuery(1),
                expected_units: 1,
            },
            // Admin routes
            Case {
                name: "create_namespace_admin",
                route: NativeRoute::CreateNamespace(ns.clone()),
                content_type: Some("application/json"),
                body: b"{}",
                expected_class: AdmissionWorkloadClass::Admin,
                expected_units: 1,
            },
            Case {
                name: "delete_namespace_admin",
                route: NativeRoute::DeleteNamespace(ns),
                content_type: None,
                body: b"",
                expected_class: AdmissionWorkloadClass::Admin,
                expected_units: 1,
            },
        ];

        for case in cases {
            let class = classify_native_workload(&case.route, case.content_type, case.body);
            assert_eq!(class, case.expected_class, "case {}", case.name);
            assert_eq!(class.units(), case.expected_units, "case {}", case.name);
        }
    }

    #[tokio::test]
    async fn native_http_admission_accounting_reconciles_refund_extra_work_and_disabled_bypass() {
        use axum::http::Request;
        use std::sync::Arc;
        use std::time::Duration;
        use tower::ServiceExt;

        #[derive(Default)]
        struct ZeroClock;
        impl crate::admission::AdmissionClock for ZeroClock {
            fn now(&self) -> Duration {
                Duration::ZERO
            }
        }

        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::new());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blob = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(crate::engine::Engine::new(metadata, blob));
        let plain_api = Arc::new(
            Api::new(
                engine.clone(),
                catalog.clone(),
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "native-test".into(),
                },
            )
            .unwrap(),
        );
        let tok_secret = "s3s_live_crednative_secretvalue0001".to_string();
        let verifier = Arc::new(
            SigV4Verifier::for_directory("us-east-1".into())
                .unwrap()
                .with_bearer_credentials(vec![crate::api::auth::BearerCredential::new(
                    "crednative".into(),
                    tok_secret.clone(),
                    "tenant_native".into(),
                )])
                .unwrap(),
        );

        // 1. Disabled admission bypasses reconcile metrics and accounting completely.
        let plain_router = super::router(plain_api.clone(), verifier.clone());
        let plain_req = Request::builder()
            .method("GET")
            .uri("/v1/namespaces")
            .header("authorization", format!("Bearer {tok_secret}"))
            .body(Body::empty())
            .unwrap();
        let plain_resp = plain_router.oneshot(plain_req).await.unwrap();
        assert_eq!(plain_resp.status(), 200);
        let plain_prom = String::from_utf8(plain_api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(plain_prom.contains("s3search_admission_enforced 0"));
        assert!(plain_prom.contains(r#"s3search_admission_reconcile_total{outcome="exact"} 0"#));
        assert!(plain_prom.contains(r#"s3search_admission_reconcile_total{outcome="refund"} 0"#));

        // 2. Enabled admission reconciles native HTTP routes (refund on over-estimated 404/empty query
        //    and extra work charge via ACTIVE_WORK_ACCOUNTING task-local).
        let proc_id = uuid::Uuid::new_v4().to_string();
        let admission = Arc::new(
            crate::admission::LocalAdmission::new(
                crate::admission::AdmissionConfig {
                    cell: "cell_n".into(),
                    process: proc_id.clone(),
                    tenants: vec!["tenant_native".into()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(ZeroClock),
            )
            .unwrap(),
        );
        let attempt = admission
            .begin_refresh("tenant_native", crate::policy::BudgetClass::Query)
            .unwrap();
        let mut limits = crate::policy::Limits::development();
        limits.max_concurrency = 4;
        limits.budgets[crate::policy::BudgetClass::Query.index()].burst = 20;
        limits.budgets[crate::policy::BudgetClass::Query.index()].max_grant_units = 20;
        admission
            .install(
                &attempt,
                crate::policy::AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "tenant_native".into(),
                    cell: "cell_n".into(),
                    process: proc_id,
                    budget: crate::policy::BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 20,
                    concurrency: 4,
                    policy: crate::policy::EffectivePolicy {
                        tenant: "tenant_native".into(),
                        revision: 1,
                        tier: crate::policy::TierRef {
                            tenant: None,
                            id: "std".into(),
                            version: 1,
                        },
                        status: crate::policy::TenantStatus::Active,
                        limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();

        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "native-test".into(),
                },
            )
            .unwrap()
            .with_admission(admission.clone()),
        );
        let router = super::router(api.clone(), verifier);
        // Filtered query (estimates 4 units) on missing namespace fails 404 -> reconciles to 1 (refund 3).
        let query_req = Request::builder()
            .method("POST")
            .uri("/v1/namespaces/missing-ns/query")
            .header("authorization", format!("Bearer {tok_secret}"))
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"vector":[1.0,0.0],"top_k":10,"filter":{"tag":"a"}}"#,
            ))
            .unwrap();
        let query_resp = router.oneshot(query_req).await.unwrap();
        assert_eq!(query_resp.status(), 404);
        assert_eq!(
            admission
                .remaining_units("tenant_native", crate::policy::BudgetClass::Query)
                .unwrap(),
            Some(19)
        );
        let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(prom.contains(r#"s3search_admission_reconcile_total{outcome="refund"} 1"#));
        assert!(prom.contains(r#"s3search_admission_reconcile_units_total{kind="refunded"} 3"#));

        // Direct guard + ACTIVE_WORK_ACCOUNTING verifies overrun + cancellation cleanup.
        let permit = admission
            .admit_estimated(
                "tenant_native",
                Some("cred_native"),
                crate::policy::BudgetClass::Query,
                2,
            )
            .unwrap();
        let guard = crate::api::AdmissionReconcileGuard::new(permit, api.metrics());
        crate::api::ACTIVE_WORK_ACCOUNTING
            .scope(guard.work_handle(), async {
                crate::api::charge_active_request_work(2);
            })
            .await;
        // 2 primary + 2 extra = 4 -> 2 overrun debited.
        guard.finish(2);
        assert_eq!(
            admission
                .remaining_units("tenant_native", crate::policy::BudgetClass::Query)
                .unwrap(),
            Some(15)
        );
        let cancel_permit = admission
            .admit_estimated(
                "tenant_native",
                Some("cred_native"),
                crate::policy::BudgetClass::Query,
                3,
            )
            .unwrap();
        let cancel_guard = crate::api::AdmissionReconcileGuard::new(cancel_permit, api.metrics());
        drop(cancel_guard);
        let prom_after = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(
            prom_after.contains(
                r#"s3search_admission_reconcile_total{outcome="cancelled_unreconciled"} 1"#
            )
        );
        assert_eq!(admission.snapshot().unwrap().active_requests, 0);
    }

    #[tokio::test]
    async fn corrupt_error_keeps_external_500_opaque_and_allowlists_internal_reason() {
        assert_eq!(
            classify_internal_error_reason(&Error::Corrupt(
                "record page length disagrees with manifest".into()
            )),
            Some("record_page_length_mismatch")
        );
        assert_eq!(
            classify_internal_error_reason(&Error::Corrupt("packed vector page scope".into())),
            Some("packed_page_scope")
        );
        assert_eq!(
            classify_internal_error_reason(&Error::Corrupt(
                "duplicate compact candidate key".into()
            )),
            Some("duplicate_compact_candidate_key")
        );
        assert_eq!(
            classify_internal_error_reason(&Error::Corrupt(
                "corrupt posting filter index: secret=do-not-leak".into()
            )),
            Some("corrupt_posting_filter_index")
        );
        for (input, expected) in [
            (
                "compact candidate disagrees with canonical record",
                "compact_candidate_canonical_mismatch",
            ),
            (
                "duplicate compact candidate sequence",
                "duplicate_compact_candidate_sequence",
            ),
            (
                "compact candidate ordinal disagrees with verified rerank row",
                "compact_candidate_ordinal_mismatch",
            ),
            (
                "winner metadata response length mismatch",
                "winner_metadata_length_mismatch",
            ),
            (
                "decoded posting filter cluster layout disagrees with directory",
                "posting_filter_dir_layout_mismatch",
            ),
            (
                "object length or checksum mismatch",
                "object_length_or_checksum_mismatch",
            ),
            ("corrupt cached rerank text", "corrupt_cached_rerank_text"),
            (
                "duplicate canonical sequence across pages",
                "duplicate_canonical_sequence_pages",
            ),
            (
                "checkpoint bad secret=do-not-leak",
                "checkpoint_format_corrupt",
            ),
            (
                "envelope range descriptor header length 99 out of bounds",
                "envelope_range_descriptor_corrupt",
            ),
            (
                "compacted checkpoint identity mismatch: base=1",
                "compacted_checkpoint_identity_mismatch",
            ),
            ("invalid WAL header secret=x", "wal_format_corrupt"),
            ("WAL sequence mismatch", "wal_format_corrupt"),
            ("invalid record key=doc42", "format_invalid_corrupt"),
            ("truncated frame payload", "format_truncated_corrupt"),
        ] {
            let reason = classify_internal_error_reason(&Error::Corrupt(input.into()));
            assert_eq!(reason, Some(expected), "case={input}");
            assert!(!reason.unwrap().contains("secret"));
            assert!(!reason.unwrap().contains("doc42"));
        }
        let secret_msg = "secret=sk-test-123 user@example.com key=doc42";
        let fallback = classify_internal_error_reason(&Error::Corrupt(secret_msg.into()));
        assert_eq!(fallback, Some("corrupt_unspecified"));
        assert!(!fallback.unwrap().contains("sk-test-123"));
        assert!(!fallback.unwrap().contains("example.com"));
        assert!(!fallback.unwrap().contains("doc42"));

        let resp = native_error_response(
            Error::Corrupt(secret_msg.into()),
            "req-corrupt-1".into(),
            false,
        );
        assert_eq!(resp.status, 500);
        let body = String::from_utf8(resp.body.to_vec()).unwrap();
        assert_eq!(
            body,
            r#"{"message":"Committed state could not be verified"}"#
        );
        assert!(!body.contains("sk-test-123"));
    }

    #[tokio::test]
    async fn native_http_wfq_reclaims_quiet_tenant_slot_while_throttling_noisy_tenant() {
        use crate::admission::{
            AdmissionConfig, LocalAdmission, LocalStaticPolicyConfig, WfqConfig,
        };
        use crate::api::auth::{BearerCredential, BearerRole, SigV4Verifier};
        use crate::catalog::MemoryCatalog;
        use crate::engine::Engine;
        use crate::metadata::memory::MemoryMetadata;
        use crate::storage::ObjectStoreBlob;
        use object_store::memory::InMemory;
        use std::time::Duration;
        use tower::ServiceExt;

        let metadata = Arc::new(MemoryMetadata::new());
        let engine = Arc::new(Engine::new(
            metadata.clone(),
            Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
        ));
        let catalog = Arc::new(MemoryCatalog::new(metadata));
        let policy = LocalStaticPolicyConfig {
            tenant_foreground_concurrency: 3,
            default_reserved_concurrency: 1,
            ..LocalStaticPolicyConfig::default()
        };
        struct FixedZeroClock;
        impl crate::admission::AdmissionClock for FixedZeroClock {
            fn now(&self) -> Duration {
                Duration::ZERO
            }
        }
        let admission = Arc::new(
            LocalAdmission::new(
                AdmissionConfig {
                    cell: "cell-wfq".into(),
                    process: uuid::Uuid::new_v4().to_string(),
                    tenants: vec!["noisy".into(), "quiet".into()],
                    tenant_foreground_concurrency: 3,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 1,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(FixedZeroClock),
            )
            .unwrap()
            .with_wfq(WfqConfig {
                shared_foreground_concurrency: 3,
                default_reserved_concurrency: 1,
                reclaim_hold: Duration::from_millis(100),
                shared_excess_units_per_window: 0,
                shared_excess_burst: 0,
            })
            .unwrap(),
        );
        admission
            .mark_tenants_local_static(&["noisy".into(), "quiet".into()])
            .unwrap();
        admission
            .sync_tenants_with_local_policy(["noisy".into(), "quiet".into()], &policy)
            .unwrap();

        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "wfq-test".into(),
                },
            )
            .unwrap()
            .with_admission(admission.clone()),
        );
        let noisy_tok = "s3s_live_toknoisy_synthetic-noisy-secret-1234";
        let quiet_tok = "s3s_live_tokquiet_synthetic-quiet-secret-1234";
        let verifier = Arc::new(
            SigV4Verifier::for_directory("us-east-1".into())
                .unwrap()
                .with_bearer_credentials(vec![
                    BearerCredential {
                        id: "toknoisy".into(),
                        token: noisy_tok.into(),
                        secret_sha256_hex: None,
                        tenant: "noisy".into(),
                        role: BearerRole::Admin,
                        actions: None,
                        namespaces: vec![],
                        namespace_prefixes: vec![],
                        expires_at_ms: None,
                    },
                    BearerCredential {
                        id: "tokquiet".into(),
                        token: quiet_tok.into(),
                        secret_sha256_hex: None,
                        tenant: "quiet".into(),
                        role: BearerRole::Admin,
                        actions: None,
                        namespaces: vec![],
                        namespace_prefixes: vec![],
                        expires_at_ms: None,
                    },
                ])
                .unwrap(),
        );
        let router = router(api.clone(), verifier);

        // Hold noisy at shared capacity (1 reserved + 1 borrowed = 2, leaving quiet's 1 reserved slot).
        let n1 = admission
            .admit_estimated(
                "noisy",
                Some("toknoisy"),
                crate::policy::BudgetClass::Query,
                1,
            )
            .unwrap();
        let n2 = admission
            .admit_estimated(
                "noisy",
                Some("toknoisy"),
                crate::policy::BudgetClass::Query,
                1,
            )
            .unwrap();
        let n3 = admission
            .admit_estimated(
                "noisy",
                Some("toknoisy"),
                crate::policy::BudgetClass::Query,
                1,
            )
            .unwrap();
        assert_eq!(admission.wfq_snapshot().unwrap().borrow_admissions, 2);

        // Next noisy request is rejected synchronously with 429 + retry-after.
        let noisy_req = Request::builder()
            .method("POST")
            .uri("/v1/namespaces/missing-ns/query")
            .header("authorization", format!("Bearer {noisy_tok}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"vector":[1.0,0.0],"top_k":10}"#))
            .unwrap();
        let noisy_resp = router.clone().oneshot(noisy_req).await.unwrap();
        assert_eq!(noisy_resp.status(), 429);
        assert!(noisy_resp.headers().contains_key("retry-after"));

        // Quiet tenant requests reclaim: first triggers reclaim_requested_at at saturation (429),
        // then after releasing one borrowed noisy slot, quiet reclaims cleanly (404, not 429) while
        // a competing noisy admission is still denied (`TenantConcurrency`).
        let quiet_req1 = Request::builder()
            .method("POST")
            .uri("/v1/namespaces/missing-ns/query")
            .header("authorization", format!("Bearer {quiet_tok}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"vector":[1.0,0.0],"top_k":10}"#))
            .unwrap();
        let quiet_resp1 = router.clone().oneshot(quiet_req1).await.unwrap();
        assert_eq!(quiet_resp1.status(), 429);
        assert!(quiet_resp1.headers().contains_key("retry-after"));
        drop(n3);

        // Competing noisy attempt while quiet's reclaim hold is active must be rejected.
        let noisy_compete_req = Request::builder()
            .method("POST")
            .uri("/v1/namespaces/missing-ns/query")
            .header("authorization", format!("Bearer {noisy_tok}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"vector":[1.0,0.0],"top_k":10}"#))
            .unwrap();
        let noisy_compete_resp = router.clone().oneshot(noisy_compete_req).await.unwrap();
        assert_eq!(noisy_compete_resp.status(), 429);

        let quiet_req2 = Request::builder()
            .method("POST")
            .uri("/v1/namespaces/missing-ns/query")
            .header("authorization", format!("Bearer {quiet_tok}"))
            .header("content-type", "application/json")
            .body(Body::from(r#"{"vector":[1.0,0.0],"top_k":10}"#))
            .unwrap();
        let quiet_resp = router.oneshot(quiet_req2).await.unwrap();
        assert_eq!(quiet_resp.status(), 404);
        assert_eq!(admission.wfq_snapshot().unwrap().reclaim_admissions, 1);
        let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(prom.contains(r#"s3search_admission_wfq_events_total{event="reclaim"} 1"#));
        drop(n2);
        drop(n1);
    }
}
