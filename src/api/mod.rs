//! Restricted S3 Vectors REST/JSON profile; authentication belongs to the caller.
pub mod auth;
pub mod directory;
mod fifo_put_trace;
pub(crate) mod group_commit;
pub mod http;
pub mod memory;
pub mod native;
pub mod native_http;
pub mod reader_affinity;
pub use directory::{TenantDirectoryCursor, TenantDirectoryPage, TenantRoster};
pub use memory::MemoryApi;
pub use native::NativeApi;
pub use reader_affinity::{
    AffinityKey, ReaderAffinityConfig, ReaderAffinityMetrics, ReaderLease, ReaderNodeSnapshot,
    ReaderNodeSpec, ReaderPool, ReaderRoutingMode, RoutingDecision,
};
pub mod resolver;
pub use resolver::{
    CachedTenantResolver, LookupError, LookupResult, TenantContext, TenantResolver,
};
mod s3vectors;
mod sharded;
mod write_admission;
pub mod writer_routes;
use crate::{
    Error,
    catalog::{Catalog, CatalogError, IndexRecord},
    engine::{Engine, Principal},
    model::{IndexId, MAX_BATCH_BYTES, Mutation, Snapshot, WriterToken},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use bytes::Bytes;
use hmac::{Hmac, KeyInit, Mac};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    borrow::Borrow,
    collections::{HashMap, HashSet, VecDeque},
    fmt,
    hash::{Hash, Hasher},
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
pub(crate) use write_admission::{DEFAULT_INDEX_WRITE_WAIT_MS, MAX_INDEX_WRITE_WAIT_MS};
pub use writer_routes::{
    PlacementAssignment, PlacementSnapshot, PlacementSource, PlacementUpdate, RouteAuthority,
    WriterMtlsConfig, WriterRoutes,
};
use zeroize::Zeroizing;

pub(super) const PAGE_TTL: Duration = Duration::from_secs(60);
// The token deadline starts before selecting its cut. Compaction can retire
// that cut immediately afterwards; account for the supported 30s clock skew.
const _: () = assert!(PAGE_TTL.as_millis() + 30_000 < s3v_proto::RECLAIM_GRACE_MS as u128);
pub(super) const MAX_PAGE_TOKEN_BYTES: usize = 4096;
const MAX_PAGE_TOKEN_UNCOMPRESSED_BYTES: usize = 256 * 1024;
pub const MAX_PUT_VECTORS_COUNT: usize = 500;
pub const MAX_DELETE_VECTORS_COUNT: usize = 500;
pub const MAX_PUT_VECTORS_BODY_BYTES: usize = 20 * 1024 * 1024;
const MAX_CACHED_INDEX_RECORDS: usize = 1024;
pub(super) const INDEX_RECORD_CACHE_TTL: Duration = Duration::from_secs(30);
const MAX_CACHED_GLOBAL_TREES: usize = 256;
const GLOBAL_TREE_CACHE_TTL: Duration = Duration::from_secs(60);
const BG_REFRESH_CONCURRENCY: usize = 16;
type HmacSha256 = Hmac<Sha256>;
type GlobalTreeCacheValue = (
    tokio::time::Instant,
    Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
);
type GlobalTreeInflightMap =
    std::sync::Mutex<HashMap<GlobalTreeKey, std::sync::Weak<tokio::sync::Mutex<()>>>>;

trait IndexKeyRef {
    fn parts(&self) -> (&str, &str, &str);
}

impl PartialEq for dyn IndexKeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for dyn IndexKeyRef + '_ {}

impl Hash for dyn IndexKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct IndexCacheKey(String, String, String);

impl Hash for IndexCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl IndexKeyRef for IndexCacheKey {
    fn parts(&self) -> (&str, &str, &str) {
        (&self.0, &self.1, &self.2)
    }
}

impl IndexKeyRef for (&str, &str, &str) {
    fn parts(&self) -> (&str, &str, &str) {
        *self
    }
}

impl<'a> Borrow<dyn IndexKeyRef + 'a> for IndexCacheKey {
    fn borrow(&self) -> &(dyn IndexKeyRef + 'a) {
        self
    }
}

#[derive(Default)]
struct IndexRecordCache {
    records: HashMap<IndexCacheKey, (tokio::time::Instant, Arc<IndexRecord>)>,
    order: VecDeque<IndexCacheKey>,
}

impl IndexRecordCache {
    fn get(
        &self,
        key: &(&str, &str, &str),
        now: tokio::time::Instant,
    ) -> Option<(Arc<IndexRecord>, bool)> {
        let key_ref: &dyn IndexKeyRef = key;
        self.records.get(key_ref).and_then(|(cached_at, record)| {
            let age = now.saturating_duration_since(*cached_at);
            if age < INDEX_RECORD_CACHE_TTL {
                Some((record.clone(), age >= INDEX_RECORD_CACHE_TTL / 2))
            } else {
                None
            }
        })
    }

    fn insert(&mut self, key: IndexCacheKey, record: Arc<IndexRecord>, now: tokio::time::Instant) {
        if let Some(existing) = self.records.get_mut(&key) {
            *existing = (now, record);
            return;
        }
        self.records.retain(|_, (cached_at, _)| {
            now.saturating_duration_since(*cached_at) < INDEX_RECORD_CACHE_TTL
        });
        while self.records.len() >= MAX_CACHED_INDEX_RECORDS {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.records.remove(&oldest);
        }
        self.order.retain(|entry| self.records.contains_key(entry));
        self.order.push_back(key.clone());
        self.records.insert(key, (now, record));
    }

    fn invalidate(&mut self, tenant: &str, bucket: &str, name: &str) -> Option<Arc<IndexRecord>> {
        let key = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &key;
        let removed = self.records.remove(key_ref).map(|(_, record)| record);
        if removed.is_some() {
            self.order.retain(|entry| entry.parts() != key);
        }
        removed
    }

    fn invalidate_bucket(&mut self, tenant: &str, bucket: &str) -> Vec<Arc<IndexRecord>> {
        let mut removed = Vec::new();
        self.records.retain(|key, (_, record)| {
            if key.0 == tenant && key.1 == bucket {
                removed.push(record.clone());
                false
            } else {
                true
            }
        });
        self.order
            .retain(|key| !(key.0 == tenant && key.1 == bucket));
        removed
    }

    fn invalidate_tenant(&mut self, tenant: &str) {
        self.records.retain(|key, _| key.0 != tenant);
        self.order.retain(|key| key.0 != tenant);
    }
}

trait GlobalTreeKeyRef {
    fn parts(&self) -> (&str, &str);
}

impl PartialEq for dyn GlobalTreeKeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for dyn GlobalTreeKeyRef + '_ {}

impl Hash for dyn GlobalTreeKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GlobalTreeKey(String, String);

impl Hash for GlobalTreeKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl GlobalTreeKeyRef for GlobalTreeKey {
    fn parts(&self) -> (&str, &str) {
        (&self.0, &self.1)
    }
}

impl GlobalTreeKeyRef for (&str, &str) {
    fn parts(&self) -> (&str, &str) {
        *self
    }
}

impl<'a> Borrow<dyn GlobalTreeKeyRef + 'a> for GlobalTreeKey {
    fn borrow(&self) -> &(dyn GlobalTreeKeyRef + 'a) {
        self
    }
}

#[derive(Default)]
struct GlobalTreeCache {
    entries: HashMap<GlobalTreeKey, GlobalTreeCacheValue>,
}

impl GlobalTreeCache {
    fn get(
        &self,
        key: &(&str, &str),
        now: tokio::time::Instant,
    ) -> Option<(Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>, bool)> {
        let key_ref: &dyn GlobalTreeKeyRef = key;
        self.entries.get(key_ref).and_then(|(cached_at, tree)| {
            let age = now.saturating_duration_since(*cached_at);
            if age < GLOBAL_TREE_CACHE_TTL {
                Some((tree.clone(), age >= GLOBAL_TREE_CACHE_TTL / 2))
            } else {
                None
            }
        })
    }

    fn insert(
        &mut self,
        key: GlobalTreeKey,
        tree: Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
        now: tokio::time::Instant,
    ) {
        if let Some(existing) = self.entries.get_mut(&key) {
            *existing = (now, tree);
            return;
        }
        self.entries.retain(|_, (cached_at, _)| {
            now.saturating_duration_since(*cached_at) < GLOBAL_TREE_CACHE_TTL
        });
        while self.entries.len() >= MAX_CACHED_GLOBAL_TREES {
            let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (cached_at, _))| *cached_at)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.entries.remove(&oldest_key);
        }
        self.entries.insert(key, (now, tree));
    }

    fn invalidate(&mut self, tenant: &str, logical_index: &str) {
        let key = (tenant, logical_index);
        let key_ref: &dyn GlobalTreeKeyRef = &key;
        self.entries.remove(key_ref);
    }

    fn invalidate_tenant(&mut self, tenant: &str) {
        self.entries.retain(|key, _| key.0 != tenant);
    }
}

struct BgInflightGuard<K: Eq + Hash> {
    inflight: Arc<std::sync::Mutex<HashSet<K>>>,
    key: Option<K>,
    _permit: OwnedSemaphorePermit,
}

impl<K: Eq + Hash> Drop for BgInflightGuard<K> {
    fn drop(&mut self) {
        if let Some(key) = self.key.take()
            && let Ok(mut guard) = self.inflight.lock()
        {
            guard.remove(&key);
        }
    }
}

fn acquire_flight_gate<K, Q>(
    inflight: &std::sync::Mutex<HashMap<K, std::sync::Weak<tokio::sync::Mutex<()>>>>,
    key_ref: &Q,
    make_key: impl FnOnce() -> K,
) -> Arc<tokio::sync::Mutex<()>>
where
    K: Eq + Hash + Borrow<Q>,
    Q: Eq + Hash + ?Sized,
{
    let mut map = inflight.lock().expect("inflight lock");
    map.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = map.get(key_ref).and_then(std::sync::Weak::upgrade) {
        return existing;
    }
    let gate = Arc::new(tokio::sync::Mutex::new(()));
    map.insert(make_key(), Arc::downgrade(&gate));
    gate
}

pub struct ApiConfig {
    pub region: String,
    pub account_id: String,
    pub writer_owner: String,
}
pub struct ApiResponse {
    pub status: u16,
    pub body: Value,
    pub error_code: Option<&'static str>,
    pub request_id: String,
    pub resource_id: Option<String>,
    pub retry_after_ms: Option<u64>,
}
pub struct Api {
    writer_routes: Option<Arc<WriterRoutes>>,
    cell_placement: Option<Arc<crate::cell_placement::CellPlacementFence>>,
    pub(super) admission: Option<Arc<crate::admission::LocalAdmission>>,
    pub(super) engine: Arc<Engine>,
    pub(super) catalog: Arc<dyn Catalog>,
    index_cache: Arc<RwLock<IndexRecordCache>>,
    index_cache_epoch: Arc<AtomicU64>,
    index_cache_inflight:
        std::sync::Mutex<HashMap<IndexCacheKey, std::sync::Weak<tokio::sync::Mutex<()>>>>,
    index_cache_bg_inflight: Arc<std::sync::Mutex<HashSet<IndexCacheKey>>>,
    index_cache_bg_sem: Arc<Semaphore>,
    pub(super) strong_index_verify_coalescer:
        crate::engine::LinearizableKeyCoalescer<(String, String, String), IndexRecord>,
    global_tree_cache: Arc<RwLock<GlobalTreeCache>>,
    global_tree_epoch: Arc<AtomicU64>,
    global_tree_inflight: GlobalTreeInflightMap,
    global_tree_bg_inflight: Arc<std::sync::Mutex<HashSet<GlobalTreeKey>>>,
    global_tree_bg_sem: Arc<Semaphore>,
    pub(super) config: ApiConfig,
    operations: Semaphore,
    writes: write_admission::WriteAdmission,
    group_queue: Option<group_commit::GroupQueue>,
    usage_meter: Option<Arc<crate::metering::UsageMeter>>,
    pub(super) default_index_shards: usize,
    pub(super) global_tree_shard_probes: usize,
    page_token_key: Zeroizing<[u8; 32]>,
    clock_epoch_ms: u64,
    clock_start: tokio::time::Instant,
}
fn is_false(value: &bool) -> bool {
    !*value
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PageTokenPayload {
    pub(super) v: u8,
    pub(super) t: String,
    pub(super) i: String,
    pub(super) d: bool,
    pub(super) m: bool,
    pub(super) r: usize,
    pub(super) e: u64,
    pub(super) k: String,
    pub(super) c: Snapshot,
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) sharded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) segment_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) segment_index: Option<u32>,
}

#[derive(Debug, Clone)]
pub(super) struct Failure {
    pub(super) status: u16,
    pub(super) code: &'static str,
    pub(super) message: &'static str,
}
pub(super) type ApiResult<T> = std::result::Result<T, Failure>;
pub(super) fn invalid(message: &'static str) -> Failure {
    Failure {
        status: 400,
        code: "ValidationException",
        message,
    }
}
pub(super) fn unavailable() -> Failure {
    Failure {
        status: 503,
        code: "ServiceUnavailableException",
        message: "Service temporarily unavailable",
    }
}

fn report_read_unavailable(
    operation: &str,
    request_id: &str,
    stage: &'static str,
    reason: &'static str,
) {
    if matches!(operation, "GetVectors" | "QueryVectors") {
        crate::observability::emit_operational_log(
            "warn",
            "read_unavailable",
            "read request unavailable",
            json!({
                "operation": operation,
                "request_id": request_id,
                "stage": stage,
                "reason": reason,
            }),
        );
    }
}

pub(super) fn read_failure(
    operation: &str,
    request_id: &str,
    stage: &'static str,
    error: Error,
) -> Failure {
    let reason = match &error {
        Error::Capacity(reason) => crate::metrics::capacity_resource(reason),
        Error::LeaseExpired => "lease_expired",
        Error::ObjectStorage { .. } => "object_storage",
        _ => "dependency",
    };
    let failure = Failure::from(error);
    if failure.status == 503 {
        report_read_unavailable(operation, request_id, stage, reason);
    }
    failure
}

pub(super) fn read_catalog_failure(
    operation: &str,
    request_id: &str,
    stage: &'static str,
    failure: Failure,
) -> Failure {
    if failure.status == 503 {
        report_read_unavailable(operation, request_id, stage, "catalog_dependency");
    }
    failure
}

fn write_failure(engine: &Engine, stage: &'static str, error: Error) -> Failure {
    // Capture the first integrity failure per process without logging
    // request data or turning error strings into metric labels.
    if let Error::Corrupt(reason) = &error {
        static FIRST_INTEGRITY_ERROR: std::sync::Once = std::sync::Once::new();
        FIRST_INTEGRITY_ERROR.call_once(|| {
            crate::observability::emit_operational_log(
                "error",
                "write_integrity_error",
                "integrity verification failed during write",
                serde_json::json!({
                    "stage": stage,
                    "reason_sha256": crate::engine::hex_digest(reason.as_bytes()),
                }),
            );
        });
    }
    if matches!(
        error,
        Error::Capacity(_)
            | Error::LeaseExpired
            | Error::Dependency(_)
            | Error::ObjectStorage { .. }
    ) {
        engine
            .metrics()
            .observe_api_write_unavailable(stage, Some(&error));
    }
    #[cfg(feature = "lexical-search")]
    if matches!(error, Error::TextIndex { .. }) {
        engine
            .metrics()
            .observe_api_write_unavailable(stage, Some(&error));
    }
    error.into()
}

fn write_rejection(engine: &Engine, reason: &'static str) -> Failure {
    engine.metrics().observe_index_write_rejection(reason);
    Failure {
        status: 429,
        code: "TooManyRequestsException",
        message: "Too many concurrent writes to this index",
    }
}
impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        match error {
            Error::Invalid(_) => invalid("Invalid vector request"),
            Error::Unsupported(message) => Self {
                status: 501,
                code: "NotImplementedException",
                message,
            },
            Error::QuotaExceeded(_) => Self {
                status: 400,
                code: "ServiceQuotaExceededException",
                message: "Durable quota exceeded",
            },
            Error::PolicyDenied => Self {
                status: 403,
                code: "AccessDeniedException",
                message: "Tenant policy denies this mutation",
            },
            Error::RecoveryProtected => Self {
                status: 409,
                code: "ConflictException",
                message: "Resource is retained by a recovery point",
            },
            Error::Unauthorized => Self {
                status: 403,
                code: "AccessDeniedException",
                message: "Access denied",
            },
            Error::NotFound => Self {
                status: 404,
                code: "NotFoundException",
                message: "Resource not found",
            },
            Error::AlreadyExists
            | Error::IdempotencyConflict
            | Error::GenerationConflict
            | Error::Fenced => Self {
                status: 409,
                code: "ConflictException",
                message: "Resource or writer conflict",
            },
            Error::UnknownOutcome => Self {
                status: 408,
                code: "RequestTimeoutException",
                message: "Request outcome unknown; reconcile current state before retrying",
            },
            Error::LeaseExpired
            | Error::Dependency(_)
            | Error::ObjectStorage { .. }
            | Error::Capacity(_) => unavailable(),
            #[cfg(feature = "lexical-search")]
            Error::TextIndex { .. } => unavailable(),
            Error::Corrupt(_) | Error::Json(_) => Self {
                status: 500,
                code: "InternalServerException",
                message: "Committed state could not be verified",
            },
        }
    }
}
impl From<CatalogError> for Failure {
    fn from(error: CatalogError) -> Self {
        match error {
            CatalogError::Invalid(_) | CatalogError::StalePage | CatalogError::Unsupported => {
                invalid("Invalid or unsupported catalog request or pagination token")
            }
            CatalogError::NotFound => Self {
                status: 404,
                code: "NotFoundException",
                message: "Resource not found",
            },
            CatalogError::Conflict => Self {
                status: 409,
                code: "ConflictException",
                message: "Resource already exists or conflicts",
            },
            CatalogError::PolicyDenied => Self {
                status: 403,
                code: "AccessDeniedException",
                message: "Tenant policy denies catalog growth",
            },
            CatalogError::QuotaExceeded(_) => Self {
                status: 400,
                code: "ServiceQuotaExceededException",
                message: "Durable catalog quota exceeded",
            },
            CatalogError::Capacity => Self {
                status: 400,
                code: "ServiceQuotaExceededException",
                message: "Catalog capacity exceeded",
            },
            CatalogError::UnknownOutcome => Self {
                status: 408,
                code: "RequestTimeoutException",
                message: "Catalog write outcome unknown; reconcile resource incarnation",
            },
            CatalogError::Dependency(_) => unavailable(),
            CatalogError::Corrupt => Self {
                status: 500,
                code: "InternalServerException",
                message: "Catalog state could not be verified",
            },
        }
    }
}
impl Api {
    pub fn with_admission(mut self, admission: Arc<crate::admission::LocalAdmission>) -> Self {
        self.metrics().set_admission_enforced(true);
        self.admission = Some(admission);
        self
    }
    /// Admission is local and occurs only after transport authentication. The permit spans dispatch.
    pub async fn dispatch_authenticated(
        &self,
        principal: &Principal,
        credential: &str,
        operation: &str,
        body: &[u8],
        guard: Option<&str>,
    ) -> ApiResponse {
        self.dispatch_authenticated_with_id(
            principal,
            credential,
            operation,
            body,
            guard,
            None,
            uuid::Uuid::new_v4().to_string(),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_authenticated_with_id(
        &self,
        principal: &Principal,
        credential: &str,
        operation: &str,
        body: &[u8],
        guard: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
    ) -> ApiResponse {
        let _permit = match self.admit_operation(principal, credential, operation, body) {
            Ok(permit) => permit,
            Err(error) => return admission_response(error, request_id),
        };
        fifo_put_trace::mark("api_admitted");
        self.dispatch_with_id(
            principal,
            operation,
            body,
            guard,
            idempotency_key,
            request_id,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_authenticated_wire_with_id(
        &self,
        principal: &Principal,
        credential: &str,
        operation: &str,
        body: &[u8],
        guard: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
    ) -> http::WireResponse {
        let _permit = match self.admit_operation(principal, credential, operation, body) {
            Ok(permit) => permit,
            Err(error) => return admission_response(error, request_id).into(),
        };
        fifo_put_trace::mark("api_admitted");
        let operation = operation.strip_prefix('/').unwrap_or(operation);
        if crate::read_trace::request_enabled(operation) {
            return crate::read_trace::request(
                operation,
                Box::pin(self.dispatch_inner(
                    principal,
                    operation,
                    body,
                    guard,
                    idempotency_key,
                    request_id,
                )),
            )
            .await
            .into();
        }
        let result = self
            .dispatch_inner_result(
                principal,
                operation,
                body,
                guard,
                idempotency_key,
                &request_id,
            )
            .await;
        match result {
            Ok((body, resource_id)) => match serde_json::to_vec(&body) {
                Ok(bytes) if bytes.len() <= MAX_BATCH_BYTES => http::WireResponse {
                    status: 200,
                    body: Bytes::from(bytes),
                    error_code: None,
                    request_id,
                    resource_id,
                    retry_after_ms: None,
                },
                _ => {
                    let failure =
                        invalid("Response exceeds 1 MiB; request fewer vectors or fields");
                    http::wire_error(failure.status, failure.code, failure.message, request_id)
                }
            },
            Err(failure) => {
                http::wire_error(failure.status, failure.code, failure.message, request_id)
            }
        }
    }

    pub(super) fn admission_enabled(&self) -> bool {
        self.admission.is_some()
    }

    fn admit_operation(
        &self,
        principal: &Principal,
        credential: &str,
        operation: &str,
        body: &[u8],
    ) -> std::result::Result<
        Option<crate::admission::AdmissionPermit>,
        crate::admission::AdmissionError,
    > {
        if self.admission.is_none() {
            return Ok(None);
        }
        let (class, workload) = classify_s3v_operation(operation, body);
        self.admit_budget_weighted(principal, credential, class, workload)
    }

    pub(super) fn admit_budget_weighted(
        &self,
        principal: &Principal,
        credential: &str,
        class: crate::policy::BudgetClass,
        workload: AdmissionWorkloadClass,
    ) -> std::result::Result<
        Option<crate::admission::AdmissionPermit>,
        crate::admission::AdmissionError,
    > {
        let Some(admission) = &self.admission else {
            return Ok(None);
        };
        let start = std::time::Instant::now();
        let result = admission.admit(
            principal.tenant(),
            Some(credential),
            class,
            workload.units(),
        );
        self.metrics()
            .observe_admission_workload(workload.label(), &result, start.elapsed());
        result.map(Some)
    }

    /// Evicts tenant-resident index, snapshot, checkpoint, and lexical caches.
    pub fn evict_tenant_cache(&self, tenant: &str) -> usize {
        self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
        self.index_cache
            .write()
            .expect("index cache lock")
            .invalidate_tenant(tenant);
        self.index_cache_inflight
            .lock()
            .expect("index cache inflight lock")
            .retain(|k, _| k.0 != tenant);
        self.global_tree_epoch.fetch_add(1, Ordering::AcqRel);
        self.global_tree_cache
            .write()
            .expect("global tree cache lock")
            .invalidate_tenant(tenant);
        self.global_tree_inflight
            .lock()
            .expect("global tree inflight lock")
            .retain(|k, _| k.0 != tenant);
        self.engine.evict_tenant_cache(tenant)
    }
    pub fn metrics(&self) -> Arc<crate::metrics::Metrics> {
        self.engine.metrics()
    }

    /// Resolves the [`IndexId`] for a tenant's logical `(bucket, index)` pair.
    pub async fn index_id(&self, tenant: &str, bucket: &str, name: &str) -> crate::Result<IndexId> {
        self.catalog
            .get_index(tenant, bucket, name)
            .await
            .map(|record| record.id)
            .map_err(|err| match err {
                CatalogError::NotFound => Error::NotFound,
                CatalogError::Invalid(msg) => Error::Invalid(msg),
                CatalogError::PolicyDenied => Error::PolicyDenied,
                _ => Error::Dependency("catalog lookup failed".into()),
            })
    }
    pub fn new(
        engine: Arc<Engine>,
        catalog: Arc<dyn Catalog>,
        config: ApiConfig,
    ) -> crate::Result<Self> {
        if config.region.is_empty()
            || config.region.len() > 32
            || !config
                .region
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            || config.account_id.len() != 12
            || !config.account_id.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(Error::Invalid(
                "API requires a valid region and twelve-digit account ID".into(),
            ));
        }
        crate::cell_placement::validate_base_writer_owner(&config.writer_owner)?;
        let mut page_token_key = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut *page_token_key)
            .map_err(|_| Error::Dependency("cryptographic entropy unavailable".into()))?;
        let clock_epoch_ms = u64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| Error::Dependency("system clock unavailable".into()))?
                .as_millis(),
        )
        .map_err(|_| Error::Dependency("system clock overflow".into()))?;
        Ok(Self {
            engine,
            admission: None,
            writer_routes: None,
            cell_placement: None,
            catalog,
            index_cache: Arc::default(),
            index_cache_epoch: Arc::new(AtomicU64::new(0)),
            index_cache_inflight: std::sync::Mutex::default(),
            index_cache_bg_inflight: Arc::default(),
            index_cache_bg_sem: Arc::new(Semaphore::new(BG_REFRESH_CONCURRENCY)),
            strong_index_verify_coalescer: crate::engine::LinearizableKeyCoalescer::default(),
            global_tree_cache: Arc::default(),
            global_tree_epoch: Arc::new(AtomicU64::new(0)),
            global_tree_inflight: std::sync::Mutex::default(),
            global_tree_bg_inflight: Arc::default(),
            global_tree_bg_sem: Arc::new(Semaphore::new(BG_REFRESH_CONCURRENCY)),
            config,
            operations: Semaphore::new(http::DEFAULT_REQUESTS),
            writes: write_admission::WriteAdmission::default(),
            group_queue: None,
            usage_meter: None,
            default_index_shards: 1,
            global_tree_shard_probes: 8,
            page_token_key,
            clock_epoch_ms,
            clock_start: tokio::time::Instant::now(),
        })
    }

    /// Configures a shared HMAC key across API instances for stateless `ListVectors` cursors.
    pub fn with_page_token_key(mut self, key: [u8; 32]) -> Self {
        self.page_token_key = Zeroizing::new(key);
        self
    }

    /// Configures the default shard count for newly created logical indexes (`1..=1024`).
    pub fn with_default_index_shards(mut self, shards: usize) -> crate::Result<Self> {
        if !(1..=s3v_format::MAX_LOGICAL_SHARDS).contains(&shards) {
            return Err(Error::Invalid(format!(
                "default_index_shards must be 1..={}",
                s3v_format::MAX_LOGICAL_SHARDS
            )));
        }
        self.default_index_shards = shards;
        Ok(self)
    }

    pub fn default_index_shards(&self) -> usize {
        self.default_index_shards
    }

    /// Configures how many coarse-routed shards to probe when a Global Read Tree is present (`1..=1024`).
    pub fn with_global_tree_shard_probes(mut self, probes: usize) -> Self {
        self.global_tree_shard_probes = probes.clamp(1, s3v_format::MAX_LOGICAL_SHARDS);
        self
    }

    pub fn global_tree_shard_probes(&self) -> usize {
        self.global_tree_shard_probes
    }

    pub fn with_usage_meter(mut self, meter: Arc<crate::metering::UsageMeter>) -> Self {
        self.usage_meter = Some(meter);
        self
    }

    pub fn usage_meter(&self) -> Option<&Arc<crate::metering::UsageMeter>> {
        self.usage_meter.as_ref()
    }

    pub(super) fn record_usage(&self, event: crate::metering::UsageEvent) {
        if let Some(meter) = &self.usage_meter {
            meter.record(event);
        }
    }

    pub(super) fn now_ms(&self) -> u64 {
        let elapsed = u64::try_from(self.clock_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.clock_epoch_ms.saturating_add(elapsed)
    }

    pub fn with_operation_limit(mut self, limit: usize) -> Self {
        self.operations = Semaphore::new(limit);
        self
    }

    pub fn with_writer_routes(mut self, routes: Arc<WriterRoutes>) -> Self {
        self.writer_routes = Some(routes);
        self
    }

    pub fn with_cell_placement_fence(
        mut self,
        fence: Arc<crate::cell_placement::CellPlacementFence>,
    ) -> Self {
        self.cell_placement = Some(fence);
        self
    }

    pub(super) fn check_write_cell_placement(&self, tenant: &str) -> ApiResult<()> {
        if let Some(fence) = &self.cell_placement {
            fence
                .verify_write_owner(tenant, None)
                .map_err(Failure::from)?;
        }
        Ok(())
    }

    /// Collect validated same-index puts for one durable publication, capped at four members.
    pub fn with_group_commit_queue(self, wait: Duration, bytes: usize) -> Self {
        self.with_opportunistic_group_commit_queue(wait, bytes, Duration::ZERO)
    }

    /// Publish a lone available put immediately. With a positive fill, give compatible
    /// concurrent puts until the oldest put's deadline or a byte, mutation or member
    /// limit before publishing. A zero fill publishes the eligible backlog immediately.
    pub fn with_opportunistic_group_commit_queue(
        mut self,
        wait: Duration,
        bytes: usize,
        idle_fill: Duration,
    ) -> Self {
        self.group_queue =
            (!wait.is_zero()).then(|| group_commit::GroupQueue::new(wait, bytes, idle_fill));
        self
    }

    /// Select the maximum physical publication width for an enabled FIFO.
    pub fn with_group_commit_members(mut self, members: usize) -> crate::Result<Self> {
        if !(1..=s3v_format::queued_group::MAX_MANIFEST_MEMBERS).contains(&members) {
            return Err(Error::Invalid(
                "queued group member limit is out of range".into(),
            ));
        }
        if let Some(queue) = &mut self.group_queue {
            queue.set_max_members(members);
        }
        Ok(self)
    }

    pub(crate) const DEFAULT_GROUP_COMMIT_INDEX_WAITERS: usize =
        group_commit::GroupQueue::DEFAULT_INDEX_WAITERS;
    pub(crate) const MAX_GROUP_COMMIT_INDEX_WAITERS: usize =
        group_commit::GroupQueue::MAX_INDEX_WAITERS;
    pub(crate) const DEFAULT_GROUP_COMMIT_POD_WRITES: usize =
        group_commit::GroupQueue::DEFAULT_POD_WRITES;
    pub(crate) const MAX_GROUP_COMMIT_POD_WRITES: usize = group_commit::GroupQueue::MAX_POD_WRITES;

    pub fn with_group_commit_capacity(
        mut self,
        max_index_waiters: usize,
        max_pod_writes: usize,
    ) -> crate::Result<Self> {
        if !(1..=Self::MAX_GROUP_COMMIT_INDEX_WAITERS).contains(&max_index_waiters)
            || !(1..=Self::MAX_GROUP_COMMIT_POD_WRITES).contains(&max_pod_writes)
        {
            return Err(Error::Invalid(
                "queued group capacity limits are out of range".into(),
            ));
        }
        if let Some(queue) = &mut self.group_queue {
            queue.set_capacity(max_index_waiters, max_pod_writes);
        }
        Ok(self)
    }

    pub(crate) async fn drain_group_publishers(
        &self,
        deadline: tokio::time::Instant,
    ) -> crate::Result<()> {
        if let Some(queue) = &self.group_queue {
            queue.drain(deadline).await?;
        }
        Ok(())
    }

    pub fn with_index_write_wait(mut self, wait: Duration) -> Self {
        self.writes = write_admission::WriteAdmission::with_wait(wait);
        self
    }

    pub async fn dispatch(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
    ) -> ApiResponse {
        self.dispatch_with_resource_guard(principal, operation, body, None)
            .await
    }
    /// Optional incarnation guard must arrive from an authenticated signed header.
    pub async fn dispatch_with_resource_guard(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        expected_resource_id: Option<&str>,
    ) -> ApiResponse {
        self.dispatch_with_id(
            principal,
            operation,
            body,
            expected_resource_id,
            None,
            uuid::Uuid::new_v4().to_string(),
        )
        .await
    }

    async fn dispatch_with_id(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        expected_resource_id: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
    ) -> ApiResponse {
        let operation = operation.strip_prefix('/').unwrap_or(operation);
        let run = self.dispatch_inner(
            principal,
            operation,
            body,
            expected_resource_id,
            idempotency_key,
            request_id,
        );
        if crate::read_trace::request_enabled(operation) {
            // The task-local wrapper owns the future while it is suspended.
            // Keep this state out of the untraced dispatch future's storage.
            crate::read_trace::request(operation, Box::pin(run)).await
        } else {
            run.await
        }
    }

    async fn dispatch_inner(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        expected_resource_id: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
    ) -> ApiResponse {
        let result = self
            .dispatch_inner_result(
                principal,
                operation,
                body,
                expected_resource_id,
                idempotency_key,
                &request_id,
            )
            .await;
        match result {
            Ok((body, resource_id))
                if serde_json::to_vec(&body).is_ok_and(|bytes| bytes.len() <= MAX_BATCH_BYTES) =>
            {
                ApiResponse {
                    status: 200,
                    body,
                    error_code: None,
                    request_id,
                    resource_id,
                    retry_after_ms: None,
                }
            }
            Ok(_) => Self::error_response(
                request_id,
                invalid("Response exceeds 1 MiB; request fewer vectors or fields"),
            ),
            Err(error) => Self::error_response(request_id, error),
        }
    }

    async fn dispatch_inner_result(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        expected_resource_id: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: &str,
    ) -> ApiResult<(Value, Option<String>)> {
        let max_body_bytes = if operation == "PutVectors" {
            MAX_PUT_VECTORS_BODY_BYTES
        } else {
            MAX_BATCH_BYTES
        };
        if body.len() > max_body_bytes {
            return Err(invalid(if operation == "PutVectors" {
                "Request body exceeds 20 MiB"
            } else {
                "Request body exceeds 1 MiB"
            }));
        }
        let _permit = self.operations.try_acquire().map_err(|_| Failure {
            status: 429,
            code: "TooManyRequestsException",
            message: "Request concurrency exceeded",
        })?;
        let StrictValue(input) = serde_json::from_slice::<StrictValue>(body)
            .map_err(|_| invalid("Malformed JSON or duplicate object member"))?;
        fifo_put_trace::mark("json_parsed");
        if !input.is_object() {
            return Err(invalid("Request body must be an object"));
        }
        if let Some(id) = expected_resource_id
            && (!matches!(operation, "DeleteIndex" | "DeleteVectorBucket")
                || uuid::Uuid::parse_str(id).is_err()
                || id.len() != 32
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
        {
            return Err(invalid("Invalid or unsupported resource incarnation guard"));
        }
        if let Some(token) = idempotency_key {
            if !matches!(operation, "PutVectors" | "DeleteVectors") {
                return Err(invalid(
                    "Idempotency key is only supported on PutVectors and DeleteVectors",
                ));
            }
            validate_idempotency_token(token)?;
        }
        tokio::time::timeout(
            Duration::from_secs(30),
            // Keep one operation future out of the enclosing deadline and trace frames.
            Box::pin(self.dispatch_s3vectors(
                principal,
                operation,
                &input,
                expected_resource_id,
                idempotency_key,
                request_id,
            )),
        )
        .await
        .map_err(|_| Failure {
            status: 408,
            code: "RequestTimeoutException",
            message: "Request deadline exceeded; write outcome may be unknown",
        })?
    }
    pub(super) fn error_response(request_id: String, error: Failure) -> ApiResponse {
        ApiResponse {
            status: error.status,
            body: json!({"message":error.message}),
            error_code: Some(error.code),
            request_id,
            resource_id: None,
            retry_after_ms: None,
        }
    }
    fn maybe_spawn_index_refresh(&self, tenant: &str, bucket: &str, name: &str) {
        let Ok(permit) = self.index_cache_bg_sem.clone().try_acquire_owned() else {
            return;
        };
        let key_ref = (tenant, bucket, name);
        let key = {
            let mut inflight = self
                .index_cache_bg_inflight
                .lock()
                .expect("index cache bg inflight lock");
            if inflight.contains(&key_ref as &dyn IndexKeyRef) {
                return;
            }
            let key = IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned());
            inflight.insert(key.clone());
            key
        };
        let epoch = self.index_cache_epoch.load(Ordering::Acquire);
        let catalog = self.catalog.clone();
        let engine = self.engine.clone();
        let cache = self.index_cache.clone();
        let cache_epoch = self.index_cache_epoch.clone();
        let bg_inflight = self.index_cache_bg_inflight.clone();
        let global_tree_cache = self.global_tree_cache.clone();
        let global_tree_epoch = self.global_tree_epoch.clone();
        tokio::spawn(async move {
            let _guard = BgInflightGuard {
                inflight: bg_inflight,
                key: Some(key.clone()),
                _permit: permit,
            };
            if cache_epoch.load(Ordering::Acquire) != epoch {
                return;
            }
            match catalog.get_index(&key.0, &key.1, &key.2).await {
                Ok(fresh) => {
                    let fresh = Arc::new(fresh);
                    let stale_to_evict = {
                        let mut guard = cache.write().expect("index cache lock");
                        if cache_epoch.load(Ordering::Acquire) != epoch {
                            return;
                        }
                        let stale = guard
                            .records
                            .get(&key)
                            .filter(|(_, existing)| {
                                existing.id != fresh.id || existing.shard_ids != fresh.shard_ids
                            })
                            .map(|(_, existing)| existing.clone());
                        if stale.is_some() {
                            let prev = cache_epoch.fetch_add(1, Ordering::AcqRel);
                            if prev == epoch {
                                guard.insert(key, fresh, tokio::time::Instant::now());
                            } else {
                                guard.invalidate(&key.0, &key.1, &key.2);
                            }
                        } else {
                            guard.insert(key, fresh, tokio::time::Instant::now());
                        }
                        stale
                    };
                    if let Some(stale) = stale_to_evict {
                        global_tree_epoch.fetch_add(1, Ordering::AcqRel);
                        {
                            let mut trees =
                                global_tree_cache.write().expect("global tree cache lock");
                            trees.invalidate(&stale.id.tenant, &stale.id.index);
                            for shard_id in stale.effective_shards() {
                                trees.invalidate(&shard_id.tenant, &shard_id.index);
                            }
                        }
                        for shard_id in stale.effective_shards() {
                            engine.evict_index_cache(shard_id);
                        }
                    }
                }
                Err(CatalogError::NotFound | CatalogError::Conflict) => {
                    let stale_to_evict = {
                        let mut guard = cache.write().expect("index cache lock");
                        if cache_epoch.load(Ordering::Acquire) != epoch {
                            return;
                        }
                        cache_epoch.fetch_add(1, Ordering::AcqRel);
                        guard.invalidate(&key.0, &key.1, &key.2)
                    };
                    if let Some(stale) = stale_to_evict {
                        global_tree_epoch.fetch_add(1, Ordering::AcqRel);
                        {
                            let mut trees =
                                global_tree_cache.write().expect("global tree cache lock");
                            trees.invalidate(&stale.id.tenant, &stale.id.index);
                            for shard_id in stale.effective_shards() {
                                trees.invalidate(&shard_id.tenant, &shard_id.index);
                            }
                        }
                        for shard_id in stale.effective_shards() {
                            engine.evict_index_cache(shard_id);
                        }
                    }
                }
                Err(_) => {}
            }
        });
    }

    pub(super) async fn lookup_read_index_with_hit(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> ApiResult<(Arc<IndexRecord>, bool)> {
        let now = tokio::time::Instant::now();
        let key_ref = (tenant, bucket, name);
        let hit = {
            let guard = self.index_cache.read().expect("index cache lock");
            guard.get(&key_ref, now)
        };
        if let Some((record, should_soft_refresh)) = hit {
            if should_soft_refresh {
                self.maybe_spawn_index_refresh(tenant, bucket, name);
            }
            return Ok((record, true));
        }
        let flight = acquire_flight_gate(
            &self.index_cache_inflight,
            &key_ref as &dyn IndexKeyRef,
            || IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned()),
        );
        let _flight_guard = flight.lock().await;
        let now = tokio::time::Instant::now();
        let recheck = {
            let guard = self.index_cache.read().expect("index cache lock");
            guard.get(&key_ref, now)
        };
        if let Some((record, should_soft_refresh)) = recheck {
            if should_soft_refresh {
                self.maybe_spawn_index_refresh(tenant, bucket, name);
            }
            return Ok((record, true));
        }
        let epoch = self.index_cache_epoch.load(Ordering::Acquire);
        let record = Arc::new(self.catalog.get_index(tenant, bucket, name).await?);
        {
            let mut guard = self.index_cache.write().expect("index cache lock");
            if self.index_cache_epoch.load(Ordering::Acquire) == epoch {
                guard.insert(
                    IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned()),
                    record.clone(),
                    tokio::time::Instant::now(),
                );
            }
        }
        Ok((record, false))
    }

    pub(super) async fn refresh_cached_read_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        stale: &IndexRecord,
    ) -> ApiResult<(Arc<IndexRecord>, bool)> {
        let epoch = self.index_cache_epoch.load(Ordering::Acquire);
        let fresh = match self.catalog.get_index(tenant, bucket, name).await {
            Ok(fresh) => Arc::new(fresh),
            Err(error @ (CatalogError::NotFound | CatalogError::Conflict)) => {
                self.invalidate_cached_index(tenant, bucket, name);
                self.invalidate_cached_global_tree(tenant, &stale.id.index);
                for shard_id in stale.effective_shards() {
                    self.invalidate_cached_global_tree(tenant, &shard_id.index);
                    self.engine.evict_index_cache(shard_id);
                }
                return Err(error.into());
            }
            Err(error) => return Err(error.into()),
        };
        let changed = fresh.id != stale.id || fresh.shard_ids != stale.shard_ids;
        if changed {
            self.invalidate_cached_global_tree(tenant, &stale.id.index);
            for shard_id in stale.effective_shards() {
                self.invalidate_cached_global_tree(tenant, &shard_id.index);
                self.engine.evict_index_cache(shard_id);
            }
            let key_ref = (tenant, bucket, name);
            self.index_cache_inflight
                .lock()
                .expect("index cache inflight lock")
                .remove(&key_ref as &dyn IndexKeyRef);
            let prev_epoch = self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
            let expected_epoch = epoch.wrapping_add(1);
            let mut guard = self.index_cache.write().expect("index cache lock");
            if prev_epoch == epoch
                && self.index_cache_epoch.load(Ordering::Acquire) == expected_epoch
            {
                guard.insert(
                    IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned()),
                    fresh.clone(),
                    tokio::time::Instant::now(),
                );
            } else {
                guard.invalidate(tenant, bucket, name);
            }
        } else {
            let mut guard = self.index_cache.write().expect("index cache lock");
            if self.index_cache_epoch.load(Ordering::Acquire) == epoch {
                guard.insert(
                    IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned()),
                    fresh.clone(),
                    tokio::time::Instant::now(),
                );
            }
        }
        Ok((fresh, changed))
    }

    pub(super) async fn lookup_read_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> ApiResult<Arc<IndexRecord>> {
        self.lookup_read_index_with_hit(tenant, bucket, name)
            .await
            .map(|(record, _)| record)
    }

    pub(super) fn invalidate_cached_index(&self, tenant: &str, bucket: &str, name: &str) {
        self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
        let removed = self
            .index_cache
            .write()
            .expect("index cache lock")
            .invalidate(tenant, bucket, name);
        let key = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &key;
        self.index_cache_inflight
            .lock()
            .expect("index cache inflight lock")
            .remove(key_ref);
        self.global_tree_epoch.fetch_add(1, Ordering::AcqRel);
        if let Some(record) = removed {
            self.invalidate_cached_global_tree(tenant, &record.id.index);
        }
    }

    pub(super) fn invalidate_cached_bucket(&self, tenant: &str, bucket: &str) {
        self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
        let removed = self
            .index_cache
            .write()
            .expect("index cache lock")
            .invalidate_bucket(tenant, bucket);
        self.index_cache_inflight
            .lock()
            .expect("index cache inflight lock")
            .retain(|k, _| !(k.0 == tenant && k.1 == bucket));
        self.global_tree_epoch.fetch_add(1, Ordering::AcqRel);
        for record in removed {
            self.invalidate_cached_global_tree(tenant, &record.id.index);
        }
    }

    pub(super) fn invalidate_cached_global_tree(&self, tenant: &str, logical_index: &str) {
        self.global_tree_epoch.fetch_add(1, Ordering::AcqRel);
        self.global_tree_cache
            .write()
            .expect("global tree cache lock")
            .invalidate(tenant, logical_index);
        let key = (tenant, logical_index);
        let key_ref: &dyn GlobalTreeKeyRef = &key;
        self.global_tree_inflight
            .lock()
            .expect("global tree inflight lock")
            .remove(key_ref);
    }

    fn maybe_spawn_global_tree_refresh(&self, tenant: &str, logical_index: &str) {
        let Ok(permit) = self.global_tree_bg_sem.clone().try_acquire_owned() else {
            return;
        };
        let key_ref = (tenant, logical_index);
        let key = {
            let mut inflight = self
                .global_tree_bg_inflight
                .lock()
                .expect("global tree bg inflight lock");
            if inflight.contains(&key_ref as &dyn GlobalTreeKeyRef) {
                return;
            }
            let key = GlobalTreeKey(tenant.to_owned(), logical_index.to_owned());
            inflight.insert(key.clone());
            key
        };
        let epoch = self.global_tree_epoch.load(Ordering::Acquire);
        let engine = self.engine.clone();
        let cache = self.global_tree_cache.clone();
        let cache_epoch = self.global_tree_epoch.clone();
        let bg_inflight = self.global_tree_bg_inflight.clone();
        tokio::spawn(async move {
            let _guard = BgInflightGuard {
                inflight: bg_inflight,
                key: Some(key.clone()),
                _permit: permit,
            };
            if cache_epoch.load(Ordering::Acquire) != epoch {
                return;
            }
            if let Ok(loaded) =
                crate::checkpoint::load_global_read_tree(engine.blobs(), &key.0, &key.1).await
            {
                let loaded = loaded.map(Arc::new);
                let mut guard = cache.write().expect("global tree cache lock");
                if cache_epoch.load(Ordering::Acquire) == epoch {
                    guard.insert(key, loaded, tokio::time::Instant::now());
                }
            }
        });
    }

    pub(super) async fn load_cached_global_tree(
        &self,
        tenant: &str,
        logical_index: &str,
    ) -> crate::Result<Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>> {
        let now = tokio::time::Instant::now();
        let key_ref = (tenant, logical_index);
        let hit = {
            let guard = self
                .global_tree_cache
                .read()
                .expect("global tree cache lock");
            guard.get(&key_ref, now)
        };
        if let Some((tree, should_soft_refresh)) = hit {
            if should_soft_refresh {
                self.maybe_spawn_global_tree_refresh(tenant, logical_index);
            }
            return Ok(tree);
        }
        let flight = acquire_flight_gate(
            &self.global_tree_inflight,
            &key_ref as &dyn GlobalTreeKeyRef,
            || GlobalTreeKey(tenant.to_owned(), logical_index.to_owned()),
        );
        let _flight_guard = flight.lock().await;
        let now = tokio::time::Instant::now();
        let recheck = {
            let guard = self
                .global_tree_cache
                .read()
                .expect("global tree cache lock");
            guard.get(&key_ref, now)
        };
        if let Some((tree, should_soft_refresh)) = recheck {
            if should_soft_refresh {
                self.maybe_spawn_global_tree_refresh(tenant, logical_index);
            }
            return Ok(tree);
        }
        let epoch = self.global_tree_epoch.load(Ordering::Acquire);
        let loaded =
            crate::checkpoint::load_global_read_tree(self.engine.blobs(), tenant, logical_index)
                .await?
                .map(Arc::new);
        {
            let mut guard = self
                .global_tree_cache
                .write()
                .expect("global tree cache lock");
            if self.global_tree_epoch.load(Ordering::Acquire) == epoch {
                guard.insert(
                    GlobalTreeKey(tenant.to_owned(), logical_index.to_owned()),
                    loaded.clone(),
                    tokio::time::Instant::now(),
                );
            }
        }
        Ok(loaded)
    }

    pub(super) async fn write_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> ApiResult<IndexRecord> {
        self.catalog
            .get_index(tenant, bucket, name)
            .await
            .map_err(|error| {
                if matches!(error, CatalogError::Dependency(_)) {
                    self.engine
                        .metrics()
                        .observe_api_write_unavailable("catalog", None);
                }
                error.into()
            })
    }

    pub(super) async fn write(
        &self,
        principal: &Principal,
        id: &IndexId,
        request_id: &str,
        mutations: Vec<Mutation>,
        put_bytes: Option<usize>,
        fresh_server_id: bool,
    ) -> ApiResult<()> {
        let predecessor = self.writer_predecessor(id)?;
        let lane = self.writes.lane(id);
        let arrived = std::time::Instant::now();
        if let Some(queue) = &self.group_queue {
            return queue
                .submit(
                    self,
                    lane,
                    principal,
                    id,
                    group_commit::Write {
                        _route_permit: writer_routes::WRITE_TARGET
                            .try_with(|(_, _, permit)| permit.clone())
                            .ok(),
                        predecessor,
                        id: request_id.into(),
                        mutations,
                        arrived,
                        put_bytes,
                        fresh_server_id,
                    },
                )
                .await;
        }
        let _admission = lane
            .enter()
            .await
            .map_err(|reason| write_rejection(&self.engine, reason))?;
        group_commit::FOREGROUND_WRITE
            .scope(self.metrics(), async {
                if put_bytes.is_some() {
                    self.metrics().observe_commit_wait(arrived.elapsed());
                    self.metrics().observe_put_group(1);
                }
                self.commit_mutations(
                    principal,
                    id,
                    predecessor.as_ref(),
                    request_id,
                    mutations,
                    fresh_server_id,
                )
                .await
            })
            .await
    }

    async fn commit_mutations(
        &self,
        principal: &Principal,
        id: &IndexId,
        predecessor: Option<&WriterToken>,
        request_id: &str,
        mutations: Vec<Mutation>,
        fresh_server_id: bool,
    ) -> ApiResult<()> {
        group_commit::commit_mutations_fresh(
            &self.engine,
            &self.config.writer_owner,
            predecessor,
            principal,
            id,
            request_id,
            mutations,
            fresh_server_id,
        )
        .await
        .0
    }
}
pub(super) fn validate_idempotency_token(token: &str) -> ApiResult<()> {
    if token.is_empty()
        || token.len() > 128
        || !token.bytes().all(|b| b.is_ascii() && !b.is_ascii_control())
    {
        return Err(invalid(
            "Idempotency token must be 1..=128 printable ASCII bytes",
        ));
    }
    Ok(())
}
pub(super) fn resolve_caller_token<'a>(
    header_token: Option<&'a str>,
    input: &'a Value,
) -> ApiResult<Option<&'a str>> {
    let body_token = input
        .get("clientToken")
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| invalid("Invalid string field"))
        })
        .transpose()?;
    if let Some(token) = body_token {
        validate_idempotency_token(token)?;
    }
    match (header_token, body_token) {
        (Some(header), Some(body)) if header != body => Err(invalid(
            "Conflicting idempotency key header and clientToken",
        )),
        (Some(token), _) | (_, Some(token)) => Ok(Some(token)),
        (None, None) => Ok(None),
    }
}

pub(super) fn write_request_identity(
    id: &IndexId,
    operation: &str,
    caller_token: Option<&str>,
    server_request_id: &str,
) -> (String, bool) {
    match caller_token {
        Some(token) => (idempotency_write_id(id, operation, token), false),
        None => (server_request_id.to_owned(), true),
    }
}
fn idempotency_write_id(id: &IndexId, operation: &str, token: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(b"s3search/idempotency-write-id/v1");
    for part in [id.tenant.as_str(), id.index.as_str(), operation, token] {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part.as_bytes());
    }
    let digest = hash.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    // RFC 4122/9562 version 5 + variant bits; always passes validate_write_id.
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let write_id = uuid::Uuid::from_bytes(bytes).to_string();
    debug_assert!(s3v_format::layout::validate_write_id(&write_id).is_ok());
    write_id
}
impl Api {
    fn page_token_mac(&self, encoded: &str) -> HmacSha256 {
        let mut mac = HmacSha256::new_from_slice(&self.page_token_key[..])
            .expect("HMAC accepts any key length");
        mac.update(b"s3search/list-vectors-token/v1\0");
        mac.update(encoded.as_bytes());
        mac
    }

    pub(super) fn encode_page_token(&self, payload: &PageTokenPayload) -> ApiResult<String> {
        let json = serde_json::to_vec(payload).map_err(|_| unavailable())?;
        let compressed = zstd::bulk::compress(&json, 3).map_err(|_| unavailable())?;
        let encoded = URL_SAFE_NO_PAD.encode(&compressed);
        let signature = self.page_token_mac(&encoded).finalize().into_bytes();
        let sig_hex: String = signature.iter().map(|b| format!("{b:02x}")).collect();
        let token = format!("v1.{encoded}.{sig_hex}");
        if token.len() > MAX_PAGE_TOKEN_BYTES {
            return Err(unavailable());
        }
        Ok(token)
    }

    pub(super) fn decode_page_token(&self, token: &str) -> ApiResult<PageTokenPayload> {
        let rest = token
            .strip_prefix("v1.")
            .ok_or_else(|| invalid("Invalid pagination token"))?;
        let (encoded, signature) = rest
            .split_once('.')
            .ok_or_else(|| invalid("Invalid pagination token"))?;
        if encoded.is_empty()
            || signature.len() != 64
            || !signature
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(invalid("Invalid pagination token"));
        }
        let bytes = (0..32)
            .map(|i| {
                u8::from_str_radix(&signature[i * 2..i * 2 + 2], 16)
                    .map_err(|_| invalid("Invalid token signature"))
            })
            .collect::<ApiResult<Vec<_>>>()?;
        self.page_token_mac(encoded)
            .verify_slice(&bytes)
            .map_err(|_| invalid("Pagination token signature mismatch"))?;
        let compressed = URL_SAFE_NO_PAD
            .decode(encoded)
            .map_err(|_| invalid("Invalid pagination token"))?;
        let json = zstd::bulk::decompress(&compressed, MAX_PAGE_TOKEN_UNCOMPRESSED_BYTES)
            .map_err(|_| invalid("Invalid pagination token"))?;
        let payload: PageTokenPayload =
            serde_json::from_slice(&json).map_err(|_| invalid("Invalid pagination token"))?;
        if payload.v != 1 {
            return Err(invalid("Invalid pagination token"));
        }
        Ok(payload)
    }
}

// Serde's built-in recursion limit bounds nesting; reject duplicate JSON members
// before converting into Value, including duplicates inside metadata/filter objects.
pub(super) struct StrictValue(pub(super) Value);
impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor)
    }
}
struct StrictVisitor;
impl<'de> Visitor<'de> for StrictVisitor {
    type Value = StrictValue;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("bounded JSON value with unique object members")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(json!(v)))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(json!(v)))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(json!(v)))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
        serde_json::Number::from_f64(v)
            .map(|n| StrictValue(Value::Number(n)))
            .ok_or_else(|| E::custom("nonfinite number"))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::String(v.into())))
    }
    fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::String(v)))
    }
    fn visit_none<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }
    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }
    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut values = Vec::new();
        while let Some(StrictValue(value)) = seq.next_element()? {
            values.push(value);
        }
        Ok(StrictValue(Value::Array(values)))
    }
    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut values = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if values.contains_key(&key) {
                return Err(de::Error::custom("duplicate JSON member"));
            }
            let StrictValue(value) = map.next_value()?;
            values.insert(key, value);
        }
        Ok(StrictValue(Value::Object(values)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AdmissionWorkloadClass {
    PointRead,
    VectorQuery,
    FilteredOrHybridQuery,
    BatchQuery(usize),
    Mutation { batch_len: usize },
    Admin,
}

impl AdmissionWorkloadClass {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::PointRead => "point_read",
            Self::VectorQuery => "vector_query",
            Self::FilteredOrHybridQuery => "filtered_or_hybrid_query",
            Self::BatchQuery(_) => "batch_query",
            Self::Mutation { .. } => "mutation",
            Self::Admin => "admin",
        }
    }

    pub(super) fn units(self) -> u64 {
        match self {
            Self::PointRead | Self::VectorQuery | Self::Admin => 1,
            Self::FilteredOrHybridQuery => 4,
            Self::BatchQuery(len) => u64::try_from(len).unwrap_or(16).clamp(1, 16),
            Self::Mutation { batch_len } => u64::try_from(batch_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueryModePeek {
    LexicalOrHybrid,
    Other,
}

impl<'de> Deserialize<'de> for QueryModePeek {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct QueryModePeekVisitor;

        impl Visitor<'_> for QueryModePeekVisitor {
            type Value = QueryModePeek;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a query mode string")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Self::Value, E> {
                Ok(match value {
                    "lexical" | "hybrid" => QueryModePeek::LexicalOrHybrid,
                    _ => QueryModePeek::Other,
                })
            }
        }

        deserializer.deserialize_str(QueryModePeekVisitor)
    }
}

pub(super) fn deserialize_seq_len<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<usize, D::Error> {
    struct SeqLenVisitor;

    impl<'de> Visitor<'de> for SeqLenVisitor {
        type Value = usize;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut count = 0usize;
            while let Some(de::IgnoredAny) = seq.next_element()? {
                count = count.saturating_add(1);
            }
            Ok(count)
        }
    }

    deserializer.deserialize_seq(SeqLenVisitor)
}

pub(super) fn deserialize_seq_non_empty<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<bool, D::Error> {
    struct SeqNonEmptyVisitor;

    impl<'de> Visitor<'de> for SeqNonEmptyVisitor {
        type Value = bool;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut non_empty = false;
            while let Some(de::IgnoredAny) = seq.next_element()? {
                non_empty = true;
            }
            Ok(non_empty)
        }
    }

    deserializer.deserialize_seq(SeqNonEmptyVisitor)
}

#[derive(serde::Deserialize)]
struct S3vQueryWorkloadPeek {
    #[serde(default)]
    filter: Option<serde::de::IgnoredAny>,
}

#[derive(serde::Deserialize)]
struct S3vPutWorkloadPeek {
    #[serde(default, deserialize_with = "deserialize_seq_len")]
    vectors: usize,
}

#[derive(serde::Deserialize)]
struct S3vDeleteWorkloadPeek {
    #[serde(default, deserialize_with = "deserialize_seq_len")]
    keys: usize,
}

fn classify_s3v_operation(
    operation: &str,
    body: &[u8],
) -> (crate::policy::BudgetClass, AdmissionWorkloadClass) {
    let op = operation.strip_prefix('/').unwrap_or(operation);
    let class = operation_budget(op);
    let workload = match op {
        "GetVectors"
        | "GetVectorBucket"
        | "GetIndex"
        | "ListVectorBuckets"
        | "ListIndexes"
        | "GetVectorBucketPolicy"
        | "ListTagsForResource" => AdmissionWorkloadClass::PointRead,
        "ListVectors" => AdmissionWorkloadClass::VectorQuery,
        "QueryVectors" => {
            if serde_json::from_slice::<S3vQueryWorkloadPeek>(body)
                .ok()
                .is_some_and(|peek| peek.filter.is_some())
            {
                AdmissionWorkloadClass::FilteredOrHybridQuery
            } else {
                AdmissionWorkloadClass::VectorQuery
            }
        }
        "PutVectors" => {
            let batch_len =
                serde_json::from_slice::<S3vPutWorkloadPeek>(body).map_or(1, |peek| peek.vectors);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        "DeleteVectors" => {
            let batch_len =
                serde_json::from_slice::<S3vDeleteWorkloadPeek>(body).map_or(1, |peek| peek.keys);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        _ => AdmissionWorkloadClass::Admin,
    };
    (class, workload)
}

fn operation_budget(operation: &str) -> crate::policy::BudgetClass {
    use crate::policy::BudgetClass as B;
    match operation.strip_prefix('/').unwrap_or(operation) {
        "GetVectors"
        | "QueryVectors"
        | "ListVectors"
        | "GetVectorBucket"
        | "GetIndex"
        | "ListVectorBuckets"
        | "ListIndexes"
        | "GetVectorBucketPolicy"
        | "ListTagsForResource" => B::Query,
        "PutVectors" => B::Write,
        "DeleteVectors"
        | "DeleteIndex"
        | "DeleteVectorBucket"
        | "DeleteVectorBucketPolicy"
        | "UntagResource" => B::Maintenance,
        _ => B::Admin,
    }
}
pub(super) fn admission_response(
    error: crate::admission::AdmissionError,
    request_id: String,
) -> ApiResponse {
    use crate::admission::AdmissionError as A;
    let (status, code, message, retry) = match error {
        A::RateLimited { retry_after_ms } => (
            429,
            "TooManyRequestsException",
            "Local rate budget exhausted",
            Some(retry_after_ms),
        ),
        A::BudgetExhausted => (
            429,
            "TooManyRequestsException",
            "Finite allocation exhausted",
            Some(1000),
        ),
        A::TenantConcurrency => (
            429,
            "TooManyRequestsException",
            "Tenant concurrency exhausted",
            Some(100),
        ),
        A::CredentialConcurrency => (
            429,
            "TooManyRequestsException",
            "Credential concurrency exhausted",
            Some(100),
        ),
        A::Blocked => (
            403,
            "AccessDeniedException",
            "Tenant policy blocks this operation",
            None,
        ),
        A::CredentialRevoked => (403, "AccessDeniedException", "Credential revoked", None),
        A::WeightExceedsLimit => (
            400,
            "ValidationException",
            "Request weight exceeds configured tenant policy limit",
            None,
        ),
        A::InvalidInput => (400, "ValidationException", "Invalid admission input", None),
        A::LeaseExpired => (
            503,
            "ServiceUnavailableException",
            "Policy allocation expired",
            Some(1000),
        ),
        A::UnknownTenant | A::PolicyUnavailable => (
            503,
            "ServiceUnavailableException",
            "Policy allocation unavailable",
            Some(1000),
        ),
        _ => (
            503,
            "ServiceUnavailableException",
            "Policy allocation cannot be verified",
            Some(1000),
        ),
    };
    ApiResponse {
        status,
        error_code: Some(code),
        body: json!({"message":message}),
        resource_id: None,
        retry_after_ms: retry,
        request_id,
    }
}

#[cfg(test)]
mod query_capacity_tests {
    use super::*;

    #[test]
    fn centroid_page_scratch_capacity_is_service_unavailable() {
        let failure = Failure::from(Error::Capacity(
            "query failed: centroid page scratch".into(),
        ));
        assert_eq!(failure.status, 503);
        assert_eq!(failure.code, "ServiceUnavailableException");
        assert_eq!(failure.message, "Service temporarily unavailable");
    }

    #[test]
    fn catalog_dependency_capacity_is_503_while_catalog_capacity_is_400() {
        let dependency = Failure::from(CatalogError::Dependency(Box::new(
            s3v_objstore::Error::Capacity("decryption operations".into()),
        )));
        assert_eq!(dependency.status, 503);
        assert_eq!(dependency.code, "ServiceUnavailableException");

        let capacity = Failure::from(CatalogError::Capacity);
        assert_eq!(capacity.status, 400);
        assert_eq!(capacity.code, "ServiceQuotaExceededException");
    }

    #[test]
    fn caller_token_disables_fresh_server_id_while_server_uuid_enables_it() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "idx".into(),
        };
        let server_id = uuid::Uuid::new_v4().to_string();
        let (put_fresh_id, put_fresh) = write_request_identity(&id, "PutVectors", None, &server_id);
        assert_eq!(put_fresh_id, server_id);
        assert!(put_fresh);

        let (del_fresh_id, del_fresh) =
            write_request_identity(&id, "DeleteVectors", None, &server_id);
        assert_eq!(del_fresh_id, server_id);
        assert!(del_fresh);

        let (put_tok_id, put_tok_fresh) =
            write_request_identity(&id, "PutVectors", Some("client-req-1"), &server_id);
        assert_eq!(
            put_tok_id,
            idempotency_write_id(&id, "PutVectors", "client-req-1")
        );
        assert!(!put_tok_fresh);

        let (del_tok_id, del_tok_fresh) =
            write_request_identity(&id, "DeleteVectors", Some("client-req-2"), &server_id);
        assert_eq!(
            del_tok_id,
            idempotency_write_id(&id, "DeleteVectors", "client-req-2")
        );
        assert!(!del_tok_fresh);
    }

    #[tokio::test]
    async fn global_tree_cache_singleflight_coalesces_concurrent_loads_and_respects_ttl() {
        use object_store::{ObjectStore, path::Path};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct CountingObjectStore {
            inner: Arc<object_store::memory::InMemory>,
            head_gets: AtomicUsize,
        }

        impl fmt::Display for CountingObjectStore {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("CountingObjectStore")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for CountingObjectStore {
            async fn put_opts(
                &self,
                location: &Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &Path,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                if location.as_ref().ends_with("/head") {
                    self.head_gets.fetch_add(1, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                }
                self.inner.get_opts(location, options).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
        }

        let backing = Arc::new(CountingObjectStore {
            inner: Arc::new(object_store::memory::InMemory::new()),
            head_gets: AtomicUsize::new(0),
        });
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(backing.clone()));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "singleflight-test".into(),
                },
            )
            .unwrap(),
        );

        let futs = (0..16).map(|_| api.load_cached_global_tree("tenant-sf", "idx-sf"));
        let results = futures::future::try_join_all(futs).await.unwrap();
        assert!(results.iter().all(Option::is_none));
        assert_eq!(
            backing.head_gets.load(Ordering::SeqCst),
            1,
            "16 concurrent cold global-tree loads must coalesce into 1 backend GET"
        );

        // Instant invalidation clears the cached negative entry and triggers 1 fresh load.
        api.invalidate_cached_global_tree("tenant-sf", "idx-sf");
        assert!(
            api.load_cached_global_tree("tenant-sf", "idx-sf")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn index_record_cache_expires_after_ttl() {
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "ttl-test".into(),
                },
            )
            .unwrap(),
        );
        catalog
            .create_bucket("tenant-ttl", "bucket-a")
            .await
            .unwrap();
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        catalog
            .create_index("tenant-ttl", "bucket-a", "default", &schema)
            .await
            .unwrap();

        let (_, hit1) = api
            .lookup_read_index_with_hit("tenant-ttl", "bucket-a", "default")
            .await
            .unwrap();
        assert!(!hit1);
        let (_, hit2) = api
            .lookup_read_index_with_hit("tenant-ttl", "bucket-a", "default")
            .await
            .unwrap();
        assert!(hit2);

        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
        let (_, hit3) = api
            .lookup_read_index_with_hit("tenant-ttl", "bucket-a", "default")
            .await
            .unwrap();
        assert!(
            !hit3,
            "cached IndexRecord must expire after INDEX_RECORD_CACHE_TTL"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn index_record_cache_shares_arc_coalesces_misses_and_soft_refreshes_with_epoch_fencing()
    {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        use tokio::sync::oneshot;

        type Gate = (oneshot::Sender<()>, oneshot::Receiver<()>);

        struct CountingCatalog {
            inner: crate::catalog::MemoryCatalog,
            get_calls: AtomicUsize,
            pending_gate: std::sync::Mutex<Option<Gate>>,
        }

        #[async_trait::async_trait]
        impl Catalog for CountingCatalog {
            async fn create_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.create_bucket(tenant, name).await
            }

            async fn get_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.get_bucket(tenant, name).await
            }

            async fn list_buckets(
                &self,
                tenant: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
            {
                self.inner.list_buckets(tenant, request).await
            }

            async fn create_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
                schema: &crate::model::IndexSchema,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                self.inner.create_index(tenant, bucket, name, schema).await
            }

            async fn get_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                self.get_calls.fetch_add(1, AtomicOrdering::SeqCst);
                let gate = self.pending_gate.lock().unwrap().take();
                if let Some((entered_tx, release_rx)) = gate {
                    let _ = entered_tx.send(());
                    let _ = release_rx.await;
                } else {
                    tokio::task::yield_now().await;
                }
                self.inner.get_index(tenant, bucket, name).await
            }

            async fn list_indexes(
                &self,
                tenant: &str,
                bucket: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
                self.inner.list_indexes(tenant, bucket, request).await
            }
        }

        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let inner = crate::catalog::MemoryCatalog::new(metadata.clone());
        let catalog = Arc::new(CountingCatalog {
            inner,
            get_calls: AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "index-swr-test".into(),
                },
            )
            .unwrap(),
        );
        catalog
            .create_bucket("tenant-swr", "bucket-a")
            .await
            .unwrap();
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        catalog
            .create_index("tenant-swr", "bucket-a", "idx-1", &schema)
            .await
            .unwrap();

        // 16 concurrent cold lookups coalesce to 1 catalog GET and share one Arc.
        let futs =
            (0..16).map(|_| api.lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1"));
        let results = futures::future::try_join_all(futs).await.unwrap();
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(results.iter().filter(|(_, hit)| !*hit).count(), 1);
        let first_arc = results[0].0.clone();
        assert!(results.iter().all(|(rec, _)| Arc::ptr_eq(rec, &first_arc)));

        // Direct hit shares the exact same Arc without hitting the catalog.
        let (hit_arc, hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(hit);
        assert!(Arc::ptr_eq(&hit_arc, &first_arc));
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 1);

        // Past TTL / 2, hit serves stale Arc immediately and spawns 1 background SWR refresh.
        tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2 + Duration::from_secs(1)).await;
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
        let (swr_arc, swr_hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(swr_hit);
        assert!(Arc::ptr_eq(&swr_arc, &first_arc));
        entered_rx.await.unwrap();
        let _ = release_tx.send(());
        while !api.index_cache_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 2);

        let (refreshed_arc, refreshed_hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(refreshed_hit);
        assert!(!Arc::ptr_eq(&refreshed_arc, &swr_arc));
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 2);

        // Invalidation while background SWR is in-flight fences out the stale write.
        tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2 + Duration::from_secs(1)).await;
        let (entered_tx2, entered_rx2) = oneshot::channel();
        let (release_tx2, release_rx2) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((entered_tx2, release_rx2));
        let (stale_arc, stale_hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(stale_hit);
        assert!(Arc::ptr_eq(&stale_arc, &refreshed_arc));
        entered_rx2.await.unwrap();
        api.invalidate_cached_index("tenant-swr", "bucket-a", "idx-1");
        let _ = release_tx2.send(());
        while !api.index_cache_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 3);

        let (post_inv_arc, post_inv_hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(!post_inv_hit);
        assert!(!Arc::ptr_eq(&post_inv_arc, &stale_arc));
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 4);
    }

    #[tokio::test(start_paused = true)]
    async fn global_tree_cache_rwlock_soft_refreshes_and_respects_invalidation_epoch() {
        use object_store::{ObjectStore, path::Path};
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        use tokio::sync::oneshot;

        type Gate = (oneshot::Sender<()>, oneshot::Receiver<()>);

        #[derive(Debug)]
        struct GatedObjectStore {
            inner: Arc<object_store::memory::InMemory>,
            head_gets: AtomicUsize,
            pending_gate: std::sync::Mutex<Option<Gate>>,
        }

        impl fmt::Display for GatedObjectStore {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("GatedObjectStore")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for GatedObjectStore {
            async fn put_opts(
                &self,
                location: &Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &Path,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                if location.as_ref().ends_with("/head") {
                    self.head_gets.fetch_add(1, AtomicOrdering::SeqCst);
                    let gate = self.pending_gate.lock().unwrap().take();
                    if let Some((entered_tx, release_rx)) = gate {
                        let _ = entered_tx.send(());
                        let _ = release_rx.await;
                    }
                }
                self.inner.get_opts(location, options).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
        }

        let backing = Arc::new(GatedObjectStore {
            inner: Arc::new(object_store::memory::InMemory::new()),
            head_gets: AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
        });
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(backing.clone()));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "gt-swr-test".into(),
                },
            )
            .unwrap(),
        );

        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 1);

        // Warm hit before TTL/2 triggers no background refresh.
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 1);

        // Past TTL/2, hit returns immediately and spawns 1 background SWR load.
        tokio::time::advance(GLOBAL_TREE_CACHE_TTL / 2 + Duration::from_secs(1)).await;
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *backing.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        entered_rx.await.unwrap();
        let _ = release_tx.send(());
        while !api.global_tree_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 2);

        // SWR updated cached_at, so advancing just below TTL/2 from refresh remains a warm hit.
        tokio::time::advance(GLOBAL_TREE_CACHE_TTL / 2 - Duration::from_secs(2)).await;
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 2);

        // Invalidation while background SWR is in-flight fences out the stale write.
        tokio::time::advance(Duration::from_secs(3)).await;
        let (entered_tx2, entered_rx2) = oneshot::channel();
        let (release_tx2, release_rx2) = oneshot::channel();
        *backing.pending_gate.lock().unwrap() = Some((entered_tx2, release_rx2));
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        entered_rx2.await.unwrap();
        api.invalidate_cached_global_tree("tenant-gt", "idx-gt");
        let _ = release_tx2.send(());
        while !api.global_tree_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 3);

        // Next lookup misses because the fenced SWR did not repopulate the cache.
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 4);
    }
}

#[cfg(test)]
mod admission_metrics_tests {
    use super::*;

    struct ZeroClock;
    impl crate::admission::AdmissionClock for ZeroClock {
        fn now(&self) -> Duration {
            Duration::ZERO
        }
    }

    #[test]
    fn admission_metrics_enforced_workload_and_zero_credential_labels() {
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::new());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blob = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blob));
        let plain_api = Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "api".into(),
            },
        )
        .unwrap();
        let before = String::from_utf8(plain_api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(
            before.contains("s3search_admission_enforced 0"),
            "expected admission_enforced 0 before with_admission: {before}"
        );

        let proc_id = uuid::Uuid::new_v4().to_string();
        let admission = Arc::new(
            crate::admission::LocalAdmission::new(
                crate::admission::AdmissionConfig {
                    cell: "cell_a".into(),
                    process: proc_id.clone(),
                    tenants: vec!["tenant_a".into()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(ZeroClock),
            )
            .unwrap()
            .with_per_credential_concurrency(1)
            .unwrap(),
        );
        let attempt = admission
            .begin_refresh("tenant_a", crate::policy::BudgetClass::Query)
            .unwrap();
        let mut limits = crate::policy::Limits::development();
        limits.max_concurrency = 4;
        limits.budgets[crate::policy::BudgetClass::Query.index()].burst = 8;
        admission
            .install(
                &attempt,
                crate::policy::AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "tenant_a".into(),
                    cell: "cell_a".into(),
                    process: proc_id,
                    budget: crate::policy::BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 8,
                    concurrency: 4,
                    policy: crate::policy::EffectivePolicy {
                        tenant: "tenant_a".into(),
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

        let api = plain_api.with_admission(admission);
        let principal = Principal::local("tenant_a".into()).unwrap();
        let permit = api
            .admit_budget_weighted(
                &principal,
                "SENSITIVE_KEY_ALPHA",
                crate::policy::BudgetClass::Query,
                AdmissionWorkloadClass::FilteredOrHybridQuery,
            )
            .unwrap();
        let rejected = api.admit_budget_weighted(
            &principal,
            "SENSITIVE_KEY_ALPHA",
            crate::policy::BudgetClass::Query,
            AdmissionWorkloadClass::PointRead,
        );
        assert!(matches!(
            rejected,
            Err(crate::admission::AdmissionError::CredentialConcurrency)
        ));
        drop(permit);

        let after = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(after.contains("s3search_admission_enforced 1"));
        assert!(after.contains(
            r#"s3search_admission_workload_total{outcome="allow",workload="filtered_or_hybrid_query"} 1"#
        ));
        assert!(after.contains(
            r#"s3search_admission_workload_total{outcome="caller_concurrency",workload="point_read"} 1"#
        ));
        assert!(
            !after.contains("SENSITIVE_KEY_ALPHA"),
            "credential key leaked into Prometheus metrics: {after}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::BudgetClass;

    #[test]
    fn zero_alloc_seq_and_query_mode_peek_deserializers() {
        #[derive(serde::Deserialize)]
        struct SeqProbe {
            #[serde(default, deserialize_with = "deserialize_seq_len")]
            len: usize,
            #[serde(default, deserialize_with = "deserialize_seq_non_empty")]
            non_empty: bool,
            #[serde(default)]
            mode: Option<QueryModePeek>,
        }

        let empty = serde_json::from_slice::<SeqProbe>(br#"{"len":[],"non_empty":[]}"#).unwrap();
        assert_eq!(empty.len, 0);
        assert!(!empty.non_empty);
        assert_eq!(empty.mode, None);

        let missing = serde_json::from_slice::<SeqProbe>(br#"{}"#).unwrap();
        assert_eq!(missing.len, 0);
        assert!(!missing.non_empty);
        assert_eq!(missing.mode, None);

        let populated = serde_json::from_slice::<SeqProbe>(
            br#"{"len":[1,"two",{"three":3}],"non_empty":[null],"mode":"lexic\u0061l"}"#,
        )
        .unwrap();
        assert_eq!(populated.len, 3);
        assert!(populated.non_empty);
        assert_eq!(populated.mode, Some(QueryModePeek::LexicalOrHybrid));

        let hybrid_escaped =
            serde_json::from_slice::<SeqProbe>(br#"{"mode":"hybri\u0064"}"#).unwrap();
        assert_eq!(hybrid_escaped.mode, Some(QueryModePeek::LexicalOrHybrid));

        let other_mode = serde_json::from_slice::<SeqProbe>(br#"{"mode":"vector"}"#).unwrap();
        assert_eq!(other_mode.mode, Some(QueryModePeek::Other));

        let null_mode = serde_json::from_slice::<SeqProbe>(br#"{"mode":null}"#).unwrap();
        assert_eq!(null_mode.mode, None);

        assert!(serde_json::from_slice::<SeqProbe>(br#"{"len":null}"#).is_err());
        assert!(serde_json::from_slice::<SeqProbe>(br#"{"non_empty":null}"#).is_err());
        assert!(serde_json::from_slice::<SeqProbe>(br#"{"len":{}}"#).is_err());
        assert!(serde_json::from_slice::<SeqProbe>(br#"{"non_empty":"x"}"#).is_err());
        assert!(serde_json::from_slice::<SeqProbe>(br#"{"mode":123}"#).is_err());
    }

    #[test]
    fn s3v_workload_classification_table() {
        let put_1 = br#"{"vectors":[{"key":"k1"}]}"#.to_vec();
        let put_16 = serde_json::to_vec(&json!({
            "vectors": vec![json!({"key": "k"}); 16]
        }))
        .unwrap();
        let put_17 = serde_json::to_vec(&json!({
            "vectors": vec![json!({"key": "k"}); 17]
        }))
        .unwrap();
        let put_256 = serde_json::to_vec(&json!({
            "vectors": vec![json!({"key": "k"}); 256]
        }))
        .unwrap();
        let put_1024 = serde_json::to_vec(&json!({
            "vectors": vec![json!({"key": "k"}); 1024]
        }))
        .unwrap();
        let delete_16 = serde_json::to_vec(&json!({
            "keys": vec!["k"; 16]
        }))
        .unwrap();
        let delete_17 = serde_json::to_vec(&json!({
            "keys": vec!["k"; 17]
        }))
        .unwrap();
        let delete_512 = serde_json::to_vec(&json!({
            "keys": vec!["k"; 512]
        }))
        .unwrap();

        struct Case<'a> {
            name: &'static str,
            operation: &'static str,
            body: &'a [u8],
            expected_budget: BudgetClass,
            expected_workload: AdmissionWorkloadClass,
            expected_units: u64,
        }

        let cases = [
            Case {
                name: "get_vectors_point_read",
                operation: "GetVectors",
                body: br#"{"keys":["k1"]}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_vectors_leading_slash",
                operation: "/GetVectors",
                body: br#"{"keys":["k1"]}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_vector_bucket_point_read",
                operation: "GetVectorBucket",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_index_point_read",
                operation: "GetIndex",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "list_vector_buckets_point_read",
                operation: "ListVectorBuckets",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "list_indexes_point_read",
                operation: "ListIndexes",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_vector_bucket_policy_point_read",
                operation: "GetVectorBucketPolicy",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "list_tags_for_resource_point_read",
                operation: "ListTagsForResource",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "list_vectors_vector_query",
                operation: "ListVectors",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_vectors_unfiltered",
                operation: "QueryVectors",
                body: br#"{"queryVector":{"float32":[1.0,2.0]},"topK":10}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_vectors_null_filter_is_unfiltered",
                operation: "QueryVectors",
                body: br#"{"queryVector":{"float32":[1.0,2.0]},"filter":null}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_vectors_malformed_fallback",
                operation: "QueryVectors",
                body: b"{not-json",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_vectors_filtered",
                operation: "QueryVectors",
                body: br#"{"queryVector":{"float32":[1.0,2.0]},"filter":{"tag":"a"}}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            Case {
                name: "put_vectors_empty",
                operation: "PutVectors",
                body: br#"{"vectors":[]}"#,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_missing_field",
                operation: "PutVectors",
                body: b"{}",
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_null_fallback",
                operation: "PutVectors",
                body: br#"{"vectors":null}"#,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_malformed_fallback",
                operation: "PutVectors",
                body: b"{not-json",
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_non_seq_fallback",
                operation: "PutVectors",
                body: br#"{"vectors":{}}"#,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_1",
                operation: "PutVectors",
                body: &put_1,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_16_weight_1",
                operation: "PutVectors",
                body: &put_16,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 16 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_17_weight_2",
                operation: "PutVectors",
                body: &put_17,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 17 },
                expected_units: 2,
            },
            Case {
                name: "put_vectors_256_weight_16",
                operation: "PutVectors",
                body: &put_256,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 256 },
                expected_units: 16,
            },
            Case {
                name: "put_vectors_1024_capped_at_16",
                operation: "PutVectors",
                body: &put_1024,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1024 },
                expected_units: 16,
            },
            Case {
                name: "delete_vectors_empty",
                operation: "DeleteVectors",
                body: br#"{"keys":[]}"#,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_missing_field",
                operation: "DeleteVectors",
                body: b"{}",
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_null_fallback",
                operation: "DeleteVectors",
                body: br#"{"keys":null}"#,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_malformed_fallback",
                operation: "DeleteVectors",
                body: b"{not-json",
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_16_weight_1",
                operation: "DeleteVectors",
                body: &delete_16,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 16 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_17_weight_2",
                operation: "DeleteVectors",
                body: &delete_17,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 17 },
                expected_units: 2,
            },
            Case {
                name: "delete_vectors_512_capped_at_16",
                operation: "DeleteVectors",
                body: &delete_512,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 512 },
                expected_units: 16,
            },
            Case {
                name: "create_index_admin",
                operation: "CreateIndex",
                body: b"{}",
                expected_budget: BudgetClass::Admin,
                expected_workload: AdmissionWorkloadClass::Admin,
                expected_units: 1,
            },
            Case {
                name: "delete_index_maintenance_admin",
                operation: "DeleteIndex",
                body: b"{}",
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Admin,
                expected_units: 1,
            },
        ];

        for case in cases {
            let (budget, workload) = classify_s3v_operation(case.operation, case.body);
            assert_eq!(budget, case.expected_budget, "case {}", case.name);
            assert_eq!(workload, case.expected_workload, "case {}", case.name);
            assert_eq!(workload.units(), case.expected_units, "case {}", case.name);
        }
    }
}
