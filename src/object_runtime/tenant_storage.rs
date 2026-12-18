//! Route canonical engine paths to single-worker tenant placements. All routed
//! stores share the parent Engine's caches, scheduling and admission budgets.
use super::*;
use crate::api::{
    directory::{DirectorySource, TenantAssignment, TenantContextFactory},
    resolver::{LookupError, LookupResult, TenantContext},
};
use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use lru::LruCache;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStoreExt,
    PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path as ObjectPath,
};
use std::{
    collections::HashMap,
    fmt,
    num::NonZeroUsize,
    sync::{Mutex, RwLock},
};
use tokio::sync::{OnceCell, OwnedSemaphorePermit};

fn unavailable() -> object_store::Error {
    object_store::Error::Generic {
        store: "tenant storage",
        source: "tenant storage placement unavailable".into(),
    }
}

struct Client {
    assignment: TenantAssignment,
    bucket_pool: Vec<String>,
    placement: Option<crate::storage::striped::StripedPlacement>,
    reads: Arc<dyn ObjectStore>,
    conditional: Arc<dyn ObjectStore>,
    _permit: OwnedSemaphorePermit,
}

/// Typed request passed to [`BucketStoreOpener::open`] when constructing a tenant bucket backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketOpenRequest {
    pub tenant: String,
    pub bucket: String,
    pub endpoint: Option<String>,
    pub region: Option<String>,
    pub credential_ref: Option<String>,
}

/// Async seam for opening per-tenant bucket backends (static S3 keys, STS/IRSA, or custom KMS/V4 signers).
#[async_trait::async_trait]
pub trait BucketStoreOpener: Send + Sync {
    async fn open(&self, request: BucketOpenRequest) -> Result<ObjectStoreBlob>;
}

type ProviderOpener = Arc<dyn Fn(String) -> Result<ObjectStoreBlob> + Send + Sync>;

/// [`BucketStoreOpener`] adapter wrapping static S3 credentials or a synchronous opener closure.
pub struct StaticCredentialsOpener {
    open: ProviderOpener,
}

impl StaticCredentialsOpener {
    /// Wraps a synchronous bucket opener closure.
    pub fn from_fn(
        open: impl Fn(String) -> Result<ObjectStoreBlob> + Send + Sync + 'static,
    ) -> Self {
        Self {
            open: Arc::new(open),
        }
    }

    /// Creates the default static opener backed by process environment S3 credentials.
    pub fn new_default() -> Self {
        Self {
            open: Arc::new(configured_provider_store),
        }
    }
}

impl Default for StaticCredentialsOpener {
    fn default() -> Self {
        Self::new_default()
    }
}

#[async_trait::async_trait]
impl BucketStoreOpener for StaticCredentialsOpener {
    async fn open(&self, request: BucketOpenRequest) -> Result<ObjectStoreBlob> {
        (self.open)(request.bucket)
    }
}

type FlightKey = (String, String, String);

struct FlightGuard<'a> {
    flights: &'a Mutex<HashMap<FlightKey, Arc<OnceCell<Arc<Client>>>>>,
    key: FlightKey,
    cell: Arc<OnceCell<Arc<Client>>>,
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        let mut flights = self.flights.lock().unwrap();
        if let Some(existing) = flights.get(&self.key)
            && Arc::ptr_eq(existing, &self.cell)
            && (self.cell.initialized() || Arc::strong_count(&self.cell) <= 2)
        {
            flights.remove(&self.key);
        }
    }
}

pub struct TenantStorage {
    directory: Arc<DirectorySource>,
    control: Arc<dyn ObjectStore>,
    prefix: String,
    namespace: String,
    control_bucket: String,
    clients: Mutex<LruCache<String, Arc<Client>>>,
    flights: Mutex<HashMap<FlightKey, Arc<OnceCell<Arc<Client>>>>>,
    permits: Arc<Semaphore>,
    loading: Arc<Semaphore>,
    budgets: (ConditionalOperationBudget, s3v_objstore::ImmutableIoBudget),
    bucket_opener: Arc<dyn BucketStoreOpener>,
    wal_settings: Option<WalMetadataSettings>,
    tenant_pools: Arc<RwLock<HashMap<String, Vec<String>>>>,
    pinned_placements: std::sync::RwLock<HashMap<String, HashMap<String, String>>>,
}

impl TenantStorage {
    pub(super) fn new(
        directory: Arc<DirectorySource>,
        control: Arc<dyn ObjectStore>,
        prefix: String,
        namespace: String,
        control_bucket: String,
        limit: NonZeroUsize,
        budgets: (ConditionalOperationBudget, s3v_objstore::ImmutableIoBudget),
    ) -> Self {
        Self {
            directory,
            control,
            prefix,
            namespace,
            control_bucket,
            clients: Mutex::new(LruCache::new(limit)),
            flights: Mutex::new(HashMap::new()),
            permits: Arc::new(Semaphore::new(limit.get())),
            loading: Arc::new(Semaphore::new(9)),
            budgets,
            bucket_opener: Arc::new(StaticCredentialsOpener::new_default()),
            wal_settings: None,
            tenant_pools: Arc::new(RwLock::new(HashMap::new())),
            pinned_placements: std::sync::RwLock::new(HashMap::new()),
        }
    }

    /// Replaces the [`BucketStoreOpener`] used to open tenant bucket stores.
    #[cfg(test)]
    pub fn with_bucket_opener(mut self, opener: Arc<dyn BucketStoreOpener>) -> Self {
        self.bucket_opener = opener;
        self
    }

    /// Atomically replaces tenant bucket pools after validating every tenant and bucket entry.
    pub fn reload_tenant_bucket_pools(&self, pools: HashMap<String, Vec<String>>) -> Result<()> {
        let validated = super::wiring::validate_tenant_bucket_pools(pools)?;

        *self
            .tenant_pools
            .write()
            .expect("tenant_pools lock poisoned") = validated;

        // Evict cached clients whose configured bucket pool changed so new calls rebuild cleanly
        // while keeping active in-flight Arc<Client> handles and their permits intact.
        let mut stale = Vec::new();
        {
            let mut clients = self.clients.lock().unwrap();
            let tenants: Vec<String> = clients.iter().map(|(t, _)| t.clone()).collect();
            for tenant in tenants {
                if let Some(client) = clients.peek(&tenant) {
                    let target = self.buckets_for_assignment(&client.assignment);
                    if client.bucket_pool != target
                        && let Some(popped) = clients.pop(&tenant)
                    {
                        stale.push(popped);
                    }
                }
            }
        }
        drop(stale);
        Ok(())
    }

    /// Evicts a tenant's cached backend client without interrupting active in-flight handles.
    pub fn invalidate_tenant(&self, tenant: &str) {
        let popped = self.clients.lock().unwrap().pop(tenant);
        drop(popped);
    }

    fn invalidate_tenant_if_ptr(&self, tenant: &str, expected: &Arc<Client>) {
        let popped = {
            let mut clients = self.clients.lock().unwrap();
            if clients
                .peek(tenant)
                .is_some_and(|current| Arc::ptr_eq(current, expected))
            {
                clients.pop(tenant)
            } else {
                None
            }
        };
        drop(popped);
    }

    pub(super) fn bucket_pool_for_tenant(&self, tenant: &str) -> Vec<String> {
        if let Some(pool) = self
            .tenant_pools
            .read()
            .expect("tenant_pools lock poisoned")
            .get(tenant)
            .filter(|p| !p.is_empty())
        {
            return pool.clone();
        }
        if let Some(client) = self.clients.lock().unwrap().peek(tenant)
            && !client.bucket_pool.is_empty()
        {
            return client.bucket_pool.clone();
        }
        Vec::new()
    }

    pub(super) fn register_index_placement(&self, record: &crate::catalog::IndexRecord) {
        let shards = record.effective_shards();
        if record.shard_buckets.len() != shards.len() || shards.is_empty() {
            return;
        }
        let needs_update = {
            let pinned = self.pinned_placements.read().unwrap();
            match pinned.get(&record.id.tenant) {
                Some(existing) => {
                    shards
                        .iter()
                        .zip(record.shard_buckets.iter())
                        .any(|(shard_id, bucket)| {
                            existing.get(&shard_id.index).map(String::as_str)
                                != Some(bucket.as_str())
                        })
                }
                None => true,
            }
        };
        if needs_update {
            let mut pinned = self.pinned_placements.write().unwrap();
            let entry = pinned.entry(record.id.tenant.clone()).or_default();
            for (shard_id, bucket) in shards.iter().zip(record.shard_buckets.iter()) {
                if entry.get(&shard_id.index).map(String::as_str) != Some(bucket.as_str()) {
                    entry.insert(shard_id.index.clone(), bucket.clone());
                }
            }
        }
        if let Some(client) = self.cached(&record.id.tenant)
            && let Some(placement) = &client.placement
        {
            placement.register_record(record);
        }
    }

    pub(super) fn with_runtime_config(
        mut self,
        bucket_opener: Arc<dyn BucketStoreOpener>,
        wal_settings: WalMetadataSettings,
    ) -> Self {
        self.bucket_opener = bucket_opener;
        self.wal_settings = Some(wal_settings);
        self
    }

    /// Configures a dedicated multi-bucket pool for a specific tenant.
    #[cfg(test)]
    pub(super) fn with_tenant_bucket_pool(
        self,
        tenant: impl Into<String>,
        buckets: Vec<String>,
    ) -> Self {
        if !buckets.is_empty() {
            self.tenant_pools
                .write()
                .expect("tenant_pools lock poisoned")
                .insert(tenant.into(), buckets);
        }
        self
    }

    /// Configures dedicated multi-bucket pools for directory-mode tenants.
    pub(super) fn with_tenant_bucket_pools(self, pools: HashMap<String, Vec<String>>) -> Self {
        for (tenant, buckets) in pools {
            if !buckets.is_empty() {
                self.tenant_pools
                    .write()
                    .expect("tenant_pools lock poisoned")
                    .insert(tenant, buckets);
            }
        }
        self
    }

    fn buckets_for_assignment(&self, a: &TenantAssignment) -> Vec<String> {
        if let Some(pool) = self
            .tenant_pools
            .read()
            .expect("tenant_pools lock poisoned")
            .get(&a.tenant)
            && !pool.is_empty()
        {
            return pool.clone();
        }
        vec![a.bucket.clone()]
    }

    fn cached(&self, tenant: &str) -> Option<Arc<Client>> {
        self.clients.lock().unwrap().get(tenant).cloned()
    }

    async fn record(&self, path: &ObjectPath) -> LookupResult<Option<bytes::Bytes>> {
        let response = match self.control.get(path).await {
            Ok(response) => response,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(_) => return Err(LookupError::Unavailable),
        };
        if response.meta.size > 1024 {
            return Err(LookupError::Unavailable);
        }
        let mut body = bytes::BytesMut::new();
        let mut stream = response.into_stream();
        while let Some(chunk) = stream
            .try_next()
            .await
            .map_err(|_| LookupError::Unavailable)?
        {
            if chunk.len() > 1024 - body.len() {
                return Err(LookupError::Unavailable);
            }
            body.extend_from_slice(&chunk);
        }
        Ok(Some(body.freeze()))
    }

    async fn reserve(&self, path: &ObjectPath, bytes: &bytes::Bytes) -> LookupResult<bytes::Bytes> {
        if let Some(existing) = self.record(path).await? {
            return Ok(existing);
        }
        match self
            .control
            .put_opts(
                path,
                bytes.clone().into(),
                PutOptions {
                    mode: PutMode::Create,
                    ..Default::default()
                },
            )
            .await
        {
            Ok(_)
            | Err(
                object_store::Error::AlreadyExists { .. }
                | object_store::Error::Precondition { .. },
            ) => {}
            Err(_) => return Err(LookupError::Unavailable),
        }
        self.record(path).await?.ok_or(LookupError::Unavailable)
    }

    fn owner_key(&self, bucket: &str) -> ObjectPath {
        ObjectPath::from(format!("{}/bucket-owners/{bucket}.json", self.prefix))
    }

    async fn pin(&self, a: &TenantAssignment) -> LookupResult<()> {
        let desired = bytes::Bytes::from(
            serde_json::to_vec(&(1u32, &a.tenant, &a.namespace, &a.bucket))
                .map_err(|_| LookupError::Unavailable)?,
        );
        let owner = self.owner_key(&a.bucket);
        if self
            .record(&owner)
            .await?
            .is_some_and(|owner| owner != desired)
        {
            return Err(LookupError::Unavailable);
        }
        // The tenant's first viable reservation always wins. If two tenants race
        // for one bucket, only the loser can skip its proposal, using the other
        // tenant's immutable bucket ownership as proof it could never serve.
        for position in 0..16 {
            let path = ObjectPath::from(format!(
                "{}/placement-pins/{}/{position}.json",
                self.prefix, a.tenant
            ));
            let proposed = self.reserve(&path, &desired).await?;
            if proposed == desired {
                return if self.reserve(&owner, &desired).await? == desired {
                    Ok(())
                } else {
                    Err(LookupError::Unavailable)
                };
            }
            let (version, tenant, namespace, bucket): (u32, String, String, String) =
                serde_json::from_slice(&proposed).map_err(|_| LookupError::Unavailable)?;
            if version != 1
                || tenant != a.tenant
                || namespace != a.namespace
                || s3v_catalog::validate_bucket_name(&bucket).is_err()
            {
                return Err(LookupError::Unavailable);
            }
            match self.record(&self.owner_key(&bucket)).await? {
                Some(prior) if prior != proposed => {
                    let (v, other, ns, b): (u32, String, String, String) =
                        serde_json::from_slice(&prior).map_err(|_| LookupError::Unavailable)?;
                    if v != 1
                        || other == tenant
                        || ns != namespace
                        || b != bucket
                        || s3v_catalog::validate_tenant(&other).is_err()
                    {
                        return Err(LookupError::Unavailable);
                    }
                }
                _ => return Err(LookupError::Unavailable),
            }
        }
        Err(LookupError::Unavailable)
    }

    async fn load(&self, a: &TenantAssignment) -> LookupResult<Arc<Client>> {
        let opener = Arc::clone(&self.bucket_opener);
        self.load_with_pool(a, move |req| {
            let opener = Arc::clone(&opener);
            async move { opener.open(req).await }
        })
        .await
    }

    #[cfg(test)]
    async fn load_with(
        &self,
        a: &TenantAssignment,
        open: impl FnOnce(String) -> Result<ObjectStoreBlob>,
    ) -> LookupResult<Arc<Client>> {
        let mut open = Some(open);
        self.load_with_pool(a, move |req: BucketOpenRequest| {
            let res = match open.take() {
                Some(f) => f(req.bucket),
                None => Err(Error::Invalid(
                    "single-bucket test opener invoked more than once".into(),
                )),
            };
            std::future::ready(res)
        })
        .await
    }

    async fn load_with_pool<F, Fut>(
        &self,
        a: &TenantAssignment,
        mut open: F,
    ) -> LookupResult<Arc<Client>>
    where
        F: FnMut(BucketOpenRequest) -> Fut,
        Fut: std::future::Future<Output = Result<ObjectStoreBlob>>,
    {
        let buckets = self.buckets_for_assignment(a);
        if a.namespace != self.namespace || buckets.iter().any(|b| b == &self.control_bucket) {
            return Err(LookupError::Unavailable);
        }
        if let Some(client) = self.cached(&a.tenant) {
            if client.assignment.bucket != a.bucket || client.assignment.namespace != a.namespace {
                return Err(LookupError::Unavailable);
            }
            if client.bucket_pool == buckets {
                return Ok(client);
            }
            self.invalidate_tenant_if_ptr(&a.tenant, &client);
        }
        let key = (a.tenant.clone(), a.namespace.clone(), a.bucket.clone());
        let guard = FlightGuard {
            flights: &self.flights,
            key: key.clone(),
            cell: {
                let mut flights = self.flights.lock().unwrap();
                Arc::clone(flights.entry(key).or_default())
            },
        };
        guard
            .cell
            .get_or_try_init(move || async move {
                if let Some(client) = self.cached(&a.tenant) {
                    if client.assignment.bucket != a.bucket
                        || client.assignment.namespace != a.namespace
                    {
                        return Err(LookupError::Unavailable);
                    }
                    if client.bucket_pool == buckets {
                        return Ok(client);
                    }
                    self.invalidate_tenant_if_ptr(&a.tenant, &client);
                }
                let _load = self.loading.try_acquire().map_err(|_| LookupError::Busy)?;
                let (reads, conditional, placement): (
                    Arc<dyn ObjectStore>,
                    Arc<dyn ObjectStore>,
                    Option<crate::storage::striped::StripedPlacement>,
                ) = if buckets.len() == 1 {
                    let backend = open(BucketOpenRequest {
                        tenant: a.tenant.clone(),
                        bucket: buckets[0].clone(),
                        endpoint: None,
                        region: None,
                        credential_ref: None,
                    })
                    .await
                    .map_err(|_| LookupError::Unavailable)?;
                    (backend.read_backend(), backend.conditional_backend(), None)
                } else {
                    let opened: Vec<ObjectStoreBlob> =
                        futures::future::try_join_all(buckets.iter().map(|bucket| {
                            open(BucketOpenRequest {
                                tenant: a.tenant.clone(),
                                bucket: bucket.clone(),
                                endpoint: None,
                                region: None,
                                credential_ref: None,
                            })
                        }))
                        .await
                        .map_err(|_| LookupError::Unavailable)?;
                    let placement = crate::storage::striped::StripedPlacement::new(buckets.clone());
                    if let Some(pinned) = self
                        .pinned_placements
                        .read()
                        .unwrap()
                        .get(&a.tenant)
                        .cloned()
                    {
                        placement.register_assignments(
                            pinned
                                .iter()
                                .map(|(shard_id, bucket)| (shard_id.as_str(), bucket.as_str())),
                        );
                    }
                    let read_stores: Vec<(String, Arc<dyn ObjectStore>)> = buckets
                        .iter()
                        .cloned()
                        .zip(opened.iter().map(ObjectStoreBlob::read_backend))
                        .collect();
                    let cond_stores: Vec<(String, Arc<dyn ObjectStore>)> = buckets
                        .iter()
                        .cloned()
                        .zip(opened.iter().map(ObjectStoreBlob::conditional_backend))
                        .collect();
                    (
                        Arc::new(
                            crate::storage::StripedObjectStore::with_named_buckets_and_placement(
                                read_stores,
                                placement.clone(),
                            )
                            .map_err(|_| LookupError::Unavailable)?,
                        ),
                        Arc::new(
                            crate::storage::StripedObjectStore::with_named_buckets_and_placement(
                                cond_stores,
                                placement.clone(),
                            )
                            .map_err(|_| LookupError::Unavailable)?,
                        ),
                        Some(placement),
                    )
                };
                // Validate the candidate namespace before making either durable reservation.
                let metadata = match &self.wal_settings {
                    Some(wal) => build_native_metadata(
                        wal,
                        Arc::clone(&conditional),
                        &a.namespace,
                        None,
                        &self.budgets.0,
                    ),
                    None => native_metadata(
                        Arc::clone(&conditional),
                        &a.namespace,
                        None,
                        &self.budgets.0,
                    ),
                }
                .map_err(|_| LookupError::Unavailable)?;
                metadata
                    .with_read_backend(Arc::clone(&reads))
                    .with_shared_immutable_io_budget(&self.budgets.1)
                    .verify_slot_namespace(&a.tenant)
                    .await
                    .map_err(|_| LookupError::Unavailable)?;
                tokio::time::timeout(Duration::from_secs(5), self.pin(a))
                    .await
                    .map_err(|_| LookupError::Unavailable)??;
                let permit = match self.permits.clone().try_acquire_owned() {
                    Ok(permit) => permit,
                    Err(_) => {
                        let evicted = {
                            let mut clients = self.clients.lock().unwrap();
                            let idle = clients
                                .iter()
                                .rev()
                                .find(|(_, c)| Arc::strong_count(c) == 1)
                                .map(|(tenant, _)| tenant.clone());
                            idle.and_then(|tenant| clients.pop(&tenant))
                        };
                        drop(evicted);
                        self.permits
                            .clone()
                            .try_acquire_owned()
                            .map_err(|_| LookupError::Busy)?
                    }
                };
                let mut clients = self.clients.lock().unwrap();
                if let Some(client) = clients.get(&a.tenant)
                    && client.assignment.bucket == a.bucket
                    && client.assignment.namespace == a.namespace
                    && client.bucket_pool == buckets
                {
                    return Ok(client.clone());
                }
                let client = Arc::new(Client {
                    assignment: a.clone(),
                    bucket_pool: buckets,
                    placement,
                    reads,
                    conditional,
                    _permit: permit,
                });
                clients.put(a.tenant.clone(), client.clone());
                Ok(client)
            })
            .await
            .map(Arc::clone)
    }

    fn path_tenant<'a>(&self, path: &'a ObjectPath) -> object_store::Result<&'a str> {
        let mut parts = path.as_ref().split('/');
        let tenant = match (parts.next(), parts.next()) {
            (Some("v1"), Some("tenants")) => parts.next(),
            (Some("s3search-coordination"), Some("v1"))
                if parts.next() == Some(self.namespace.as_str()) =>
            {
                parts.next()
            }
            _ => None,
        }
        .ok_or_else(unavailable)?;
        s3v_catalog::validate_tenant(tenant).map_err(|_| unavailable())?;
        Ok(tenant)
    }

    async fn resolve(&self, path: &ObjectPath) -> object_store::Result<Arc<Client>> {
        let tenant = self.path_tenant(path)?;
        if let Some(client) = self.cached(tenant) {
            return Ok(client);
        }
        let assignment = self
            .directory
            .lookup_assignment(tenant)
            .await
            .map_err(|_| unavailable())?
            .ok_or_else(unavailable)?;
        self.load(&assignment).await.map_err(|_| unavailable())
    }

    pub(super) async fn warm_assignment(&self, assignment: &TenantAssignment) -> Result<()> {
        self.load(assignment).await.map(|_| ()).map_err(|_| {
            Error::Dependency("maintenance tenant storage placement unavailable".into())
        })
    }

    pub(super) fn adapters(self: &Arc<Self>, store: ObjectStoreBlob) -> ObjectStoreBlob {
        store.with_routed_backends(
            Arc::new(Adapter(self.clone(), false)),
            Arc::new(Adapter(self.clone(), true)),
        )
    }
}

pub(super) struct ContextFactory {
    pub keys: Arc<dyn crate::crypto::TenantKeyProvider>,
    pub storage: Arc<TenantStorage>,
    pub api: Arc<Api>,
}

#[async_trait::async_trait]
impl TenantContextFactory for ContextFactory {
    async fn serving_context(
        &self,
        a: &TenantAssignment,
    ) -> LookupResult<Option<Arc<TenantContext>>> {
        self.keys
            .manager(&a.tenant)
            .await
            .map_err(|err| match err {
                Error::Capacity(_) => LookupError::Capacity,
                _ => LookupError::Unavailable,
            })?;
        self.storage.load(a).await?;
        Ok(Some(Arc::new(TenantContext::new(
            a.tenant.clone(),
            self.api.clone(),
        ))))
    }
}

fn is_auth_error(err: &object_store::Error) -> bool {
    matches!(
        err,
        object_store::Error::PermissionDenied { .. } | object_store::Error::Unauthenticated { .. }
    )
}

#[derive(Clone)]
struct Adapter(Arc<TenantStorage>, bool);
impl fmt::Display for Adapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("tenant bucket router")
    }
}
impl fmt::Debug for Adapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
impl Adapter {
    fn store<'a>(&self, c: &'a Client) -> &'a dyn ObjectStore {
        if self.1 {
            c.conditional.as_ref()
        } else {
            c.reads.as_ref()
        }
    }

    async fn retry_on_auth<T, F, Fut>(
        &self,
        path: &ObjectPath,
        op: F,
    ) -> object_store::Result<(T, Arc<Client>)>
    where
        F: Fn(Arc<Client>) -> Fut,
        Fut: futures::Future<Output = object_store::Result<T>>,
    {
        let client = self.0.resolve(path).await?;
        match op(Arc::clone(&client)).await {
            Err(err) if is_auth_error(&err) => {
                self.0
                    .invalidate_tenant_if_ptr(&client.assignment.tenant, &client);
                drop(client);
                let retry_client = self.0.resolve(path).await?;
                let value = op(Arc::clone(&retry_client)).await?;
                Ok((value, retry_client))
            }
            other => Ok((other?, client)),
        }
    }

    fn listing_stream(
        &self,
        c: &Client,
        p: &ObjectPath,
        offset: Option<&ObjectPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        match offset {
            Some(o) => self.store(c).list_with_offset(Some(p), o),
            None => self.store(c).list(Some(p)),
        }
    }

    fn listing(
        &self,
        prefix: Option<&ObjectPath>,
        offset: Option<&ObjectPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let this = self.clone();
        let prefix = prefix.cloned();
        let offset = offset.cloned();
        stream::once(async move {
            let p = prefix.ok_or_else(unavailable)?;
            if let Some(o) = &offset
                && this.0.path_tenant(o)? != this.0.path_tenant(&p)?
            {
                return Err(unavailable());
            }
            let c = this.0.resolve(&p).await?;
            let mut s = this.listing_stream(&c, &p, offset.as_ref());
            match s.next().await {
                Some(Err(err)) if is_auth_error(&err) => {
                    this.0.invalidate_tenant_if_ptr(&c.assignment.tenant, &c);
                    drop(s);
                    drop(c);
                    let c2 = this.0.resolve(&p).await?;
                    let s2 = this.listing_stream(&c2, &p, offset.as_ref());
                    Ok(s2
                        .map(move |v| {
                            let _lease = &c2;
                            v
                        })
                        .boxed())
                }
                Some(first) => Ok(stream::once(futures::future::ready(first))
                    .chain(s.map(move |v| {
                        let _lease = &c;
                        v
                    }))
                    .boxed()),
                None => Ok(stream::empty().boxed()),
            }
        })
        .try_flatten()
        .boxed()
    }
}
#[async_trait::async_trait]
impl ObjectStore for Adapter {
    async fn put_opts(
        &self,
        p: &ObjectPath,
        data: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        if matches!(options.mode, PutMode::Create | PutMode::Update(_)) {
            crate::api::group_commit::observe_conditional_put();
        }
        self.retry_on_auth(p, |c| {
            let data = data.clone();
            let options = options.clone();
            async move { self.store(&c).put_opts(p, data, options).await }
        })
        .await
        .map(|(result, _)| result)
    }
    async fn get_opts(
        &self,
        p: &ObjectPath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let (mut result, c) = self
            .retry_on_auth(p, |c| {
                let options = options.clone();
                async move { self.store(&c).get_opts(p, options).await }
            })
            .await?;
        if let object_store::GetResultPayload::Stream(body) = result.payload {
            result.payload = object_store::GetResultPayload::Stream(
                body.map(move |chunk| {
                    let _lease = &c;
                    chunk
                })
                .boxed(),
            );
        }
        Ok(result)
    }
    async fn put_multipart_opts(
        &self,
        _: &ObjectPath,
        _: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(object_store::Error::NotSupported {
            source: "multipart is outside the engine storage contract".into(),
        })
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<ObjectPath>>,
    ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
        let this = self.clone();
        paths
            .and_then(move |p| {
                let this = this.clone();
                async move {
                    this.retry_on_auth(&p, |c| {
                        let this = this.clone();
                        let p = p.clone();
                        async move { this.store(&c).delete(&p).await }
                    })
                    .await?;
                    Ok(p)
                }
            })
            .boxed()
    }
    fn list(&self, p: Option<&ObjectPath>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.listing(p, None)
    }
    fn list_with_offset(
        &self,
        p: Option<&ObjectPath>,
        o: &ObjectPath,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.listing(p, Some(o))
    }
    async fn list_with_delimiter(
        &self,
        p: Option<&ObjectPath>,
    ) -> object_store::Result<ListResult> {
        let p = p.ok_or_else(unavailable)?;
        self.retry_on_auth(p, |c| async move {
            self.store(&c).list_with_delimiter(Some(p)).await
        })
        .await
        .map(|(result, _)| result)
    }
    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        if self.0.path_tenant(from)? != self.0.path_tenant(to)? {
            return Err(unavailable());
        }
        self.retry_on_auth(from, |c| {
            let options = options.clone();
            async move { self.store(&c).copy_opts(from, to, options).await }
        })
        .await
        .map(|(result, _)| result)
    }
}

#[cfg(test)]
mod connection_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn router(control: Arc<dyn ObjectStore>) -> TenantStorage {
        let directory = Arc::new(DirectorySource::new(control.clone(), "directory").unwrap());
        TenantStorage::new(
            directory,
            control,
            "directory".into(),
            "serving".into(),
            "private-control".into(),
            NonZeroUsize::new(2).unwrap(),
            Default::default(),
        )
    }

    fn assignment(tenant: &str, bucket: &str) -> TenantAssignment {
        TenantAssignment {
            tenant: tenant.into(),
            bucket: bucket.into(),
            namespace: "serving".into(),
            revision: 1,
        }
    }

    #[tokio::test]
    async fn placement_excludes_both_aliases_after_restart_and_racing_creation() {
        let control = Arc::new(object_store::memory::InMemory::new());
        let original = router(control.clone());
        let next = router(control.clone());
        let a = assignment("tenant-a", "customer-space-one");
        let b = assignment("tenant-b", "customer-space-one");
        let (first, other) = tokio::join!(original.pin(&a), next.pin(&b));
        assert_ne!(first.is_ok(), other.is_ok());
        let (winner, loser) = if first.is_ok() { (&a, &b) } else { (&b, &a) };
        let reopened = router(control);
        reopened.pin(winner).await.unwrap();
        assert!(reopened.pin(loser).await.is_err());
        assert!(
            reopened
                .pin(&assignment(&winner.tenant, "another-space"))
                .await
                .is_err()
        );
        reopened
            .pin(&assignment(&loser.tenant, "another-space"))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn racing_assignments_for_one_tenant_leave_the_unused_bucket_free() {
        let control = Arc::new(object_store::memory::InMemory::new());
        let first = router(control.clone());
        let second = router(control.clone());
        let a = assignment("tenant-a", "customer-space-one");
        let b = assignment("tenant-a", "customer-space-two");
        let (left, right) = tokio::join!(first.pin(&a), second.pin(&b));
        assert_ne!(left.is_ok(), right.is_ok());
        let unused = if left.is_ok() { b.bucket } else { a.bucket };
        let reopened = router(control);
        assert!(
            reopened
                .record(&reopened.owner_key(&unused))
                .await
                .unwrap()
                .is_none()
        );
        reopened
            .pin(&assignment("tenant-b", &unused))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn binding_namespace_mismatch_does_not_open_or_reserve_a_backend() {
        let storage = router(Arc::new(object_store::memory::InMemory::new()));
        for rejected in [
            TenantAssignment {
                namespace: "other".into(),
                ..assignment("tenant-a", "customer-space-one")
            },
            assignment("tenant-b", "private-control"),
        ] {
            let result = storage
                .load_with(&rejected, |_| {
                    panic!("invalid assignment must not open a provider client")
                })
                .await;
            assert!(result.is_err());
        }
    }

    #[tokio::test]
    async fn owner_conflicts_preserve_the_original_tuple_and_placement_pin() {
        let control = Arc::new(object_store::memory::InMemory::new());
        let storage = router(control.clone());
        let assigned = assignment("tenant-a", "customer-space-one");
        storage.pin(&assigned).await.unwrap();
        let owner_key = storage.owner_key(&assigned.bucket);
        let desired = storage.record(&owner_key).await.unwrap().unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&desired).unwrap(),
            serde_json::json!([1, assigned.tenant, assigned.namespace, assigned.bucket])
        );

        let predecessor = storage
            .record(&ObjectPath::from(
                "directory/placement-pins/tenant-a/0.json",
            ))
            .await
            .unwrap()
            .unwrap();
        let replacement =
            bytes::Bytes::from_static(br#"[1,"tenant-a","other","customer-space-one"]"#);
        control
            .put(&owner_key, replacement.clone().into())
            .await
            .unwrap();
        assert!(storage.pin(&assigned).await.is_err());
        assert_eq!(
            storage.record(&owner_key).await.unwrap().unwrap(),
            replacement
        );
        assert_eq!(
            storage
                .record(&ObjectPath::from(
                    "directory/placement-pins/tenant-a/0.json",
                ))
                .await
                .unwrap()
                .unwrap(),
            predecessor
        );
    }

    #[tokio::test]
    async fn assigned_maintenance_pass_keeps_unassigned_index_idle_and_continues_after_missing_tenant()
     {
        use crate::{
            metadata::Metadata,
            model::{FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation},
        };
        use object_store::memory::InMemory;

        let control = Arc::new(InMemory::new());
        let data = Arc::new(InMemory::new());
        let storage = Arc::new(router(control.clone()));
        let tenant = "tenant-z";
        let a = assignment(tenant, "customer-space-one");
        let record = serde_json::json!({
            "format_version":1,"revision":1,"enabled":true,
            "namespace":a.namespace,"tenant":tenant,"bucket":a.bucket,
        });
        control
            .put(
                &ObjectPath::from(format!("directory/tenants/{tenant}.json")),
                record.to_string().into(),
            )
            .await
            .unwrap();
        // Install a tenant client backed by the same in-memory store used on
        // restart. The worker still has to point-read an enabled assignment.
        storage
            .load_with(&a, |_| Ok(ObjectStoreBlob::new(data.clone())))
            .await
            .unwrap();
        let blobs = Arc::new(storage.adapters(ObjectStoreBlob::new(control)));
        let metadata =
            Arc::new(ObjectMetadata::new(blobs.conditional_backend(), "serving", None).unwrap());
        let engine = Engine::new(metadata.clone(), blobs).with_compaction_worker_claims(true);
        let principal = Principal::local(tenant.into()).unwrap();
        let id = |index: &str| IndexId {
            tenant: tenant.into(),
            index: index.into(),
        };
        let assigned = id("a");
        let omitted = id("b");
        for index in [&assigned, &omitted] {
            engine
                .create_index(
                    &principal,
                    index,
                    &IndexSchema {
                        version: FORMAT_VERSION,
                        dimension: 2,
                        metric: Metric::Cosine,
                    },
                )
                .await
                .unwrap();
            let token = engine
                .claim_writer(&principal, index, "foreground")
                .await
                .unwrap();
            engine
                .apply(
                    &principal,
                    index,
                    &token,
                    "put",
                    vec![Mutation::Delete { key: "k".into() }],
                )
                .await
                .unwrap();
        }
        let missing = IndexId {
            tenant: "missing".into(),
            index: "missing".into(),
        };
        let ids = [missing, assigned.clone()].into_iter().collect();
        assert!(
            super::super::assigned_maintenance::run(&engine, &storage.directory, &storage, &ids)
                .await
                .is_err()
        );
        let view = metadata.lifecycle_view(&assigned).await.unwrap();
        assert_eq!(view.current.manifest.unwrap().indexed_through, 1);
        assert_eq!(view.current.wal_floor, 1);
        assert!(
            metadata
                .lifecycle_view(&omitted)
                .await
                .unwrap()
                .current
                .manifest
                .is_none()
        );
    }

    #[test]
    fn routing_requires_an_engine_tenant_and_the_configured_namespace() {
        let r = router(Arc::new(object_store::memory::InMemory::new()));
        for path in [
            "v1/tenants/busy/indexes/index",
            "s3search-coordination/v1/serving/busy/catalog",
        ] {
            assert_eq!(r.path_tenant(&ObjectPath::from(path)).unwrap(), "busy");
        }
        for invalid in [
            "directory/tenants/busy.json",
            "s3search-coordination/v1/other/busy/catalog",
            "v1/tenants",
            "s3search-coordination/v1/serving",
        ] {
            assert!(r.path_tenant(&ObjectPath::from(invalid)).is_err());
        }
    }

    #[tokio::test]
    async fn concurrent_cold_loads_coalesce_via_once_cell_and_recover_after_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let control = Arc::new(object_store::memory::InMemory::new());
        let data: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let storage = Arc::new(router(control));
        let a = assignment("tenant-coalesce", "customer-space-coalesce");
        let open_calls = Arc::new(AtomicUsize::new(0));

        // Failed initial load leaves no stale flight entry, so retry succeeds cleanly.
        assert!(
            storage
                .load_with(&a, |_| {
                    open_calls.fetch_add(1, Ordering::SeqCst);
                    Err(Error::Dependency("transient open error".into()))
                })
                .await
                .is_err()
        );
        assert_eq!(open_calls.load(Ordering::SeqCst), 1);
        assert!(storage.flights.lock().unwrap().is_empty());

        // 16 concurrent cold loads exceed the 9-permit loading semaphore but coalesce to 1 open.
        open_calls.store(0, Ordering::SeqCst);
        let mut waiters = Vec::with_capacity(16);
        for _ in 0..16 {
            let storage = Arc::clone(&storage);
            let a = a.clone();
            let data = Arc::clone(&data);
            let open_calls = Arc::clone(&open_calls);
            waiters.push(tokio::spawn(async move {
                storage
                    .load_with(&a, |_| {
                        open_calls.fetch_add(1, Ordering::SeqCst);
                        Ok(ObjectStoreBlob::new(data))
                    })
                    .await
            }));
        }
        let mut loaded = Vec::with_capacity(16);
        for waiter in waiters {
            loaded.push(waiter.await.unwrap().expect("coalesced load succeeds"));
        }
        assert_eq!(open_calls.load(Ordering::SeqCst), 1);
        for client in &loaded[1..] {
            assert!(Arc::ptr_eq(&loaded[0], client));
        }
        assert!(storage.flights.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn runtime_config_resolver_propagates_to_tenant_storage_load() {
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cfg = crate::config::server::ServerConfig::from_json_str(
            r#"{
                "wal": {
                    "member_locator_concurrency": 12,
                    "collapsed_direct": true,
                    "rollup_interval": 24,
                    "async_rollup": false
                }
            }"#,
        )
        .unwrap();
        let env = BTreeMap::<String, String>::new();
        let resolver = crate::config::server::ConfigResolver::new(Some(&cfg), &env);
        let wal_settings = resolve_wal_metadata_settings(&resolver).unwrap();
        assert_eq!(wal_settings.member_locator_concurrency, 12);
        assert_eq!(wal_settings.rollup_interval, 24);
        assert!(!wal_settings.async_rollup);

        let control = Arc::new(object_store::memory::InMemory::new());
        let data: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let opened_bucket = Arc::new(Mutex::new(None));
        let opens = Arc::new(AtomicUsize::new(0));
        let opener = Arc::new(StaticCredentialsOpener::from_fn({
            let data = Arc::clone(&data);
            let opened_bucket = Arc::clone(&opened_bucket);
            let opens = Arc::clone(&opens);
            move |bucket| {
                *opened_bucket.lock().unwrap() = Some(bucket);
                opens.fetch_add(1, Ordering::SeqCst);
                Ok(ObjectStoreBlob::new(Arc::clone(&data)))
            }
        }));
        let storage = router(control).with_runtime_config(opener, wal_settings);
        let a = assignment("tenant-cfg", "customer-space-cfg");
        let client = storage
            .load(&a)
            .await
            .expect("load uses custom runtime opener");
        assert_eq!(opens.load(Ordering::SeqCst), 1);
        assert_eq!(
            opened_bucket.lock().unwrap().as_deref(),
            Some("customer-space-cfg")
        );
        assert_eq!(client.assignment.bucket, "customer-space-cfg");
    }

    #[tokio::test]
    async fn tenant_storage_stripes_dedicated_multi_bucket_pool_per_tenant() {
        use object_store::memory::InMemory;
        use std::collections::HashMap;

        let control = Arc::new(InMemory::new());
        let buckets: HashMap<String, Arc<InMemory>> = (0..4)
            .map(|i| (format!("tenant-pool-{i}"), Arc::new(InMemory::new())))
            .collect();
        let opener = Arc::new(StaticCredentialsOpener::from_fn({
            let buckets = buckets.clone();
            move |bucket| {
                let mem = buckets.get(&bucket).ok_or_else(|| Error::NotFound)?.clone();
                Ok(ObjectStoreBlob::new(mem))
            }
        }));
        let storage = Arc::new(
            router(control)
                .with_runtime_config(
                    opener,
                    WalMetadataSettings {
                        member_locator_concurrency: 4,
                        collapsed_direct: false,
                        rollup_interval: 1,
                        async_rollup: false,
                    },
                )
                .with_tenant_bucket_pool(
                    "tenant-striped",
                    (0..4).map(|i| format!("tenant-pool-{i}")).collect(),
                ),
        );
        let a = assignment("tenant-striped", "tenant-pool-0");
        let _client = storage.load(&a).await.unwrap();
        let routed = storage.adapters(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        for i in 0..16 {
            let p = ObjectPath::from(format!(
                "v1/tenants/tenant-striped/indexes/shard-{i:02}/wal/w1"
            ));
            routed
                .conditional_backend()
                .put(&p, bytes::Bytes::from_static(b"ok").into())
                .await
                .unwrap();
        }
        let mut non_empty_buckets = 0usize;
        let prefix = ObjectPath::from("v1/tenants/tenant-striped/indexes");
        for mem in buckets.values() {
            if !mem.list(Some(&prefix)).collect::<Vec<_>>().await.is_empty() {
                non_empty_buckets += 1;
            }
        }
        assert_eq!(non_empty_buckets, 4);

        // Verify per-tenant bucket pool lookup + placement pinning across client reloads.
        assert_eq!(
            storage.bucket_pool_for_tenant("tenant-striped"),
            (0..4)
                .map(|i| format!("tenant-pool-{i}"))
                .collect::<Vec<_>>()
        );
        let pinned_rec = crate::catalog::IndexRecord {
            bucket: "tenant-pool-0".into(),
            name: "pinned-idx".into(),
            id: crate::model::IndexId {
                tenant: "tenant-striped".into(),
                index: "shard-pin-00".into(),
            },
            shard_ids: vec![crate::model::IndexId {
                tenant: "tenant-striped".into(),
                index: "shard-pin-00".into(),
            }],
            shard_buckets: vec!["tenant-pool-3".into()],
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: crate::model::IndexSchema {
                version: crate::model::FORMAT_VERSION,
                dimension: 4,
                metric: crate::model::Metric::Cosine,
            },
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: Default::default(),
        };
        storage.register_index_placement(&pinned_rec);
        let pin_path = ObjectPath::from("v1/tenants/tenant-striped/indexes/shard-pin-00/wal/w1");
        routed
            .conditional_backend()
            .put(&pin_path, bytes::Bytes::from_static(b"pin").into())
            .await
            .unwrap();
        assert!(buckets["tenant-pool-3"].get(&pin_path).await.is_ok());
    }

    #[tokio::test]
    async fn async_bucket_opener_rotates_on_permission_denied_without_permit_leaks() {
        use futures::future::BoxFuture;
        use object_store::memory::InMemory;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Clone, Debug)]
        struct PermDeniedAfterRotate {
            inner: Arc<dyn ObjectStore>,
            fail_get: Arc<AtomicBool>,
        }

        impl fmt::Display for PermDeniedAfterRotate {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "PermDeniedAfterRotate")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for PermDeniedAfterRotate {
            async fn put_opts(
                &self,
                l: &ObjectPath,
                p: PutPayload,
                o: PutOptions,
            ) -> object_store::Result<PutResult> {
                self.inner.put_opts(l, p, o).await
            }
            async fn put_multipart_opts(
                &self,
                l: &ObjectPath,
                o: PutMultipartOptions,
            ) -> object_store::Result<Box<dyn MultipartUpload>> {
                self.inner.put_multipart_opts(l, o).await
            }
            async fn get_opts(
                &self,
                l: &ObjectPath,
                o: GetOptions,
            ) -> object_store::Result<GetResult> {
                if self.fail_get.load(Ordering::SeqCst) {
                    return Err(object_store::Error::PermissionDenied {
                        path: l.to_string(),
                        source: "expired STS token".into(),
                    });
                }
                self.inner.get_opts(l, o).await
            }
            async fn get_ranges(
                &self,
                l: &ObjectPath,
                r: &[std::ops::Range<u64>],
            ) -> object_store::Result<Vec<bytes::Bytes>> {
                self.inner.get_ranges(l, r).await
            }
            fn delete_stream(
                &self,
                p: BoxStream<'static, object_store::Result<ObjectPath>>,
            ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
                self.inner.delete_stream(p)
            }
            fn list(
                &self,
                p: Option<&ObjectPath>,
            ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
                self.inner.list(p)
            }
            async fn list_with_delimiter(
                &self,
                p: Option<&ObjectPath>,
            ) -> object_store::Result<ListResult> {
                self.inner.list_with_delimiter(p).await
            }
            async fn copy_opts(
                &self,
                f: &ObjectPath,
                t: &ObjectPath,
                o: CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(f, t, o).await
            }
        }

        struct RotatingOpener {
            opens: AtomicUsize,
            requests: Mutex<Vec<BucketOpenRequest>>,
            backing: Arc<InMemory>,
            fail_first_reads: Arc<AtomicBool>,
        }

        #[async_trait::async_trait]
        impl BucketStoreOpener for RotatingOpener {
            async fn open(&self, request: BucketOpenRequest) -> Result<ObjectStoreBlob> {
                let gen_idx = self.opens.fetch_add(1, Ordering::SeqCst);
                self.requests.lock().unwrap().push(request);
                let store: Arc<dyn ObjectStore> = Arc::new(PermDeniedAfterRotate {
                    inner: Arc::clone(&self.backing) as Arc<dyn ObjectStore>,
                    fail_get: if gen_idx == 0 {
                        Arc::clone(&self.fail_first_reads)
                    } else {
                        Arc::new(AtomicBool::new(false))
                    },
                });
                Ok(ObjectStoreBlob::new(store))
            }
        }

        let control = Arc::new(InMemory::new());
        let backing = Arc::new(InMemory::new());
        let fail_first_reads = Arc::new(AtomicBool::new(false));
        let opener = Arc::new(RotatingOpener {
            opens: AtomicUsize::new(0),
            requests: Mutex::new(Vec::new()),
            backing: Arc::clone(&backing),
            fail_first_reads: Arc::clone(&fail_first_reads),
        });

        control
            .put(
                &ObjectPath::from("directory/tenants/tenant-rot.json"),
                serde_json::json!({
                    "format_version": 1,
                    "revision": 1,
                    "enabled": true,
                    "namespace": "serving",
                    "tenant": "tenant-rot",
                    "bucket": "rot-bucket-0"
                })
                .to_string()
                .into(),
            )
            .await
            .unwrap();

        let storage = Arc::new(router(control).with_bucket_opener(opener.clone()));
        assert_eq!(storage.permits.available_permits(), 2);

        let reads = Adapter(Arc::clone(&storage), false);
        let obj_key = ObjectPath::from("v1/tenants/tenant-rot/indexes/idx-0/wal/w1");
        backing
            .put(&obj_key, bytes::Bytes::from_static(b"hello-rot").into())
            .await
            .unwrap();

        // Warm first client (generation 0) and open an active in-flight stream holding client v0.
        let held_stream = reads.get(&obj_key).await.unwrap();
        assert_eq!(storage.permits.available_permits(), 1);
        assert_eq!(opener.opens.load(Ordering::SeqCst), 1);

        // Expire credentials on generation 0 while `held_stream` is still active; concurrent reads
        // must evict v0, open generation 1 seamlessly, and return `held_stream`'s permit when dropped.
        fail_first_reads.store(true, Ordering::SeqCst);
        let read_fut: BoxFuture<'_, _> =
            Box::pin(async { reads.get(&obj_key).await.unwrap().bytes().await.unwrap() });
        assert_eq!(read_fut.await.as_ref(), b"hello-rot");
        assert_eq!(opener.opens.load(Ordering::SeqCst), 2);
        // Active `held_stream` still holds gen-0 permit, plus gen-1 cached permit => 0 available.
        assert_eq!(storage.permits.available_permits(), 0);

        // Drain held stream from generation 0 -> its permit is cleanly released back to the pool.
        assert_eq!(held_stream.bytes().await.unwrap().as_ref(), b"hello-rot");
        assert_eq!(storage.permits.available_permits(), 1);

        // Explicit invalidate_tenant drops remaining cached client permit cleanly.
        storage.invalidate_tenant("tenant-rot");
        assert!(storage.cached("tenant-rot").is_none());
        assert_eq!(storage.permits.available_permits(), 2);
    }

    #[tokio::test]
    async fn reload_tenant_bucket_pools_expands_1_to_2_to_4_and_preserves_pinned_placements() {
        use object_store::memory::InMemory;
        use std::collections::HashMap;

        let control = Arc::new(InMemory::new());
        let buckets: HashMap<String, Arc<InMemory>> = (0..4)
            .map(|i| (format!("reload-pool-{i}"), Arc::new(InMemory::new())))
            .collect();
        let opener = Arc::new(StaticCredentialsOpener::from_fn({
            let buckets = buckets.clone();
            move |bucket| {
                let mem = buckets.get(&bucket).ok_or(Error::NotFound)?.clone();
                Ok(ObjectStoreBlob::new(mem))
            }
        }));
        let storage = Arc::new(router(control).with_bucket_opener(opener));
        let a = assignment("tenant-reload", "reload-pool-0");

        // 1-bucket initial load.
        drop(storage.load(&a).await.unwrap());
        let routed = storage.adapters(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        assert_eq!(
            storage.bucket_pool_for_tenant("tenant-reload"),
            vec!["reload-pool-0".to_string()]
        );

        // Expand 1 -> 2 buckets dynamically, pin a shard on reload-pool-1, verify invalid input fails closed.
        assert!(
            storage
                .reload_tenant_bucket_pools(HashMap::from([(
                    "tenant-reload".into(),
                    vec!["reload-pool-0".into(), "reload-pool-0".into()],
                )]))
                .is_err()
        );
        assert_eq!(
            storage.bucket_pool_for_tenant("tenant-reload"),
            vec!["reload-pool-0".to_string()]
        );

        storage
            .reload_tenant_bucket_pools(HashMap::from([(
                "tenant-reload".into(),
                vec!["reload-pool-0".into(), "reload-pool-1".into()],
            )]))
            .unwrap();
        let c2 = storage.load(&a).await.unwrap();
        assert_eq!(c2.bucket_pool, vec!["reload-pool-0", "reload-pool-1"]);
        drop(c2);

        // Pin `shard-keep-1` specifically to `reload-pool-1` (ordinal 1), even when modulo-4 might differ.
        let shard_keep = (0..128)
            .map(|i| format!("shard-keep-{i:03}"))
            .find(|s| s3v_format::bucket_index_for_index(s, 4) != 1)
            .unwrap();
        let pin_rec = crate::catalog::IndexRecord {
            bucket: "reload-pool-0".into(),
            name: "keep-idx".into(),
            id: crate::model::IndexId {
                tenant: "tenant-reload".into(),
                index: shard_keep.clone(),
            },
            shard_ids: vec![crate::model::IndexId {
                tenant: "tenant-reload".into(),
                index: shard_keep.clone(),
            }],
            shard_buckets: vec!["reload-pool-1".into()],
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: crate::model::IndexSchema {
                version: crate::model::FORMAT_VERSION,
                dimension: 4,
                metric: crate::model::Metric::Cosine,
            },
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: Default::default(),
        };
        storage.register_index_placement(&pin_rec);

        // Expand 2 -> 4 buckets while verifying `shard_keep` STILL routes to `reload-pool-1`,
        // and 16 new shards distribute across all 4 buckets.
        storage
            .reload_tenant_bucket_pools(HashMap::from([(
                "tenant-reload".into(),
                (0..4).map(|i| format!("reload-pool-{i}")).collect(),
            )]))
            .unwrap();
        let c4 = storage.load(&a).await.unwrap();
        assert_eq!(c4.bucket_pool.len(), 4);
        drop(c4);

        let keep_path = ObjectPath::from(format!(
            "v1/tenants/tenant-reload/indexes/{shard_keep}/wal/w1"
        ));
        routed
            .conditional_backend()
            .put(&keep_path, bytes::Bytes::from_static(b"keep").into())
            .await
            .unwrap();
        assert!(buckets["reload-pool-1"].get(&keep_path).await.is_ok());
        assert!(buckets["reload-pool-0"].get(&keep_path).await.is_err());

        for i in 0..16 {
            let p = ObjectPath::from(format!(
                "v1/tenants/tenant-reload/indexes/shard-exp-{i:02}/wal/w1"
            ));
            routed
                .conditional_backend()
                .put(&p, bytes::Bytes::from_static(b"exp").into())
                .await
                .unwrap();
        }
        let mut non_empty = 0usize;
        let prefix = ObjectPath::from("v1/tenants/tenant-reload/indexes");
        for mem in buckets.values() {
            if !mem.list(Some(&prefix)).collect::<Vec<_>>().await.is_empty() {
                non_empty += 1;
            }
        }
        assert_eq!(non_empty, 4);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn context_factory_maps_continuity_budget_exhaustion_to_lookup_capacity_and_preserves_prior_state()
     {
        use crate::{
            api::{Api, ApiConfig},
            catalog::MemoryCatalog,
            config::keys::{DirectoryKeys, KeyContinuityBudgets},
            crypto::TenantKeyProvider,
            engine::Engine,
            metadata::memory::MemoryMetadata,
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let write_profile = |tenant: &str, key_id: &str, fill: u8| {
            let tmp = root.path().join(format!("{tenant}.tmp"));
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
            std::fs::rename(&tmp, root.path().join(format!("{tenant}.json"))).unwrap();
        };

        write_profile("tenant-a", "v1", 0x11);
        write_profile("tenant-b", "v1", 0x22);

        let keys: Arc<dyn TenantKeyProvider> = Arc::new(
            DirectoryKeys::with_continuity_budgets(
                root.path(),
                KeyContinuityBudgets {
                    max_tenants: 1,
                    max_keys_per_tenant: 64,
                    max_bytes: 2 * 1024 * 1024,
                },
            )
            .unwrap(),
        );

        let control = Arc::new(InMemory::new());
        let opener = Arc::new(StaticCredentialsOpener::from_fn(|_bucket| {
            Ok(ObjectStoreBlob::new(Arc::new(InMemory::new())))
        }));
        let storage = Arc::new(router(control).with_bucket_opener(opener));
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let metadata = Arc::new(MemoryMetadata::new());
        let engine = Arc::new(Engine::new(metadata.clone(), blobs));
        let catalog = Arc::new(MemoryCatalog::new(metadata));
        let api = Arc::new(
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
        );
        let factory = ContextFactory {
            keys: keys.clone(),
            storage,
            api,
        };

        let ctx_a = factory
            .serving_context(&assignment("tenant-a", "bucket-a"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ctx_a.tenant(), "tenant-a");

        // Second tenant exhausts max_tenants=1 and must return LookupError::Capacity,
        // not LookupError::Unavailable.
        let err = match factory
            .serving_context(&assignment("tenant-b", "bucket-b"))
            .await
        {
            Ok(_) => {
                panic!("expected continuity budget exhaustion to return LookupError::Capacity")
            }
            Err(err) => err,
        };
        assert_eq!(err, LookupError::Capacity);

        // Prior continuity state for tenant-a remains intact.
        let ctx_a_again = factory
            .serving_context(&assignment("tenant-a", "bucket-a"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ctx_a_again.tenant(), "tenant-a");
    }
}
