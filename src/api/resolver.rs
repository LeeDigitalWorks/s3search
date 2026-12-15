//! Pod-local resolution before and after SigV4 verification.
use super::{
    Api,
    auth::{CredentialBinding, SigV4Verifier},
};
use async_trait::async_trait;
use futures::FutureExt;
use lru::LruCache;
use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};
use tokio::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupError {
    Busy,
    Capacity,
    Unavailable,
    Denied(crate::policy::TenantStatus),
}
pub type LookupResult<T> = Result<T, LookupError>;

/// The trusted directory selects the API connected to the tenant's backing store.
/// Logical vector bucket names in a request never select physical storage.
pub struct TenantContext {
    tenant: String,
    api: Arc<Api>,
}
impl TenantContext {
    pub fn new(tenant: String, api: Arc<Api>) -> Self {
        Self { tenant, api }
    }
    pub fn tenant(&self) -> &str {
        &self.tenant
    }
    pub(super) fn api(&self) -> &Api {
        &self.api
    }
    pub(super) fn shared_api(&self) -> Arc<Api> {
        self.api.clone()
    }
}

/// The local file may answer authoritatively that an identifier is absent.
pub enum LocalLookup<T> {
    Ready(Option<Arc<T>>),
    NeedsDirectory,
}

#[async_trait]
pub trait TenantResolver: Send + Sync {
    /// Called after signature verification and tenant-context validation.
    fn authenticated_use(&self, _access_key: &str, _tenant: &str) {}

    /// Only return a fresh answer obtainable without waiting for I/O.
    fn local_credential(&self, _key: &str) -> LocalLookup<CredentialBinding> {
        LocalLookup::NeedsDirectory
    }
    fn local_context(&self, _tenant: &str) -> LocalLookup<TenantContext> {
        LocalLookup::NeedsDirectory
    }
    async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>>;
    async fn serving_context(&self, tenant: &str) -> LookupResult<Option<Arc<TenantContext>>>;
}
pub struct FileTenantResolver {
    verifier: Arc<SigV4Verifier>,
    api: Arc<Api>,
}
impl FileTenantResolver {
    pub fn new(verifier: Arc<SigV4Verifier>, api: Arc<Api>) -> Self {
        Self { verifier, api }
    }
    fn file_context(&self, tenant: &str) -> Option<Arc<TenantContext>> {
        self.verifier
            .file_serves(tenant)
            .then(|| Arc::new(TenantContext::new(tenant.into(), self.api.clone())))
    }
}
#[async_trait]
impl TenantResolver for FileTenantResolver {
    fn local_credential(&self, key: &str) -> LocalLookup<CredentialBinding> {
        LocalLookup::Ready(self.verifier.file_credential(key))
    }
    fn local_context(&self, tenant: &str) -> LocalLookup<TenantContext> {
        LocalLookup::Ready(self.file_context(tenant))
    }
    async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
        Ok(self.verifier.file_credential(key))
    }
    async fn serving_context(&self, tenant: &str) -> LookupResult<Option<Arc<TenantContext>>> {
        Ok(self.file_context(tenant))
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Credential(String),
    Tenant(String),
}
#[derive(Clone)]
enum Value {
    Credential(Arc<CredentialBinding>),
    Tenant(Arc<TenantContext>),
}
impl Value {
    fn charge(&self, key: &Key) -> usize {
        let name = match key {
            Key::Credential(k) | Key::Tenant(k) => k,
        };
        // Logical charge for resident resolver entries. Backend pools referenced
        // by a serving context have their own owners and resource budgets.
        128 + name.len()
            + match self {
                Value::Credential(binding) => binding.field_bytes(),
                Value::Tenant(context) => context.tenant.len(),
            }
    }
}
type Answer = LookupResult<Option<Value>>;
struct Entry {
    value: Value,
    expires: Instant,
    refresh_after: Instant,
    charge: usize,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct ResolverStats {
    pub hits: u64,
    pub loads: u64,
    pub joined: u64,
    pub queued: u64,
    pub rejected: u64,
    pub queue_wait: Duration,
    pub evictions: u64,
    pub expired: u64,
    pub refresh_completed: u64,
    pub refresh_failed: u64,
    pub refresh_late: u64,
    pub min_refresh_lead: Option<Duration>,
}
struct FlightEntry {
    id: u64,
    receiver: watch::Receiver<Option<Answer>>,
}

#[derive(Clone)]
struct FlightEpoch {
    id: u64,
    start_epoch: u64,
    key_epoch: u64,
    tenant_epoch: u64,
    known_tenant: Option<String>,
}

struct State {
    resident: LruCache<Key, Entry>,
    flights: HashMap<Key, FlightEntry>,
    credential_tenants: HashMap<String, String>,
    expired_tenants: HashMap<Key, String>,
    next_epoch: u64,
    next_flight_id: u64,
    key_epochs: HashMap<Key, u64>,
    tenant_epochs: HashMap<String, u64>,
    bytes: usize,
    stats: ResolverStats,
}
impl State {
    fn key_tenant(&self, key: &Key, value: Option<&Value>) -> Option<String> {
        match key {
            Key::Tenant(tenant) => Some(tenant.clone()),
            Key::Credential(access_key) => {
                let _ = value;
                self.credential_tenants.get(access_key).cloned()
            }
        }
    }

    fn pop_resident(&mut self, key: &Key) -> Option<Entry> {
        let old = self.resident.pop(key)?;
        self.bytes -= old.charge;
        Some(old)
    }

    fn bump_epoch(&mut self) -> u64 {
        self.next_epoch += 1;
        self.next_epoch
    }

    fn start_flight(&mut self, key: &Key) -> FlightEpoch {
        self.next_flight_id += 1;
        let known_tenant = self.key_tenant(key, None);
        let key_epoch = self.key_epochs.get(key).copied().unwrap_or(0);
        let tenant_epoch = known_tenant
            .as_deref()
            .and_then(|tenant| self.tenant_epochs.get(tenant).copied())
            .unwrap_or(0);
        FlightEpoch {
            id: self.next_flight_id,
            start_epoch: self.next_epoch,
            key_epoch,
            tenant_epoch,
            known_tenant,
        }
    }

    fn is_invalidated(&self, key: &Key, loaded_tenant: Option<&str>, flight: &FlightEpoch) -> bool {
        if self.key_epochs.get(key).copied().unwrap_or(0) != flight.key_epoch {
            return true;
        }
        if let Some(tenant) = loaded_tenant {
            let current = self.tenant_epochs.get(tenant).copied().unwrap_or(0);
            if flight.known_tenant.as_deref() == Some(tenant) {
                return current != flight.tenant_epoch;
            }
            return current > flight.start_epoch;
        }
        false
    }

    fn evict_tenant_mappings(&mut self, tenant: &str, epoch: Option<u64>) {
        let tenant_key = Key::Tenant(tenant.to_owned());
        self.pop_resident(&tenant_key);
        self.expired_tenants.remove(&tenant_key);
        if let Some(ep) = epoch {
            self.tenant_epochs.insert(tenant.to_owned(), ep);
            self.key_epochs.insert(tenant_key.clone(), ep);
            self.flights.remove(&tenant_key);
        }
        let access_keys: Vec<String> = self
            .credential_tenants
            .iter()
            .filter(|(_, mapped)| *mapped == tenant)
            .map(|(ak, _)| ak.clone())
            .collect();
        for ak in access_keys {
            self.credential_tenants.remove(&ak);
            let cred_key = Key::Credential(ak);
            self.pop_resident(&cred_key);
            self.expired_tenants.remove(&cred_key);
            if let Some(ep) = epoch {
                self.key_epochs.insert(cred_key.clone(), ep);
                self.flights.remove(&cred_key);
            }
        }
        self.expired_tenants.retain(|_, mapped| mapped != tenant);
    }

    fn local(&mut self, key: &Key) -> Option<Value> {
        if let Some(entry) = self.resident.get(key) {
            if entry.expires > Instant::now() {
                let value = entry.value.clone();
                self.stats.hits += 1;
                return Some(value);
            }
            let old = self.pop_resident(key).unwrap();
            self.stats.expired += 1;
            if let Some(tenant) = self.key_tenant(key, Some(&old.value)) {
                self.expired_tenants.insert(key.clone(), tenant);
            }
        }
        None
    }
}
type EvictionHook = Arc<dyn Fn(&str) + Send + Sync>;

struct Inner {
    source: Arc<dyn TenantResolver>,
    state: Mutex<State>,
    eviction_hook: RwLock<Option<EvictionHook>>,
    active: Arc<Semaphore>,
    refresh_slot: Arc<Semaphore>,
    refresh_flight: Arc<Semaphore>,
    admitted: Arc<Semaphore>,
    max_bytes: usize,
    ttl: Duration,
    timeout: Duration,
}
pub struct CachedTenantResolver {
    inner: Arc<Inner>,
}

impl CachedTenantResolver {
    pub fn new(
        source: Arc<dyn TenantResolver>,
        active: usize,
        pending: usize,
        max_bytes: usize,
        ttl: Duration,
        timeout: Duration,
    ) -> crate::Result<Self> {
        if active == 0
            || active > Semaphore::MAX_PERMITS
            || pending > Semaphore::MAX_PERMITS.saturating_sub(active)
            || ttl.is_zero()
            || timeout.is_zero()
            || Instant::now().checked_add(ttl).is_none()
        {
            return Err(crate::Error::Invalid("invalid resolver limits".into()));
        }
        let regular = Arc::new(Semaphore::new(active.saturating_sub(1).max(1)));
        let refresh_slot = if active == 1 {
            regular.clone()
        } else {
            Arc::new(Semaphore::new(1))
        };
        Ok(Self {
            inner: Arc::new(Inner {
                source,
                active: regular,
                refresh_slot,
                refresh_flight: Arc::new(Semaphore::new(1)),
                admitted: Arc::new(Semaphore::new(active + pending)),
                max_bytes,
                ttl,
                timeout,
                eviction_hook: RwLock::new(None),
                state: Mutex::new(State {
                    resident: LruCache::unbounded(),
                    flights: HashMap::new(),
                    credential_tenants: HashMap::new(),
                    expired_tenants: HashMap::new(),
                    next_epoch: 0,
                    next_flight_id: 0,
                    key_epochs: HashMap::new(),
                    tenant_epochs: HashMap::new(),
                    bytes: 0,
                    stats: ResolverStats::default(),
                }),
            }),
        })
    }

    pub fn with_eviction_hook(self, hook: EvictionHook) -> Self {
        *self.inner.eviction_hook.write().unwrap() = Some(hook);
        self
    }

    pub fn invalidate_credential(&self, key: &str) {
        let evict_tenant = {
            let mut state = self.inner.state.lock().unwrap();
            let cred_key = Key::Credential(key.to_owned());
            let epoch = state.bump_epoch();
            state.key_epochs.insert(cred_key.clone(), epoch);
            state.pop_resident(&cred_key);
            state.flights.remove(&cred_key);
            let tenant = state
                .credential_tenants
                .remove(key)
                .or_else(|| state.expired_tenants.remove(&cred_key));
            if let Some(tenant) = &tenant {
                state.pop_resident(&Key::Tenant(tenant.clone()));
            }
            tenant
        };
        if let Some(tenant) = evict_tenant
            && let Some(hook) = self.inner.eviction_hook.read().unwrap().as_ref().cloned()
        {
            hook(&tenant);
        }
    }

    pub fn invalidate_tenant(&self, tenant: &str) {
        {
            let mut state = self.inner.state.lock().unwrap();
            let epoch = state.bump_epoch();
            state.evict_tenant_mappings(tenant, Some(epoch));
        }
        if let Some(hook) = self.inner.eviction_hook.read().unwrap().as_ref().cloned() {
            hook(tenant);
        }
    }

    pub fn stats(&self) -> ResolverStats {
        self.inner.state.lock().unwrap().stats
    }
    async fn resolve(&self, key: Key) -> Answer {
        let mut receiver = {
            let inner = &self.inner;
            let mut state = inner.state.lock().unwrap();
            if let Some(value) = state.local(&key) {
                return Ok(Some(value));
            }
            if let Some(receiver) = state.flights.get(&key).map(|f| f.receiver.clone()) {
                state.stats.joined += 1;
                receiver
            } else {
                let Ok(admitted) = inner.admitted.clone().try_acquire_owned() else {
                    state.stats.rejected += 1;
                    return Err(LookupError::Busy);
                };
                // A cold arrival may borrow the refresh slot while no refresh is waiting.
                let active = inner
                    .active
                    .clone()
                    .try_acquire_owned()
                    .or_else(|_| inner.refresh_slot.clone().try_acquire_owned())
                    .ok();
                if active.is_none() {
                    state.stats.queued += 1;
                }
                let epoch = state.start_flight(&key);
                let (sender, receiver) = watch::channel(None);
                state.flights.insert(
                    key.clone(),
                    FlightEntry {
                        id: epoch.id,
                        receiver: receiver.clone(),
                    },
                );
                tokio::spawn(inner.clone().load(
                    key,
                    Load::Cold {
                        _admitted: admitted,
                        active,
                    },
                    epoch,
                    sender,
                    Instant::now(),
                ));
                receiver
            }
        };
        receiver
            .wait_for(|answer| answer.is_some())
            .await
            .map_err(|_| LookupError::Unavailable)?
            .as_ref()
            .unwrap()
            .clone()
    }
}

enum Load {
    Cold {
        _admitted: OwnedSemaphorePermit,
        active: Option<OwnedSemaphorePermit>,
    },
    Refresh {
        _flight: OwnedSemaphorePermit,
        expires: Instant,
    },
}

impl Inner {
    fn refresh_lead(&self) -> Duration {
        (self.ttl / 5).min(Duration::from_secs(5))
    }

    fn maybe_refresh(self: &Arc<Self>, state: &mut State, key: Key, now: Instant) {
        let Some(entry) = state.resident.peek_mut(&key) else {
            return;
        };
        if now < entry.refresh_after || now >= entry.expires {
            return;
        }
        let Ok(flight) = self.refresh_flight.clone().try_acquire_owned() else {
            return;
        };
        let expires = entry.expires;
        // Rate-limit repeated unsuccessful refreshes of the same binding.
        entry.refresh_after = now + (self.refresh_lead() / 4).min(Duration::from_secs(1));
        if state.flights.contains_key(&key) {
            return;
        }
        let epoch = state.start_flight(&key);
        let (sender, receiver) = watch::channel(None);
        state.flights.insert(
            key.clone(),
            FlightEntry {
                id: epoch.id,
                receiver,
            },
        );
        tokio::spawn(self.clone().load(
            key,
            Load::Refresh {
                _flight: flight,
                expires,
            },
            epoch,
            sender,
            now,
        ));
    }

    async fn load(
        self: Arc<Self>,
        key: Key,
        mut load: Load,
        flight_epoch: FlightEpoch,
        sender: watch::Sender<Option<Answer>>,
        started: Instant,
    ) {
        let fetch = async {
            let _active = match &mut load {
                Load::Refresh { .. } => self
                    .refresh_slot
                    .clone()
                    .acquire_owned()
                    .await
                    .map_err(|_| LookupError::Unavailable)?,
                Load::Cold { active, .. } if active.is_some() => active.take().unwrap(),
                Load::Cold { .. } => {
                    let active = self
                        .active
                        .clone()
                        .acquire_owned()
                        .await
                        .map_err(|_| LookupError::Unavailable)?;
                    self.state.lock().unwrap().stats.queue_wait += started.elapsed();
                    active
                }
            };
            self.state.lock().unwrap().stats.loads += 1;
            match &key {
                Key::Credential(id) => self
                    .source
                    .credential(id)
                    .await
                    .map(|v| v.map(Value::Credential)),
                Key::Tenant(id) => self
                    .source
                    .serving_context(id)
                    .await
                    .map(|v| v.map(Value::Tenant)),
            }
        };
        // A cancelled caller cannot strand a flight. A failing directory must
        // release its slot and wake every waiter, even if its adapter panics.
        let bounded = tokio::time::timeout(self.timeout.min(self.ttl), fetch);
        let mut answer = match std::panic::AssertUnwindSafe(bounded).catch_unwind().await {
            Ok(Ok(Ok(value))) if started.elapsed() < self.ttl => Ok(value),
            Ok(Ok(Err(err))) => Err(err),
            _ => Err(LookupError::Unavailable),
        };
        let mut evict = BTreeSet::new();
        {
            let mut state = self.state.lock().unwrap();
            let loaded_tenant = match &answer {
                Ok(Some(Value::Tenant(ctx))) => Some(ctx.tenant().to_owned()),
                _ => state
                    .key_tenant(&key, None)
                    .or_else(|| state.expired_tenants.get(&key).cloned()),
            };
            let invalidated_in_flight =
                state.is_invalidated(&key, loaded_tenant.as_deref(), &flight_epoch);
            if invalidated_in_flight && answer.is_ok() {
                answer = Ok(None);
            }
            // An authoritative absence or denial revokes the entry immediately.
            // A transient outage leaves its original expiry intact.
            let previous = if !invalidated_in_flight
                && (answer.is_ok() || matches!(answer, Err(LookupError::Denied(_))))
            {
                state.pop_resident(&key)
            } else {
                None
            };
            let now = Instant::now();
            match &answer {
                Ok(None) => {
                    let expired_tenant = state.expired_tenants.remove(&key);
                    let prior_tenant = state
                        .key_tenant(&key, previous.as_ref().map(|entry| &entry.value))
                        .or(expired_tenant);
                    if !invalidated_in_flight {
                        if let Some(tenant) = prior_tenant {
                            if matches!(&key, Key::Credential(_)) {
                                state.pop_resident(&Key::Tenant(tenant.clone()));
                            }
                            evict.insert(tenant);
                        }
                        if let Key::Credential(access_key) = &key {
                            state.credential_tenants.remove(access_key);
                        }
                    }
                }
                Ok(Some(new_value)) => {
                    state.expired_tenants.remove(&key);
                    if let Some(previous) = &previous {
                        let changed = match (&previous.value, new_value) {
                            (Value::Credential(old_b), Value::Credential(new_b)) => {
                                old_b.credential_fingerprint() != new_b.credential_fingerprint()
                            }
                            (Value::Tenant(old_ctx), Value::Tenant(new_ctx)) => {
                                old_ctx.tenant() != new_ctx.tenant()
                            }
                            _ => true,
                        };
                        if changed {
                            if let Some(tenant) = state.key_tenant(&key, Some(&previous.value)) {
                                if matches!(&key, Key::Credential(_)) {
                                    state.pop_resident(&Key::Tenant(tenant.clone()));
                                }
                                evict.insert(tenant);
                            }
                            if let Value::Tenant(new_ctx) = new_value {
                                evict.insert(new_ctx.tenant().to_owned());
                            }
                        }
                    }
                }
                Err(LookupError::Denied(status)) => {
                    let expired_tenant = state.expired_tenants.remove(&key);
                    let tenant = state
                        .key_tenant(&key, previous.as_ref().map(|entry| &entry.value))
                        .or(expired_tenant);
                    if *status == crate::policy::TenantStatus::Suspended
                        && let Some(tenant) = tenant
                    {
                        state.evict_tenant_mappings(&tenant, None);
                        evict.insert(tenant);
                    }
                }
                Err(LookupError::Busy | LookupError::Capacity | LookupError::Unavailable) => {
                    if let Some(tenant) = state.expired_tenants.remove(&key) {
                        evict.insert(tenant);
                    }
                }
            }
            if let Load::Refresh { expires, .. } = load {
                if !invalidated_in_flight && answer.is_ok() {
                    state.stats.refresh_completed += 1;
                    if now >= expires {
                        state.stats.refresh_late += 1;
                    }
                    let lead = expires.saturating_duration_since(now);
                    state.stats.min_refresh_lead =
                        Some(state.stats.min_refresh_lead.map_or(lead, |v| v.min(lead)));
                } else {
                    state.stats.refresh_failed += 1;
                }
            }
            if !invalidated_in_flight && let Ok(Some(value)) = &answer {
                let charge = value.charge(&key);
                if charge <= self.max_bytes {
                    while state.bytes > self.max_bytes - charge {
                        let (evicted_key, old) = state
                            .resident
                            .pop_lru()
                            .expect("nonzero charge has an entry");
                        state.bytes -= old.charge;
                        state.stats.evictions += 1;
                        if old.expires <= now
                            && let Some(tenant) = state.key_tenant(&evicted_key, Some(&old.value))
                        {
                            evict.insert(tenant);
                        }
                    }
                    state.bytes += charge;
                    state.resident.put(
                        key.clone(),
                        Entry {
                            value: value.clone(),
                            expires: started + self.ttl,
                            refresh_after: started + (self.ttl - self.refresh_lead()),
                            charge,
                        },
                    );
                }
            }
            if state
                .flights
                .get(&key)
                .is_some_and(|flight| flight.id == flight_epoch.id)
            {
                state.flights.remove(&key);
            }
        }
        if !evict.is_empty()
            && let Some(hook) = self.eviction_hook.read().unwrap().as_ref().cloned()
        {
            for tenant in evict {
                hook(&tenant);
            }
        }
        drop(load);
        sender.send_replace(Some(answer));
    }
}

#[async_trait]
impl TenantResolver for CachedTenantResolver {
    fn authenticated_use(&self, access_key: &str, tenant: &str) {
        let mut state = self.inner.state.lock().unwrap();
        state
            .credential_tenants
            .insert(access_key.into(), tenant.into());
        let now = Instant::now();
        self.inner
            .maybe_refresh(&mut state, Key::Credential(access_key.into()), now);
        self.inner
            .maybe_refresh(&mut state, Key::Tenant(tenant.into()), now);
    }

    fn local_credential(&self, id: &str) -> LocalLookup<CredentialBinding> {
        match self
            .inner
            .state
            .lock()
            .unwrap()
            .local(&Key::Credential(id.into()))
        {
            Some(Value::Credential(binding)) => LocalLookup::Ready(Some(binding)),
            _ => LocalLookup::NeedsDirectory,
        }
    }
    fn local_context(&self, id: &str) -> LocalLookup<TenantContext> {
        match self
            .inner
            .state
            .lock()
            .unwrap()
            .local(&Key::Tenant(id.into()))
        {
            Some(Value::Tenant(ctx)) => LocalLookup::Ready(Some(ctx)),
            _ => LocalLookup::NeedsDirectory,
        }
    }
    async fn credential(&self, id: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
        match self.resolve(Key::Credential(id.into())).await? {
            Some(Value::Credential(binding)) => Ok(Some(binding)),
            None => Ok(None),
            _ => Err(LookupError::Unavailable),
        }
    }
    async fn serving_context(&self, id: &str) -> LookupResult<Option<Arc<TenantContext>>> {
        match self.resolve(Key::Tenant(id.into())).await? {
            Some(Value::Tenant(context)) => Ok(Some(context)),
            None => Ok(None),
            _ => Err(LookupError::Unavailable),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api::{Api, ApiConfig},
        catalog::MemoryCatalog,
        engine::Engine,
        metadata::memory::MemoryMetadata,
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use zeroize::Zeroizing;

    struct MockDirectory {
        credentials: Mutex<HashMap<String, (String, Zeroizing<String>)>>,
        tenants: Mutex<HashMap<String, Arc<TenantContext>>>,
    }

    impl MockDirectory {
        fn new() -> Self {
            Self {
                credentials: Mutex::new(HashMap::new()),
                tenants: Mutex::new(HashMap::new()),
            }
        }
    }

    #[async_trait]
    impl TenantResolver for MockDirectory {
        async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
            let entry = self.credentials.lock().unwrap().get(key).cloned();
            Ok(entry.map(|(tenant, secret)| {
                Arc::new(CredentialBinding::from_secret(key.into(), tenant, secret).unwrap())
            }))
        }

        async fn serving_context(&self, tenant: &str) -> LookupResult<Option<Arc<TenantContext>>> {
            Ok(self.tenants.lock().unwrap().get(tenant).cloned())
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

    #[tokio::test]
    async fn eviction_hook_fires_on_revocation_expiry_and_credential_rotation() {
        tokio::time::pause();
        let source = Arc::new(MockDirectory::new());
        let api = dummy_api();
        source.credentials.lock().unwrap().insert(
            "ak-1".into(),
            (
                "tenant-a".into(),
                Zeroizing::new("secret-alpha-000001".into()),
            ),
        );
        source.tenants.lock().unwrap().insert(
            "tenant-a".into(),
            Arc::new(TenantContext::new("tenant-a".into(), api.clone())),
        );
        source.credentials.lock().unwrap().insert(
            "ak-2".into(),
            (
                "tenant-b".into(),
                Zeroizing::new("secret-bravo-000001".into()),
            ),
        );
        source.tenants.lock().unwrap().insert(
            "tenant-b".into(),
            Arc::new(TenantContext::new("tenant-b".into(), api)),
        );

        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let hook_evicted = evicted.clone();
        let resolver = CachedTenantResolver::new(
            source.clone(),
            4,
            4,
            1024 * 1024,
            Duration::from_secs(30),
            Duration::from_secs(5),
        )
        .unwrap()
        .with_eviction_hook(Arc::new(move |tenant| {
            hook_evicted.lock().unwrap().push(tenant.to_owned());
        }));

        // Populate both credential and tenant entries and record credential->tenant link.
        assert!(resolver.credential("ak-1").await.unwrap().is_some());
        assert!(
            resolver
                .serving_context("tenant-a")
                .await
                .unwrap()
                .is_some()
        );
        resolver.authenticated_use("ak-1", "tenant-a");
        assert!(resolver.credential("ak-2").await.unwrap().is_some());
        assert!(
            resolver
                .serving_context("tenant-b")
                .await
                .unwrap()
                .is_some()
        );
        resolver.authenticated_use("ak-2", "tenant-b");
        assert!(evicted.lock().unwrap().is_empty());

        // 1a. Same-length secret rotation during refresh still triggers eviction via SHA-256 fingerprint.
        source.credentials.lock().unwrap().insert(
            "ak-1".into(),
            (
                "tenant-a".into(),
                Zeroizing::new("secret-alpha-000002".into()),
            ),
        );
        tokio::time::advance(Duration::from_secs(26)).await;
        resolver.authenticated_use("ak-1", "tenant-a");
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert!(evicted.lock().unwrap().contains(&"tenant-a".to_owned()));
        evicted.lock().unwrap().clear();

        // Repopulate tenant-a entry before length-changing rotation check.
        assert!(
            resolver
                .serving_context("tenant-a")
                .await
                .unwrap()
                .is_some()
        );
        resolver.authenticated_use("ak-1", "tenant-a");

        // 1b. Credential length/identity rotation during refresh triggers eviction.
        source.credentials.lock().unwrap().insert(
            "ak-1".into(),
            (
                "tenant-a".into(),
                Zeroizing::new("rotated-much-longer-secret-v2".into()),
            ),
        );
        tokio::time::advance(Duration::from_secs(26)).await;
        resolver.authenticated_use("ak-1", "tenant-a");
        // Yield so background refresh flight finishes.
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert!(evicted.lock().unwrap().contains(&"tenant-a".to_owned()));
        evicted.lock().unwrap().clear();

        // 2. Expiry followed by absent entry ("expired-and-gone") fires eviction for tenant-b.
        source.tenants.lock().unwrap().remove("tenant-b");
        tokio::time::advance(Duration::from_secs(31)).await;
        assert!(
            resolver
                .serving_context("tenant-b")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-b".to_owned()]);
        evicted.lock().unwrap().clear();

        // 3. Direct credential revocation (while still resident before expiry) evicts tenant-a.
        assert!(resolver.credential("ak-1").await.unwrap().is_some());
        assert!(
            resolver
                .serving_context("tenant-a")
                .await
                .unwrap()
                .is_some()
        );
        source.credentials.lock().unwrap().remove("ak-1");
        tokio::time::advance(Duration::from_secs(26)).await;
        resolver.authenticated_use("ak-1", "tenant-a");
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert!(evicted.lock().unwrap().contains(&"tenant-a".to_owned()));
    }

    #[tokio::test]
    async fn invalidate_credential_and_tenant_fence_inflight_loads_without_stale_resurrection() {
        use tokio::sync::Notify;

        struct RacingDirectory {
            first_cred_entered: Notify,
            first_cred_release: Notify,
            cred_calls: std::sync::atomic::AtomicUsize,
            cred_secret: Mutex<String>,
            first_tenant_entered: Notify,
            first_tenant_release: Notify,
            tenant_calls: std::sync::atomic::AtomicUsize,
            tenant_ctx: Mutex<Arc<TenantContext>>,
        }

        #[async_trait]
        impl TenantResolver for RacingDirectory {
            async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
                let call = self
                    .cred_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if call == 0 {
                    self.first_cred_entered.notify_one();
                    self.first_cred_release.notified().await;
                }
                let secret = self.cred_secret.lock().unwrap().clone();
                Ok(Some(Arc::new(
                    CredentialBinding::from_secret(
                        key.into(),
                        "tenant-a".into(),
                        Zeroizing::new(secret),
                    )
                    .unwrap(),
                )))
            }

            async fn serving_context(
                &self,
                _tenant: &str,
            ) -> LookupResult<Option<Arc<TenantContext>>> {
                let call = self
                    .tenant_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if call == 0 {
                    self.first_tenant_entered.notify_one();
                    self.first_tenant_release.notified().await;
                }
                Ok(Some(self.tenant_ctx.lock().unwrap().clone()))
            }
        }

        let api_old = dummy_api();
        let api_new = dummy_api();
        let source = Arc::new(RacingDirectory {
            first_cred_entered: Notify::new(),
            first_cred_release: Notify::new(),
            cred_calls: std::sync::atomic::AtomicUsize::new(0),
            cred_secret: Mutex::new("secret-generation-111111".into()),
            first_tenant_entered: Notify::new(),
            first_tenant_release: Notify::new(),
            tenant_calls: std::sync::atomic::AtomicUsize::new(0),
            tenant_ctx: Mutex::new(Arc::new(TenantContext::new("tenant-a".into(), api_old))),
        });
        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let hook_evicted = evicted.clone();
        let resolver = Arc::new(
            CachedTenantResolver::new(
                source.clone(),
                4,
                4,
                1024 * 1024,
                Duration::from_secs(30),
                Duration::from_secs(5),
            )
            .unwrap()
            .with_eviction_hook(Arc::new(move |tenant| {
                hook_evicted.lock().unwrap().push(tenant.to_owned());
            })),
        );

        // 1. Concurrent load vs invalidate_credential:
        let r1 = resolver.clone();
        let cred_flight_1 = tokio::spawn(async move { r1.credential("ak-race").await });
        source.first_cred_entered.notified().await;

        // Simulate prior authenticated association + secret rotation before invalidation.
        resolver.authenticated_use("ak-race", "tenant-a");
        *source.cred_secret.lock().unwrap() = "secret-generation-222222".into();
        resolver.invalidate_credential("ak-race");
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_owned()]);
        evicted.lock().unwrap().clear();

        // New request starts Flight 2 and populates the new secret while Flight 1 is still blocked.
        let cred_2 = resolver.credential("ak-race").await.unwrap().unwrap();
        let expected_fp = CredentialBinding::from_secret(
            "ak-race".into(),
            "tenant-a".into(),
            Zeroizing::new("secret-generation-222222".into()),
        )
        .unwrap()
        .credential_fingerprint();
        assert_eq!(cred_2.credential_fingerprint(), expected_fp);

        // Unblock Flight 1; it must NOT overwrite Flight 2's resident entry and must return Ok(None).
        *source.cred_secret.lock().unwrap() = "secret-generation-stale1".into();
        source.first_cred_release.notify_one();
        assert!(cred_flight_1.await.unwrap().unwrap().is_none());

        let LocalLookup::Ready(Some(resident_cred)) = resolver.local_credential("ak-race") else {
            panic!("expected Flight 2 credential to stay resident");
        };
        assert_eq!(resident_cred.credential_fingerprint(), expected_fp);

        // 2. Concurrent load vs invalidate_tenant:
        let r2 = resolver.clone();
        let tenant_flight_1 = tokio::spawn(async move { r2.serving_context("tenant-a").await });
        source.first_tenant_entered.notified().await;

        resolver.authenticated_use("ak-race", "tenant-a");
        *source.tenant_ctx.lock().unwrap() =
            Arc::new(TenantContext::new("tenant-a".into(), api_new.clone()));
        resolver.invalidate_tenant("tenant-a");
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_owned()]);
        assert!(matches!(
            resolver.local_credential("ak-race"),
            LocalLookup::NeedsDirectory
        ));

        let ctx_2 = resolver.serving_context("tenant-a").await.unwrap().unwrap();
        assert!(Arc::ptr_eq(&ctx_2.shared_api(), &api_new));

        source.first_tenant_release.notify_one();
        assert!(tenant_flight_1.await.unwrap().unwrap().is_none());

        let LocalLookup::Ready(Some(resident_ctx)) = resolver.local_context("tenant-a") else {
            panic!("expected Flight 2 tenant context to stay resident");
        };
        assert!(Arc::ptr_eq(&resident_ctx.shared_api(), &api_new));
    }

    #[tokio::test]
    async fn denied_status_evicts_stale_entries_and_suspended_fires_eviction_hook() {
        use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

        struct PolicyDirectory {
            api: Arc<Api>,
            mode: AtomicU8, // 0 = active, 1 = read_only, 2 = suspended
            fail_cred_suspended: AtomicBool,
        }

        #[async_trait]
        impl TenantResolver for PolicyDirectory {
            async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
                if self.fail_cred_suspended.load(Ordering::Acquire) {
                    return Err(LookupError::Denied(crate::policy::TenantStatus::Suspended));
                }
                Ok(Some(Arc::new(
                    CredentialBinding::from_secret(
                        key.into(),
                        "tenant-a".into(),
                        Zeroizing::new("secret-active-000001".into()),
                    )
                    .unwrap(),
                )))
            }

            async fn serving_context(
                &self,
                tenant: &str,
            ) -> LookupResult<Option<Arc<TenantContext>>> {
                match self.mode.load(Ordering::Acquire) {
                    1 => Err(LookupError::Denied(crate::policy::TenantStatus::ReadOnly)),
                    2 => Err(LookupError::Denied(crate::policy::TenantStatus::Suspended)),
                    _ => Ok(Some(Arc::new(TenantContext::new(
                        tenant.into(),
                        self.api.clone(),
                    )))),
                }
            }
        }

        tokio::time::pause();
        let source = Arc::new(PolicyDirectory {
            api: dummy_api(),
            mode: AtomicU8::new(0),
            fail_cred_suspended: AtomicBool::new(false),
        });
        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let hook_evicted = evicted.clone();
        let resolver = CachedTenantResolver::new(
            source.clone(),
            4,
            4,
            1024 * 1024,
            Duration::from_secs(30),
            Duration::from_secs(5),
        )
        .unwrap()
        .with_eviction_hook(Arc::new(move |tenant| {
            hook_evicted.lock().unwrap().push(tenant.to_owned());
        }));

        assert!(resolver.credential("ak-1").await.unwrap().is_some());
        assert!(
            resolver
                .serving_context("tenant-a")
                .await
                .unwrap()
                .is_some()
        );
        resolver.authenticated_use("ak-1", "tenant-a");

        // Trigger refresh after ReadOnly policy change -> resident entry evicted on Denied.
        source.mode.store(1, Ordering::Release);
        tokio::time::advance(Duration::from_secs(26)).await;
        for _ in 0..2 {
            resolver.authenticated_use("ak-1", "tenant-a");
            for _ in 0..10 {
                tokio::task::yield_now().await;
            }
        }
        assert!(matches!(
            resolver.local_context("tenant-a"),
            LocalLookup::NeedsDirectory
        ));
        assert!(matches!(
            resolver.serving_context("tenant-a").await,
            Err(LookupError::Denied(crate::policy::TenantStatus::ReadOnly))
        ));
        assert!(evicted.lock().unwrap().is_empty());

        // Trigger Suspended on credential refresh -> pops both credential & tenant and invokes eviction_hook.
        source.mode.store(2, Ordering::Release);
        source.fail_cred_suspended.store(true, Ordering::Release);
        tokio::time::advance(Duration::from_secs(26)).await;
        resolver.authenticated_use("ak-1", "tenant-a");
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_owned()]);
        assert!(matches!(
            resolver.local_credential("ak-1"),
            LocalLookup::NeedsDirectory
        ));
        assert!(matches!(
            resolver.credential("ak-1").await,
            Err(LookupError::Denied(crate::policy::TenantStatus::Suspended))
        ));
    }
}
