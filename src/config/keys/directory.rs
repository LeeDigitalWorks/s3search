//! Private, provider-backed tenant profiles for a dynamic serving directory.
//!
//! Migrating a tenant between classical (`alg_id = 1`) and hybrid (`alg_id = 2`)
//! envelopes MUST introduce a fresh `key_id` as `current_key_id` while retaining
//! the historical `key_id` with its original algorithm. Directory-backed reloads
//! enforce active-key, algorithm, and key-material continuity across reloads.
use super::{KeyContinuityBudgets, KeyContinuityRegistry, KeyProfile};
use crate::{
    Error, Result,
    config::ProjectedSecretRoot,
    crypto::{
        DataKey, EnvelopeAlgorithm, EnvelopeCodec, KeyContext, KeyManager, SecretKey,
        TenantChangeHook, TenantKeyProvider, WrappedKey,
    },
};
use async_trait::async_trait;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};
use tokio::{sync::Semaphore, time::Instant};

const MAX_CACHED_PROFILES: usize = 32;
const MAX_CACHED_PROFILE_BYTES: usize = 4 * super::MAX_PRIVATE_PROFILE_BYTES;
const MAX_STALE_FINGERPRINTS: usize = MAX_CACHED_PROFILES * 4;
const PROFILE_TTL: Duration = Duration::from_secs(30);

struct CachedProfile {
    keys: Arc<dyn KeyManager>,
    expires: Instant,
    last_used: Instant,
    profile_bytes: usize,
    fingerprint: [u8; 32],
}

pub struct DirectoryKeys {
    root: ProjectedSecretRoot,
    cached: Mutex<BTreeMap<String, CachedProfile>>,
    stale_fingerprints: Mutex<BTreeMap<String, [u8; 32]>>,
    continuity: Mutex<KeyContinuityRegistry>,
    loading: Arc<Semaphore>,
    on_tenant_change: OnceLock<TenantChangeHook>,
}

impl DirectoryKeys {
    pub fn open(root: &Path) -> Result<Self> {
        Self::with_continuity_budgets(root, KeyContinuityBudgets::default())
    }

    pub(crate) fn with_continuity_budgets(
        root: &Path,
        budgets: KeyContinuityBudgets,
    ) -> Result<Self> {
        Ok(Self {
            root: ProjectedSecretRoot::open(root)?,
            cached: Mutex::new(BTreeMap::new()),
            stale_fingerprints: Mutex::new(BTreeMap::new()),
            continuity: Mutex::new(KeyContinuityRegistry::with_budgets(budgets)),
            loading: Arc::new(Semaphore::new(1)),
            on_tenant_change: OnceLock::new(),
        })
    }

    pub fn set_eviction_hook(&self, hook: TenantChangeHook) {
        let _ = self.on_tenant_change.set(hook);
    }

    fn notify_tenant_change(&self, tenant: &str) {
        if let Some(hook) = self.on_tenant_change.get() {
            hook(tenant);
        }
    }

    fn retain_active_profiles(
        cached: &mut BTreeMap<String, CachedProfile>,
        stale: &mut BTreeMap<String, [u8; 32]>,
        now: Instant,
    ) -> Vec<String> {
        let expired: Vec<String> = cached
            .iter()
            .filter(|(_, profile)| profile.expires <= now)
            .map(|(tenant, _)| tenant.clone())
            .collect();
        let mut evicted_stale = Vec::new();
        for tenant in expired {
            if let Some(profile) = cached.remove(&tenant) {
                while stale.len() >= MAX_STALE_FINGERPRINTS {
                    if let Some((evicted_tenant, _)) = stale.pop_first() {
                        evicted_stale.push(evicted_tenant);
                    }
                }
                stale.insert(tenant, profile.fingerprint);
            }
        }
        evicted_stale
    }

    fn cached(&self, tenant: &str) -> Result<Option<Arc<dyn KeyManager>>> {
        let now = Instant::now();
        let (result, evicted_stale) = {
            let mut cached = self.cached.lock().map_err(|_| cache_failed())?;
            let mut stale = self.stale_fingerprints.lock().map_err(|_| cache_failed())?;
            let evicted_stale = Self::retain_active_profiles(&mut cached, &mut stale, now);
            let result = cached.get_mut(tenant).map(|profile| {
                profile.last_used = now;
                profile.keys.clone()
            });
            (result, evicted_stale)
        };
        for victim in evicted_stale {
            self.notify_tenant_change(&victim);
        }
        Ok(result)
    }

    fn take_stale_fingerprint(&self, tenant: &str) -> Option<[u8; 32]> {
        self.stale_fingerprints
            .lock()
            .ok()
            .and_then(|mut stale| stale.remove(tenant))
    }

    pub async fn manager(&self, tenant: &str) -> Result<Arc<dyn KeyManager>> {
        crate::query::validate_request_id(tenant).map_err(|_| Error::Unauthorized)?;
        if let Some(profile) = self.cached(tenant)? {
            return Ok(profile);
        }

        // Coalesce concurrent profile loads. Cached profiles never wait for a cold read.
        let _permit = self
            .loading
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| cache_failed())?;
        if let Some(profile) = self.cached(tenant)? {
            return Ok(profile);
        }
        let loaded_at = Instant::now();
        let bytes = match self
            .root
            .read(&format!("{tenant}.json"), super::MAX_PRIVATE_PROFILE_BYTES)
            .await
        {
            Ok(bytes) => bytes,
            Err(err) => {
                if self.take_stale_fingerprint(tenant).is_some() {
                    self.notify_tenant_change(tenant);
                }
                return Err(err);
            }
        };
        let profile_bytes = bytes.len();
        let fingerprint: [u8; 32] = Sha256::digest(&bytes).into();
        // Zeroization boundary: `bytes` is `Zeroizing<Vec<u8>>` and dropped immediately
        // after `from_key_file`; `serde_json` transient buffers are scoped inside it.
        let mut scoped = match KeyProfile::from_key_file(&bytes, Some(tenant)).await {
            Ok(scoped) => scoped,
            Err(err) => {
                drop(bytes);
                if self.take_stale_fingerprint(tenant).is_some() {
                    self.notify_tenant_change(tenant);
                }
                return Err(err);
            }
        };
        drop(bytes);
        let (Some(manager), Some(snapshot)) = (
            scoped.tenants.remove(tenant),
            scoped.continuity_snapshots.remove(tenant),
        ) else {
            if self.take_stale_fingerprint(tenant).is_some() {
                self.notify_tenant_change(tenant);
            }
            return Err(Error::Unauthorized);
        };
        let expires = loaded_at + PROFILE_TTL;
        let now = Instant::now();
        let mut evicted = Vec::new();
        let evicted_stale;
        let prev_fingerprint;
        {
            let mut cached = self.cached.lock().map_err(|_| cache_failed())?;
            let mut stale = self.stale_fingerprints.lock().map_err(|_| cache_failed())?;
            let mut continuity = self.continuity.lock().map_err(|_| cache_failed())?;
            evicted_stale = Self::retain_active_profiles(&mut cached, &mut stale, now);
            if let Err(err) = continuity.apply_tenant(tenant, snapshot) {
                let expired_evict = stale.remove(tenant).is_some();
                drop(continuity);
                drop(stale);
                drop(cached);
                for victim in evicted_stale {
                    self.notify_tenant_change(&victim);
                }
                if expired_evict {
                    self.notify_tenant_change(tenant);
                }
                return Err(err);
            }
            prev_fingerprint = stale
                .remove(tenant)
                .or_else(|| cached.get(tenant).map(|profile| profile.fingerprint));
            let mut used: usize = cached.values().map(|profile| profile.profile_bytes).sum();
            while cached.len() >= MAX_CACHED_PROFILES
                || used + profile_bytes > MAX_CACHED_PROFILE_BYTES
            {
                let victim = cached
                    .iter()
                    .min_by_key(|(_, profile)| profile.last_used)
                    .map(|(tenant, _)| tenant.clone())
                    .ok_or_else(cache_failed)?;
                used -= cached
                    .remove(&victim)
                    .ok_or_else(cache_failed)?
                    .profile_bytes;
                stale.remove(&victim);
                evicted.push(victim);
            }
            cached.insert(
                tenant.to_owned(),
                CachedProfile {
                    keys: manager.clone(),
                    expires,
                    last_used: now,
                    profile_bytes,
                    fingerprint,
                },
            );
        }
        for victim in evicted_stale {
            self.notify_tenant_change(&victim);
        }
        if prev_fingerprint.is_some_and(|prev| prev != fingerprint) {
            self.notify_tenant_change(tenant);
        }
        for victim in evicted {
            self.notify_tenant_change(&victim);
        }
        Ok(manager)
    }
}

fn cache_failed() -> Error {
    Error::Dependency("encryption profile cache unavailable".into())
}

#[async_trait]
impl KeyManager for DirectoryKeys {
    fn max_concurrent_operations(&self) -> usize {
        self.cached
            .lock()
            .ok()
            .and_then(|cached| {
                cached
                    .values()
                    .map(|profile| profile.keys.max_concurrent_operations())
                    .min()
            })
            .unwrap_or(usize::MAX)
    }

    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
        self.manager(&context.index.tenant)
            .await?
            .generate_data_key(context)
            .await
    }

    async fn generate_data_key_for_envelope(
        &self,
        context: &KeyContext,
    ) -> Result<(DataKey, EnvelopeAlgorithm)> {
        self.manager(&context.index.tenant)
            .await?
            .generate_data_key_for_envelope(context)
            .await
    }

    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.manager(&context.index.tenant)
            .await?
            .unwrap_data_key(context, wrapped)
            .await
    }

    async fn unwrap_data_key_for_algorithm(
        &self,
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.manager(&context.index.tenant)
            .await?
            .unwrap_data_key_for_algorithm(context, algorithm, wrapped)
            .await
    }
}

#[async_trait]
impl TenantKeyProvider for DirectoryKeys {
    async fn manager(&self, tenant: &str) -> Result<Arc<dyn KeyManager>> {
        DirectoryKeys::manager(self, tenant).await
    }

    fn set_eviction_hook(&self, hook: TenantChangeHook) {
        DirectoryKeys::set_eviction_hook(self, hook);
    }
}

pub(super) fn codec(
    root: &Path,
    cpu: Option<Arc<Semaphore>>,
    decrypt_cpu: Option<Arc<Semaphore>>,
    encryption_cpu_wait: Duration,
    operations: usize,
) -> Result<(Arc<EnvelopeCodec>, Arc<DirectoryKeys>)> {
    let manager = Arc::new(DirectoryKeys::open(root)?);
    let codec = KeyProfile::codec_for_cpu_with_decrypt(
        manager.clone(),
        cpu,
        decrypt_cpu,
        encryption_cpu_wait,
        operations,
    );
    Ok((codec, manager))
}

#[cfg(all(test, unix))]
mod tests {
    use super::super::test_support::{classical_version, hybrid_version, serialize_single_tenant};
    use super::*;
    use crate::model::IndexId;
    use std::{fs, os::unix::fs::PermissionsExt};
    use zeroize::Zeroizing;

    fn profile(provider: &str, tenant: &str, current: &str) -> Zeroizing<Vec<u8>> {
        serialize_single_tenant(
            provider,
            tenant,
            current,
            vec![
                classical_version("key1", 0x12),
                classical_version("key2", 0x34),
            ],
        )
    }

    fn write(root: &Path, tenant: &str, bytes: impl AsRef<[u8]>) {
        let temporary = root.join("new-profile");
        fs::write(&temporary, bytes.as_ref()).unwrap();
        fs::set_permissions(&temporary, fs::Permissions::from_mode(0o600)).unwrap();
        fs::rename(temporary, root.join(format!("{tenant}.json"))).unwrap();
    }

    fn context(tenant: &str) -> KeyContext {
        KeyContext {
            index: IndexId {
                tenant: tenant.into(),
                index: "index".into(),
            },
            object_key: format!(
                "v1/tenants/{tenant}/indexes/index/wal/11111111-1111-4111-8111-111111111111"
            ),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn discovers_rotates_and_expires_exact_tenant_profiles() {
        let root = tempfile::tempdir().unwrap();
        let manager = DirectoryKeys::open(root.path()).unwrap();
        let a = context("tenant-a");
        let b = context("tenant-b");
        assert!(manager.generate_data_key(&a).await.is_err());

        write(
            root.path(),
            "tenant-a",
            profile("development", "tenant-a", "key1"),
        );
        assert!(manager.generate_data_key(&a).await.is_err());
        write(
            root.path(),
            "tenant-a",
            profile("self_managed", "tenant-b", "key1"),
        );
        assert!(manager.generate_data_key(&a).await.is_err());

        write(
            root.path(),
            "tenant-a",
            profile("self_managed", "tenant-a", "key1"),
        );
        let original = manager.generate_data_key(&a).await.unwrap();
        assert_eq!(original.wrapped.key_id, "key1");
        assert!(
            manager
                .unwrap_data_key(&b, &original.wrapped)
                .await
                .is_err()
        );

        write(
            root.path(),
            "tenant-a",
            profile("self_managed", "tenant-a", "key2"),
        );
        let cached = manager.generate_data_key(&a).await.unwrap();
        assert_eq!(cached.wrapped.key_id, "key1");
        tokio::time::advance(PROFILE_TTL).await;
        let rotated = manager.generate_data_key(&a).await.unwrap();
        assert_eq!(rotated.wrapped.key_id, "key2");
        let unwrapped = manager
            .unwrap_data_key(&a, &original.wrapped)
            .await
            .unwrap();
        assert_eq!(unwrapped.as_bytes(), original.plaintext.as_bytes());

        fs::remove_file(root.path().join("tenant-a.json")).unwrap();
        tokio::time::advance(PROFILE_TTL).await;
        assert!(
            manager
                .unwrap_data_key(&a, &original.wrapped)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn retains_only_bounded_number_and_bytes_of_profiles() {
        let root = tempfile::tempdir().unwrap();
        let manager = DirectoryKeys::open(root.path()).unwrap();
        for n in 0..MAX_CACHED_PROFILES + 1 {
            let tenant = format!("tenant-{n}");
            write(
                root.path(),
                &tenant,
                profile("self_managed", &tenant, "key1"),
            );
            manager.manager(&tenant).await.unwrap();
        }
        assert_eq!(manager.cached.lock().unwrap().len(), MAX_CACHED_PROFILES);
        assert!(manager.cached("tenant-0").unwrap().is_none());
        for n in 0..5 {
            let tenant = format!("large-{n}");
            let mut bytes = profile("self_managed", &tenant, "key1");
            bytes.resize(super::super::MAX_PRIVATE_PROFILE_BYTES, b' ');
            write(root.path(), &tenant, bytes);
            manager.manager(&tenant).await.unwrap();
        }
        let cache = manager.cached.lock().unwrap();
        assert_eq!(cache.len(), 4);
        assert_eq!(
            cache
                .values()
                .map(|profile| profile.profile_bytes)
                .sum::<usize>(),
            MAX_CACHED_PROFILE_BYTES,
        );
    }

    #[tokio::test(start_paused = true)]
    async fn eviction_hook_fires_on_kek_rotation_file_deletion_and_capacity_eviction() {
        let root = tempfile::tempdir().unwrap();
        let manager = DirectoryKeys::open(root.path()).unwrap();
        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&events);
        manager.set_eviction_hook(Arc::new(move |tenant| {
            recorded.lock().unwrap().push(tenant.to_owned());
        }));

        write(
            root.path(),
            "tenant-a",
            profile("self_managed", "tenant-a", "key1"),
        );
        manager.manager("tenant-a").await.unwrap();
        assert!(events.lock().unwrap().is_empty());

        // Expire without changing bytes -> no eviction event.
        tokio::time::advance(PROFILE_TTL).await;
        manager.manager("tenant-a").await.unwrap();
        assert!(events.lock().unwrap().is_empty());

        // Rotate key -> reload after expiry fires hook.
        write(
            root.path(),
            "tenant-a",
            profile("self_managed", "tenant-a", "key2"),
        );
        tokio::time::advance(PROFILE_TTL).await;
        manager.manager("tenant-a").await.unwrap();
        assert_eq!(*events.lock().unwrap(), vec!["tenant-a".to_string()]);
        events.lock().unwrap().clear();

        // Delete tenant profile -> expired reload failure fires hook.
        fs::remove_file(root.path().join("tenant-a.json")).unwrap();
        tokio::time::advance(PROFILE_TTL).await;
        assert!(manager.manager("tenant-a").await.is_err());
        assert_eq!(*events.lock().unwrap(), vec!["tenant-a".to_string()]);
        events.lock().unwrap().clear();

        // Capacity eviction fires hook for victim tenant.
        for n in 0..=MAX_CACHED_PROFILES {
            let tenant = format!("cap-{n}");
            write(
                root.path(),
                &tenant,
                profile("self_managed", &tenant, "key1"),
            );
            manager.manager(&tenant).await.unwrap();
        }
        assert_eq!(*events.lock().unwrap(), vec!["cap-0".to_string()]);
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_implements_tenant_key_provider_and_codec_for_provider() {
        let root = tempfile::tempdir().unwrap();
        write(
            root.path(),
            "tenant-a",
            profile("self_managed", "tenant-a", "key1"),
        );
        let concrete = Arc::new(DirectoryKeys::open(root.path()).unwrap());
        let provider: Arc<dyn TenantKeyProvider> = concrete.clone();

        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&evicted);
        provider.set_eviction_hook(Arc::new(move |tenant| {
            recorded.lock().unwrap().push(tenant.to_owned());
        }));

        let codec = KeyProfile::codec_for_provider(
            provider.clone(),
            None,
            Duration::ZERO,
            crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
        );
        let ctx_a = context("tenant-a");
        let sealed = codec
            .encrypt(&ctx_a, b"directory-provider-ok")
            .await
            .unwrap();
        assert_eq!(
            codec.decrypt(&ctx_a, &sealed).await.unwrap().as_ref(),
            b"directory-provider-ok"
        );
        assert!(provider.manager("tenant-a").await.is_ok());
        assert!(codec.decrypt(&context("tenant-b"), &sealed).await.is_err());

        write(
            root.path(),
            "tenant-a",
            profile("self_managed", "tenant-a", "key2"),
        );
        tokio::time::advance(PROFILE_TTL).await;
        let sealed_v2 = codec.encrypt(&ctx_a, b"rotated-v2").await.unwrap();
        assert_eq!(
            codec.decrypt(&ctx_a, &sealed_v2).await.unwrap().as_ref(),
            b"rotated-v2"
        );
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_string()]);
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_supports_mixed_classical_and_hybrid_tenants_and_rolling_upgrade() {
        use crate::crypto::{HybridMlKemKeyManager, inspect_envelope};

        let root = tempfile::tempdir().unwrap();
        let sk_b = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let sk_a_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();

        let tenant_a_v1 = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x11)],
        );
        let tenant_b_hybrid = serialize_single_tenant(
            "self_managed",
            "tenant-b",
            "hb1",
            vec![hybrid_version("hb1", 0x22, &sk_b)],
        );

        write(root.path(), "tenant-a", &tenant_a_v1);
        write(root.path(), "tenant-b", &tenant_b_hybrid);

        let concrete = Arc::new(DirectoryKeys::open(root.path()).unwrap());
        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&evicted);
        concrete.set_eviction_hook(Arc::new(move |tenant| {
            recorded.lock().unwrap().push(tenant.to_owned());
        }));
        let provider: Arc<dyn TenantKeyProvider> = concrete;
        let codec = KeyProfile::codec_for_provider(
            provider,
            None,
            Duration::ZERO,
            crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
        );

        let ctx_a = context("tenant-a");
        let ctx_b = context("tenant-b");

        let ct_a_v1 = codec
            .encrypt(&ctx_a, b"dir-classical-tenant-a")
            .await
            .unwrap();
        let ct_b_v1 = codec.encrypt(&ctx_b, b"dir-hybrid-tenant-b").await.unwrap();

        assert_eq!(
            inspect_envelope(&ct_a_v1).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );
        assert_eq!(
            inspect_envelope(&ct_b_v1).unwrap().algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(
            codec.decrypt(&ctx_a, &ct_a_v1).await.unwrap().as_ref(),
            b"dir-classical-tenant-a"
        );
        assert_eq!(
            codec.decrypt(&ctx_b, &ct_b_v1).await.unwrap().as_ref(),
            b"dir-hybrid-tenant-b"
        );
        assert!(codec.decrypt(&ctx_a, &ct_b_v1).await.is_err());

        // Rolling upgrade of tenant-a from alg_id = 1 to alg_id = 2 across profile expiry.
        let tenant_a_v2 = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x11),
                hybrid_version("v2", 0x33, &sk_a_v2),
            ],
        );
        write(root.path(), "tenant-a", &tenant_a_v2);
        tokio::time::advance(PROFILE_TTL).await;

        let ct_a_v2 = codec.encrypt(&ctx_a, b"dir-hybrid-tenant-a").await.unwrap();
        let info_a_v2 = inspect_envelope(&ct_a_v2).unwrap();
        assert_eq!(
            info_a_v2.algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(info_a_v2.key_id, "v2");

        assert_eq!(
            codec.decrypt(&ctx_a, &ct_a_v1).await.unwrap().as_ref(),
            b"dir-classical-tenant-a"
        );
        assert_eq!(
            codec.decrypt(&ctx_a, &ct_a_v2).await.unwrap().as_ref(),
            b"dir-hybrid-tenant-a"
        );
        assert_eq!(
            codec.decrypt(&ctx_b, &ct_b_v1).await.unwrap().as_ref(),
            b"dir-hybrid-tenant-b"
        );
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_string()]);
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_rejects_in_place_classical_to_hybrid_key_id_mutation_and_preserves_legacy()
     {
        use crate::crypto::{HybridMlKemKeyManager, inspect_envelope};

        let root = tempfile::tempdir().unwrap();
        let sk_v1 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();

        let tenant_a_v1_classical = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x11)],
        );
        write(root.path(), "tenant-a", &tenant_a_v1_classical);

        let concrete = Arc::new(DirectoryKeys::open(root.path()).unwrap());
        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&evicted);
        concrete.set_eviction_hook(Arc::new(move |tenant| {
            recorded.lock().unwrap().push(tenant.to_owned());
        }));
        let provider: Arc<dyn TenantKeyProvider> = Arc::clone(&concrete) as _;
        let codec = KeyProfile::codec_for_provider(
            provider,
            None,
            Duration::ZERO,
            crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
        );

        let ctx_a = context("tenant-a");
        let ct_v1 = codec.encrypt(&ctx_a, b"dir-historical-v1").await.unwrap();
        assert_eq!(
            inspect_envelope(&ct_v1).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );

        // Attempt in-place mutation of v1 from classical to hybrid across TTL expiry.
        let tenant_a_v1_hybrid = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![hybrid_version("v1", 0x11, &sk_v1)],
        );
        write(root.path(), "tenant-a", &tenant_a_v1_hybrid);
        tokio::time::advance(PROFILE_TTL).await;

        let err = match concrete.manager("tenant-a").await {
            Ok(_) => panic!("expected in-place key_id algorithm mutation to fail"),
            Err(err) => err,
        };
        assert!(
            matches!(&err, Error::Invalid(msg) if msg.contains("fresh key_id") && msg.contains("retaining the historical key_id")),
            "unexpected error: {err:?}"
        );
        assert!(matches!(
            codec.encrypt(&ctx_a, b"blocked").await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_string()]);
        evicted.lock().unwrap().clear();

        // Restoring/migrating properly with fresh v2 hybrid + retained v1 classical succeeds
        // and keeps historical v1 classical decryption working.
        let tenant_a_v2_upgrade = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x11),
                hybrid_version("v2", 0x22, &sk_v2),
            ],
        );
        write(root.path(), "tenant-a", &tenant_a_v2_upgrade);
        assert_eq!(
            codec.decrypt(&ctx_a, &ct_v1).await.unwrap().as_ref(),
            b"dir-historical-v1"
        );
        let ct_v2 = codec.encrypt(&ctx_a, b"dir-upgraded-v2").await.unwrap();
        assert_eq!(
            inspect_envelope(&ct_v2).unwrap().algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(
            codec.decrypt(&ctx_a, &ct_v2).await.unwrap().as_ref(),
            b"dir-upgraded-v2"
        );

        // Reverse direction: mutating v2 from hybrid back to classical is also rejected.
        let tenant_a_v2_classical = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![classical_version("v1", 0x11), classical_version("v2", 0x22)],
        );
        write(root.path(), "tenant-a", &tenant_a_v2_classical);
        tokio::time::advance(PROFILE_TTL).await;
        assert!(matches!(
            concrete.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_rejects_classical_to_hybrid_omitting_active_v1_and_restores_legacy() {
        use crate::crypto::{HybridMlKemKeyManager, inspect_envelope};

        let root = tempfile::tempdir().unwrap();
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x11)],
            ),
        );

        let concrete = Arc::new(DirectoryKeys::open(root.path()).unwrap());
        let evicted = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&evicted);
        concrete.set_eviction_hook(Arc::new(move |tenant| {
            recorded.lock().unwrap().push(tenant.to_owned());
        }));
        let codec = KeyProfile::codec_for_provider(
            concrete.clone(),
            None,
            Duration::ZERO,
            crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
        );

        let ctx_a = context("tenant-a");
        let ct_v1 = codec
            .encrypt(&ctx_a, b"dir-legacy-v1-payload")
            .await
            .unwrap();
        assert_eq!(
            inspect_envelope(&ct_v1).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );

        // Omit active classical v1 when migrating to hybrid v2 -> must fail closed.
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v2",
                vec![hybrid_version("v2", 0x22, &sk_v2)],
            ),
        );
        tokio::time::advance(PROFILE_TTL).await;
        assert!(matches!(
            concrete.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(*evicted.lock().unwrap(), vec!["tenant-a".to_string()]);

        // Restoring valid v1 + v2 decrypts historical v1 and encrypts new objects with v2.
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v2",
                vec![
                    classical_version("v1", 0x11),
                    hybrid_version("v2", 0x22, &sk_v2),
                ],
            ),
        );
        assert_eq!(
            codec.decrypt(&ctx_a, &ct_v1).await.unwrap().as_ref(),
            b"dir-legacy-v1-payload"
        );
        let ct_v2 = codec.encrypt(&ctx_a, b"dir-new-v2-payload").await.unwrap();
        assert_eq!(
            inspect_envelope(&ct_v2).unwrap().algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_rejects_hybrid_to_fresh_classical_downgrade() {
        use crate::crypto::HybridMlKemKeyManager;

        let root = tempfile::tempdir().unwrap();
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let valid_v2 = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![hybrid_version("v2", 0x22, &sk_v2)],
        );
        write(root.path(), "tenant-a", &valid_v2);

        let concrete = Arc::new(DirectoryKeys::open(root.path()).unwrap());
        let codec = KeyProfile::codec_for_provider(
            concrete.clone(),
            None,
            Duration::ZERO,
            crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
        );
        let ctx_a = context("tenant-a");
        let ct_v2 = codec.encrypt(&ctx_a, b"dir-hybrid-v2").await.unwrap();

        // Attempt downgrade using fresh classical v3 and omitting all hybrid history.
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v3",
                vec![classical_version("v3", 0x33)],
            ),
        );
        tokio::time::advance(PROFILE_TTL).await;
        assert!(matches!(
            concrete.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));

        // Restoring valid hybrid v2 keeps decrypting v2 ciphertext.
        write(root.path(), "tenant-a", &valid_v2);
        assert_eq!(
            codec.decrypt(&ctx_a, &ct_v2).await.unwrap().as_ref(),
            b"dir-hybrid-v2"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_rejects_kek_mutation_under_retained_key_id() {
        use crate::crypto::{HybridMlKemKeyManager, inspect_envelope};

        let root = tempfile::tempdir().unwrap();
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x11)],
            ),
        );

        let concrete = Arc::new(DirectoryKeys::open(root.path()).unwrap());
        let codec = KeyProfile::codec_for_provider(
            concrete.clone(),
            None,
            Duration::ZERO,
            crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
        );
        let ctx_a = context("tenant-a");
        let ct_v1 = codec.encrypt(&ctx_a, b"dir-v1-kek-pinned").await.unwrap();

        // Retain v1 key_id while silently swapping its KEK bytes during migration.
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v2",
                vec![
                    classical_version("v1", 0x99),
                    hybrid_version("v2", 0x22, &sk_v2),
                ],
            ),
        );
        tokio::time::advance(PROFILE_TTL).await;
        assert!(matches!(
            concrete.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));

        // Restore original v1 KEK bytes + valid v2 -> historical v1 decrypts cleanly.
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v2",
                vec![
                    classical_version("v1", 0x11),
                    hybrid_version("v2", 0x22, &sk_v2),
                ],
            ),
        );
        assert_eq!(
            codec.decrypt(&ctx_a, &ct_v1).await.unwrap().as_ref(),
            b"dir-v1-kek-pinned"
        );
        let ct_v2 = codec
            .encrypt(&ctx_a, b"dir-v2-after-restore")
            .await
            .unwrap();
        assert_eq!(
            inspect_envelope(&ct_v2).unwrap().algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_preserves_continuity_across_cache_and_stale_fingerprint_evictions() {
        use crate::crypto::HybridMlKemKeyManager;

        let root = tempfile::tempdir().unwrap();
        let sk_v1 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();

        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x11)],
            ),
        );

        let concrete = Arc::new(DirectoryKeys::open(root.path()).unwrap());
        let codec = KeyProfile::codec_for_provider(
            concrete.clone(),
            None,
            Duration::ZERO,
            crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
        );
        let ctx_a = context("tenant-a");
        let ct_a_v1 = codec
            .encrypt(&ctx_a, b"survives-130-tenants")
            .await
            .unwrap();

        // Churn 33 active tenants to cross MAX_CACHED_PROFILES (32), then expire and churn
        // 130 distinct tenants to cross MAX_STALE_FINGERPRINTS (128). Using "z-*" names
        // ensures "tenant-a" is also evicted by stale_fingerprints' pop_first() trim.
        for n in 0..=MAX_CACHED_PROFILES {
            let tenant = format!("z-lru-{n:03}");
            write(
                root.path(),
                &tenant,
                serialize_single_tenant(
                    "self_managed",
                    &tenant,
                    "v1",
                    vec![classical_version("v1", 0x20)],
                ),
            );
            concrete.manager(&tenant).await.unwrap();
        }
        assert_eq!(concrete.cached.lock().unwrap().len(), MAX_CACHED_PROFILES);
        assert!(!concrete.cached.lock().unwrap().contains_key("tenant-a"));

        for n in 0..(MAX_STALE_FINGERPRINTS + 2) {
            tokio::time::advance(PROFILE_TTL).await;
            let tenant = format!("z-churn-{n:03}");
            write(
                root.path(),
                &tenant,
                serialize_single_tenant(
                    "self_managed",
                    &tenant,
                    "v1",
                    vec![classical_version("v1", 0x21)],
                ),
            );
            concrete.manager(&tenant).await.unwrap();
        }
        assert!(!concrete.cached.lock().unwrap().contains_key("tenant-a"));
        assert!(
            !concrete
                .stale_fingerprints
                .lock()
                .unwrap()
                .contains_key("tenant-a")
        );

        // Reusing tenant-a's original v1 ID with hybrid algorithm must still be rejected.
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![hybrid_version("v1", 0x11, &sk_v1)],
            ),
        );
        assert!(matches!(
            concrete.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));

        // Proper migration preserving classical v1 + introducing hybrid v2 succeeds and decrypts v1.
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v2",
                vec![
                    classical_version("v1", 0x11),
                    hybrid_version("v2", 0x22, &sk_v2),
                ],
            ),
        );
        assert_eq!(
            codec.decrypt(&ctx_a, &ct_a_v1).await.unwrap().as_ref(),
            b"survives-130-tenants"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_continuity_budgets_fail_closed_and_preserve_prior_state() {
        use super::super::{KeyContinuityBudgets, RecordedKeyVersion};

        // 1. Tenant count budget exhaustion fails closed and preserves existing tenant continuity.
        let root_tenants = tempfile::tempdir().unwrap();
        for tenant in ["tenant-a", "tenant-b", "tenant-c"] {
            write(
                root_tenants.path(),
                tenant,
                serialize_single_tenant(
                    "self_managed",
                    tenant,
                    "v1",
                    vec![classical_version("v1", 0x11)],
                ),
            );
        }
        let mgr_tenants = DirectoryKeys::with_continuity_budgets(
            root_tenants.path(),
            KeyContinuityBudgets {
                max_tenants: 2,
                max_keys_per_tenant: 64,
                max_bytes: 2 * 1024 * 1024,
            },
        )
        .unwrap();
        mgr_tenants.manager("tenant-a").await.unwrap();
        mgr_tenants.manager("tenant-b").await.unwrap();
        assert!(matches!(
            mgr_tenants.manager("tenant-c").await,
            Err(Error::Capacity(_))
        ));

        // Prior continuity for tenant-a remains intact after TTL expiry.
        tokio::time::advance(PROFILE_TTL).await;
        write(
            root_tenants.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x99)],
            ),
        );
        assert!(matches!(
            mgr_tenants.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));
        write(
            root_tenants.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x11)],
            ),
        );
        mgr_tenants.manager("tenant-a").await.unwrap();

        // 2. Per-tenant key budget exhaustion fails closed across historical rotations.
        let root_keys = tempfile::tempdir().unwrap();
        let mgr_keys = DirectoryKeys::with_continuity_budgets(
            root_keys.path(),
            KeyContinuityBudgets {
                max_tenants: 16,
                max_keys_per_tenant: 2,
                max_bytes: 2 * 1024 * 1024,
            },
        )
        .unwrap();
        write(
            root_keys.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x11)],
            ),
        );
        mgr_keys.manager("tenant-a").await.unwrap();

        tokio::time::advance(PROFILE_TTL).await;
        write(
            root_keys.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v2",
                vec![classical_version("v2", 0x22)],
            ),
        );
        mgr_keys.manager("tenant-a").await.unwrap();

        tokio::time::advance(PROFILE_TTL).await;
        write(
            root_keys.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v3",
                vec![classical_version("v3", 0x33)],
            ),
        );
        assert!(matches!(
            mgr_keys.manager("tenant-a").await,
            Err(Error::Capacity(_))
        ));
        // Preserved continuity still blocks mutating retired v1.
        write(
            root_keys.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x99)],
            ),
        );
        assert!(matches!(
            mgr_keys.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));

        // 3. Registry byte budget exhaustion fails closed and preserves prior state.
        let root_bytes = tempfile::tempdir().unwrap();
        let exact_bytes = "tenant-a".len()
            + "v1".len()
            + ("v1".len() + std::mem::size_of::<RecordedKeyVersion>());
        let mgr_bytes = DirectoryKeys::with_continuity_budgets(
            root_bytes.path(),
            KeyContinuityBudgets {
                max_tenants: 16,
                max_keys_per_tenant: 64,
                max_bytes: exact_bytes,
            },
        )
        .unwrap();
        write(
            root_bytes.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x11)],
            ),
        );
        mgr_bytes.manager("tenant-a").await.unwrap();

        write(
            root_bytes.path(),
            "tenant-b",
            serialize_single_tenant(
                "self_managed",
                "tenant-b",
                "v1",
                vec![classical_version("v1", 0x22)],
            ),
        );
        assert!(matches!(
            mgr_bytes.manager("tenant-b").await,
            Err(Error::Capacity(_))
        ));
        tokio::time::advance(PROFILE_TTL).await;
        write(
            root_bytes.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x99)],
            ),
        );
        assert!(matches!(
            mgr_bytes.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));
        write(
            root_bytes.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x11)],
            ),
        );
        mgr_bytes.manager("tenant-a").await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn directory_keys_notifies_eviction_hook_when_stale_fingerprint_is_churn_evicted() {
        use crate::crypto::HybridMlKemKeyManager;

        let root = tempfile::tempdir().unwrap();
        let sk_v1 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let concrete = Arc::new(DirectoryKeys::open(root.path()).unwrap());
        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&events);
        concrete.set_eviction_hook(Arc::new(move |tenant| {
            recorded.lock().unwrap().push(tenant.to_owned());
        }));

        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x11)],
            ),
        );
        concrete.manager("tenant-a").await.unwrap();
        assert!(events.lock().unwrap().is_empty());

        // Advance past PROFILE_TTL without capacity-evicting tenant-a first.
        tokio::time::advance(PROFILE_TTL).await;

        // Load and expire 130 lexicographically later tenants (tenant-b000 .. tenant-b129)
        // one per TTL window so tenant-a moves into stale_fingerprints and is then popped
        // from stale_fingerprints without ever being capacity-evicted from `cached`.
        for n in 0..(MAX_STALE_FINGERPRINTS + 2) {
            let tenant = format!("tenant-b{n:03}");
            write(
                root.path(),
                &tenant,
                serialize_single_tenant(
                    "self_managed",
                    &tenant,
                    "v1",
                    vec![classical_version("v1", 0x22)],
                ),
            );
            concrete.manager(&tenant).await.unwrap();
            if n == 0 {
                // Moving tenant-a into stale_fingerprints does not notify immediately.
                assert!(events.lock().unwrap().is_empty());
            }
            tokio::time::advance(PROFILE_TTL).await;
        }
        assert!(!concrete.cached.lock().unwrap().contains_key("tenant-a"));
        assert!(
            !concrete
                .stale_fingerprints
                .lock()
                .unwrap()
                .contains_key("tenant-a")
        );

        // Replace tenant-a with an invalid classical -> hybrid mutation of v1.
        write(
            root.path(),
            "tenant-a",
            serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![hybrid_version("v1", 0x11, &sk_v1)],
            ),
        );
        assert!(matches!(
            concrete.manager("tenant-a").await,
            Err(Error::Invalid(_))
        ));
        assert!(
            events.lock().unwrap().iter().any(|t| t == "tenant-a"),
            "expected eviction hook notification for tenant-a, got {:?}",
            *events.lock().unwrap()
        );
    }
}
