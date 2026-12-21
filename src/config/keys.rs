//! Explicit private-file key configuration. Providers never fall back to development keys.
use super::MAX_PRIVATE_PROFILE_BYTES;
use crate::{
    Error, Result,
    crypto::{
        DataKey, EnvelopeAlgorithm, EnvelopeCodec, HybridMlKemKeyManager, KeyContext, KeyManager,
        LocalKeyManager, ML_KEM_1024_SECRET_KEY_LEN, SecretKey, TenantKeyProvider, WrappedKey,
    },
};
use async_trait::async_trait;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};
use zeroize::{Zeroize, Zeroizing};

mod directory;
pub use directory::DirectoryKeys;

// Note: serde_json may allocate transient unzeroized scratch buffers (for example
// while unescaping strings or constructing parse errors) before `Zeroizing` takes
// ownership of the deserialized `String`.
fn deserialize_secret<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Zeroizing<String>, D::Error> {
    String::deserialize(deserializer).map(Zeroizing::new)
}
fn deserialize_optional_secret<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<Zeroizing<String>>, D::Error> {
    Option::<String>::deserialize(deserializer).map(|value| value.map(Zeroizing::new))
}

#[derive(Deserialize)]
#[serde(tag = "provider", deny_unknown_fields)]
enum File {
    #[serde(rename = "development")]
    Development {
        format_version: u32,
        allow_development_keys: bool,
        tenants: Vec<Tenant>,
    },
    #[serde(rename = "self_managed")]
    SelfManaged {
        format_version: u32,
        tenants: Vec<Tenant>,
    },
    #[serde(rename = "aws_kms")]
    AwsKms {
        format_version: u32,
        region: String,
        credentials: ExplicitCredentials,
        tenants: Vec<KmsTenant>,
    },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExplicitCredentials {
    #[serde(deserialize_with = "deserialize_secret")]
    access_key_id: Zeroizing<String>,
    #[serde(deserialize_with = "deserialize_secret")]
    secret_access_key: Zeroizing<String>,
    #[serde(default, deserialize_with = "deserialize_optional_secret")]
    session_token: Option<Zeroizing<String>>,
}
impl Drop for ExplicitCredentials {
    fn drop(&mut self) {
        self.access_key_id.zeroize();
        self.secret_access_key.zeroize();
        if let Some(token) = &mut self.session_token {
            token.zeroize();
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KmsTenant {
    tenant: String,
    active_key_arn: String,
    permitted_key_arns: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tenant {
    tenant: String,
    current_key_id: String,
    keys: Vec<Version>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Version {
    key_id: String,
    #[serde(deserialize_with = "deserialize_secret")]
    key_hex: Zeroizing<String>,
    #[serde(default, deserialize_with = "deserialize_optional_secret")]
    ml_kem_1024_secret_key_hex: Option<Zeroizing<String>>,
}
impl Drop for Version {
    fn drop(&mut self) {
        self.key_hex.zeroize();
        if let Some(secret) = &mut self.ml_kem_1024_secret_key_hex {
            secret.zeroize();
        }
    }
}
const MAX_CONTINUITY_TENANTS: usize = 4_096;
const MAX_CONTINUITY_KEYS_PER_TENANT: usize = 64;
/// Logical payload byte cap for `KeyContinuityRegistry`, accounting for
/// `tenant.len() + active_key_id.len() + sum(key_id.len() + size_of::<RecordedKeyVersion>())`
/// across retained tenants and excluding heap or `BTreeMap` allocator overhead.
const MAX_CONTINUITY_REGISTRY_BYTES: usize = 2 * 1024 * 1024;
const KEY_CONTINUITY_FINGERPRINT_DOMAIN: &[u8] = b"s3search-key-continuity-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyVersionAlgorithm {
    Classical,
    Hybrid,
    #[cfg(feature = "kms")]
    Kms,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RecordedKeyVersion {
    algorithm: KeyVersionAlgorithm,
    material_fingerprint: [u8; 32],
}

#[derive(Clone, Debug)]
struct TenantContinuitySnapshot {
    active_key_id: String,
    active_algorithm: KeyVersionAlgorithm,
    keys: BTreeMap<String, RecordedKeyVersion>,
}

#[derive(Clone, Debug)]
struct TenantContinuityState {
    active_key_id: String,
    active_algorithm: KeyVersionAlgorithm,
    ever_hybrid: bool,
    keys: BTreeMap<String, RecordedKeyVersion>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct KeyContinuityBudgets {
    pub(crate) max_tenants: usize,
    pub(crate) max_keys_per_tenant: usize,
    pub(crate) max_bytes: usize,
}

impl Default for KeyContinuityBudgets {
    fn default() -> Self {
        Self {
            max_tenants: MAX_CONTINUITY_TENANTS,
            max_keys_per_tenant: MAX_CONTINUITY_KEYS_PER_TENANT,
            max_bytes: MAX_CONTINUITY_REGISTRY_BYTES,
        }
    }
}

fn fingerprint_key_material(kek: &[u8; 32], ml_kem_sk: Option<&[u8]>) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(KEY_CONTINUITY_FINGERPRINT_DOMAIN);
    match ml_kem_sk {
        Some(sk) => {
            hasher.update(b"\0hybrid\0");
            hasher.update((kek.len() as u64).to_le_bytes());
            hasher.update(kek);
            hasher.update((sk.len() as u64).to_le_bytes());
            hasher.update(sk);
        }
        None => {
            hasher.update(b"\0classical\0");
            hasher.update((kek.len() as u64).to_le_bytes());
            hasher.update(kek);
        }
    }
    hasher.finalize().into()
}

#[cfg(feature = "kms")]
fn fingerprint_kms_key(arn: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(KEY_CONTINUITY_FINGERPRINT_DOMAIN);
    hasher.update(b"\0kms\0");
    hasher.update((arn.len() as u64).to_le_bytes());
    hasher.update(arn.as_bytes());
    hasher.finalize().into()
}

fn tenant_continuity_bytes(tenant: &str, state: &TenantContinuityState) -> usize {
    let keys_bytes = state.keys.keys().fold(0usize, |acc, key_id| {
        acc.saturating_add(key_id.len())
            .saturating_add(std::mem::size_of::<RecordedKeyVersion>())
    });
    tenant
        .len()
        .saturating_add(state.active_key_id.len())
        .saturating_add(keys_bytes)
}

/// Validate continuity rules for a single tenant before mutating registry state.
fn validate_tenant_continuity(
    tenant: &str,
    prev: &TenantContinuityState,
    next: &TenantContinuitySnapshot,
) -> Result<()> {
    for (key_id, next_rec) in &next.keys {
        if let Some(prev_rec) = prev.keys.get(key_id) {
            if prev_rec.algorithm != next_rec.algorithm {
                return Err(Error::Invalid(format!(
                    "cannot change algorithm for existing key_id '{key_id}' in tenant '{tenant}'; \
                     migrating between classical and hybrid algorithms requires a fresh key_id \
                     while retaining the historical key_id"
                )));
            }
            if prev_rec.material_fingerprint != next_rec.material_fingerprint {
                return Err(Error::Invalid(format!(
                    "cannot change key material for existing key_id '{key_id}' in tenant '{tenant}'"
                )));
            }
        }
    }

    if prev.ever_hybrid && next.active_algorithm == KeyVersionAlgorithm::Classical {
        return Err(Error::Invalid(format!(
            "cannot downgrade tenant '{tenant}' from hybrid to classical encryption"
        )));
    }

    if prev.active_algorithm != next.active_algorithm {
        let prev_active_rec = prev.keys.get(&prev.active_key_id);
        match (next.keys.get(&prev.active_key_id), prev_active_rec) {
            (Some(next_rec), Some(prev_rec))
                if next_rec.algorithm == prev.active_algorithm
                    && next_rec.material_fingerprint == prev_rec.material_fingerprint => {}
            _ => {
                return Err(Error::Invalid(format!(
                    "migrating tenant '{tenant}' between key algorithms requires retaining \
                     previous active key_id '{}' with unchanged material",
                    prev.active_key_id
                )));
            }
        }
    }

    Ok(())
}

/// Bounded, non-evicting continuity registry shared by reloadable and directory key providers.
struct KeyContinuityRegistry {
    budgets: KeyContinuityBudgets,
    tenants: BTreeMap<String, TenantContinuityState>,
    total_bytes: usize,
}

impl KeyContinuityRegistry {
    fn with_budgets(budgets: KeyContinuityBudgets) -> Self {
        Self {
            budgets,
            tenants: BTreeMap::new(),
            total_bytes: 0,
        }
    }

    fn apply_tenant(&mut self, tenant: &str, snapshot: TenantContinuitySnapshot) -> Result<()> {
        let mut batch = BTreeMap::new();
        batch.insert(tenant.to_owned(), snapshot);
        self.apply_snapshots(&batch)
    }

    fn apply_snapshots(
        &mut self,
        snapshots: &BTreeMap<String, TenantContinuitySnapshot>,
    ) -> Result<()> {
        let mut staged: BTreeMap<String, TenantContinuityState> = BTreeMap::new();
        let mut staged_tenant_count = self.tenants.len();
        let mut sum_added: u128 = 0;
        let mut sum_removed: u128 = 0;

        for (tenant, next) in snapshots {
            let prev = staged.get(tenant).or_else(|| self.tenants.get(tenant));
            let old_bytes = prev
                .map(|state| tenant_continuity_bytes(tenant, state))
                .unwrap_or(0) as u128;

            let candidate = if let Some(prev) = prev {
                validate_tenant_continuity(tenant, prev, next)?;
                let mut merged_keys = prev.keys.clone();
                merged_keys.extend(next.keys.iter().map(|(id, rec)| (id.clone(), *rec)));
                if merged_keys.len() > self.budgets.max_keys_per_tenant {
                    return Err(Error::Capacity(format!(
                        "key continuity registry exceeded maximum keys for tenant '{tenant}'"
                    )));
                }
                let ever_hybrid = prev.ever_hybrid
                    || next.active_algorithm == KeyVersionAlgorithm::Hybrid
                    || merged_keys
                        .values()
                        .any(|rec| rec.algorithm == KeyVersionAlgorithm::Hybrid);
                TenantContinuityState {
                    active_key_id: next.active_key_id.clone(),
                    active_algorithm: next.active_algorithm,
                    ever_hybrid,
                    keys: merged_keys,
                }
            } else {
                if staged_tenant_count >= self.budgets.max_tenants {
                    return Err(Error::Capacity(
                        "key continuity registry tenant budget exceeded".into(),
                    ));
                }
                if next.keys.len() > self.budgets.max_keys_per_tenant {
                    return Err(Error::Capacity(format!(
                        "key continuity registry exceeded maximum keys for tenant '{tenant}'"
                    )));
                }
                staged_tenant_count += 1;
                let ever_hybrid = next.active_algorithm == KeyVersionAlgorithm::Hybrid
                    || next
                        .keys
                        .values()
                        .any(|rec| rec.algorithm == KeyVersionAlgorithm::Hybrid);
                TenantContinuityState {
                    active_key_id: next.active_key_id.clone(),
                    active_algorithm: next.active_algorithm,
                    ever_hybrid,
                    keys: next.keys.clone(),
                }
            };

            let new_bytes = tenant_continuity_bytes(tenant, &candidate) as u128;
            sum_removed = sum_removed.checked_add(old_bytes).ok_or_else(|| {
                Error::Capacity("key continuity registry byte budget exceeded".into())
            })?;
            sum_added = sum_added.checked_add(new_bytes).ok_or_else(|| {
                Error::Capacity("key continuity registry byte budget exceeded".into())
            })?;
            staged.insert(tenant.clone(), candidate);
        }

        let final_total_u128 = (self.total_bytes as u128)
            .checked_add(sum_added)
            .and_then(|total| total.checked_sub(sum_removed))
            .ok_or_else(|| {
                Error::Capacity("key continuity registry byte budget exceeded".into())
            })?;
        if final_total_u128 > self.budgets.max_bytes as u128 {
            return Err(Error::Capacity(
                "key continuity registry byte budget exceeded".into(),
            ));
        }
        let final_total = usize::try_from(final_total_u128)
            .map_err(|_| Error::Capacity("key continuity registry byte budget exceeded".into()))?;

        for (tenant, state) in staged {
            self.tenants.insert(tenant, state);
        }
        self.total_bytes = final_total;
        Ok(())
    }
}

struct ScopedKeys {
    tenants: BTreeMap<String, Arc<dyn KeyManager>>,
    continuity_snapshots: BTreeMap<String, TenantContinuitySnapshot>,
}

struct ReloadableState {
    manager: Arc<dyn KeyManager>,
    continuity: KeyContinuityRegistry,
}

#[cfg(test)]
struct EnvelopeGenGate {
    entered: Arc<tokio::sync::Barrier>,
    release: Arc<tokio::sync::Barrier>,
}
#[async_trait]
impl KeyManager for ScopedKeys {
    fn max_concurrent_operations(&self) -> usize {
        self.tenants
            .values()
            .map(|manager| manager.max_concurrent_operations())
            .min()
            .unwrap_or(usize::MAX)
    }

    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
        self.tenants
            .get(&context.index.tenant)
            .ok_or(Error::Unauthorized)?
            .generate_data_key(context)
            .await
    }
    async fn generate_data_key_for_envelope(
        &self,
        context: &KeyContext,
    ) -> Result<(DataKey, EnvelopeAlgorithm)> {
        self.tenants
            .get(&context.index.tenant)
            .ok_or(Error::Unauthorized)?
            .generate_data_key_for_envelope(context)
            .await
    }
    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.tenants
            .get(&context.index.tenant)
            .ok_or(Error::Unauthorized)?
            .unwrap_data_key(context, wrapped)
            .await
    }
    async fn unwrap_data_key_for_algorithm(
        &self,
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.tenants
            .get(&context.index.tenant)
            .ok_or(Error::Unauthorized)?
            .unwrap_data_key_for_algorithm(context, algorithm, wrapped)
            .await
    }
}
/// Hot-reloadable wrapper around per-tenant [`KeyManager`] maps.
///
/// Validation and construction of the replacement manager complete before the
/// write lock is acquired; failed reloads fail closed and preserve active keys.
///
/// Migrating a tenant between classical (`alg_id = 1`) and hybrid (`alg_id = 2`)
/// envelopes MUST introduce a fresh `key_id` as `current_key_id` while retaining
/// the historical `key_id` with its original algorithm. Reloads that mutate an
/// existing `key_id` between classical and hybrid algorithms are rejected.
pub struct ReloadableKeyManager {
    inner: Arc<std::sync::RwLock<ReloadableState>>,
    required_tenants: BTreeSet<String>,
    epoch: Arc<std::sync::atomic::AtomicU64>,
    #[cfg(test)]
    envelope_gen_gate: std::sync::Mutex<Option<EnvelopeGenGate>>,
}

impl ReloadableKeyManager {
    fn new(initial: ScopedKeys, required_tenants: BTreeSet<String>) -> Result<Self> {
        Self::with_continuity_budgets(initial, required_tenants, KeyContinuityBudgets::default())
    }

    fn with_continuity_budgets(
        mut initial: ScopedKeys,
        required_tenants: BTreeSet<String>,
        budgets: KeyContinuityBudgets,
    ) -> Result<Self> {
        let initial_snapshots = std::mem::take(&mut initial.continuity_snapshots);
        let mut continuity = KeyContinuityRegistry::with_budgets(budgets);
        continuity.apply_snapshots(&initial_snapshots)?;
        Ok(Self {
            inner: Arc::new(std::sync::RwLock::new(ReloadableState {
                manager: Arc::new(initial),
                continuity,
            })),
            required_tenants,
            epoch: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            #[cfg(test)]
            envelope_gen_gate: std::sync::Mutex::new(None),
        })
    }

    fn snapshot(&self) -> Arc<dyn KeyManager> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .manager
            .clone()
    }

    #[cfg(test)]
    fn arm_next_generate_for_envelope_gate(
        &self,
        entered: Arc<tokio::sync::Barrier>,
        release: Arc<tokio::sync::Barrier>,
    ) {
        *self
            .envelope_gen_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some(EnvelopeGenGate { entered, release });
    }

    /// Parse and validate `bytes`, build the replacement per-tenant keys, and
    /// atomically swap them in only after all required active tenants match,
    /// continuity invariants hold, and registry budgets are respected.
    pub async fn reload_from_json(&self, bytes: &[u8]) -> Result<()> {
        let mut keys = KeyProfile::from_key_file(bytes, None).await?;
        let actual: BTreeSet<String> = keys.tenants.keys().cloned().collect();
        if !self.required_tenants.is_subset(&actual) {
            return Err(Error::Invalid(
                "encryption tenant configuration mismatch".into(),
            ));
        }
        let next_snapshots = std::mem::take(&mut keys.continuity_snapshots);
        let updated: Arc<dyn KeyManager> = Arc::new(keys);
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.continuity.apply_snapshots(&next_snapshots)?;
        guard.manager = updated;
        self.epoch.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(())
    }
}

#[async_trait]
impl KeyManager for ReloadableKeyManager {
    fn unwrap_epoch(&self) -> u64 {
        self.epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    fn max_concurrent_operations(&self) -> usize {
        self.snapshot().max_concurrent_operations()
    }

    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
        self.snapshot().generate_data_key(context).await
    }

    async fn generate_data_key_for_envelope(
        &self,
        context: &KeyContext,
    ) -> Result<(DataKey, EnvelopeAlgorithm)> {
        let snapshot = self.snapshot();
        #[cfg(test)]
        {
            let gate = self
                .envelope_gen_gate
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            if let Some(gate) = gate {
                gate.entered.wait().await;
                gate.release.wait().await;
            }
        }
        snapshot.generate_data_key_for_envelope(context).await
    }

    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.snapshot().unwrap_data_key(context, wrapped).await
    }

    async fn unwrap_data_key_for_algorithm(
        &self,
        context: &KeyContext,
        algorithm: EnvelopeAlgorithm,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.snapshot()
            .unwrap_data_key_for_algorithm(context, algorithm, wrapped)
            .await
    }
}

pub struct KeyProfile {
    pub codec: Arc<EnvelopeCodec>,
    keys: Arc<ReloadableKeyManager>,
    tenants: BTreeSet<String>,
}
impl KeyProfile {
    /// Read the opened file descriptor, so replacement of the pathname cannot
    /// substitute different bytes after permissions have been checked.
    #[cfg(unix)]
    pub fn read_file(path: &std::path::Path) -> Result<zeroize::Zeroizing<Vec<u8>>> {
        use super::projected::{BoundedReadError, read_bounded_file};
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        let invalid =
            || Error::Invalid("encryption configuration requires a private regular file".into());
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .map_err(|_| invalid())?;
        let metadata = file.metadata().map_err(|_| invalid())?;
        // SAFETY: geteuid has no arguments or memory requirements.
        let owner = unsafe { libc::geteuid() };
        if !metadata.is_file() || metadata.uid() != owner || metadata.mode() & 0o7777 != 0o600 {
            return Err(invalid());
        }
        read_bounded_file(file, metadata.len(), MAX_PRIVATE_PROFILE_BYTES).map_err(
            |err| match err {
                BoundedReadError::LimitExceeded => {
                    Error::Invalid("encryption configuration exceeds limit".into())
                }
                BoundedReadError::Io => {
                    Error::Invalid("cannot read encryption configuration".into())
                }
            },
        )
    }
    #[cfg(not(unix))]
    pub fn read_file(_: &std::path::Path) -> Result<zeroize::Zeroizing<Vec<u8>>> {
        Err(Error::Invalid(
            "private encryption file validation unsupported on this platform".into(),
        ))
    }
    pub fn validate_tenants(&self, tenants: impl IntoIterator<Item = String>) -> Result<()> {
        if tenants.into_iter().collect::<BTreeSet<_>>() != self.tenants {
            return Err(Error::Invalid(
                "encryption tenant configuration mismatch".into(),
            ));
        }
        Ok(())
    }
    pub fn keys(&self) -> Arc<ReloadableKeyManager> {
        self.keys.clone()
    }
    pub async fn reload_from_json(&self, bytes: &[u8]) -> Result<()> {
        self.keys.reload_from_json(bytes).await?;
        self.codec.clear_dek_cache();
        Ok(())
    }
    pub fn codec_for_cpu(
        keys: Arc<dyn KeyManager>,
        cpu: Option<Arc<tokio::sync::Semaphore>>,
        encryption_cpu_wait: Duration,
        operations: usize,
    ) -> Arc<EnvelopeCodec> {
        Self::codec_for_cpu_with_decrypt(keys, cpu, None, encryption_cpu_wait, operations)
    }

    pub fn codec_for_cpu_with_decrypt(
        keys: Arc<dyn KeyManager>,
        cpu: Option<Arc<tokio::sync::Semaphore>>,
        decrypt_cpu: Option<Arc<tokio::sync::Semaphore>>,
        encryption_cpu_wait: Duration,
        operations: usize,
    ) -> Arc<EnvelopeCodec> {
        let mut codec = match cpu {
            Some(cpu) => EnvelopeCodec::with_cpu_budget(keys, cpu),
            None => EnvelopeCodec::new(keys),
        };
        if let Some(decrypt_cpu) = decrypt_cpu {
            codec = codec.with_decrypt_cpu_budget(decrypt_cpu);
        }
        Arc::new(
            codec
                .with_encryption_cpu_wait(encryption_cpu_wait)
                .with_operation_limit(operations),
        )
    }

    pub fn codec_for_provider(
        provider: Arc<dyn TenantKeyProvider>,
        cpu: Option<Arc<tokio::sync::Semaphore>>,
        encryption_cpu_wait: Duration,
        operations: usize,
    ) -> Arc<EnvelopeCodec> {
        Self::codec_for_cpu(provider, cpu, encryption_cpu_wait, operations)
    }

    pub fn codec_for_provider_with_decrypt(
        provider: Arc<dyn TenantKeyProvider>,
        cpu: Option<Arc<tokio::sync::Semaphore>>,
        decrypt_cpu: Option<Arc<tokio::sync::Semaphore>>,
        encryption_cpu_wait: Duration,
        operations: usize,
    ) -> Arc<EnvelopeCodec> {
        Self::codec_for_cpu_with_decrypt(
            provider,
            cpu,
            decrypt_cpu,
            encryption_cpu_wait,
            operations,
        )
    }

    fn from_kms(
        format_version: u32,
        region: String,
        credentials: ExplicitCredentials,
        configured: Vec<KmsTenant>,
    ) -> Result<ScopedKeys> {
        if format_version != 1 || configured.is_empty() {
            return Err(Error::Invalid("unsupported encryption profile".into()));
        }
        #[cfg(not(feature = "kms"))]
        {
            // Deserialized secret fields still drop through zeroizing ownership.
            let _ = (region, credentials);
            for tenant in configured {
                let _ = (
                    tenant.tenant,
                    tenant.active_key_arn,
                    tenant.permitted_key_arns,
                );
            }
            Err(Error::Invalid("AWS KMS support is not enabled".into()))
        }
        #[cfg(feature = "kms")]
        {
            let mut credentials = credentials;
            let client = Arc::new(crate::kms::AwsKmsClient::from_zeroizing_credentials(
                region.clone(),
                std::mem::take(&mut credentials.access_key_id),
                std::mem::take(&mut credentials.secret_access_key),
                credentials.session_token.take(),
            )?);
            let mut tenants: BTreeMap<String, Arc<dyn KeyManager>> = BTreeMap::new();
            let mut continuity_snapshots: BTreeMap<String, TenantContinuitySnapshot> =
                BTreeMap::new();
            for tenant in configured {
                crate::query::validate_id(&crate::model::IndexId {
                    tenant: tenant.tenant.clone(),
                    index: "key_profile".into(),
                })?;
                if tenants.contains_key(&tenant.tenant)
                    || tenant
                        .permitted_key_arns
                        .iter()
                        .any(|arn| arn.split(':').nth(3) != Some(region.as_str()))
                {
                    return Err(Error::Invalid("invalid encryption key scope".into()));
                }
                let tenant_records = tenant
                    .permitted_key_arns
                    .iter()
                    .map(|arn| {
                        (
                            arn.clone(),
                            RecordedKeyVersion {
                                algorithm: KeyVersionAlgorithm::Kms,
                                material_fingerprint: fingerprint_kms_key(arn),
                            },
                        )
                    })
                    .collect();
                let active_key_id = tenant.active_key_arn.clone();
                let manager = crate::kms::KmsKeyManager::new(
                    tenant.tenant.clone(),
                    tenant.active_key_arn,
                    tenant.permitted_key_arns,
                    client.clone(),
                )?;
                continuity_snapshots.insert(
                    tenant.tenant.clone(),
                    TenantContinuitySnapshot {
                        active_key_id,
                        active_algorithm: KeyVersionAlgorithm::Kms,
                        keys: tenant_records,
                    },
                );
                tenants.insert(tenant.tenant, Arc::new(manager));
            }
            Ok(ScopedKeys {
                tenants,
                continuity_snapshots,
            })
        }
    }
    pub async fn from_json(bytes: &[u8]) -> Result<Self> {
        Self::from_json_with_cpu(
            bytes,
            None,
            Duration::ZERO,
            crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
        )
        .await
    }

    pub(crate) async fn from_json_with_cpu(
        bytes: &[u8],
        cpu: Option<Arc<tokio::sync::Semaphore>>,
        encryption_cpu_wait: Duration,
        operations: usize,
    ) -> Result<Self> {
        Self::from_json_with_cpu_and_decrypt(bytes, cpu, None, encryption_cpu_wait, operations)
            .await
    }

    pub(crate) async fn from_json_with_cpu_and_decrypt(
        bytes: &[u8],
        cpu: Option<Arc<tokio::sync::Semaphore>>,
        decrypt_cpu: Option<Arc<tokio::sync::Semaphore>>,
        encryption_cpu_wait: Duration,
        operations: usize,
    ) -> Result<Self> {
        let initial = Self::from_key_file(bytes, None).await?;
        let tenants: BTreeSet<String> = initial.tenants.keys().cloned().collect();
        let keys = Arc::new(ReloadableKeyManager::new(initial, tenants.clone())?);
        Ok(Self {
            codec: Self::codec_for_cpu_with_decrypt(
                keys.clone(),
                cpu,
                decrypt_cpu,
                encryption_cpu_wait,
                operations,
            ),
            keys,
            tenants,
        })
    }

    #[cfg(test)]
    async fn from_json_with_continuity_budgets(
        bytes: &[u8],
        budgets: KeyContinuityBudgets,
    ) -> Result<Self> {
        let initial = Self::from_key_file(bytes, None).await?;
        let tenants: BTreeSet<String> = initial.tenants.keys().cloned().collect();
        let keys = Arc::new(ReloadableKeyManager::with_continuity_budgets(
            initial,
            tenants.clone(),
            budgets,
        )?);
        Ok(Self {
            codec: Self::codec_for_cpu(
                keys.clone(),
                None,
                Duration::ZERO,
                crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
            ),
            keys,
            tenants,
        })
    }

    pub(crate) fn directory_codec(
        root: &std::path::Path,
        cpu: Option<Arc<tokio::sync::Semaphore>>,
        encryption_cpu_wait: Duration,
        operations: usize,
    ) -> Result<(Arc<EnvelopeCodec>, Arc<DirectoryKeys>)> {
        directory::codec(root, cpu, None, encryption_cpu_wait, operations)
    }

    pub(crate) fn directory_codec_with_decrypt(
        root: &std::path::Path,
        cpu: Option<Arc<tokio::sync::Semaphore>>,
        decrypt_cpu: Option<Arc<tokio::sync::Semaphore>>,
        encryption_cpu_wait: Duration,
        operations: usize,
    ) -> Result<(Arc<EnvelopeCodec>, Arc<DirectoryKeys>)> {
        directory::codec(root, cpu, decrypt_cpu, encryption_cpu_wait, operations)
    }

    async fn from_key_file(bytes: &[u8], exact_tenant: Option<&str>) -> Result<ScopedKeys> {
        if bytes.len() > MAX_PRIVATE_PROFILE_BYTES {
            return Err(Error::Invalid(
                "encryption configuration exceeds limit".into(),
            ));
        }
        // Zeroization boundary: `bytes` is caller-owned (Zeroizing<Vec<u8>> from read_file /
        // ProjectedSecretRoot::read), and deserialized secret fields land in `Zeroizing<String>`,
        // while `serde_json` itself may allocate transient unzeroized scratch buffers during parse.
        let file: File = serde_json::from_slice(bytes)
            .map_err(|_| Error::Invalid("invalid encryption configuration".into()))?;
        let (format_version, configured) = match file {
            File::Development {
                format_version,
                allow_development_keys,
                tenants,
            } => {
                if !allow_development_keys || exact_tenant.is_some() {
                    return Err(Error::Invalid("unsupported encryption profile".into()));
                }
                (format_version, tenants)
            }
            File::SelfManaged {
                format_version,
                tenants,
            } => (format_version, tenants),
            File::AwsKms {
                format_version,
                region,
                credentials,
                tenants,
            } => {
                Self::validate_exact_tenant(
                    exact_tenant,
                    tenants.iter().map(|tenant| tenant.tenant.as_str()),
                )?;
                return Self::from_kms(format_version, region, credentials, tenants);
            }
        };
        if format_version != 1 || configured.is_empty() {
            return Err(Error::Invalid("unsupported encryption profile".into()));
        }
        Self::validate_exact_tenant(
            exact_tenant,
            configured.iter().map(|tenant| tenant.tenant.as_str()),
        )?;
        let mut tenants: BTreeMap<String, Arc<dyn KeyManager>> = BTreeMap::new();
        let mut continuity_snapshots: BTreeMap<String, TenantContinuitySnapshot> = BTreeMap::new();
        for tenant in configured {
            crate::query::validate_id(&crate::model::IndexId {
                tenant: tenant.tenant.clone(),
                index: "key_profile".into(),
            })?;
            if tenants.contains_key(&tenant.tenant)
                || tenant.keys.is_empty()
                || tenant.keys.len() > 32
            {
                return Err(Error::Invalid("invalid encryption key scope".into()));
            }
            type ParsedTenantKeyVersion = (SecretKey, Option<Zeroizing<Vec<u8>>>);
            let mut keys: BTreeMap<String, ParsedTenantKeyVersion> = BTreeMap::new();
            let mut tenant_records: BTreeMap<String, RecordedKeyVersion> = BTreeMap::new();
            for version in tenant.keys {
                if keys.contains_key(&version.key_id)
                    || version.key_hex.len() != 64
                    || !version.key_hex.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(Error::Invalid("invalid encryption key material".into()));
                }
                let mut secret = zeroize::Zeroizing::new([0u8; 32]);
                for (i, octet) in secret.iter_mut().enumerate() {
                    *octet = u8::from_str_radix(&version.key_hex[i * 2..i * 2 + 2], 16)
                        .map_err(|_| Error::Invalid("invalid encryption key material".into()))?;
                }
                let ml_kem_sk = version
                    .ml_kem_1024_secret_key_hex
                    .as_deref()
                    .map(|hex| decode_ml_kem_1024_secret_key(hex.as_str()))
                    .transpose()?;
                let algorithm = if ml_kem_sk.is_some() {
                    KeyVersionAlgorithm::Hybrid
                } else {
                    KeyVersionAlgorithm::Classical
                };
                let material_fingerprint =
                    fingerprint_key_material(&secret, ml_kem_sk.as_deref().map(Vec::as_slice));
                tenant_records.insert(
                    version.key_id.clone(),
                    RecordedKeyVersion {
                        algorithm,
                        material_fingerprint,
                    },
                );
                keys.insert(version.key_id.clone(), (SecretKey::new(*secret), ml_kem_sk));
            }
            let (current_kek, current_sk) = keys
                .remove(&tenant.current_key_id)
                .ok_or_else(|| Error::Invalid("current encryption key is missing".into()))?;
            let active_key_id = tenant.current_key_id.clone();
            let active_algorithm = if current_sk.is_some() {
                KeyVersionAlgorithm::Hybrid
            } else {
                KeyVersionAlgorithm::Classical
            };
            let manager: Arc<dyn KeyManager> = match current_sk {
                Some(current_sk) => {
                    let manager = HybridMlKemKeyManager::from_keypair_bytes(
                        tenant.tenant.clone(),
                        tenant.current_key_id.clone(),
                        current_kek,
                        &current_sk,
                    )?;
                    for (id, (kek, hist_sk)) in keys {
                        match hist_sk {
                            Some(hist_sk) => {
                                manager
                                    .register_historical_hybrid_key(id, kek, &hist_sk)
                                    .await?;
                            }
                            None => {
                                manager.register_legacy_aes256_gcm_key(id, kek).await?;
                            }
                        }
                    }
                    Arc::new(manager)
                }
                None => {
                    if keys.values().any(|(_, sk)| sk.is_some()) {
                        return Err(Error::Invalid(
                            "active classical key cannot mix with historical hybrid key".into(),
                        ));
                    }
                    let manager = if let Some((id, (secret, _))) = keys.pop_first() {
                        let manager = LocalKeyManager::new(tenant.tenant.clone(), id, secret)?;
                        for (id, (secret, _)) in keys {
                            manager.rotate(id, secret).await?;
                        }
                        manager.rotate(tenant.current_key_id, current_kek).await?;
                        manager
                    } else {
                        LocalKeyManager::new(
                            tenant.tenant.clone(),
                            tenant.current_key_id,
                            current_kek,
                        )?
                    };
                    Arc::new(manager)
                }
            };
            continuity_snapshots.insert(
                tenant.tenant.clone(),
                TenantContinuitySnapshot {
                    active_key_id,
                    active_algorithm,
                    keys: tenant_records,
                },
            );
            tenants.insert(tenant.tenant, manager);
        }
        Ok(ScopedKeys {
            tenants,
            continuity_snapshots,
        })
    }

    fn validate_exact_tenant<'a>(
        exact_tenant: Option<&str>,
        mut tenants: impl Iterator<Item = &'a str>,
    ) -> Result<()> {
        if let Some(exact_tenant) = exact_tenant
            && (tenants.next() != Some(exact_tenant) || tenants.next().is_some())
        {
            return Err(Error::Invalid(
                "encryption tenant configuration mismatch".into(),
            ));
        }
        Ok(())
    }
}

fn decode_ml_kem_1024_secret_key(hex: &str) -> Result<Zeroizing<Vec<u8>>> {
    if hex.len() != ML_KEM_1024_SECRET_KEY_LEN * 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Invalid("invalid encryption key material".into()));
    }
    let mut secret = Zeroizing::new(vec![0u8; ML_KEM_1024_SECRET_KEY_LEN]);
    for (i, octet) in secret.iter_mut().enumerate() {
        *octet = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
            .map_err(|_| Error::Invalid("invalid encryption key material".into()))?;
    }
    Ok(secret)
}

#[cfg(test)]
mod test_support {
    use serde::Serialize;
    use std::fmt::Write as _;
    use zeroize::Zeroizing;

    fn serialize_secret<S: serde::Serializer>(
        value: &Zeroizing<String>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(value.as_str())
    }

    fn serialize_optional_secret<S: serde::Serializer>(
        value: &Option<Zeroizing<String>>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        match value {
            Some(secret) => serializer.serialize_some(secret.as_str()),
            None => serializer.serialize_none(),
        }
    }

    #[derive(Serialize)]
    pub(super) struct TestProfile<'a> {
        pub provider: &'a str,
        pub format_version: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub allow_development_keys: Option<bool>,
        pub tenants: Vec<TestTenant<'a>>,
    }

    #[derive(Serialize)]
    pub(super) struct TestTenant<'a> {
        pub tenant: &'a str,
        pub current_key_id: &'a str,
        pub keys: Vec<TestKeyVersion<'a>>,
    }

    #[derive(Serialize)]
    pub(super) struct TestKeyVersion<'a> {
        pub key_id: &'a str,
        #[serde(serialize_with = "serialize_secret")]
        pub key_hex: Zeroizing<String>,
        #[serde(
            skip_serializing_if = "Option::is_none",
            serialize_with = "serialize_optional_secret"
        )]
        pub ml_kem_1024_secret_key_hex: Option<Zeroizing<String>>,
    }

    pub(super) fn encode_hex(bytes: &[u8]) -> Zeroizing<String> {
        let mut out = Zeroizing::new(String::with_capacity(bytes.len() * 2));
        for byte in bytes {
            let _ = write!(&mut *out, "{byte:02x}");
        }
        out
    }

    pub(super) fn classical_version(key_id: &str, fill: u8) -> TestKeyVersion<'_> {
        TestKeyVersion {
            key_id,
            key_hex: encode_hex(&[fill; 32]),
            ml_kem_1024_secret_key_hex: None,
        }
    }

    pub(super) fn hybrid_version<'a>(
        key_id: &'a str,
        fill: u8,
        ml_kem_sk: &[u8],
    ) -> TestKeyVersion<'a> {
        TestKeyVersion {
            key_id,
            key_hex: encode_hex(&[fill; 32]),
            ml_kem_1024_secret_key_hex: Some(encode_hex(ml_kem_sk)),
        }
    }

    pub(super) fn serialize_profile(profile: &TestProfile<'_>) -> Zeroizing<Vec<u8>> {
        let key_count: usize = profile.tenants.iter().map(|tenant| tenant.keys.len()).sum();
        let mut out = Zeroizing::new(Vec::with_capacity(512 + key_count * 7168));
        serde_json::to_writer(&mut *out, profile).unwrap();
        out
    }

    pub(super) fn serialize_single_tenant<'a>(
        provider: &'a str,
        tenant: &'a str,
        current_key_id: &'a str,
        keys: Vec<TestKeyVersion<'a>>,
    ) -> Zeroizing<Vec<u8>> {
        serialize_profile(&TestProfile {
            provider,
            format_version: 1,
            allow_development_keys: (provider == "development").then_some(true),
            tenants: vec![TestTenant {
                tenant,
                current_key_id,
                keys,
            }],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{
        TestKeyVersion, TestProfile, TestTenant, classical_version, encode_hex, hybrid_version,
        serialize_profile, serialize_single_tenant,
    };
    use super::*;
    use crate::{crypto::inspect_envelope, model::IndexId};
    use aws_lc_rs::constant_time::verify_slices_are_equal;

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

    #[tokio::test]
    async fn mixed_tenant_profile_routes_classical_and_hybrid_through_one_codec() {
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let profile_json = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-v1",
                    current_key_id: "v1",
                    keys: vec![classical_version("v1", 0x11)],
                },
                TestTenant {
                    tenant: "tenant-v2",
                    current_key_id: "v2",
                    keys: vec![hybrid_version("v2", 0x22, &sk_v2)],
                },
            ],
        });

        let profile = KeyProfile::from_json(&profile_json).await.unwrap();
        let ctx_v1 = context("tenant-v1");
        let ctx_v2 = context("tenant-v2");

        let ct_v1 = profile
            .codec
            .encrypt(&ctx_v1, b"classical-payload")
            .await
            .unwrap();
        let ct_v2 = profile
            .codec
            .encrypt(&ctx_v2, b"hybrid-payload")
            .await
            .unwrap();

        let info_v1 = inspect_envelope(&ct_v1).unwrap();
        let info_v2 = inspect_envelope(&ct_v2).unwrap();
        assert_eq!(info_v1.algorithm, EnvelopeAlgorithm::Aes256GcmV1);
        assert_eq!(info_v1.key_id, "v1");
        assert_eq!(
            info_v2.algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(info_v2.key_id, "v2");

        assert_eq!(
            profile
                .codec
                .decrypt(&ctx_v1, &ct_v1)
                .await
                .unwrap()
                .as_ref(),
            b"classical-payload"
        );
        assert_eq!(
            profile
                .codec
                .decrypt(&ctx_v2, &ct_v2)
                .await
                .unwrap()
                .as_ref(),
            b"hybrid-payload"
        );
        assert!(matches!(
            profile.codec.decrypt(&ctx_v1, &ct_v2).await,
            Err(Error::Corrupt(_))
        ));
        assert!(matches!(
            profile.codec.decrypt(&ctx_v2, &ct_v1).await,
            Err(Error::Corrupt(_))
        ));

        // Direct KeyManager forwarding preserves atomic (DataKey, EnvelopeAlgorithm) and unwrap checks.
        let keys = profile.keys();
        let (dk_v1, alg_v1) = keys.generate_data_key_for_envelope(&ctx_v1).await.unwrap();
        let (dk_v2, alg_v2) = keys.generate_data_key_for_envelope(&ctx_v2).await.unwrap();
        assert_eq!(alg_v1, EnvelopeAlgorithm::Aes256GcmV1);
        assert_eq!(alg_v2, EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1);

        let unwrapped_v1 = keys
            .unwrap_data_key_for_algorithm(&ctx_v1, alg_v1, &dk_v1.wrapped)
            .await
            .unwrap();
        let unwrapped_v2 = keys
            .unwrap_data_key_for_algorithm(&ctx_v2, alg_v2, &dk_v2.wrapped)
            .await
            .unwrap();
        assert!(
            verify_slices_are_equal(unwrapped_v1.as_bytes(), dk_v1.plaintext.as_bytes()).is_ok()
        );
        assert!(
            verify_slices_are_equal(unwrapped_v2.as_bytes(), dk_v2.plaintext.as_bytes()).is_ok()
        );
    }

    #[tokio::test]
    async fn rolling_upgrade_from_classical_to_hybrid_via_reload_preserves_legacy_and_bumps_epoch()
    {
        let ctx = context("tenant-a");
        let initial_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x10)],
        );

        let profile = KeyProfile::from_json(&initial_json).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 0);

        let cached_codec =
            EnvelopeCodec::new(profile.keys()).with_dek_cache(16, Duration::from_secs(60));
        let ct_v1 = profile
            .codec
            .encrypt(&ctx, b"legacy-v1-object")
            .await
            .unwrap();
        assert_eq!(
            inspect_envelope(&ct_v1).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );
        // Populate DekCache at epoch 0.
        assert_eq!(
            cached_codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"legacy-v1-object"
        );

        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let upgraded_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x10),
                hybrid_version("v2", 0x20, &sk_v2),
            ],
        );
        profile.reload_from_json(&upgraded_json).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 1);

        let ct_v2 = profile
            .codec
            .encrypt(&ctx, b"hybrid-v2-object")
            .await
            .unwrap();
        let info_v2 = inspect_envelope(&ct_v2).unwrap();
        assert_eq!(
            info_v2.algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(info_v2.key_id, "v2");

        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"legacy-v1-object"
        );
        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v2).await.unwrap().as_ref(),
            b"hybrid-v2-object"
        );
        assert_eq!(
            cached_codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"legacy-v1-object"
        );
        assert_eq!(
            cached_codec.decrypt(&ctx, &ct_v2).await.unwrap().as_ref(),
            b"hybrid-v2-object"
        );

        // Rotate again to hybrid v3, keeping historical hybrid v2 and retiring legacy v1.
        // Without calling cached_codec.clear_dek_cache(), the epoch bump invalidates cached v1 DEK.
        let sk_v3 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let rotated_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v3",
            vec![
                hybrid_version("v2", 0x20, &sk_v2),
                hybrid_version("v3", 0x30, &sk_v3),
            ],
        );
        profile.reload_from_json(&rotated_json).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 2);

        let ct_v3 = profile
            .codec
            .encrypt(&ctx, b"hybrid-v3-object")
            .await
            .unwrap();
        assert_eq!(inspect_envelope(&ct_v3).unwrap().key_id, "v3");
        assert_eq!(
            cached_codec.decrypt(&ctx, &ct_v2).await.unwrap().as_ref(),
            b"hybrid-v2-object"
        );
        assert_eq!(
            cached_codec.decrypt(&ctx, &ct_v3).await.unwrap().as_ref(),
            b"hybrid-v3-object"
        );
        assert!(matches!(
            cached_codec.decrypt(&ctx, &ct_v1).await,
            Err(Error::Dependency(_))
        ));
    }

    #[tokio::test]
    async fn rejects_in_place_classical_to_hybrid_and_hybrid_to_classical_key_id_mutation_on_reload()
     {
        let ctx = context("tenant-a");
        let initial_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x10)],
        );
        let profile = KeyProfile::from_json(&initial_json).await.unwrap();
        let ct_v1 = profile
            .codec
            .encrypt(&ctx, b"historical-v1-classical")
            .await
            .unwrap();
        assert_eq!(
            inspect_envelope(&ct_v1).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );

        let sk_v1 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let in_place_hybrid = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![hybrid_version("v1", 0x10, &sk_v1)],
        );
        let err = profile
            .reload_from_json(&in_place_hybrid)
            .await
            .unwrap_err();
        assert!(
            matches!(&err, Error::Invalid(msg) if msg.contains("fresh key_id") && msg.contains("retaining the historical key_id")),
            "unexpected error: {err:?}"
        );
        assert_eq!(profile.keys().unwrap_epoch(), 0);
        // Historical v1 classical decryption and encryption continue working unchanged.
        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"historical-v1-classical"
        );
        let ct_still_v1 = profile.codec.encrypt(&ctx, b"still-v1").await.unwrap();
        assert_eq!(
            inspect_envelope(&ct_still_v1).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );

        // Proper migration introduces fresh key_id v2 while retaining classical v1.
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let valid_upgrade = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x10),
                hybrid_version("v2", 0x20, &sk_v2),
            ],
        );
        profile.reload_from_json(&valid_upgrade).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 1);
        let ct_v2 = profile
            .codec
            .encrypt(&ctx, b"upgraded-v2-hybrid")
            .await
            .unwrap();
        assert_eq!(
            inspect_envelope(&ct_v2).unwrap().algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );

        // Mutating historical v1 to hybrid even while v2 is active is also rejected.
        let mutate_historical_v1 = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                hybrid_version("v1", 0x10, &sk_v1),
                hybrid_version("v2", 0x20, &sk_v2),
            ],
        );
        assert!(matches!(
            profile.reload_from_json(&mutate_historical_v1).await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(profile.keys().unwrap_epoch(), 1);

        // Mutating hybrid v2 to classical is likewise rejected.
        let sk_v3 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let mutate_v2_to_classical = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v3",
            vec![
                classical_version("v2", 0x20),
                hybrid_version("v3", 0x30, &sk_v3),
            ],
        );
        assert!(matches!(
            profile.reload_from_json(&mutate_v2_to_classical).await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(profile.keys().unwrap_epoch(), 1);

        // Retiring v1 cleanly succeeds, and subsequently reusing retired v1 as hybrid fails.
        let retire_v1 = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v3",
            vec![
                hybrid_version("v2", 0x20, &sk_v2),
                hybrid_version("v3", 0x30, &sk_v3),
            ],
        );
        profile.reload_from_json(&retire_v1).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 2);

        let reuse_retired_v1_as_hybrid = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v3",
            vec![
                hybrid_version("v1", 0x10, &sk_v1),
                hybrid_version("v2", 0x20, &sk_v2),
                hybrid_version("v3", 0x30, &sk_v3),
            ],
        );
        assert!(matches!(
            profile.reload_from_json(&reuse_retired_v1_as_hybrid).await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(profile.keys().unwrap_epoch(), 2);

        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v2).await.unwrap().as_ref(),
            b"upgraded-v2-hybrid"
        );
    }

    #[tokio::test]
    async fn rejects_invalid_ml_kem_config_and_preserves_active_hybrid_on_failed_reload() {
        let valid_sk = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let valid_hex = encode_hex(&valid_sk);

        let make_single = |keys: Vec<TestKeyVersion<'_>>, current: &str| {
            serialize_single_tenant("self_managed", "tenant-a", current, keys)
        };

        // 1. Bad hex lengths: short, odd, and too-long.
        for bad_hex in [
            Zeroizing::new("ab".repeat(32)),
            Zeroizing::new(format!("{}a", "ab".repeat(ML_KEM_1024_SECRET_KEY_LEN))),
            Zeroizing::new("ab".repeat(ML_KEM_1024_SECRET_KEY_LEN + 1)),
        ] {
            let bytes = make_single(
                vec![TestKeyVersion {
                    key_id: "v1",
                    key_hex: encode_hex(&[0x11; 32]),
                    ml_kem_1024_secret_key_hex: Some(bad_hex),
                }],
                "v1",
            );
            assert!(matches!(
                KeyProfile::from_json(&bytes).await,
                Err(Error::Invalid(_))
            ));
        }

        // 2. Non-hex ASCII characters and non-ASCII characters.
        let mut non_hex = Zeroizing::new(valid_hex.as_str().to_owned());
        non_hex.replace_range(0..1, "z");
        let bytes_non_hex = make_single(
            vec![TestKeyVersion {
                key_id: "v1",
                key_hex: encode_hex(&[0x11; 32]),
                ml_kem_1024_secret_key_hex: Some(non_hex),
            }],
            "v1",
        );
        assert!(matches!(
            KeyProfile::from_json(&bytes_non_hex).await,
            Err(Error::Invalid(_))
        ));

        // 3. Corrupt ML-KEM secret bytes (valid hex length, fails pairwise consistency check).
        let mut corrupt_sk = Zeroizing::new(valid_sk.to_vec());
        corrupt_sk[ML_KEM_1024_SECRET_KEY_LEN - 100] ^= 0xff;
        let bytes_corrupt = make_single(vec![hybrid_version("v1", 0x11, &corrupt_sk)], "v1");
        assert!(matches!(
            KeyProfile::from_json(&bytes_corrupt).await,
            Err(Error::Corrupt(_))
        ));

        // 4. Active classical key alongside historical hybrid key must fail closed.
        let bytes_downgrade = make_single(
            vec![
                classical_version("v1", 0x11),
                hybrid_version("v2", 0x22, &valid_sk),
            ],
            "v1",
        );
        assert!(matches!(
            KeyProfile::from_json(&bytes_downgrade).await,
            Err(Error::Invalid(_))
        ));

        // 5. Failed reload preserves prior active hybrid KeyManager and epoch.
        let active_bytes = make_single(vec![hybrid_version("v1", 0x11, &valid_sk)], "v1");
        let profile = KeyProfile::from_json(&active_bytes).await.unwrap();
        let ctx = context("tenant-a");
        let ct_before = profile
            .codec
            .encrypt(&ctx, b"active-hybrid-before-failed-reload")
            .await
            .unwrap();
        let epoch_before = profile.keys().unwrap_epoch();

        for bad_reload in [
            bytes_non_hex,
            bytes_corrupt,
            bytes_downgrade,
            serialize_single_tenant(
                "self_managed",
                "other-tenant",
                "v1",
                vec![hybrid_version("v1", 0x11, &valid_sk)],
            ),
        ] {
            assert!(profile.reload_from_json(&bad_reload).await.is_err());
        }

        assert_eq!(profile.keys().unwrap_epoch(), epoch_before);
        assert_eq!(
            profile
                .codec
                .decrypt(&ctx, &ct_before)
                .await
                .unwrap()
                .as_ref(),
            b"active-hybrid-before-failed-reload"
        );
        let ct_after = profile
            .codec
            .encrypt(&ctx, b"still-hybrid-after-failed-reload")
            .await
            .unwrap();
        let info_after = inspect_envelope(&ct_after).unwrap();
        assert_eq!(
            info_after.algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
        assert_eq!(info_after.key_id, "v1");
    }

    #[tokio::test]
    async fn reloadable_key_manager_keeps_envelope_algorithm_and_key_atomic_across_reload() {
        use tokio::sync::Barrier;

        let ctx = context("tenant-a");
        let initial_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x10)],
        );
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let upgraded_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x10),
                hybrid_version("v2", 0x20, &sk_v2),
            ],
        );

        let profile = KeyProfile::from_json(&initial_json).await.unwrap();
        let keys = profile.keys();

        // Reload concurrently from alg_id=1 -> alg_id=2 while generating envelope keys.
        let start = Arc::new(Barrier::new(3));
        let reload_start = Arc::clone(&start);
        let reload_keys = Arc::clone(&keys);
        let reload_task = tokio::spawn(async move {
            reload_start.wait().await;
            reload_keys.reload_from_json(&upgraded_json).await.unwrap();
        });

        let gen_start = Arc::clone(&start);
        let gen_keys = Arc::clone(&keys);
        let gen_ctx = ctx.clone();
        let gen_task = tokio::spawn(async move {
            gen_start.wait().await;
            let mut pairs = Vec::with_capacity(16);
            for _ in 0..16 {
                pairs.push(
                    gen_keys
                        .generate_data_key_for_envelope(&gen_ctx)
                        .await
                        .unwrap(),
                );
                tokio::task::yield_now().await;
            }
            pairs
        });

        start.wait().await;
        reload_task.await.unwrap();
        let pairs = gen_task.await.unwrap();

        for (dk, alg) in pairs {
            match dk.wrapped.key_id.as_str() {
                "v1" => assert_eq!(alg, EnvelopeAlgorithm::Aes256GcmV1),
                "v2" => assert_eq!(alg, EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1),
                other => panic!("unexpected key_id {other}"),
            }
            let unwrapped = keys
                .unwrap_data_key_for_algorithm(&ctx, alg, &dk.wrapped)
                .await
                .unwrap();
            assert!(verify_slices_are_equal(unwrapped.as_bytes(), dk.plaintext.as_bytes()).is_ok());
        }

        // After reload, ReloadableKeyManager::envelope_algorithm() falls back to the trait default
        // (Aes256GcmV1), so pairing it with generate_data_key() produces a mismatched hybrid key.
        let uncoordinated_alg = keys.envelope_algorithm();
        let post_reload_dk = keys.generate_data_key(&ctx).await.unwrap();
        assert_eq!(uncoordinated_alg, EnvelopeAlgorithm::Aes256GcmV1);
        assert_eq!(post_reload_dk.wrapped.key_id, "v2");
        assert!(matches!(
            keys.unwrap_data_key_for_algorithm(&ctx, uncoordinated_alg, &post_reload_dk.wrapped)
                .await,
            Err(Error::Corrupt(_))
        ));
    }

    #[tokio::test]
    async fn reloadable_key_manager_deterministic_in_flight_classical_to_hybrid_transition() {
        use tokio::sync::Barrier;

        let ctx = context("tenant-a");
        let initial_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x10)],
        );
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let upgraded_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x10),
                hybrid_version("v2", 0x20, &sk_v2),
            ],
        );

        let profile = KeyProfile::from_json(&initial_json).await.unwrap();
        let keys = profile.keys();

        // Arm the production ReloadableKeyManager pause point right after snapshot()
        // clones the v1 manager, before generate_data_key_for_envelope runs on it.
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        keys.arm_next_generate_for_envelope_gate(Arc::clone(&entered), Arc::clone(&release));

        let in_flight_keys = Arc::clone(&keys);
        let in_flight_ctx = ctx.clone();
        let in_flight = tokio::spawn(async move {
            in_flight_keys
                .generate_data_key_for_envelope(&in_flight_ctx)
                .await
                .unwrap()
        });

        // Wait deterministically until the in-flight call holds its v1 snapshot.
        entered.wait().await;

        // Migrate active profile v1 (classical) -> v2 (hybrid, retaining v1) mid-call.
        keys.reload_from_json(&upgraded_json).await.unwrap();
        assert_eq!(keys.unwrap_epoch(), 1);

        // Release the paused in-flight call and collect both in-flight and post-reload results.
        release.wait().await;
        let (in_flight_dk, in_flight_alg) = in_flight.await.unwrap();
        let (post_dk, post_alg) = keys.generate_data_key_for_envelope(&ctx).await.unwrap();

        assert_eq!(in_flight_alg, EnvelopeAlgorithm::Aes256GcmV1);
        assert_eq!(in_flight_dk.wrapped.key_id, "v1");
        assert_eq!(post_alg, EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1);
        assert_eq!(post_dk.wrapped.key_id, "v2");

        let unwrapped_in_flight = keys
            .unwrap_data_key_for_algorithm(&ctx, in_flight_alg, &in_flight_dk.wrapped)
            .await
            .unwrap();
        assert!(
            verify_slices_are_equal(
                unwrapped_in_flight.as_bytes(),
                in_flight_dk.plaintext.as_bytes(),
            )
            .is_ok()
        );
        let unwrapped_post = keys
            .unwrap_data_key_for_algorithm(&ctx, post_alg, &post_dk.wrapped)
            .await
            .unwrap();
        assert!(
            verify_slices_are_equal(unwrapped_post.as_bytes(), post_dk.plaintext.as_bytes())
                .is_ok()
        );
    }

    #[tokio::test]
    async fn rejects_classical_to_hybrid_migration_when_active_v1_omitted() {
        let ctx = context("tenant-a");
        let initial_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x10)],
        );
        let profile = KeyProfile::from_json(&initial_json).await.unwrap();
        let ct_v1 = profile
            .codec
            .encrypt(&ctx, b"classical-v1-before-bad-upgrade")
            .await
            .unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 0);

        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let omitted_v1_upgrade = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![hybrid_version("v2", 0x20, &sk_v2)],
        );
        assert!(matches!(
            profile.reload_from_json(&omitted_v1_upgrade).await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(profile.keys().unwrap_epoch(), 0);
        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"classical-v1-before-bad-upgrade"
        );
        let still_v1 = profile.codec.encrypt(&ctx, b"still-v1").await.unwrap();
        assert_eq!(
            inspect_envelope(&still_v1).unwrap().algorithm,
            EnvelopeAlgorithm::Aes256GcmV1
        );

        let valid_upgrade = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x10),
                hybrid_version("v2", 0x20, &sk_v2),
            ],
        );
        profile.reload_from_json(&valid_upgrade).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 1);
        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"classical-v1-before-bad-upgrade"
        );
        let ct_v2 = profile.codec.encrypt(&ctx, b"upgraded-v2").await.unwrap();
        assert_eq!(
            inspect_envelope(&ct_v2).unwrap().algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
    }

    #[tokio::test]
    async fn rejects_hybrid_to_fresh_classical_downgrade_with_omitted_history() {
        let ctx = context("tenant-a");
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let initial_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![hybrid_version("v2", 0x20, &sk_v2)],
        );
        let profile = KeyProfile::from_json(&initial_json).await.unwrap();
        let ct_v2 = profile
            .codec
            .encrypt(&ctx, b"hybrid-v2-payload")
            .await
            .unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 0);

        let downgrade_v3 = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v3",
            vec![classical_version("v3", 0x30)],
        );
        assert!(matches!(
            profile.reload_from_json(&downgrade_v3).await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(profile.keys().unwrap_epoch(), 0);
        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v2).await.unwrap().as_ref(),
            b"hybrid-v2-payload"
        );
        let still_v2 = profile.codec.encrypt(&ctx, b"still-v2").await.unwrap();
        assert_eq!(
            inspect_envelope(&still_v2).unwrap().algorithm,
            EnvelopeAlgorithm::HybridMlKem1024Aes256GcmV1
        );
    }

    #[tokio::test]
    async fn rejects_mutating_key_material_under_retained_key_id() {
        let ctx = context("tenant-a");
        let initial_json = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x10)],
        );
        let profile = KeyProfile::from_json(&initial_json).await.unwrap();
        let ct_v1 = profile
            .codec
            .encrypt(&ctx, b"historical-v1-data")
            .await
            .unwrap();

        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let mutated_v1_kek = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x99),
                hybrid_version("v2", 0x20, &sk_v2),
            ],
        );
        assert!(matches!(
            profile.reload_from_json(&mutated_v1_kek).await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(profile.keys().unwrap_epoch(), 0);
        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"historical-v1-data"
        );

        let valid_upgrade = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x10),
                hybrid_version("v2", 0x20, &sk_v2),
            ],
        );
        profile.reload_from_json(&valid_upgrade).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 1);
        let ct_v2 = profile
            .codec
            .encrypt(&ctx, b"hybrid-v2-data")
            .await
            .unwrap();

        // Mutating ML-KEM secret key material under existing hybrid key_id v2 is also rejected.
        let sk_v2_alt = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let mutated_v2_sk = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![
                classical_version("v1", 0x10),
                hybrid_version("v2", 0x20, &sk_v2_alt),
            ],
        );
        assert!(matches!(
            profile.reload_from_json(&mutated_v2_sk).await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(profile.keys().unwrap_epoch(), 1);
        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v1).await.unwrap().as_ref(),
            b"historical-v1-data"
        );
        assert_eq!(
            profile.codec.decrypt(&ctx, &ct_v2).await.unwrap().as_ref(),
            b"hybrid-v2-data"
        );
    }

    #[tokio::test]
    async fn continuity_budget_exhaustion_fails_closed_and_preserves_state() {
        let ctx_a = context("tenant-a");
        let ctx_b = context("tenant-b");

        // 1. Tenant budget exhaustion preserves existing continuity and active keys/epoch.
        let two_tenants = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-a",
                    current_key_id: "v1",
                    keys: vec![classical_version("v1", 0x10)],
                },
                TestTenant {
                    tenant: "tenant-b",
                    current_key_id: "b1",
                    keys: vec![classical_version("b1", 0x20)],
                },
            ],
        });
        let profile = KeyProfile::from_json_with_continuity_budgets(
            &two_tenants,
            KeyContinuityBudgets {
                max_tenants: 2,
                max_keys_per_tenant: 64,
                max_bytes: MAX_CONTINUITY_REGISTRY_BYTES,
            },
        )
        .await
        .unwrap();
        let ct_a = profile.codec.encrypt(&ctx_a, b"a-v1").await.unwrap();

        let three_tenants = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-a",
                    current_key_id: "v1",
                    keys: vec![classical_version("v1", 0x10)],
                },
                TestTenant {
                    tenant: "tenant-b",
                    current_key_id: "b1",
                    keys: vec![classical_version("b1", 0x20)],
                },
                TestTenant {
                    tenant: "tenant-c",
                    current_key_id: "c1",
                    keys: vec![classical_version("c1", 0x30)],
                },
            ],
        });
        assert!(matches!(
            profile.reload_from_json(&three_tenants).await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(profile.keys().unwrap_epoch(), 0);
        assert_eq!(
            profile.codec.decrypt(&ctx_a, &ct_a).await.unwrap().as_ref(),
            b"a-v1"
        );

        // 2. Per-tenant key budget exhaustion (including multi-tenant transactional rollback).
        let multi_tenant_profile = KeyProfile::from_json_with_continuity_budgets(
            &serialize_profile(&TestProfile {
                provider: "self_managed",
                format_version: 1,
                allow_development_keys: None,
                tenants: vec![
                    TestTenant {
                        tenant: "tenant-a",
                        current_key_id: "v1",
                        keys: vec![classical_version("v1", 0x10)],
                    },
                    TestTenant {
                        tenant: "tenant-b",
                        current_key_id: "b2",
                        keys: vec![classical_version("b1", 0x20), classical_version("b2", 0x21)],
                    },
                ],
            }),
            KeyContinuityBudgets {
                max_tenants: 16,
                max_keys_per_tenant: 2,
                max_bytes: MAX_CONTINUITY_REGISTRY_BYTES,
            },
        )
        .await
        .unwrap();
        let ct_b = multi_tenant_profile
            .codec
            .encrypt(&ctx_b, b"b-b2")
            .await
            .unwrap();

        // tenant-a validly adds v2, while tenant-b pushes union {b1, b2, b3} over max_keys=2.
        let batch_overflow = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-a",
                    current_key_id: "v2",
                    keys: vec![classical_version("v2", 0x11)],
                },
                TestTenant {
                    tenant: "tenant-b",
                    current_key_id: "b3",
                    keys: vec![classical_version("b3", 0x22)],
                },
            ],
        });
        assert!(matches!(
            multi_tenant_profile.reload_from_json(&batch_overflow).await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(multi_tenant_profile.keys().unwrap_epoch(), 0);
        assert_eq!(
            multi_tenant_profile
                .codec
                .decrypt(&ctx_b, &ct_b)
                .await
                .unwrap()
                .as_ref(),
            b"b-b2"
        );
        // Because the batch failed atomically, tenant-a's continuity did NOT record v2 (0x11),
        // so tenant-a can still introduce v2 with a different key material (0x12).
        let valid_after_rollback = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-a",
                    current_key_id: "v2",
                    keys: vec![classical_version("v2", 0x12)],
                },
                TestTenant {
                    tenant: "tenant-b",
                    current_key_id: "b2",
                    keys: vec![classical_version("b2", 0x21)],
                },
            ],
        });
        multi_tenant_profile
            .reload_from_json(&valid_after_rollback)
            .await
            .unwrap();
        assert_eq!(multi_tenant_profile.keys().unwrap_epoch(), 1);

        // 3. Registry byte budget exhaustion fails closed and preserves active manager + continuity.
        let exact_bytes = "tenant-a".len()
            + "v1".len()
            + ("v1".len() + std::mem::size_of::<RecordedKeyVersion>());
        let byte_bounded = KeyProfile::from_json_with_continuity_budgets(
            &serialize_single_tenant(
                "self_managed",
                "tenant-a",
                "v1",
                vec![classical_version("v1", 0x10)],
            ),
            KeyContinuityBudgets {
                max_tenants: 16,
                max_keys_per_tenant: 64,
                max_bytes: exact_bytes,
            },
        )
        .await
        .unwrap();
        let ct_exact = byte_bounded.codec.encrypt(&ctx_a, b"exact").await.unwrap();

        let rotate_v2 = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v2",
            vec![classical_version("v2", 0x20)],
        );
        assert!(matches!(
            byte_bounded.reload_from_json(&rotate_v2).await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(byte_bounded.keys().unwrap_epoch(), 0);
        assert_eq!(
            byte_bounded
                .codec
                .decrypt(&ctx_a, &ct_exact)
                .await
                .unwrap()
                .as_ref(),
            b"exact"
        );
        // Prior continuity for v1 is still enforced (mutating v1 key material is rejected).
        let mutated_v1 = serialize_single_tenant(
            "self_managed",
            "tenant-a",
            "v1",
            vec![classical_version("v1", 0x99)],
        );
        assert!(matches!(
            byte_bounded.reload_from_json(&mutated_v1).await,
            Err(Error::Invalid(_))
        ));
    }

    #[tokio::test]
    async fn continuity_byte_budget_allows_offsetting_swaps_in_both_orders_and_fails_one_byte_over()
    {
        let ctx_a = context("tenant-a");
        let ctx_b = context("tenant-b");

        let exact_swap_bytes = ("tenant-a".len()
            + "x".len()
            + ("x".len() + std::mem::size_of::<RecordedKeyVersion>())
            + ("long".len() + std::mem::size_of::<RecordedKeyVersion>()))
            + ("tenant-b".len()
                + "long".len()
                + ("x".len() + std::mem::size_of::<RecordedKeyVersion>())
                + ("long".len() + std::mem::size_of::<RecordedKeyVersion>()));
        assert_eq!(exact_swap_bytes, 163);

        let a_x_b_long = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-a",
                    current_key_id: "x",
                    keys: vec![
                        classical_version("x", 0x10),
                        classical_version("long", 0x11),
                    ],
                },
                TestTenant {
                    tenant: "tenant-b",
                    current_key_id: "long",
                    keys: vec![
                        classical_version("x", 0x20),
                        classical_version("long", 0x21),
                    ],
                },
            ],
        });
        let a_long_b_x = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-a",
                    current_key_id: "long",
                    keys: vec![
                        classical_version("x", 0x10),
                        classical_version("long", 0x11),
                    ],
                },
                TestTenant {
                    tenant: "tenant-b",
                    current_key_id: "x",
                    keys: vec![
                        classical_version("x", 0x20),
                        classical_version("long", 0x21),
                    ],
                },
            ],
        });

        let profile = KeyProfile::from_json_with_continuity_budgets(
            &a_x_b_long,
            KeyContinuityBudgets {
                max_tenants: 16,
                max_keys_per_tenant: 64,
                max_bytes: exact_swap_bytes,
            },
        )
        .await
        .unwrap();
        let ct_a0 = profile.codec.encrypt(&ctx_a, b"a0").await.unwrap();
        let ct_b0 = profile.codec.encrypt(&ctx_b, b"b0").await.unwrap();

        // Order 1: tenant-a expands ("x" -> "long") before tenant-b shrinks ("long" -> "x").
        profile.reload_from_json(&a_long_b_x).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 1);
        assert_eq!(
            profile
                .codec
                .decrypt(&ctx_a, &ct_a0)
                .await
                .unwrap()
                .as_ref(),
            b"a0"
        );
        assert_eq!(
            profile
                .codec
                .decrypt(&ctx_b, &ct_b0)
                .await
                .unwrap()
                .as_ref(),
            b"b0"
        );

        // Order 2: tenant-a shrinks ("long" -> "x") before tenant-b expands ("x" -> "long").
        profile.reload_from_json(&a_x_b_long).await.unwrap();
        assert_eq!(profile.keys().unwrap_epoch(), 2);

        // Exceeding exact limit by 1 byte fails closed with Error::Capacity and leaves epoch & state intact.
        let one_byte_budget = ("tenant-a".len()
            + "x".len()
            + ("x".len() + std::mem::size_of::<RecordedKeyVersion>())
            + ("long".len() + std::mem::size_of::<RecordedKeyVersion>())
            + ("long2".len() + std::mem::size_of::<RecordedKeyVersion>()))
            + ("tenant-b".len()
                + "long".len()
                + ("x".len() + std::mem::size_of::<RecordedKeyVersion>())
                + ("long".len() + std::mem::size_of::<RecordedKeyVersion>()));
        let bounded = KeyProfile::from_json_with_continuity_budgets(
            &serialize_profile(&TestProfile {
                provider: "self_managed",
                format_version: 1,
                allow_development_keys: None,
                tenants: vec![
                    TestTenant {
                        tenant: "tenant-a",
                        current_key_id: "x",
                        keys: vec![
                            classical_version("x", 0x10),
                            classical_version("long", 0x11),
                            classical_version("long2", 0x12),
                        ],
                    },
                    TestTenant {
                        tenant: "tenant-b",
                        current_key_id: "long",
                        keys: vec![
                            classical_version("x", 0x20),
                            classical_version("long", 0x21),
                        ],
                    },
                ],
            }),
            KeyContinuityBudgets {
                max_tenants: 16,
                max_keys_per_tenant: 64,
                max_bytes: one_byte_budget,
            },
        )
        .await
        .unwrap();
        let ct_before = bounded.codec.encrypt(&ctx_a, b"before-over").await.unwrap();
        let ct_b_before = bounded
            .codec
            .encrypt(&ctx_b, b"b-before-over")
            .await
            .unwrap();

        // Both swap directions succeed at the exact budget.
        let bounded_swapped = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-a",
                    current_key_id: "long",
                    keys: vec![
                        classical_version("x", 0x10),
                        classical_version("long", 0x11),
                        classical_version("long2", 0x12),
                    ],
                },
                TestTenant {
                    tenant: "tenant-b",
                    current_key_id: "x",
                    keys: vec![
                        classical_version("x", 0x20),
                        classical_version("long", 0x21),
                    ],
                },
            ],
        });
        bounded.reload_from_json(&bounded_swapped).await.unwrap();
        assert_eq!(bounded.keys().unwrap_epoch(), 1);

        // Swapping tenant-b back to "x" (1 byte) while advancing tenant-a from
        // "long" (4 bytes) to "long2" (5 bytes) increases total bytes by exactly 1
        // over `one_byte_budget` and must fail closed.
        let over_by_one = serialize_profile(&TestProfile {
            provider: "self_managed",
            format_version: 1,
            allow_development_keys: None,
            tenants: vec![
                TestTenant {
                    tenant: "tenant-a",
                    current_key_id: "long2",
                    keys: vec![
                        classical_version("x", 0x10),
                        classical_version("long", 0x11),
                        classical_version("long2", 0x12),
                    ],
                },
                TestTenant {
                    tenant: "tenant-b",
                    current_key_id: "x",
                    keys: vec![
                        classical_version("x", 0x20),
                        classical_version("long", 0x21),
                    ],
                },
            ],
        });
        assert!(matches!(
            bounded.reload_from_json(&over_by_one).await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(bounded.keys().unwrap_epoch(), 1);
        assert_eq!(
            bounded
                .codec
                .decrypt(&ctx_a, &ct_before)
                .await
                .unwrap()
                .as_ref(),
            b"before-over"
        );
        assert_eq!(
            bounded
                .codec
                .decrypt(&ctx_b, &ct_b_before)
                .await
                .unwrap()
                .as_ref(),
            b"b-before-over"
        );
        let ct_active = bounded.codec.encrypt(&ctx_a, b"still-long").await.unwrap();
        assert_eq!(inspect_envelope(&ct_active).unwrap().key_id, "long");
        let ct_b_active = bounded.codec.encrypt(&ctx_b, b"still-x").await.unwrap();
        assert_eq!(inspect_envelope(&ct_b_active).unwrap().key_id, "x");
    }
}
