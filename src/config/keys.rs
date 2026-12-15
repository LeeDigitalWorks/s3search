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
struct ScopedKeys {
    tenants: BTreeMap<String, Arc<dyn KeyManager>>,
}
#[async_trait]
impl KeyManager for ScopedKeys {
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
pub struct ReloadableKeyManager {
    inner: Arc<std::sync::RwLock<Arc<dyn KeyManager>>>,
    required_tenants: BTreeSet<String>,
    epoch: Arc<std::sync::atomic::AtomicU64>,
}

impl ReloadableKeyManager {
    fn new(initial: ScopedKeys, required_tenants: BTreeSet<String>) -> Self {
        Self {
            inner: Arc::new(std::sync::RwLock::new(Arc::new(initial))),
            required_tenants,
            epoch: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    fn snapshot(&self) -> Arc<dyn KeyManager> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Parse and validate `bytes`, build the replacement per-tenant keys, and
    /// atomically swap them in only after all required active tenants match.
    pub async fn reload_from_json(&self, bytes: &[u8]) -> Result<()> {
        let keys = KeyProfile::from_key_file(bytes, None).await?;
        let actual: BTreeSet<String> = keys.tenants.keys().cloned().collect();
        if !self.required_tenants.is_subset(&actual) {
            return Err(Error::Invalid(
                "encryption tenant configuration mismatch".into(),
            ));
        }
        let updated: Arc<dyn KeyManager> = Arc::new(keys);
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = updated;
        self.epoch.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(())
    }
}

#[async_trait]
impl KeyManager for ReloadableKeyManager {
    fn unwrap_epoch(&self) -> u64 {
        self.epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
        self.snapshot().generate_data_key(context).await
    }

    async fn generate_data_key_for_envelope(
        &self,
        context: &KeyContext,
    ) -> Result<(DataKey, EnvelopeAlgorithm)> {
        self.snapshot()
            .generate_data_key_for_envelope(context)
            .await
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
        use std::{
            io::Read,
            os::unix::fs::{MetadataExt, OpenOptionsExt},
        };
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
        if metadata.len() > MAX_PRIVATE_PROFILE_BYTES as u64 {
            return Err(Error::Invalid(
                "encryption configuration exceeds limit".into(),
            ));
        }
        // Preallocate from metadata.len() (+1 clamped to MAX_PRIVATE_PROFILE_BYTES) so
        // read_to_end avoids repeated reallocations leaving unzeroized heap copies.
        let prealloc = usize::try_from(metadata.len())
            .unwrap_or(MAX_PRIVATE_PROFILE_BYTES)
            .saturating_add(1)
            .min(MAX_PRIVATE_PROFILE_BYTES);
        let mut bytes = zeroize::Zeroizing::new(Vec::with_capacity(prealloc));
        file.take(MAX_PRIVATE_PROFILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| Error::Invalid("cannot read encryption configuration".into()))?;
        if bytes.len() > MAX_PRIVATE_PROFILE_BYTES {
            return Err(Error::Invalid(
                "encryption configuration exceeds limit".into(),
            ));
        }
        Ok(bytes)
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
        let codec = match cpu {
            Some(cpu) => EnvelopeCodec::with_cpu_budget(keys, cpu),
            None => EnvelopeCodec::new(keys),
        };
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
                let manager = crate::kms::KmsKeyManager::new(
                    tenant.tenant.clone(),
                    tenant.active_key_arn,
                    tenant.permitted_key_arns,
                    client.clone(),
                )?;
                tenants.insert(tenant.tenant, Arc::new(manager));
            }
            Ok(ScopedKeys { tenants })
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
        let initial = Self::from_key_file(bytes, None).await?;
        let tenants: BTreeSet<String> = initial.tenants.keys().cloned().collect();
        let keys = Arc::new(ReloadableKeyManager::new(initial, tenants.clone()));
        Ok(Self {
            codec: Self::codec_for_cpu(keys.clone(), cpu, encryption_cpu_wait, operations),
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
        directory::codec(root, cpu, encryption_cpu_wait, operations)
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
                keys.insert(version.key_id.clone(), (SecretKey::new(*secret), ml_kem_sk));
            }
            let (current_kek, current_sk) = keys
                .remove(&tenant.current_key_id)
                .ok_or_else(|| Error::Invalid("current encryption key is missing".into()))?;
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
            tenants.insert(tenant.tenant, manager);
        }
        Ok(ScopedKeys { tenants })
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
mod tests {
    use super::*;
    use crate::{crypto::inspect_envelope, model::IndexId};
    use aws_lc_rs::constant_time::verify_slices_are_equal;
    use serde_json::json;
    use std::fmt::Write as _;

    fn encode_hex(bytes: &[u8]) -> Zeroizing<String> {
        let mut out = Zeroizing::new(String::with_capacity(bytes.len() * 2));
        for byte in bytes {
            let _ = write!(&mut *out, "{byte:02x}");
        }
        out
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

    fn classical_version(key_id: &str, fill: u8) -> serde_json::Value {
        json!({
            "key_id": key_id,
            "key_hex": encode_hex(&[fill; 32]).as_str(),
        })
    }

    fn hybrid_version(key_id: &str, fill: u8, ml_kem_sk: &[u8]) -> serde_json::Value {
        json!({
            "key_id": key_id,
            "key_hex": encode_hex(&[fill; 32]).as_str(),
            "ml_kem_1024_secret_key_hex": encode_hex(ml_kem_sk).as_str(),
        })
    }

    #[tokio::test]
    async fn mixed_tenant_profile_routes_classical_and_hybrid_through_one_codec() {
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let profile_json = Zeroizing::new(
            serde_json::to_vec(&json!({
                "provider": "self_managed",
                "format_version": 1,
                "tenants": [
                    {
                        "tenant": "tenant-v1",
                        "current_key_id": "v1",
                        "keys": [classical_version("v1", 0x11)],
                    },
                    {
                        "tenant": "tenant-v2",
                        "current_key_id": "v2",
                        "keys": [hybrid_version("v2", 0x22, &sk_v2)],
                    },
                ],
            }))
            .unwrap(),
        );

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
        let initial_json = Zeroizing::new(
            serde_json::to_vec(&json!({
                "provider": "self_managed",
                "format_version": 1,
                "tenants": [{
                    "tenant": "tenant-a",
                    "current_key_id": "v1",
                    "keys": [classical_version("v1", 0x10)],
                }],
            }))
            .unwrap(),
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
        let upgraded_json = Zeroizing::new(
            serde_json::to_vec(&json!({
                "provider": "self_managed",
                "format_version": 1,
                "tenants": [{
                    "tenant": "tenant-a",
                    "current_key_id": "v2",
                    "keys": [
                        classical_version("v1", 0x10),
                        hybrid_version("v2", 0x20, &sk_v2),
                    ],
                }],
            }))
            .unwrap(),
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
        let rotated_json = Zeroizing::new(
            serde_json::to_vec(&json!({
                "provider": "self_managed",
                "format_version": 1,
                "tenants": [{
                    "tenant": "tenant-a",
                    "current_key_id": "v3",
                    "keys": [
                        hybrid_version("v2", 0x20, &sk_v2),
                        hybrid_version("v3", 0x30, &sk_v3),
                    ],
                }],
            }))
            .unwrap(),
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
    async fn rejects_invalid_ml_kem_config_and_preserves_active_hybrid_on_failed_reload() {
        let valid_sk = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let valid_hex = encode_hex(&valid_sk);

        let make_single = |keys: serde_json::Value, current: &str| {
            Zeroizing::new(
                serde_json::to_vec(&json!({
                    "provider": "self_managed",
                    "format_version": 1,
                    "tenants": [{
                        "tenant": "tenant-a",
                        "current_key_id": current,
                        "keys": keys,
                    }],
                }))
                .unwrap(),
            )
        };

        // 1. Bad hex lengths: short, odd, and too-long.
        for bad_hex in [
            Zeroizing::new("ab".repeat(32)),
            Zeroizing::new(format!("{}a", "ab".repeat(ML_KEM_1024_SECRET_KEY_LEN))),
            Zeroizing::new("ab".repeat(ML_KEM_1024_SECRET_KEY_LEN + 1)),
        ] {
            let bytes = make_single(
                json!([{
                    "key_id": "v1",
                    "key_hex": encode_hex(&[0x11; 32]).as_str(),
                    "ml_kem_1024_secret_key_hex": bad_hex.as_str(),
                }]),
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
            json!([{
                "key_id": "v1",
                "key_hex": encode_hex(&[0x11; 32]).as_str(),
                "ml_kem_1024_secret_key_hex": non_hex.as_str(),
            }]),
            "v1",
        );
        assert!(matches!(
            KeyProfile::from_json(&bytes_non_hex).await,
            Err(Error::Invalid(_))
        ));

        // 3. Corrupt ML-KEM secret bytes (valid hex length, fails pairwise consistency check).
        let mut corrupt_sk = Zeroizing::new(valid_sk.to_vec());
        corrupt_sk[ML_KEM_1024_SECRET_KEY_LEN - 100] ^= 0xff;
        let bytes_corrupt = make_single(json!([hybrid_version("v1", 0x11, &corrupt_sk)]), "v1");
        assert!(matches!(
            KeyProfile::from_json(&bytes_corrupt).await,
            Err(Error::Corrupt(_))
        ));

        // 4. Active classical key alongside historical hybrid key must fail closed.
        let bytes_downgrade = make_single(
            json!([
                classical_version("v1", 0x11),
                hybrid_version("v2", 0x22, &valid_sk),
            ]),
            "v1",
        );
        assert!(matches!(
            KeyProfile::from_json(&bytes_downgrade).await,
            Err(Error::Invalid(_))
        ));

        // 5. Failed reload preserves prior active hybrid KeyManager and epoch.
        let active_bytes = make_single(json!([hybrid_version("v1", 0x11, &valid_sk)]), "v1");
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
            Zeroizing::new(
                serde_json::to_vec(&json!({
                    "provider": "self_managed",
                    "format_version": 1,
                    "tenants": [{
                        "tenant": "other-tenant",
                        "current_key_id": "v1",
                        "keys": [hybrid_version("v1", 0x11, &valid_sk)],
                    }],
                }))
                .unwrap(),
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
        let initial_json = Zeroizing::new(
            serde_json::to_vec(&json!({
                "provider": "self_managed",
                "format_version": 1,
                "tenants": [{
                    "tenant": "tenant-a",
                    "current_key_id": "v1",
                    "keys": [classical_version("v1", 0x10)],
                }],
            }))
            .unwrap(),
        );
        let sk_v2 = HybridMlKemKeyManager::generate_mlkem1024_secret_key().unwrap();
        let upgraded_json = Zeroizing::new(
            serde_json::to_vec(&json!({
                "provider": "self_managed",
                "format_version": 1,
                "tenants": [{
                    "tenant": "tenant-a",
                    "current_key_id": "v2",
                    "keys": [
                        classical_version("v1", 0x10),
                        hybrid_version("v2", 0x20, &sk_v2),
                    ],
                }],
            }))
            .unwrap(),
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
}
