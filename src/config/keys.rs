//! Explicit private-file key configuration. Providers never fall back to development keys.
use super::MAX_PRIVATE_PROFILE_BYTES;
use crate::{
    Error, Result,
    crypto::{
        DataKey, EnvelopeCodec, KeyContext, KeyManager, LocalKeyManager, SecretKey,
        TenantKeyProvider, WrappedKey,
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
}
impl Drop for Version {
    fn drop(&mut self) {
        self.key_hex.zeroize();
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
        let manager = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        manager.generate_data_key(context).await
    }

    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        let manager = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        manager.unwrap_data_key(context, wrapped).await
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
        let mut bytes = zeroize::Zeroizing::new(Vec::new());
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
            let mut keys = BTreeMap::new();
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
                keys.insert(version.key_id.clone(), SecretKey::new(*secret));
            }
            let current = keys
                .remove(&tenant.current_key_id)
                .ok_or_else(|| Error::Invalid("current encryption key is missing".into()))?;
            let manager = if let Some((id, secret)) = keys.pop_first() {
                let manager = LocalKeyManager::new(tenant.tenant.clone(), id, secret)?;
                for (id, secret) in keys {
                    manager.rotate(id, secret).await?;
                }
                manager.rotate(tenant.current_key_id, current).await?;
                manager
            } else {
                LocalKeyManager::new(tenant.tenant.clone(), tenant.current_key_id, current)?
            };
            tenants.insert(tenant.tenant, Arc::new(manager));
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
