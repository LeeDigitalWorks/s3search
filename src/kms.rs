//! Consumer-scoped managed KMS adapter. No ambient credential discovery.
use crate::{
    Error, Result,
    crypto::{DataKey, KeyContext, KeyManager, SecretKey, WrappedKey},
};
use async_trait::async_trait;
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio::sync::Semaphore;
use zeroize::{Zeroize, Zeroizing};

pub type EncryptionContext = BTreeMap<String, String>;
/// SDK responses are deliberately not Debug: they contain plaintext key material.
pub struct GeneratedKey {
    pub key_id: String,
    pub plaintext: Zeroizing<Vec<u8>>,
    pub ciphertext: Vec<u8>,
}
pub struct DecryptedKey {
    pub key_id: String,
    pub plaintext: Zeroizing<Vec<u8>>,
}
/// Fixed categories prevent provider errors or credentials from entering logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KmsFailure {
    Unavailable,
    Denied,
    InvalidResponse,
}
#[async_trait]
pub trait KmsClient: Send + Sync {
    async fn generate(
        &self,
        key_arn: &str,
        context: EncryptionContext,
    ) -> std::result::Result<GeneratedKey, KmsFailure>;
    async fn decrypt(
        &self,
        key_arn: &str,
        ciphertext: &[u8],
        context: EncryptionContext,
    ) -> std::result::Result<DecryptedKey, KmsFailure>;
}
pub const DEFAULT_KMS_ADMISSION: usize = 16;
pub const MAX_KMS_ADMISSION: usize = 256;

pub struct KmsKeyManager {
    tenant: String,
    active: String,
    permitted: Vec<String>,
    client: Arc<dyn KmsClient>,
    admission: Arc<Semaphore>,
    admission_limit: usize,
}
fn valid_arn(value: &str) -> bool {
    if value.len() > 128 || !value.is_ascii() {
        return false;
    }
    let fields: Vec<_> = value.split(':').collect();
    if fields.len() != 6
        || fields[0] != "arn"
        || !matches!(fields[1], "aws" | "aws-us-gov" | "aws-cn")
        || fields[2] != "kms"
    {
        return false;
    }
    let region = fields[3];
    let account = fields[4];
    let Some(key) = fields[5].strip_prefix("key/") else {
        return false;
    };
    !region.is_empty()
        && region
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && account.len() == 12
        && account.bytes().all(|b| b.is_ascii_digit())
        && ((uuid::Uuid::parse_str(key).is_ok() && key.len() == 36)
            || (key.starts_with("mrk-")
                && key.len() == 36
                && key[4..].bytes().all(|b| b.is_ascii_hexdigit())))
}
fn context_fields(context: &KeyContext) -> EncryptionContext {
    BTreeMap::from([
        ("s3search:tenant".into(), context.index.tenant.clone()),
        ("s3search:index".into(), context.index.index.clone()),
        ("s3search:logical-object".into(), context.object_key.clone()),
    ])
}
fn failure(error: KmsFailure) -> Error {
    Error::Dependency(
        match error {
            KmsFailure::Unavailable => "KMS unavailable",
            KmsFailure::Denied => "KMS access denied",
            KmsFailure::InvalidResponse => "KMS invalid response",
        }
        .into(),
    )
}
fn secret(bytes: &[u8]) -> Result<SecretKey> {
    let mut key: [u8; 32] = bytes
        .try_into()
        .map_err(|_| failure(KmsFailure::InvalidResponse))?;
    let secret = SecretKey::new(key);
    key.zeroize();
    Ok(secret)
}
impl KmsKeyManager {
    pub fn new(
        tenant: String,
        active: String,
        permitted: Vec<String>,
        client: Arc<dyn KmsClient>,
    ) -> Result<Self> {
        if tenant.is_empty()
            || tenant.len() > 128
            || permitted.is_empty()
            || permitted.len() > 32
            || !valid_arn(&active)
            || !permitted.contains(&active)
            || permitted.iter().any(|key| !valid_arn(key))
            || permitted
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != permitted.len()
        {
            return Err(Error::Invalid(
                "invalid tenant KMS key configuration".into(),
            ));
        }
        Ok(Self {
            tenant,
            active,
            permitted,
            client,
            admission: Arc::new(Semaphore::new(DEFAULT_KMS_ADMISSION)),
            admission_limit: DEFAULT_KMS_ADMISSION,
        })
    }

    pub fn with_admission_limit(mut self, limit: usize) -> Self {
        let limit = limit.clamp(1, MAX_KMS_ADMISSION);
        self.admission_limit = limit;
        self.admission = Arc::new(Semaphore::new(limit));
        self
    }
    fn validate(&self, context: &KeyContext) -> Result<()> {
        context.validate()?;
        if context.index.tenant != self.tenant {
            return Err(Error::Unauthorized);
        }
        Ok(())
    }
}
#[async_trait]
impl KeyManager for KmsKeyManager {
    fn max_concurrent_operations(&self) -> usize {
        self.admission_limit
            .min(self.admission.available_permits().max(1))
    }

    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
        self.validate(context)?;
        let _permit = self
            .admission
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("KMS calls".into()))?;
        let generated = tokio::time::timeout(
            Duration::from_secs(2),
            self.client.generate(&self.active, context_fields(context)),
        )
        .await
        .map_err(|_| failure(KmsFailure::Unavailable))?
        .map_err(failure)?;
        if generated.key_id != self.active
            || generated.ciphertext.is_empty()
            || generated.ciphertext.len() > 6144
        {
            return Err(failure(KmsFailure::InvalidResponse));
        }
        Ok(DataKey {
            plaintext: secret(&generated.plaintext)?,
            wrapped: WrappedKey {
                key_id: generated.key_id,
                bytes: generated.ciphertext,
            },
        })
    }
    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.validate(context)?;
        if !self.permitted.contains(&wrapped.key_id)
            || wrapped.bytes.is_empty()
            || wrapped.bytes.len() > 6144
        {
            return Err(Error::Unauthorized);
        }
        let _permit = self
            .admission
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("KMS calls".into()))?;
        let decrypted = tokio::time::timeout(
            Duration::from_secs(2),
            self.client
                .decrypt(&wrapped.key_id, &wrapped.bytes, context_fields(context)),
        )
        .await
        .map_err(|_| failure(KmsFailure::Unavailable))?
        .map_err(failure)?;
        if decrypted.key_id != wrapped.key_id {
            return Err(failure(KmsFailure::InvalidResponse));
        }
        secret(&decrypted.plaintext)
    }
}

/// Standard AWS SDK transport with explicit static/session credentials only.
/// Construction performs no network I/O. No custom endpoint or discovery chain.
#[cfg(feature = "kms")]
pub struct AwsKmsClient {
    client: aws_sdk_kms::Client,
}
#[cfg(feature = "kms")]
impl AwsKmsClient {
    pub(crate) fn from_zeroizing_credentials(
        region: String,
        mut access_key_id: Zeroizing<String>,
        mut secret_access_key: Zeroizing<String>,
        mut session_token: Option<Zeroizing<String>>,
    ) -> Result<Self> {
        let explicit = aws_sdk_kms::config::Credentials::new(
            std::mem::take(&mut *access_key_id),
            std::mem::take(&mut *secret_access_key),
            session_token
                .as_mut()
                .map(|token| std::mem::take(&mut **token)),
            None,
            "s3search-private-profile",
        );
        Self::new(region, explicit)
    }

    pub fn new(region: String, credentials: aws_sdk_kms::config::Credentials) -> Result<Self> {
        use aws_sdk_kms::config::{
            BehaviorVersion, Region, retry::RetryConfig, timeout::TimeoutConfig,
        };
        if region.is_empty()
            || region.len() > 64
            || !region
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err(Error::Invalid("invalid KMS region".into()));
        }
        if credentials.access_key_id().is_empty()
            || credentials.secret_access_key().is_empty()
            || credentials.session_token().is_some_and(str::is_empty)
        {
            return Err(Error::Invalid("invalid explicit KMS credentials".into()));
        }
        let config = aws_sdk_kms::Config::builder()
            .behavior_version(BehaviorVersion::latest())
            .region(Region::new(region))
            .credentials_provider(credentials)
            .retry_config(RetryConfig::standard().with_max_attempts(1))
            .timeout_config(
                TimeoutConfig::builder()
                    .connect_timeout(Duration::from_millis(500))
                    .read_timeout(Duration::from_secs(1))
                    .operation_timeout(Duration::from_millis(1800))
                    .build(),
            )
            .build();
        Ok(Self {
            client: aws_sdk_kms::Client::from_conf(config),
        })
    }
}
#[cfg(feature = "kms")]
#[async_trait]
impl KmsClient for AwsKmsClient {
    async fn generate(
        &self,
        key_arn: &str,
        context: EncryptionContext,
    ) -> std::result::Result<GeneratedKey, KmsFailure> {
        let mut response = self
            .client
            .generate_data_key()
            .key_id(key_arn)
            .key_spec(aws_sdk_kms::types::DataKeySpec::Aes256)
            .set_encryption_context(Some(context.into_iter().collect()))
            .send()
            .await
            .map_err(|error| {
                use aws_sdk_kms::error::ProvideErrorMetadata;
                match error.as_service_error().and_then(|service| service.code()) {
                    Some(
                        "AccessDeniedException"
                        | "DisabledException"
                        | "KMSInvalidStateException"
                        | "NotFoundException"
                        | "IncorrectKeyException"
                        | "InvalidCiphertextException",
                    ) => KmsFailure::Denied,
                    _ => KmsFailure::Unavailable,
                }
            })?;
        // Move the SDK's plaintext buffer into zeroizing ownership; no plaintext clone.
        let plaintext = Zeroizing::new(
            response
                .plaintext
                .take()
                .ok_or(KmsFailure::InvalidResponse)?
                .into_inner(),
        );
        Ok(GeneratedKey {
            plaintext,
            key_id: response.key_id.take().ok_or(KmsFailure::InvalidResponse)?,
            ciphertext: response
                .ciphertext_blob
                .take()
                .ok_or(KmsFailure::InvalidResponse)?
                .into_inner(),
        })
    }
    async fn decrypt(
        &self,
        key_arn: &str,
        ciphertext: &[u8],
        context: EncryptionContext,
    ) -> std::result::Result<DecryptedKey, KmsFailure> {
        let mut response = self
            .client
            .decrypt()
            .key_id(key_arn)
            .encryption_algorithm(aws_sdk_kms::types::EncryptionAlgorithmSpec::SymmetricDefault)
            .ciphertext_blob(aws_sdk_kms::primitives::Blob::new(ciphertext))
            .set_encryption_context(Some(context.into_iter().collect()))
            .send()
            .await
            .map_err(|error| {
                use aws_sdk_kms::error::ProvideErrorMetadata;
                match error.as_service_error().and_then(|service| service.code()) {
                    Some(
                        "AccessDeniedException"
                        | "DisabledException"
                        | "KMSInvalidStateException"
                        | "NotFoundException"
                        | "IncorrectKeyException"
                        | "InvalidCiphertextException",
                    ) => KmsFailure::Denied,
                    _ => KmsFailure::Unavailable,
                }
            })?;
        let plaintext = Zeroizing::new(
            response
                .plaintext
                .take()
                .ok_or(KmsFailure::InvalidResponse)?
                .into_inner(),
        );
        if response.encryption_algorithm()
            != Some(&aws_sdk_kms::types::EncryptionAlgorithmSpec::SymmetricDefault)
        {
            return Err(KmsFailure::InvalidResponse);
        }
        Ok(DecryptedKey {
            plaintext,
            key_id: response.key_id.take().ok_or(KmsFailure::InvalidResponse)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoopKms;

    #[async_trait]
    impl KmsClient for NoopKms {
        async fn generate(
            &self,
            _key_arn: &str,
            _context: EncryptionContext,
        ) -> std::result::Result<GeneratedKey, KmsFailure> {
            Err(KmsFailure::Unavailable)
        }

        async fn decrypt(
            &self,
            _key_arn: &str,
            _ciphertext: &[u8],
            _context: EncryptionContext,
        ) -> std::result::Result<DecryptedKey, KmsFailure> {
            Err(KmsFailure::Unavailable)
        }
    }

    #[test]
    fn admission_limit_uses_default_and_clamps_to_bounds() {
        let arn = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789012";
        let default = KmsKeyManager::new(
            "tenant".into(),
            arn.into(),
            vec![arn.into()],
            Arc::new(NoopKms),
        )
        .unwrap();
        assert_eq!(default.admission.available_permits(), DEFAULT_KMS_ADMISSION);
        assert_eq!(
            default
                .with_admission_limit(0)
                .admission
                .available_permits(),
            1
        );

        let high = KmsKeyManager::new(
            "tenant".into(),
            arn.into(),
            vec![arn.into()],
            Arc::new(NoopKms),
        )
        .unwrap()
        .with_admission_limit(MAX_KMS_ADMISSION + 100);
        assert_eq!(high.admission.available_permits(), MAX_KMS_ADMISSION);

        let custom = KmsKeyManager::new(
            "tenant".into(),
            arn.into(),
            vec![arn.into()],
            Arc::new(NoopKms),
        )
        .unwrap()
        .with_admission_limit(64);
        assert_eq!(custom.admission.available_permits(), 64);
    }

    #[tokio::test]
    async fn custom_kms_client_composes_with_tenant_key_provider_and_envelope_codec() {
        use crate::crypto::{EnvelopeCodec, TenantChangeHook, TenantKeyProvider};
        use crate::model::IndexId;
        use std::sync::Mutex;

        struct AeadStubKmsClient {
            kek: [u8; 32],
        }

        impl AeadStubKmsClient {
            fn aad(key_arn: &str, context: &EncryptionContext) -> Vec<u8> {
                serde_json::to_vec(&(key_arn, context)).unwrap()
            }
        }

        #[async_trait]
        impl KmsClient for AeadStubKmsClient {
            async fn generate(
                &self,
                key_arn: &str,
                context: EncryptionContext,
            ) -> std::result::Result<GeneratedKey, KmsFailure> {
                let dek = [0x42u8; 32];
                let mut blob = Self::aad(key_arn, &context);
                blob.extend_from_slice(&dek);
                Ok(GeneratedKey {
                    key_id: key_arn.to_owned(),
                    plaintext: Zeroizing::new(dek.to_vec()),
                    ciphertext: blob,
                })
            }

            async fn decrypt(
                &self,
                key_arn: &str,
                ciphertext: &[u8],
                context: EncryptionContext,
            ) -> std::result::Result<DecryptedKey, KmsFailure> {
                let expected = Self::aad(key_arn, &context);
                let Some(dek) = ciphertext.strip_prefix(expected.as_slice()) else {
                    return Err(KmsFailure::Denied);
                };
                if dek.len() != 32 || self.kek[0] == 0 {
                    return Err(KmsFailure::InvalidResponse);
                }
                Ok(DecryptedKey {
                    key_id: key_arn.to_owned(),
                    plaintext: Zeroizing::new(dek.to_vec()),
                })
            }
        }

        struct BrokerKmsProvider {
            tenant: String,
            manager: Arc<dyn KeyManager>,
            hook: Mutex<Option<TenantChangeHook>>,
        }

        #[async_trait]
        impl KeyManager for BrokerKmsProvider {
            async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
                self.manager(&context.index.tenant)
                    .await?
                    .generate_data_key(context)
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
        }

        #[async_trait]
        impl TenantKeyProvider for BrokerKmsProvider {
            async fn manager(&self, tenant: &str) -> Result<Arc<dyn KeyManager>> {
                if tenant == self.tenant {
                    Ok(self.manager.clone())
                } else {
                    Err(Error::Unauthorized)
                }
            }

            fn set_eviction_hook(&self, hook: TenantChangeHook) {
                *self.hook.lock().unwrap() = Some(hook);
            }
        }

        let arn = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789012";
        let kms_mgr = Arc::new(
            KmsKeyManager::new(
                "tenant-kms".into(),
                arn.into(),
                vec![arn.into()],
                Arc::new(AeadStubKmsClient { kek: [0x7f; 32] }),
            )
            .unwrap(),
        );
        let provider: Arc<dyn TenantKeyProvider> = Arc::new(BrokerKmsProvider {
            tenant: "tenant-kms".into(),
            manager: kms_mgr,
            hook: Mutex::new(None),
        });
        let codec = EnvelopeCodec::new(provider.clone());
        let ctx = KeyContext {
            index: IndexId {
                tenant: "tenant-kms".into(),
                index: "idx".into(),
            },
            object_key:
                "v1/tenants/tenant-kms/indexes/idx/wal/11111111-1111-4111-8111-111111111111".into(),
        };
        let sealed = codec.encrypt(&ctx, b"kms-envelope-payload").await.unwrap();
        assert_eq!(
            codec.decrypt(&ctx, &sealed).await.unwrap().as_ref(),
            b"kms-envelope-payload"
        );
        let wrong_obj = KeyContext {
            index: ctx.index.clone(),
            object_key:
                "v1/tenants/tenant-kms/indexes/idx/wal/22222222-2222-4222-8222-222222222222".into(),
        };
        assert!(codec.decrypt(&wrong_obj, &sealed).await.is_err());
    }
}
