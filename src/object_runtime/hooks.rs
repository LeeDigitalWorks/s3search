use super::{
    Api, Arc, BTreeSet, Duration, EnvelopeCodec, KeyProfile, Result, Semaphore,
    lifecycle::{RuntimeProtocol, RuntimeRole, run_with_role_and_protocol_args},
    required,
    tenant_storage::BucketStoreOpener,
    watched_encryption_profile_with_budgets_and_decrypt,
};
use crate::{
    api::{directory::TenantRoster, resolver::TenantResolver, writer_routes::PlacementSource},
    crypto::{KeyManager, TenantKeyProvider},
};
use std::path::Path;
use tokio::sync::watch;

/// Optional programmatic extension hooks overriding file/env runtime wiring for Open-Core embedders.
#[derive(Clone, Default)]
pub struct RuntimeHooks {
    pub bucket_opener: Option<Arc<dyn BucketStoreOpener>>,
    pub tenant_resolver: Option<Arc<dyn TenantResolver>>,
    pub tenant_roster: Option<Arc<dyn TenantRoster>>,
    pub key_manager: Option<Arc<dyn KeyManager>>,
    pub tenant_key_provider: Option<Arc<dyn TenantKeyProvider>>,
    pub placement_source: Option<Arc<dyn PlacementSource>>,
    pub api_sink: Option<Arc<dyn Fn(Arc<Api>) + Send + Sync>>,
    pub on_listening: Option<Arc<dyn Fn(std::net::SocketAddr) + Send + Sync>>,
    pub shutdown: Option<watch::Receiver<bool>>,
    /// Explicitly allow loopback plaintext HTTP without `S3SEARCH_API_LOCAL_HTTP=1`.
    pub local_http: bool,
}

impl std::fmt::Debug for RuntimeHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeHooks")
            .field("has_bucket_opener", &self.bucket_opener.is_some())
            .field("has_tenant_resolver", &self.tenant_resolver.is_some())
            .field("has_tenant_roster", &self.tenant_roster.is_some())
            .field("has_key_manager", &self.key_manager.is_some())
            .field(
                "has_tenant_key_provider",
                &self.tenant_key_provider.is_some(),
            )
            .field("has_placement_source", &self.placement_source.is_some())
            .field("has_api_sink", &self.api_sink.is_some())
            .field("has_on_listening", &self.on_listening.is_some())
            .field("has_shutdown", &self.shutdown.is_some())
            .field("local_http", &self.local_http)
            .finish()
    }
}

/// Fluent builder configuring [`RuntimeHooks`] and CLI arguments before launching a server.
#[derive(Clone, Default, Debug)]
pub struct RuntimeBuilder {
    args: Vec<std::ffi::OsString>,
    hooks: RuntimeHooks,
}

impl RuntimeBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<std::ffi::OsString>,
    {
        self.args = args.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_bucket_opener(mut self, opener: Arc<dyn BucketStoreOpener>) -> Self {
        self.hooks.bucket_opener = Some(opener);
        self
    }

    pub fn with_tenant_resolver(mut self, resolver: Arc<dyn TenantResolver>) -> Self {
        self.hooks.tenant_resolver = Some(resolver);
        self
    }

    pub fn with_tenant_roster(mut self, roster: Arc<dyn TenantRoster>) -> Self {
        self.hooks.tenant_roster = Some(roster);
        self
    }

    pub fn with_key_manager(mut self, keys: Arc<dyn KeyManager>) -> Self {
        self.hooks.key_manager = Some(keys);
        self
    }

    pub fn with_tenant_key_provider(mut self, provider: Arc<dyn TenantKeyProvider>) -> Self {
        self.hooks.tenant_key_provider = Some(provider);
        self
    }

    pub fn with_placement_source(mut self, source: Arc<dyn PlacementSource>) -> Self {
        self.hooks.placement_source = Some(source);
        self
    }

    pub fn with_api_sink(mut self, sink: Arc<dyn Fn(Arc<Api>) + Send + Sync>) -> Self {
        self.hooks.api_sink = Some(sink);
        self
    }

    pub fn with_on_listening(
        mut self,
        callback: Arc<dyn Fn(std::net::SocketAddr) + Send + Sync>,
    ) -> Self {
        self.hooks.on_listening = Some(callback);
        self
    }

    pub fn with_shutdown(mut self, shutdown: watch::Receiver<bool>) -> Self {
        self.hooks.shutdown = Some(shutdown);
        self
    }

    pub fn with_local_http(mut self, local_http: bool) -> Self {
        self.hooks.local_http = local_http;
        self
    }

    pub fn with_hooks(mut self, hooks: RuntimeHooks) -> Self {
        self.hooks = hooks;
        self
    }

    pub async fn run_api(self) -> Result<()> {
        run_api_with_hooks(&self.args, self.hooks).await
    }

    pub async fn run_native_api(self) -> Result<()> {
        run_native_api_with_hooks(&self.args, self.hooks).await
    }
}

pub async fn run_api_with_hooks(args: &[std::ffi::OsString], hooks: RuntimeHooks) -> Result<()> {
    run_with_role_and_protocol_args(RuntimeRole::Api, RuntimeProtocol::S3Vectors, args, hooks).await
}

pub async fn run_native_api_with_hooks(
    args: &[std::ffi::OsString],
    hooks: RuntimeHooks,
) -> Result<()> {
    run_with_role_and_protocol_args(RuntimeRole::Api, RuntimeProtocol::NativeHttp, args, hooks)
        .await
}

pub(super) type EncryptionWatchState = (
    std::path::PathBuf,
    zeroize::Zeroizing<Vec<u8>>,
    Arc<crate::key_config::ReloadableKeyManager>,
);

pub(super) struct ResolvedEncryption {
    pub(super) codec: Option<Arc<EnvelopeCodec>>,
    pub(super) watch: Option<EncryptionWatchState>,
    pub(super) key_provider: Option<Arc<dyn TenantKeyProvider>>,
}

pub(super) async fn resolve_encryption(
    hooks: &RuntimeHooks,
    directory_mode: bool,
    tenants: &BTreeSet<String>,
    cpu: Arc<Semaphore>,
    decrypt_cpu: Arc<Semaphore>,
    encryption_cpu_wait: Duration,
    crypto_operations: usize,
) -> Result<ResolvedEncryption> {
    if let Some(provider) = &hooks.tenant_key_provider {
        let codec = KeyProfile::codec_for_provider_with_decrypt(
            Arc::clone(provider),
            Some(cpu),
            Some(decrypt_cpu),
            encryption_cpu_wait,
            crypto_operations,
        );
        return Ok(ResolvedEncryption {
            codec: Some(codec),
            watch: None,
            key_provider: Some(Arc::clone(provider)),
        });
    }
    if let Some(km) = &hooks.key_manager {
        let codec = KeyProfile::codec_for_cpu_with_decrypt(
            Arc::clone(km),
            Some(cpu),
            Some(decrypt_cpu),
            encryption_cpu_wait,
            crypto_operations,
        );
        return Ok(ResolvedEncryption {
            codec: Some(codec),
            watch: None,
            key_provider: None,
        });
    }
    if directory_mode {
        let (codec, keys) = KeyProfile::directory_codec_with_decrypt(
            Path::new(&required("S3SEARCH_TENANT_KEY_ROOT")?),
            Some(cpu),
            Some(decrypt_cpu),
            encryption_cpu_wait,
            crypto_operations,
        )?;
        let provider: Arc<dyn TenantKeyProvider> = keys;
        return Ok(ResolvedEncryption {
            codec: Some(codec),
            watch: None,
            key_provider: Some(provider),
        });
    }
    match watched_encryption_profile_with_budgets_and_decrypt(
        tenants,
        Some(cpu),
        Some(decrypt_cpu),
        encryption_cpu_wait,
        crypto_operations,
    )
    .await?
    {
        Some((codec, watch)) => Ok(ResolvedEncryption {
            codec: Some(codec),
            watch: Some(watch),
            key_provider: None,
        }),
        None => Ok(ResolvedEncryption {
            codec: None,
            watch: None,
            key_provider: None,
        }),
    }
}
