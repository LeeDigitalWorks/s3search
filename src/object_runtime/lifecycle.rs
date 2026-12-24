use super::{
    ActiveWork, Api, ApiConfig, ApiServer, Arc, BTreeSet, CheckpointCadence,
    ConditionalOperationBudget, ConfigResolver, DEFAULT_ADMITTED_WAIT_MS,
    DEFAULT_INDEX_WRITE_WAIT_MS, DIRECTORY_RESOLVER_ACTIVE_LOOKUPS, DIRECTORY_RESOLVER_CACHE_BYTES,
    DIRECTORY_RESOLVER_CACHE_TTL, DIRECTORY_RESOLVER_LOOKUP_TIMEOUT,
    DIRECTORY_RESOLVER_PENDING_LOOKUPS, Duration, Engine, EnvLookup, Error, FileTenantResolver,
    HttpBind, InnerOrphanScanner, KeyProfile, MAINTENANCE_DRAIN_LIMIT, MAX_ADMITTED_WAIT_MS,
    MAX_INDEX_WRITE_WAIT_MS, MAX_QUEUE_GROUP_BYTES, MaintenanceRoster, MaintenanceScheduler,
    Metrics, MetricsServer, NativeApiServer, ObjectCatalog, Path, Principal, ProcessEnv, Result,
    Semaphore, ServerConfig, SigV4Verifier, TenantResolver, WriterHandoff, WriterRoutes,
    assigned_maintenance, build_native_metadata, configured_checkpoint_disk_cache_with_resolver,
    configured_cpu_with_resolver, configured_engine_with_resolver, configured_store_with_placement,
    configured_writer_mtls, lease_routing_enabled, native_metadata_with_resolver,
    open_provider_store, optional, queue_collection_fill, read_page_token_key,
    readiness_with_resolver, recovery_cli, require_slot_protocol, required, resolve_bucket_pool,
    resolve_cell_placement_with_file, resolve_default_index_shards,
    resolve_global_tree_shard_probes, resolve_provider_store_settings,
    resolve_tenant_bucket_pools_with_file, resolve_wal_metadata_settings,
    resolve_worker_threads_with_resolver, tenant_storage,
    tenant_storage::{BucketOpenRequest, BucketStoreOpener, StaticCredentialsOpener},
    watch_bearer_tokens_file, watch_bucket_pools_file, watch_cell_placements_file,
    watch_credentials_file, watch_encryption_config_file, writer_lease, writer_routes_file,
};
use crate::{api::directory::TenantRoster, crypto::TenantChangeHook};
use tokio::sync::watch;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RuntimeRole {
    Api,
    Ingest,
    Query,
}

pub(super) fn resolve_role_settings(
    role: RuntimeRole,
    read_only_env: Option<bool>,
    maintenance_env: Option<bool>,
    maintain_assigned: bool,
    lease_ttl_ms: usize,
    has_handoff: bool,
) -> Result<(bool, bool)> {
    match role {
        RuntimeRole::Api => {
            let read_only = read_only_env.unwrap_or(false);
            let start_maintenance = maintenance_env.unwrap_or(!read_only);
            Ok((read_only, start_maintenance))
        }
        RuntimeRole::Ingest => {
            if read_only_env == Some(true) {
                return Err(Error::Invalid(
                    "s3search-ingest cannot enable S3SEARCH_API_READ_ONLY".into(),
                ));
            }
            let start_maintenance = maintenance_env.unwrap_or(true);
            Ok((false, start_maintenance))
        }
        RuntimeRole::Query => {
            if read_only_env == Some(false) {
                return Err(Error::Invalid(
                    "s3search-query requires read-only serving mode".into(),
                ));
            }
            if maintenance_env == Some(true) || maintain_assigned {
                return Err(Error::Invalid(
                    "s3search-query cannot run write or maintenance loops".into(),
                ));
            }
            if lease_ttl_ms > 0 {
                return Err(Error::Invalid(
                    "s3search-query cannot hold writer leases".into(),
                ));
            }
            if has_handoff {
                return Err(Error::Invalid(
                    "s3search-query cannot participate in writer handoff".into(),
                ));
            }
            Ok((true, false))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RuntimeProtocol {
    S3Vectors,
    NativeHttp,
}

enum BoundApiServer {
    S3Vectors(ApiServer),
    Native(NativeApiServer),
}

impl BoundApiServer {
    fn local_addr(&self) -> std::net::SocketAddr {
        match self {
            Self::S3Vectors(server) => server.local_addr(),
            Self::Native(server) => server.local_addr(),
        }
    }

    async fn wait_for_listener_loss(&mut self) {
        match self {
            Self::S3Vectors(server) => server.wait_for_listener_loss().await,
            Self::Native(server) => server.wait_for_listener_loss().await,
        }
    }

    async fn shutdown(self) -> Result<()> {
        match self {
            Self::S3Vectors(server) => server.shutdown().await,
            Self::Native(server) => server.shutdown().await,
        }
    }

    async fn shutdown_for_handoff(self) -> Result<()> {
        match self {
            Self::S3Vectors(server) => server.shutdown_for_handoff().await,
            Self::Native(server) => server.shutdown_for_handoff().await,
        }
    }
}

use super::hooks::{
    RuntimeHooks, resolve_encryption, run_api_with_hooks, run_native_api_with_hooks,
};

const DISABLE_THP_ENV: &str = "S3SEARCH_DISABLE_THP";

fn should_disable_thp_from_env(raw: Option<&str>) -> bool {
    let Some(trimmed) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return true;
    };
    !matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// Applies process-level memory policy before CLI handling or Tokio runtime startup.
///
/// On Linux, disables transparent huge pages (`PR_SET_THP_DISABLE`) by default to prevent
/// deferred-split THP cgroup memory bloat unless `S3SEARCH_DISABLE_THP` is set to a false
/// value (`0`, `false`, `no`, `off`). Unsupported kernels warn and continue.
pub fn configure_process_memory_policy() {
    let raw = std::env::var(DISABLE_THP_ENV).ok();
    if should_disable_thp_from_env(raw.as_deref()) {
        #[cfg(target_os = "linux")]
        if let Err(err) = rustix::thread::disable_transparent_huge_pages(true) {
            eprintln!(
                "warning: failed to disable transparent huge pages (PR_SET_THP_DISABLE): {err}; continuing"
            );
        }
    }
}

pub async fn run_api() -> Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    run_api_with_args(&args).await
}

pub async fn run_api_with_args(args: &[std::ffi::OsString]) -> Result<()> {
    run_api_with_hooks(args, RuntimeHooks::default()).await
}

pub async fn run_native_api() -> Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    run_native_api_with_args(&args).await
}

pub async fn run_native_api_with_args(args: &[std::ffi::OsString]) -> Result<()> {
    run_native_api_with_hooks(args, RuntimeHooks::default()).await
}

pub async fn run_ingest() -> Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    run_ingest_with_args(&args).await
}

pub async fn run_ingest_with_args(args: &[std::ffi::OsString]) -> Result<()> {
    run_with_role_and_protocol_args(
        RuntimeRole::Ingest,
        RuntimeProtocol::S3Vectors,
        args,
        RuntimeHooks::default(),
    )
    .await
}

pub async fn run_query() -> Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    run_query_with_args(&args).await
}

pub async fn run_query_with_args(args: &[std::ffi::OsString]) -> Result<()> {
    run_with_role_and_protocol_args(
        RuntimeRole::Query,
        RuntimeProtocol::S3Vectors,
        args,
        RuntimeHooks::default(),
    )
    .await
}

/// Validates `--config` when invoked as `validate-config --config <path>` on API binaries.
pub fn try_validate_config_args(args: &[std::ffi::OsString]) -> Option<Result<String>> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        return None;
    }
    match parse_cli_args(
        args,
        RuntimeRole::Api,
        RuntimeProtocol::S3Vectors,
        &ProcessEnv,
    ) {
        Ok(CliAction::ValidateConfig(path)) => Some(validate_config_summary(&path)),
        Ok(_) => None,
        Err(error) => {
            let is_validate = args.iter().any(|arg| arg == "validate-config");
            is_validate.then_some(Err(error))
        }
    }
}

pub(super) fn validate_config_summary_with_env<E: EnvLookup>(
    paths: &[std::path::PathBuf],
    env: &E,
) -> Result<String> {
    let config = ServerConfig::load_from_paths(paths)?;
    super::wiring::validate_runtime_env(&config, env)?;
    serde_json::to_string_pretty(&config.sanitized_summary())
        .map_err(|err| Error::Invalid(format!("failed to serialize config summary: {err}")))
}

fn validate_config_summary(paths: &[std::path::PathBuf]) -> Result<String> {
    validate_config_summary_with_env(paths, &ProcessEnv)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CliAction {
    Help(&'static str),
    ValidateConfig(Vec<std::path::PathBuf>),
    Run {
        config_paths: Vec<std::path::PathBuf>,
        command: CliCommand,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CliCommand {
    Serve { maintain_assigned: bool },
    WriterRouteStatus,
    Recovery(recovery_cli::RecoveryCommand),
}

fn runtime_usage(role: RuntimeRole, protocol: RuntimeProtocol) -> &'static str {
    match (role, protocol) {
        (RuntimeRole::Api, RuntimeProtocol::S3Vectors) => {
            "usage: s3search-api [--config <path> ...] [validate-config --config <path> ...|maintain-assigned|writer-route-status|recovery-plan|recovery-capture|recovery-verify|recovery-release|recovery-release-point]"
        }
        (RuntimeRole::Api, RuntimeProtocol::NativeHttp) => {
            "usage: s3search-native-api [--config <path> ...] [validate-config --config <path> ...|maintain-assigned|writer-route-status|recovery-plan|recovery-capture|recovery-verify|recovery-release|recovery-release-point]"
        }
        (RuntimeRole::Ingest, _) => {
            "usage: s3search-ingest [--config <path> ...] [maintain-assigned|writer-route-status|recovery-plan|recovery-capture|recovery-verify|recovery-release|recovery-release-point]"
        }
        (RuntimeRole::Query, _) => "usage: s3search-query [--config <path> ...]",
    }
}

fn resolve_env_config_paths<E: EnvLookup>(env: &E) -> Result<Vec<std::path::PathBuf>> {
    match env.get_text("S3SEARCH_CONFIG_FILE")? {
        None => Ok(Vec::new()),
        Some(value) => {
            if value.trim().is_empty() {
                return Err(Error::Invalid(
                    "S3SEARCH_CONFIG_FILE must not be empty".into(),
                ));
            }
            let mut paths = Vec::new();
            for segment in value.split(',') {
                let trimmed = segment.trim();
                if trimmed.is_empty() {
                    return Err(Error::Invalid(
                        "S3SEARCH_CONFIG_FILE must not contain empty config paths".into(),
                    ));
                }
                paths.push(std::path::PathBuf::from(trimmed));
            }
            if paths.len() > crate::config::server::MAX_CONFIG_LAYERS {
                return Err(Error::Invalid(format!(
                    "S3SEARCH_CONFIG_FILE supports at most {} layers",
                    crate::config::server::MAX_CONFIG_LAYERS
                )));
            }
            Ok(paths)
        }
    }
}

pub(super) fn parse_cli_args<E: EnvLookup>(
    raw_args: &[std::ffi::OsString],
    role: RuntimeRole,
    protocol: RuntimeProtocol,
    env: &E,
) -> Result<CliAction> {
    let usage = runtime_usage(role, protocol);
    let mut cli_config_paths: Vec<std::path::PathBuf> = Vec::new();
    let mut remaining = Vec::with_capacity(raw_args.len());
    let mut iter = raw_args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--help" || arg == "-h" {
            return Ok(CliAction::Help(usage));
        }
        if arg == "--config" {
            let Some(path) = iter.next() else {
                return Err(Error::Invalid("--config requires a file path".into()));
            };
            if path.is_empty() || path.to_str().is_some_and(|s| s.starts_with('-')) {
                return Err(Error::Invalid("--config requires a valid file path".into()));
            }
            if cli_config_paths.len() >= crate::config::server::MAX_CONFIG_LAYERS {
                return Err(Error::Invalid(format!(
                    "--config supports at most {} layers",
                    crate::config::server::MAX_CONFIG_LAYERS
                )));
            }
            cli_config_paths.push(std::path::PathBuf::from(path));
            continue;
        }
        if let Some(raw) = arg.to_str().and_then(|text| text.strip_prefix("--config=")) {
            if raw.is_empty() {
                return Err(Error::Invalid("--config requires a valid file path".into()));
            }
            if cli_config_paths.len() >= crate::config::server::MAX_CONFIG_LAYERS {
                return Err(Error::Invalid(format!(
                    "--config supports at most {} layers",
                    crate::config::server::MAX_CONFIG_LAYERS
                )));
            }
            cli_config_paths.push(std::path::PathBuf::from(raw));
            continue;
        }
        remaining.push(arg.clone());
    }

    if remaining
        .first()
        .is_some_and(|arg| arg == "validate-config")
    {
        if role != RuntimeRole::Api {
            return Err(Error::Invalid(usage.into()));
        }
        if remaining.len() != 1 {
            return Err(Error::Invalid(
                "usage: validate-config --config <path> ...".into(),
            ));
        }
        let paths = if cli_config_paths.is_empty() {
            let env_paths = resolve_env_config_paths(env)?;
            if env_paths.is_empty() {
                return Err(Error::Invalid(
                    "validate-config requires --config <path>".into(),
                ));
            }
            env_paths
        } else {
            cli_config_paths
        };
        return Ok(CliAction::ValidateConfig(paths));
    }

    let config_paths = if cli_config_paths.is_empty() {
        resolve_env_config_paths(env)?
    } else {
        cli_config_paths
    };

    if let Some(command) = recovery_cli::parse_args(&remaining, role)? {
        return Ok(CliAction::Run {
            config_paths,
            command: CliCommand::Recovery(command),
        });
    }

    let mut args = remaining.into_iter();
    let command = match (args.next(), args.next()) {
        (None, None) => CliCommand::Serve {
            maintain_assigned: false,
        },
        (Some(command), None) if command == "writer-route-status" && role != RuntimeRole::Query => {
            CliCommand::WriterRouteStatus
        }
        (Some(command), None) if command == "maintain-assigned" && role != RuntimeRole::Query => {
            CliCommand::Serve {
                maintain_assigned: true,
            }
        }
        _ => return Err(Error::Invalid(usage.into())),
    };

    Ok(CliAction::Run {
        config_paths,
        command,
    })
}

async fn open_hook_bucket_pool(
    opener: &dyn BucketStoreOpener,
    buckets: &[String],
    region: &str,
    codec: Option<Arc<crate::crypto::EnvelopeCodec>>,
    metrics: Arc<Metrics>,
    disk: Option<super::wiring::DiskCacheSettings>,
) -> Result<(
    crate::storage::ObjectStoreBlob,
    Vec<String>,
    Option<s3v_catalog::PlacementObserver>,
)> {
    use object_store::ObjectStore;

    if buckets.is_empty() {
        return Err(Error::Invalid(
            "bucket pool must contain at least one bucket".into(),
        ));
    }
    let (mut store, observer) = if buckets.len() == 1 {
        let store = opener
            .open(BucketOpenRequest {
                tenant: String::new(),
                bucket: buckets[0].clone(),
                endpoint: None,
                region: Some(region.to_owned()),
                credential_ref: None,
            })
            .await?;
        (store, None)
    } else {
        let opened = futures::future::try_join_all(buckets.iter().map(|bucket| {
            opener.open(BucketOpenRequest {
                tenant: String::new(),
                bucket: bucket.clone(),
                endpoint: None,
                region: Some(region.to_owned()),
                credential_ref: None,
            })
        }))
        .await?;
        let placement = crate::storage::striped::StripedPlacement::new(buckets.to_vec());
        let reads: Vec<(String, Arc<dyn ObjectStore>)> = buckets
            .iter()
            .cloned()
            .zip(
                opened
                    .iter()
                    .map(crate::storage::ObjectStoreBlob::read_backend),
            )
            .collect();
        let conditionals: Vec<(String, Arc<dyn ObjectStore>)> = buckets
            .iter()
            .cloned()
            .zip(
                opened
                    .iter()
                    .map(crate::storage::ObjectStoreBlob::conditional_backend),
            )
            .collect();
        let striped_reads = Arc::new(
            crate::storage::StripedObjectStore::with_named_buckets_and_placement(
                reads,
                placement.clone(),
            )?,
        );
        let striped_conditionals = Arc::new(
            crate::storage::StripedObjectStore::with_named_buckets_and_placement(
                conditionals,
                placement.clone(),
            )?,
        );
        let primary = opened
            .into_iter()
            .next()
            .expect("bucket pool verified non-empty");
        let observer: s3v_catalog::PlacementObserver =
            Arc::new(move |record| placement.register_record(record));
        (
            primary.with_routed_backends(striped_reads, striped_conditionals),
            Some(observer),
        )
    };
    store = store.with_metrics(metrics).with_conditional_blobs();
    if let Some(codec) = codec {
        store = store.with_encryption(codec);
    }
    if let Some(disk) = disk {
        store = store
            .with_checkpoint_disk_cache_persistent(disk.persistent)
            .with_checkpoint_disk_cache_concurrency(disk.concurrency)
            .with_checkpoint_disk_cache_limits(&disk.directory, disk.limits)?;
    }
    Ok((store, buckets.to_vec(), observer))
}

pub(super) async fn run_with_role_and_protocol_args(
    role: RuntimeRole,
    protocol: RuntimeProtocol,
    raw_args: &[std::ffi::OsString],
    hooks: RuntimeHooks,
) -> Result<()> {
    let (config_path, maintain_assigned) =
        match parse_cli_args(raw_args, role, protocol, &ProcessEnv)? {
            CliAction::Help(usage) => {
                println!("{usage}");
                return Ok(());
            }
            CliAction::ValidateConfig(paths) => {
                let summary = validate_config_summary(&paths)?;
                println!("{summary}");
                return Ok(());
            }
            CliAction::Run {
                config_paths,
                command,
            } => {
                let server_config = if config_paths.is_empty() {
                    None
                } else {
                    Some(ServerConfig::load_from_paths(&config_paths)?)
                };
                match command {
                    CliCommand::Recovery(recovery) => {
                        return recovery_cli::run_cli(recovery).await;
                    }
                    CliCommand::WriterRouteStatus => {
                        return writer_routes_file::print_status().await;
                    }
                    CliCommand::Serve { maintain_assigned } => (server_config, maintain_assigned),
                }
            }
        };
    let resolver = ConfigResolver::new(config_path.as_ref(), &ProcessEnv);
    let native_limits = resolver.resolve_native_api_limits()?;
    let cfg = resolver.config();
    let assigned = assigned_maintenance::parse(
        resolver
            .optional("S3SEARCH_MAINTENANCE_ASSIGNMENTS", None)?
            .as_deref(),
    )?;
    if maintain_assigned && assigned.is_empty() {
        return Err(Error::Invalid(
            "maintain-assigned requires at least one assignment".into(),
        ));
    }
    if let Some(backend) = resolver.optional("S3SEARCH_METADATA_BACKEND", None)?
        && backend != "object"
    {
        return Err(Error::Invalid(
            "only the object metadata backend is supported".into(),
        ));
    }
    if resolver.is_env_present("FDB_CLUSTER_FILE")
        || resolver.is_env_present("S3SEARCH_METADATA_CONFIG_FILE")
        || resolver.flag("S3SEARCH_POLICY_ENFORCE", cfg.server.policy_enforce)?
        || resolver.flag("S3SEARCH_GROUP_COMMITS", false)?
    {
        return Err(Error::Invalid(
            "legacy metadata, policy quota and grouped transaction settings must be removed".into(),
        ));
    }

    let http_limits = resolver.resolve_http_limits()?;
    let region = resolver.required("S3SEARCH_API_REGION", cfg.server.region.as_deref())?;
    let directory_prefix = resolver.optional(
        "S3SEARCH_TENANT_DIRECTORY_PREFIX",
        cfg.storage.directory_prefix.as_deref(),
    )?;
    let read_only_env = resolver.optional_flag("S3SEARCH_API_READ_ONLY", cfg.server.read_only)?;
    let maintenance_env =
        resolver.optional_flag("S3SEARCH_OBJECT_MAINTENANCE", cfg.maintenance.enabled)?;
    let lease_ttl_ms = resolver.usize_in(
        "S3SEARCH_WRITER_LEASE_TTL_MS",
        0..=3_600_000,
        cfg.maintenance.writer_lease_ttl_ms,
    )?;
    let writer_handoff = resolver
        .optional("S3SEARCH_WRITER_HANDOFF_DIR", None)?
        .map(|path| WriterHandoff::new(path.into()))
        .transpose()?;
    let (read_only, role_maintenance) = resolve_role_settings(
        role,
        read_only_env,
        maintenance_env,
        maintain_assigned,
        lease_ttl_ms,
        writer_handoff.is_some(),
    )?;
    if !assigned.is_empty() && directory_prefix.is_none() {
        return Err(Error::Invalid(
            "assigned maintenance requires directory mode".into(),
        ));
    }
    if maintain_assigned && (writer_handoff.is_some() || read_only) {
        return Err(Error::Invalid(
            "maintain-assigned requires a dedicated worker process".into(),
        ));
    }
    if writer_handoff.is_some() && (read_only || directory_prefix.is_none()) {
        return Err(Error::Invalid(
            "writer handoff requires the directory-backed writer API".into(),
        ));
    }
    if let Some(handoff) = &writer_handoff {
        handoff.reset_active().await?;
    }
    if hooks.key_manager.is_some() && hooks.tenant_key_provider.is_some() {
        return Err(Error::Invalid(
            "RuntimeHooks cannot set both key_manager and tenant_key_provider".into(),
        ));
    }
    let has_encryption_hook = hooks.key_manager.is_some() || hooks.tenant_key_provider.is_some();
    if has_encryption_hook
        && (optional("S3SEARCH_ENCRYPTION_CONFIG_FILE")?.is_some()
            || optional("S3SEARCH_TENANT_KEY_ROOT")?.is_some())
    {
        return Err(Error::Invalid(
            "RuntimeHooks encryption provider conflicts with S3SEARCH_ENCRYPTION_CONFIG_FILE / S3SEARCH_TENANT_KEY_ROOT"
                .into(),
        ));
    }
    if hooks.tenant_resolver.is_some() && optional("S3SEARCH_API_CREDENTIALS_FILE")?.is_some() {
        return Err(Error::Invalid(
            "RuntimeHooks.tenant_resolver conflicts with S3SEARCH_API_CREDENTIALS_FILE".into(),
        ));
    }
    let credentials_watch = if directory_prefix.is_none() && hooks.tenant_resolver.is_none() {
        let path = std::path::PathBuf::from(required("S3SEARCH_API_CREDENTIALS_FILE")?);
        let bytes = KeyProfile::read_file(&path)?;
        Some((path, bytes))
    } else {
        None
    };
    let bearer_tokens_file = optional("S3SEARCH_NATIVE_BEARER_TOKENS_FILE")?;
    if bearer_tokens_file.is_some() && protocol != RuntimeProtocol::NativeHttp {
        return Err(Error::Invalid(
            "S3SEARCH_NATIVE_BEARER_TOKENS_FILE requires native HTTP".into(),
        ));
    }
    let mut bearer_watch = None;
    let is_directory_mode = directory_prefix.is_some() || hooks.tenant_resolver.is_some();
    let verifier = {
        let verifier = if is_directory_mode {
            if directory_prefix.is_some()
                && (optional("S3SEARCH_API_CREDENTIALS_FILE")?.is_some()
                    || optional("S3SEARCH_ENCRYPTION_CONFIG_FILE")?.is_some())
            {
                return Err(Error::Invalid(
                    "directory mode uses mounted signing and tenant key providers".into(),
                ));
            }
            SigV4Verifier::for_directory(region.clone())
        } else {
            SigV4Verifier::from_json(
                region.clone(),
                &credentials_watch
                    .as_ref()
                    .expect("non-directory credentials file loaded")
                    .1,
            )
        }
        .map_err(|_| Error::Invalid("invalid API credential configuration".into()))?;
        let verifier = match bearer_tokens_file {
            Some(path) => {
                if directory_prefix.is_none() && !verifier.bearer_identities().is_empty() {
                    return Err(Error::Invalid(
                        "bearer_credentials in S3SEARCH_API_CREDENTIALS_FILE conflicts with S3SEARCH_NATIVE_BEARER_TOKENS_FILE"
                            .into(),
                    ));
                }
                let path = std::path::PathBuf::from(path);
                let bytes = KeyProfile::read_file(&path)?;
                let verifier =
                    verifier
                        .with_bearer_credentials_from_json(&bytes)
                        .map_err(|_| {
                            Error::Invalid("invalid native bearer token configuration".into())
                        })?;
                bearer_watch = Some((path, bytes));
                verifier
            }
            None => verifier,
        };
        Arc::new(verifier)
    };
    let tenants: BTreeSet<String> = verifier
        .identities()
        .into_iter()
        .chain(verifier.bearer_identities())
        .map(|(tenant, _)| tenant)
        .collect();
    let namespace = resolver.required("S3SEARCH_NAMESPACE", cfg.storage.namespace.as_deref())?;
    let writer_owner = resolver.required(
        "S3SEARCH_API_WRITER_OWNER",
        cfg.server.writer_owner.as_deref(),
    )?;
    crate::cell_placement::validate_base_writer_owner(&writer_owner)?;
    let index_write_wait_ms = resolver.usize_in(
        "S3SEARCH_INDEX_WRITE_WAIT_MS",
        DEFAULT_INDEX_WRITE_WAIT_MS..=MAX_INDEX_WRITE_WAIT_MS,
        DEFAULT_INDEX_WRITE_WAIT_MS,
    )?;
    if resolver
        .optional("S3SEARCH_PLACEMENT_REHEARSAL", None)?
        .is_some()
    {
        return Err(Error::Invalid(
            "placement rehearsal requires the rehearsal build".into(),
        ));
    }
    let (cpu_tasks, cpu) = configured_cpu_with_resolver(&resolver)?;
    let decrypt_cpu = Arc::new(Semaphore::new((cpu_tasks / 2).clamp(1, 16)));
    let default_crypto_operations = cfg
        .engine
        .max_crypto_operations
        .unwrap_or_else(|| super::default_crypto_operations(cpu_tasks));
    let crypto_operations = resolver.usize_in(
        "S3SEARCH_MAX_CRYPTO_OPERATIONS",
        1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
        default_crypto_operations,
    )?;
    let encryption_cpu_wait = Duration::from_millis(resolver.usize_in(
        "S3SEARCH_ENCRYPT_CPU_WAIT_MS",
        0..=MAX_ADMITTED_WAIT_MS,
        DEFAULT_ADMITTED_WAIT_MS,
    )? as u64);
    let resolved_encryption = resolve_encryption(
        &hooks,
        directory_prefix.is_some(),
        &tenants,
        cpu.clone(),
        decrypt_cpu,
        encryption_cpu_wait,
        crypto_operations,
    )
    .await?;
    let (codec, encryption_watch, key_provider) = (
        resolved_encryption.codec,
        resolved_encryption.watch,
        resolved_encryption.key_provider,
    );
    require_slot_protocol("S3SEARCH_COMMIT_PROTOCOL")?;
    let metrics = Arc::new(Metrics::default());
    metrics.enable_process_memory_metrics();
    let observability_cfg = resolver.resolve_observability()?;
    let observability = Arc::new(crate::observability::ObservabilityPipeline::from_config(
        &observability_cfg,
        metrics.clone(),
    )?);
    crate::observability::install_global(&observability);
    let usage_meter =
        crate::metering::UsageMeter::from_metering_config(&cfg.metering, metrics.clone())?;
    // The conditional-operation owner is distinct from the immutable-I/O owner.
    // Its collector observes the same permits without changing try_acquire,
    // existing permit lifetimes, capacity errors or the absence of a wait queue.
    // Engine, slot Root and claims adapters share immutable active/pending owners.
    // Raw inventory LIST/readiness HEAD joins only by explicit opt-in; retirement
    // and conditional operations retain their existing admission contracts.
    // The top-level startup-probe DELETE joins separately, after its conditional
    // permits drain. Its deadline and error priority do not require an outer lease.
    // The startup capability probe races two conditional operations on one key.
    let conditional_limit = resolver.usize_in(
        "S3SEARCH_MAX_CONDITIONAL_OPERATIONS",
        2..=1024,
        cfg.engine.max_conditional_operations,
    )?;
    let coordination_operations = Arc::new(Semaphore::new(conditional_limit));
    let conditional_budget =
        ConditionalOperationBudget::from_shared_operations(coordination_operations);
    metrics
        .register_observed_conditional_operation_budget(&conditional_budget, conditional_limit)?;
    let immutable_io = s3v_objstore::ImmutableIoBudget::with_concurrency(resolver.usize_in(
        "S3SEARCH_MAX_IMMUTABLE_IO",
        1..=s3v_objstore::ImmutableIoBudget::MAX_CONCURRENCY,
        cfg.engine.max_immutable_io,
    )?)?;
    metrics.register_immutable_io_budget(&immutable_io)?;
    let mut bucket_pools_watch = None;
    let (store, directory, readiness_store, static_buckets, placement_observer) =
        if let Some(prefix) = directory_prefix {
            let bucket = resolver.required(
                "S3SEARCH_DIRECTORY_BUCKET",
                cfg.storage.directory_bucket.as_deref(),
            )?;
            let provider_settings = resolve_provider_store_settings(&resolver)?;
            let wal_settings = resolve_wal_metadata_settings(&resolver)?;
            let control = open_provider_store(&provider_settings, bucket.clone())?
                .with_shared_io_budget(&immutable_io);
            // Every assignment shares this S3 endpoint, conditional policy and
            // credential source. Run its capability probe outside request deadlines.
            build_native_metadata(
                &wal_settings,
                control.conditional_backend(),
                &namespace,
                None,
                &conditional_budget,
            )?
            .with_read_backend(control.read_backend())
            .with_shared_immutable_io_budget(&immutable_io)
            .with_spaces_etags(control.uses_spaces_etags())
            .verify_provider("directory-probe")
            .await?;
            let source = Arc::new(crate::api::directory::DirectorySource::new(
                control.conditional_backend(),
                &prefix,
            )?);
            let pool_size = resolver.usize_in("S3SEARCH_TENANT_CLIENT_POOL", 1..=1024, 64)?;
            let bucket_opener: Arc<dyn BucketStoreOpener> = match &hooks.bucket_opener {
                Some(opener) => Arc::clone(opener),
                None => {
                    let provider_settings = provider_settings.clone();
                    Arc::new(StaticCredentialsOpener::from_fn(move |tenant_bucket| {
                        open_provider_store(&provider_settings, tenant_bucket)
                    }))
                }
            };
            let (tenant_pools, pools_file_watch) =
                resolve_tenant_bucket_pools_with_file(&resolver)?;
            let storage = Arc::new(
                tenant_storage::TenantStorage::new(
                    source.clone(),
                    control.conditional_backend(),
                    prefix.clone(),
                    namespace.clone(),
                    bucket.clone(),
                    std::num::NonZeroUsize::new(pool_size).unwrap(),
                    (conditional_budget.clone(), immutable_io.clone()),
                )
                .with_runtime_config(bucket_opener, wal_settings)
                .with_tenant_bucket_pools(tenant_pools),
            );
            bucket_pools_watch =
                pools_file_watch.map(|(path, initial)| (path, initial, Arc::clone(&storage)));
            let store = storage.adapters(open_provider_store(&provider_settings, bucket)?);
            let mut store = store.with_metrics(metrics.clone()).with_conditional_blobs();
            if let Some(codec) = codec.clone() {
                store = store.with_encryption(codec);
            }
            let store =
                if let Some(disk) = configured_checkpoint_disk_cache_with_resolver(&resolver)? {
                    store
                        .with_checkpoint_disk_cache_persistent(disk.persistent)
                        .with_checkpoint_disk_cache_concurrency(disk.concurrency)
                        .with_checkpoint_disk_cache_limits(&disk.directory, disk.limits)?
                } else {
                    store
                };
            let dir = Some((source, storage, control.conditional_backend(), prefix));
            (
                Arc::new(store.with_shared_io_budget(&immutable_io)),
                dir,
                Arc::new(control),
                Vec::new(),
                None,
            )
        } else {
            let (store, buckets, observer) = match &hooks.bucket_opener {
                Some(opener) => {
                    let buckets = resolve_bucket_pool(&resolver)?;
                    let disk = configured_checkpoint_disk_cache_with_resolver(&resolver)?;
                    open_hook_bucket_pool(
                        opener.as_ref(),
                        &buckets,
                        &region,
                        codec.clone(),
                        metrics.clone(),
                        disk,
                    )
                    .await?
                }
                None => configured_store_with_placement(&resolver, codec.clone(), metrics.clone())?,
            };
            let store = Arc::new(store.with_shared_io_budget(&immutable_io));
            (store.clone(), None, store, buckets, observer)
        };
    let backend = store.conditional_backend();
    let read_backend = store.read_backend();
    let metadata = Arc::new(
        native_metadata_with_resolver(
            &resolver,
            backend.clone(),
            &namespace,
            codec.clone(),
            &conditional_budget,
        )?
        .with_read_backend(read_backend.clone())
        .with_shared_immutable_io_budget(&immutable_io)
        .with_reader_pin_observer(metrics.clone())
        .with_checkpoint_retention_store(store.clone())
        .with_spaces_etags(store.uses_spaces_etags()),
    );
    let mut catalog = ObjectCatalog::new(backend, &namespace, codec.clone(), metadata.clone())?
        .with_read_backend(read_backend)
        .with_spaces_etags(store.uses_spaces_etags())
        .with_shared_conditional_budget(&conditional_budget);
    if let Some((_, storage, _, _)) = &directory {
        let storage_for_pools = Arc::clone(storage);
        let storage_for_obs = Arc::clone(storage);
        catalog = catalog
            .with_tenant_bucket_pools(Arc::new(move |tenant| {
                storage_for_pools.bucket_pool_for_tenant(tenant)
            }))
            .with_placement_observer(Arc::new(move |record| {
                storage_for_obs.register_index_placement(record);
            }));
    } else {
        catalog = catalog.with_bucket_pool(static_buckets);
        if let Some(observer) = placement_observer {
            catalog = catalog.with_placement_observer(observer);
        }
    }
    let catalog = Arc::new(catalog);

    let engine = configured_engine_with_resolver(
        &resolver,
        metadata.clone(),
        store.clone(),
        metrics.clone(),
        codec.is_some(),
        cpu,
        cpu_tasks,
    )?;
    let (cell_fence, cell_placements_watch) = resolve_cell_placement_with_file(&resolver)?;
    let engine = match &cell_fence {
        Some(fence) => engine.with_cell_placement_fence(fence.clone()),
        None => engine,
    };
    if maintain_assigned {
        let (source, storage, _, _) = directory.expect("validated directory mode");
        let engine = engine.with_compaction_worker_claims(true);
        return assigned_maintenance::run(&engine, &source, &storage, &assigned).await;
    }
    let engine = Arc::new(engine.with_delegated_maintenance(assigned.clone()));
    // Accept the retired pairing setting only at its historical disabled value.
    resolver.usize_in("S3SEARCH_GROUP_COMMIT_WAIT_MS", 0..=0, 0)?;
    let gc = &cfg.group_commit;
    let gc_wait_default = if gc.enabled { gc.wait_ms } else { 0 };
    let gc_idle_default = if gc.enabled { gc.idle_fill_ms } else { 0 };
    let gc_policy_default = if gc.enabled {
        gc.policy.as_deref()
    } else {
        None
    };
    let queue_wait = resolver.usize_in(
        "S3SEARCH_GROUP_COMMIT_QUEUE_WAIT_MS",
        0..=2000,
        gc_wait_default,
    )?;
    let idle_fill = resolver.usize_in(
        "S3SEARCH_GROUP_COMMIT_QUEUE_IDLE_FILL_MS",
        0..=queue_wait,
        gc_idle_default,
    )?;
    let queue_policy =
        resolver.optional("S3SEARCH_GROUP_COMMIT_QUEUE_POLICY", gc_policy_default)?;
    let fill = queue_collection_fill(queue_policy.as_deref(), queue_wait, idle_fill)?;
    let queue_bytes = resolver.usize_in(
        "S3SEARCH_GROUP_COMMIT_QUEUE_BYTES",
        1..=MAX_QUEUE_GROUP_BYTES,
        gc.max_bytes,
    )?;
    let queue_wait = Duration::from_millis(queue_wait as u64);
    let freshness_authority_enabled =
        resolver.flag("S3SEARCH_FRESHNESS_AUTHORITY_ENABLED", false)?;
    let admission_settings = resolver
        .resolve_local_admission_config(http_limits.requests, http_limits.reserved_vector_reads)?;
    let admission_sync: Option<super::auth_watch::AdmissionSync> = match admission_settings {
        Some(settings) => {
            if is_directory_mode {
                return Err(Error::Invalid(
                    "S3SEARCH_ADMISSION_ENABLED is not supported with directory-backed tenant resolution".into(),
                ));
            }
            let initial_tenants: Vec<String> = verifier.tenants().into_iter().collect();
            if initial_tenants.is_empty() {
                return Err(Error::Invalid(
                    "S3SEARCH_ADMISSION_ENABLED requires at least one configured credential tenant"
                        .into(),
                ));
            }
            let local_policy = settings.policy;
            let safe_res = settings
                .wfq
                .default_reserved_concurrency
                .min(local_policy.tenant_foreground_concurrency)
                .min(settings.wfq.shared_foreground_concurrency / (initial_tenants.len() as u32));
            let mut wfq = settings.wfq;
            wfq.default_reserved_concurrency = safe_res;
            let downstream_cpu = resolve_worker_threads_with_resolver(&resolver)?
                .unwrap_or(cpu_tasks)
                .clamp(1, u32::MAX as usize) as u32;
            let admission = crate::admission::LocalAdmission::new(
                crate::admission::AdmissionConfig {
                    cell: region.clone(),
                    process: uuid::Uuid::new_v4().to_string(),
                    tenants: initial_tenants.clone(),
                    tenant_foreground_concurrency: local_policy.tenant_foreground_concurrency,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 1,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(crate::admission::SystemAdmissionClock::default()),
            )
            .map_err(|e| Error::Invalid(format!("invalid local admission config: {e}")))?
            .with_wfq(wfq)
            .map_err(|e| Error::Invalid(format!("invalid WFQ admission config: {e}")))?
            .with_downstream_cpu_parallelism(downstream_cpu)
            .map_err(|e| Error::Invalid(format!("invalid downstream CPU parallelism: {e}")))?;
            let admission = match settings.per_credential_concurrency {
                Some(limit) => admission
                    .with_per_credential_concurrency(limit)
                    .map_err(|e| Error::Invalid(format!("invalid per-credential limit: {e}")))?,
                None => admission,
            };
            admission
                .mark_tenants_local_static(&initial_tenants)
                .map_err(|e| Error::Invalid(format!("failed marking local static tenants: {e}")))?;
            admission
                .sync_tenants_with_local_policy(initial_tenants, &local_policy)
                .map_err(|e| Error::Invalid(format!("failed initializing local admission: {e}")))?;
            Some(super::auth_watch::AdmissionSync {
                admission: Arc::new(admission),
                policy: local_policy,
                reload_lock: Arc::new(std::sync::Mutex::new(())),
            })
        }
        None => None,
    };
    let api = Api::new(
        engine.clone(),
        catalog.clone(),
        ApiConfig {
            region,
            account_id: "000000000000".into(),
            writer_owner: writer_owner.clone(),
        },
    )?
    .with_default_index_shards(resolve_default_index_shards(&resolver)?)?
    .with_global_tree_shard_probes(resolve_global_tree_shard_probes(&resolver)?)
    .with_freshness_authority_enabled(freshness_authority_enabled)
    .with_operation_limit(http_limits.requests)
    .with_index_write_wait(Duration::from_millis(index_write_wait_ms as u64));
    let api = match &admission_sync {
        Some(sync) => api.with_admission(sync.admission.clone()),
        None => api,
    };
    let api = match &usage_meter {
        Some(meter) => api.with_usage_meter(meter.clone()),
        None => api,
    };
    let api = api.with_opportunistic_group_commit_queue(queue_wait, queue_bytes, fill);
    let api = api.with_group_commit_members(resolver.usize_in(
        "S3SEARCH_GROUP_COMMIT_QUEUE_MEMBERS",
        1..=s3v_format::queued_group::MAX_MANIFEST_MEMBERS,
        gc.max_members,
    )?)?;
    let max_index_waiters = resolver.usize_in(
        "S3SEARCH_GROUP_COMMIT_MAX_INDEX_WAITERS",
        1..=Api::MAX_GROUP_COMMIT_INDEX_WAITERS,
        gc.max_index_waiters,
    )?;
    let max_pod_writes = resolver.usize_in(
        "S3SEARCH_GROUP_COMMIT_MAX_POD_WRITES",
        1..=Api::MAX_GROUP_COMMIT_POD_WRITES,
        gc.max_pod_writes,
    )?;
    let api = api.with_group_commit_capacity(max_index_waiters, max_pod_writes)?;
    if lease_ttl_ms > 0 {
        if lease_ttl_ms < 1_000 {
            return Err(Error::Invalid(
                "S3SEARCH_WRITER_LEASE_TTL_MS must be 0 or at least 1000".into(),
            ));
        }
        if read_only {
            return Err(Error::Invalid(
                "read-only API cannot hold writer leases".into(),
            ));
        }
    }
    let routes_file_path = resolver.optional("S3SEARCH_WRITER_ROUTES_FILE", None)?;
    let lease_routing_flag = resolver.optional_flag(
        "S3SEARCH_WRITER_LEASE_ROUTING",
        cfg.maintenance.writer_lease_routing,
    )?;
    let use_lease_routing =
        lease_routing_enabled(routes_file_path.is_some(), lease_ttl_ms, lease_routing_flag)?;
    if hooks.placement_source.is_some() && (routes_file_path.is_some() || use_lease_routing) {
        return Err(Error::Invalid(
            "RuntimeHooks.placement_source conflicts with S3SEARCH_WRITER_ROUTES_FILE / S3SEARCH_WRITER_LEASE_ROUTING"
                .into(),
        ));
    }
    let mut writer_mtls = configured_writer_mtls()?;
    let writer_routes = match routes_file_path {
        Some(path) => Some(
            writer_routes_file::WriterRoutesFile::open_with_mtls(
                path.into(),
                http_limits.requests,
                writer_mtls.take(),
            )
            .await?,
        ),
        None => None,
    };
    let lease_routes = if use_lease_routing {
        let limit = writer_routes_file::paused_requests_limit(http_limits.requests)?;
        Some(Arc::new(WriterRoutes::empty_with_mtls(
            limit,
            writer_mtls.take(),
        )?))
    } else {
        None
    };
    let source_routes = match &hooks.placement_source {
        Some(source) => {
            let limit = writer_routes_file::paused_requests_limit(http_limits.requests)?;
            let routes = Arc::new(WriterRoutes::empty_with_mtls(limit, writer_mtls.take())?);
            routes.sync_from(source.as_ref()).await?;
            Some(routes)
        }
        None => None,
    };
    let api = match (&writer_routes, &lease_routes, &source_routes) {
        (Some(file), _, _) => api.with_writer_routes(file.routes.clone()),
        (None, Some(routes), _) => api.with_writer_routes(routes.clone()),
        (None, None, Some(routes)) => api.with_writer_routes(routes.clone()),
        (None, None, None) => api,
    };
    let api = match &cell_fence {
        Some(fence) => api.with_cell_placement_fence(fence.clone()),
        None => api,
    };
    let api = match optional("S3SEARCH_PAGE_TOKEN_KEY_FILE")? {
        Some(path) => api.with_page_token_key(read_page_token_key(Path::new(&path))?),
        None => api,
    };
    let api = Arc::new(api);
    if let Some(sink) = &hooks.api_sink {
        sink(api.clone());
    }
    let address = resolver
        .required("S3SEARCH_API_LISTEN", cfg.server.listen.as_deref())?
        .parse()
        .map_err(|_| Error::Invalid("invalid API listen address".into()))?;
    let http_bind = HttpBind::from_flags(
        hooks.local_http || resolver.flag("S3SEARCH_API_LOCAL_HTTP", false)?,
        resolver.flag("S3SEARCH_API_POD_HTTP", false)?,
    )?;
    let readiness = readiness_with_resolver(&resolver, readiness_store)?;
    let start_maintenance = role_maintenance && !read_only;
    let min_batches = resolver.usize_in(
        "S3SEARCH_CHECKPOINT_MIN_BATCHES",
        1..=127,
        cfg.maintenance.checkpoint_min_batches,
    )?;

    let eviction_hook: TenantChangeHook = {
        let engine = Arc::downgrade(&engine);
        let storage = directory.as_ref().map(|(_, s, _, _)| Arc::downgrade(s));
        Arc::new(move |tenant| {
            if let Some(engine) = engine.upgrade() {
                engine.evict_tenant_cache(tenant);
            }
            if let Some(storage) = storage.as_ref().and_then(std::sync::Weak::upgrade) {
                storage.invalidate_tenant(tenant);
            }
        })
    };
    if let Some(provider) = &key_provider {
        provider.set_eviction_hook(eviction_hook.clone());
    }

    let (maybe_tenant_resolver, roster) = if let Some((source, storage, control, prefix)) =
        directory
    {
        use crate::api::{
            directory::{MountedSigningSecrets, ProductionTenantResolver},
            resolver::CachedTenantResolver,
        };
        let keys = key_provider.expect("directory mode has a key provider");
        let source_roster: Arc<dyn TenantRoster> = hooks
            .tenant_roster
            .clone()
            .unwrap_or_else(|| source.clone());
        let tenant_resolver = match hooks.tenant_resolver.clone() {
            Some(custom) => custom,
            None => {
                let factory = Arc::new(tenant_storage::ContextFactory {
                    keys,
                    storage,
                    api: api.clone(),
                });
                let signing =
                    MountedSigningSecrets::new(required("S3SEARCH_TENANT_SIGNING_ROOT")?.into())?;
                Arc::new(
                    CachedTenantResolver::new(
                        Arc::new(ProductionTenantResolver::new(
                            source.clone(),
                            signing,
                            factory,
                        )),
                        DIRECTORY_RESOLVER_ACTIVE_LOOKUPS,
                        DIRECTORY_RESOLVER_PENDING_LOOKUPS,
                        DIRECTORY_RESOLVER_CACHE_BYTES,
                        DIRECTORY_RESOLVER_CACHE_TTL,
                        DIRECTORY_RESOLVER_LOOKUP_TIMEOUT,
                    )?
                    .with_eviction_hook(eviction_hook),
                ) as Arc<dyn TenantResolver>
            }
        };
        source_roster
            .list_tenants(None, 1)
            .await
            .map_err(|_| Error::Dependency("tenant directory startup read failed".into()))?;
        (
            Some(tenant_resolver.clone()),
            MaintenanceRoster::Directory {
                index_interval: Duration::from_secs(resolver.usize_in(
                    "S3SEARCH_DIRECTORY_INDEX_INTERVAL_SECONDS",
                    1..=60,
                    cfg.maintenance.directory_index_interval_seconds,
                )? as u64),
                retry_index_on_storage_pressure: resolver.flag(
                    "S3SEARCH_DIRECTORY_RETRY_CHECKPOINT_ON_STORAGE_PRESSURE",
                    false,
                )?,
                index_slice_items: resolver.usize_in(
                    "S3SEARCH_DIRECTORY_INDEX_SLICE_ITEMS",
                    1..=8,
                    cfg.maintenance.directory_index_slice_items,
                )?,
                source: source_roster,
                resolver: tenant_resolver,
                control,
                prefix,
            },
        )
    } else {
        let mut tenants = tenants;
        if let Some(custom_roster) = &hooks.tenant_roster {
            let mut after = None;
            for _ in 0..256 {
                let page = custom_roster
                    .list_tenants(after.as_ref(), 32)
                    .await
                    .map_err(|_| Error::Dependency("tenant roster startup read failed".into()))?;
                tenants.extend(page.tenants);
                after = page.next;
                if after.is_none() {
                    break;
                }
            }
        }
        if tenants.is_empty() && hooks.tenant_resolver.is_none() {
            return Err(Error::Unauthorized);
        }
        for t in &tenants {
            metadata.verify_slot_namespace(t).await?;
        }
        if let Some(tenant) = tenants.first() {
            metadata.verify_provider(tenant).await?;
        }
        (
            hooks.tenant_resolver.clone(),
            MaintenanceRoster::Static(tenants),
        )
    };
    let mut metrics_server = match resolver.optional(
        "S3SEARCH_METRICS_LISTEN",
        cfg.server.metrics_listen.as_deref(),
    )? {
        Some(address) => Some(
            MetricsServer::bind_with_options_and_ready(
                address
                    .parse()
                    .map_err(|_| Error::Invalid("invalid metrics listen address".into()))?,
                metrics,
                readiness,
                observability_cfg.prometheus_enabled,
                writer_handoff.is_none(),
            )
            .await?,
        ),
        None if readiness.is_some() => {
            return Err(Error::Invalid(
                "readiness requires S3SEARCH_METRICS_LISTEN".into(),
            ));
        }
        None => None,
    };
    let tenant_resolver = maybe_tenant_resolver
        .unwrap_or_else(|| Arc::new(FileTenantResolver::new(verifier.clone(), api.clone())));
    if let Some(handoff) = &writer_handoff {
        tokio::select! {
            activation = handoff.wait_for_activation() => activation?,
            signal = wait_for_shutdown_signal() => {
                return signal.map(|_| ());
            }
        }
    }
    let mut server = match protocol {
        RuntimeProtocol::S3Vectors => BoundApiServer::S3Vectors(
            ApiServer::bind_signed(
                address,
                http_bind,
                api.metrics(),
                verifier.clone(),
                tenant_resolver,
                http_limits,
                read_only,
            )
            .await?,
        ),
        RuntimeProtocol::NativeHttp => BoundApiServer::Native(
            NativeApiServer::bind_signed(
                address,
                http_bind,
                api.metrics(),
                verifier.clone(),
                tenant_resolver,
                http_limits,
                native_limits,
                read_only,
            )
            .await?,
        ),
    };
    activate_runtime_listener(writer_handoff.as_ref(), metrics_server.as_ref()).await?;
    let route_watcher = writer_routes.map(|file| tokio::spawn(file.watch()));
    let placement_watcher = source_routes
        .zip(hooks.placement_source)
        .map(|(routes, source)| {
            tokio::spawn(async move {
                loop {
                    match routes.step_from(source.as_ref()).await {
                        Ok(Some(_)) => {}
                        Ok(None) => break,
                        Err(err) => {
                            crate::observability::emit_operational_log(
                                "warn",
                                "placement_source_step_error",
                                err.to_string(),
                                serde_json::json!({}),
                            );
                            tokio::time::sleep(Duration::from_millis(250)).await;
                        }
                    }
                }
            })
        });
    let bucket_pools_watcher = bucket_pools_watch.map(|(path, initial, storage)| {
        tokio::spawn(watch_bucket_pools_file(path, initial, storage))
    });
    let cell_placements_watcher = cell_placements_watch.and_then(|(path, initial)| {
        cell_fence
            .clone()
            .map(|fence| tokio::spawn(watch_cell_placements_file(path, initial, fence)))
    });
    let has_dedicated_bearer = bearer_watch.is_some();
    let credential_watcher = credentials_watch.map(|(path, initial)| {
        tokio::spawn(watch_credentials_file(
            path,
            initial,
            verifier.clone(),
            has_dedicated_bearer,
            admission_sync.clone(),
        ))
    });
    let bearer_watcher = bearer_watch.map(|(path, initial)| {
        tokio::spawn(watch_bearer_tokens_file(
            path,
            initial,
            verifier.clone(),
            admission_sync.clone(),
        ))
    });
    let encryption_watcher = encryption_watch.map(|(path, initial, keys)| {
        tokio::spawn(watch_encryption_config_file(path, initial, keys))
    });
    let startup_prewarm_indexes = resolver.usize_in(
        "S3SEARCH_STARTUP_PREWARM_INDEXES",
        0..=256,
        cfg.cache.startup_prewarm_indexes,
    )?;
    let startup_tenants = match &roster {
        MaintenanceRoster::Static(tenants) => Some(tenants.clone()),
        _ => None,
    };
    let startup_prewarm = startup_tenants
        .filter(|_| startup_prewarm_indexes > 0)
        .map(|tenants| {
            let engine = engine.clone();
            let catalog = catalog.clone();
            tokio::spawn(async move {
                let prewarm_roster = MaintenanceRoster::Static(tenants);
                let _ = tokio::time::timeout(
                    Duration::from_secs(15),
                    run_startup_prewarm(
                        &engine,
                        &catalog,
                        &prewarm_roster,
                        startup_prewarm_indexes,
                    ),
                )
                .await;
            })
        });
    let writer_lease = if lease_ttl_ms > 0 {
        let endpoint = required("S3SEARCH_WRITER_LEASE_ENDPOINT")?;
        let lease_indexes = if !assigned.is_empty() {
            assigned.iter().cloned().collect()
        } else {
            discover_lease_indexes(&catalog, &roster).await?
        };
        let supervisor = writer_lease::WriterLeaseSupervisor::new(
            metadata.clone(),
            writer_owner.clone(),
            endpoint,
            Duration::from_millis(lease_ttl_ms as u64),
            lease_indexes,
        )?;
        let supervisor = match cell_fence.clone() {
            Some(fence) => supervisor.with_cell_placement_fence(fence),
            None => supervisor,
        };
        let supervisor = match lease_routes.clone() {
            Some(routes) => supervisor.with_routes(routes),
            None => supervisor,
        };
        let supervisor = Arc::new(supervisor);
        let (lease_stop, lease_stopped) = watch::channel(false);
        let task = tokio::spawn({
            let supervisor = supervisor.clone();
            async move { supervisor.run(lease_stopped).await }
        });
        Some((lease_stop, task))
    } else {
        None
    };
    let (stop, stopped) = watch::channel(false);
    let orphan_scanner = start_maintenance
        .then(|| {
            Ok::<_, Error>(Arc::new(
                InnerOrphanScanner::new(store.clone(), metadata.clone(), &namespace)?
                    .with_max_listed_per_prefix(2_000)
                    .with_max_deletes_per_scan(32)
                    .with_scan_timeout(Duration::from_secs(5)),
            ))
        })
        .transpose()?;
    let mut worker = orphan_scanner.map(|orphan_scanner| {
        let engine = engine.clone();
        tokio::spawn(async move {
            tokio::join!(
                run_indexing(
                    &engine,
                    &catalog,
                    &roster,
                    &writer_owner,
                    min_batches,
                    stopped.clone()
                ),
                run_cleanup(&engine, &catalog, &roster, &orphan_scanner, stopped),
            );
        })
    });
    let bound_addr = server.local_addr();
    if let Some(on_listening) = &hooks.on_listening {
        on_listening(bound_addr);
    }
    println!(
        "{}",
        serde_json::json!({"api_version": 1, "event": "listening", "address": bound_addr.to_string()})
    );
    let mut external_shutdown = hooks.shutdown;
    let mut maintenance_deadline = None;
    let (trigger, planned_drain) = tokio::select! {
        biased;
        drain = async {
            match &writer_handoff {
                Some(handoff) => handoff.quiesce_then_wait_for_drain(async {
                    let _ = stop.send(true);
                    let deadline = tokio::time::Instant::now() + MAINTENANCE_DRAIN_LIMIT;
                    maintenance_deadline = Some(deadline);
                    join_maintenance(&mut worker, deadline).await
                }).await,
                None => std::future::pending().await,
            }
        } => (drain, true),
        _ = async {
            match &mut external_shutdown {
                Some(rx) => {
                    while !*rx.borrow() {
                        if rx.changed().await.is_err() {
                            break;
                        }
                    }
                }
                None => std::future::pending::<()>().await,
            }
        } => (Ok(()), false),
        signal = wait_for_shutdown_signal() => {
            if let Ok(signal_name) = signal {
                println!(
                    "{}",
                    serde_json::json!({"api_version": 1, "event": "shutdown_requested", "signal": signal_name})
                );
            }
            (signal.map(|_| ()), false)
        }
        _ = server.wait_for_listener_loss() => {
            println!(
                "{}",
                serde_json::json!({"api_version": 1, "event": "api_listener_lost"})
            );
            (Err(Error::Dependency("signed API listener stopped".into())), false)
        }
    };
    let _ = stop.send(true);
    if let Some(watcher) = route_watcher {
        watcher.abort();
        let _ = watcher.await;
    }
    if let Some(watcher) = placement_watcher {
        watcher.abort();
        let _ = watcher.await;
    }
    if let Some(watcher) = bucket_pools_watcher {
        watcher.abort();
        let _ = watcher.await;
    }
    if let Some(watcher) = cell_placements_watcher {
        watcher.abort();
        let _ = watcher.await;
    }
    if let Some(watcher) = credential_watcher {
        watcher.abort();
        let _ = watcher.await;
    }
    if let Some(watcher) = bearer_watcher {
        watcher.abort();
        let _ = watcher.await;
    }
    if let Some(watcher) = encryption_watcher {
        watcher.abort();
        let _ = watcher.await;
    }
    if let Some(task) = startup_prewarm {
        task.abort();
        let _ = task.await;
    }
    let maintenance_deadline = maintenance_deadline
        .unwrap_or_else(|| tokio::time::Instant::now() + MAINTENANCE_DRAIN_LIMIT);
    let draining = writer_handoff.as_ref().filter(|_| planned_drain);
    let (shutdown, maintenance_shutdown) = tokio::join!(
        async {
            let started = tokio::time::Instant::now();
            if let Some(handoff) = draining {
                handoff.observe("writer_signed_drain_started", started, None);
                let result = drain_runtime_servers(
                    metrics_server.as_ref(),
                    || server.shutdown_for_handoff(),
                    |pub_deadline| api.drain_group_publishers(pub_deadline),
                )
                .await;
                handoff.observe(
                    "writer_signed_drain_finished",
                    started,
                    Some(result.is_ok()),
                );
                result
            } else {
                drain_runtime_servers(
                    metrics_server.as_ref(),
                    || server.shutdown(),
                    |pub_deadline| api.drain_group_publishers(pub_deadline),
                )
                .await
            }
        },
        join_maintenance(&mut worker, maintenance_deadline),
    );
    let metrics_shutdown = match metrics_server.take_if(|_| !planned_drain) {
        Some(server) => server.shutdown().await,
        None => Ok(()),
    };
    shutdown_runtime_resources(
        usage_meter,
        observability,
        writer_lease,
        shutdown,
        trigger,
        metrics_shutdown,
        maintenance_shutdown,
    )
    .await?;
    println!(
        "{}",
        serde_json::json!({"api_version": 1, "event": "shutdown_complete"})
    );
    if let Some(handoff) = writer_handoff.filter(|_| planned_drain) {
        let started = tokio::time::Instant::now();
        handoff.mark_retired().await?;
        handoff.observe("writer_retired", started, Some(true));
        // Keep loopback health alive while the operator records the proof.
        // No signed listener or maintenance task remains.
        wait_for_shutdown_signal().await?;
        if let Some(server) = metrics_server {
            server.shutdown().await?;
        }
    }
    Ok(())
}

async fn shutdown_runtime_resources(
    usage_meter: Option<Arc<crate::metering::UsageMeter>>,
    observability: Arc<crate::observability::ObservabilityPipeline>,
    writer_lease: Option<(watch::Sender<bool>, tokio::task::JoinHandle<()>)>,
    shutdown: Result<()>,
    trigger: Result<()>,
    metrics_shutdown: Result<()>,
    maintenance_shutdown: Result<()>,
) -> Result<()> {
    if let Some(meter) = usage_meter
        && let Err(error) = meter.shutdown().await
    {
        crate::observability::emit_operational_log(
            "warn",
            "usage_meter_shutdown_error",
            error.to_string(),
            serde_json::json!({}),
        );
    }
    observability.shutdown().await;
    if let Some((lease_stop, lease_task)) = writer_lease {
        let _ = lease_stop.send(true);
        let _ = tokio::time::timeout(Duration::from_secs(5), lease_task).await;
    }
    shutdown?;
    trigger?;
    metrics_shutdown?;
    maintenance_shutdown?;
    Ok(())
}

pub(super) async fn activate_runtime_listener(
    handoff: Option<&WriterHandoff>,
    metrics_server: Option<&MetricsServer>,
) -> Result<()> {
    if let Some(handoff) = handoff {
        handoff.mark_active().await?;
    }
    if let Some(server) = metrics_server {
        server.set_ready(true);
    }
    Ok(())
}

pub(super) async fn drain_runtime_servers<FH, FP, FutH, FutP>(
    metrics_server: Option<&MetricsServer>,
    shutdown_http: FH,
    drain_publishers: FP,
) -> Result<()>
where
    FH: FnOnce() -> FutH,
    FutH: std::future::Future<Output = Result<()>>,
    FP: FnOnce(tokio::time::Instant) -> FutP,
    FutP: std::future::Future<Output = Result<()>>,
{
    if let Some(server) = metrics_server {
        server.set_ready(false);
        server.start_draining();
    }
    let http_res = shutdown_http().await;
    let publisher_deadline = tokio::time::Instant::now() + MAINTENANCE_DRAIN_LIMIT;
    let publisher_res = drain_publishers(publisher_deadline).await;
    http_res.and(publisher_res)
}

async fn wait_for_shutdown_signal() -> Result<&'static str> {
    #[cfg(unix)]
    {
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .map_err(|_| Error::Dependency("API signal listener failed".into()))?;
        tokio::select! {
            biased;
            _ = sigterm.recv() => Ok("SIGTERM"),
            signal = tokio::signal::ctrl_c() => {
                signal
                    .map(|()| "SIGINT")
                    .map_err(|_| Error::Dependency("API signal listener failed".into()))
            }
        }
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c()
            .await
            .map(|()| "SIGINT")
            .map_err(|_| Error::Dependency("API signal listener failed".into()))
    }
}

async fn join_maintenance(
    worker: &mut Option<tokio::task::JoinHandle<()>>,
    deadline: tokio::time::Instant,
) -> Result<()> {
    let Some(task) = worker.as_mut() else {
        return Ok(());
    };
    let result = match tokio::time::timeout_at(deadline, &mut *task).await {
        Ok(result) => {
            result.map_err(|_| Error::Dependency("object maintenance task failed".into()))
        }
        Err(_) => {
            task.abort();
            let _ = task.await;
            Err(Error::Dependency(
                "object maintenance shutdown deadline exceeded".into(),
            ))
        }
    };
    *worker = None;
    result
}

async fn discover_lease_indexes(
    catalog: &Arc<ObjectCatalog>,
    roster: &MaintenanceRoster,
) -> Result<Vec<crate::model::IndexId>> {
    discover_indexes_up_to(catalog, roster, None).await
}

async fn run_startup_prewarm(
    engine: &Arc<Engine>,
    catalog: &Arc<ObjectCatalog>,
    roster: &MaintenanceRoster,
    limit: usize,
) {
    use futures::stream::{self, StreamExt};

    let Ok(indexes) = discover_indexes_up_to(catalog, roster, Some(limit)).await else {
        return;
    };
    stream::iter(indexes)
        .for_each_concurrent(Some(2), |id| async move {
            let _ = engine.prewarm_index_from_storage(&id).await;
        })
        .await;
}

async fn discover_indexes_up_to(
    catalog: &Arc<ObjectCatalog>,
    roster: &MaintenanceRoster,
    limit: Option<usize>,
) -> Result<Vec<crate::model::IndexId>> {
    use crate::catalog::{Catalog, ListRequest};

    let mut indexes = Vec::new();
    let mut after_tenant = None;
    'outer: loop {
        let tenants = roster.page(&mut after_tenant).await?;
        for tenant in tenants {
            let mut bucket_token: Option<String> = None;
            loop {
                let buckets = catalog
                    .list_buckets(
                        &tenant,
                        ListRequest {
                            prefix: "",
                            max_results: 100,
                            next_token: bucket_token.as_deref(),
                        },
                    )
                    .await
                    .map_err(|_| {
                        Error::Dependency("writer lease catalog discovery failed".into())
                    })?;
                for bucket in &buckets.items {
                    let mut index_token: Option<String> = None;
                    loop {
                        let page = catalog
                            .list_indexes(
                                &tenant,
                                &bucket.name,
                                ListRequest {
                                    prefix: "",
                                    max_results: 100,
                                    next_token: index_token.as_deref(),
                                },
                            )
                            .await
                            .map_err(|_| {
                                Error::Dependency("writer lease catalog discovery failed".into())
                            })?;
                        for record in page.items {
                            for shard_id in record.effective_shards() {
                                indexes.push(shard_id.clone());
                                if limit.is_some_and(|cap| indexes.len() >= cap) {
                                    break 'outer;
                                }
                            }
                        }
                        if page.next_token.is_none() {
                            break;
                        }
                        index_token = page.next_token;
                    }
                }
                if buckets.next_token.is_none() {
                    break;
                }
                bucket_token = buckets.next_token;
            }
        }
        if after_tenant.is_none() {
            break;
        }
    }
    Ok(indexes)
}

pub(super) const MAINTENANCE_INTERVAL: Duration = Duration::from_secs(5);
const MAINTENANCE_PAGE: usize = 100;

pub(super) const DIRECTORY_MAINTENANCE_CONCURRENCY: usize = 2;
const DIRECTORY_CATALOG_RECONCILE_TIMEOUT: Duration = Duration::from_secs(5);
const DIRECTORY_CATALOG_RECONCILE_ITEMS: usize = 8;

async fn maintain_tenant(
    engine: &Engine,
    catalog: &ObjectCatalog,
    tenant: &str,
    scheduler: &mut MaintenanceScheduler,
    work: ActiveWork<'_>,
    stopped: &watch::Receiver<bool>,
    directory_items: Option<usize>,
) {
    let directory = directory_items.is_some();
    let Ok(principal) = Principal::local(tenant.to_owned()) else {
        return;
    };
    if let Some(items) = directory_items {
        scheduler.limit_directory_slice(items);
    }
    let reconcile = async {
        let limit = if directory {
            DIRECTORY_CATALOG_RECONCILE_ITEMS
        } else {
            MAINTENANCE_PAGE
        };
        const INITIALIZATION_RESUME_GRACE: Duration = Duration::from_secs(30);
        match work {
            ActiveWork::Index { .. } => {
                catalog
                    .resume_initializations_with_grace(tenant, limit, INITIALIZATION_RESUME_GRACE)
                    .await
            }
            ActiveWork::Delete => catalog.resume_retirements(tenant, limit).await,
        }
    };
    let _reconciliation = crate::read_trace::phase("catalog_reconciliation");
    let reconciled = if directory {
        match tokio::time::timeout(DIRECTORY_CATALOG_RECONCILE_TIMEOUT, reconcile).await {
            Ok(result) => result,
            Err(_) => {
                crate::observability::emit_operational_log(
                    "warn",
                    "object_catalog_reconciliation_timeout",
                    "object catalog reconciliation deadline exceeded",
                    serde_json::json!({}),
                );
                Ok(0)
            }
        }
    } else {
        reconcile.await
    };
    drop(_reconciliation);
    if let Err(error) = reconciled {
        crate::observability::emit_operational_log(
            "warn",
            "object_catalog_reconciliation_error",
            error.to_string(),
            serde_json::json!({}),
        );
    }
    if *stopped.borrow() {
        return;
    }
    if matches!(work, ActiveWork::Delete)
        && let Err(error) = crate::read_trace::time(
            "retired_indexes",
            scheduler.maintain_retired(engine, catalog, &principal, stopped),
        )
        .await
    {
        crate::observability::emit_operational_log(
            "warn",
            "object_maintenance_retirement_scan_error",
            error.to_string(),
            serde_json::json!({}),
        );
    }
    if *stopped.borrow() {
        return;
    }
    if let Err(error) = crate::read_trace::time(
        "active_indexes",
        scheduler.maintain_active(engine, catalog, &principal, work, stopped),
    )
    .await
    {
        crate::observability::emit_operational_log(
            "warn",
            "object_active_maintenance_scan_error",
            error.to_string(),
            serde_json::json!({}),
        );
    }
}

pub(super) async fn directory_work_window<T, F>(page: Vec<T>, work: impl FnMut(T) -> F)
where
    F: std::future::Future<Output = ()>,
{
    use futures::{StreamExt, stream};
    let pending = stream::iter(page)
        .map(work)
        .buffer_unordered(DIRECTORY_MAINTENANCE_CONCURRENCY);
    futures::pin_mut!(pending);
    while pending.next().await.is_some() {}
}

#[allow(clippy::too_many_arguments)]
async fn maintain_page(
    engine: &Engine,
    catalog: &ObjectCatalog,
    roster: &MaintenanceRoster,
    local: &mut std::collections::BTreeMap<String, MaintenanceScheduler>,
    after: &mut Option<crate::api::directory::TenantDirectoryCursor>,
    work: ActiveWork<'_>,
    orphan_scanner: Option<&Arc<InnerOrphanScanner>>,
    stopped: &watch::Receiver<bool>,
) -> bool {
    let page = match crate::read_trace::time("tenant_roster", roster.page(after)).await {
        Ok(page) => page,
        Err(error) => {
            crate::observability::emit_operational_log(
                "warn",
                "maintenance_tenant_scan_error",
                error.to_string(),
                serde_json::json!({}),
            );
            return false;
        }
    };
    let MaintenanceRoster::Directory {
        index_slice_items,
        retry_index_on_storage_pressure,
        ..
    } = roster
    else {
        for tenant in page {
            if *stopped.borrow() {
                return false;
            }
            let mut scheduler = local.remove(&tenant).unwrap_or_default();
            scheduler.orphan_scanner = orphan_scanner.cloned();
            maintain_tenant(
                engine,
                catalog,
                &tenant,
                &mut scheduler,
                work,
                stopped,
                None,
            )
            .await;
            local.insert(tenant, scheduler);
        }
        return true;
    };
    let (lane, items) = match work {
        ActiveWork::Index { .. } => ("index", *index_slice_items),
        ActiveWork::Delete => ("cleanup", 1),
    };
    directory_work_window(page, |tenant| async move {
        if *stopped.borrow() {
            return;
        }
        let (mut scheduler, before) =
            match crate::read_trace::time("scheduler_load", roster.take_scheduler(lane, &tenant))
                .await
            {
                Ok(Some(state)) => state,
                Ok(None) => return,
                Err(error) => {
                    crate::observability::emit_operational_log(
                        "warn",
                        "maintenance_cursor_load_error",
                        error.to_string(),
                        serde_json::json!({}),
                    );
                    return;
                }
            };
        if *stopped.borrow() {
            return;
        }
        scheduler.retry_index_on_storage_pressure = *retry_index_on_storage_pressure;
        scheduler.orphan_scanner = orphan_scanner.cloned();
        maintain_tenant(
            engine,
            catalog,
            &tenant,
            &mut scheduler,
            work,
            stopped,
            Some(items),
        )
        .await;
        if let Err(error) = crate::read_trace::time(
            "scheduler_save",
            roster.save(lane, &tenant, &scheduler, before.as_deref()),
        )
        .await
        {
            crate::observability::emit_operational_log(
                "warn",
                "maintenance_cursor_save_error",
                error.to_string(),
                serde_json::json!({}),
            );
        }
    })
    .await;
    true
}

const DIRTY_COMPACTION_BATCH: usize = 16;
const DIRTY_COMPACTION_DEBOUNCE: Duration = Duration::from_millis(200);
const DIRTY_COMPACTION_BACKLOG_COALESCE: Duration = Duration::from_millis(250);
const DIRTY_COMPACTION_MAX_RETRIES: u8 = 6;

fn dirty_compaction_retry_delay(retries: u8) -> Duration {
    let secs = 2u64.saturating_mul(1u64 << retries.min(4));
    Duration::from_secs(secs.min(30))
}

async fn drain_dirty_compaction_shards(
    engine: &Engine,
    tenants: &MaintenanceRoster,
    writer_owner: &str,
    cadence: CheckpointCadence,
    flush_interval: Duration,
    stopped: &watch::Receiver<bool>,
) -> (usize, bool) {
    use futures::{StreamExt, stream};
    let batch = engine.take_ready_dirty_compaction_shards(
        DIRTY_COMPACTION_BATCH,
        cadence.min_batches,
        flush_interval,
        |tenant| match tenants {
            MaintenanceRoster::Static(allowed) => allowed.contains(tenant),
            MaintenanceRoster::Directory { .. } => true,
        },
    );
    if batch.is_empty() {
        return (0, false);
    }

    // Check current tenant eligibility once per distinct tenant before running dirty
    // maintenance so removed/ineligible Directory tenants never run on stale queue hints.
    let mut eligibility: std::collections::BTreeMap<String, Result<bool>> =
        std::collections::BTreeMap::new();
    let mut eligible_batch = Vec::with_capacity(batch.len());
    for item in batch {
        if matches!(tenants, MaintenanceRoster::Directory { .. }) {
            let status = if let Some(cached) = eligibility.get(&item.id.tenant) {
                cached.as_ref().copied().map_err(|_| ())
            } else {
                let res = tenants.is_tenant_eligible(&item.id.tenant).await;
                let ok_err = res.as_ref().copied().map_err(|_| ());
                eligibility.insert(item.id.tenant.clone(), res);
                ok_err
            };
            match status {
                Ok(true) => eligible_batch.push(item),
                Ok(false) => continue, // Tenant removed/ineligible (terminal).
                Err(()) => {
                    if item.retries < DIRTY_COMPACTION_MAX_RETRIES && !*stopped.borrow() {
                        engine.requeue_dirty_compaction_shard(
                            &item.id,
                            item.force_flush,
                            dirty_compaction_retry_delay(item.retries),
                            item.retries.saturating_add(1),
                        );
                    }
                    continue;
                }
            }
        } else {
            eligible_batch.push(item);
        }
    }
    if eligible_batch.is_empty() {
        return (0, false);
    }

    let item_timeout =
        (engine.indexing_item_timeout() + Duration::from_secs(10)).max(Duration::from_secs(30));
    let mut processed = 0usize;
    let mut any_behind = false;
    enum Outcome {
        Done,
        Behind,
        RetryTransient,
        Stopped,
    }
    let dirty_concurrency = engine
        .resource_policy()
        .compaction
        .dirty_compaction_concurrency;
    let mut work = stream::iter(eligible_batch)
        .map(|item| async move {
            if *stopped.borrow() {
                return (item, Outcome::Stopped);
            }
            let Ok(principal) = Principal::local(item.id.tenant.clone()) else {
                return (item, Outcome::Done);
            };
            let shard_cadence = CheckpointCadence {
                min_batches: cadence.min_batches,
                flush: cadence.flush || item.force_flush,
            };
            let res = tokio::time::timeout(
                item_timeout,
                engine.open_worker_cycle_observed(
                    &principal,
                    &item.id,
                    writer_owner,
                    Some(shard_cadence),
                ),
            )
            .await;
            match res {
                Ok(Ok((_, true))) => (item, Outcome::Behind),
                Ok(Ok((_, false))) => (item, Outcome::Done),
                Ok(Err(
                    Error::NotFound | Error::Fenced | Error::Unauthorized | Error::PolicyDenied,
                )) => (item, Outcome::Done),
                Ok(Err(
                    ref error @ (Error::Capacity(_)
                    | Error::Dependency(_)
                    | Error::ObjectStorage { .. }
                    | Error::LeaseExpired
                    | Error::UnknownOutcome),
                )) => {
                    if let Error::Capacity(msg) = error
                        && (msg == s3v_commit::PENDING_RETIREMENT_CAPACITY
                            || msg == "retained lifecycle jobs"
                            || msg == "retained manifest generations")
                    {
                        let _ = engine
                            .drain_ready_pending_batch(
                                &principal,
                                &item.id,
                                Some(stopped),
                                item_timeout,
                            )
                            .await;
                    }
                    crate::observability::emit_operational_log(
                        "warn",
                        "dirty_compaction_transient_error",
                        error.to_string(),
                        serde_json::json!({"retries": item.retries}),
                    );
                    (item, Outcome::RetryTransient)
                }
                Ok(Err(error)) => {
                    crate::observability::emit_operational_log(
                        "warn",
                        "dirty_compaction_error",
                        error.to_string(),
                        serde_json::json!({}),
                    );
                    (item, Outcome::Done)
                }
                Err(_) => {
                    crate::observability::emit_operational_log(
                        "warn",
                        "dirty_compaction_timeout",
                        "dirty shard compaction deadline exceeded",
                        serde_json::json!({"retries": item.retries}),
                    );
                    (item, Outcome::RetryTransient)
                }
            }
        })
        .buffer_unordered(dirty_concurrency);
    while let Some((item, outcome)) = work.next().await {
        match outcome {
            Outcome::Done => processed += 1,
            Outcome::Behind => {
                processed += 1;
                if !*stopped.borrow() {
                    // Re-enqueue non-urgently so a single concurrent write during a build
                    // re-evaluates `CompactionPolicy` debt instead of forcing an immediate
                    // second checkpoint (`Behind -> urgent -> force_flush` feedback loop).
                    let ready_now = engine.record_dirty_compaction_shard(&item.id, false);
                    any_behind |= ready_now;
                }
            }
            Outcome::RetryTransient => {
                processed += 1;
                if item.retries < DIRTY_COMPACTION_MAX_RETRIES && !*stopped.borrow() {
                    engine.requeue_dirty_compaction_shard(
                        &item.id,
                        item.force_flush,
                        dirty_compaction_retry_delay(item.retries),
                        item.retries.saturating_add(1),
                    );
                }
            }
            Outcome::Stopped => {
                engine.requeue_dirty_compaction_shard(
                    &item.id,
                    item.force_flush,
                    Duration::ZERO,
                    item.retries,
                );
            }
        }
    }
    (processed, any_behind)
}

/// Derives the periodic dirty-shard flush age from the engine's centralized
/// `CompactionPolicy` (`small_wal_age_limit`) so dirty-shard draining waits
/// for the policy age threshold instead of a shorter hardcoded timer.
fn effective_dirty_flush_interval(engine: &Engine) -> Duration {
    engine.resource_policy().compaction.small_wal_age_limit
}

async fn run_indexing(
    engine: &Engine,
    catalog: &ObjectCatalog,
    tenants: &MaintenanceRoster,
    writer_owner: &str,
    min_batches: usize,
    mut stopped: watch::Receiver<bool>,
) {
    engine.set_dirty_compaction_min_batches(min_batches);
    let mut schedulers = std::collections::BTreeMap::new();
    let mut after = None;
    let interval = match tenants {
        MaintenanceRoster::Directory { index_interval, .. } => *index_interval,
        MaintenanceRoster::Static(_) => MAINTENANCE_INTERVAL,
    };
    let flush_interval = effective_dirty_flush_interval(engine);
    let mut next_flush = tokio::time::Instant::now() + flush_interval;
    let mut flushing = false;
    let mut next_catalog_sweep = tokio::time::Instant::now();
    while !*stopped.borrow() {
        // The dirty-shard fast path never inherits the catalog sweep's `flush` flag;
        // it always evaluates `CompactionPolicy::should_checkpoint` (and `observe_wal_debt_age`).
        let dirty_cadence = CheckpointCadence {
            min_batches,
            flush: false,
        };
        let (processed, any_behind) = drain_dirty_compaction_shards(
            engine,
            tenants,
            writer_owner,
            dirty_cadence,
            flush_interval,
            &stopped,
        )
        .await;
        if *stopped.borrow() {
            return;
        }
        if tokio::time::Instant::now() >= next_catalog_sweep {
            // Apply a slow full-catalog wrap flush at `flush_interval` (180s policy
            // small_wal_age_limit) so >2,048 low-debt shards cannot starve forever if
            // the WAL debt LRU evicts their first-seen timestamps.
            if after.is_none() && tokio::time::Instant::now() >= next_flush {
                flushing = true;
            }
            let sweep_cadence = CheckpointCadence {
                min_batches,
                flush: flushing,
            };
            let scanned = crate::read_trace::maintenance(
                "indexing",
                maintain_page(
                    engine,
                    catalog,
                    tenants,
                    &mut schedulers,
                    &mut after,
                    ActiveWork::Index {
                        writer_owner,
                        cadence: sweep_cadence,
                    },
                    None,
                    &stopped,
                ),
            )
            .await;
            if scanned && after.is_none() && flushing {
                next_flush = tokio::time::Instant::now() + flush_interval;
                flushing = false;
            }
            next_catalog_sweep = tokio::time::Instant::now() + interval;
        }
        if any_behind || processed == DIRTY_COMPACTION_BATCH {
            tokio::select! {
                _ = stopped.changed() => return,
                _ = tokio::time::sleep(DIRTY_COMPACTION_BACKLOG_COALESCE) => {}
            }
            continue;
        }
        tokio::select! {
            _ = stopped.changed() => return,
            _ = engine.dirty_compaction_notified() => {
                tokio::select! {
                    _ = stopped.changed() => return,
                    _ = tokio::time::sleep(DIRTY_COMPACTION_DEBOUNCE) => {}
                }
            }
            _ = tokio::time::sleep_until(next_catalog_sweep) => {}
        }
    }
}

pub(super) async fn run_cleanup(
    engine: &Engine,
    catalog: &ObjectCatalog,
    tenants: &MaintenanceRoster,
    orphan_scanner: &Arc<InnerOrphanScanner>,
    mut stopped: watch::Receiver<bool>,
) {
    let mut schedulers = std::collections::BTreeMap::new();
    let mut after = None;
    while !*stopped.borrow() {
        crate::read_trace::maintenance(
            "cleanup",
            maintain_page(
                engine,
                catalog,
                tenants,
                &mut schedulers,
                &mut after,
                ActiveWork::Delete,
                Some(orphan_scanner),
                &stopped,
            ),
        )
        .await;
        tokio::select! {
            _ = stopped.changed() => return,
            _ = tokio::time::sleep(MAINTENANCE_INTERVAL) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metering::{MeteringSink, UsageEvent, UsageMeter};
    use crate::observability::{ObservabilityEvent, ObservabilityPipeline, ObservabilitySink};
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct CountingMeterSink(Arc<AtomicUsize>);

    #[async_trait]
    impl MeteringSink for CountingMeterSink {
        async fn emit_batch(&self, events: &[UsageEvent]) -> Result<()> {
            self.0.fetch_add(events.len(), Ordering::SeqCst);
            Ok(())
        }
    }

    struct CountingObsSink(Arc<AtomicUsize>);

    #[async_trait]
    impl ObservabilitySink for CountingObsSink {
        async fn emit_batch(&self, events: &[ObservabilityEvent]) -> Result<()> {
            self.0.fetch_add(events.len(), Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn shutdown_runtime_resources_tears_down_telemetry_and_lease_before_propagating_errors() {
        for (name, shutdown, trigger, metrics_shutdown, maintenance_shutdown, expected_msg) in [
            (
                "shutdown_err",
                Err(Error::Dependency("shutdown failed".into())),
                Ok(()),
                Ok(()),
                Ok(()),
                "shutdown failed",
            ),
            (
                "trigger_err",
                Ok(()),
                Err(Error::Dependency("trigger failed".into())),
                Ok(()),
                Ok(()),
                "trigger failed",
            ),
            (
                "metrics_err",
                Ok(()),
                Ok(()),
                Err(Error::Dependency("metrics failed".into())),
                Ok(()),
                "metrics failed",
            ),
            (
                "maintenance_err",
                Ok(()),
                Ok(()),
                Ok(()),
                Err(Error::Dependency("maintenance failed".into())),
                "maintenance failed",
            ),
        ] {
            let metrics = Arc::new(Metrics::default());
            let meter_batches = Arc::new(AtomicUsize::new(0));
            let meter = Arc::new(
                UsageMeter::new(
                    Arc::new(CountingMeterSink(Arc::clone(&meter_batches))),
                    Arc::clone(&metrics),
                    16,
                    16,
                    Duration::from_secs(60),
                )
                .unwrap(),
            );
            meter.record(UsageEvent {
                event_id: format!("evt-{name}"),
                timestamp_ms: 1,
                tenant_id: "tenant-a".into(),
                index_id: None,
                api_surface: "s3vectors",
                operation: "QueryVectors",
                status_code: 200,
                written_bytes: 0,
                written_vectors: 0,
                queried_bytes: 1,
                scanned_vectors: 1,
                lexical_docs_scored: 0,
                consistency: "eventual",
                storage_logical_bytes: None,
                physical_gets: None,
                storage_bytes_read: None,
                cache_hits: None,
                reranked_rows: None,
            });

            let obs_batches = Arc::new(AtomicUsize::new(0));
            let observability = Arc::new(
                ObservabilityPipeline::new(
                    Arc::new(CountingObsSink(Arc::clone(&obs_batches))),
                    metrics,
                    16,
                    16,
                    Duration::from_secs(60),
                )
                .unwrap(),
            );
            observability.record(ObservabilityEvent::info(
                "s3search",
                "shutdown_test",
                "flush check",
            ));

            let (lease_stop, mut lease_rx) = watch::channel(false);
            let lease_exited = Arc::new(AtomicBool::new(false));
            let lease_exited_flag = Arc::clone(&lease_exited);
            let lease_task = tokio::spawn(async move {
                while !*lease_rx.borrow() {
                    if lease_rx.changed().await.is_err() {
                        break;
                    }
                }
                lease_exited_flag.store(true, Ordering::SeqCst);
            });

            let err = shutdown_runtime_resources(
                Some(meter),
                observability,
                Some((lease_stop, lease_task)),
                shutdown,
                trigger,
                metrics_shutdown,
                maintenance_shutdown,
            )
            .await
            .expect_err(name);

            assert!(
                matches!(err, Error::Dependency(ref msg) if msg == expected_msg),
                "{name}: unexpected error {err:?}"
            );
            assert_eq!(meter_batches.load(Ordering::SeqCst), 1, "{name}");
            assert_eq!(obs_batches.load(Ordering::SeqCst), 1, "{name}");
            assert!(lease_exited.load(Ordering::SeqCst), "{name}");
        }
    }

    #[test]
    fn configure_process_memory_policy_parses_disable_thp_env_and_is_idempotent() {
        for (raw, expected) in [
            (None, true),
            (Some(""), true),
            (Some("   "), true),
            (Some("1"), true),
            (Some("true"), true),
            (Some("YES"), true),
            (Some("on"), true),
            (Some("0"), false),
            (Some("false"), false),
            (Some("FALSE"), false),
            (Some("no"), false),
            (Some("No"), false),
            (Some("off"), false),
            (Some(" OFF "), false),
        ] {
            assert_eq!(
                should_disable_thp_from_env(raw),
                expected,
                "unexpected S3SEARCH_DISABLE_THP parse for {raw:?}"
            );
        }

        // Calling policy configuration repeatedly must succeed idempotently.
        configure_process_memory_policy();
        configure_process_memory_policy();
    }

    #[test]
    fn runtime_usage_lists_all_recovery_subcommands_for_non_query_roles() {
        let required = [
            "recovery-plan",
            "recovery-capture",
            "recovery-verify",
            "recovery-release",
            "recovery-release-point",
        ];
        for (label, role, protocol) in [
            ("api-s3v", RuntimeRole::Api, RuntimeProtocol::S3Vectors),
            ("api-native", RuntimeRole::Api, RuntimeProtocol::NativeHttp),
            ("ingest", RuntimeRole::Ingest, RuntimeProtocol::S3Vectors),
        ] {
            let usage = runtime_usage(role, protocol);
            for cmd in required {
                assert!(
                    usage.contains(cmd),
                    "expected {cmd} in usage for {label}: {usage}"
                );
            }
        }
        let query_usage = runtime_usage(RuntimeRole::Query, RuntimeProtocol::S3Vectors);
        for cmd in required {
            assert!(
                !query_usage.contains(cmd),
                "query role must not advertise {cmd}: {query_usage}"
            );
        }
    }

    #[tokio::test]
    async fn dirty_compaction_drain_compacts_active_shard_without_scanning_idle_shards() {
        use crate::metadata::Metadata;
        use crate::metadata::object::ObjectMetadata;
        use crate::model::{FORMAT_VERSION, IndexId, IndexSchema, Metric};
        use crate::storage::ObjectStoreBlob;
        use object_store::ObjectStore;

        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "dirty-test", None).unwrap());
        let engine = Engine::new(metadata.clone(), blobs);
        engine.set_dirty_compaction_min_batches(2);
        let principal = Principal::local("tenant-dirty".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };

        let idle_ids: Vec<IndexId> = (0..8)
            .map(|i| IndexId {
                tenant: "tenant-dirty".into(),
                index: format!("idle-{i}"),
            })
            .collect();
        let active_id = IndexId {
            tenant: "tenant-dirty".into(),
            index: "active-0".into(),
        };
        for id in idle_ids.iter().chain(std::iter::once(&active_id)) {
            engine.create_index(&principal, id, &schema).await.unwrap();
        }
        let writer = engine
            .claim_writer(&principal, &active_id, "w-dirty")
            .await
            .unwrap();
        for seq in 0..2u32 {
            let muts = vec![crate::model::Mutation::Upsert {
                document: crate::model::Document {
                    key: format!("doc-{seq}"),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }];
            engine
                .apply(
                    &principal,
                    &active_id,
                    &writer,
                    &format!("dirty-req-{seq}"),
                    muts,
                )
                .await
                .unwrap();
        }

        let roster = MaintenanceRoster::Static(["tenant-dirty".into()].into_iter().collect());
        let (_stop, stopped) = watch::channel(false);
        let (processed, _behind) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-dirty",
            CheckpointCadence {
                min_batches: 2,
                flush: false,
            },
            Duration::from_secs(30),
            &stopped,
        )
        .await;
        assert_eq!(processed, 1, "only active shard should be compacted");

        let active_snap = metadata.snapshot(&active_id).await.unwrap();
        assert_eq!(
            active_snap.wal_floor, active_snap.cursor,
            "active shard WAL should be compacted"
        );
        assert!(
            active_snap.manifest.is_some(),
            "active shard should have a published checkpoint"
        );
        for idle in &idle_ids {
            let snap = metadata.snapshot(idle).await.unwrap();
            assert_eq!(snap.cursor, 0);
            assert!(snap.manifest.is_none());
        }
    }

    #[tokio::test]
    async fn dirty_compaction_drain_age_forces_flush_for_existing_checkpoint() {
        use crate::metadata::Metadata;
        use crate::metadata::object::ObjectMetadata;
        use crate::model::{FORMAT_VERSION, IndexId, IndexSchema, Metric};
        use crate::storage::ObjectStoreBlob;
        use object_store::ObjectStore;

        tokio::time::pause();
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
        let metadata =
            Arc::new(ObjectMetadata::new(store.clone(), "age-flush-test", None).unwrap());
        let engine = Engine::new(metadata.clone(), blobs);
        engine.set_dirty_compaction_min_batches(4);
        let principal = Principal::local("tenant-age".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let id = IndexId {
            tenant: "tenant-age".into(),
            index: "age-0".into(),
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&principal, &id, "w-age").await.unwrap();
        let put_one = |seq: u32| {
            let id = id.clone();
            let writer = writer.clone();
            let engine = &engine;
            let principal = &principal;
            async move {
                engine
                    .apply(
                        principal,
                        &id,
                        &writer,
                        &format!("age-req-{seq}"),
                        vec![crate::model::Mutation::Upsert {
                            document: crate::model::Document {
                                key: format!("doc-{seq}"),
                                vector: vec![1.0, 0.0, 0.0, 0.0],
                                metadata: Default::default(),
                                text: None,
                            },
                        }],
                    )
                    .await
                    .unwrap();
            }
        };

        // Seed an initial checkpoint.
        for seq in 0..4u32 {
            put_one(seq).await;
        }
        let roster = MaintenanceRoster::Static(["tenant-age".into()].into_iter().collect());
        let (_stop, stopped) = watch::channel(false);
        let (p1, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-age",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            Duration::from_secs(30),
            &stopped,
        )
        .await;
        assert_eq!(p1, 1);
        let snap1 = metadata.snapshot(&id).await.unwrap();
        assert_eq!(snap1.wal_floor, snap1.cursor);
        let first_manifest = snap1.manifest.clone().expect("initial checkpoint");

        // Write 1 below-threshold batch; not ready before flush_age.
        put_one(100).await;
        let (p2, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-age",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            Duration::from_secs(30),
            &stopped,
        )
        .await;
        assert_eq!(p2, 0);

        // After flush_age expires, drain must force-flush and publish a newer checkpoint.
        tokio::time::advance(Duration::from_secs(31)).await;
        let (p3, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-age",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            Duration::from_secs(30),
            &stopped,
        )
        .await;
        assert_eq!(p3, 1);
        let snap2 = metadata.snapshot(&id).await.unwrap();
        assert_eq!(snap2.wal_floor, snap2.cursor);
        assert_ne!(
            snap2.manifest.as_ref().map(|m| &m.object.key),
            Some(&first_manifest.object.key),
            "age-dequeued shard must publish a forced checkpoint"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn dirty_compaction_drain_respects_policy_small_wal_age_limit_before_flushing() {
        use crate::metadata::object::ObjectMetadata;
        use crate::model::{FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation};
        use crate::storage::ObjectStoreBlob;
        use object_store::ObjectStore;

        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let namespace = "dirty-policy-flush".to_string();
        let metadata = Arc::new(
            ObjectMetadata::new(store.clone(), &namespace, None)
                .unwrap()
                .with_checkpoint_retention_store(Arc::new(ObjectStoreBlob::new(store.clone()))),
        );
        let engine = Engine::new(metadata.clone(), Arc::new(ObjectStoreBlob::new(store)))
            .with_vector_only_checkpoints(true);
        let flush_interval = effective_dirty_flush_interval(&engine);
        assert_eq!(flush_interval, Duration::from_secs(180));
        engine.set_dirty_compaction_min_batches(4);

        let id = IndexId {
            tenant: "tenant-policy-age".into(),
            index: "idx-0".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&principal, &id, "w-p").await.unwrap();

        let put_one = |seq: u32| {
            let engine = &engine;
            let principal = &principal;
            let id = &id;
            let writer = &writer;
            async move {
                engine
                    .apply(
                        principal,
                        id,
                        writer,
                        &format!("w-p-{seq}"),
                        vec![Mutation::Upsert {
                            document: crate::model::Document {
                                key: format!("k-{seq}"),
                                vector: vec![seq as f32, 1.0],
                                metadata: Default::default(),
                                text: None,
                            },
                        }],
                    )
                    .await
                    .unwrap();
            }
        };

        for seq in 0..4u32 {
            put_one(seq).await;
        }
        let roster = MaintenanceRoster::Static(["tenant-policy-age".into()].into_iter().collect());
        let (_stop, stopped) = watch::channel(false);
        let (p1, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-p",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            flush_interval,
            &stopped,
        )
        .await;
        assert_eq!(p1, 1);

        // A single trickle write must NOT flush at t=31s (old hardcoded flush_interval).
        put_one(100).await;
        tokio::time::advance(Duration::from_secs(31)).await;
        let (p_early, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-p",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            flush_interval,
            &stopped,
        )
        .await;
        assert_eq!(
            p_early, 0,
            "trickle batch must wait for policy small_wal_age_limit (180s), not 30s"
        );

        // Once small_wal_age_limit elapses, drain flushes cleanly.
        tokio::time::advance(Duration::from_secs(150)).await;
        let (p_due, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-p",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            flush_interval,
            &stopped,
        )
        .await;
        assert_eq!(p_due, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn dirty_compaction_behind_does_not_force_immediate_recompaction() {
        use crate::metadata::object::ObjectMetadata;
        use crate::model::{FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation};
        use crate::storage::ObjectStoreBlob;
        use object_store::ObjectStore;

        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let namespace = "dirty-behind-no-force".to_string();
        let metadata = Arc::new(
            ObjectMetadata::new(store.clone(), &namespace, None)
                .unwrap()
                .with_checkpoint_retention_store(Arc::new(ObjectStoreBlob::new(store.clone()))),
        );
        let engine = Engine::new(metadata.clone(), Arc::new(ObjectStoreBlob::new(store)))
            .with_vector_only_checkpoints(true);
        let flush_interval = effective_dirty_flush_interval(&engine);
        engine.set_dirty_compaction_min_batches(4);

        let id = IndexId {
            tenant: "tenant-behind".into(),
            index: "idx-0".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&principal, &id, "w-b").await.unwrap();
        engine
            .apply(
                &principal,
                &id,
                &writer,
                "w-b-seed",
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "seed".into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        // Seed initial checkpoint by advancing past flush_interval so the single batch is eligible.
        let roster = MaintenanceRoster::Static(["tenant-behind".into()].into_iter().collect());
        let (_stop, stopped) = watch::channel(false);
        tokio::time::advance(flush_interval).await;
        let (p0, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-b",
            CheckpointCadence {
                min_batches: 4,
                flush: true,
            },
            flush_interval,
            &stopped,
        )
        .await;
        assert_eq!(p0, 1);

        // Simulate one write arriving while the checkpoint was building: the Behind path
        // records the shard non-urgently and must NOT force an immediate second checkpoint.
        engine
            .apply(
                &principal,
                &id,
                &writer,
                "w-b-1",
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "late-1".into(),
                        vector: vec![0.0, 1.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let ready_now = engine.record_dirty_compaction_shard(&id, false);
        assert!(
            !ready_now,
            "single behind write below min_batches=4 must not be urgent"
        );
        let (p_imm, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-b",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            flush_interval,
            &stopped,
        )
        .await;
        assert_eq!(
            p_imm, 0,
            "behind shard below debt threshold must wait for debt or age"
        );

        // Genuine capacity urgency (`urgent = true`) still forces immediate compaction.
        let urgent_ready = engine.record_dirty_compaction_shard(&id, true);
        assert!(
            urgent_ready,
            "capacity urgency must wake worker immediately"
        );
        let (p_urg, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-b",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            flush_interval,
            &stopped,
        )
        .await;
        assert_eq!(p_urg, 1, "urgent capacity shard must compact immediately");
    }

    #[tokio::test]
    async fn dirty_compaction_drain_checks_directory_eligibility_and_retries_transient_errors() {
        use crate::api::{
            auth::CredentialBinding,
            directory::{TenantDirectoryCursor, TenantDirectoryPage, TenantRoster},
            resolver::{LookupError, LookupResult, TenantContext, TenantResolver},
        };
        use crate::metadata::Metadata;
        use crate::metadata::object::ObjectMetadata;
        use crate::model::{FORMAT_VERSION, IndexId, IndexSchema, Metric};
        use crate::storage::ObjectStoreBlob;
        use object_store::ObjectStore;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct DummyRoster;
        #[async_trait::async_trait]
        impl TenantRoster for DummyRoster {
            async fn list_tenants(
                &self,
                _after: Option<&TenantDirectoryCursor>,
                _limit: usize,
            ) -> LookupResult<TenantDirectoryPage> {
                Ok(TenantDirectoryPage {
                    tenants: Vec::new(),
                    next: None,
                })
            }
        }

        struct FlakyResolver {
            mode: std::sync::Mutex<std::collections::BTreeMap<String, Result<bool>>>,
            calls: AtomicUsize,
            api: Arc<crate::api::Api>,
        }
        #[async_trait::async_trait]
        impl TenantResolver for FlakyResolver {
            async fn credential(&self, _key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
                Ok(None)
            }
            async fn serving_context(
                &self,
                tenant: &str,
            ) -> LookupResult<Option<Arc<TenantContext>>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let val = self
                    .mode
                    .lock()
                    .unwrap()
                    .get(tenant)
                    .map(|r| r.as_ref().copied().map_err(|_| ()));
                match val {
                    Some(Ok(true)) => Ok(Some(Arc::new(TenantContext::new(
                        tenant.to_owned(),
                        self.api.clone(),
                    )))),
                    Some(Ok(false)) | None => Ok(None),
                    Some(Err(())) => Err(LookupError::Unavailable),
                }
            }
        }

        tokio::time::pause();
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "dir-elig-test", None).unwrap());
        let engine = Engine::with_limits(
            metadata.clone(),
            blobs,
            crate::engine::EngineLimits {
                operations: 1,
                cpu_tasks: 2,
                background_operations: 1,
            },
        )
        .unwrap();
        engine.set_dirty_compaction_min_batches(4);
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let t_removed = "tenant-removed";
        let t_flaky = "tenant-flaky";
        let p_flaky = Principal::local(t_flaky.into()).unwrap();
        let removed_id = IndexId {
            tenant: t_removed.into(),
            index: "rem-0".into(),
        };
        let flaky_id = IndexId {
            tenant: t_flaky.into(),
            index: "flaky-0".into(),
        };
        engine
            .create_index(&p_flaky, &flaky_id, &schema)
            .await
            .unwrap();
        let w = engine
            .claim_writer(&p_flaky, &flaky_id, "w-flaky")
            .await
            .unwrap();
        for seq in 0..4u32 {
            engine
                .apply(
                    &p_flaky,
                    &flaky_id,
                    &w,
                    &format!("flaky-req-{seq}"),
                    vec![crate::model::Mutation::Upsert {
                        document: crate::model::Document {
                            key: format!("doc-{seq}"),
                            vector: vec![1.0, 0.0, 0.0, 0.0],
                            metadata: Default::default(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
        }
        engine.record_dirty_compaction_shard(&removed_id, true);

        let dummy_meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let dummy_api = Arc::new(
            crate::api::Api::new(
                Arc::new(Engine::new(
                    dummy_meta.clone(),
                    Arc::new(ObjectStoreBlob::new(store.clone())),
                )),
                Arc::new(crate::catalog::MemoryCatalog::new(dummy_meta)),
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-dummy".into(),
                },
            )
            .unwrap(),
        );
        let resolver = Arc::new(FlakyResolver {
            mode: std::sync::Mutex::new(
                [
                    (t_removed.to_owned(), Ok(false)),
                    (
                        t_flaky.to_owned(),
                        Err(Error::Dependency("transient".into())),
                    ),
                ]
                .into_iter()
                .collect(),
            ),
            calls: AtomicUsize::new(0),
            api: dummy_api,
        });
        let roster = MaintenanceRoster::Directory {
            index_slice_items: 1,
            retry_index_on_storage_pressure: true,
            index_interval: Duration::from_secs(5),
            source: Arc::new(DummyRoster),
            resolver: resolver.clone(),
            control: store.clone(),
            prefix: "dir-elig".into(),
        };
        let (_stop, stopped) = watch::channel(false);

        // 1. Removed tenant is dropped; flaky resolver tenant is requeued with backoff.
        let (p1, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-flaky",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            Duration::from_secs(30),
            &stopped,
        )
        .await;
        assert_eq!(p1, 0);
        // Removed tenant must not remain queued; flaky tenant is delayed by backoff.
        assert!(
            engine
                .take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true)
                .is_empty()
        );

        // 2. Resolver recovers; advance past 2s backoff. Saturate Engine::admit() to trigger
        //    transient Capacity error -> must requeue with 4s backoff without losing dirty shard.
        resolver
            .mode
            .lock()
            .unwrap()
            .insert(t_flaky.to_owned(), Ok(true));
        tokio::time::advance(Duration::from_secs(3)).await;
        let held_permit = engine.admit().unwrap();
        let (p2, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-flaky",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            Duration::from_secs(30),
            &stopped,
        )
        .await;
        assert_eq!(p2, 1);
        drop(held_permit);
        let snap_mid = metadata.snapshot(&flaky_id).await.unwrap();
        assert!(snap_mid.manifest.is_none());

        // 3. Advance past 4s backoff; drain compacts flaky_id with zero new foreground writes
        //    and without waiting for the 30s flush_age (ready_on_retry preserved).
        tokio::time::advance(Duration::from_secs(5)).await;
        let (p3, _) = drain_dirty_compaction_shards(
            &engine,
            &roster,
            "w-flaky",
            CheckpointCadence {
                min_batches: 4,
                flush: false,
            },
            Duration::from_secs(30),
            &stopped,
        )
        .await;
        assert_eq!(p3, 1);
        let snap_final = metadata.snapshot(&flaky_id).await.unwrap();
        assert_eq!(snap_final.wal_floor, snap_final.cursor);
        assert!(snap_final.manifest.is_some());
    }
}
