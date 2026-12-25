use super::{
    BTreeSet, CheckpointDiskCacheLimits, ConditionalOperationBudget, ConfigResolver,
    DEFAULT_ADMITTED_WAIT_MS, Duration, Engine, EnvLookup, EnvelopeCodec, Error,
    FilteredQueryRoute, KeyProfile, MAX_ADMITTED_WAIT_MS, Metrics, ObjectMetadata, ObjectStore,
    ObjectStoreBlob, Path, ProcessEnv, Readiness, Result, S3Config, Semaphore, ServerConfig,
    WriterMtlsConfig, parse_usize_in,
};
use crate::checkpoint::{BundleProfile, CompactEncoding};
use std::sync::Arc;

#[doc(hidden)]
pub fn configure_int8_compact_candidates(
    engine: Engine,
    rerank: Option<usize>,
    local_rerank: bool,
) -> Engine {
    engine.with_compact_candidates(Some(CompactEncoding::Int8), rerank, local_rerank, None)
}

#[doc(hidden)]
pub fn configure_one_bit_compact_candidates(
    engine: Engine,
    rerank: Option<usize>,
    local_rerank: bool,
) -> Engine {
    engine.with_compact_candidates(Some(CompactEncoding::OneBit), rerank, local_rerank, None)
}

pub(super) fn resolve_default_index_shards<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<usize> {
    resolver.usize_in(
        "S3SEARCH_DEFAULT_INDEX_SHARDS",
        1..=s3v_format::MAX_LOGICAL_SHARDS,
        resolver.config().indexing.default_index_shards,
    )
}

pub(super) fn resolve_global_tree_shard_probes<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<usize> {
    resolver.usize_in(
        "S3SEARCH_GLOBAL_TREE_SHARD_PROBES",
        1..=s3v_format::MAX_LOGICAL_SHARDS,
        resolver.config().indexing.global_tree_shard_probes,
    )
}

pub(super) fn resolve_worker_threads_with_resolver<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<Option<usize>> {
    resolver.optional_usize_in(
        "S3SEARCH_WORKER_THREADS",
        1..=256,
        resolver.config().server.worker_threads,
    )
}

fn collect_worker_threads_config_paths<E: EnvLookup>(
    args: &[std::ffi::OsString],
    env: &E,
) -> Result<Vec<std::path::PathBuf>> {
    let mut paths = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--help" || arg == "-h" {
            return Ok(Vec::new());
        }
        if arg == "--config" {
            let Some(path) = iter.next() else {
                return Err(Error::Invalid("--config requires a file path".into()));
            };
            if path.is_empty() || path.to_str().is_some_and(|s| s.starts_with('-')) {
                return Err(Error::Invalid("--config requires a valid file path".into()));
            }
            if paths.len() >= crate::config::server::MAX_CONFIG_LAYERS {
                return Err(Error::Invalid(format!(
                    "--config supports at most {} layers",
                    crate::config::server::MAX_CONFIG_LAYERS
                )));
            }
            paths.push(std::path::PathBuf::from(path));
            continue;
        }
        if let Some(raw) = arg.to_str().and_then(|text| text.strip_prefix("--config=")) {
            if raw.is_empty() {
                return Err(Error::Invalid("--config requires a valid file path".into()));
            }
            if paths.len() >= crate::config::server::MAX_CONFIG_LAYERS {
                return Err(Error::Invalid(format!(
                    "--config supports at most {} layers",
                    crate::config::server::MAX_CONFIG_LAYERS
                )));
            }
            paths.push(std::path::PathBuf::from(raw));
        }
    }
    if !paths.is_empty() {
        return Ok(paths);
    }
    match env.get_text("S3SEARCH_CONFIG_FILE")? {
        None => Ok(Vec::new()),
        Some(value) => {
            if value.trim().is_empty() {
                return Err(Error::Invalid(
                    "S3SEARCH_CONFIG_FILE must not be empty".into(),
                ));
            }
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

pub(super) fn resolve_worker_threads_from<E: EnvLookup>(
    args: &[std::ffi::OsString],
    env: &E,
) -> Result<Option<usize>> {
    if let Some(raw) = env.get_text("S3SEARCH_WORKER_THREADS")? {
        return parse_usize_in("S3SEARCH_WORKER_THREADS", &raw, 1..=256).map(Some);
    }
    let paths = collect_worker_threads_config_paths(args, env)?;
    if paths.is_empty() {
        return Ok(None);
    }
    let config = ServerConfig::load_from_paths(&paths)?;
    resolve_worker_threads_with_resolver(&ConfigResolver::new(Some(&config), env))
}

/// Resolves optional Tokio worker threads (`1..=256`) from `S3SEARCH_WORKER_THREADS` or config.
pub fn resolve_worker_threads() -> Result<Option<usize>> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    resolve_worker_threads_from(&args, &ProcessEnv)
}

pub(super) fn resolve_compact_encoding<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<Option<CompactEncoding>> {
    match resolver
        .optional("S3SEARCH_COMPACT_CANDIDATES", None)?
        .as_deref()
    {
        None => Engine::parse_compact_encoding(
            resolver.config().indexing.compact_candidates.as_str(),
        ),
        Some("none") => Err(Error::Invalid(
            "S3SEARCH_COMPACT_CANDIDATES must be int8, one-bit, one_bit, rabitq, exrabitq2 or exrabitq4"
                .into(),
        )),
        Some(raw) => Engine::parse_compact_encoding(raw),
    }
}

pub(super) fn resolve_columnar_rerank<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    hierarchical_ivf: bool,
    local_rerank: bool,
    compact_encoding: Option<CompactEncoding>,
) -> Result<Option<s3v_format::VectorStoragePrecision>> {
    let precision = match resolver.optional(
        "S3SEARCH_COLUMNAR_RERANK",
        resolver.config().indexing.columnar_rerank.as_deref(),
    )? {
        None => None,
        Some(raw) => Engine::parse_columnar_rerank(&raw)?,
    };
    if precision.is_some() && (!hierarchical_ivf || !local_rerank || compact_encoding.is_none()) {
        return Err(Error::Invalid(
            "S3SEARCH_COLUMNAR_RERANK requires hierarchical_ivf, local_rerank, and compact_candidates"
                .into(),
        ));
    }
    Ok(precision)
}

pub(super) fn parse_bucket_pool_list(raw: &str) -> Result<Vec<String>> {
    let mut buckets = Vec::new();
    let mut seen = BTreeSet::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(Error::Invalid(
                "S3SEARCH_BUCKET_POOL must contain non-empty comma-separated bucket names".into(),
            ));
        }
        if !seen.insert(trimmed.to_owned()) {
            return Err(Error::Invalid(format!(
                "S3SEARCH_BUCKET_POOL contains duplicate bucket {trimmed}"
            )));
        }
        buckets.push(trimmed.to_owned());
    }
    if buckets.is_empty() {
        return Err(Error::Invalid(
            "S3SEARCH_BUCKET_POOL cannot be empty".into(),
        ));
    }
    Ok(buckets)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TenantBucketPoolsFile {
    format_version: u32,
    tenants: std::collections::HashMap<String, Vec<String>>,
}

pub(super) fn validate_tenant_bucket_pools(
    pools: std::collections::HashMap<String, Vec<String>>,
) -> Result<std::collections::HashMap<String, Vec<String>>> {
    let mut validated = std::collections::HashMap::with_capacity(pools.len());
    for (tenant, buckets) in pools {
        s3v_catalog::validate_tenant(&tenant)
            .map_err(|_| Error::Invalid(format!("invalid tenant '{tenant}' in bucket pool")))?;
        if buckets.is_empty() {
            return Err(Error::Invalid(format!(
                "bucket pool for tenant '{tenant}' cannot be empty"
            )));
        }
        let mut seen = BTreeSet::new();
        let mut cleaned = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            let trimmed = bucket.trim().to_owned();
            s3v_catalog::validate_bucket_name(&trimmed).map_err(|_| {
                Error::Invalid(format!(
                    "invalid bucket '{trimmed}' in pool for tenant '{tenant}'"
                ))
            })?;
            if !seen.insert(trimmed.clone()) {
                return Err(Error::Invalid(format!(
                    "duplicate bucket '{trimmed}' in pool for tenant '{tenant}'"
                )));
            }
            cleaned.push(trimmed);
        }
        validated.insert(tenant, cleaned);
    }
    Ok(validated)
}

pub(super) fn parse_tenant_bucket_pools_json(
    bytes: &[u8],
) -> Result<std::collections::HashMap<String, Vec<String>>> {
    if bytes.len() > crate::config::MAX_PRIVATE_PROFILE_BYTES {
        return Err(Error::Invalid(format!(
            "tenant bucket pools file exceeds {} bytes",
            crate::config::MAX_PRIVATE_PROFILE_BYTES
        )));
    }
    let parsed: TenantBucketPoolsFile = serde_json::from_slice(bytes)
        .map_err(|err| Error::Invalid(format!("invalid tenant bucket pools JSON: {err}")))?;
    if parsed.format_version != 1 {
        return Err(Error::Invalid(format!(
            "unsupported tenant bucket pools format_version {}",
            parsed.format_version
        )));
    }
    validate_tenant_bucket_pools(parsed.tenants)
}

pub(super) type TenantBucketPoolMap = std::collections::HashMap<String, Vec<String>>;
pub(super) type WatchedBucketPoolsFile = (std::path::PathBuf, zeroize::Zeroizing<Vec<u8>>);
pub(super) type WatchedCellPlacementsFile = (std::path::PathBuf, zeroize::Zeroizing<Vec<u8>>);

pub(super) fn resolve_cell_placement_with_file<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<(
    Option<Arc<crate::cell_placement::CellPlacementFence>>,
    Option<WatchedCellPlacementsFile>,
)> {
    let cell_id = resolver
        .optional("S3SEARCH_CELL_ID", None)?
        .map(|raw| raw.trim().to_owned());
    if cell_id.as_deref().is_some_and(str::is_empty) {
        return Err(Error::Invalid("S3SEARCH_CELL_ID must not be empty".into()));
    }
    let Some(raw_path) = resolver.optional("S3SEARCH_CELL_PLACEMENTS_FILE", None)? else {
        return Ok((None, None));
    };
    let Some(cell_id) = cell_id else {
        return Err(Error::Invalid(
            "S3SEARCH_CELL_PLACEMENTS_FILE requires S3SEARCH_CELL_ID".into(),
        ));
    };
    let path = std::path::PathBuf::from(raw_path);
    let bytes = KeyProfile::read_file(&path)?;
    let fence = Arc::new(crate::CellPlacementFence::from_json(cell_id, &bytes)?);
    Ok((Some(fence), Some((path, bytes))))
}

pub(super) fn resolve_tenant_bucket_pools_with_file<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<(TenantBucketPoolMap, Option<WatchedBucketPoolsFile>)> {
    let env_pools = resolve_tenant_bucket_pools(resolver)?;
    let Some(raw_path) = resolver.optional("S3SEARCH_TENANT_BUCKET_POOLS_FILE", None)? else {
        return Ok((env_pools, None));
    };
    if !env_pools.is_empty() {
        return Err(Error::Invalid(
            "S3SEARCH_TENANT_BUCKET_POOLS and S3SEARCH_TENANT_BUCKET_POOLS_FILE cannot both be set"
                .into(),
        ));
    }
    let path = std::path::PathBuf::from(raw_path);
    let bytes = KeyProfile::read_file(&path)?;
    let pools = parse_tenant_bucket_pools_json(&bytes)?;
    Ok((pools, Some((path, bytes))))
}

pub(super) fn resolve_tenant_bucket_pools<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<std::collections::HashMap<String, Vec<String>>> {
    let mut pools = std::collections::HashMap::new();
    let Some(raw) = resolver.optional("S3SEARCH_TENANT_BUCKET_POOLS", None)? else {
        return Ok(pools);
    };
    for entry in raw.split(';') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let Some((tenant, buckets_raw)) = entry.split_once('=') else {
            return Err(Error::Invalid(
                "S3SEARCH_TENANT_BUCKET_POOLS entries must have form tenant=bucket1,bucket2".into(),
            ));
        };
        let tenant = tenant.trim();
        s3v_catalog::validate_tenant(tenant)
            .map_err(|_| Error::Invalid(format!("invalid tenant {tenant} in bucket pool")))?;
        let buckets = parse_bucket_pool_list(buckets_raw)?;
        if pools.insert(tenant.to_owned(), buckets).is_some() {
            return Err(Error::Invalid(format!(
                "duplicate tenant {tenant} in S3SEARCH_TENANT_BUCKET_POOLS"
            )));
        }
    }
    Ok(pools)
}

pub(super) fn resolve_bucket_pool<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<Vec<String>> {
    if let Some(raw) = resolver.optional("S3SEARCH_BUCKET_POOL", None)? {
        return parse_bucket_pool_list(&raw);
    }
    if !resolver.config().storage.bucket_pool.is_empty() {
        let mut seen = BTreeSet::new();
        for bucket in &resolver.config().storage.bucket_pool {
            if bucket.trim().is_empty() || !seen.insert(bucket.as_str()) {
                return Err(Error::Invalid(
                    "storage.bucket_pool must contain distinct non-empty bucket names".into(),
                ));
            }
        }
        return Ok(resolver.config().storage.bucket_pool.clone());
    }
    let bucket = resolver.required(
        "S3SEARCH_BUCKET",
        resolver.config().storage.bucket.as_deref(),
    )?;
    Ok(vec![bucket])
}

#[derive(Clone)]
pub(super) struct WalMetadataSettings {
    pub(super) member_locator_concurrency: usize,
    pub(super) collapsed_direct: bool,
    pub(super) rollup_interval: usize,
    pub(super) async_rollup: bool,
}

pub(super) fn resolve_wal_metadata_settings<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<WalMetadataSettings> {
    let wal = &resolver.config().wal;
    Ok(WalMetadataSettings {
        member_locator_concurrency: resolver.usize_in(
            "S3SEARCH_MEMBER_LOCATOR_CONCURRENCY",
            1..=128,
            wal.member_locator_concurrency,
        )?,
        collapsed_direct: resolver.flag("S3SEARCH_COLLAPSED_DIRECT_WAL", wal.collapsed_direct)?,
        rollup_interval: resolver.usize_in(
            "S3SEARCH_COLLAPSED_ROLLUP_INTERVAL",
            1..=32,
            wal.rollup_interval,
        )?,
        async_rollup: wal.async_rollup,
    })
}

pub(super) fn build_native_metadata(
    settings: &WalMetadataSettings,
    backend: Arc<dyn ObjectStore>,
    namespace: &str,
    codec: Option<Arc<EnvelopeCodec>>,
    budget: &ConditionalOperationBudget,
) -> Result<ObjectMetadata> {
    Ok(ObjectMetadata::new(backend, namespace, codec)?
        .with_shared_conditional_budget(budget)
        .with_production_defaults()
        .with_retirement_pages(true)
        .with_prompt_retirement_grace(true)
        .with_cross_visit_compaction_proofs(true)
        .with_member_locator_concurrency(settings.member_locator_concurrency)
        .with_collapsed_direct_wal(settings.collapsed_direct)
        .with_collapsed_rollup_interval(settings.rollup_interval)
        .with_async_collapsed_rollup(settings.async_rollup))
}

pub(super) fn native_metadata(
    backend: Arc<dyn ObjectStore>,
    namespace: &str,
    codec: Option<Arc<EnvelopeCodec>>,
    budget: &ConditionalOperationBudget,
) -> Result<ObjectMetadata> {
    native_metadata_with_resolver(
        &ConfigResolver::new(None, &ProcessEnv),
        backend,
        namespace,
        codec,
        budget,
    )
}

pub(super) fn native_metadata_with_resolver<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    backend: Arc<dyn ObjectStore>,
    namespace: &str,
    codec: Option<Arc<EnvelopeCodec>>,
    budget: &ConditionalOperationBudget,
) -> Result<ObjectMetadata> {
    let settings = resolve_wal_metadata_settings(resolver)?;
    build_native_metadata(&settings, backend, namespace, codec, budget)
}

pub(super) fn optional(name: &str) -> Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(Error::Invalid(format!("{name} must be valid text"))),
    }
}

pub(super) fn required(name: &str) -> Result<String> {
    optional(name)?
        .ok_or_else(|| Error::Invalid(format!("required environment variable {name} missing")))
}

pub(crate) fn require_slot_protocol(setting: &str) -> Result<()> {
    slot_protocol_from(setting, optional(setting)?.as_deref())
}

pub(super) fn slot_protocol_from(setting: &str, value: Option<&str>) -> Result<()> {
    match value {
        None | Some("slot-serial") => Ok(()),
        Some(_) => Err(Error::Invalid(format!(
            "{setting} must be unset or slot-serial"
        ))),
    }
}

pub(super) fn filtered_query_route_from(value: Option<&str>) -> Result<FilteredQueryRoute> {
    match value {
        None | Some("ann_first") => Ok(FilteredQueryRoute::AnnFirst),
        Some("planner") => Ok(FilteredQueryRoute::Planner),
        Some(_) => Err(Error::Invalid(
            "S3SEARCH_FILTERED_QUERY_ROUTE must be ann_first or planner".into(),
        )),
    }
}

#[cfg(test)]
pub(super) fn flag(name: &str, default: bool) -> Result<bool> {
    crate::config::server::flag_or_default(name, optional(name)?.as_deref(), default)
}

fn read_ca_pem_file(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;

    const MAX_CA_PEM_BYTES: usize = 1024 * 1024;
    let invalid = || {
        Error::Invalid("S3SEARCH_WRITER_MTLS_CA_PEM_FILE must be a readable regular file".into())
    };
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let file = options.open(path).map_err(|_| invalid())?;
    let metadata = file.metadata().map_err(|_| invalid())?;
    if !metadata.is_file() {
        return Err(invalid());
    }
    let mut bytes = Vec::new();
    file.take(MAX_CA_PEM_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| invalid())?;
    if bytes.len() > MAX_CA_PEM_BYTES {
        return Err(Error::Invalid(
            "S3SEARCH_WRITER_MTLS_CA_PEM_FILE exceeds 1 MiB".into(),
        ));
    }
    Ok(bytes)
}

pub(super) fn configured_writer_mtls_from(
    client_path: Option<String>,
    ca_path: Option<String>,
) -> Result<Option<WriterMtlsConfig>> {
    match (client_path, ca_path) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(Error::Invalid(
            "S3SEARCH_WRITER_MTLS_CLIENT_PEM_FILE and S3SEARCH_WRITER_MTLS_CA_PEM_FILE must both be set or both unset".into(),
        )),
        (Some(client), Some(ca)) => Ok(Some(WriterMtlsConfig {
            client_identity_pem: KeyProfile::read_file(Path::new(&client))?,
            ca_certificates_pem: read_ca_pem_file(Path::new(&ca))?,
        })),
    }
}

pub(super) fn configured_writer_mtls() -> Result<Option<WriterMtlsConfig>> {
    configured_writer_mtls_from(
        optional("S3SEARCH_WRITER_MTLS_CLIENT_PEM_FILE")?,
        optional("S3SEARCH_WRITER_MTLS_CA_PEM_FILE")?,
    )
}

pub(super) fn lease_routing_enabled(
    routes_file_configured: bool,
    lease_ttl_ms: usize,
    explicit: Option<bool>,
) -> Result<bool> {
    if routes_file_configured && explicit == Some(true) {
        return Err(Error::Invalid(
            "S3SEARCH_WRITER_LEASE_ROUTING cannot be combined with S3SEARCH_WRITER_ROUTES_FILE"
                .into(),
        ));
    }
    if explicit == Some(true) && lease_ttl_ms == 0 {
        return Err(Error::Invalid(
            "S3SEARCH_WRITER_LEASE_ROUTING requires S3SEARCH_WRITER_LEASE_TTL_MS > 0".into(),
        ));
    }
    Ok(!routes_file_configured && lease_ttl_ms > 0 && explicit.unwrap_or(true))
}

pub(super) fn default_crypto_operations(cpu_tasks: usize) -> usize {
    cpu_tasks
        .saturating_mul(8)
        .clamp(128, crate::crypto::MAX_ENVELOPE_OPERATIONS)
}

pub(super) fn integer(
    name: &str,
    range: std::ops::RangeInclusive<usize>,
    default: usize,
) -> Result<usize> {
    integer_or_default(name, optional(name)?, range, default)
}

pub(super) fn integer_or_default(
    name: &str,
    value: Option<String>,
    range: std::ops::RangeInclusive<usize>,
    default: usize,
) -> Result<usize> {
    match value {
        None => Ok(default),
        Some(value) => parse_usize_in(name, &value, range),
    }
}

#[cfg(test)]
pub(super) async fn encryption_profile_with_cpu(
    tenants: &BTreeSet<String>,
    cpu: Option<Arc<Semaphore>>,
    encryption_cpu_wait: Duration,
) -> Result<Option<Arc<EnvelopeCodec>>> {
    encryption_profile_with_budgets(
        tenants,
        cpu,
        encryption_cpu_wait,
        crate::crypto::DEFAULT_ENVELOPE_OPERATIONS,
    )
    .await
}

pub(super) type WatchedEncryptionConfig = (
    Arc<EnvelopeCodec>,
    (
        std::path::PathBuf,
        zeroize::Zeroizing<Vec<u8>>,
        Arc<crate::key_config::ReloadableKeyManager>,
    ),
);

pub(super) async fn encryption_profile_with_budgets(
    tenants: &BTreeSet<String>,
    cpu: Option<Arc<Semaphore>>,
    encryption_cpu_wait: Duration,
    crypto_operations: usize,
) -> Result<Option<Arc<EnvelopeCodec>>> {
    Ok(watched_encryption_profile_with_budgets(
        tenants,
        cpu,
        encryption_cpu_wait,
        crypto_operations,
    )
    .await?
    .map(|(codec, _)| codec))
}

pub(super) async fn watched_encryption_profile_with_budgets(
    tenants: &BTreeSet<String>,
    cpu: Option<Arc<Semaphore>>,
    encryption_cpu_wait: Duration,
    crypto_operations: usize,
) -> Result<Option<WatchedEncryptionConfig>> {
    watched_encryption_profile_with_budgets_and_decrypt(
        tenants,
        cpu,
        None,
        encryption_cpu_wait,
        crypto_operations,
    )
    .await
}

pub(super) async fn watched_encryption_profile_with_budgets_and_decrypt(
    tenants: &BTreeSet<String>,
    cpu: Option<Arc<Semaphore>>,
    decrypt_cpu: Option<Arc<Semaphore>>,
    encryption_cpu_wait: Duration,
    crypto_operations: usize,
) -> Result<Option<WatchedEncryptionConfig>> {
    if let Some(raw_path) = optional("S3SEARCH_ENCRYPTION_CONFIG_FILE")? {
        let path = std::path::PathBuf::from(raw_path);
        let bytes = KeyProfile::read_file(&path)?;
        let profile = KeyProfile::from_json_with_cpu_and_decrypt(
            &bytes,
            cpu,
            decrypt_cpu,
            encryption_cpu_wait,
            crypto_operations,
        )
        .await?;
        profile.validate_tenants(tenants.iter().cloned())?;
        let keys = profile.keys();
        return Ok(Some((profile.codec, (path, bytes, keys))));
    }
    Ok(None)
}

pub(super) fn configured_cpu() -> Result<(usize, Arc<Semaphore>)> {
    configured_cpu_with_resolver(&ConfigResolver::new(None, &ProcessEnv))
}

pub(super) fn configured_cpu_with_resolver<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<(usize, Arc<Semaphore>)> {
    let limit = resolver.usize_in(
        "S3SEARCH_MAX_CPU_TASKS",
        1..=256,
        resolver.config().engine.max_cpu_tasks,
    )?;
    Ok((limit, Arc::new(Semaphore::new(limit))))
}

pub(super) struct DiskCacheSettings {
    pub(super) directory: std::path::PathBuf,
    pub(super) limits: CheckpointDiskCacheLimits,
    pub(super) concurrency: usize,
    pub(super) persistent: bool,
}

pub(super) fn configured_checkpoint_disk_cache_with_resolver<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<Option<DiskCacheSettings>> {
    let cache = &resolver.config().cache;
    let Some(directory) = resolver.optional_os(
        "S3SEARCH_CHECKPOINT_DISK_CACHE_DIR",
        cache.disk_dir.as_deref(),
    ) else {
        return Ok(None);
    };
    let capacity_mib = resolver.usize_in(
        "S3SEARCH_CHECKPOINT_DISK_CACHE_MIB",
        1..=1_048_576,
        cache.disk_mib,
    )?;
    let reserve_mib = resolver.usize_in(
        "S3SEARCH_CHECKPOINT_DISK_CACHE_MIN_FREE_MIB",
        0..=1_048_576,
        cache.disk_min_free_mib,
    )?;
    let concurrency = resolver.usize_in(
        "S3SEARCH_CHECKPOINT_DISK_CONCURRENCY",
        1..=crate::config::server::MAX_DISK_CACHE_CONCURRENCY,
        cache.disk_concurrency,
    )?;
    let persistent = resolver.flag(
        "S3SEARCH_CHECKPOINT_DISK_CACHE_PERSISTENT",
        cache.disk_persistent,
    )?;
    Ok(Some(DiskCacheSettings {
        directory,
        limits: checkpoint_disk_cache_limits(capacity_mib, reserve_mib),
        concurrency,
        persistent,
    }))
}

pub(super) fn configured_lexical_cache_dir_with_resolver<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    protected: bool,
    protected_ram_cache: bool,
) -> Result<Option<std::path::PathBuf>> {
    let cache = &resolver.config().cache;
    let disallow_plaintext_disk = protected || !protected_ram_cache;
    if let Some(dir) =
        resolver.optional_os("S3SEARCH_LEXICAL_CACHE_DIR", cache.lexical_dir.as_deref())
    {
        if disallow_plaintext_disk {
            return Err(Error::Invalid(
                "plaintext lexical disk cache cannot be enabled with encryption or disabled protected RAM cache"
                    .into(),
            ));
        }
        return Ok(Some(dir));
    }
    if disallow_plaintext_disk {
        return Ok(None);
    }
    Ok(resolver
        .optional_os(
            "S3SEARCH_CHECKPOINT_DISK_CACHE_DIR",
            cache.disk_dir.as_deref(),
        )
        .map(|disk_dir| disk_dir.join("lexical")))
}

pub(super) fn checkpoint_disk_cache_limits(
    capacity_mib: usize,
    reserve_mib: usize,
) -> CheckpointDiskCacheLimits {
    CheckpointDiskCacheLimits {
        capacity_bytes: (capacity_mib as u64) * 1024 * 1024,
        minimum_available_bytes: (reserve_mib as u64) * 1024 * 1024,
    }
}

pub(super) fn configured_store_with_placement<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    codec: Option<Arc<EnvelopeCodec>>,
    metrics: Arc<Metrics>,
) -> Result<(
    ObjectStoreBlob,
    Vec<String>,
    Option<s3v_catalog::PlacementObserver>,
)> {
    let (mut store, buckets, observer) =
        configured_store_without_disk_with_placement(resolver, codec, metrics)?;
    if let Some(disk) = configured_checkpoint_disk_cache_with_resolver(resolver)? {
        store = store
            .with_checkpoint_disk_cache_persistent(disk.persistent)
            .with_checkpoint_disk_cache_concurrency(disk.concurrency)
            .with_checkpoint_disk_cache_limits(&disk.directory, disk.limits)?;
    }
    Ok((store, buckets, observer))
}

pub(crate) fn configured_store_without_disk(
    codec: Option<Arc<EnvelopeCodec>>,
    metrics: Arc<Metrics>,
) -> Result<ObjectStoreBlob> {
    configured_store_without_disk_with_placement_env(codec, metrics).map(|(store, _, _)| store)
}

pub(crate) fn configured_store_without_disk_with_placement_env(
    codec: Option<Arc<EnvelopeCodec>>,
    metrics: Arc<Metrics>,
) -> Result<(
    ObjectStoreBlob,
    Vec<String>,
    Option<s3v_catalog::PlacementObserver>,
)> {
    configured_store_without_disk_with_placement(
        &ConfigResolver::new(None, &ProcessEnv),
        codec,
        metrics,
    )
}

pub(super) fn resolve_immutable_io_budget<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<s3v_objstore::ImmutableIoBudget> {
    let concurrency = resolver.usize_in(
        "S3SEARCH_MAX_IMMUTABLE_IO",
        1..=s3v_objstore::ImmutableIoBudget::MAX_CONCURRENCY,
        resolver.config().engine.max_immutable_io,
    )?;
    Ok(s3v_objstore::ImmutableIoBudget::with_concurrency(
        concurrency,
    )?)
}

pub(super) fn configured_store_without_disk_with_placement<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    codec: Option<Arc<EnvelopeCodec>>,
    metrics: Arc<Metrics>,
) -> Result<(
    ObjectStoreBlob,
    Vec<String>,
    Option<s3v_catalog::PlacementObserver>,
)> {
    let buckets = resolve_bucket_pool(resolver)?;
    let settings = resolve_provider_store_settings(resolver)?;
    let immutable_io = resolve_immutable_io_budget(resolver)?;
    let (store, placement) = open_provider_bucket_pool_with_placement(&settings, &buckets)?;
    let mut store = store
        .with_shared_io_budget(&immutable_io)
        .with_metrics(metrics)
        .with_conditional_blobs();
    if let Some(codec) = codec {
        store = store.with_encryption(codec);
    }
    let observer = placement.map(|p| {
        Arc::new(move |record: &crate::catalog::IndexRecord| p.register_record(record))
            as s3v_catalog::PlacementObserver
    });
    Ok((store, buckets, observer))
}

pub(super) fn open_provider_bucket_pool_with_placement(
    settings: &ProviderStoreSettings,
    buckets: &[String],
) -> Result<(
    ObjectStoreBlob,
    Option<crate::storage::striped::StripedPlacement>,
)> {
    if buckets.is_empty() {
        return Err(Error::Invalid(
            "provider bucket pool must contain at least one bucket".into(),
        ));
    }
    if buckets.len() == 1 {
        return Ok((open_provider_store(settings, buckets[0].clone())?, None));
    }
    let stores: Vec<ObjectStoreBlob> = buckets
        .iter()
        .map(|bucket| open_provider_store(settings, bucket.clone()))
        .collect::<Result<_>>()?;
    let placement = crate::storage::striped::StripedPlacement::new(buckets.to_vec());
    let reads: Vec<(String, Arc<dyn ObjectStore>)> = buckets
        .iter()
        .cloned()
        .zip(stores.iter().map(ObjectStoreBlob::read_backend))
        .collect();
    let conditionals: Vec<(String, Arc<dyn ObjectStore>)> = buckets
        .iter()
        .cloned()
        .zip(stores.iter().map(ObjectStoreBlob::conditional_backend))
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
    let primary = stores
        .into_iter()
        .next()
        .expect("bucket pool verified non-empty");
    Ok((
        primary.with_routed_backends(striped_reads, striped_conditionals),
        Some(placement),
    ))
}

#[derive(Clone)]
pub(super) struct ProviderStoreSettings {
    endpoint: String,
    region: String,
    access_key_id: zeroize::Zeroizing<String>,
    secret_access_key: zeroize::Zeroizing<String>,
    allow_http: bool,
    virtual_hosted_style: bool,
    pool_max_idle_per_host: Option<usize>,
    pool_idle_timeout: Option<Duration>,
    hedge_ms: Option<u64>,
}

pub(super) fn resolve_provider_pool_and_hedge<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<(Option<usize>, Option<Duration>, Option<u64>)> {
    let storage = &resolver.config().storage;
    let pool_max_idle_per_host = resolver.optional_usize_in(
        "S3SEARCH_S3_POOL_MAX_IDLE_PER_HOST",
        0..=1_024,
        storage.pool_max_idle_per_host,
    )?;
    let pool_idle_timeout = resolver
        .optional_u64_in(
            "S3SEARCH_S3_POOL_IDLE_TIMEOUT_MS",
            1..=u32::MAX as u64,
            storage.pool_idle_timeout_ms,
        )?
        .map(Duration::from_millis);
    let hedge_ms = resolver.optional_u64_in(
        "S3SEARCH_IMMUTABLE_GET_HEDGE_MS",
        0..=5_000,
        storage.immutable_get_hedge_ms,
    )?;
    if let Some(delay_ms) = hedge_ms
        && (1..=19).contains(&delay_ms)
    {
        return Err(Error::Invalid(
            "S3SEARCH_IMMUTABLE_GET_HEDGE_MS must be 0 or between 20 and 5000 ms".into(),
        ));
    }
    Ok((pool_max_idle_per_host, pool_idle_timeout, hedge_ms))
}

struct ProviderStoreConfig {
    endpoint: String,
    region: String,
    allow_http: bool,
    virtual_hosted_style: bool,
    pool_max_idle_per_host: Option<usize>,
    pool_idle_timeout: Option<Duration>,
    hedge_ms: Option<u64>,
}

fn resolve_provider_store_config<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<ProviderStoreConfig> {
    let storage = &resolver.config().storage;
    let (pool_max_idle_per_host, pool_idle_timeout, hedge_ms) =
        resolve_provider_pool_and_hedge(resolver)?;
    Ok(ProviderStoreConfig {
        endpoint: resolver.required("S3SEARCH_ENDPOINT", storage.endpoint.as_deref())?,
        region: resolver.required("S3SEARCH_REGION", storage.region.as_deref())?,
        allow_http: resolver.flag("S3SEARCH_LOCAL_HTTP", storage.local_http)?,
        virtual_hosted_style: resolver.flag("S3SEARCH_VIRTUAL_HOSTED", storage.virtual_hosted)?,
        pool_max_idle_per_host,
        pool_idle_timeout,
        hedge_ms,
    })
}

pub(super) fn resolve_provider_store_settings<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
) -> Result<ProviderStoreSettings> {
    let base = resolve_provider_store_config(resolver)?;
    Ok(ProviderStoreSettings {
        endpoint: base.endpoint,
        region: base.region,
        access_key_id: zeroize::Zeroizing::new(resolver.required("S3SEARCH_ACCESS_KEY_ID", None)?),
        secret_access_key: zeroize::Zeroizing::new(
            resolver.required("S3SEARCH_SECRET_ACCESS_KEY", None)?,
        ),
        allow_http: base.allow_http,
        virtual_hosted_style: base.virtual_hosted_style,
        pool_max_idle_per_host: base.pool_max_idle_per_host,
        pool_idle_timeout: base.pool_idle_timeout,
        hedge_ms: base.hedge_ms,
    })
}

/// Validates pure startup config and environment settings without network I/O or credentials.
pub(super) fn validate_runtime_env<E: EnvLookup>(config: &ServerConfig, env: &E) -> Result<()> {
    let resolver = ConfigResolver::new(Some(config), env);
    resolver.resolve_http_limits()?;
    resolver.resolve_native_api_limits()?;
    resolver.resolve_observability()?;
    let (cpu_tasks, _) = configured_cpu_with_resolver(&resolver)?;
    resolver.resolve_engine_limits(cpu_tasks)?;
    resolve_default_index_shards(&resolver)?;
    resolve_global_tree_shard_probes(&resolver)?;
    let directory_prefix = resolver.optional(
        "S3SEARCH_TENANT_DIRECTORY_PREFIX",
        config.storage.directory_prefix.as_deref(),
    )?;
    if directory_prefix.is_some() {
        if let Some(raw_pool) = resolver.optional("S3SEARCH_BUCKET_POOL", None)? {
            parse_bucket_pool_list(&raw_pool)?;
        }
        resolver.required(
            "S3SEARCH_DIRECTORY_BUCKET",
            config.storage.directory_bucket.as_deref(),
        )?;
    } else {
        resolve_bucket_pool(&resolver)?;
    }
    resolve_tenant_bucket_pools_with_file(&resolver)?;
    resolve_cell_placement_with_file(&resolver)?;
    resolve_wal_metadata_settings(&resolver)?;
    resolve_immutable_io_budget(&resolver)?;
    resolve_provider_store_config(&resolver)?;
    resolver.optional("S3SEARCH_ACCESS_KEY_ID", None)?;
    resolver.optional("S3SEARCH_SECRET_ACCESS_KEY", None)?;
    filtered_query_route_from(
        resolver
            .optional("S3SEARCH_FILTERED_QUERY_ROUTE", None)?
            .as_deref(),
    )?;
    for setting in ["S3SEARCH_SLOT_PROTOCOL", "S3SEARCH_COMMIT_PROTOCOL"] {
        slot_protocol_from(setting, resolver.optional(setting, None)?.as_deref())?;
    }
    configured_checkpoint_disk_cache_with_resolver(&resolver)?;
    resolver.usize_in(
        "S3SEARCH_RETIREMENT_DELETE_BATCH",
        1..=64,
        config.wal.retirement_delete_batch,
    )?;
    resolver.usize_in(
        "S3SEARCH_MAX_CONDITIONAL_OPERATIONS",
        2..=1024,
        config.engine.max_conditional_operations,
    )?;
    resolver.usize_in(
        "S3SEARCH_CHECKPOINT_MIN_BATCHES",
        1..=127,
        config.maintenance.checkpoint_min_batches,
    )?;
    resolver.usize_in(
        "S3SEARCH_STARTUP_PREWARM_INDEXES",
        0..=256,
        config.cache.startup_prewarm_indexes,
    )?;
    resolve_worker_threads_with_resolver(&resolver)?;
    let compact_encoding = resolve_compact_encoding(&resolver)?;
    let hierarchical_ivf = resolver.flag(
        "S3SEARCH_HIERARCHICAL_IVF",
        config.indexing.hierarchical_ivf,
    )?;
    let local_rerank = resolver.flag("S3SEARCH_CENTROID_LOCAL_RERANK", false)?;
    resolve_columnar_rerank(&resolver, hierarchical_ivf, local_rerank, compact_encoding)?;
    Ok(())
}

pub(super) fn open_provider_store(
    settings: &ProviderStoreSettings,
    bucket: String,
) -> Result<ObjectStoreBlob> {
    let config = S3Config {
        endpoint: settings.endpoint.clone(),
        region: settings.region.clone(),
        bucket,
        access_key_id: settings.access_key_id.as_str().to_owned(),
        secret_access_key: settings.secret_access_key.as_str().to_owned(),
        allow_http: settings.allow_http,
        virtual_hosted_style: settings.virtual_hosted_style,
    };
    let mut store = ObjectStoreBlob::s3_with_pool_options(
        config,
        settings.pool_max_idle_per_host,
        settings.pool_idle_timeout,
    )?;
    if let Some(delay_ms) = settings.hedge_ms.filter(|ms| *ms > 0) {
        store = store.with_immutable_get_hedge(Some(Duration::from_millis(delay_ms)));
    }
    Ok(store)
}

pub(super) fn configured_provider_store(bucket: String) -> Result<ObjectStoreBlob> {
    configured_provider_store_with_resolver(&ConfigResolver::new(None, &ProcessEnv), bucket)
}

pub(super) fn configured_provider_store_with_resolver<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    bucket: String,
) -> Result<ObjectStoreBlob> {
    let settings = resolve_provider_store_settings(resolver)?;
    open_provider_store(&settings, bucket)
}

#[cfg(test)]
pub(super) fn configured_engine(
    metadata: Arc<ObjectMetadata>,
    store: Arc<ObjectStoreBlob>,
    metrics: Arc<Metrics>,
    protected: bool,
    cpu: Arc<Semaphore>,
    cpu_tasks: usize,
) -> Result<Engine> {
    configured_engine_with_resolver(
        &ConfigResolver::new(None, &ProcessEnv),
        metadata,
        store,
        metrics,
        protected,
        cpu,
        cpu_tasks,
    )
}

pub(super) fn configured_engine_with_resolver<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    metadata: Arc<ObjectMetadata>,
    store: Arc<ObjectStoreBlob>,
    metrics: Arc<Metrics>,
    protected: bool,
    cpu: Arc<Semaphore>,
    cpu_tasks: usize,
) -> Result<Engine> {
    let mem = &resolver.config().memory;
    let shared_decoded_value_mib = resolver.optional_usize_in(
        "S3SEARCH_DECODED_VALUE_MEMORY_MIB",
        1..=(crate::query::snapshot::MAX_DECODED_VALUE_BYTES / 1024 / 1024),
        mem.decoded_value_mib,
    )?;
    let shared_ann_mib = resolver.optional_usize_in(
        "S3SEARCH_ANN_QUERY_WORKSPACE_MEMORY_MIB",
        1..=(crate::query::snapshot::MAX_ANN_QUERY_WORKSPACE_BYTES / 1024 / 1024),
        mem.ann_query_workspace_mib,
    )?;
    configured_engine_resolved(
        resolver,
        metadata,
        store,
        metrics,
        protected,
        cpu,
        cpu_tasks,
        shared_decoded_value_mib,
        shared_ann_mib,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn configured_engine_with_decoded_values(
    metadata: Arc<ObjectMetadata>,
    store: Arc<ObjectStoreBlob>,
    metrics: Arc<Metrics>,
    protected: bool,
    cpu: Arc<Semaphore>,
    cpu_tasks: usize,
    shared_decoded_value_mib: Option<usize>,
    shared_ann_mib: Option<usize>,
) -> Result<Engine> {
    configured_engine_resolved(
        &ConfigResolver::new(None, &ProcessEnv),
        metadata,
        store,
        metrics,
        protected,
        cpu,
        cpu_tasks,
        shared_decoded_value_mib,
        shared_ann_mib,
    )
}

#[allow(clippy::too_many_arguments)]
fn configured_engine_resolved<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    metadata: Arc<ObjectMetadata>,
    store: Arc<ObjectStoreBlob>,
    metrics: Arc<Metrics>,
    protected: bool,
    cpu: Arc<Semaphore>,
    cpu_tasks: usize,
    shared_decoded_value_mib: Option<usize>,
    shared_ann_mib: Option<usize>,
) -> Result<Engine> {
    let cfg = resolver.config();
    let wal_mib = crate::query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES / 1024 / 1024;
    let compact_mib = crate::query::snapshot::DEFAULT_COMPACT_WORKSPACE_BYTES / 1024 / 1024;
    let scratch_mib = crate::query::snapshot::DEFAULT_CENTROID_PAGE_SCRATCH_BYTES / 1024 / 1024;
    let decoded_page_mib =
        crate::query::snapshot::DEFAULT_DECODED_CENTROID_PAGE_BYTES / 1024 / 1024;

    let engine_limits = resolver.resolve_engine_limits(cpu_tasks)?;
    let worker_threads_opt = resolve_worker_threads_with_resolver(resolver)?;
    let hardware_profile = crate::resource_policy::HardwareProfile {
        cpu_cores: worker_threads_opt.unwrap_or(cpu_tasks),
        background_ops_limit: engine_limits.background_operations,
        max_io_concurrency: cfg.http.max_requests,
        ..crate::resource_policy::HardwareProfile::default()
    };
    let mut engine = Engine::with_limits_and_metrics(metadata, store, engine_limits, metrics)?
        .with_resource_policy(crate::resource_policy::ResourcePolicy::from_hardware(
            hardware_profile,
        ))
        .with_shared_cpu(cpu);
    if let Some(worker_threads) = worker_threads_opt {
        engine = engine.with_cpu_soft_parallelism(worker_threads);
    }
    if cpu_tasks >= 2 {
        engine = engine.with_background_cpu_budget(Arc::new(Semaphore::new(1.max(cpu_tasks / 4))));
    }
    engine = engine
        .with_retirement_delete_batch(resolver.usize_in(
            "S3SEARCH_RETIREMENT_DELETE_BATCH",
            1..=64,
            cfg.wal.retirement_delete_batch,
        )?)
        .with_retirement_delete_concurrency(8)
        .with_publication_writer_schema(true)
        .with_wal_ticket_priority(true)
        .with_checkpoint_failure_recovery(
            resolver.flag("S3SEARCH_RECOVER_CHECKPOINT_FAILURE_RECORD", false)?,
        )
        .with_unconfirmed_checkpoint_recovery(
            resolver.flag("S3SEARCH_RECONCILE_UNCONFIRMED_CHECKPOINT", false)?,
        )
        .with_checkpoint_page_budget(
            resolver.usize_in(
                "S3SEARCH_BUILD_PAGE_MEMORY_MIB",
                1..=(crate::checkpoint::MAX_PAGE_BUDGET_BYTES / 1024 / 1024) as usize,
                cfg.memory.build_page_mib,
            )? as u64
                * 1024
                * 1024,
        )?
        .with_centroid_training_budget(
            resolver.usize_in(
                "S3SEARCH_BUILD_CENTROID_TRAINING_MEMORY_MIB",
                1..=(crate::checkpoint::MAX_TRAINING_BUDGET_BYTES / 1024 / 1024) as usize,
                cfg.memory.build_centroid_training_mib,
            )? as u64
                * 1024
                * 1024,
        )?
        .with_decoded_wal_batch_budget(wal_mib as u64 * 1024 * 1024)?
        .with_compact_workspace_budget(compact_mib as u64 * 1024 * 1024)?;

    let idx = &cfg.indexing;
    let scaled_probe_cap = resolver.usize_in(
        "S3SEARCH_SCALED_CENTROID_PROBE_CAP",
        s3v_index::MAX_CLUSTERS..=s3v_format::layout::MAX_SCALED_FLAT_CLUSTERS,
        idx.scaled_centroid_probe_cap,
    )?;
    let probes = resolver.usize_in(
        "S3SEARCH_CENTROID_PROBES",
        0..=scaled_probe_cap,
        idx.centroid_probes,
    )?;
    let filtered_route = filtered_query_route_from(
        resolver
            .optional("S3SEARCH_FILTERED_QUERY_ROUTE", None)?
            .as_deref(),
    )?;
    let compact_encoding = resolve_compact_encoding(resolver)?;
    let vector_only = resolver.flag(
        "S3SEARCH_VECTOR_ONLY_CHECKPOINTS",
        idx.vector_only_checkpoints,
    )?;
    let hierarchical_ivf = resolver.flag("S3SEARCH_HIERARCHICAL_IVF", idx.hierarchical_ivf)?;
    let tree_manifest =
        resolver.flag("S3SEARCH_TREE_MANIFEST", idx.tree_manifest)? || hierarchical_ivf;
    if tree_manifest && !vector_only {
        return Err(Error::Invalid(
            "S3SEARCH_TREE_MANIFEST requires S3SEARCH_VECTOR_ONLY_CHECKPOINTS".into(),
        ));
    }
    let hierarchical_l0_probes = resolver.usize_in(
        "S3SEARCH_HIERARCHICAL_L0_PROBES",
        1..=64,
        idx.hierarchical_l0_probes,
    )?;
    let max_l1_delta_segments = resolver.usize_in(
        "S3SEARCH_MAX_L1_DELTA_SEGMENTS",
        0..=s3v_format::layout::MAX_L1_DELTA_SEGMENTS,
        idx.max_l1_delta_segments,
    )?;
    let allow_text_delta_segments = resolver.flag("S3SEARCH_TEXT_DELTA_SEGMENTS", false)?;
    let checkpoint_spill_dir = resolver.optional_os(
        "S3SEARCH_CHECKPOINT_SPILL_DIR",
        idx.checkpoint_spill_dir.as_deref(),
    );
    if let Some(dir) = &checkpoint_spill_dir
        && dir.as_os_str().is_empty()
    {
        return Err(Error::Invalid(
            "S3SEARCH_CHECKPOINT_SPILL_DIR must not be empty".into(),
        ));
    }
    let build_centroids = resolver.flag(
        "S3SEARCH_BUILD_CENTROID_BLOCKS",
        idx.build_centroid_blocks.unwrap_or(probes > 0),
    )?;
    let scaled_flat = resolver.flag("S3SEARCH_SCALED_FLAT_CENTROIDS", idx.scaled_flat_centroids)?;
    if hierarchical_ivf && scaled_flat {
        return Err(Error::Invalid(
            "S3SEARCH_HIERARCHICAL_IVF cannot be combined with S3SEARCH_SCALED_FLAT_CENTROIDS"
                .into(),
        ));
    }
    if hierarchical_ivf
        && (!vector_only
            || !build_centroids
            || matches!(compact_encoding, Some(CompactEncoding::OneBit)))
    {
        return Err(Error::Invalid(
            "S3SEARCH_HIERARCHICAL_IVF requires vector-only centroid builds with compact_candidates none, int8, rabitq, exrabitq2 or exrabitq4"
                .into(),
        ));
    }
    if scaled_flat
        && (!vector_only
            || !build_centroids
            || matches!(
                compact_encoding,
                Some(
                    CompactEncoding::OneBit
                        | CompactEncoding::RaBitQ
                        | CompactEncoding::ExRaBitQ2
                        | CompactEncoding::ExRaBitQ4
                )
            ))
    {
        return Err(Error::Invalid(
            "S3SEARCH_SCALED_FLAT_CENTROIDS requires vector-only centroid builds with compact_candidates none or int8"
                .into(),
        ));
    }
    if compact_encoding.is_some() && (!vector_only || !build_centroids || !protected) {
        return Err(Error::Invalid(
            "compact candidates require encrypted vector-only centroid checkpoints".into(),
        ));
    }
    let local_rerank = resolver.flag("S3SEARCH_CENTROID_LOCAL_RERANK", false)?;
    let columnar_rerank =
        resolve_columnar_rerank(resolver, hierarchical_ivf, local_rerank, compact_encoding)?;
    let packed = resolver.flag("S3SEARCH_PACK_CANDIDATE_POSTINGS", false)?;
    let selective = resolver.flag("S3SEARCH_SELECTIVE_CANDIDATE_BUNDLES", false)?;
    if local_rerank && compact_encoding.is_none()
        || packed
            && (scaled_flat || !local_rerank || compact_encoding != Some(CompactEncoding::Int8))
        || selective && !packed
    {
        return Err(Error::Invalid(
            "incompatible compact candidate layout options".into(),
        ));
    }
    let rerank =
        resolver.optional_usize_in("S3SEARCH_COMPACT_RERANK", 1..=4096, idx.compact_rerank)?;
    let bundle_profile = packed.then_some(if selective {
        BundleProfile::Selective
    } else {
        BundleProfile::Standard
    });
    engine = engine
        .with_scaled_centroid_probe_cap(scaled_probe_cap)?
        .with_filtered_query_route(filtered_route)
        .with_straggler_hedge_config(resolver.resolve_straggler_hedge_config()?)
        .with_compaction_worker_claims(resolver.flag("S3SEARCH_COMPACTION_WORKER_CLAIMS", false)?)
        .with_vector_only_checkpoints(vector_only)
        .with_tree_manifest(tree_manifest)
        .with_hierarchical_l0_probes(hierarchical_l0_probes)?
        .with_max_l1_delta_segments(max_l1_delta_segments)?
        .with_text_delta_segments(allow_text_delta_segments)
        .with_centroid_blocks(build_centroids)
        .with_reusable_checkpoint_pages(false)
        .with_compact_candidates(compact_encoding, rerank, local_rerank, bundle_profile)
        .with_columnar_rerank(columnar_rerank);
    let scaled_posting_reuse =
        resolver.flag("S3SEARCH_SCALED_POSTING_REUSE", idx.scaled_posting_reuse)?;
    if scaled_posting_reuse && (!scaled_flat || compact_encoding.is_some()) {
        return Err(Error::Invalid(
            "scaled posting reuse requires full-precision scaled flat checkpoints".into(),
        ));
    }
    if let Some(spill_dir) = checkpoint_spill_dir {
        engine = engine.with_checkpoint_spill_dir(spill_dir);
    }
    if hierarchical_ivf {
        engine = engine.with_hierarchical_ivf(Default::default())?;
    }
    if scaled_flat {
        engine = engine
            .with_scaled_flat_centroids(Default::default())?
            .with_scaled_posting_reuse(scaled_posting_reuse);
    }
    let cache = &cfg.cache;
    let prewarm_on_publish =
        resolver.flag("S3SEARCH_PREWARM_ON_PUBLISH", cache.prewarm_on_publish)?;
    let protected_ram_cache = resolver.flag("S3SEARCH_PROTECTED_RAM_CACHE", cache.ram_enabled)?;
    let use_ram_cache = !protected || protected_ram_cache;
    let reuse_replay = resolver.flag(
        "S3SEARCH_ANN_REPLAY_CACHE",
        idx.ann_replay_cache.unwrap_or(use_ram_cache),
    )?;
    if !use_ram_cache && reuse_replay {
        return Err(Error::Invalid(
            "persistent ANN replay caching requires plaintext storage".into(),
        ));
    }
    if let Some(lexical_dir) =
        configured_lexical_cache_dir_with_resolver(resolver, protected, protected_ram_cache)?
    {
        engine = engine.with_lexical_cache_dir(lexical_dir);
    }
    let verified_wal_mode = resolver.optional("S3SEARCH_VERIFIED_WAL_DECODE_REUSE", None)?;
    let verified_reuse = verified_wal_reuse_enabled(verified_wal_mode.as_deref(), use_ram_cache)?;
    let checkpoint_cache_mib = if use_ram_cache || verified_reuse {
        resolver.usize_in(
            "S3SEARCH_CHECKPOINT_CACHE_MIB",
            0..=crate::config::server::MAX_CHECKPOINT_CACHE_MIB,
            cache.checkpoint_mib,
        )?
    } else {
        0
    };
    let per_tenant_cache_mib = resolver.usize_in(
        "S3SEARCH_PER_TENANT_CACHE_MIB",
        0..=crate::config::server::MAX_CHECKPOINT_CACHE_MIB,
        cache.per_tenant_mib,
    )?;
    let protected_ann_reads = resolver.optional("S3SEARCH_PROTECTED_ANN_READS", None)?;
    let share_checkpoint_loads = resolver.optional(
        "S3SEARCH_SHARE_CHECKPOINT_LOADS",
        cache.share_checkpoint_loads.as_deref(),
    )?;
    engine = configure_serving_reader_cache_with_options(
        engine,
        &ReaderCacheOptions {
            protected,
            protected_ram_cache,
            probes,
            reuse_replay,
            verified_reuse,
            cache_bytes: checkpoint_cache_mib * 1024 * 1024,
            per_tenant_cache_mib,
            protected_ann_reads: protected_ann_reads.as_deref(),
            share_checkpoint_loads: share_checkpoint_loads.as_deref(),
        },
    )?;
    let scoring_cpu_wait = Duration::from_millis(resolver.usize_in(
        "S3SEARCH_CENTROID_SCORING_CPU_WAIT_MS",
        0..=MAX_ADMITTED_WAIT_MS,
        DEFAULT_ADMITTED_WAIT_MS,
    )? as u64);
    let wal_fetch_width = resolver.usize_in("S3SEARCH_WAL_FETCH_WIDTH", 1..=4, 2)?;
    engine = engine
        .with_publication_base_reuse()
        .with_prewarm_on_publish(prewarm_on_publish);
    if use_ram_cache || probes != 0 || (verified_reuse && checkpoint_cache_mib != 0) {
        engine = engine
            .with_centroid_scoring_cpu_wait(scoring_cpu_wait)?
            .with_wal_read_sharing()?;
        engine.enable_newest_first_keys();
        if use_ram_cache && checkpoint_cache_mib != 0 {
            engine.enable_wal_key_summaries();
        }
    }
    engine = engine.with_centroid_page_scratch_budget(scratch_mib * 1024 * 1024)?;
    engine = engine.with_decoded_centroid_page_budget(decoded_page_mib * 1024 * 1024)?;
    if let Some(capacity_mib) = shared_decoded_value_mib {
        engine = engine.with_shared_decoded_value_budget(capacity_mib * 1024 * 1024)?;
    }
    if let Some(capacity_mib) = shared_ann_mib {
        engine = engine.with_shared_ann_query_workspace_budget(capacity_mib * 1024 * 1024)?;
    }
    engine = engine.with_materialized_read_cpu_wait(Duration::from_millis(resolver.usize_in(
        "S3SEARCH_MATERIALIZED_READ_CPU_WAIT_MS",
        0..=MAX_ADMITTED_WAIT_MS,
        DEFAULT_ADMITTED_WAIT_MS,
    )? as u64));
    engine = engine.with_snapshot_pending_wait(Duration::from_millis(resolver.usize_in(
        "S3SEARCH_SNAPSHOT_PENDING_WAIT_MS",
        0..=MAX_ADMITTED_WAIT_MS,
        DEFAULT_ADMITTED_WAIT_MS,
    )? as u64));
    engine.with_wal_fetch_width(wal_fetch_width)
}

pub(super) fn verified_wal_reuse_enabled(mode: Option<&str>, use_ram_cache: bool) -> Result<bool> {
    match mode {
        None | Some("0") => Ok(false),
        Some("cached") => Ok(use_ram_cache),
        Some("1") => Ok(true),
        Some(_) => Err(Error::Invalid(
            "S3SEARCH_VERIFIED_WAL_DECODE_REUSE must be 0, cached or 1".into(),
        )),
    }
}

pub(super) struct ReaderCacheOptions<'a> {
    pub(super) protected: bool,
    pub(super) protected_ram_cache: bool,
    pub(super) probes: usize,
    pub(super) reuse_replay: bool,
    pub(super) verified_reuse: bool,
    pub(super) cache_bytes: usize,
    pub(super) per_tenant_cache_mib: usize,
    pub(super) protected_ann_reads: Option<&'a str>,
    pub(super) share_checkpoint_loads: Option<&'a str>,
}

#[cfg(test)]
pub(super) fn configure_serving_reader_cache(
    engine: Engine,
    protected: bool,
    probes: usize,
    reuse_replay: bool,
    verified_reuse: bool,
    cache_bytes: usize,
) -> Result<Engine> {
    let protected_ann_reads = optional("S3SEARCH_PROTECTED_ANN_READS")?;
    let share_checkpoint_loads = optional("S3SEARCH_SHARE_CHECKPOINT_LOADS")?;
    configure_serving_reader_cache_with_options(
        engine,
        &ReaderCacheOptions {
            protected,
            protected_ram_cache: false,
            probes,
            reuse_replay,
            verified_reuse,
            cache_bytes,
            per_tenant_cache_mib: 0,
            protected_ann_reads: protected_ann_reads.as_deref(),
            share_checkpoint_loads: share_checkpoint_loads.as_deref(),
        },
    )
}

fn parse_protected_ann_reads(raw: Option<&str>, default: usize) -> Result<usize> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let parsed = raw
        .parse::<usize>()
        .map_err(|_| Error::Invalid("S3SEARCH_PROTECTED_ANN_READS must be 4..=128".into()))?;
    if !(4..=128).contains(&parsed) {
        return Err(Error::Invalid(
            "S3SEARCH_PROTECTED_ANN_READS must be 4..=128".into(),
        ));
    }
    Ok(parsed)
}

pub(super) fn configure_serving_reader_cache_with_options(
    mut engine: Engine,
    options: &ReaderCacheOptions<'_>,
) -> Result<Engine> {
    let use_ram_cache = !options.protected || options.protected_ram_cache;
    if !use_ram_cache && options.reuse_replay {
        return Err(Error::Invalid(
            "persistent ANN replay caching requires plaintext storage".into(),
        ));
    }
    if !use_ram_cache {
        let default_window = (engine.cpu_tasks() / 2).clamp(4, 16);
        let window = parse_protected_ann_reads(options.protected_ann_reads, default_window)?;
        let directory_budget = if options.verified_reuse {
            options.cache_bytes
        } else {
            0
        };
        if options.probes != 0 || directory_budget != 0 {
            engine = engine.with_uncached_reader(options.probes, window, directory_budget);
            if window > 8 {
                engine = engine.with_protected_ann_reads(window);
            }
        }
    } else {
        let default_ann_reads = (engine.cpu_tasks() * 2).clamp(8, 64);
        let ann_reads = parse_protected_ann_reads(options.protected_ann_reads, default_ann_reads)?;
        engine = engine
            .with_checkpoint_cache_policy(options.cache_bytes, options.reuse_replay)
            .with_centroid_probes(options.probes)
            .with_protected_ann_reads(ann_reads);
        if options.reuse_replay && options.cache_bytes != 0 {
            engine.enable_append_replay();
        }
        if options.verified_reuse && options.cache_bytes != 0 {
            engine = engine
                .with_verified_wal_decode_reuse()?
                .with_verified_wal_decode_flights_with_participants(256)?;
        }
        engine = match options.share_checkpoint_loads {
            None | Some("manifest") => engine.with_shared_checkpoint_loads(false),
            Some("0") => engine,
            Some("1") => engine.with_shared_checkpoint_loads(true),
            _ => {
                return Err(Error::Invalid(
                    "S3SEARCH_SHARE_CHECKPOINT_LOADS must be 0, 1 or manifest".into(),
                ));
            }
        };
        if options.cache_bytes > 0 {
            let per_tenant_bytes = if options.per_tenant_cache_mib > 0 {
                Some(options.per_tenant_cache_mib * 1024 * 1024)
            } else if options.protected {
                Some(
                    (options.cache_bytes / 2)
                        .max(16 * 1024 * 1024)
                        .min(options.cache_bytes),
                )
            } else {
                None
            };
            if let Some(bytes) = per_tenant_bytes {
                engine = engine.with_per_tenant_cache_budget(bytes);
            }
        }
    }
    Ok(engine)
}

pub(super) fn readiness_with_resolver<E: EnvLookup>(
    resolver: &ConfigResolver<'_, E>,
    store: Arc<ObjectStoreBlob>,
) -> Result<Option<Readiness>> {
    let Some(key) = resolver
        .optional(
            "S3SEARCH_READINESS_OBJECT",
            resolver.config().storage.readiness_object.as_deref(),
        )?
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    if !key.starts_with("health/") || key.len() == "health/".len() {
        return Err(Error::Invalid(
            "readiness object must be under health/".into(),
        ));
    }
    let key = object_store::path::Path::parse(key)
        .map_err(|_| Error::Invalid("invalid readiness object key".into()))?;
    Ok(Some(Arc::new(move || {
        let (store, key) = (store.clone(), key.clone());
        Box::pin(async move { store.probe(&key).await })
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn bucket_pool_and_global_tree_probes_resolve_with_single_bucket_fallback() {
        let empty = BTreeMap::<String, String>::new();
        let single_env = BTreeMap::from([("S3SEARCH_BUCKET".into(), "solo-bucket".into())]);
        let resolver = ConfigResolver::new(None, &single_env);
        assert_eq!(resolve_bucket_pool(&resolver).unwrap(), vec!["solo-bucket"]);
        assert_eq!(resolve_global_tree_shard_probes(&resolver).unwrap(), 8);

        let pool_env = BTreeMap::from([
            ("S3SEARCH_BUCKET".into(), "ignored-single".into()),
            ("S3SEARCH_BUCKET_POOL".into(), "b-0, b-1, b-2, b-3".into()),
            ("S3SEARCH_GLOBAL_TREE_SHARD_PROBES".into(), "16".into()),
        ]);
        let pool_resolver = ConfigResolver::new(None, &pool_env);
        assert_eq!(
            resolve_bucket_pool(&pool_resolver).unwrap(),
            vec!["b-0", "b-1", "b-2", "b-3"]
        );
        assert_eq!(
            resolve_global_tree_shard_probes(&pool_resolver).unwrap(),
            16
        );

        let dup_env = BTreeMap::from([("S3SEARCH_BUCKET_POOL".into(), "b-0,b-0".into())]);
        assert!(matches!(
            resolve_bucket_pool(&ConfigResolver::new(None, &dup_env)),
            Err(Error::Invalid(_))
        ));

        let empty_elem = BTreeMap::from([("S3SEARCH_BUCKET_POOL".into(), "b-0,".into())]);
        assert!(matches!(
            resolve_bucket_pool(&ConfigResolver::new(None, &empty_elem)),
            Err(Error::Invalid(_))
        ));

        let missing_env = ConfigResolver::new(None, &empty);
        assert!(matches!(
            resolve_bucket_pool(&missing_env),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn resolve_immutable_io_budget_honors_env_and_validates_bounds() {
        let empty = BTreeMap::<String, String>::new();
        let default_budget =
            resolve_immutable_io_budget(&ConfigResolver::new(None, &empty)).unwrap();
        assert_eq!(default_budget.capacity(), (8, 16));

        let env_48 = BTreeMap::from([("S3SEARCH_MAX_IMMUTABLE_IO".into(), "48".into())]);
        let configured = resolve_immutable_io_budget(&ConfigResolver::new(None, &env_48)).unwrap();
        assert_eq!(configured.capacity(), (48, 96));

        for invalid in ["0", "257", "not-a-number"] {
            let bad_env = BTreeMap::from([("S3SEARCH_MAX_IMMUTABLE_IO".into(), invalid.into())]);
            assert!(
                matches!(
                    resolve_immutable_io_budget(&ConfigResolver::new(None, &bad_env)),
                    Err(Error::Invalid(_))
                ),
                "expected Error::Invalid for S3SEARCH_MAX_IMMUTABLE_IO={invalid}"
            );
        }
    }

    #[test]
    fn resolve_tenant_bucket_pools_with_file_validates_format_and_rejects_invalid() {
        use std::os::unix::fs::PermissionsExt;

        let dir =
            std::env::temp_dir().join(format!("s3search_pools_file_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("pools.json");
        std::fs::write(
            &file,
            br#"{"format_version":1,"tenants":{"acme":["acme-bucket-01","acme-bucket-02"]}}"#,
        )
        .unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();

        let env = BTreeMap::from([(
            "S3SEARCH_TENANT_BUCKET_POOLS_FILE".into(),
            file.display().to_string(),
        )]);
        let (pools, watched) =
            resolve_tenant_bucket_pools_with_file(&ConfigResolver::new(None, &env)).unwrap();
        assert_eq!(
            pools.get("acme").unwrap(),
            &vec!["acme-bucket-01".to_string(), "acme-bucket-02".to_string()]
        );
        assert_eq!(watched.unwrap().0, file);

        // Conflicting env + file fails closed.
        let conflict_env = BTreeMap::from([
            (
                "S3SEARCH_TENANT_BUCKET_POOLS".into(),
                "acme=acme-bucket-01".into(),
            ),
            (
                "S3SEARCH_TENANT_BUCKET_POOLS_FILE".into(),
                file.display().to_string(),
            ),
        ]);
        assert!(matches!(
            resolve_tenant_bucket_pools_with_file(&ConfigResolver::new(None, &conflict_env)),
            Err(Error::Invalid(_))
        ));

        // Unknown fields, bad format_version, duplicate buckets, and empty pools all fail closed.
        for bad in [
            br#"{"format_version":2,"tenants":{}}"#.as_slice(),
            br#"{"format_version":1,"tenants":{},"extra":true}"#.as_slice(),
            br#"{"format_version":1,"tenants":{"acme":[]}}"#.as_slice(),
            br#"{"format_version":1,"tenants":{"acme":["same-bkt","same-bkt"]}}"#.as_slice(),
            br#"{"format_version":1,"tenants":{"bad/tenant":["valid-bucket"]}}"#.as_slice(),
        ] {
            assert!(matches!(
                parse_tenant_bucket_pools_json(bad),
                Err(Error::Invalid(_))
            ));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn configure_serving_reader_cache_scales_default_ann_reads_with_cpu_tasks() {
        use crate::engine::{Engine, EngineLimits};
        use crate::metadata::memory::MemoryMetadata;
        use crate::storage::ObjectStoreBlob;
        use object_store::memory::InMemory;

        let make_engine = |cpu_tasks: usize| {
            Engine::with_limits(
                Arc::new(MemoryMetadata::default()),
                Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
                EngineLimits {
                    operations: cpu_tasks.max(4),
                    cpu_tasks,
                    background_operations: 1,
                },
            )
            .unwrap()
        };

        for (cpu_tasks, expected_ram, expected_uncached, expected_decode) in [
            (1usize, (8usize, 8usize), (4usize, 4usize), 1usize),
            (2, (8, 8), (4, 4), 1),
            (16, (32, 32), (8, 8), 8),
            (64, (64, 32), (16, 16), 16),
        ] {
            let ram_engine = configure_serving_reader_cache_with_options(
                make_engine(cpu_tasks),
                &ReaderCacheOptions {
                    protected: true,
                    protected_ram_cache: true,
                    probes: 16,
                    reuse_replay: false,
                    verified_reuse: false,
                    cache_bytes: 64 * 1024 * 1024,
                    per_tenant_cache_mib: 0,
                    protected_ann_reads: None,
                    share_checkpoint_loads: None,
                },
            )
            .unwrap();
            assert_eq!(
                ram_engine.protected_ann_read_permits(),
                Some(expected_ram),
                "RAM default ann_reads for cpu_tasks={cpu_tasks}"
            );
            assert_eq!(
                ram_engine.candidate_decode_limit(),
                Some(expected_decode),
                "RAM default candidate_decode_limit for cpu_tasks={cpu_tasks}"
            );

            let overridden_ann = configure_serving_reader_cache_with_options(
                make_engine(cpu_tasks),
                &ReaderCacheOptions {
                    protected: true,
                    protected_ram_cache: true,
                    probes: 16,
                    reuse_replay: false,
                    verified_reuse: false,
                    cache_bytes: 64 * 1024 * 1024,
                    per_tenant_cache_mib: 0,
                    protected_ann_reads: Some("64"),
                    share_checkpoint_loads: None,
                },
            )
            .unwrap();
            assert_eq!(
                overridden_ann.candidate_decode_limit(),
                Some(expected_decode),
                "ANN override must not inflate candidate_decode_limit for cpu_tasks={cpu_tasks}"
            );

            let uncached_engine = configure_serving_reader_cache_with_options(
                make_engine(cpu_tasks),
                &ReaderCacheOptions {
                    protected: true,
                    protected_ram_cache: false,
                    probes: 16,
                    reuse_replay: false,
                    verified_reuse: false,
                    cache_bytes: 0,
                    per_tenant_cache_mib: 0,
                    protected_ann_reads: None,
                    share_checkpoint_loads: None,
                },
            )
            .unwrap();
            assert_eq!(
                uncached_engine.protected_ann_read_permits(),
                Some(expected_uncached),
                "uncached default ann_reads for cpu_tasks={cpu_tasks}"
            );
            assert_eq!(
                uncached_engine.candidate_decode_limit(),
                Some(expected_decode),
                "uncached default candidate_decode_limit for cpu_tasks={cpu_tasks}"
            );
        }
    }

    #[tokio::test]
    async fn configured_engine_wires_straggler_hedge_config_from_server_config_and_env() {
        use object_store::memory::InMemory;
        use std::collections::BTreeMap;

        let store_inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let blob_store = Arc::new(ObjectStoreBlob::new(store_inner.clone()));
        let metadata = Arc::new(
            ObjectMetadata::new(store_inner, "wiring-hedge-test", None)
                .expect("valid object metadata"),
        );
        let cpu = Arc::new(Semaphore::new(4));

        // 1. Default config leaves straggler hedging disabled.
        let default_cfg = ServerConfig::default();
        let empty_env = BTreeMap::<String, String>::new();
        let default_engine = configured_engine_with_resolver(
            &ConfigResolver::new(Some(&default_cfg), &empty_env),
            metadata.clone(),
            blob_store.clone(),
            Arc::new(Metrics::default()),
            false,
            cpu.clone(),
            4,
        )
        .expect("default configured engine builds");
        assert!(
            !default_engine
                .straggler_hedge_policy()
                .is_some_and(|p| p.is_enabled()),
            "straggler hedging must be disabled by default"
        );

        // 2. JSON config enables straggler hedging on the production engine path.
        let enabled_cfg = ServerConfig::from_json_str(
            r#"{
                "indexing": {
                    "straggler_hedge": {
                        "enabled": true,
                        "min_hedge_delay_ms": 15,
                        "max_hedge_delay_ms": 40,
                        "max_hedges_per_request": 1,
                        "max_global_inflight_hedges": 4
                    }
                }
            }"#,
        )
        .expect("valid hedge server config");
        let cfg_engine = configured_engine_with_resolver(
            &ConfigResolver::new(Some(&enabled_cfg), &empty_env),
            metadata.clone(),
            blob_store.clone(),
            Arc::new(Metrics::default()),
            false,
            cpu.clone(),
            4,
        )
        .expect("configured engine builds with hedge config");
        let policy = cfg_engine
            .straggler_hedge_policy()
            .expect("straggler hedge policy attached");
        assert!(policy.is_enabled());
        assert_eq!(policy.max_hedges_per_request(), 1);
        assert_eq!(policy.current_hedge_delay(), Duration::from_millis(15));

        // 3. Explicit S3SEARCH_STRAGGLER_HEDGE_* env overrides config cleanly.
        let override_env = BTreeMap::from([
            ("S3SEARCH_STRAGGLER_HEDGE_ENABLED".into(), "0".into()),
            (
                "S3SEARCH_STRAGGLER_HEDGE_MAX_PER_REQUEST".into(),
                "3".into(),
            ),
        ]);
        let env_engine = configured_engine_with_resolver(
            &ConfigResolver::new(Some(&enabled_cfg), &override_env),
            metadata,
            blob_store,
            Arc::new(Metrics::default()),
            false,
            cpu,
            4,
        )
        .expect("env-overridden engine builds");
        let env_policy = env_engine
            .straggler_hedge_policy()
            .expect("straggler hedge policy attached");
        assert!(!env_policy.is_enabled());
        assert_eq!(env_policy.max_hedges_per_request(), 3);
    }
}
