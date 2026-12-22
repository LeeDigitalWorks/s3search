//! Versioned JSON runtime configuration (`ServerConfig`) and precedence resolution.
use super::MAX_PRIVATE_PROFILE_BYTES;
use crate::{
    Error, Result,
    api::{
        Api,
        group_commit::{DEFAULT_QUEUE_GROUP_BYTES, MAX_QUEUE_GROUP_BYTES},
        native::NativeApiLimits,
    },
    checkpoint::{
        DEFAULT_PAGE_BUDGET_BYTES, DEFAULT_TRAINING_BUDGET_BYTES, MAX_PAGE_BUDGET_BYTES,
        MAX_TRAINING_BUDGET_BYTES,
    },
    crypto::MAX_ENVELOPE_OPERATIONS,
    engine::{EngineLimits, MAX_EVENTUAL_MAX_STALENESS_MS, MIN_EVENTUAL_MAX_STALENESS_MS},
    http::HttpLimits,
    query::snapshot::{MAX_ANN_QUERY_WORKSPACE_BYTES, MAX_DECODED_VALUE_BYTES},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    borrow::Cow,
    collections::BTreeMap,
    ffi::OsString,
    fs::OpenOptions,
    io::Read,
    net::{Ipv4Addr, Ipv6Addr, SocketAddr},
    ops::RangeInclusive,
    path::{Path, PathBuf},
    time::Duration,
};
use url::{Host, Url};

/// Validated standalone `LocalAdmission` + WFQ settings resolved from env vars.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalAdmissionSettings {
    pub per_credential_concurrency: Option<u32>,
    pub wfq: crate::admission::WfqConfig,
    pub policy: crate::admission::LocalStaticPolicyConfig,
}

/// Supported `ServerConfig.format_version`.
pub const SERVER_CONFIG_FORMAT_VERSION: u32 = 1;
/// Maximum number of layered JSON config files combined at startup.
pub const MAX_CONFIG_LAYERS: usize = 16;

pub(crate) const DEFAULT_CENTROID_PROBES: usize = 22;
pub(crate) const DEFAULT_HIERARCHICAL_L0_PROBES: usize = 4;
pub(crate) const MIN_HIERARCHICAL_L0_PROBES: usize = 1;
pub(crate) const MAX_HIERARCHICAL_L0_PROBES: usize = 64;
pub(crate) const DEFAULT_MAX_L1_DELTA_SEGMENTS: usize = 8;
pub(crate) const DEFAULT_INDEX_SHARDS: usize = 1;
pub(crate) const DEFAULT_GLOBAL_TREE_SHARD_PROBES: usize = 8;
pub(crate) const DEFAULT_CONDITIONAL_OPERATIONS: usize = 64;
pub(crate) const DEFAULT_DIRECTORY_INDEX_INTERVAL_SECONDS: usize = 5;
const DEFAULT_DISK_CACHE_MIB: usize = 256;
const MAX_DISK_CACHE_MIB: usize = 1_048_576;
pub const MAX_CHECKPOINT_CACHE_MIB: usize = 65_536;
pub const MAX_DISK_CACHE_CONCURRENCY: usize = 128;
const DEFAULT_METERING_FLUSH_INTERVAL_MS: u64 = 1_000;
const MIN_METERING_FLUSH_INTERVAL_MS: u64 = 100;
const MAX_METERING_FLUSH_INTERVAL_MS: u64 = 60_000;
const DEFAULT_METERING_BATCH_SIZE: usize = 64;
const MAX_METERING_BATCH_SIZE: usize = 4_096;
const DEFAULT_METERING_QUEUE_CAPACITY: usize = 1_024;
const MAX_METERING_QUEUE_CAPACITY: usize = 65_536;
const STRAGGLER_HEDGE_MIN_DELAY_MS_RANGE: RangeInclusive<u64> = 1..=5_000;
const STRAGGLER_HEDGE_MAX_DELAY_MS_RANGE: RangeInclusive<u64> = 1..=30_000;
const STRAGGLER_HEDGE_EWMA_MULTIPLIER_BPS_RANGE: RangeInclusive<u32> = 10_000..=200_000;
const STRAGGLER_HEDGE_EWMA_HALF_LIFE_MS_RANGE: RangeInclusive<u64> = 100..=60_000;
const STRAGGLER_HEDGE_MAX_PER_REQUEST_RANGE: RangeInclusive<usize> = 1..=16;
const STRAGGLER_HEDGE_MAX_GLOBAL_INFLIGHT_RANGE: RangeInclusive<usize> = 1..=256;
const STRAGGLER_HEDGE_MAX_QUEUE_DELAY_MS_RANGE: RangeInclusive<u64> = 0..=1_000;
const STRAGGLER_HEDGE_MIN_HEADROOM_PCT_RANGE: RangeInclusive<usize> = 0..=100;

/// Versioned runtime configuration loaded from JSON (`--config` or `S3SEARCH_CONFIG_FILE`).
///
/// Precedence at startup is `compiled V1 defaults < ServerConfig < explicit S3SEARCH_* env vars`.
/// Inline credentials and secret files are intentionally excluded and rejected via
/// `#[serde(deny_unknown_fields)]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    pub format_version: u32,
    pub server: ServerSection,
    pub storage: StorageSection,
    pub http: HttpSection,
    pub native_api: NativeApiSection,
    pub engine: EngineSection,
    pub memory: MemorySection,
    pub cache: CacheSection,
    pub wal: WalSection,
    pub group_commit: GroupCommitSection,
    pub maintenance: MaintenanceSection,
    pub indexing: IndexingSection,
    pub metering: MeteringSection,
    pub observability: ObservabilitySection,
    pub diagnostics: DiagnosticsSection,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            format_version: SERVER_CONFIG_FORMAT_VERSION,
            server: ServerSection::default(),
            storage: StorageSection::default(),
            http: HttpSection::default(),
            native_api: NativeApiSection::default(),
            engine: EngineSection::default(),
            memory: MemorySection::default(),
            cache: CacheSection::default(),
            wal: WalSection::default(),
            group_commit: GroupCommitSection::default(),
            maintenance: MaintenanceSection::default(),
            indexing: IndexingSection::default(),
            metering: MeteringSection::default(),
            observability: ObservabilitySection::default(),
            diagnostics: DiagnosticsSection::default(),
        }
    }
}

/// Sanitized validation summary emitted by `validate-config`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ServerConfigSummary<'a> {
    pub valid: bool,
    pub format_version: u32,
    pub warnings: Vec<String>,
    pub config: &'a ServerConfig,
}

/// Recursively merges JSON `overlay` onto `base` (objects merge keys; arrays and scalars replace).
pub fn deep_merge_json(base: &mut Value, overlay: Value) {
    match (base, overlay) {
        (Value::Object(dst), Value::Object(src)) => {
            for (key, value) in src {
                if let Some(existing) = dst.get_mut(&key) {
                    deep_merge_json(existing, value);
                } else {
                    dst.insert(key, value);
                }
            }
        }
        (dst, src) => *dst = src,
    }
}

fn parse_config_layer(json: &str, source_label: &str) -> Result<Value> {
    if json.len() > MAX_PRIVATE_PROFILE_BYTES {
        return Err(Error::Invalid(format!(
            "server config {source_label} exceeds {MAX_PRIVATE_PROFILE_BYTES} bytes"
        )));
    }
    let value: Value = serde_json::from_str(json).map_err(|err| {
        Error::Invalid(format!(
            "invalid server config JSON ({source_label}): {err}"
        ))
    })?;
    let Some(obj) = value.as_object() else {
        return Err(Error::Invalid(format!(
            "server config {source_label} top-level JSON value must be an object"
        )));
    };
    if let Some(version) = obj.get("format_version") {
        let Some(v) = version.as_u64() else {
            return Err(Error::Invalid(format!(
                "server config {source_label} format_version must be integer {SERVER_CONFIG_FORMAT_VERSION}"
            )));
        };
        if v != u64::from(SERVER_CONFIG_FORMAT_VERSION) {
            return Err(Error::Invalid(format!(
                "unsupported server config format_version {v} in {source_label} (expected {SERVER_CONFIG_FORMAT_VERSION})"
            )));
        }
    }
    Ok(value)
}

impl ServerConfig {
    /// Reads, parses, and validates a [`ServerConfig`] file bounded to [`MAX_PRIVATE_PROFILE_BYTES`].
    pub fn load_from_path(path: &Path) -> Result<Self> {
        Self::load_from_paths(&[path.to_path_buf()])
    }

    /// Reads, deep-merges left-to-right (e.g. `base` -> `values_prod` -> `values_<region>`),
    /// and validates up to [`MAX_CONFIG_LAYERS`] JSON config files.
    pub fn load_from_paths(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(Error::Invalid(
                "at least one server config file path is required".into(),
            ));
        }
        if paths.len() > MAX_CONFIG_LAYERS {
            return Err(Error::Invalid(format!(
                "server config supports at most {MAX_CONFIG_LAYERS} layers"
            )));
        }
        let mut merged = Value::Object(Default::default());
        for path in paths {
            let invalid = |reason: &str| {
                Error::Invalid(format!(
                    "failed to read server config {}: {reason}",
                    path.display()
                ))
            };
            let mut options = OpenOptions::new();
            options.read(true);
            let file = options
                .open(path)
                .map_err(|err| invalid(&err.to_string()))?;
            let metadata = file.metadata().map_err(|err| invalid(&err.to_string()))?;
            if !metadata.is_file() {
                return Err(invalid("must be a regular file"));
            }
            let mut bytes = Vec::new();
            file.take(MAX_PRIVATE_PROFILE_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
                .map_err(|err| invalid(&err.to_string()))?;
            if bytes.len() > MAX_PRIVATE_PROFILE_BYTES {
                return Err(Error::Invalid(format!(
                    "server config {} exceeds {} bytes",
                    path.display(),
                    MAX_PRIVATE_PROFILE_BYTES
                )));
            }
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| Error::Invalid("server config must be valid UTF-8 JSON".into()))?;
            let layer = parse_config_layer(text, &path.display().to_string())?;
            deep_merge_json(&mut merged, layer);
        }
        let config: Self = serde_json::from_value(merged)
            .map_err(|err| Error::Invalid(format!("invalid merged server config JSON: {err}")))?;
        config.validate()?;
        Ok(config)
    }

    /// Deep-merges JSON layers left-to-right and validates the resulting [`ServerConfig`].
    pub fn from_json_layers(layers: &[&str]) -> Result<Self> {
        if layers.is_empty() {
            return Err(Error::Invalid(
                "at least one server config JSON layer is required".into(),
            ));
        }
        if layers.len() > MAX_CONFIG_LAYERS {
            return Err(Error::Invalid(format!(
                "server config supports at most {MAX_CONFIG_LAYERS} layers"
            )));
        }
        let mut merged = Value::Object(Default::default());
        for (idx, json) in layers.iter().enumerate() {
            let layer = parse_config_layer(json, &format!("layer[{idx}]"))?;
            deep_merge_json(&mut merged, layer);
        }
        let config: Self = serde_json::from_value(merged)
            .map_err(|err| Error::Invalid(format!("invalid server config JSON: {err}")))?;
        config.validate()?;
        Ok(config)
    }

    /// Parses and validates a [`ServerConfig`] from JSON text.
    pub fn from_json_str(json: &str) -> Result<Self> {
        Self::from_json_layers(&[json])
    }

    /// Validates version, field bounds, safety invariants, and cross-field rules.
    pub fn validate(&self) -> Result<()> {
        if self.format_version != SERVER_CONFIG_FORMAT_VERSION {
            return Err(Error::Invalid(format!(
                "unsupported server config format_version {} (expected {})",
                self.format_version, SERVER_CONFIG_FORMAT_VERSION
            )));
        }
        self.server.validate()?;
        self.storage.validate()?;
        self.http.validate()?;
        self.native_api.validate()?;
        self.engine.validate()?;
        self.memory.validate()?;
        self.cache.validate()?;
        self.wal.validate()?;
        self.group_commit.validate()?;
        self.maintenance.validate()?;
        self.indexing.validate()?;
        self.metering.validate()?;
        self.observability.validate()?;
        if self.cache.per_tenant_mib > 0
            && self.cache.checkpoint_mib > 0
            && self.cache.per_tenant_mib > self.cache.checkpoint_mib
        {
            return Err(Error::Invalid(
                "cache.per_tenant_mib must not exceed cache.checkpoint_mib".into(),
            ));
        }
        if self.cache.disk_mib > 0 && self.cache.disk_min_free_mib >= self.cache.disk_mib {
            return Err(Error::Invalid(
                "cache.disk_min_free_mib must be less than cache.disk_mib".into(),
            ));
        }
        if self.storage.readiness_object.is_some()
            && let Some(metrics_listen) = &self.server.metrics_listen
        {
            let addr = metrics_listen.parse::<SocketAddr>().map_err(|_| {
                Error::Invalid("server.metrics_listen must be a valid socket address".into())
            })?;
            if !addr.ip().is_loopback() {
                return Err(Error::Invalid(
                    "server.metrics_listen must use loopback when storage.readiness_object is set"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// Collects non-fatal operational warnings for risky cross-section ratios.
    pub fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.http.max_requests > self.engine.max_operations.saturating_mul(4) {
            warnings.push(
                "http.max_requests exceeds engine.max_operations * 4 and may increase admission queueing"
                    .into(),
            );
        }
        if self.storage.pool_max_idle_per_host == Some(0) {
            warnings.push(
                "storage.pool_max_idle_per_host is 0, disabling HTTP/TLS idle connection reuse"
                    .into(),
            );
        }
        warnings
    }

    /// Builds a sanitized summary view suitable for `validate-config` output.
    pub fn sanitized_summary(&self) -> ServerConfigSummary<'_> {
        ServerConfigSummary {
            valid: true,
            format_version: self.format_version,
            warnings: self.warnings(),
            config: self,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerSection {
    pub listen: Option<String>,
    pub metrics_listen: Option<String>,
    pub region: Option<String>,
    pub writer_owner: Option<String>,
    pub read_only: Option<bool>,
    pub policy_enforce: bool,
    #[serde(default)]
    pub worker_threads: Option<usize>,
}

impl ServerSection {
    fn validate(&self) -> Result<()> {
        if let Some(listen) = &self.listen {
            listen.parse::<SocketAddr>().map_err(|_| {
                Error::Invalid("server.listen must be a valid socket address".into())
            })?;
        }
        if let Some(metrics_listen) = &self.metrics_listen {
            metrics_listen.parse::<SocketAddr>().map_err(|_| {
                Error::Invalid("server.metrics_listen must be a valid socket address".into())
            })?;
        }
        validate_optional_non_empty("server.region", self.region.as_deref())?;
        if let Some(owner) = &self.writer_owner {
            crate::cell_placement::validate_base_writer_owner(owner)?;
        }
        if let Some(worker_threads) = self.worker_threads {
            validate_usize_range("server.worker_threads", worker_threads, 1..=256)?;
        }
        if self.policy_enforce {
            return Err(Error::Invalid(
                "legacy metadata, policy quota and grouped transaction settings must be removed"
                    .into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StorageSection {
    pub endpoint: Option<String>,
    pub bucket: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bucket_pool: Vec<String>,
    pub region: Option<String>,
    pub namespace: Option<String>,
    pub virtual_hosted: bool,
    pub local_http: bool,
    pub pool_max_idle_per_host: Option<usize>,
    pub pool_idle_timeout_ms: Option<u64>,
    pub directory_bucket: Option<String>,
    pub directory_prefix: Option<String>,
    pub readiness_object: Option<String>,
    pub immutable_get_hedge_ms: Option<u64>,
}

impl StorageSection {
    fn validate(&self) -> Result<()> {
        validate_optional_non_empty("storage.bucket", self.bucket.as_deref())?;
        let mut seen_buckets = std::collections::BTreeSet::new();
        for bucket in &self.bucket_pool {
            validate_optional_non_empty("storage.bucket_pool", Some(bucket.as_str()))?;
            let trimmed = bucket.trim();
            if trimmed != bucket || !seen_buckets.insert(trimmed) {
                return Err(Error::Invalid(
                    "storage.bucket_pool entries must be trimmed and distinct".into(),
                ));
            }
        }
        validate_optional_non_empty("storage.region", self.region.as_deref())?;
        validate_optional_non_empty("storage.namespace", self.namespace.as_deref())?;
        validate_optional_non_empty("storage.directory_bucket", self.directory_bucket.as_deref())?;
        validate_optional_non_empty("storage.directory_prefix", self.directory_prefix.as_deref())?;
        if let Some(endpoint) = &self.endpoint {
            let url = validate_http_url("storage.endpoint", endpoint, true)?;
            if self.local_http {
                if !is_loopback_host(&url) {
                    return Err(Error::Invalid(
                        "storage.local_http requires storage.endpoint host to be 127.0.0.1, localhost, or ::1".into(),
                    ));
                }
            } else if url.scheme() != "https" {
                return Err(Error::Invalid(
                    "storage.endpoint must use https when storage.local_http is false".into(),
                ));
            }
        }
        if let Some(max_idle) = self.pool_max_idle_per_host {
            validate_usize_range("storage.pool_max_idle_per_host", max_idle, 0..=1_024)?;
        }
        if let Some(idle_timeout) = self.pool_idle_timeout_ms {
            validate_u64_range(
                "storage.pool_idle_timeout_ms",
                idle_timeout,
                1..=u32::MAX as u64,
            )?;
        }
        if let Some(key) = &self.readiness_object {
            if !key.starts_with("health/") || key.len() == "health/".len() {
                return Err(Error::Invalid(
                    "readiness object must be under health/".into(),
                ));
            }
            object_store::path::Path::parse(key)
                .map_err(|_| Error::Invalid("invalid readiness object key".into()))?;
        }
        if let Some(delay_ms) = self.immutable_get_hedge_ms {
            validate_u64_range("storage.immutable_get_hedge_ms", delay_ms, 0..=5_000)?;
            if (1..=19).contains(&delay_ms) {
                return Err(Error::Invalid(
                    "storage.immutable_get_hedge_ms must be 0 or between 20 and 5000 ms".into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HttpSection {
    pub max_requests: usize,
    pub max_connections: usize,
    pub max_cold_requests: usize,
    pub max_waiting_queries: usize,
    pub reserved_vector_reads: usize,
}

impl Default for HttpSection {
    fn default() -> Self {
        let defaults = HttpLimits::default();
        Self {
            max_requests: defaults.requests,
            max_connections: defaults.connections,
            max_cold_requests: defaults.cold_requests,
            max_waiting_queries: defaults.waiting_queries,
            reserved_vector_reads: defaults.reserved_vector_reads,
        }
    }
}

impl HttpSection {
    fn validate(&self) -> Result<()> {
        validate_usize_range(
            "http.max_requests",
            self.max_requests,
            2..=HttpLimits::REQUEST_CAP,
        )?;
        validate_usize_range(
            "http.max_connections",
            self.max_connections,
            2..=HttpLimits::CONNECTION_CAP,
        )?;
        validate_usize_range(
            "http.max_cold_requests",
            self.max_cold_requests,
            1..=HttpLimits::REQUEST_CAP - 1,
        )?;
        validate_usize_range(
            "http.max_waiting_queries",
            self.max_waiting_queries,
            0..=HttpLimits::CONNECTION_CAP,
        )?;
        validate_usize_range(
            "http.reserved_vector_reads",
            self.reserved_vector_reads,
            0..=self.max_requests - 1,
        )?;
        HttpLimits {
            connections: self.max_connections,
            requests: self.max_requests,
            reserved_vector_reads: self.reserved_vector_reads,
            cold_requests: self.max_cold_requests,
            waiting_queries: self.max_waiting_queries,
        }
        .validate()?;
        Ok(())
    }
}

/// Self-hosted tunable operational limits for the Native HTTP and Agent Memory APIs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NativeApiSection {
    pub max_query_batch: usize,
    pub default_list_namespaces_limit: usize,
    pub max_list_namespaces_limit: usize,
    pub max_facet_fields: usize,
    pub max_facet_buckets_per_field: usize,
    pub max_memory_upsert: usize,
    pub max_memory_text_bytes: usize,
    pub max_pinned_limit: usize,
    pub default_pinned_limit: usize,
    pub default_episodic_top_k: usize,
    pub default_eventual_max_staleness_ms: u64,
}

impl Default for NativeApiSection {
    fn default() -> Self {
        let d = NativeApiLimits::default();
        Self {
            max_query_batch: d.max_query_batch,
            default_list_namespaces_limit: d.default_list_namespaces_limit,
            max_list_namespaces_limit: d.max_list_namespaces_limit,
            max_facet_fields: d.max_facet_fields,
            max_facet_buckets_per_field: d.max_facet_buckets_per_field,
            max_memory_upsert: d.max_memory_upsert,
            max_memory_text_bytes: d.max_memory_text_bytes,
            max_pinned_limit: d.max_pinned_limit,
            default_pinned_limit: d.default_pinned_limit,
            default_episodic_top_k: d.default_episodic_top_k,
            default_eventual_max_staleness_ms: d.default_eventual_max_staleness_ms,
        }
    }
}

impl NativeApiSection {
    pub fn to_limits(&self) -> NativeApiLimits {
        NativeApiLimits {
            max_query_batch: self.max_query_batch,
            default_list_namespaces_limit: self.default_list_namespaces_limit,
            max_list_namespaces_limit: self.max_list_namespaces_limit,
            max_facet_fields: self.max_facet_fields,
            max_facet_buckets_per_field: self.max_facet_buckets_per_field,
            max_memory_upsert: self.max_memory_upsert,
            max_memory_text_bytes: self.max_memory_text_bytes,
            max_pinned_limit: self.max_pinned_limit,
            default_pinned_limit: self.default_pinned_limit,
            default_episodic_top_k: self.default_episodic_top_k,
            default_eventual_max_staleness_ms: self.default_eventual_max_staleness_ms,
        }
    }

    fn validate(&self) -> Result<()> {
        self.to_limits().validate()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineSection {
    pub max_operations: usize,
    pub max_cpu_tasks: usize,
    pub max_background_operations: usize,
    pub max_immutable_io: usize,
    pub max_conditional_operations: usize,
    pub max_crypto_operations: Option<usize>,
}

impl Default for EngineSection {
    fn default() -> Self {
        let defaults = EngineLimits::default();
        Self {
            max_operations: defaults.operations,
            max_cpu_tasks: defaults.cpu_tasks,
            max_background_operations: defaults.background_operations,
            max_immutable_io: s3v_objstore::ImmutableIoBudget::DEFAULT_CONCURRENCY,
            max_conditional_operations: DEFAULT_CONDITIONAL_OPERATIONS,
            max_crypto_operations: None,
        }
    }
}

impl EngineSection {
    fn validate(&self) -> Result<()> {
        validate_usize_range(
            "engine.max_operations",
            self.max_operations,
            1..=EngineLimits::MAX_OPERATIONS,
        )?;
        validate_usize_range("engine.max_cpu_tasks", self.max_cpu_tasks, 1..=256)?;
        validate_usize_range(
            "engine.max_background_operations",
            self.max_background_operations,
            1..=256,
        )?;
        validate_usize_range(
            "engine.max_immutable_io",
            self.max_immutable_io,
            1..=s3v_objstore::ImmutableIoBudget::MAX_CONCURRENCY,
        )?;
        validate_usize_range(
            "engine.max_conditional_operations",
            self.max_conditional_operations,
            2..=1024,
        )?;
        if let Some(crypto_ops) = self.max_crypto_operations {
            validate_usize_range(
                "engine.max_crypto_operations",
                crypto_ops,
                1..=MAX_ENVELOPE_OPERATIONS,
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemorySection {
    pub ann_query_workspace_mib: Option<usize>,
    pub decoded_value_mib: Option<usize>,
    pub build_page_mib: usize,
    pub build_centroid_training_mib: usize,
}

impl Default for MemorySection {
    fn default() -> Self {
        Self {
            ann_query_workspace_mib: None,
            decoded_value_mib: None,
            build_page_mib: (DEFAULT_PAGE_BUDGET_BYTES / 1024 / 1024) as usize,
            build_centroid_training_mib: (DEFAULT_TRAINING_BUDGET_BYTES / 1024 / 1024) as usize,
        }
    }
}

impl MemorySection {
    fn validate(&self) -> Result<()> {
        if let Some(mib) = self.ann_query_workspace_mib {
            validate_usize_range(
                "memory.ann_query_workspace_mib",
                mib,
                1..=(MAX_ANN_QUERY_WORKSPACE_BYTES / 1024 / 1024),
            )?;
        }
        if let Some(mib) = self.decoded_value_mib {
            validate_usize_range(
                "memory.decoded_value_mib",
                mib,
                1..=(MAX_DECODED_VALUE_BYTES / 1024 / 1024),
            )?;
        }
        validate_usize_range(
            "memory.build_page_mib",
            self.build_page_mib,
            1..=(MAX_PAGE_BUDGET_BYTES / 1024 / 1024) as usize,
        )?;
        validate_usize_range(
            "memory.build_centroid_training_mib",
            self.build_centroid_training_mib,
            1..=(MAX_TRAINING_BUDGET_BYTES / 1024 / 1024) as usize,
        )?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CacheSection {
    pub ram_enabled: bool,
    pub checkpoint_mib: usize,
    pub per_tenant_mib: usize,
    pub share_checkpoint_loads: Option<String>,
    pub disk_dir: Option<String>,
    pub disk_mib: usize,
    pub disk_min_free_mib: usize,
    pub disk_concurrency: usize,
    pub disk_persistent: bool,
    pub lexical_dir: Option<String>,
    pub prewarm_on_publish: bool,
    pub startup_prewarm_indexes: usize,
}

impl Default for CacheSection {
    fn default() -> Self {
        Self {
            ram_enabled: true,
            checkpoint_mib: 128,
            per_tenant_mib: 0,
            share_checkpoint_loads: None,
            disk_dir: None,
            disk_mib: DEFAULT_DISK_CACHE_MIB,
            disk_min_free_mib: 0,
            disk_concurrency: 8,
            disk_persistent: false,
            lexical_dir: None,
            prewarm_on_publish: true,
            startup_prewarm_indexes: 0,
        }
    }
}

impl CacheSection {
    fn validate(&self) -> Result<()> {
        validate_usize_range(
            "cache.checkpoint_mib",
            self.checkpoint_mib,
            0..=MAX_CHECKPOINT_CACHE_MIB,
        )?;
        validate_usize_range(
            "cache.per_tenant_mib",
            self.per_tenant_mib,
            0..=MAX_CHECKPOINT_CACHE_MIB,
        )?;
        match self.share_checkpoint_loads.as_deref() {
            None | Some("0") | Some("1") | Some("manifest") => {}
            Some(_) => {
                return Err(Error::Invalid(
                    "cache.share_checkpoint_loads must be 0, 1 or manifest".into(),
                ));
            }
        }
        validate_optional_non_empty("cache.disk_dir", self.disk_dir.as_deref())?;
        validate_optional_non_empty("cache.lexical_dir", self.lexical_dir.as_deref())?;
        validate_usize_range("cache.disk_mib", self.disk_mib, 1..=MAX_DISK_CACHE_MIB)?;
        validate_usize_range(
            "cache.disk_min_free_mib",
            self.disk_min_free_mib,
            0..=MAX_DISK_CACHE_MIB,
        )?;
        validate_usize_range(
            "cache.disk_concurrency",
            self.disk_concurrency,
            1..=MAX_DISK_CACHE_CONCURRENCY,
        )?;
        validate_usize_range(
            "cache.startup_prewarm_indexes",
            self.startup_prewarm_indexes,
            0..=256,
        )?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WalSection {
    pub collapsed_direct: bool,
    pub rollup_interval: usize,
    pub async_rollup: bool,
    pub member_locator_concurrency: usize,
    pub retirement_delete_batch: usize,
}

impl Default for WalSection {
    fn default() -> Self {
        Self {
            collapsed_direct: true,
            rollup_interval: 16,
            async_rollup: true,
            member_locator_concurrency: 64,
            retirement_delete_batch: 16,
        }
    }
}

impl WalSection {
    fn validate(&self) -> Result<()> {
        validate_usize_range("wal.rollup_interval", self.rollup_interval, 1..=32)?;
        validate_usize_range(
            "wal.member_locator_concurrency",
            self.member_locator_concurrency,
            1..=128,
        )?;
        validate_usize_range(
            "wal.retirement_delete_batch",
            self.retirement_delete_batch,
            1..=64,
        )?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GroupCommitSection {
    pub enabled: bool,
    pub policy: Option<String>,
    pub max_members: usize,
    pub max_bytes: usize,
    pub wait_ms: usize,
    pub idle_fill_ms: usize,
    pub max_index_waiters: usize,
    pub max_pod_writes: usize,
}

impl Default for GroupCommitSection {
    fn default() -> Self {
        Self {
            enabled: false,
            policy: None,
            max_members: s3v_format::queued_group::DEFAULT_MEMBERS,
            max_bytes: DEFAULT_QUEUE_GROUP_BYTES,
            wait_ms: 0,
            idle_fill_ms: 0,
            max_index_waiters: Api::DEFAULT_GROUP_COMMIT_INDEX_WAITERS,
            max_pod_writes: Api::DEFAULT_GROUP_COMMIT_POD_WRITES,
        }
    }
}

impl GroupCommitSection {
    fn validate(&self) -> Result<()> {
        validate_usize_range(
            "group_commit.max_members",
            self.max_members,
            1..=s3v_format::queued_group::MAX_MANIFEST_MEMBERS,
        )?;
        validate_usize_range(
            "group_commit.max_bytes",
            self.max_bytes,
            1..=MAX_QUEUE_GROUP_BYTES,
        )?;
        validate_usize_range("group_commit.wait_ms", self.wait_ms, 0..=2000)?;
        validate_usize_range(
            "group_commit.idle_fill_ms",
            self.idle_fill_ms,
            0..=self.wait_ms,
        )?;
        validate_usize_range(
            "group_commit.max_index_waiters",
            self.max_index_waiters,
            1..=Api::MAX_GROUP_COMMIT_INDEX_WAITERS,
        )?;
        validate_usize_range(
            "group_commit.max_pod_writes",
            self.max_pod_writes,
            1..=Api::MAX_GROUP_COMMIT_POD_WRITES,
        )?;
        if !self.enabled {
            if self.wait_ms > 0 || self.idle_fill_ms > 0 || self.policy.is_some() {
                return Err(Error::Invalid(
                    "disabled group_commit requires wait_ms=0, idle_fill_ms=0, and no policy"
                        .into(),
                ));
            }
            return Ok(());
        }
        if self.wait_ms == 0 {
            return Err(Error::Invalid(
                "group_commit.enabled requires group_commit.wait_ms > 0".into(),
            ));
        }
        queue_collection_fill(self.policy.as_deref(), self.wait_ms, self.idle_fill_ms)?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MaintenanceSection {
    pub enabled: Option<bool>,
    pub checkpoint_min_batches: usize,
    pub directory_index_interval_seconds: usize,
    pub directory_index_slice_items: usize,
    pub writer_lease_routing: Option<bool>,
    pub writer_lease_ttl_ms: usize,
}

impl Default for MaintenanceSection {
    fn default() -> Self {
        Self {
            enabled: None,
            checkpoint_min_batches: 1,
            directory_index_interval_seconds: DEFAULT_DIRECTORY_INDEX_INTERVAL_SECONDS,
            directory_index_slice_items: 1,
            writer_lease_routing: None,
            writer_lease_ttl_ms: 0,
        }
    }
}

impl MaintenanceSection {
    fn validate(&self) -> Result<()> {
        validate_usize_range(
            "maintenance.checkpoint_min_batches",
            self.checkpoint_min_batches,
            1..=127,
        )?;
        validate_usize_range(
            "maintenance.directory_index_interval_seconds",
            self.directory_index_interval_seconds,
            1..=60,
        )?;
        validate_usize_range(
            "maintenance.directory_index_slice_items",
            self.directory_index_slice_items,
            1..=8,
        )?;
        if self.writer_lease_ttl_ms != 0 && !(1_000..=3_600_000).contains(&self.writer_lease_ttl_ms)
        {
            return Err(Error::Invalid(
                "maintenance.writer_lease_ttl_ms must be 0 or 1000..=3600000".into(),
            ));
        }
        if self.writer_lease_routing == Some(true) && self.writer_lease_ttl_ms == 0 {
            return Err(Error::Invalid(
                "maintenance.writer_lease_routing requires writer_lease_ttl_ms > 0".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IndexingSection {
    pub vector_only_checkpoints: bool,
    pub tree_manifest: bool,
    pub hierarchical_ivf: bool,
    pub hierarchical_l0_probes: usize,
    pub max_l1_delta_segments: usize,
    pub default_index_shards: usize,
    pub global_tree_shard_probes: usize,
    pub checkpoint_spill_dir: Option<String>,
    pub build_centroid_blocks: Option<bool>,
    pub scaled_flat_centroids: bool,
    pub scaled_posting_reuse: bool,
    pub compact_candidates: String,
    pub compact_rerank: Option<usize>,
    #[serde(default)]
    pub columnar_rerank: Option<String>,
    pub centroid_probes: usize,
    pub scaled_centroid_probe_cap: usize,
    pub ann_replay_cache: Option<bool>,
    #[serde(default)]
    pub straggler_hedge: StragglerHedgeSection,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StragglerHedgeSection {
    pub enabled: bool,
    pub min_hedge_delay_ms: u64,
    pub max_hedge_delay_ms: u64,
    pub ewma_multiplier_bps: u32,
    pub ewma_half_life_ms: u64,
    pub max_hedges_per_request: usize,
    pub max_global_inflight_hedges: usize,
    pub max_queue_delay_ms: u64,
    pub min_headroom_pct: usize,
}

impl Default for StragglerHedgeSection {
    fn default() -> Self {
        let defaults = crate::engine::StragglerHedgeConfig::default();
        Self {
            enabled: defaults.enabled,
            min_hedge_delay_ms: defaults.min_hedge_delay.as_millis() as u64,
            max_hedge_delay_ms: defaults.max_hedge_delay.as_millis() as u64,
            ewma_multiplier_bps: defaults.ewma_multiplier_bps,
            ewma_half_life_ms: defaults.ewma_half_life_ms,
            max_hedges_per_request: defaults.max_hedges_per_request,
            max_global_inflight_hedges: defaults.max_global_inflight_hedges,
            max_queue_delay_ms: defaults.max_queue_delay.as_millis() as u64,
            min_headroom_pct: defaults.min_headroom_pct,
        }
    }
}

impl StragglerHedgeSection {
    fn validate(&self) -> Result<()> {
        validate_u64_range(
            "indexing.straggler_hedge.min_hedge_delay_ms",
            self.min_hedge_delay_ms,
            STRAGGLER_HEDGE_MIN_DELAY_MS_RANGE,
        )?;
        validate_u64_range(
            "indexing.straggler_hedge.max_hedge_delay_ms",
            self.max_hedge_delay_ms,
            STRAGGLER_HEDGE_MAX_DELAY_MS_RANGE,
        )?;
        if self.max_hedge_delay_ms < self.min_hedge_delay_ms {
            return Err(Error::Invalid(
                "indexing.straggler_hedge.max_hedge_delay_ms must be >= min_hedge_delay_ms".into(),
            ));
        }
        validate_u32_range(
            "indexing.straggler_hedge.ewma_multiplier_bps",
            self.ewma_multiplier_bps,
            STRAGGLER_HEDGE_EWMA_MULTIPLIER_BPS_RANGE,
        )?;
        validate_u64_range(
            "indexing.straggler_hedge.ewma_half_life_ms",
            self.ewma_half_life_ms,
            STRAGGLER_HEDGE_EWMA_HALF_LIFE_MS_RANGE,
        )?;
        validate_usize_range(
            "indexing.straggler_hedge.max_hedges_per_request",
            self.max_hedges_per_request,
            STRAGGLER_HEDGE_MAX_PER_REQUEST_RANGE,
        )?;
        validate_usize_range(
            "indexing.straggler_hedge.max_global_inflight_hedges",
            self.max_global_inflight_hedges,
            STRAGGLER_HEDGE_MAX_GLOBAL_INFLIGHT_RANGE,
        )?;
        validate_u64_range(
            "indexing.straggler_hedge.max_queue_delay_ms",
            self.max_queue_delay_ms,
            STRAGGLER_HEDGE_MAX_QUEUE_DELAY_MS_RANGE,
        )?;
        validate_usize_range(
            "indexing.straggler_hedge.min_headroom_pct",
            self.min_headroom_pct,
            STRAGGLER_HEDGE_MIN_HEADROOM_PCT_RANGE,
        )?;
        Ok(())
    }
}

impl Default for IndexingSection {
    fn default() -> Self {
        Self {
            vector_only_checkpoints: true,
            tree_manifest: false,
            hierarchical_ivf: false,
            hierarchical_l0_probes: DEFAULT_HIERARCHICAL_L0_PROBES,
            max_l1_delta_segments: DEFAULT_MAX_L1_DELTA_SEGMENTS,
            default_index_shards: DEFAULT_INDEX_SHARDS,
            global_tree_shard_probes: DEFAULT_GLOBAL_TREE_SHARD_PROBES,
            checkpoint_spill_dir: None,
            build_centroid_blocks: None,
            scaled_flat_centroids: false,
            scaled_posting_reuse: false,
            compact_candidates: "none".into(),
            compact_rerank: None,
            columnar_rerank: None,
            centroid_probes: DEFAULT_CENTROID_PROBES,
            scaled_centroid_probe_cap: s3v_index::MAX_CLUSTERS,
            ann_replay_cache: None,
            straggler_hedge: StragglerHedgeSection::default(),
        }
    }
}

impl IndexingSection {
    fn validate(&self) -> Result<()> {
        if self.tree_manifest && !self.vector_only_checkpoints {
            return Err(Error::Invalid(
                "indexing.tree_manifest requires indexing.vector_only_checkpoints".into(),
            ));
        }
        validate_usize_range(
            "indexing.hierarchical_l0_probes",
            self.hierarchical_l0_probes,
            MIN_HIERARCHICAL_L0_PROBES..=MAX_HIERARCHICAL_L0_PROBES,
        )?;
        validate_usize_range(
            "indexing.max_l1_delta_segments",
            self.max_l1_delta_segments,
            0..=s3v_format::layout::MAX_L1_DELTA_SEGMENTS,
        )?;
        validate_usize_range(
            "indexing.default_index_shards",
            self.default_index_shards,
            1..=s3v_format::MAX_LOGICAL_SHARDS,
        )?;
        validate_usize_range(
            "indexing.global_tree_shard_probes",
            self.global_tree_shard_probes,
            1..=s3v_format::MAX_LOGICAL_SHARDS,
        )?;
        validate_optional_non_empty(
            "indexing.checkpoint_spill_dir",
            self.checkpoint_spill_dir.as_deref(),
        )?;
        validate_usize_range(
            "indexing.scaled_centroid_probe_cap",
            self.scaled_centroid_probe_cap,
            s3v_index::MAX_CLUSTERS..=s3v_format::layout::MAX_SCALED_FLAT_CLUSTERS,
        )?;
        validate_usize_range(
            "indexing.centroid_probes",
            self.centroid_probes,
            0..=self.scaled_centroid_probe_cap,
        )?;
        if !matches!(
            self.compact_candidates.as_str(),
            "none" | "int8" | "one-bit" | "one_bit" | "rabitq" | "exrabitq2" | "exrabitq4"
        ) {
            return Err(Error::Invalid(
                "indexing.compact_candidates must be none, int8, one-bit, one_bit, rabitq, exrabitq2 or exrabitq4".into(),
            ));
        }
        if let Some(rerank) = self.compact_rerank {
            validate_usize_range("indexing.compact_rerank", rerank, 1..=4096)?;
        }
        if let Some(raw) = self.columnar_rerank.as_deref()
            && !matches!(raw, "none" | "f32" | "f16")
        {
            return Err(Error::Invalid(
                "indexing.columnar_rerank must be none, f32 or f16".into(),
            ));
        }
        let build_centroids = self
            .build_centroid_blocks
            .unwrap_or(self.centroid_probes > 0);
        if self.hierarchical_ivf && self.scaled_flat_centroids {
            return Err(Error::Invalid(
                "indexing.hierarchical_ivf cannot be combined with indexing.scaled_flat_centroids"
                    .into(),
            ));
        }
        if self.hierarchical_ivf
            && (!self.vector_only_checkpoints
                || !build_centroids
                || !matches!(
                    self.compact_candidates.as_str(),
                    "none" | "int8" | "rabitq" | "exrabitq2" | "exrabitq4"
                ))
        {
            return Err(Error::Invalid(
                "indexing.hierarchical_ivf requires vector-only centroid builds with compact_candidates none, int8, rabitq, exrabitq2 or exrabitq4"
                    .into(),
            ));
        }
        if self.scaled_flat_centroids
            && (!self.vector_only_checkpoints
                || !build_centroids
                || !matches!(self.compact_candidates.as_str(), "none" | "int8"))
        {
            return Err(Error::Invalid(
                "indexing.scaled_flat_centroids requires vector-only centroid builds with compact_candidates none or int8"
                    .into(),
            ));
        }
        if self.scaled_posting_reuse
            && (!self.scaled_flat_centroids || self.compact_candidates != "none")
        {
            return Err(Error::Invalid(
                "indexing.scaled_posting_reuse requires indexing.scaled_flat_centroids with compact_candidates none"
                    .into(),
            ));
        }
        self.straggler_hedge.validate()?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeteringSection {
    pub enabled: bool,
    pub sink: String,
    pub jsonl_path: Option<String>,
    pub webhook_url: Option<String>,
    pub flush_interval_ms: u64,
    pub batch_size: usize,
    pub queue_capacity: usize,
}

impl Default for MeteringSection {
    fn default() -> Self {
        Self {
            enabled: false,
            sink: "none".into(),
            jsonl_path: None,
            webhook_url: None,
            flush_interval_ms: DEFAULT_METERING_FLUSH_INTERVAL_MS,
            batch_size: DEFAULT_METERING_BATCH_SIZE,
            queue_capacity: DEFAULT_METERING_QUEUE_CAPACITY,
        }
    }
}

impl MeteringSection {
    fn validate(&self) -> Result<()> {
        if !matches!(self.sink.as_str(), "none" | "jsonl" | "webhook") {
            return Err(Error::Invalid(
                "metering.sink must be none, jsonl, or webhook".into(),
            ));
        }
        validate_u64_range(
            "metering.flush_interval_ms",
            self.flush_interval_ms,
            MIN_METERING_FLUSH_INTERVAL_MS..=MAX_METERING_FLUSH_INTERVAL_MS,
        )?;
        validate_usize_range(
            "metering.batch_size",
            self.batch_size,
            1..=MAX_METERING_BATCH_SIZE,
        )?;
        validate_usize_range(
            "metering.queue_capacity",
            self.queue_capacity,
            self.batch_size..=MAX_METERING_QUEUE_CAPACITY,
        )?;
        if self.enabled && self.sink == "none" {
            return Err(Error::Invalid(
                "metering.enabled requires metering.sink to be jsonl or webhook".into(),
            ));
        }
        match self.sink.as_str() {
            "none" => {
                if self.jsonl_path.is_some() || self.webhook_url.is_some() {
                    return Err(Error::Invalid(
                        "metering.jsonl_path and metering.webhook_url require a matching sink"
                            .into(),
                    ));
                }
            }
            "jsonl" => {
                let Some(path) = self.jsonl_path.as_deref() else {
                    return Err(Error::Invalid(
                        "metering.jsonl_path is required when metering.sink is jsonl".into(),
                    ));
                };
                if path.trim().is_empty() {
                    return Err(Error::Invalid(
                        "metering.jsonl_path must not be empty".into(),
                    ));
                }
                if self.webhook_url.is_some() {
                    return Err(Error::Invalid(
                        "metering.webhook_url is invalid when metering.sink is jsonl".into(),
                    ));
                }
            }
            "webhook" => {
                let Some(raw) = self.webhook_url.as_deref() else {
                    return Err(Error::Invalid(
                        "metering.webhook_url is required when metering.sink is webhook".into(),
                    ));
                };
                let url = validate_http_url("metering.webhook_url", raw, false)?;
                if url.scheme() != "https" && !is_loopback_host(&url) {
                    return Err(Error::Invalid(
                        "metering.webhook_url must use https unless targeting a loopback host"
                            .into(),
                    ));
                }
                if self.jsonl_path.is_some() {
                    return Err(Error::Invalid(
                        "metering.jsonl_path is invalid when metering.sink is webhook".into(),
                    ));
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

/// Configurable observability export settings (`ServerConfig.observability`).
///
/// Supports OSS, managed control-plane, and enterprise deployments without embedding
/// secrets in JSON configuration; optional sink authentication headers are read at
/// runtime from `S3SEARCH_OBSERVABILITY_AUTH_HEADER`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ObservabilitySection {
    pub prometheus_enabled: bool,
    pub log_sink: String,
    pub opensearch_url: Option<String>,
    pub opensearch_index_prefix: String,
    pub otlp_endpoint: Option<String>,
    pub service_name: String,
    pub flush_interval_ms: u64,
    pub batch_size: usize,
    pub queue_capacity: usize,
}

impl Default for ObservabilitySection {
    fn default() -> Self {
        Self {
            prometheus_enabled: true,
            log_sink: "none".into(),
            opensearch_url: None,
            opensearch_index_prefix: "s3search-events".into(),
            otlp_endpoint: None,
            service_name: "s3search".into(),
            flush_interval_ms: DEFAULT_METERING_FLUSH_INTERVAL_MS,
            batch_size: DEFAULT_METERING_BATCH_SIZE,
            queue_capacity: DEFAULT_METERING_QUEUE_CAPACITY,
        }
    }
}

impl ObservabilitySection {
    pub fn validate(&self) -> Result<()> {
        if !matches!(
            self.log_sink.as_str(),
            "none" | "stdout_json" | "opensearch_bulk" | "http_ndjson"
        ) {
            return Err(Error::Invalid(
                "observability.log_sink must be none, stdout_json, opensearch_bulk, or http_ndjson"
                    .into(),
            ));
        }
        validate_u64_range(
            "observability.flush_interval_ms",
            self.flush_interval_ms,
            MIN_METERING_FLUSH_INTERVAL_MS..=MAX_METERING_FLUSH_INTERVAL_MS,
        )?;
        validate_usize_range(
            "observability.batch_size",
            self.batch_size,
            1..=MAX_METERING_BATCH_SIZE,
        )?;
        validate_usize_range(
            "observability.queue_capacity",
            self.queue_capacity,
            self.batch_size..=MAX_METERING_QUEUE_CAPACITY,
        )?;
        validate_optional_non_empty("observability.service_name", Some(&self.service_name))?;
        if self.opensearch_index_prefix.trim().is_empty()
            || !self
                .opensearch_index_prefix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(Error::Invalid(
                "observability.opensearch_index_prefix must be non-empty ASCII alphanumeric, '-', '_', or '.'"
                    .into(),
            ));
        }
        if matches!(self.log_sink.as_str(), "opensearch_bulk" | "http_ndjson")
            && self.opensearch_url.is_none()
        {
            return Err(Error::Invalid(
                "observability.opensearch_url is required when observability.log_sink is opensearch_bulk or http_ndjson"
                    .into(),
            ));
        }
        if let Some(raw) = self.opensearch_url.as_deref() {
            let url = validate_http_url("observability.opensearch_url", raw, false)?;
            if url.scheme() != "https" && !is_loopback_host(&url) {
                return Err(Error::Invalid(
                    "observability.opensearch_url must use https unless targeting a loopback host"
                        .into(),
                ));
            }
        }
        if let Some(raw) = self.otlp_endpoint.as_deref() {
            let url = validate_http_url("observability.otlp_endpoint", raw, false)?;
            if url.scheme() != "https" && !is_loopback_host(&url) {
                return Err(Error::Invalid(
                    "observability.otlp_endpoint must use https unless targeting a loopback host"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DiagnosticsSection {
    pub checkpoint_cpu_owner_trace: bool,
    pub read_cpu_owner_trace: bool,
    pub vector_read_trace: bool,
    pub root_cas_trace: bool,
    pub fifo_put_trace: bool,
    pub cpu_handoff_trace: bool,
    pub query_phase_timing: bool,
}

/// Abstract environment lookup enabling `Config < Env` resolution without mutating process env.
pub trait EnvLookup {
    fn get_os(&self, name: &str) -> Option<OsString>;

    fn get_text(&self, name: &str) -> Result<Option<String>> {
        match self.get_os(name) {
            None => Ok(None),
            Some(value) => value
                .into_string()
                .map(Some)
                .map_err(|_| Error::Invalid(format!("{name} must be valid text"))),
        }
    }
}

/// Process environment implementation of [`EnvLookup`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessEnv;

impl EnvLookup for ProcessEnv {
    fn get_os(&self, name: &str) -> Option<OsString> {
        std::env::var_os(name)
    }
}

impl EnvLookup for BTreeMap<String, String> {
    fn get_os(&self, name: &str) -> Option<OsString> {
        self.get(name).map(OsString::from)
    }
}

/// Resolves runtime values with `V1 defaults < ServerConfig < explicit env` precedence.
#[derive(Clone, Debug)]
pub struct ConfigResolver<'a, E: EnvLookup> {
    has_explicit_config: bool,
    config: Cow<'a, ServerConfig>,
    env: &'a E,
}

impl<'a, E: EnvLookup> ConfigResolver<'a, E> {
    pub fn new(config: Option<&'a ServerConfig>, env: &'a E) -> Self {
        match config {
            Some(cfg) => Self {
                has_explicit_config: true,
                config: Cow::Borrowed(cfg),
                env,
            },
            None => Self {
                has_explicit_config: false,
                config: Cow::Owned(ServerConfig::default()),
                env,
            },
        }
    }

    pub fn has_explicit_config(&self) -> bool {
        self.has_explicit_config
    }

    pub fn config(&self) -> &ServerConfig {
        &self.config
    }

    pub fn is_env_present(&self, name: &str) -> bool {
        self.env.get_os(name).is_some()
    }

    pub fn optional_os(&self, name: &str, config_value: Option<&str>) -> Option<PathBuf> {
        match self.env.get_os(name) {
            Some(value) => Some(PathBuf::from(value)),
            None => config_value.map(PathBuf::from),
        }
    }

    pub fn optional(&self, name: &str, config_value: Option<&str>) -> Result<Option<String>> {
        match self.env.get_text(name)? {
            Some(value) => Ok(Some(value)),
            None => Ok(config_value.map(str::to_owned)),
        }
    }

    pub fn required(&self, name: &str, config_value: Option<&str>) -> Result<String> {
        self.optional(name, config_value)?
            .ok_or_else(|| Error::Invalid(format!("required environment variable {name} missing")))
    }

    pub fn flag(&self, name: &str, config_default: bool) -> Result<bool> {
        flag_or_default(name, self.env.get_text(name)?.as_deref(), config_default)
    }

    pub fn optional_flag(&self, name: &str, config_value: Option<bool>) -> Result<Option<bool>> {
        match self.env.get_text(name)? {
            Some(value) => Ok(Some(flag_or_default(name, Some(&value), false)?)),
            None => Ok(config_value),
        }
    }

    pub fn usize_in(
        &self,
        name: &str,
        range: RangeInclusive<usize>,
        config_default: usize,
    ) -> Result<usize> {
        match self.env.get_text(name)? {
            Some(value) => parse_usize_in(name, &value, range),
            None => validate_usize_in_env_range(name, config_default, range),
        }
    }

    pub fn optional_usize_in(
        &self,
        name: &str,
        range: RangeInclusive<usize>,
        config_value: Option<usize>,
    ) -> Result<Option<usize>> {
        match self.env.get_text(name)? {
            Some(value) => parse_usize_in(name, &value, range).map(Some),
            None => config_value
                .map(|value| validate_usize_in_env_range(name, value, range))
                .transpose(),
        }
    }

    pub fn u64_in(
        &self,
        name: &str,
        range: RangeInclusive<u64>,
        config_default: u64,
    ) -> Result<u64> {
        Ok(self
            .optional_u64_in(name, range, Some(config_default))?
            .expect("Some(config_default) yields Some"))
    }

    pub fn u32_in(
        &self,
        name: &str,
        range: RangeInclusive<u32>,
        config_default: u32,
    ) -> Result<u32> {
        match self.env.get_text(name)? {
            Some(value) => value
                .parse::<u32>()
                .ok()
                .filter(|parsed| range.contains(parsed))
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "{name} must be {}..={}",
                        range.start(),
                        range.end()
                    ))
                }),
            None => {
                validate_u32_range(name, config_default, range)?;
                Ok(config_default)
            }
        }
    }

    pub fn optional_u64_in(
        &self,
        name: &str,
        range: RangeInclusive<u64>,
        config_value: Option<u64>,
    ) -> Result<Option<u64>> {
        match self.env.get_text(name)? {
            Some(value) => value
                .parse::<u64>()
                .ok()
                .filter(|parsed| range.contains(parsed))
                .map(Some)
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "{name} must be {}..={}",
                        range.start(),
                        range.end()
                    ))
                }),
            None => config_value
                .map(|value| {
                    if range.contains(&value) {
                        Ok(value)
                    } else {
                        Err(Error::Invalid(format!(
                            "{name} must be {}..={}",
                            range.start(),
                            range.end()
                        )))
                    }
                })
                .transpose(),
        }
    }

    /// Resolved opt-in local admission + WFQ configuration for standalone deployments.
    pub fn resolve_local_admission_config(
        &self,
        http_requests: usize,
        reserved_vector_reads: usize,
    ) -> Result<Option<LocalAdmissionSettings>> {
        if !self.flag("S3SEARCH_ADMISSION_ENABLED", false)? {
            return Ok(None);
        }
        let non_read_limit = http_requests.saturating_sub(reserved_vector_reads);
        let effective_http_ceiling = if non_read_limit > 1 {
            http_requests.min(non_read_limit)
        } else {
            http_requests
        };
        let max_fg = crate::admission::MAX_TENANT_FOREGROUND_CONCURRENCY as usize;
        let tenant_fg = self.usize_in(
            "S3SEARCH_ADMISSION_TENANT_FOREGROUND_CONCURRENCY",
            1..=max_fg,
            64.min(effective_http_ceiling.saturating_sub(1).max(1)),
        )?;
        let per_credential = self.optional_usize_in(
            "S3SEARCH_ADMISSION_PER_CREDENTIAL_CONCURRENCY",
            1..=max_fg,
            None,
        )?;
        let default_shared = (effective_http_ceiling * 3 / 4)
            .min(effective_http_ceiling.saturating_sub(1))
            .clamp(1, 192);
        let shared_fg = self.usize_in(
            "S3SEARCH_ADMISSION_WFQ_SHARED_CONCURRENCY",
            1..=max_fg,
            default_shared,
        )?;
        if shared_fg >= http_requests {
            return Err(Error::Invalid(format!(
                "S3SEARCH_ADMISSION_WFQ_SHARED_CONCURRENCY ({shared_fg}) must be strictly less than HTTP max requests ({http_requests})"
            )));
        }
        if non_read_limit > 1 && shared_fg >= non_read_limit {
            return Err(Error::Invalid(format!(
                "S3SEARCH_ADMISSION_WFQ_SHARED_CONCURRENCY ({shared_fg}) must be strictly less than HTTP non-read capacity ({non_read_limit})"
            )));
        }
        let reserved = self.usize_in(
            "S3SEARCH_ADMISSION_WFQ_RESERVED_CONCURRENCY",
            0..=shared_fg,
            8.min(shared_fg),
        )?;
        let reclaim_hold_ms =
            self.u64_in("S3SEARCH_ADMISSION_WFQ_RECLAIM_HOLD_MS", 1..=60_000, 100)?;
        let excess_units = self.u64_in(
            "S3SEARCH_ADMISSION_WFQ_EXCESS_UNITS_PER_WINDOW",
            0..=1_000_000_000,
            0,
        )?;
        let excess_burst =
            self.u64_in("S3SEARCH_ADMISSION_WFQ_EXCESS_BURST", 0..=1_000_000_000, 0)?;
        if (excess_units > 0) != (excess_burst > 0) {
            return Err(Error::Invalid(
                "S3SEARCH_ADMISSION_WFQ_EXCESS_UNITS_PER_WINDOW and S3SEARCH_ADMISSION_WFQ_EXCESS_BURST must both be 0 or both be > 0".into(),
            ));
        }
        let query_rate = self.u64_in(
            "S3SEARCH_ADMISSION_TENANT_QUERY_UNITS_PER_WINDOW",
            1..=1_000_000_000,
            10_000_000,
        )?;
        let query_burst = self.u64_in(
            "S3SEARCH_ADMISSION_TENANT_QUERY_BURST",
            1..=query_rate,
            500_000.min(query_rate),
        )?;
        let write_rate = self.u64_in(
            "S3SEARCH_ADMISSION_TENANT_WRITE_UNITS_PER_WINDOW",
            1..=1_000_000_000,
            5_000_000,
        )?;
        let write_burst = self.u64_in(
            "S3SEARCH_ADMISSION_TENANT_WRITE_BURST",
            1..=write_rate,
            250_000.min(write_rate),
        )?;
        let admin_rate = self.u64_in(
            "S3SEARCH_ADMISSION_TENANT_ADMIN_UNITS_PER_WINDOW",
            1..=1_000_000_000,
            1_000_000,
        )?;
        let admin_burst = self.u64_in(
            "S3SEARCH_ADMISSION_TENANT_ADMIN_BURST",
            1..=admin_rate,
            50_000.min(admin_rate),
        )?;
        Ok(Some(LocalAdmissionSettings {
            per_credential_concurrency: per_credential.map(|v| v as u32),
            wfq: crate::admission::WfqConfig {
                shared_foreground_concurrency: shared_fg as u32,
                default_reserved_concurrency: reserved as u32,
                reclaim_hold: Duration::from_millis(reclaim_hold_ms),
                shared_excess_units_per_window: excess_units,
                shared_excess_burst: excess_burst,
            },
            policy: crate::admission::LocalStaticPolicyConfig {
                tenant_foreground_concurrency: tenant_fg as u32,
                default_reserved_concurrency: reserved.min(tenant_fg) as u32,
                query_units_per_window: query_rate,
                query_burst,
                write_units_per_window: write_rate,
                write_burst,
                admin_units_per_window: admin_rate,
                admin_burst,
                work_units_per_window: write_rate,
                work_burst: write_burst,
                maintenance_units_per_window: admin_rate,
                maintenance_burst: admin_burst,
            },
        }))
    }

    /// Resolves `HttpLimits` with `defaults < ServerConfig < explicit env` precedence.
    pub(crate) fn resolve_http_limits(&self) -> Result<HttpLimits> {
        let http = &self.config.http;
        let defaults = HttpLimits::default();
        let requests = self.usize_in(
            "S3SEARCH_HTTP_MAX_REQUESTS",
            2..=HttpLimits::REQUEST_CAP,
            http.max_requests,
        )?;
        let default_reserved = if self.has_explicit_config {
            http.reserved_vector_reads
        } else {
            defaults.reserved_vector_reads.min(requests - 1)
        };
        HttpLimits {
            connections: self.usize_in(
                "S3SEARCH_HTTP_MAX_CONNECTIONS",
                2..=HttpLimits::CONNECTION_CAP,
                http.max_connections,
            )?,
            requests,
            reserved_vector_reads: self.usize_in(
                "S3SEARCH_HTTP_RESERVED_VECTOR_READS",
                0..=requests - 1,
                default_reserved,
            )?,
            cold_requests: self.usize_in(
                "S3SEARCH_HTTP_MAX_COLD_REQUESTS",
                1..=HttpLimits::REQUEST_CAP - 1,
                http.max_cold_requests,
            )?,
            waiting_queries: self.usize_in(
                "S3SEARCH_HTTP_MAX_WAITING_QUERIES",
                0..=HttpLimits::CONNECTION_CAP,
                http.max_waiting_queries,
            )?,
        }
        .validate()
    }

    /// Resolves `NativeApiLimits` with `defaults < ServerConfig < explicit env` precedence.
    pub fn resolve_native_api_limits(&self) -> Result<NativeApiLimits> {
        let mut resolved = self.config.native_api.to_limits();
        resolved.max_query_batch = self.usize_in(
            "S3SEARCH_NATIVE_MAX_QUERY_BATCH",
            1..=64,
            resolved.max_query_batch,
        )?;
        resolved.default_eventual_max_staleness_ms = self
            .optional_u64_in(
                "S3SEARCH_NATIVE_EVENTUAL_MAX_STALENESS_MS",
                MIN_EVENTUAL_MAX_STALENESS_MS..=MAX_EVENTUAL_MAX_STALENESS_MS,
                Some(resolved.default_eventual_max_staleness_ms),
            )?
            .unwrap_or(resolved.default_eventual_max_staleness_ms);
        resolved.validate()?;
        Ok(resolved)
    }

    /// Resolves `ObservabilitySection` with `defaults < ServerConfig < explicit env` precedence.
    pub fn resolve_observability(&self) -> Result<ObservabilitySection> {
        let mut resolved = self.config.observability.clone();
        resolved.prometheus_enabled = self.flag(
            "S3SEARCH_OBSERVABILITY_PROMETHEUS_ENABLED",
            resolved.prometheus_enabled,
        )?;
        resolved.log_sink =
            self.required("S3SEARCH_OBSERVABILITY_LOG_SINK", Some(&resolved.log_sink))?;
        resolved.opensearch_url = self.optional(
            "S3SEARCH_OBSERVABILITY_OPENSEARCH_URL",
            resolved.opensearch_url.as_deref(),
        )?;
        resolved.opensearch_index_prefix = self.required(
            "S3SEARCH_OBSERVABILITY_OPENSEARCH_INDEX_PREFIX",
            Some(&resolved.opensearch_index_prefix),
        )?;
        resolved.otlp_endpoint = self.optional(
            "S3SEARCH_OBSERVABILITY_OTLP_ENDPOINT",
            resolved.otlp_endpoint.as_deref(),
        )?;
        resolved.service_name = self.required(
            "S3SEARCH_OBSERVABILITY_SERVICE_NAME",
            Some(&resolved.service_name),
        )?;
        resolved.validate()?;
        Ok(resolved)
    }

    /// Resolves `StragglerHedgeConfig` with `defaults < ServerConfig < explicit env` precedence.
    pub fn resolve_straggler_hedge_config(&self) -> Result<crate::engine::StragglerHedgeConfig> {
        let sh = &self.config.indexing.straggler_hedge;
        let enabled = self.flag("S3SEARCH_STRAGGLER_HEDGE_ENABLED", sh.enabled)?;
        let min_hedge_delay_ms = self.u64_in(
            "S3SEARCH_STRAGGLER_HEDGE_MIN_DELAY_MS",
            STRAGGLER_HEDGE_MIN_DELAY_MS_RANGE,
            sh.min_hedge_delay_ms,
        )?;
        let max_hedge_delay_ms = self.u64_in(
            "S3SEARCH_STRAGGLER_HEDGE_MAX_DELAY_MS",
            STRAGGLER_HEDGE_MAX_DELAY_MS_RANGE,
            sh.max_hedge_delay_ms,
        )?;
        if max_hedge_delay_ms < min_hedge_delay_ms {
            return Err(Error::Invalid(
                "straggler hedge max_hedge_delay_ms must be >= min_hedge_delay_ms".into(),
            ));
        }
        let ewma_multiplier_bps = self.u32_in(
            "S3SEARCH_STRAGGLER_HEDGE_EWMA_MULTIPLIER_BPS",
            STRAGGLER_HEDGE_EWMA_MULTIPLIER_BPS_RANGE,
            sh.ewma_multiplier_bps,
        )?;
        let ewma_half_life_ms = self.u64_in(
            "S3SEARCH_STRAGGLER_HEDGE_EWMA_HALF_LIFE_MS",
            STRAGGLER_HEDGE_EWMA_HALF_LIFE_MS_RANGE,
            sh.ewma_half_life_ms,
        )?;
        let max_hedges_per_request = self.usize_in(
            "S3SEARCH_STRAGGLER_HEDGE_MAX_PER_REQUEST",
            STRAGGLER_HEDGE_MAX_PER_REQUEST_RANGE,
            sh.max_hedges_per_request,
        )?;
        let max_global_inflight_hedges = self.usize_in(
            "S3SEARCH_STRAGGLER_HEDGE_MAX_GLOBAL_INFLIGHT",
            STRAGGLER_HEDGE_MAX_GLOBAL_INFLIGHT_RANGE,
            sh.max_global_inflight_hedges,
        )?;
        let max_queue_delay_ms = self.u64_in(
            "S3SEARCH_STRAGGLER_HEDGE_MAX_QUEUE_DELAY_MS",
            STRAGGLER_HEDGE_MAX_QUEUE_DELAY_MS_RANGE,
            sh.max_queue_delay_ms,
        )?;
        let min_headroom_pct = self.usize_in(
            "S3SEARCH_STRAGGLER_HEDGE_MIN_HEADROOM_PCT",
            STRAGGLER_HEDGE_MIN_HEADROOM_PCT_RANGE,
            sh.min_headroom_pct,
        )?;
        Ok(crate::engine::StragglerHedgeConfig {
            enabled,
            min_hedge_delay: Duration::from_millis(min_hedge_delay_ms),
            max_hedge_delay: Duration::from_millis(max_hedge_delay_ms),
            ewma_multiplier_bps,
            ewma_half_life_ms,
            max_hedges_per_request,
            max_global_inflight_hedges,
            max_queue_delay: Duration::from_millis(max_queue_delay_ms),
            min_headroom_pct,
        })
    }

    /// Resolves `EngineLimits` with `defaults < ServerConfig < explicit env` precedence.
    pub fn resolve_engine_limits(&self, cpu_tasks: usize) -> Result<EngineLimits> {
        let engine = &self.config.engine;
        Ok(EngineLimits {
            operations: self.usize_in(
                "S3SEARCH_MAX_OPERATIONS",
                1..=EngineLimits::MAX_OPERATIONS,
                engine.max_operations,
            )?,
            cpu_tasks,
            background_operations: self.usize_in(
                "S3SEARCH_MAX_BACKGROUND_OPERATIONS",
                1..=256,
                engine.max_background_operations,
            )?,
        })
    }
}

pub(crate) fn flag_or_default(name: &str, value: Option<&str>, default: bool) -> Result<bool> {
    match value {
        None => Ok(default),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::Invalid(format!("{name} must be 0 or 1"))),
    }
}

pub(crate) fn parse_usize_in(
    name: &str,
    value: &str,
    range: RangeInclusive<usize>,
) -> Result<usize> {
    value
        .parse::<usize>()
        .ok()
        .filter(|parsed| range.contains(parsed))
        .ok_or_else(|| {
            Error::Invalid(format!(
                "{name} must be {}..={}",
                range.start(),
                range.end()
            ))
        })
}

/// Zero fill immediately drains eligible pending puts.
pub(crate) fn queue_collection_fill(
    policy: Option<&str>,
    wait_ms: usize,
    fill_ms: usize,
) -> Result<Duration> {
    if policy.is_some() && wait_ms == 0 {
        return Err(Error::Invalid(
            "an explicit S3SEARCH_GROUP_COMMIT_QUEUE_POLICY requires a positive S3SEARCH_GROUP_COMMIT_QUEUE_WAIT_MS".into(),
        ));
    }
    let fill = Duration::from_millis(fill_ms as u64);
    match policy {
        None => Ok(fill),
        Some("backlog") if fill_ms == 0 => Ok(Duration::ZERO),
        Some("opportunistic") if fill_ms > 0 => Ok(fill),
        Some("backlog") => Err(Error::Invalid(
            "backlog queue policy requires S3SEARCH_GROUP_COMMIT_QUEUE_IDLE_FILL_MS=0".into(),
        )),
        Some("opportunistic") => Err(Error::Invalid(
            "opportunistic queue policy requires a positive S3SEARCH_GROUP_COMMIT_QUEUE_IDLE_FILL_MS"
                .into(),
        )),
        Some(_) => Err(Error::Invalid(
            "S3SEARCH_GROUP_COMMIT_QUEUE_POLICY must be backlog or opportunistic".into(),
        )),
    }
}

fn validate_usize_in_env_range(
    name: &str,
    value: usize,
    range: RangeInclusive<usize>,
) -> Result<usize> {
    if range.contains(&value) {
        Ok(value)
    } else {
        Err(Error::Invalid(format!(
            "{name} must be {}..={}",
            range.start(),
            range.end()
        )))
    }
}

fn validate_usize_range(name: &str, value: usize, range: RangeInclusive<usize>) -> Result<()> {
    if range.contains(&value) {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{name} must be {}..={} (got {value})",
            range.start(),
            range.end()
        )))
    }
}

fn validate_u32_range(name: &str, value: u32, range: RangeInclusive<u32>) -> Result<()> {
    if range.contains(&value) {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{name} must be {}..={} (got {value})",
            range.start(),
            range.end()
        )))
    }
}

fn validate_u64_range(name: &str, value: u64, range: RangeInclusive<u64>) -> Result<()> {
    if range.contains(&value) {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{name} must be {}..={} (got {value})",
            range.start(),
            range.end()
        )))
    }
}

fn validate_optional_non_empty(name: &str, value: Option<&str>) -> Result<()> {
    if let Some(text) = value
        && text.trim().is_empty()
    {
        return Err(Error::Invalid(format!("{name} must not be empty")));
    }
    Ok(())
}

fn validate_http_url(name: &str, raw: &str, forbid_query: bool) -> Result<Url> {
    let url = Url::parse(raw)
        .map_err(|_| Error::Invalid(format!("{name} must be a valid HTTP/HTTPS URL")))?;
    if !matches!(url.scheme(), "http" | "https") || url.host().is_none() {
        return Err(Error::Invalid(format!(
            "{name} must be an http:// or https:// URL with a host"
        )));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(Error::Invalid(format!(
            "{name} must not contain inline credentials"
        )));
    }
    if url.fragment().is_some() || (forbid_query && url.query().is_some()) {
        return Err(Error::Invalid(format!(
            "{name} must not contain query parameters or fragments"
        )));
    }
    Ok(url)
}

fn is_loopback_host(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip == Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(ip)) => ip == Ipv6Addr::LOCALHOST,
        None => false,
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tree_manifest_tests {
    use super::*;

    #[test]
    fn tree_manifest_defaults_false_and_requires_vector_only() {
        let defaults = ServerConfig::default();
        assert!(!defaults.indexing.tree_manifest);
        defaults.validate().unwrap();

        let enabled =
            ServerConfig::from_json_str(r#"{"indexing":{"tree_manifest":true}}"#).unwrap();
        assert!(enabled.indexing.tree_manifest);

        let err = ServerConfig::from_json_str(
            r#"{"indexing":{"vector_only_checkpoints":false,"tree_manifest":true}}"#,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));

        assert!(!defaults.indexing.hierarchical_ivf);
        assert_eq!(
            defaults.indexing.hierarchical_l0_probes,
            DEFAULT_HIERARCHICAL_L0_PROBES
        );
        assert!(defaults.indexing.checkpoint_spill_dir.is_none());

        let hier = ServerConfig::from_json_str(
            r#"{"indexing":{"hierarchical_ivf":true,"hierarchical_l0_probes":8,"compact_candidates":"int8","checkpoint_spill_dir":"/tmp/spill"}}"#,
        )
        .unwrap();
        assert!(hier.indexing.hierarchical_ivf);
        assert_eq!(hier.indexing.hierarchical_l0_probes, 8);
        assert_eq!(
            hier.indexing.checkpoint_spill_dir.as_deref(),
            Some("/tmp/spill")
        );

        for invalid in [
            r#"{"indexing":{"hierarchical_l0_probes":0}}"#,
            r#"{"indexing":{"hierarchical_l0_probes":65}}"#,
            r#"{"indexing":{"max_l1_delta_segments":17}}"#,
            r#"{"indexing":{"default_index_shards":0}}"#,
            r#"{"indexing":{"default_index_shards":4097}}"#,
            r#"{"indexing":{"global_tree_shard_probes":0}}"#,
            r#"{"indexing":{"global_tree_shard_probes":4097}}"#,
            r#"{"storage":{"bucket_pool":[""]}}"#,
            r#"{"storage":{"bucket_pool":["b1","b1"]}}"#,
            r#"{"indexing":{"checkpoint_spill_dir":"   "}}"#,
            r#"{"indexing":{"hierarchical_ivf":true,"scaled_flat_centroids":true}}"#,
            r#"{"indexing":{"hierarchical_ivf":true,"compact_candidates":"one_bit"}}"#,
            r#"{"indexing":{"scaled_flat_centroids":true,"compact_candidates":"rabitq"}}"#,
            r#"{"indexing":{"hierarchical_ivf":true,"vector_only_checkpoints":false}}"#,
        ] {
            let err = ServerConfig::from_json_str(invalid).unwrap_err();
            assert!(matches!(err, Error::Invalid(_)), "{invalid}");
        }

        let rabitq = ServerConfig::from_json_str(
            r#"{"storage":{"bucket_pool":["b1","b2","b3","b4"]},"indexing":{"hierarchical_ivf":true,"compact_candidates":"rabitq","max_l1_delta_segments":12,"default_index_shards":16,"global_tree_shard_probes":12}}"#,
        )
        .unwrap();
        assert_eq!(rabitq.storage.bucket_pool, vec!["b1", "b2", "b3", "b4"]);
        assert_eq!(rabitq.indexing.compact_candidates, "rabitq");
        assert_eq!(rabitq.indexing.max_l1_delta_segments, 12);
        assert_eq!(rabitq.indexing.default_index_shards, 16);
        assert_eq!(rabitq.indexing.global_tree_shard_probes, 12);
        assert_eq!(
            defaults.indexing.max_l1_delta_segments,
            DEFAULT_MAX_L1_DELTA_SEGMENTS
        );
        assert_eq!(defaults.indexing.default_index_shards, DEFAULT_INDEX_SHARDS);
        assert_eq!(
            defaults.indexing.global_tree_shard_probes,
            DEFAULT_GLOBAL_TREE_SHARD_PROBES
        );
        assert!(defaults.storage.bucket_pool.is_empty());

        let high_cache = ServerConfig::from_json_str(
            r#"{"cache":{"checkpoint_mib":65536,"per_tenant_mib":65536,"disk_concurrency":128}}"#,
        )
        .unwrap();
        assert_eq!(high_cache.cache.checkpoint_mib, MAX_CHECKPOINT_CACHE_MIB);
        assert_eq!(high_cache.cache.per_tenant_mib, MAX_CHECKPOINT_CACHE_MIB);
        assert_eq!(
            high_cache.cache.disk_concurrency,
            MAX_DISK_CACHE_CONCURRENCY
        );

        for invalid in [
            r#"{"cache":{"checkpoint_mib":65537}}"#,
            r#"{"cache":{"per_tenant_mib":65537}}"#,
            r#"{"cache":{"disk_concurrency":0}}"#,
            r#"{"cache":{"disk_concurrency":129}}"#,
        ] {
            let err = ServerConfig::from_json_str(invalid).unwrap_err();
            assert!(matches!(err, Error::Invalid(_)), "{invalid}");
        }

        assert_eq!(defaults.server.worker_threads, None);
        assert_eq!(defaults.indexing.columnar_rerank, None);
        for valid in [
            r#"{"server":{"worker_threads":1},"indexing":{"columnar_rerank":"none"}}"#,
            r#"{"server":{"worker_threads":8},"indexing":{"columnar_rerank":"f32"}}"#,
            r#"{"server":{"worker_threads":256},"indexing":{"columnar_rerank":"f16"}}"#,
        ] {
            ServerConfig::from_json_str(valid).unwrap();
        }
        for invalid in [
            r#"{"server":{"worker_threads":0}}"#,
            r#"{"server":{"worker_threads":257}}"#,
            r#"{"indexing":{"columnar_rerank":"f64"}}"#,
            r#"{"indexing":{"columnar_rerank":""}}"#,
        ] {
            let err = ServerConfig::from_json_str(invalid).unwrap_err();
            assert!(matches!(err, Error::Invalid(_)), "{invalid}");
        }
    }
}
