//! Offline streaming bounded-RAM bulk shard loader CLI (`s3search-api bulk-load`).
use super::{
    CONDITIONAL_OPERATION_PERMITS, Engine, RuntimeRole, builder_cli, configured_cpu_with_resolver,
    configured_store_without_disk_with_placement, native_metadata_with_resolver,
};
use crate::{
    Error, Result,
    catalog::{Catalog, ObjectCatalog},
    checkpoint::{
        BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement, DEFAULT_BULK_BATCH_SIZE,
        DEFAULT_BULK_RESERVOIR_CAP, DEFAULT_BULK_SORT_RUN_BYTES, DEFAULT_BULK_WRITER_OWNER,
        DEFAULT_GLOBAL_TREE_L0_CLUSTERS, DEFAULT_GLOBAL_TREE_MULTI_ASSIGN,
        MAX_GLOBAL_READ_TREE_L0_CLUSTERS, bulk_load_shards,
    },
    config::server::{ConfigResolver, EnvLookup, ProcessEnv, ServerConfig},
    metadata::Metadata,
    model::Metric,
};
use s3v_format::{MAX_DIMENSION, VectorStoragePrecision, sharding::MAX_LOGICAL_SHARDS};
use s3v_objstore::ConditionalOperationBudget;
use std::{ffi::OsString, path::PathBuf, sync::Arc};
use tokio::sync::Semaphore;

const BULK_LOAD_USAGE: &str = "\
usage: s3search-api bulk-load [options]

Stream input vectors into tree-manifest Hierarchical IVF (RaBitQ/Int8/F32) shards
with bounded RAM and atomic generation-1 commit via metadata.seed_bulk_manifest.

Options:
  --config <path>                    ServerConfig JSON layer (repeatable; or S3SEARCH_CONFIG_FILE)
  --namespace <ns>                   Coordination metadata namespace (or bucket fallback if env/config sets coordination namespace)
  --metadata-namespace <ns>          Explicit coordination metadata namespace
  --tenant <tenant>                  Tenant identifier (default: default)
  --bucket <bucket>                  Vector bucket name (defaults to --namespace when coordination namespace is set, or S3SEARCH_BUCKET)
  --index <idx>                      Target logical index name (required)
  --shard-start <u16>                Inclusive start shard ordinal in [0, shard_count) (default: 0)
  --shard-end <u16>                  Exclusive end shard ordinal in (shard-start, shard_count]
                                     (half-open [shard-start, shard-end); default: shard-start + 1 if --shard-start is set, else shard_count)
  --input <spec>                     Input source: synthetic | fvecs:/path | jsonl:/path (required)
  --count <N>                        Total synthetic corpus size (required for synthetic) or max records cap
  --dim <D>                          Expected vector dimension 1..=4096 (validated against index schema)
  --encoding <rabitq|int8|f32>       Compact posting encoding (default: config or rabitq)
  --placement <key-hash|cluster-affinity> Shard key placement policy (default: key-hash)
  --metric <cosine|l2|euclidean>     Expected distance metric (validated against index schema; dot is rejected)
  --seed <u64>                       Deterministic seed for synthetic data and IVF training (default: 2026)
  --batch-size <N>                   Streaming assignment batch size 1..=65536 (default: 256)
  --reservoir-cap <N>                Bounded reservoir training cap 1..=65536 (default: 65536)
  --sort-run-bytes <N>               External merge-sort run buffer bytes >= 1024 (default: 16777216)
  --spill-dir <path>                 Encrypted local SSD spill directory (default: S3SEARCH_CHECKPOINT_SPILL_DIR or temp)
  --writer-owner <owner>             Writer owner identity (default: S3SEARCH_API_WRITER_OWNER, S3SEARCH_WRITER_OWNER, config, or s3search-bulk-loader)
  --local-rerank / --no-local-rerank Embed local 1 MiB rerank pages per L1 cluster (default: true for RaBitQ/Int8)
  --columnar-rerank <none|f32|f16>   Write metadata-free columnar rerank pages (requires local rerank and non-f32 encoding)
  --build-global-tree                Build and publish GlobalReadTree after seeding shards
  --global-tree-l0-clusters <N>      GlobalReadTree L0 clusters (default: 64)
  --global-tree-multi-assign <N>     GlobalReadTree shard multi-assign factor (default: 2)
  --repair-existing                  Re-upload a fresh checkpoint and publish generation+1 for an existing empty-WAL shard with matching doc count
  -h, --help                         Show this help message
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum BulkLoadAction {
    Help(&'static str),
    Run(Box<BulkLoadArgs>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BulkLoadArgs {
    pub(super) config_paths: Vec<PathBuf>,
    pub(super) namespace: Option<String>,
    pub(super) metadata_namespace: Option<String>,
    pub(super) tenant: Option<String>,
    pub(super) bucket: Option<String>,
    pub(super) index: String,
    pub(super) shard_start: Option<u16>,
    pub(super) shard_end: Option<u16>,
    pub(super) input: String,
    pub(super) count: Option<usize>,
    pub(super) dim: Option<usize>,
    pub(super) encoding: Option<BulkEncoding>,
    pub(super) placement: BulkPlacement,
    pub(super) metric: Option<Metric>,
    pub(super) seed: u64,
    pub(super) batch_size: usize,
    pub(super) reservoir_cap: usize,
    pub(super) sort_run_bytes: usize,
    pub(super) spill_dir: Option<PathBuf>,
    pub(super) writer_owner: Option<String>,
    pub(super) local_rerank: Option<bool>,
    pub(super) columnar_rerank: Option<Option<VectorStoragePrecision>>,
    pub(super) build_global_tree: bool,
    pub(super) global_tree_l0_clusters: usize,
    pub(super) global_tree_multi_assign: usize,
    pub(super) repair_existing: bool,
}

fn parse_metric_flag(raw: &str) -> Result<Metric> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cosine" => Ok(Metric::Cosine),
        "l2" | "euclidean" => Ok(Metric::Euclidean),
        "dot" | "dot_product" | "dotproduct" => Err(Error::Invalid(
            "dot metric is not supported; supported metrics are cosine and l2 (euclidean)".into(),
        )),
        other => Err(Error::Invalid(format!(
            "unsupported --metric '{other}'; expected cosine or l2 (euclidean)"
        ))),
    }
}

fn push_config_path(paths: &mut Vec<PathBuf>, raw: &str) -> Result<()> {
    if raw.is_empty() || raw.starts_with('-') {
        return Err(Error::Invalid("--config requires a valid file path".into()));
    }
    if paths.len() >= crate::config::server::MAX_CONFIG_LAYERS {
        return Err(Error::Invalid(format!(
            "--config supports at most {} layers",
            crate::config::server::MAX_CONFIG_LAYERS
        )));
    }
    paths.push(PathBuf::from(raw));
    Ok(())
}

fn resolve_env_config_paths<E: EnvLookup>(env: &E) -> Result<Vec<PathBuf>> {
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
                if paths.len() >= crate::config::server::MAX_CONFIG_LAYERS {
                    return Err(Error::Invalid(format!(
                        "S3SEARCH_CONFIG_FILE supports at most {} layers",
                        crate::config::server::MAX_CONFIG_LAYERS
                    )));
                }
                paths.push(PathBuf::from(trimmed));
            }
            Ok(paths)
        }
    }
}

pub(super) fn parse_bulk_load_args(
    args: &[OsString],
    role: RuntimeRole,
) -> Result<Option<BulkLoadAction>> {
    let mut pre_config_paths = Vec::new();
    let mut idx = 0usize;
    while idx < args.len() {
        let Some(arg) = args[idx].to_str() else {
            break;
        };
        if arg == "--config" {
            let val = args
                .get(idx + 1)
                .and_then(|s| s.to_str())
                .ok_or_else(|| Error::Invalid("--config requires a file path".into()))?;
            push_config_path(&mut pre_config_paths, val)?;
            idx += 2;
            continue;
        }
        if let Some(raw) = arg.strip_prefix("--config=") {
            push_config_path(&mut pre_config_paths, raw)?;
            idx += 1;
            continue;
        }
        break;
    }

    let Some(subcmd) = args.get(idx).and_then(|s| s.to_str()) else {
        return Ok(None);
    };
    if subcmd != "bulk-load" {
        return Ok(None);
    }
    if role == RuntimeRole::Query {
        return Err(Error::Invalid("s3search-query cannot run bulk-load".into()));
    }

    let mut config_paths = pre_config_paths;
    let mut namespace: Option<String> = None;
    let mut metadata_namespace: Option<String> = None;
    let mut tenant: Option<String> = None;
    let mut bucket: Option<String> = None;
    let mut index: Option<String> = None;
    let mut shard_start: Option<u16> = None;
    let mut shard_end: Option<u16> = None;
    let mut input: Option<String> = None;
    let mut count: Option<usize> = None;
    let mut dim: Option<usize> = None;
    let mut encoding: Option<BulkEncoding> = None;
    let mut placement = BulkPlacement::KeyHash;
    let mut metric: Option<Metric> = None;
    let mut seed: u64 = 2026;
    let mut batch_size: usize = DEFAULT_BULK_BATCH_SIZE;
    let mut reservoir_cap: usize = DEFAULT_BULK_RESERVOIR_CAP;
    let mut sort_run_bytes: usize = DEFAULT_BULK_SORT_RUN_BYTES;
    let mut spill_dir: Option<PathBuf> = None;
    let mut writer_owner: Option<String> = None;
    let mut local_rerank: Option<bool> = None;
    let mut columnar_rerank: Option<Option<VectorStoragePrecision>> = None;
    let mut build_global_tree = false;
    let mut global_tree_l0_clusters = DEFAULT_GLOBAL_TREE_L0_CLUSTERS;
    let mut global_tree_multi_assign = DEFAULT_GLOBAL_TREE_MULTI_ASSIGN;
    let mut repair_existing = false;

    let mut iter = args[idx + 1..].iter();
    while let Some(flag_os) = iter.next() {
        let flag = flag_os
            .to_str()
            .ok_or_else(|| Error::Invalid("CLI flag must be UTF-8".into()))?;
        if flag == "--help" || flag == "-h" {
            return Ok(Some(BulkLoadAction::Help(BULK_LOAD_USAGE)));
        }
        if flag == "--build-global-tree" {
            build_global_tree = true;
            continue;
        }
        if let Some(raw) = flag.strip_prefix("--build-global-tree=") {
            build_global_tree = raw.parse::<bool>().map_err(|_| {
                Error::Invalid("--build-global-tree=<bool> must be true or false".into())
            })?;
            continue;
        }
        if flag == "--repair-existing" {
            repair_existing = true;
            continue;
        }
        if let Some(raw) = flag.strip_prefix("--repair-existing=") {
            repair_existing = raw.parse::<bool>().map_err(|_| {
                Error::Invalid("--repair-existing=<bool> must be true or false".into())
            })?;
            continue;
        }
        if flag == "--local-rerank" {
            local_rerank = Some(true);
            continue;
        }
        if flag == "--no-local-rerank" {
            local_rerank = Some(false);
            continue;
        }
        if let Some(raw) = flag.strip_prefix("--config=") {
            push_config_path(&mut config_paths, raw)?;
            continue;
        }

        let (flag_name, inline_val) = match flag.split_once('=') {
            Some((name, val)) => (name, Some(val)),
            None => (flag, None),
        };
        let val = match inline_val {
            Some(v) => v,
            None => iter
                .next()
                .and_then(|v| v.to_str())
                .ok_or_else(|| Error::Invalid(format!("missing value for {flag_name}")))?,
        };
        match flag_name {
            "--config" => push_config_path(&mut config_paths, val)?,
            "--namespace" => namespace = Some(val.to_owned()),
            "--metadata-namespace" => metadata_namespace = Some(val.to_owned()),
            "--tenant" => tenant = Some(val.to_owned()),
            "--bucket" => bucket = Some(val.to_owned()),
            "--index" => index = Some(val.to_owned()),
            "--shard-start" => {
                shard_start = Some(
                    val.parse::<u16>()
                        .map_err(|_| Error::Invalid("invalid --shard-start integer".into()))?,
                );
            }
            "--shard-end" => {
                shard_end = Some(
                    val.parse::<u16>()
                        .map_err(|_| Error::Invalid("invalid --shard-end integer".into()))?,
                );
            }
            "--input" => input = Some(val.to_owned()),
            "--count" => {
                count = Some(
                    val.parse::<usize>()
                        .map_err(|_| Error::Invalid("invalid --count integer".into()))?,
                );
            }
            "--dim" => {
                let d = val
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("invalid --dim integer".into()))?;
                if !(1..=MAX_DIMENSION).contains(&d) {
                    return Err(Error::Invalid(format!("--dim must be 1..={MAX_DIMENSION}")));
                }
                dim = Some(d);
            }
            "--encoding" => encoding = Some(BulkEncoding::parse(val)?),
            "--placement" => placement = BulkPlacement::parse(val)?,
            "--metric" => metric = Some(parse_metric_flag(val)?),
            "--seed" => {
                seed = val
                    .parse::<u64>()
                    .map_err(|_| Error::Invalid("invalid --seed integer".into()))?;
            }
            "--batch-size" => {
                batch_size = val
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("invalid --batch-size integer".into()))?;
            }
            "--reservoir-cap" => {
                reservoir_cap = val
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("invalid --reservoir-cap integer".into()))?;
            }
            "--sort-run-bytes" => {
                sort_run_bytes = val
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("invalid --sort-run-bytes integer".into()))?;
            }
            "--spill-dir" => {
                if val.is_empty() {
                    return Err(Error::Invalid("--spill-dir cannot be empty".into()));
                }
                spill_dir = Some(PathBuf::from(val));
            }
            "--writer-owner" => {
                s3v_format::layout::validate_resource_id(val)?;
                writer_owner = Some(val.to_owned());
            }
            "--columnar-rerank" => {
                columnar_rerank = Some(Engine::parse_columnar_rerank(val)?);
            }
            "--global-tree-l0-clusters" => {
                global_tree_l0_clusters = val
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("invalid --global-tree-l0-clusters".into()))?;
            }
            "--global-tree-multi-assign" => {
                global_tree_multi_assign = val
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("invalid --global-tree-multi-assign".into()))?;
            }
            other => {
                return Err(Error::Invalid(format!("unknown bulk-load flag: {other}")));
            }
        }
    }

    let index = index
        .filter(|v| !v.is_empty())
        .ok_or_else(|| Error::Invalid("bulk-load requires --index <idx>".into()))?;
    let input = input.filter(|v| !v.is_empty()).ok_or_else(|| {
        Error::Invalid("bulk-load requires --input <synthetic|fvecs:/path|jsonl:/path>".into())
    })?;
    // Validate input syntax early so malformed flags fail before network/store setup.
    let _ = BulkInputSource::parse(&input, count)?;

    if let Some(start) = shard_start
        && (start as usize) >= MAX_LOGICAL_SHARDS
    {
        return Err(Error::Invalid(format!(
            "--shard-start must be < {MAX_LOGICAL_SHARDS}"
        )));
    }
    if let Some(end) = shard_end
        && (end as usize) > MAX_LOGICAL_SHARDS
    {
        return Err(Error::Invalid(format!(
            "--shard-end must be <= {MAX_LOGICAL_SHARDS}"
        )));
    }
    if let (Some(start), Some(end)) = (shard_start, shard_end)
        && start >= end
    {
        return Err(Error::Invalid(
            "--shard-end must be > --shard-start (half-open range [shard-start, shard-end))".into(),
        ));
    }
    if batch_size == 0 || batch_size > 65_536 {
        return Err(Error::Invalid("--batch-size must be 1..=65536".into()));
    }
    if reservoir_cap == 0 || reservoir_cap > DEFAULT_BULK_RESERVOIR_CAP {
        return Err(Error::Invalid(format!(
            "--reservoir-cap must be 1..={DEFAULT_BULK_RESERVOIR_CAP}"
        )));
    }
    if sort_run_bytes < 1024 {
        return Err(Error::Invalid("--sort-run-bytes must be >= 1024".into()));
    }
    if !(1..=MAX_GLOBAL_READ_TREE_L0_CLUSTERS).contains(&global_tree_l0_clusters) {
        return Err(Error::Invalid(format!(
            "--global-tree-l0-clusters must be 1..={MAX_GLOBAL_READ_TREE_L0_CLUSTERS}"
        )));
    }
    if !(1..=MAX_GLOBAL_READ_TREE_L0_CLUSTERS).contains(&global_tree_multi_assign) {
        return Err(Error::Invalid(format!(
            "--global-tree-multi-assign must be 1..={MAX_GLOBAL_READ_TREE_L0_CLUSTERS}"
        )));
    }
    if matches!(columnar_rerank, Some(Some(_)))
        && (local_rerank == Some(false) || encoding == Some(BulkEncoding::F32))
    {
        return Err(Error::Invalid(
            "--columnar-rerank requires local rerank and a compact encoding (not f32)".into(),
        ));
    }

    Ok(Some(BulkLoadAction::Run(Box::new(BulkLoadArgs {
        config_paths,
        namespace,
        metadata_namespace,
        tenant,
        bucket,
        index,
        shard_start,
        shard_end,
        input,
        count,
        dim,
        encoding,
        placement,
        metric,
        seed,
        batch_size,
        reservoir_cap,
        sort_run_bytes,
        spill_dir,
        writer_owner,
        local_rerank,
        columnar_rerank,
        build_global_tree,
        global_tree_l0_clusters,
        global_tree_multi_assign,
        repair_existing,
    }))))
}

fn resolve_metadata_namespace<E: EnvLookup>(
    cmd: &BulkLoadArgs,
    resolver: &ConfigResolver<'_, E>,
) -> Result<(String, Option<String>)> {
    let env_or_cfg_coord =
        if let Some(ns) = resolver.optional("S3SEARCH_METADATA_NAMESPACE", None)? {
            Some(ns)
        } else {
            resolver.optional(
                "S3SEARCH_NAMESPACE",
                resolver.config().storage.namespace.as_deref(),
            )?
        };

    if let Some(explicit_meta) = &cmd.metadata_namespace {
        return Ok((explicit_meta.clone(), cmd.namespace.clone()));
    }
    if cmd.bucket.is_some() {
        let coord = cmd
            .namespace
            .clone()
            .or(env_or_cfg_coord)
            .ok_or_else(|| {
                Error::Invalid(
                    "bulk-load requires --namespace, S3SEARCH_METADATA_NAMESPACE, or S3SEARCH_NAMESPACE"
                        .into(),
                )
            })?;
        return Ok((coord, None));
    }
    match (&cmd.namespace, env_or_cfg_coord) {
        (Some(ns), Some(coord)) => Ok((coord, Some(ns.clone()))),
        (Some(ns), None) => Ok((ns.clone(), None)),
        (None, Some(coord)) => Ok((coord, None)),
        (None, None) => Err(Error::Invalid(
            "bulk-load requires --namespace, S3SEARCH_METADATA_NAMESPACE, or S3SEARCH_NAMESPACE"
                .into(),
        )),
    }
}

fn resolve_bulk_writer_owner<E: EnvLookup>(
    explicit: Option<&str>,
    resolver: &ConfigResolver<'_, E>,
) -> Result<String> {
    let owner = if let Some(owner) = explicit {
        owner.to_owned()
    } else if let Some(owner) = resolver.optional("S3SEARCH_API_WRITER_OWNER", None)? {
        owner
    } else if let Some(owner) = resolver.optional(
        "S3SEARCH_WRITER_OWNER",
        resolver.config().server.writer_owner.as_deref(),
    )? {
        owner
    } else {
        DEFAULT_BULK_WRITER_OWNER.to_owned()
    };
    crate::cell_placement::validate_base_writer_owner(&owner)?;
    Ok(owner)
}

pub(super) fn resolve_bulk_columnar_rerank<E: EnvLookup>(
    explicit: Option<Option<VectorStoragePrecision>>,
    resolver: &ConfigResolver<'_, E>,
    local_rerank: bool,
    encoding: BulkEncoding,
) -> Result<Option<VectorStoragePrecision>> {
    let precision = match explicit {
        Some(precision) => precision,
        None => match resolver.optional(
            "S3SEARCH_COLUMNAR_RERANK",
            resolver.config().indexing.columnar_rerank.as_deref(),
        )? {
            None => None,
            Some(raw) => Engine::parse_columnar_rerank(&raw)?,
        },
    };
    if precision.is_some() && (!local_rerank || encoding == BulkEncoding::F32) {
        return Err(Error::Invalid(
            "--columnar-rerank requires local rerank and a compact encoding (not f32)".into(),
        ));
    }
    Ok(precision)
}

pub(super) async fn execute_bulk_load(action: BulkLoadAction) -> Result<String> {
    let cmd = match action {
        BulkLoadAction::Help(usage) => return Ok(usage.to_owned()),
        BulkLoadAction::Run(args) => args,
    };

    let config_paths = if cmd.config_paths.is_empty() {
        resolve_env_config_paths(&ProcessEnv)?
    } else {
        cmd.config_paths.clone()
    };
    let server_config = if config_paths.is_empty() {
        None
    } else {
        Some(ServerConfig::load_from_paths(&config_paths)?)
    };
    let resolver = ConfigResolver::new(server_config.as_ref(), &ProcessEnv);

    let (coord_namespace, bucket_from_ns) = resolve_metadata_namespace(&cmd, &resolver)?;
    let tenant = cmd.tenant.clone().unwrap_or_else(|| "default".to_owned());
    let bucket = match cmd.bucket.clone().or(bucket_from_ns) {
        Some(b) => b,
        None => resolver.required(
            "S3SEARCH_BUCKET",
            resolver.config().storage.bucket.as_deref(),
        )?,
    };

    let codec = builder_cli::load_optional_codec(&tenant).await?;
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let (store, buckets, placement_observer) =
        configured_store_without_disk_with_placement(&resolver, codec.clone(), metrics.clone())?;
    let conditional_limit = resolver.usize_in(
        "S3SEARCH_MAX_CONDITIONAL_OPERATIONS",
        2..=1024,
        CONDITIONAL_OPERATION_PERMITS,
    )?;
    let conditional_budget = ConditionalOperationBudget::from_shared_operations(Arc::new(
        Semaphore::new(conditional_limit),
    ));
    let read_backend = store.read_backend();
    let metadata = Arc::new(
        native_metadata_with_resolver(
            &resolver,
            store.conditional_backend(),
            &coord_namespace,
            codec.clone(),
            &conditional_budget,
        )?
        .with_read_backend(read_backend.clone())
        .with_spaces_etags(store.uses_spaces_etags()),
    );
    let mut catalog = ObjectCatalog::new(
        store.conditional_backend(),
        &coord_namespace,
        codec,
        metadata.clone() as Arc<dyn Metadata>,
    )?
    .with_read_backend(read_backend)
    .with_spaces_etags(store.uses_spaces_etags())
    .with_shared_conditional_budget(&conditional_budget)
    .with_bucket_pool(buckets);
    if let Some(observer) = placement_observer {
        catalog = catalog.with_placement_observer(observer);
    }

    let record = catalog
        .get_index(&tenant, &bucket, &cmd.index)
        .await
        .map_err(|err| Error::Invalid(format!("bulk-load target index lookup failed: {err}")))?;

    if let Some(dim) = cmd.dim
        && record.schema.dimension != dim
    {
        return Err(Error::Invalid(format!(
            "--dim {dim} does not match index schema dimension {}",
            record.schema.dimension
        )));
    }
    if let Some(metric) = cmd.metric
        && record.schema.metric != metric
    {
        return Err(Error::Invalid(format!(
            "--metric {:?} does not match index schema metric {:?}",
            metric, record.schema.metric
        )));
    }

    let shard_count = record.shard_count();
    let shard_start = cmd.shard_start.unwrap_or(0);
    let shard_end = match cmd.shard_end {
        Some(end) => end,
        None if cmd.shard_start.is_some() => shard_start
            .checked_add(1)
            .ok_or_else(|| Error::Invalid("shard_start overflow".into()))?,
        None => u16::try_from(shard_count)
            .map_err(|_| Error::Invalid("shard_count exceeds u16".into()))?,
    };
    if shard_start >= shard_end || (shard_end as usize) > shard_count {
        return Err(Error::Invalid(format!(
            "invalid half-open shard range [{shard_start}, {shard_end}) for index '{}' with {shard_count} shards (max {MAX_LOGICAL_SHARDS})",
            record.name
        )));
    }

    let encoding = match cmd.encoding {
        Some(enc) => enc,
        None => match resolver
            .optional(
                "S3SEARCH_COMPACT_CANDIDATES",
                Some(resolver.config().indexing.compact_candidates.as_str()),
            )?
            .as_deref()
        {
            Some("int8") => BulkEncoding::Int8,
            Some("exrabitq2") => BulkEncoding::ExRaBitQ2,
            Some("exrabitq4") => BulkEncoding::ExRaBitQ4,
            Some("rabitq") | Some("none") | None => BulkEncoding::RaBitQ,
            Some("one-bit" | "one_bit") => {
                return Err(Error::Invalid(
                    "bulk-load hierarchical IVF supports rabitq, exrabitq2, exrabitq4, int8, or f32 (not one-bit)"
                        .into(),
                ));
            }
            Some(other) => {
                return Err(Error::Invalid(format!(
                    "unsupported compact_candidates setting '{other}'"
                )));
            }
        },
    };
    let local_rerank = cmd
        .local_rerank
        .unwrap_or(!matches!(encoding, BulkEncoding::F32));
    let columnar_rerank =
        resolve_bulk_columnar_rerank(cmd.columnar_rerank, &resolver, local_rerank, encoding)?;

    let spill_dir = match &cmd.spill_dir {
        Some(dir) => Some(dir.clone()),
        None => resolver.optional_os(
            "S3SEARCH_CHECKPOINT_SPILL_DIR",
            resolver.config().indexing.checkpoint_spill_dir.as_deref(),
        ),
    };
    let writer_owner = resolve_bulk_writer_owner(cmd.writer_owner.as_deref(), &resolver)?;

    let (_, cpu) = configured_cpu_with_resolver(&resolver)?;
    let input_source = BulkInputSource::parse(&cmd.input, cmd.count)?;
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        seed: cmd.seed,
        ..Default::default()
    };

    let bulk_config = BulkLoadConfig {
        encoding,
        placement: cmd.placement,
        local_rerank,
        columnar_rerank,
        seed: cmd.seed,
        batch_size: cmd.batch_size,
        reservoir_cap: cmd.reservoir_cap,
        sort_run_bytes: cmd.sort_run_bytes,
        spill_dir,
        writer_owner,
        hierarchical_options: hier_opts,
        repair_existing: cmd.repair_existing,
        ..BulkLoadConfig::default()
    };

    let global_tree_wal_budget = if cmd.build_global_tree {
        Some(super::builder_cli::configured_global_tree_wal_budget()?)
    } else {
        None
    };

    let mut report = bulk_load_shards(
        &store,
        metadata.as_ref(),
        &record,
        shard_start,
        shard_end,
        &input_source,
        &bulk_config,
        cpu,
        metrics,
    )
    .await?;

    if cmd.build_global_tree {
        let shard_count = record.shard_count();
        let full_range = shard_start == 0 && shard_end as usize == shard_count;
        let in_memory_reps = if full_range
            && report.shards.len() == shard_count
            && report.shards.iter().all(|s| {
                s.l0_centers.as_ref().is_some_and(|c| !c.is_empty()) && s.manifest.is_some()
            }) {
            let mut reps = Vec::with_capacity(shard_count);
            let mut digests = Vec::with_capacity(shard_count);
            for s in &mut report.shards {
                reps.push(s.l0_centers.take().expect("checked non-empty reps"));
                digests.push(
                    s.manifest
                        .as_ref()
                        .expect("checked manifest")
                        .object
                        .sha256
                        .clone(),
                );
            }
            Some((reps, digests))
        } else {
            None
        };

        let head = if let Some((per_shard_reps, shard_manifest_digests)) = in_memory_reps {
            crate::checkpoint::build_and_publish_global_read_tree_from_representatives_with_partition_map(
                &store,
                &record.id.tenant,
                &record.id.index,
                &record.schema,
                record.effective_shards(),
                per_shard_reps,
                shard_manifest_digests,
                cmd.global_tree_l0_clusters,
                cmd.global_tree_multi_assign,
                record.virtual_partition_map.as_ref(),
            )
            .await?
        } else {
            let wal_budget = global_tree_wal_budget
                .as_ref()
                .expect("validated before bulk_load_shards when build_global_tree is true");
            crate::checkpoint::build_and_publish_global_read_tree_with_partition_map_and_budget(
                &store,
                metadata.as_ref(),
                &record.id.tenant,
                &record.id.index,
                &record.schema,
                record.effective_shards(),
                cmd.global_tree_l0_clusters,
                cmd.global_tree_multi_assign,
                record.virtual_partition_map.as_ref(),
                Some(wal_budget),
            )
            .await?
        };
        report.global_read_tree = Some(head);
    }

    Ok(serde_json::to_string_pretty(&report)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bulk_load_args_supports_flags_config_and_rejects_query_role() {
        let raw = vec![
            OsString::from("--config"),
            OsString::from("/tmp/server.json"),
            OsString::from("bulk-load"),
            OsString::from("--namespace"),
            OsString::from("prod-ns"),
            OsString::from("--tenant"),
            OsString::from("acme"),
            OsString::from("--bucket"),
            OsString::from("vectors"),
            OsString::from("--index"),
            OsString::from("docs"),
            OsString::from("--shard-start"),
            OsString::from("4"),
            OsString::from("--shard-end"),
            OsString::from("8"),
            OsString::from("--input"),
            OsString::from("synthetic"),
            OsString::from("--count"),
            OsString::from("10000"),
            OsString::from("--dim"),
            OsString::from("768"),
            OsString::from("--encoding"),
            OsString::from("rabitq"),
            OsString::from("--placement"),
            OsString::from("cluster-affinity"),
            OsString::from("--metric"),
            OsString::from("l2"),
            OsString::from("--seed"),
            OsString::from("42"),
            OsString::from("--batch-size"),
            OsString::from("512"),
            OsString::from("--build-global-tree"),
        ];
        assert!(parse_bulk_load_args(&raw, RuntimeRole::Query).is_err());
        let BulkLoadAction::Run(parsed) = parse_bulk_load_args(&raw, RuntimeRole::Api)
            .unwrap()
            .unwrap()
        else {
            panic!("expected Run action");
        };
        assert_eq!(parsed.config_paths, vec![PathBuf::from("/tmp/server.json")]);
        assert_eq!(parsed.namespace.as_deref(), Some("prod-ns"));
        assert_eq!(parsed.tenant.as_deref(), Some("acme"));
        assert_eq!(parsed.bucket.as_deref(), Some("vectors"));
        assert_eq!(parsed.index, "docs");
        assert_eq!(parsed.shard_start, Some(4));
        assert_eq!(parsed.shard_end, Some(8));
        assert_eq!(parsed.input, "synthetic");
        assert_eq!(parsed.count, Some(10000));
        assert_eq!(parsed.dim, Some(768));
        assert_eq!(parsed.encoding, Some(BulkEncoding::RaBitQ));
        assert_eq!(parsed.placement, BulkPlacement::ClusterAffinity);
        assert_eq!(parsed.metric, Some(Metric::Euclidean));
        assert_eq!(parsed.seed, 42);
        assert_eq!(parsed.batch_size, 512);
        assert!(parsed.build_global_tree);
        assert!(!parsed.repair_existing);
    }

    #[test]
    fn parse_bulk_load_args_supports_repair_existing_flag() {
        let base = vec![
            OsString::from("bulk-load"),
            OsString::from("--index"),
            OsString::from("docs"),
            OsString::from("--input"),
            OsString::from("synthetic"),
            OsString::from("--count"),
            OsString::from("10"),
        ];

        let BulkLoadAction::Run(default_parsed) = parse_bulk_load_args(&base, RuntimeRole::Api)
            .unwrap()
            .unwrap()
        else {
            panic!("expected Run action");
        };
        assert!(!default_parsed.repair_existing);

        let mut bare = base.clone();
        bare.push(OsString::from("--repair-existing"));
        let BulkLoadAction::Run(bare_parsed) = parse_bulk_load_args(&bare, RuntimeRole::Api)
            .unwrap()
            .unwrap()
        else {
            panic!("expected Run action");
        };
        assert!(bare_parsed.repair_existing);

        let mut eq_true = base.clone();
        eq_true.push(OsString::from("--repair-existing=true"));
        let BulkLoadAction::Run(eq_true_parsed) = parse_bulk_load_args(&eq_true, RuntimeRole::Api)
            .unwrap()
            .unwrap()
        else {
            panic!("expected Run action");
        };
        assert!(eq_true_parsed.repair_existing);

        let mut eq_false = base.clone();
        eq_false.push(OsString::from("--repair-existing=false"));
        let BulkLoadAction::Run(eq_false_parsed) =
            parse_bulk_load_args(&eq_false, RuntimeRole::Api)
                .unwrap()
                .unwrap()
        else {
            panic!("expected Run action");
        };
        assert!(!eq_false_parsed.repair_existing);

        let mut bogus = base;
        bogus.push(OsString::from("--repair-existing=bogus"));
        assert!(matches!(
            parse_bulk_load_args(&bogus, RuntimeRole::Api),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn parse_bulk_load_args_validates_shard_bounds_dim_metric_and_help() {
        let help = vec![OsString::from("bulk-load"), OsString::from("--help")];
        assert!(matches!(
            parse_bulk_load_args(&help, RuntimeRole::Api).unwrap(),
            Some(BulkLoadAction::Help(_))
        ));

        let bad_range = vec![
            OsString::from("bulk-load"),
            OsString::from("--index"),
            OsString::from("docs"),
            OsString::from("--input"),
            OsString::from("synthetic"),
            OsString::from("--count"),
            OsString::from("10"),
            OsString::from("--shard-start"),
            OsString::from("4"),
            OsString::from("--shard-end"),
            OsString::from("4"),
        ];
        assert!(parse_bulk_load_args(&bad_range, RuntimeRole::Api).is_err());

        let over_max_shards = vec![
            OsString::from("bulk-load"),
            OsString::from("--index"),
            OsString::from("docs"),
            OsString::from("--input"),
            OsString::from("synthetic"),
            OsString::from("--count"),
            OsString::from("10"),
            OsString::from("--shard-end"),
            OsString::from((MAX_LOGICAL_SHARDS + 1).to_string()),
        ];
        assert!(parse_bulk_load_args(&over_max_shards, RuntimeRole::Api).is_err());

        let dot_metric = vec![
            OsString::from("bulk-load"),
            OsString::from("--index"),
            OsString::from("docs"),
            OsString::from("--input"),
            OsString::from("synthetic"),
            OsString::from("--count"),
            OsString::from("10"),
            OsString::from("--metric"),
            OsString::from("dot"),
        ];
        assert!(parse_bulk_load_args(&dot_metric, RuntimeRole::Api).is_err());

        let bad_dim = vec![
            OsString::from("bulk-load"),
            OsString::from("--index"),
            OsString::from("docs"),
            OsString::from("--input"),
            OsString::from("synthetic"),
            OsString::from("--count"),
            OsString::from("10"),
            OsString::from("--dim"),
            OsString::from("4097"),
        ];
        assert!(parse_bulk_load_args(&bad_dim, RuntimeRole::Api).is_err());

        let bad_placement = vec![
            OsString::from("bulk-load"),
            OsString::from("--index"),
            OsString::from("docs"),
            OsString::from("--input"),
            OsString::from("synthetic"),
            OsString::from("--count"),
            OsString::from("10"),
            OsString::from("--placement"),
            OsString::from("invalid-mode"),
        ];
        assert!(parse_bulk_load_args(&bad_placement, RuntimeRole::Api).is_err());

        let unrelated = vec![OsString::from("build-global-tree")];
        assert!(
            parse_bulk_load_args(&unrelated, RuntimeRole::Api)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn resolve_bulk_writer_owner_honors_precedence_table() {
        struct WriterOwnerCase<'a> {
            name: &'a str,
            explicit: Option<&'a str>,
            api_env: Option<&'a str>,
            legacy_env: Option<&'a str>,
            cfg_owner: Option<&'a str>,
            expected: &'a str,
        }

        let cases = [
            WriterOwnerCase {
                name: "explicit CLI beats api env, legacy env, and config",
                explicit: Some("cli-owner"),
                api_env: Some("writer-api"),
                legacy_env: Some("writer-legacy"),
                cfg_owner: Some("config-owner"),
                expected: "cli-owner",
            },
            WriterOwnerCase {
                name: "S3SEARCH_API_WRITER_OWNER beats legacy env and config",
                explicit: None,
                api_env: Some("writer-1"),
                legacy_env: Some("writer-legacy"),
                cfg_owner: Some("config-owner"),
                expected: "writer-1",
            },
            WriterOwnerCase {
                name: "S3SEARCH_WRITER_OWNER beats config",
                explicit: None,
                api_env: None,
                legacy_env: Some("writer-legacy"),
                cfg_owner: Some("config-owner"),
                expected: "writer-legacy",
            },
            WriterOwnerCase {
                name: "ServerConfig writer_owner beats default",
                explicit: None,
                api_env: None,
                legacy_env: None,
                cfg_owner: Some("config-owner"),
                expected: "config-owner",
            },
            WriterOwnerCase {
                name: "falls back to DEFAULT_BULK_WRITER_OWNER when unset",
                explicit: None,
                api_env: None,
                legacy_env: None,
                cfg_owner: None,
                expected: DEFAULT_BULK_WRITER_OWNER,
            },
        ];

        for case in &cases {
            let mut env = std::collections::BTreeMap::new();
            if let Some(val) = case.api_env {
                env.insert("S3SEARCH_API_WRITER_OWNER".to_owned(), val.to_owned());
            }
            if let Some(val) = case.legacy_env {
                env.insert("S3SEARCH_WRITER_OWNER".to_owned(), val.to_owned());
            }
            let mut cfg = ServerConfig::default();
            cfg.server.writer_owner = case.cfg_owner.map(str::to_owned);
            let resolver = ConfigResolver::new(Some(&cfg), &env);
            let actual = resolve_bulk_writer_owner(case.explicit, &resolver).expect(case.name);
            assert_eq!(actual, case.expected, "{}", case.name);
        }

        let max_valid = "l".repeat(crate::cell_placement::MAX_BASE_WRITER_OWNER_LEN);
        let empty_env = std::collections::BTreeMap::new();
        let default_resolver = ConfigResolver::new(None, &empty_env);
        assert_eq!(
            resolve_bulk_writer_owner(Some(&max_valid), &default_resolver).unwrap(),
            max_valid
        );

        let too_long = "l".repeat(crate::cell_placement::MAX_BASE_WRITER_OWNER_LEN + 1);
        for bad in [too_long.as_str(), "cf99__loader"] {
            assert!(matches!(
                resolve_bulk_writer_owner(Some(bad), &default_resolver),
                Err(Error::Invalid(_))
            ));
            let mut env = std::collections::BTreeMap::new();
            env.insert("S3SEARCH_API_WRITER_OWNER".to_owned(), bad.to_owned());
            let env_resolver = ConfigResolver::new(None, &env);
            assert!(matches!(
                resolve_bulk_writer_owner(None, &env_resolver),
                Err(Error::Invalid(_))
            ));
        }
    }
}
