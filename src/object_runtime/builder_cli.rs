//! Offline Ephemeral Builder CLI helpers for decoupled Global Read Tree builds.
use super::{
    CONDITIONAL_OPERATION_PERMITS, RuntimeRole, configured_cpu,
    configured_store_without_disk_with_placement_env, encryption_profile_with_budgets, integer,
    native_metadata, optional, required,
};
use crate::{
    Error, Result,
    catalog::{Catalog, ObjectCatalog},
    checkpoint::{
        DEFAULT_GLOBAL_TREE_L0_CLUSTERS, DEFAULT_GLOBAL_TREE_MULTI_ASSIGN,
        MAX_GLOBAL_READ_TREE_L0_CLUSTERS,
    },
    crypto::EnvelopeCodec,
    key_config::KeyProfile,
    metadata::Metadata,
};
use s3v_objstore::ConditionalOperationBudget;
use std::{ffi::OsString, path::Path, sync::Arc, time::Duration};
use tokio::sync::Semaphore;

const DEFAULT_GLOBAL_TREE_DECODED_VALUE_MIB: usize = 512;

fn resolve_global_tree_decoded_value_mib(raw: Option<&str>) -> Result<usize> {
    let max_mib = crate::query::snapshot::MAX_WAL_BATCH_BUDGET_BYTES / 1024 / 1024;
    let Some(raw) = raw.filter(|v| !v.is_empty()) else {
        return Ok(DEFAULT_GLOBAL_TREE_DECODED_VALUE_MIB);
    };
    let parsed = raw.parse::<usize>().map_err(|_| {
        Error::Invalid(format!(
            "S3SEARCH_DECODED_VALUE_MEMORY_MIB must be 1..={max_mib}"
        ))
    })?;
    if !(1..=max_mib).contains(&parsed) {
        return Err(Error::Invalid(format!(
            "S3SEARCH_DECODED_VALUE_MEMORY_MIB must be 1..={max_mib}"
        )));
    }
    Ok(parsed)
}

pub(super) fn configured_global_tree_wal_budget()
-> Result<crate::query::snapshot::SharedWalBatchBudget> {
    let raw = optional("S3SEARCH_DECODED_VALUE_MEMORY_MIB")?;
    let mib = resolve_global_tree_decoded_value_mib(raw.as_deref())?;
    crate::query::snapshot::decoded_wal_batch_budget(
        (mib as u64) * 1024 * 1024,
        Arc::new(crate::metrics::Metrics::default()),
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BuildGlobalTreeArgs {
    pub(super) tenant: String,
    pub(super) bucket: String,
    pub(super) index: String,
    pub(super) l0_clusters: usize,
    pub(super) multi_assign: usize,
}

pub(super) fn parse_build_global_tree_args(
    args: &[OsString],
    role: RuntimeRole,
) -> Result<Option<BuildGlobalTreeArgs>> {
    let Some(first) = args.first().and_then(|s| s.to_str()) else {
        return Ok(None);
    };
    if first != "build-global-tree" {
        return Ok(None);
    }
    if role == RuntimeRole::Query {
        return Err(Error::Invalid(
            "s3search-query cannot run build-global-tree".into(),
        ));
    }

    let mut tenant: Option<String> = None;
    let mut bucket: Option<String> = None;
    let mut index: Option<String> = None;
    let mut l0_clusters = DEFAULT_GLOBAL_TREE_L0_CLUSTERS;
    let mut multi_assign = DEFAULT_GLOBAL_TREE_MULTI_ASSIGN;

    let mut iter = args[1..].iter();
    while let Some(flag_os) = iter.next() {
        let flag = flag_os
            .to_str()
            .ok_or_else(|| Error::Invalid("CLI flag must be UTF-8".into()))?;
        let val = iter
            .next()
            .and_then(|v| v.to_str())
            .ok_or_else(|| Error::Invalid(format!("missing value for {flag}")))?;
        match flag {
            "--tenant" => tenant = Some(val.to_owned()),
            "--bucket" => bucket = Some(val.to_owned()),
            "--index" => index = Some(val.to_owned()),
            "--l0-clusters" => {
                l0_clusters = val
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("invalid --l0-clusters integer".into()))?;
            }
            "--multi-assign" => {
                multi_assign = val
                    .parse::<usize>()
                    .map_err(|_| Error::Invalid("invalid --multi-assign integer".into()))?;
            }
            other => {
                return Err(Error::Invalid(format!(
                    "unknown build-global-tree flag: {other}"
                )));
            }
        }
    }

    let tenant = tenant
        .filter(|v| !v.is_empty())
        .ok_or_else(|| Error::Invalid("build-global-tree requires --tenant <tenant>".into()))?;
    let bucket = bucket
        .filter(|v| !v.is_empty())
        .ok_or_else(|| Error::Invalid("build-global-tree requires --bucket <bucket>".into()))?;
    let index = index
        .filter(|v| !v.is_empty())
        .ok_or_else(|| Error::Invalid("build-global-tree requires --index <index>".into()))?;
    if !(1..=MAX_GLOBAL_READ_TREE_L0_CLUSTERS).contains(&l0_clusters) {
        return Err(Error::Invalid(format!(
            "--l0-clusters must be 1..={MAX_GLOBAL_READ_TREE_L0_CLUSTERS}"
        )));
    }
    if !(1..=MAX_GLOBAL_READ_TREE_L0_CLUSTERS).contains(&multi_assign) {
        return Err(Error::Invalid(format!(
            "--multi-assign must be 1..={MAX_GLOBAL_READ_TREE_L0_CLUSTERS}"
        )));
    }

    Ok(Some(BuildGlobalTreeArgs {
        tenant,
        bucket,
        index,
        l0_clusters,
        multi_assign,
    }))
}

pub(super) async fn load_optional_codec(tenant: &str) -> Result<Option<Arc<EnvelopeCodec>>> {
    if let Some(root) = optional("S3SEARCH_TENANT_KEY_ROOT")? {
        let (cpu_tasks, cpu) = configured_cpu()?;
        let crypto_operations = integer(
            "S3SEARCH_MAX_CRYPTO_OPERATIONS",
            1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
            super::default_crypto_operations(cpu_tasks),
        )?;
        let wait = Duration::from_millis(integer(
            "S3SEARCH_ENCRYPT_CPU_WAIT_MS",
            0..=super::MAX_ADMITTED_WAIT_MS,
            super::DEFAULT_ADMITTED_WAIT_MS,
        )? as u64);
        let (codec, _) =
            KeyProfile::directory_codec(Path::new(&root), Some(cpu), wait, crypto_operations)?;
        return Ok(Some(codec));
    }
    if optional("S3SEARCH_ENCRYPTION_CONFIG_FILE")?.is_none()
        && optional("S3SEARCH_TENANT_KEY_PROFILE_FILE")?.is_none()
    {
        return Ok(None);
    }
    let tenant_set = std::iter::once(tenant.to_owned()).collect();
    let (cpu_tasks, cpu) = configured_cpu()?;
    let crypto_operations = integer(
        "S3SEARCH_MAX_CRYPTO_OPERATIONS",
        1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
        super::default_crypto_operations(cpu_tasks),
    )?;
    let wait = Duration::from_millis(integer(
        "S3SEARCH_ENCRYPT_CPU_WAIT_MS",
        0..=super::MAX_ADMITTED_WAIT_MS,
        super::DEFAULT_ADMITTED_WAIT_MS,
    )? as u64);
    encryption_profile_with_budgets(&tenant_set, Some(cpu), wait, crypto_operations).await
}

pub(super) async fn execute_build_global_tree(cmd: BuildGlobalTreeArgs) -> Result<String> {
    let namespace = required("S3SEARCH_METADATA_NAMESPACE")?;
    let codec = load_optional_codec(&cmd.tenant).await?;
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let (store, buckets, placement_observer) =
        configured_store_without_disk_with_placement_env(codec.clone(), metrics)?;
    let conditional_limit = integer(
        "S3SEARCH_MAX_CONDITIONAL_OPERATIONS",
        2..=1024,
        CONDITIONAL_OPERATION_PERMITS,
    )?;
    let conditional_budget = ConditionalOperationBudget::from_shared_operations(Arc::new(
        Semaphore::new(conditional_limit),
    ));
    let read_backend = store.read_backend();
    let metadata = Arc::new(
        native_metadata(
            store.conditional_backend(),
            &namespace,
            codec.clone(),
            &conditional_budget,
        )?
        .with_read_backend(read_backend.clone())
        .with_spaces_etags(store.uses_spaces_etags()),
    );
    let mut catalog = ObjectCatalog::new(
        store.conditional_backend(),
        &namespace,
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
        .get_index(&cmd.tenant, &cmd.bucket, &cmd.index)
        .await
        .map_err(|err| Error::Invalid(format!("global tree target index lookup failed: {err}")))?;
    let wal_budget = configured_global_tree_wal_budget()?;
    let head = crate::checkpoint::build_and_publish_global_read_tree_with_partition_map_and_budget(
        &store,
        metadata.as_ref(),
        &record.id.tenant,
        &record.id.index,
        &record.schema,
        record.effective_shards(),
        cmd.l0_clusters,
        cmd.multi_assign,
        record.virtual_partition_map.as_ref(),
        Some(&wal_budget),
    )
    .await?;
    Ok(serde_json::to_string_pretty(&head)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_build_global_tree_args_validates_flags_and_rejects_query_role() {
        let raw = vec![
            OsString::from("build-global-tree"),
            OsString::from("--tenant"),
            OsString::from("acme"),
            OsString::from("--bucket"),
            OsString::from("vectors"),
            OsString::from("--index"),
            OsString::from("docs"),
            OsString::from("--l0-clusters"),
            OsString::from("128"),
            OsString::from("--multi-assign"),
            OsString::from("3"),
        ];
        assert!(parse_build_global_tree_args(&raw, RuntimeRole::Query).is_err());
        let parsed = parse_build_global_tree_args(&raw, RuntimeRole::Api)
            .unwrap()
            .unwrap();
        assert_eq!(parsed.tenant, "acme");
        assert_eq!(parsed.bucket, "vectors");
        assert_eq!(parsed.index, "docs");
        assert_eq!(parsed.l0_clusters, 128);
        assert_eq!(parsed.multi_assign, 3);
    }

    #[test]
    fn resolve_global_tree_decoded_value_mib_validates_bounds_and_defaults() {
        let cases = [
            ("unset", None, Some(512)),
            ("empty", Some(""), Some(512)),
            ("min", Some("1"), Some(1)),
            ("custom", Some("1024"), Some(1024)),
            ("max", Some("4096"), Some(4096)),
            ("zero", Some("0"), None),
            ("above_max", Some("4097"), None),
            ("non_numeric", Some("abc"), None),
        ];
        for (name, raw, expected) in cases {
            let got = resolve_global_tree_decoded_value_mib(raw);
            match expected {
                Some(mib) => assert_eq!(got.unwrap(), mib, "case={name}"),
                None => assert!(
                    matches!(got, Err(Error::Invalid(_))),
                    "case={name}: expected Invalid, got {got:?}"
                ),
            }
        }
    }
}
