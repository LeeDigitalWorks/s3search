//! Offline cold-restore & recovery inventory CLI helpers over [`crate::recovery::inventory`].
use super::{
    CONDITIONAL_OPERATION_PERMITS, RuntimeRole, configured_cpu, configured_store_without_disk,
    encryption_profile_with_budgets, integer, native_metadata, optional, required,
};
use crate::{
    Error, Result,
    catalog::ObjectCatalog,
    crypto::EnvelopeCodec,
    key_config::KeyProfile,
    metadata::Metadata,
    recovery::inventory::{
        InventoryPlan, MAX_INVENTORY_BYTES, MAX_INVENTORY_TENANTS, RecoveryCatalogInventory,
        RecoveryMetadataInventory, RecoveryReleaseSummary, UnverifiedCaptureBundle,
        capture_offline_inventory, plan_offline_inventory, release_offline_inventory,
        release_offline_point, verify_capture_inventory,
    },
};
use s3v_objstore::ConditionalOperationBudget;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::sync::Semaphore;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RecoveryCommand {
    Plan {
        out_path: PathBuf,
        point_id: String,
        tenants: Vec<String>,
    },
    Capture {
        plan_path: PathBuf,
        out_path: PathBuf,
    },
    Verify {
        bundle_path: PathBuf,
    },
    Release {
        plan_path: PathBuf,
    },
    ReleasePoint {
        point_id: String,
        tenants: Vec<String>,
    },
}

fn parse_nonempty_path(raw: &OsString, error_message: &str) -> Result<PathBuf> {
    let path = PathBuf::from(raw);
    if path.as_os_str().is_empty() {
        return Err(Error::Invalid(error_message.into()));
    }
    Ok(path)
}

fn parse_canonical_point_id(raw: &OsString) -> Result<String> {
    let point_id = raw
        .to_str()
        .ok_or_else(|| Error::Invalid("point_id must be UTF-8".into()))?
        .to_owned();
    if uuid::Uuid::parse_str(&point_id)
        .ok()
        .is_none_or(|id| id.to_string() != point_id)
    {
        return Err(Error::Invalid(
            "recovery point ID must be a canonical UUID".into(),
        ));
    }
    Ok(point_id)
}

fn parse_tenants(raw_tenants: &[OsString], command: &str) -> Result<Vec<String>> {
    if raw_tenants.len() > MAX_INVENTORY_TENANTS {
        return Err(Error::Invalid(format!(
            "{command} tenant count exceeds limit"
        )));
    }
    let mut tenants = Vec::with_capacity(raw_tenants.len());
    for raw in raw_tenants {
        let tenant = raw
            .to_str()
            .ok_or_else(|| Error::Invalid("tenant must be UTF-8".into()))?
            .to_owned();
        if tenant.is_empty() {
            return Err(Error::Invalid("tenant name cannot be empty".into()));
        }
        tenants.push(tenant);
    }
    Ok(tenants)
}

pub(super) fn parse_args(args: &[OsString], role: RuntimeRole) -> Result<Option<RecoveryCommand>> {
    let Some(first) = args.first().and_then(|s| s.to_str()) else {
        return Ok(None);
    };
    if !matches!(
        first,
        "recovery-plan"
            | "recovery-capture"
            | "recovery-verify"
            | "recovery-release"
            | "recovery-release-point"
    ) {
        return Ok(None);
    }
    if role == RuntimeRole::Query {
        return Err(Error::Invalid(
            "s3search-query cannot execute recovery subcommands".into(),
        ));
    }
    let rest = &args[1..];
    match first {
        "recovery-plan" => {
            if rest.len() < 3 {
                return Err(Error::Invalid(
                    "usage: recovery-plan <out.json> <point_id> <tenant>...".into(),
                ));
            }
            let out_path = parse_nonempty_path(&rest[0], "recovery-plan output path is empty")?;
            let point_id = parse_canonical_point_id(&rest[1])?;
            let tenants = parse_tenants(&rest[2..], "recovery-plan")?;
            Ok(Some(RecoveryCommand::Plan {
                out_path,
                point_id,
                tenants,
            }))
        }
        "recovery-capture" => {
            if rest.len() != 2 {
                return Err(Error::Invalid(
                    "usage: recovery-capture <plan.json> <bundle.json>".into(),
                ));
            }
            let plan_path =
                parse_nonempty_path(&rest[0], "recovery-capture paths cannot be empty")?;
            let out_path = parse_nonempty_path(&rest[1], "recovery-capture paths cannot be empty")?;
            Ok(Some(RecoveryCommand::Capture {
                plan_path,
                out_path,
            }))
        }
        "recovery-verify" => {
            if rest.len() != 1 {
                return Err(Error::Invalid(
                    "usage: recovery-verify <bundle.json>".into(),
                ));
            }
            let bundle_path =
                parse_nonempty_path(&rest[0], "recovery-verify path cannot be empty")?;
            Ok(Some(RecoveryCommand::Verify { bundle_path }))
        }
        "recovery-release" => {
            if rest.len() != 1 {
                return Err(Error::Invalid("usage: recovery-release <plan.json>".into()));
            }
            let plan_path = parse_nonempty_path(&rest[0], "recovery-release path cannot be empty")?;
            Ok(Some(RecoveryCommand::Release { plan_path }))
        }
        "recovery-release-point" => {
            if rest.len() < 2 {
                return Err(Error::Invalid(
                    "usage: recovery-release-point <point_id> <tenant>...".into(),
                ));
            }
            let point_id = parse_canonical_point_id(&rest[0])?;
            let tenants = parse_tenants(&rest[1..], "recovery-release-point")?;
            Ok(Some(RecoveryCommand::ReleasePoint { point_id, tenants }))
        }
        _ => unreachable!(),
    }
}

pub(super) async fn run_cli(command: RecoveryCommand) -> Result<()> {
    let namespace = required("S3SEARCH_NAMESPACE")?;
    let source_lineage = match optional("S3SEARCH_RECOVERY_LINEAGE")? {
        Some(lineage) => lineage,
        None => deterministic_uuid(&format!("s3search/recovery-lineage/v1/{namespace}")),
    };
    let deps_sha256 = match optional("S3SEARCH_RECOVERY_DEPENDENCIES_SHA256")? {
        Some(hash) => hash,
        None => {
            let endpoint = required("S3SEARCH_ENDPOINT")?;
            let bucket = required("S3SEARCH_BUCKET")?;
            s3v_format::encode_hex_lower(&Sha256::digest(
                format!("{endpoint}\0{bucket}\0{namespace}").as_bytes(),
            ))
        }
    };
    let tenants_for_codec: Vec<String> = match &command {
        RecoveryCommand::Plan { tenants, .. } | RecoveryCommand::ReleasePoint { tenants, .. } => {
            tenants.clone()
        }
        RecoveryCommand::Capture { plan_path, .. } | RecoveryCommand::Release { plan_path } => {
            let bytes = read_bounded_json(plan_path)?;
            InventoryPlan::from_json(&bytes)?
                .tenants()
                .iter()
                .map(|t| t.metadata.tenant.clone())
                .collect()
        }
        RecoveryCommand::Verify { bundle_path } => {
            let bytes = read_bounded_json(bundle_path)?;
            UnverifiedCaptureBundle::from_json(&bytes)?
                .plan()
                .tenants()
                .iter()
                .map(|t| t.metadata.tenant.clone())
                .collect()
        }
    };
    let codec = load_optional_codec(&tenants_for_codec).await?;
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let store = Arc::new(configured_store_without_disk(codec.clone(), metrics)?);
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
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.conditional_backend(),
            &namespace,
            codec,
            metadata.clone() as Arc<dyn Metadata>,
        )?
        .with_read_backend(read_backend)
        .with_spaces_etags(store.uses_spaces_etags())
        .with_shared_conditional_budget(&conditional_budget),
    );
    let summary = execute_command(
        command,
        metadata.as_ref(),
        catalog.as_ref(),
        &namespace,
        &source_lineage,
        &deps_sha256,
    )
    .await?;
    println!("{summary}");
    Ok(())
}

async fn load_optional_codec(tenants: &[String]) -> Result<Option<Arc<EnvelopeCodec>>> {
    if let Some(root) = optional("S3SEARCH_TENANT_KEY_ROOT")? {
        let (cpu_tasks, cpu) = configured_cpu()?;
        let crypto_operations = integer(
            "S3SEARCH_MAX_CRYPTO_OPERATIONS",
            1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
            (cpu_tasks * 4).clamp(64, crate::crypto::MAX_ENVELOPE_OPERATIONS),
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
    let tenant_set = tenants.iter().cloned().collect();
    let (cpu_tasks, cpu) = configured_cpu()?;
    let crypto_operations = integer(
        "S3SEARCH_MAX_CRYPTO_OPERATIONS",
        1..=crate::crypto::MAX_ENVELOPE_OPERATIONS,
        (cpu_tasks * 4).clamp(64, crate::crypto::MAX_ENVELOPE_OPERATIONS),
    )?;
    let wait = Duration::from_millis(integer(
        "S3SEARCH_ENCRYPT_CPU_WAIT_MS",
        0..=super::MAX_ADMITTED_WAIT_MS,
        super::DEFAULT_ADMITTED_WAIT_MS,
    )? as u64);
    encryption_profile_with_budgets(&tenant_set, Some(cpu), wait, crypto_operations).await
}

fn recovery_released_json(summary: RecoveryReleaseSummary) -> serde_json::Value {
    serde_json::json!({
        "api_version": 1,
        "event": "recovery_released",
        "point_id": summary.point_id,
        "resources": summary.resources,
        "released": summary.released,
        "absent": summary.absent,
    })
}

pub(super) async fn execute_command(
    command: RecoveryCommand,
    metadata: &dyn RecoveryMetadataInventory,
    catalog: &dyn RecoveryCatalogInventory,
    namespace: &str,
    source_lineage: &str,
    dependencies_sha256: &str,
) -> Result<serde_json::Value> {
    match command {
        RecoveryCommand::Plan {
            out_path,
            point_id,
            tenants,
        } => {
            let plan = plan_offline_inventory(
                metadata,
                catalog,
                source_lineage,
                namespace,
                &point_id,
                dependencies_sha256,
                &tenants,
            )
            .await?;
            let bytes = serde_json::to_vec_pretty(&plan)?;
            if bytes.len() > MAX_INVENTORY_BYTES {
                return Err(Error::Capacity("recovery inventory plan bytes".into()));
            }
            write_atomic_0600(&out_path, &bytes)?;
            Ok(serde_json::json!({
                "api_version": 1,
                "event": "recovery_plan_written",
                "point_id": plan.point_id(),
                "tenants": plan.tenants().len(),
                "resources": plan.resource_count(),
                "inventory_sha256": plan.inventory_sha256(),
            }))
        }
        RecoveryCommand::Capture {
            plan_path,
            out_path,
        } => {
            let plan_bytes = read_bounded_json(&plan_path)?;
            let plan = InventoryPlan::from_json(&plan_bytes)?;
            let bundle = capture_offline_inventory(metadata, catalog, &plan).await?;
            let bytes = serde_json::to_vec_pretty(&bundle)?;
            if bytes.len() > MAX_INVENTORY_BYTES {
                return Err(Error::Capacity("capture bundle bytes".into()));
            }
            write_atomic_0600(&out_path, &bytes)?;
            Ok(serde_json::json!({
                "api_version": 1,
                "event": "recovery_capture_written",
                "point_id": bundle.plan().point_id(),
                "captures": bundle.captures().len(),
                "inventory_sha256": bundle.plan().inventory_sha256(),
            }))
        }
        RecoveryCommand::Verify { bundle_path } => {
            let bundle_bytes = read_bounded_json(&bundle_path)?;
            let bundle = UnverifiedCaptureBundle::from_json(&bundle_bytes)?;
            verify_capture_inventory(metadata, catalog, bundle.plan(), bundle.captures()).await?;
            Ok(serde_json::json!({
                "api_version": 1,
                "event": "recovery_verified",
                "point_id": bundle.plan().point_id(),
                "resources": bundle.plan().resource_count(),
                "captures": bundle.captures().len(),
                "inventory_sha256": bundle.plan().inventory_sha256(),
            }))
        }
        RecoveryCommand::Release { plan_path } => {
            let plan_bytes = read_bounded_json(&plan_path)?;
            let plan = InventoryPlan::from_json(&plan_bytes)?;
            let summary = release_offline_inventory(metadata, &plan).await?;
            Ok(recovery_released_json(summary))
        }
        RecoveryCommand::ReleasePoint { point_id, tenants } => {
            let summary = release_offline_point(metadata, catalog, &point_id, &tenants).await?;
            Ok(recovery_released_json(summary))
        }
    }
}

fn deterministic_uuid(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    uuid::Uuid::from_bytes(bytes).to_string()
}

fn read_bounded_json(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;

    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let file = options.open(path).map_err(|_| {
        Error::Invalid("recovery artifact must be a readable non-symlink regular file".into())
    })?;
    let meta = file
        .metadata()
        .map_err(|_| Error::Invalid("unable to read recovery artifact metadata".into()))?;
    if !meta.is_file() {
        return Err(Error::Invalid(
            "recovery artifact must be a regular non-symlink file".into(),
        ));
    }
    if meta.len() > MAX_INVENTORY_BYTES as u64 {
        return Err(Error::Capacity(
            "recovery artifact exceeds size bound".into(),
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_INVENTORY_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| Error::Invalid("failed to read recovery artifact".into()))?;
    if bytes.len() > MAX_INVENTORY_BYTES {
        return Err(Error::Capacity(
            "recovery artifact exceeds size bound".into(),
        ));
    }
    Ok(bytes)
}

fn write_atomic_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(Error::Invalid(
            "refusing to overwrite symlink recovery artifact".into(),
        ));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Error::Invalid("invalid recovery output filename".into()))?;
    let temp = parent.join(format!(".{name}.tmp.{}", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)
        .map_err(|_| Error::Dependency("failed to create temporary recovery file".into()))?;
    let write_result = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::set_permissions(&temp, fs::Permissions::from_mode(0o600))?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&temp);
        return Err(Error::Dependency(
            "failed to write temporary recovery file".into(),
        ));
    }
    fs::rename(&temp, path).map_err(|_| {
        let _ = fs::remove_file(&temp);
        Error::Dependency("failed to finalize recovery output file".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::{Catalog, ObjectCatalog},
        metadata::{Metadata, object::ObjectMetadata},
        model::{FORMAT_VERSION, IndexSchema, Metric},
    };
    use object_store::memory::InMemory;
    use std::os::unix::fs::PermissionsExt;

    fn os(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn parses_valid_recovery_commands_and_rejects_malformed_args() {
        let point = uuid::Uuid::new_v4().to_string();
        assert_eq!(parse_args(&os(&[]), RuntimeRole::Api).unwrap(), None);
        assert_eq!(
            parse_args(&os(&["maintain-assigned"]), RuntimeRole::Api).unwrap(),
            None
        );
        assert_eq!(
            parse_args(
                &os(&["recovery-plan", "/tmp/plan.json", &point, "t1", "t2"]),
                RuntimeRole::Api,
            )
            .unwrap(),
            Some(RecoveryCommand::Plan {
                out_path: PathBuf::from("/tmp/plan.json"),
                point_id: point.clone(),
                tenants: vec!["t1".into(), "t2".into()],
            })
        );
        assert_eq!(
            parse_args(
                &os(&["recovery-capture", "/tmp/plan.json", "/tmp/bundle.json"]),
                RuntimeRole::Ingest,
            )
            .unwrap(),
            Some(RecoveryCommand::Capture {
                plan_path: PathBuf::from("/tmp/plan.json"),
                out_path: PathBuf::from("/tmp/bundle.json"),
            })
        );
        assert_eq!(
            parse_args(
                &os(&["recovery-verify", "/tmp/bundle.json"]),
                RuntimeRole::Api
            )
            .unwrap(),
            Some(RecoveryCommand::Verify {
                bundle_path: PathBuf::from("/tmp/bundle.json"),
            })
        );
        assert_eq!(
            parse_args(
                &os(&["recovery-release", "/tmp/plan.json"]),
                RuntimeRole::Api
            )
            .unwrap(),
            Some(RecoveryCommand::Release {
                plan_path: PathBuf::from("/tmp/plan.json"),
            })
        );
        assert_eq!(
            parse_args(
                &os(&["recovery-release-point", &point, "t1", "t2"]),
                RuntimeRole::Ingest,
            )
            .unwrap(),
            Some(RecoveryCommand::ReleasePoint {
                point_id: point.clone(),
                tenants: vec!["t1".into(), "t2".into()],
            })
        );

        assert!(
            parse_args(
                &os(&["recovery-plan", "/tmp/plan.json", &point]),
                RuntimeRole::Api
            )
            .is_err()
        );
        assert!(
            parse_args(
                &os(&["recovery-plan", "/tmp/plan.json", "not-a-uuid", "t1"]),
                RuntimeRole::Api,
            )
            .is_err()
        );
        assert!(
            parse_args(
                &os(&["recovery-capture", "/tmp/plan.json"]),
                RuntimeRole::Api
            )
            .is_err()
        );
        assert!(parse_args(&os(&["recovery-verify"]), RuntimeRole::Api).is_err());
        assert!(
            parse_args(
                &os(&["recovery-verify", "/tmp/bundle.json"]),
                RuntimeRole::Query
            )
            .is_err()
        );
        assert!(parse_args(&os(&["recovery-release"]), RuntimeRole::Api).is_err());
        assert!(parse_args(&os(&["recovery-release", ""]), RuntimeRole::Api).is_err());
        assert!(
            parse_args(
                &os(&["recovery-release", "/tmp/plan.json", "extra"]),
                RuntimeRole::Api
            )
            .is_err()
        );
        assert!(
            parse_args(
                &os(&["recovery-release", "/tmp/plan.json"]),
                RuntimeRole::Query
            )
            .is_err()
        );
        assert!(parse_args(&os(&["recovery-release-point", &point]), RuntimeRole::Api).is_err());
        assert!(
            parse_args(
                &os(&["recovery-release-point", "not-a-uuid", "t1"]),
                RuntimeRole::Api,
            )
            .is_err()
        );
        assert!(
            parse_args(
                &os(&["recovery-release-point", &point, ""]),
                RuntimeRole::Api,
            )
            .is_err()
        );
        assert!(
            parse_args(
                &os(&["recovery-release-point", &point, "t1"]),
                RuntimeRole::Query,
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn recovery_cli_plan_capture_verify_writes_0600_and_validates_tamper() {
        let dir = tempfile::tempdir().unwrap();
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let ns = "cli-recovery";
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), ns, None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(store, ns, None, metadata.clone() as Arc<dyn Metadata>).unwrap(),
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        catalog
            .create_bucket("tenant-rec", "bucket-a")
            .await
            .unwrap();
        let created = catalog
            .create_index("tenant-rec", "bucket-a", "idx-1", &schema)
            .await
            .unwrap();
        assert_eq!(created.id.tenant, "tenant-rec");

        let plan_path = dir.path().join("plan.json");
        let bundle_path = dir.path().join("bundle.json");
        let point_id = uuid::Uuid::new_v4().to_string();
        let lineage = uuid::Uuid::new_v4().to_string();
        let deps = "a".repeat(64);

        let plan_summary = execute_command(
            RecoveryCommand::Plan {
                out_path: plan_path.clone(),
                point_id: point_id.clone(),
                tenants: vec!["tenant-rec".into()],
            },
            metadata.as_ref(),
            catalog.as_ref(),
            ns,
            &lineage,
            &deps,
        )
        .await
        .unwrap();
        assert_eq!(plan_summary["resources"], 1);
        assert_eq!(
            fs::metadata(&plan_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let capture_summary = execute_command(
            RecoveryCommand::Capture {
                plan_path: plan_path.clone(),
                out_path: bundle_path.clone(),
            },
            metadata.as_ref(),
            catalog.as_ref(),
            ns,
            &lineage,
            &deps,
        )
        .await
        .unwrap();
        assert_eq!(capture_summary["captures"], 1);
        assert_eq!(
            fs::metadata(&bundle_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let verify_summary = execute_command(
            RecoveryCommand::Verify {
                bundle_path: bundle_path.clone(),
            },
            metadata.as_ref(),
            catalog.as_ref(),
            ns,
            &lineage,
            &deps,
        )
        .await
        .unwrap();
        assert_eq!(verify_summary["event"], "recovery_verified");
        assert_eq!(verify_summary["captures"], 1);

        // Tamper JSON -> verify rejects before metadata calls.
        let mut tampered: serde_json::Value =
            serde_json::from_slice(&fs::read(&bundle_path).unwrap()).unwrap();
        tampered["plan"]["point_id"] = serde_json::json!(uuid::Uuid::new_v4().to_string());
        let bad_path = dir.path().join("bad-bundle.json");
        fs::write(&bad_path, serde_json::to_vec(&tampered).unwrap()).unwrap();
        assert!(
            execute_command(
                RecoveryCommand::Verify {
                    bundle_path: bad_path,
                },
                metadata.as_ref(),
                catalog.as_ref(),
                ns,
                &lineage,
                &deps,
            )
            .await
            .is_err()
        );
    }

    #[tokio::test]
    async fn recovery_cli_release_and_release_point_are_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let ns = "cli-recovery-release";
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), ns, None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(store, ns, None, metadata.clone() as Arc<dyn Metadata>).unwrap(),
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        catalog
            .create_bucket("tenant-rec", "bucket-a")
            .await
            .unwrap();
        let created = catalog
            .create_index("tenant-rec", "bucket-a", "idx-1", &schema)
            .await
            .unwrap();

        let plan_path = dir.path().join("plan.json");
        let bundle_path = dir.path().join("bundle.json");
        let point_id = uuid::Uuid::new_v4().to_string();
        let lineage = uuid::Uuid::new_v4().to_string();
        let deps = "a".repeat(64);

        execute_command(
            RecoveryCommand::Plan {
                out_path: plan_path.clone(),
                point_id: point_id.clone(),
                tenants: vec!["tenant-rec".into()],
            },
            metadata.as_ref(),
            catalog.as_ref(),
            ns,
            &lineage,
            &deps,
        )
        .await
        .unwrap();
        execute_command(
            RecoveryCommand::Capture {
                plan_path: plan_path.clone(),
                out_path: bundle_path,
            },
            metadata.as_ref(),
            catalog.as_ref(),
            ns,
            &lineage,
            &deps,
        )
        .await
        .unwrap();

        let release_summary = execute_command(
            RecoveryCommand::Release {
                plan_path: plan_path.clone(),
            },
            metadata.as_ref(),
            catalog.as_ref(),
            ns,
            &lineage,
            &deps,
        )
        .await
        .unwrap();
        assert_eq!(
            release_summary,
            serde_json::json!({
                "api_version": 1,
                "event": "recovery_released",
                "point_id": point_id,
                "resources": 1,
                "released": 1,
                "absent": 0,
            })
        );
        assert_eq!(
            execute_command(
                RecoveryCommand::Release { plan_path },
                metadata.as_ref(),
                catalog.as_ref(),
                ns,
                &lineage,
                &deps,
            )
            .await
            .unwrap(),
            release_summary
        );
        metadata.ensure_deletion_allowed(&created.id).await.unwrap();

        let second_point = uuid::Uuid::new_v4().to_string();
        metadata
            .capture_recovery_hold(&created.id, &second_point)
            .await
            .unwrap();
        let point_summary = execute_command(
            RecoveryCommand::ReleasePoint {
                point_id: second_point.clone(),
                tenants: vec!["tenant-rec".into()],
            },
            metadata.as_ref(),
            catalog.as_ref(),
            ns,
            &lineage,
            &deps,
        )
        .await
        .unwrap();
        assert_eq!(
            point_summary,
            serde_json::json!({
                "api_version": 1,
                "event": "recovery_released",
                "point_id": second_point,
                "resources": 1,
                "released": 1,
                "absent": 0,
            })
        );
        metadata.ensure_deletion_allowed(&created.id).await.unwrap();

        let absent_point = uuid::Uuid::new_v4().to_string();
        let absent_summary = execute_command(
            RecoveryCommand::ReleasePoint {
                point_id: absent_point.clone(),
                tenants: vec!["tenant-rec".into()],
            },
            metadata.as_ref(),
            catalog.as_ref(),
            ns,
            &lineage,
            &deps,
        )
        .await
        .unwrap();
        assert_eq!(
            absent_summary,
            serde_json::json!({
                "api_version": 1,
                "event": "recovery_released",
                "point_id": absent_point,
                "resources": 1,
                "released": 0,
                "absent": 1,
            })
        );
    }

    #[test]
    fn read_bounded_json_rejects_symlinks_directories_and_oversized_files() {
        let dir = tempfile::tempdir().unwrap();
        let valid_path = dir.path().join("valid.json");
        fs::write(&valid_path, br#"{"ok":true}"#).unwrap();
        assert_eq!(read_bounded_json(&valid_path).unwrap(), br#"{"ok":true}"#);

        #[cfg(unix)]
        {
            let link_path = dir.path().join("link.json");
            std::os::unix::fs::symlink(&valid_path, &link_path).unwrap();
            assert!(matches!(
                read_bounded_json(&link_path),
                Err(Error::Invalid(_))
            ));
        }

        assert!(matches!(
            read_bounded_json(dir.path()),
            Err(Error::Invalid(_))
        ));

        let oversized_path = dir.path().join("oversized.json");
        let file = fs::File::create(&oversized_path).unwrap();
        file.set_len(MAX_INVENTORY_BYTES as u64 + 1).unwrap();
        assert!(matches!(
            read_bounded_json(&oversized_path),
            Err(Error::Capacity(_))
        ));
    }
}
