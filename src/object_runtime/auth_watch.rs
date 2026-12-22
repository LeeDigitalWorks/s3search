use super::{KeyProfile, Result, SigV4Verifier};
use crate::{Error, key_config::ReloadableKeyManager};
use std::{path::Path, sync::Arc, time::Duration};

pub(super) fn read_page_token_key(path: &Path) -> Result<[u8; 32]> {
    let raw = KeyProfile::read_file(path)?;
    if raw.len() == 32 {
        let mut key = [0u8; 32];
        key.copy_from_slice(&raw);
        return Ok(key);
    }
    let text = std::str::from_utf8(&raw)
        .map_err(|_| Error::Invalid("invalid page token key encoding".into()))?
        .trim();
    if text.len() != 64 {
        return Err(Error::Invalid(
            "page token key file must be 32 raw bytes or 64 hex chars".into(),
        ));
    }
    let mut key = [0u8; 32];
    for (slot, pair) in key.iter_mut().zip(text.as_bytes().chunks_exact(2)) {
        let pair_str = std::str::from_utf8(pair)
            .map_err(|_| Error::Invalid("invalid hex in page token key".into()))?;
        *slot = u8::from_str_radix(pair_str, 16)
            .map_err(|_| Error::Invalid("invalid hex in page token key".into()))?;
    }
    Ok(key)
}

#[derive(Clone)]
pub(super) struct AdmissionSync {
    pub(super) admission: Arc<crate::admission::LocalAdmission>,
    pub(super) policy: crate::admission::LocalStaticPolicyConfig,
    pub(super) reload_lock: Arc<std::sync::Mutex<()>>,
}

fn sync_admission_prospective(
    prospective: std::collections::BTreeSet<String>,
    admission_sync: Option<&AdmissionSync>,
) -> std::result::Result<(), ()> {
    if let Some(sync) = admission_sync
        && let Err(err) = sync
            .admission
            .sync_tenants_with_local_policy(prospective, &sync.policy)
    {
        crate::observability::emit_operational_log(
            "warn",
            "admission_tenant_sync_failed",
            "failed syncing reloaded credential tenants into local admission",
            serde_json::json!({ "error": err.to_string() }),
        );
        return Err(());
    }
    Ok(())
}

pub(super) async fn watch_credentials_file(
    path: std::path::PathBuf,
    initial: zeroize::Zeroizing<Vec<u8>>,
    verifier: Arc<SigV4Verifier>,
    sigv4_only: bool,
    admission_sync: Option<AdmissionSync>,
) {
    watch_file_loop(
        path,
        initial,
        WatchMeta::auth("credentials"),
        move |bytes| {
            let _guard = admission_sync
                .as_ref()
                .map(|s| s.reload_lock.lock().unwrap_or_else(|e| e.into_inner()));
            if admission_sync.is_some() {
                let mut prospective = match SigV4Verifier::parse_json_tenants(&bytes, sigv4_only) {
                    Ok(t) => t,
                    Err(_) => return std::future::ready(Err(())),
                };
                if sigv4_only {
                    prospective.extend(verifier.bearer_tenants());
                }
                if sync_admission_prospective(prospective, admission_sync.as_ref()).is_err() {
                    return std::future::ready(Err(()));
                }
            }
            let result = if sigv4_only {
                verifier.reload_sigv4_only_from_json(&bytes).map_err(|_| ())
            } else {
                verifier.reload_from_json(&bytes).map_err(|_| ())
            };
            std::future::ready(result)
        },
    )
    .await;
}

pub(super) async fn watch_bearer_tokens_file(
    path: std::path::PathBuf,
    initial: zeroize::Zeroizing<Vec<u8>>,
    verifier: Arc<SigV4Verifier>,
    admission_sync: Option<AdmissionSync>,
) {
    watch_file_loop(
        path,
        initial,
        WatchMeta::auth("bearer_tokens"),
        move |bytes| {
            let _guard = admission_sync
                .as_ref()
                .map(|s| s.reload_lock.lock().unwrap_or_else(|e| e.into_inner()));
            if admission_sync.is_some() {
                let mut prospective = match SigV4Verifier::parse_bearer_json_tenants(&bytes) {
                    Ok(t) => t,
                    Err(_) => return std::future::ready(Err(())),
                };
                prospective.extend(verifier.sigv4_tenants());
                if sync_admission_prospective(prospective, admission_sync.as_ref()).is_err() {
                    return std::future::ready(Err(()));
                }
            }
            let result = verifier
                .reload_bearer_credentials_from_json(&bytes)
                .map_err(|_| ());
            std::future::ready(result)
        },
    )
    .await;
}

pub(super) async fn watch_encryption_config_file(
    path: std::path::PathBuf,
    initial: zeroize::Zeroizing<Vec<u8>>,
    keys: Arc<ReloadableKeyManager>,
) {
    watch_file_loop(path, initial, WatchMeta::encryption(), move |bytes| {
        let keys = keys.clone();
        async move { keys.reload_from_json(&bytes).await.map_err(|_| ()) }
    })
    .await;
}

pub(super) async fn watch_bucket_pools_file(
    path: std::path::PathBuf,
    initial: zeroize::Zeroizing<Vec<u8>>,
    storage: Arc<super::tenant_storage::TenantStorage>,
) {
    watch_file_loop(path, initial, WatchMeta::bucket_pools(), move |bytes| {
        let storage = storage.clone();
        let result = super::wiring::parse_tenant_bucket_pools_json(&bytes)
            .and_then(|pools| storage.reload_tenant_bucket_pools(pools))
            .map_err(|_| ());
        std::future::ready(result)
    })
    .await;
}

pub(super) async fn watch_cell_placements_file(
    path: std::path::PathBuf,
    initial: zeroize::Zeroizing<Vec<u8>>,
    fence: Arc<crate::CellPlacementFence>,
) {
    watch_file_loop(path, initial, WatchMeta::cell_placements(), move |bytes| {
        let result = fence.reload_from_json(&bytes).map_err(|_| ());
        std::future::ready(result)
    })
    .await;
}

#[derive(Clone, Copy)]
struct WatchMeta {
    kind: &'static str,
    reloaded_event: &'static str,
    failed_event: &'static str,
    reloaded_msg: &'static str,
    read_failed_msg: &'static str,
    validate_failed_msg: &'static str,
}

impl WatchMeta {
    const fn auth(kind: &'static str) -> Self {
        Self {
            kind,
            reloaded_event: "credentials_reloaded",
            failed_event: "credentials_reload_failed",
            reloaded_msg: "reloaded API credentials",
            read_failed_msg: "failed reading auth file",
            validate_failed_msg: "failed validating reloaded auth file",
        }
    }

    const fn encryption() -> Self {
        Self {
            kind: "encryption",
            reloaded_event: "encryption_config_reloaded",
            failed_event: "encryption_config_reload_failed",
            reloaded_msg: "reloaded tenant encryption keys",
            read_failed_msg: "failed reading encryption configuration file",
            validate_failed_msg: "failed validating reloaded encryption configuration",
        }
    }

    const fn bucket_pools() -> Self {
        Self {
            kind: "bucket_pools",
            reloaded_event: "tenant_bucket_pools_reloaded",
            failed_event: "tenant_bucket_pools_reload_failed",
            reloaded_msg: "reloaded tenant bucket pools",
            read_failed_msg: "failed reading tenant bucket pools file",
            validate_failed_msg: "failed validating reloaded tenant bucket pools file",
        }
    }

    const fn cell_placements() -> Self {
        Self {
            kind: "cell_placements",
            reloaded_event: "cell_placements_reloaded",
            failed_event: "cell_placements_reload_failed",
            reloaded_msg: "reloaded cell placements fence table",
            read_failed_msg: "failed reading cell placements file",
            validate_failed_msg: "failed validating reloaded cell placements file",
        }
    }
}

async fn watch_file_loop<F, Fut>(
    path: std::path::PathBuf,
    initial: zeroize::Zeroizing<Vec<u8>>,
    meta: WatchMeta,
    reload: F,
) where
    F: Fn(zeroize::Zeroizing<Vec<u8>>) -> Fut,
    Fut: std::future::Future<Output = std::result::Result<(), ()>>,
{
    use sha2::Digest;

    let mut last_digest: [u8; 32] = sha2::Sha256::digest(&*initial).into();
    drop(initial);
    let mut interval = tokio::time::interval(Duration::from_secs(5));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    interval.tick().await;
    let mut failed = false;
    loop {
        interval.tick().await;
        poll_watched_file(&path, &mut last_digest, &mut failed, meta, &reload).await;
    }
}

#[cfg(test)]
pub(super) async fn poll_watched_auth_file<F>(
    path: &std::path::Path,
    last_digest: &mut [u8; 32],
    failed: &mut bool,
    label: &'static str,
    reload: &F,
) where
    F: Fn(&[u8]) -> std::result::Result<(), ()>,
{
    poll_watched_file(path, last_digest, failed, WatchMeta::auth(label), |bytes| {
        std::future::ready(reload(&bytes))
    })
    .await;
}

#[cfg(test)]
pub(super) async fn poll_watched_encryption_file(
    path: &std::path::Path,
    last_digest: &mut [u8; 32],
    failed: &mut bool,
    keys: &ReloadableKeyManager,
) {
    poll_watched_file(
        path,
        last_digest,
        failed,
        WatchMeta::encryption(),
        |bytes| async move { keys.reload_from_json(&bytes).await.map_err(|_| ()) },
    )
    .await;
}

#[cfg(test)]
pub(super) async fn poll_watched_bucket_pools_file(
    path: &std::path::Path,
    last_digest: &mut [u8; 32],
    failed: &mut bool,
    storage: &super::tenant_storage::TenantStorage,
) {
    poll_watched_file(
        path,
        last_digest,
        failed,
        WatchMeta::bucket_pools(),
        |bytes| {
            let res = super::wiring::parse_tenant_bucket_pools_json(&bytes)
                .and_then(|pools| storage.reload_tenant_bucket_pools(pools))
                .map_err(|_| ());
            std::future::ready(res)
        },
    )
    .await;
}

async fn poll_watched_file<F, Fut>(
    path: &std::path::Path,
    last_digest: &mut [u8; 32],
    failed: &mut bool,
    meta: WatchMeta,
    reload: F,
) where
    F: FnOnce(zeroize::Zeroizing<Vec<u8>>) -> Fut,
    Fut: std::future::Future<Output = std::result::Result<(), ()>>,
{
    use sha2::Digest;

    let read_path = path.to_path_buf();
    let bytes = match tokio::task::spawn_blocking(move || KeyProfile::read_file(&read_path)).await {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(_)) | Err(_) => {
            if !*failed {
                crate::observability::emit_operational_log(
                    "warn",
                    meta.failed_event,
                    meta.read_failed_msg,
                    serde_json::json!({"kind": meta.kind, "stage": "read"}),
                );
                *failed = true;
            }
            return;
        }
    };
    let digest: [u8; 32] = sha2::Sha256::digest(&*bytes).into();
    if digest != *last_digest {
        match reload(bytes).await {
            Ok(()) => {
                *last_digest = digest;
                *failed = false;
                crate::observability::emit_operational_log(
                    "info",
                    meta.reloaded_event,
                    meta.reloaded_msg,
                    serde_json::json!({"kind": meta.kind}),
                );
            }
            Err(()) => {
                if !*failed {
                    crate::observability::emit_operational_log(
                        "warn",
                        meta.failed_event,
                        meta.validate_failed_msg,
                        serde_json::json!({"kind": meta.kind, "stage": "validate"}),
                    );
                    *failed = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::directory::DirectorySource;
    use object_store::memory::InMemory;
    use sha2::Digest;
    use std::{num::NonZeroUsize, os::unix::fs::PermissionsExt};

    #[tokio::test]
    async fn poll_watched_bucket_pools_file_reloads_valid_and_preserves_prior_on_error() {
        let dir =
            std::env::temp_dir().join(format!("s3search_watch_pools_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bucket-pools.json");
        let initial = br#"{"format_version":1,"tenants":{"acme":["acme-bkt-00"]}}"#.to_vec();
        std::fs::write(&path, &initial).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();

        let control: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let directory = Arc::new(DirectorySource::new(control.clone(), "directory").unwrap());
        let storage = super::super::tenant_storage::TenantStorage::new(
            directory,
            control,
            "directory".into(),
            "serving".into(),
            "private-control".into(),
            NonZeroUsize::new(2).unwrap(),
            Default::default(),
        )
        .with_tenant_bucket_pools(
            super::super::wiring::parse_tenant_bucket_pools_json(&initial).unwrap(),
        );

        let mut digest: [u8; 32] = sha2::Sha256::digest(&initial).into();
        let mut failed = false;

        // Invalid update fails closed and preserves `acme-bkt-00`.
        std::fs::write(&path, br#"{"format_version":1,"tenants":{"acme":[]}}"#).unwrap();
        poll_watched_bucket_pools_file(&path, &mut digest, &mut failed, &storage).await;
        assert!(failed);
        assert_eq!(storage.bucket_pool_for_tenant("acme"), vec!["acme-bkt-00"]);

        // Valid update succeeds, clears `failed`, and updates `TenantStorage`.
        std::fs::write(
            &path,
            br#"{"format_version":1,"tenants":{"acme":["acme-bkt-00","acme-bkt-01"]}}"#,
        )
        .unwrap();
        poll_watched_bucket_pools_file(&path, &mut digest, &mut failed, &storage).await;
        assert!(!failed);
        assert_eq!(
            storage.bucket_pool_for_tenant("acme"),
            vec!["acme-bkt-00", "acme-bkt-01"]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
