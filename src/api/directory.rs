//! Read-only, bounded tenant directory for the standalone signed API.
use super::{
    auth::CredentialBinding,
    resolver::{LookupError, LookupResult, TenantContext, TenantResolver},
};
use async_trait::async_trait;
use futures::TryStreamExt;
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use s3v_catalog::{validate_bucket_name, validate_tenant};
use s3v_format::layout::validate_coordination_namespace;
use serde::{Deserialize, de::DeserializeOwned};
use std::{path::PathBuf, sync::Arc, time::Duration};
use zeroize::Zeroizing;

const RECORD_FORMAT: u32 = 1;
const MAX_RECORD_BYTES: usize = 4096;
const MAX_SECRET_BYTES: usize = 128;
const MAX_TENANT_PAGE: usize = 128;
const DIRECTORY_DEADLINE: Duration = Duration::from_secs(3);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TenantAssignment {
    pub tenant: String,
    pub bucket: String,
    pub namespace: String,
    /// Placement is immutable at this revision.
    pub revision: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssignmentRecord {
    format_version: u32,
    tenant: String,
    bucket: String,
    namespace: String,
    revision: u64,
    enabled: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CredentialRecord {
    format_version: u32,
    access_key: String,
    tenant: String,
    revision: u64,
    enabled: bool,
    secret_ref: Option<SigningSecretRef>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SigningSecretRef {
    name: String,
    version: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TenantDirectoryCursor(String);

impl TenantDirectoryCursor {
    pub fn from_opaque(cursor: impl Into<String>) -> Self {
        Self(cursor.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_inner(self) -> String {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TenantDirectoryPage {
    pub tenants: Vec<String>,
    pub next: Option<TenantDirectoryCursor>,
}

#[async_trait]
pub trait TenantRoster: Send + Sync {
    async fn list_tenants(
        &self,
        after: Option<&TenantDirectoryCursor>,
        limit: usize,
    ) -> LookupResult<TenantDirectoryPage>;
}

#[async_trait]
impl TenantRoster for DirectorySource {
    async fn list_tenants(
        &self,
        after: Option<&TenantDirectoryCursor>,
        limit: usize,
    ) -> LookupResult<TenantDirectoryPage> {
        DirectorySource::list_tenants(self, after, limit).await
    }
}

pub struct DirectorySource {
    store: Arc<dyn ObjectStore>,
    prefix: String,
}

impl DirectorySource {
    pub fn new(store: Arc<dyn ObjectStore>, prefix: &str) -> crate::Result<Self> {
        if prefix.len() > 512
            || prefix
                .split('/')
                .any(|component| validate_coordination_namespace(component).is_err())
        {
            return Err(crate::Error::Invalid("invalid directory prefix".into()));
        }
        Ok(Self {
            store,
            prefix: prefix.into(),
        })
    }

    fn path(&self, group: &str, id: &str) -> Path {
        Path::from(format!("{}/{group}/{id}.json", self.prefix))
    }

    async fn read<T: DeserializeOwned>(&self, path: &Path) -> LookupResult<Option<T>> {
        tokio::time::timeout(DIRECTORY_DEADLINE, async {
            let response = match self.store.get(path).await {
                Ok(response) => response,
                Err(object_store::Error::NotFound { .. }) => return Ok(None),
                Err(_) => return Err(LookupError::Unavailable),
            };
            let size = usize::try_from(response.meta.size)
                .ok()
                .filter(|size| *size <= MAX_RECORD_BYTES)
                .ok_or(LookupError::Unavailable)?;
            let mut data = Vec::with_capacity(size);
            let mut body = response.into_stream();
            while let Some(chunk) = body
                .try_next()
                .await
                .map_err(|_| LookupError::Unavailable)?
            {
                if chunk.len() > size.saturating_sub(data.len()) {
                    return Err(LookupError::Unavailable);
                }
                data.extend_from_slice(&chunk);
            }
            if data.len() != size {
                return Err(LookupError::Unavailable);
            }
            serde_json::from_slice(&data)
                .map(Some)
                .map_err(|_| LookupError::Unavailable)
        })
        .await
        .map_err(|_| LookupError::Unavailable)?
    }

    async fn lookup_credential(&self, access_key: &str) -> LookupResult<Option<CredentialRecord>> {
        if crate::query::validate_request_id(access_key).is_err() {
            return Ok(None);
        }
        let Some(record) = self
            .read::<CredentialRecord>(&self.path("credentials", access_key))
            .await?
        else {
            return Ok(None);
        };
        if record.format_version != RECORD_FORMAT
            || record.revision == 0
            || record.access_key != access_key
            || validate_tenant(&record.tenant).is_err()
        {
            return Err(LookupError::Unavailable);
        }
        Ok(record.enabled.then_some(record))
    }

    pub async fn lookup_assignment(&self, tenant: &str) -> LookupResult<Option<TenantAssignment>> {
        if validate_tenant(tenant).is_err() {
            return Ok(None);
        }
        let Some(record) = self
            .read::<AssignmentRecord>(&self.path("tenants", tenant))
            .await?
        else {
            return Ok(None);
        };
        if record.format_version != RECORD_FORMAT
            || record.revision == 0
            || record.tenant != tenant
            || validate_bucket_name(&record.bucket).is_err()
            || validate_coordination_namespace(&record.namespace).is_err()
        {
            return Err(LookupError::Unavailable);
        }
        Ok(record.enabled.then_some(TenantAssignment {
            tenant: record.tenant,
            bucket: record.bucket,
            namespace: record.namespace,
            revision: record.revision,
        }))
    }

    /// Inspect a bounded raw object page, skipping auxiliary keys and carrying
    /// the last inspected object as the exclusive cursor.
    pub async fn list_tenants(
        &self,
        after: Option<&TenantDirectoryCursor>,
        limit: usize,
    ) -> LookupResult<TenantDirectoryPage> {
        if !(1..=MAX_TENANT_PAGE).contains(&limit) {
            return Err(LookupError::Unavailable);
        }
        let group = format!("{}/tenants", self.prefix);
        let prefix = Path::from(group.as_str());
        let scope = format!("{group}/");
        let offset = match after {
            Some(cursor) => {
                let path = Path::parse(cursor.as_str()).map_err(|_| LookupError::Unavailable)?;
                if !path.as_ref().starts_with(&scope) {
                    return Err(LookupError::Unavailable);
                }
                Some(path)
            }
            None => None,
        };
        let mut previous = offset.clone();
        let mut stream = match offset.as_ref() {
            Some(path) => self.store.list_with_offset(Some(&prefix), path),
            None => self.store.list(Some(&prefix)),
        };
        tokio::time::timeout(DIRECTORY_DEADLINE, async {
            let mut tenants = Vec::with_capacity(limit);
            for _ in 0..limit {
                let Some(row) = stream
                    .try_next()
                    .await
                    .map_err(|_| LookupError::Unavailable)?
                else {
                    return Ok(TenantDirectoryPage {
                        tenants,
                        next: None,
                    });
                };
                if previous.as_ref().is_some_and(|path| path >= &row.location) {
                    return Err(LookupError::Unavailable);
                }
                let key = row
                    .location
                    .as_ref()
                    .strip_prefix(&scope)
                    .ok_or(LookupError::Unavailable)?;
                if let Some(tenant) = key
                    .strip_suffix(".json")
                    .filter(|tenant| validate_tenant(tenant).is_ok())
                {
                    tenants.push(tenant.into());
                }
                previous = Some(row.location);
            }
            Ok(TenantDirectoryPage {
                tenants,
                next: previous.map(|path| TenantDirectoryCursor::from_opaque(path.to_string())),
            })
        })
        .await
        .map_err(|_| LookupError::Unavailable)?
    }
}

pub struct MountedSigningSecrets {
    root: crate::config::ProjectedSecretRoot,
}

impl MountedSigningSecrets {
    pub fn new(root: PathBuf) -> crate::Result<Self> {
        if !root.is_absolute() {
            return Err(crate::Error::Invalid(
                "signing secret mount must be absolute".into(),
            ));
        }
        Ok(Self {
            root: crate::config::ProjectedSecretRoot::open(&root)?,
        })
    }

    async fn read(
        &self,
        tenant: &str,
        reference: &SigningSecretRef,
    ) -> LookupResult<Zeroizing<String>> {
        if validate_coordination_namespace(&reference.name).is_err()
            || validate_coordination_namespace(&reference.version).is_err()
        {
            return Err(LookupError::Unavailable);
        }
        // Whole Secret projections pick up newly added flat keys. Dots
        // delimit validated components and cannot occur inside any of them.
        let name = format!("{tenant}.{}.{}", reference.name, reference.version);
        if name.len() > 253 {
            return Err(LookupError::Unavailable);
        }
        let bytes = self
            .root
            .read(&name, MAX_SECRET_BYTES)
            .await
            .map_err(|_| LookupError::Unavailable)?;
        if !(16..=MAX_SECRET_BYTES).contains(&bytes.len())
            || !bytes.iter().all(|byte| (33..=126).contains(byte))
        {
            return Err(LookupError::Unavailable);
        }
        let secret = std::str::from_utf8(&bytes).map_err(|_| LookupError::Unavailable)?;
        Ok(Zeroizing::new(secret.to_owned()))
    }
}

#[async_trait]
pub trait TenantContextFactory: Send + Sync {
    async fn serving_context(
        &self,
        assignment: &TenantAssignment,
    ) -> LookupResult<Option<Arc<TenantContext>>>;
}

pub struct ProductionTenantResolver {
    directory: Arc<DirectorySource>,
    secrets: MountedSigningSecrets,
    factory: Arc<dyn TenantContextFactory>,
}

impl ProductionTenantResolver {
    pub fn new(
        directory: Arc<DirectorySource>,
        secrets: MountedSigningSecrets,
        factory: Arc<dyn TenantContextFactory>,
    ) -> Self {
        Self {
            directory,
            secrets,
            factory,
        }
    }
}

#[async_trait]
impl TenantResolver for ProductionTenantResolver {
    async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
        let Some(record) = self.directory.lookup_credential(key).await? else {
            return Ok(None);
        };
        let reference = record.secret_ref.as_ref().ok_or(LookupError::Unavailable)?;
        let secret = self.secrets.read(&record.tenant, reference).await?;
        CredentialBinding::from_secret(record.access_key, record.tenant, secret)
            .map(|binding| Some(Arc::new(binding)))
            .map_err(|_| LookupError::Unavailable)
    }

    async fn serving_context(&self, tenant: &str) -> LookupResult<Option<Arc<TenantContext>>> {
        let Some(assignment) = self.directory.lookup_assignment(tenant).await? else {
            return Ok(None);
        };
        let context = self.factory.serving_context(&assignment).await?;
        if context
            .as_ref()
            .is_some_and(|value| value.tenant() != tenant)
        {
            return Err(LookupError::Unavailable);
        }
        Ok(context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::resolver::{CachedTenantResolver, LocalLookup};
    use object_store::memory::InMemory;
    use serde_json::{Value, json};

    async fn put(store: &DirectorySource, group: &str, key: &str, value: Value) {
        store
            .store
            .put(
                &store.path(group, key),
                serde_json::to_vec(&value).unwrap().into(),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn nested_directory_prefix_does_not_change_native_namespace_rules() {
        let directory = DirectorySource::new(Arc::new(InMemory::new()), "dir/scope").unwrap();
        put(
            &directory,
            "tenants",
            "tenant-a",
            json!({
                "format_version": 1, "tenant": "tenant-a", "bucket": "private-bucket",
                "namespace": "dir-scope", "enabled": true, "revision": 1,
            }),
        )
        .await;
        let assignment = directory
            .lookup_assignment("tenant-a")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(assignment.namespace, "dir-scope");
        assert_eq!(assignment.bucket, "private-bucket");

        put(
            &directory,
            "tenants",
            "tenant-a",
            json!({
                "format_version": 1, "tenant": "tenant-a", "bucket": "private-bucket",
                "namespace": "dir/scope", "enabled": true, "revision": 1,
            }),
        )
        .await;
        assert!(matches!(
            directory.lookup_assignment("tenant-a").await,
            Err(LookupError::Unavailable)
        ));

        for prefix in ["", "/scope", "scope/", "scope//nested", "scope.with.dot"] {
            assert!(
                DirectorySource::new(Arc::new(InMemory::new()), prefix).is_err(),
                "invalid prefix {prefix:?} was accepted"
            );
        }
        assert!(DirectorySource::new(Arc::new(InMemory::new()), &"x".repeat(129)).is_err());
        let component = "x".repeat(128);
        let total_limit = format!("{component}/{component}/{component}/{}", "y".repeat(125));
        assert_eq!(total_limit.len(), 512);
        assert!(DirectorySource::new(Arc::new(InMemory::new()), &total_limit).is_ok());
        let over_total_limit = format!("{component}/{component}/{component}/{}", "y".repeat(126));
        assert_eq!(over_total_limit.len(), 513);
        assert!(DirectorySource::new(Arc::new(InMemory::new()), &over_total_limit).is_err());
    }

    #[tokio::test]
    async fn directory_lists_and_validates_tenant_bindings() {
        let directory = DirectorySource::new(Arc::new(InMemory::new()), "test/v1").unwrap();
        for tenant in ["a", "a-b", "z"] {
            put(
                &directory,
                "tenants",
                tenant,
                json!({
                    "format_version": 1, "tenant": tenant, "bucket": "private-bucket",
                    "namespace": "test", "enabled": true, "revision": 1,
                }),
            )
            .await;
        }
        for key in ["0-marker", "a-meta", "a-subdir/t.json"] {
            directory
                .store
                .put(
                    &Path::from(format!("test/v1/tenants/{key}")),
                    bytes::Bytes::from_static(b"sidecar").into(),
                )
                .await
                .unwrap();
        }
        let first = directory.list_tenants(None, 1).await.unwrap();
        assert!(first.tenants.is_empty());
        let second = directory
            .list_tenants(first.next.as_ref(), 2)
            .await
            .unwrap();
        assert_eq!(second.tenants, ["a-b"]);
        let third = directory
            .list_tenants(second.next.as_ref(), 2)
            .await
            .unwrap();
        assert_eq!(third.tenants, ["a"]);
        let last = directory
            .list_tenants(third.next.as_ref(), 2)
            .await
            .unwrap();
        assert_eq!(last.tenants, ["z"]);
        assert!(last.next.is_none());
        assert_eq!(
            directory
                .lookup_assignment("a")
                .await
                .unwrap()
                .unwrap()
                .tenant,
            "a"
        );

        put(
            &directory,
            "tenants",
            "a",
            json!({
                "format_version": 1, "tenant": "z", "bucket": "private-bucket",
                "namespace": "test", "enabled": true, "revision": 1,
            }),
        )
        .await;
        assert!(matches!(
            directory.lookup_assignment("a").await,
            Err(LookupError::Unavailable)
        ));
    }

    struct UnusedFactory;
    #[async_trait]
    impl TenantContextFactory for UnusedFactory {
        async fn serving_context(
            &self,
            _assignment: &TenantAssignment,
        ) -> LookupResult<Option<Arc<TenantContext>>> {
            panic!("credential lookup must not access tenant storage");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn directory_onboards_and_revokes_within_cache_lifetime() {
        let directory = Arc::new(DirectorySource::new(Arc::new(InMemory::new()), "test").unwrap());
        let mount = tempfile::tempdir().unwrap();
        use std::os::unix::fs::PermissionsExt;
        let secret_file = mount.path().join("tenant-a.signing.v1");
        std::fs::write(&secret_file, b"synthetic-test-secret-v1").unwrap();
        std::fs::set_permissions(&secret_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        let production = Arc::new(ProductionTenantResolver::new(
            directory.clone(),
            MountedSigningSecrets::new(mount.path().to_path_buf()).unwrap(),
            Arc::new(UnusedFactory),
        ));
        let cache = CachedTenantResolver::new(
            production,
            2,
            2,
            4096,
            Duration::from_secs(10),
            Duration::from_secs(1),
        )
        .unwrap();
        assert!(cache.credential("key").await.unwrap().is_none());
        let mut record = json!({
            "format_version": 1, "access_key": "key", "tenant": "tenant-a",
            "enabled": true, "revision": 1, "secret_ref": {"name":"signing", "version":"v1"}
        });
        put(&directory, "credentials", "key", record.clone()).await;
        assert!(cache.credential("key").await.unwrap().is_some());
        tokio::time::pause();

        record["enabled"] = json!(false);
        record["revision"] = json!(2);
        record["secret_ref"] = Value::Null;
        put(&directory, "credentials", "key", record).await;
        assert!(matches!(
            cache.local_credential("key"),
            LocalLookup::Ready(Some(_))
        ));
        tokio::time::advance(Duration::from_secs(10)).await;
        assert!(cache.credential("key").await.unwrap().is_none());
    }
}
