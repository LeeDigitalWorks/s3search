//! Persist only advisory scan positions. Catalog reads, pins, tickets and slot
//! controls remain authoritative on every maintenance operation.
use super::*;
use crate::api::{
    directory::{TenantDirectoryCursor, TenantRoster},
    resolver::TenantResolver,
};
use futures::TryStreamExt;
use object_store::{ObjectStoreExt, path::Path as ObjectPath};
const DIRECTORY_TENANT_PAGE: usize = 32;
const CURSOR_TIMEOUT: Duration = Duration::from_secs(3);
const TENANT_LOOKUP_TIMEOUT: Duration = Duration::from_secs(16);

pub(super) enum MaintenanceRoster {
    Static(BTreeSet<String>),
    Directory {
        index_slice_items: usize,
        retry_index_on_storage_pressure: bool,
        index_interval: Duration,
        source: Arc<dyn TenantRoster>,
        resolver: Arc<dyn TenantResolver>,
        control: Arc<dyn ObjectStore>,
        prefix: String,
    },
}
impl MaintenanceRoster {
    pub(super) async fn is_tenant_eligible(&self, tenant: &str) -> Result<bool> {
        match self {
            Self::Static(allowed) => Ok(allowed.contains(tenant)),
            Self::Directory { resolver, .. } => {
                // CachedTenantResolver owns the lookup flight separately from this waiter.
                let ctx =
                    tokio::time::timeout(TENANT_LOOKUP_TIMEOUT, resolver.serving_context(tenant))
                        .await
                        .map_err(|_| {
                            Error::Dependency(
                                "maintenance tenant resolution deadline exceeded".into(),
                            )
                        })?
                        .map_err(|_| {
                            Error::Dependency("maintenance tenant resolution failed".into())
                        })?;
                Ok(ctx.is_some())
            }
        }
    }

    pub(super) async fn page(
        &self,
        after: &mut Option<TenantDirectoryCursor>,
    ) -> Result<Vec<String>> {
        match self {
            Self::Static(tenants) => Ok(tenants.iter().cloned().collect()),
            Self::Directory { source, .. } => {
                let page = source
                    .list_tenants(after.as_ref(), DIRECTORY_TENANT_PAGE)
                    .await
                    .map_err(|_| {
                        Error::Dependency("maintenance tenant listing unavailable".into())
                    })?;
                *after = page.next;
                Ok(page.tenants)
            }
        }
    }
    pub(super) async fn take_scheduler(
        &self,
        lane: &str,
        tenant: &str,
    ) -> Result<Option<(MaintenanceScheduler, Option<Vec<u8>>)>> {
        let Self::Directory {
            resolver,
            control,
            prefix,
            ..
        } = self
        else {
            unreachable!("static scheduler lives in the worker");
        };
        // CachedTenantResolver owns the lookup flight separately from this waiter.
        if tokio::time::timeout(TENANT_LOOKUP_TIMEOUT, resolver.serving_context(tenant))
            .await
            .map_err(|_| {
                Error::Dependency("maintenance tenant resolution deadline exceeded".into())
            })?
            .map_err(|_| Error::Dependency("maintenance tenant resolution failed".into()))?
            .is_none()
        {
            return Ok(None);
        }
        let key = ObjectPath::from(format!("{prefix}/maintenance/{lane}/{tenant}.json"));
        let result = tokio::time::timeout(CURSOR_TIMEOUT, async {
            let r = match control.get(&key).await {
                Ok(r) => r,
                Err(object_store::Error::NotFound { .. }) => {
                    let scheduler = MaintenanceScheduler::default();
                    let hint = scheduler.hint()?;
                    return Ok((scheduler, Some(hint)));
                }
                Err(_) => return Err(Error::Dependency("maintenance cursor read failed".into())),
            };
            if r.meta.size > 4096 {
                return Ok(reset_hint());
            }
            let mut body = Vec::new();
            let mut stream = r.into_stream();
            while let Some(chunk) = stream
                .try_next()
                .await
                .map_err(|_| Error::Dependency("maintenance cursor read failed".into()))?
            {
                if chunk.len() > 4096 - body.len() {
                    return Ok(reset_hint());
                }
                body.extend_from_slice(&chunk);
            }
            Ok(decode_hint(tenant, &body))
        })
        .await
        .map_err(|_| Error::Dependency("maintenance cursor read deadline exceeded".into()))??;
        Ok(Some(result))
    }

    pub(super) async fn save(
        &self,
        lane: &str,
        tenant: &str,
        scheduler: &MaintenanceScheduler,
        before: Option<&[u8]>,
    ) -> Result<()> {
        let Self::Directory {
            control, prefix, ..
        } = self
        else {
            unreachable!("static scheduler lives in the worker");
        };
        let next = scheduler.hint()?;
        if before != Some(next.as_slice()) {
            let key = ObjectPath::from(format!("{prefix}/maintenance/{lane}/{tenant}.json"));
            tokio::time::timeout(CURSOR_TIMEOUT, control.put(&key, next.into()))
                .await
                .map_err(|_| {
                    Error::Dependency("maintenance cursor write deadline exceeded".into())
                })?
                .map_err(|_| Error::Dependency("maintenance cursor write failed".into()))?;
        }
        Ok(())
    }
}

fn decode_hint(tenant: &str, body: &[u8]) -> (MaintenanceScheduler, Option<Vec<u8>>) {
    match MaintenanceScheduler::from_hint(tenant, body) {
        Ok(scheduler) => (scheduler, Some(body.to_vec())),
        Err(_) => reset_hint(),
    }
}

fn reset_hint() -> (MaintenanceScheduler, Option<Vec<u8>>) {
    eprintln!("resetting incompatible maintenance cursor");
    (MaintenanceScheduler::default(), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{
        directory::TenantDirectoryPage,
        resolver::{LookupResult, TenantContext},
    };
    use async_trait::async_trait;
    use object_store::memory::InMemory;

    struct CustomRoster {
        pages: Vec<Vec<String>>,
    }

    #[async_trait]
    impl TenantRoster for CustomRoster {
        async fn list_tenants(
            &self,
            after: Option<&TenantDirectoryCursor>,
            _limit: usize,
        ) -> LookupResult<TenantDirectoryPage> {
            let idx = match after {
                None => 0,
                Some(cursor) => cursor.as_str().parse::<usize>().unwrap(),
            };
            let tenants = self.pages.get(idx).cloned().unwrap_or_default();
            let next_idx = idx + 1;
            let next = (next_idx < self.pages.len())
                .then(|| TenantDirectoryCursor::from_opaque(next_idx.to_string()));
            Ok(TenantDirectoryPage { tenants, next })
        }
    }

    struct UnusedResolver;

    #[async_trait]
    impl TenantResolver for UnusedResolver {
        async fn credential(
            &self,
            _key: &str,
        ) -> LookupResult<Option<Arc<crate::api::auth::CredentialBinding>>> {
            Ok(None)
        }

        async fn serving_context(&self, _tenant: &str) -> LookupResult<Option<Arc<TenantContext>>> {
            Ok(None)
        }
    }

    #[test]
    fn corrupt_advisory_cursor_restarts_and_requests_repair() {
        let bytes = MaintenanceScheduler::default().hint().unwrap();
        let (_, prior) = decode_hint("tenant", &bytes);
        assert_eq!(prior.as_deref(), Some(bytes.as_slice()));
        for invalid in [b"{".as_slice(), br#"[2,{},null]"#] {
            let (scheduler, before) = decode_hint("tenant", invalid);
            assert!(before.is_none());
            assert_eq!(scheduler.hint().unwrap(), bytes);
        }
    }

    #[tokio::test]
    async fn maintenance_roster_paginates_custom_tenant_roster() {
        let roster = MaintenanceRoster::Directory {
            index_slice_items: 1,
            retry_index_on_storage_pressure: false,
            index_interval: Duration::from_secs(1),
            source: Arc::new(CustomRoster {
                pages: vec![
                    vec!["tenant-a".into(), "tenant-b".into()],
                    vec!["tenant-c".into()],
                ],
            }),
            resolver: Arc::new(UnusedResolver),
            control: Arc::new(InMemory::new()),
            prefix: "ctrl".into(),
        };

        let mut after = None;
        let page1 = roster.page(&mut after).await.unwrap();
        assert_eq!(page1, vec!["tenant-a", "tenant-b"]);
        assert_eq!(after.as_ref().map(TenantDirectoryCursor::as_str), Some("1"));

        let page2 = roster.page(&mut after).await.unwrap();
        assert_eq!(page2, vec!["tenant-c"]);
        assert!(after.is_none());
    }
}
