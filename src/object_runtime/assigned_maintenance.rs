//! A run-once worker. Assignments name immutable engine incarnations.
use super::*;
use crate::{api::directory::DirectorySource, model::IndexId};
use futures::{StreamExt, stream};

const MAX_ASSIGNMENTS: usize = 64;

pub(super) fn parse(json: Option<&str>) -> Result<BTreeSet<IndexId>> {
    let Some(json) = json else {
        return Ok(BTreeSet::new());
    };
    if json.len() > 32 * 1024 {
        return Err(Error::Invalid(
            "maintenance assignment document too large".into(),
        ));
    }
    let rows: Vec<IndexId> = serde_json::from_str(json)?;
    if rows.len() > MAX_ASSIGNMENTS {
        return Err(Error::Invalid("too many maintenance assignments".into()));
    }
    let mut ids = BTreeSet::new();
    for id in rows {
        crate::query::validate_id(&id)?;
        s3v_catalog::validate_tenant(&id.tenant)
            .map_err(|_| Error::Invalid("invalid maintenance tenant".into()))?;
        if !ids.insert(id) {
            return Err(Error::Invalid("duplicate maintenance assignment".into()));
        }
    }
    Ok(ids)
}

pub(super) async fn run(
    engine: &Engine,
    directory: &DirectorySource,
    storage: &tenant_storage::TenantStorage,
    ids: &BTreeSet<IndexId>,
) -> Result<()> {
    let owner = uuid::Uuid::new_v4().to_string();
    // Two bounded lanes let the next index progress during a slow build or
    // tenant placement lookup. Durable claims recover a cancelled publication.
    let items = stream::iter(ids)
        .map(|id| {
            let owner = owner.as_str();
            async move {
                let result = tokio::time::timeout(
                    Duration::from_secs(450),
                    run_index(engine, directory, storage, id, owner),
                )
                .await
                .unwrap_or(Err(Error::UnknownOutcome));
                (id, result)
            }
        })
        .buffer_unordered(DIRECTORY_MAINTENANCE_CONCURRENCY);
    futures::pin_mut!(items);
    let mut checkpoints = 0usize;
    let mut compactions = 0usize;
    let mut failed = 0usize;
    while let Some((id, result)) = items.next().await {
        match result {
            Ok((checkpoint, compact)) => {
                checkpoints += usize::from(checkpoint);
                compactions += usize::from(compact);
            }
            Err(error) => {
                failed += 1;
                eprintln!("assigned maintenance for {id:?}: {error}");
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({"event":"assigned_maintenance_finished","assignments":ids.len(),"successful_item_checkpoint_selections":checkpoints,"successful_item_compactions":compactions,"failed":failed})
    );
    if failed > 0 {
        return Err(Error::Dependency("assigned maintenance pass failed".into()));
    }
    Ok(())
}

async fn run_index(
    engine: &Engine,
    directory: &DirectorySource,
    storage: &tenant_storage::TenantStorage,
    id: &IndexId,
    owner: &str,
) -> Result<(bool, bool)> {
    let assignment = directory
        .lookup_assignment(&id.tenant)
        .await
        .map_err(|_| Error::Dependency("maintenance directory lookup failed".into()))?
        .ok_or(Error::NotFound)?;
    tokio::time::timeout(
        Duration::from_secs(30),
        storage.warm_assignment(&assignment),
    )
    .await
    .map_err(|_| Error::Dependency("maintenance placement timed out".into()))??;
    let principal = Principal::local(id.tenant.clone())?;
    let checkpoint = engine.worker_tick(&principal, id, owner).await;
    let compact = engine.compact_if_needed(&principal, id).await;
    Ok((checkpoint?.manifest.is_some(), compact?.is_some()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maintenance_assignments_are_scoped_unique_and_bounded() {
        let id = serde_json::json!({"tenant":"tenant-a","index":"incarnation-1"});
        let ids = parse(Some(&serde_json::json!([id]).to_string())).unwrap();
        assert_eq!(ids.len(), 1);
        assert!(parse(None).unwrap().is_empty());
        for bad in [
            serde_json::json!([id, id]),
            serde_json::json!([{"tenant":"tenant-a","index":"../wrong"}]),
            serde_json::json!([{"index":"incarnation-1"}]),
            serde_json::json!(vec![id.clone(); MAX_ASSIGNMENTS + 1]),
        ] {
            assert!(parse(Some(&bad.to_string())).is_err());
        }
    }
}
