//! Bounded repeatable vector scans for a protected native slot snapshot.
use super::{Checkpoint, RecordSelection, read_manifest, read_record_pages};
use crate::{
    Error, Result,
    model::{IndexId, Snapshot, VersionedDocument},
    query::snapshot::{SharedWalBatchBudget, checkpoint_tail},
    storage::BlobStore,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Instant,
};
use tokio::sync::Semaphore;

type Overlay = (BTreeSet<String>, BTreeMap<String, VersionedDocument>);

pub(crate) struct FlatCutInput<'a> {
    store: &'a dyn BlobStore,
    id: &'a IndexId,
    checkpoint: Option<Checkpoint>,
    overlay: Arc<Overlay>,
    pub objects: usize,
    pub bytes: u64,
}

impl<'a> FlatCutInput<'a> {
    pub(crate) async fn open(
        store: &'a dyn BlobStore,
        id: &'a IndexId,
        snapshot: Snapshot,
        wal_budget: &SharedWalBatchBudget,
        max_objects: usize,
        max_bytes: u64,
    ) -> Result<Self> {
        s3v_query::validate_snapshot_membership(&snapshot)?;
        let watermark = snapshot.manifest.as_ref().map_or(0, |m| m.indexed_through);
        let mut objects = 0;
        let mut bytes = 0_u64;
        let mut charge = |count, encoded| {
            objects += count;
            bytes = bytes.checked_add(encoded).ok_or_else(input_capacity)?;
            if objects > max_objects || bytes > max_bytes {
                return Err(input_capacity());
            }
            Ok(())
        };
        for entry in snapshot
            .wal
            .iter()
            .filter(|wal| wal.token.last_sequence > watermark)
        {
            charge(1, entry.object.bytes)?;
        }
        let checkpoint = if let Some(manifest) = &snapshot.manifest {
            charge(1, manifest.object.bytes)?;
            let checkpoint =
                read_manifest(store, id, &snapshot.schema, watermark, &manifest.object).await?;
            // Count, sample and final assignment each traverse the same references.
            for page in &checkpoint.records_pages {
                charge(3, page.bytes.checked_mul(3).ok_or_else(input_capacity)?)?;
            }
            Some(checkpoint)
        } else {
            None
        };
        let overlay = Arc::new(checkpoint_tail(store, id, snapshot, wal_budget).await?);
        Ok(Self {
            store,
            id,
            checkpoint,
            overlay,
            objects,
            bytes,
        })
    }

    /// Keep one decoded canonical page and the already bounded WAL overlay.
    /// A blocking worker can retain them after cancellation, but makes no IO.
    pub(crate) async fn fold<S: Send + 'static>(
        &self,
        cpu: &Arc<Semaphore>,
        deadline: Instant,
        mut state: S,
        visit: impl Fn(&mut S, &VersionedDocument, bool) -> Result<()> + Copy + Send + 'static,
    ) -> Result<S> {
        let pages = self
            .checkpoint
            .as_ref()
            .map_or(0, |base| base.records_pages.len());
        let mut last_key: Option<String> = None;
        for ordinal in 0..=pages {
            if Instant::now() >= deadline {
                return Err(Error::Capacity("flat centroid training deadline".into()));
            }
            let page = match &self.checkpoint {
                Some(base) if ordinal < pages => {
                    let (page, _) = read_record_pages(
                        self.store,
                        self.id,
                        &base.schema,
                        base.indexed_through,
                        base,
                        RecordSelection::Ordinal(ordinal),
                    )
                    .await?;
                    if let Some((first, _)) = page.first_key_value()
                        && last_key.as_ref().is_some_and(|last| first <= last)
                    {
                        return Err(Error::Corrupt(
                            "flat training pages overlap or are out of order".into(),
                        ));
                    }
                    if let Some((last, _)) = page.last_key_value() {
                        last_key = Some(last.clone());
                    }
                    Some(page)
                }
                _ => None,
            };
            let overlay = self.overlay.clone();
            let permit = cpu
                .clone()
                .try_acquire_owned()
                .map_err(|_| Error::Capacity("CPU operations".into()))?;
            let permit = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
                permit,
                "checkpoint_flat_training",
                || "checkpoint_build",
            );
            state = tokio::task::spawn_blocking(move || {
                let _cpu = permit;
                let mut state = state;
                let rows = match &page {
                    Some(page) => page.values(),
                    None => overlay.1.values(),
                };
                for record in rows {
                    if Instant::now() >= deadline {
                        return Err(Error::Capacity("flat centroid training deadline".into()));
                    }
                    let live = page.is_none() || !overlay.0.contains(&record.document.key);
                    visit(&mut state, record, live)?;
                }
                Ok(state)
            })
            .await
            .map_err(|_| Error::Dependency("flat centroid scan worker failed".into()))??;
        }
        Ok(state)
    }
}

fn input_capacity() -> Error {
    Error::Capacity("flat centroid input read budget".into())
}
