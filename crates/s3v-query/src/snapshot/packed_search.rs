use super::{
    CheckpointKey, Error, FilteredQueryPlan, IndexId, MaterializationTiming, Mutation,
    ProtectedCheckpointFactory, Records, Result, SharedWalBatchBudget, Snapshot, SnapshotCache,
    SnapshotReadRef, TrackedArc, load_wal,
};
use futures::{StreamExt, TryStreamExt};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    sync::Arc,
    time::Instant,
};
use tokio::sync::Semaphore;

const FILTERED_PAGE_PREFETCH: usize = 4;

// Preserve the established snapshot execution and timing parameters without
// altering the public execution entry point to satisfy a lint threshold.
#[allow(clippy::too_many_arguments)]
pub async fn search_packed_snapshot(
    blobs: SnapshotReadRef<'_>,
    factory: &dyn ProtectedCheckpointFactory,
    id: &IndexId,
    snapshot: Snapshot,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    request: crate::VectorQuery<'_>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Option<(Vec<crate::SearchHit>, Arc<Records>)>> {
    search_packed_snapshot_planned(
        blobs, factory, id, snapshot, cache, budget, cpu, request, timing, None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn search_packed_snapshot_planned(
    blobs: SnapshotReadRef<'_>,
    factory: &dyn ProtectedCheckpointFactory,
    id: &IndexId,
    mut snapshot: Snapshot,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    request: crate::VectorQuery<'_>,
    mut timing: Option<&mut MaterializationTiming>,
    plan: Option<&FilteredQueryPlan<'_>>,
) -> Result<Option<(Vec<crate::SearchHit>, Arc<Records>)>> {
    crate::validate_snapshot_membership(&snapshot)?;
    let Some(manifest) = &snapshot.manifest else {
        return Ok(None);
    };
    let started = timing.is_some().then(Instant::now);
    let key = CheckpointKey {
        index: id.clone(),
        schema: snapshot.schema.clone(),
        manifest: manifest.clone(),
    };
    let checkpoint = match (plan.and_then(|plan| plan.view(&key)), cache) {
        (Some(view), _) => view.packed().then(|| view.clone()),
        (None, Some(cache)) => cache
            .packed_manifest(blobs, key.clone())
            .await?
            .as_ref()
            .clone(),
        (None, None) => {
            let view = factory
                .open_canonical_view(blobs, id, &snapshot.schema, manifest)
                .await?;
            view.packed().then_some(view)
        }
    };
    let Some(checkpoint) = checkpoint.as_deref() else {
        return Ok(None);
    };
    if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
        timing.checkpoint_load = started.elapsed();
    }
    let watermark = manifest.indexed_through;
    snapshot
        .wal
        .retain(|wal| wal.token.last_sequence > watermark);
    let batches = load_wal(blobs, id, &snapshot, cache, budget, timing.as_deref_mut()).await?;
    let started = timing.is_some().then(Instant::now);
    let overlay = crate::replay_borrowed(
        &snapshot,
        batches.iter().map(|batch| batch.batch()),
        watermark,
        BTreeMap::new(),
    )?;
    let changed: Arc<BTreeSet<_>> = Arc::new(
        batches
            .iter()
            .flat_map(|batch| &batch.mutations)
            .map(|mutation| match mutation {
                Mutation::Upsert { document } => document.key.clone(),
                Mutation::Delete { key } => key.clone(),
            })
            .collect(),
    );
    // Changed keys and replayed records are owned independently of the
    // mutations and do not need the batches during subsequent page work.
    drop(batches);
    if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
        timing.replay = started.elapsed();
    }
    let crate::VectorQuery {
        vector,
        top_k,
        filter,
    } = request;
    // Validate vector dimension/finiteness, top_k, and filter even when 0 pages and empty WAL match.
    let _ = crate::score_records(&snapshot.schema, std::iter::empty(), vector, top_k, filter)?;
    let cpu_wait = cache
        .map(|c| c.centroid_scoring_cpu_wait)
        .filter(|wait| !wait.is_zero())
        .unwrap_or_else(|| {
            super::wal_replay::MATERIALIZED_READ_CPU_WAIT
                .try_with(|wait| *wait)
                .unwrap_or_default()
        });
    let mut hits = Vec::new();
    let mut matches = BTreeMap::new();
    let mut sequences = HashSet::new();
    let mut overlay = Some(overlay);
    let cached_filter = cache
        .filter(|cache| cache.filtered_pages.budget > 0)
        .zip(filter)
        .map(|(cache, filter)| {
            Ok::<_, Error>((
                cache,
                filter,
                Arc::<str>::from(serde_json::to_string(filter)?),
            ))
        })
        .transpose()?;
    // Read ahead only on the cached filtered path. Keep pages in manifest
    // order so sequence checks and scoring see the same verified input.
    let key = &key;
    let cached_filter = &cached_filter;
    let work = blobs.route_work();
    let ordinals: Vec<_> = (0..checkpoint.page_count())
        .filter(|&ordinal| filter.is_none_or(|filter| checkpoint.page_may_match(ordinal, filter)))
        .collect();
    let page_count = ordinals.len();
    let mut pages = futures::stream::iter(ordinals)
        .map(|ordinal| async move {
            let loaded = if let Some((cache, filter, filter_key)) = cached_filter {
                let page = cache
                    .filtered_page(blobs, key, checkpoint, ordinal, filter, filter_key)
                    .await?;
                (TrackedArc::from(page.records.clone()), Some(page))
            } else if let Some(cache) = cache {
                (
                    cache.packed_page(blobs, key, checkpoint, ordinal).await?,
                    None,
                )
            } else {
                (
                    TrackedArc::untracked(checkpoint.read_page(blobs, ordinal).await?),
                    None,
                )
            };
            if let Some(work) = work {
                work.read_page(checkpoint.page_identity(ordinal).object.bytes);
            }
            Ok::<_, Error>(loaded)
        })
        .buffered(if cached_filter.is_some() {
            FILTERED_PAGE_PREFETCH
        } else {
            1
        });
    let schema = Arc::new(snapshot.schema.clone());
    let vector: Arc<[f32]> = vector.into();
    let filter = filter.cloned().map(Arc::new);
    for ordinal in 0..=page_count {
        let (records, filtered_page) = if ordinal == page_count {
            (
                TrackedArc::untracked(overlay.take().expect("score WAL overlay once")),
                None,
            )
        } else {
            let started = timing.is_some().then(Instant::now);
            let (records, page) = pages.try_next().await?.expect("one result per page");
            if let Some(page) = &page {
                check_unique_sequences(&mut sequences, page.sequences.iter().copied())?;
            } else {
                check_unique_sequences(
                    &mut sequences,
                    records.values().map(|record| record.sequence),
                )?;
            }
            if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
                timing.checkpoint_load += started.elapsed();
            }
            (records, page)
        };
        if records.is_empty() {
            continue;
        }
        let started = timing.is_some().then(Instant::now);
        let schema = schema.clone();
        let vector = vector.clone();
        let filter = filter.clone();
        let permit = super::wal_replay::bounded_read_cpu_permit(
            cpu.clone(),
            timing.as_deref_mut(),
            "packed_scoring",
            cpu_wait,
            None,
        )
        .await?;
        let superseded = (ordinal != page_count).then(|| changed.clone());
        let (page_scored, page_hits, page_matches) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let _filtered_page = filtered_page;
            let live = records
                .iter()
                .filter(|(key, _)| superseded.as_ref().is_none_or(|keys| !keys.contains(*key)));
            let (page_scored, page_hits) =
                crate::score_records_with_count(&schema, live, &vector, top_k, filter.as_deref())?;
            let page_matches = page_hits
                .iter()
                .filter_map(|hit| records.get_key_value(&hit.key))
                .map(|(key, record)| (key.clone(), record.clone()))
                .collect::<Records>();
            Ok::<_, Error>((page_scored, page_hits, page_matches))
        })
        .await
        .map_err(|_| Error::Dependency("packed query worker failed".into()))??;
        super::explain::record_scored_rows(page_scored as u64);
        hits.extend(page_hits);
        hits.sort_unstable_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.key.cmp(&b.key))
        });
        hits.truncate(top_k);
        matches.extend(page_matches);
        matches.retain(|key, _| hits.iter().any(|hit| &hit.key == key));
        if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
            timing.scoring += started.elapsed();
        }
    }
    Ok(Some((hits, Arc::new(matches))))
}

fn check_unique_sequences(
    seen: &mut HashSet<u64>,
    sequences: impl IntoIterator<Item = u64>,
) -> Result<()> {
    if sequences.into_iter().any(|sequence| !seen.insert(sequence)) {
        return Err(Error::Corrupt(
            "duplicate canonical sequence across pages".into(),
        ));
    }
    Ok(())
}
