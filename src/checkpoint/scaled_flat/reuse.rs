//! Copy-on-write posting pages over an authenticated scaled checkpoint.
use super::*;
use crate::checkpoint::{
    Checkpoint, RecordSelection, centroid_blocks, packed_vectors, read_manifest, read_record_pages,
};
use crate::{
    engine::FlatCutTrainingOptions,
    model::{IndexId, Snapshot},
};
use s3v_index::FlatCentroids;
use std::sync::Arc;
use tokio::sync::Semaphore;

pub(crate) struct ReuseResources<'a> {
    pub(crate) pages: &'a BuildPageBudget,
    pub(crate) cpu: Arc<Semaphore>,
}

struct InputBudget {
    objects_left: usize,
    bytes_left: u64,
}

impl InputBudget {
    fn charge(&mut self, reference: &ObjectRef) -> Result<()> {
        let exhausted = || Error::Capacity("flat centroid input read budget".into());
        self.objects_left = self.objects_left.checked_sub(1).ok_or_else(exhausted)?;
        self.bytes_left = self
            .bytes_left
            .checked_sub(reference.bytes)
            .ok_or_else(exhausted)?;
        Ok(())
    }
}

enum PlannedPage {
    Retain(ObjectRef, u64),
    Write(Bytes, PageReservation),
}

struct PlannedPosting {
    pages: Vec<PlannedPage>,
    terms: Option<Vec<u64>>,
    hints: Option<ClusterFilterHints>,
}

#[derive(Default)]
struct Edits {
    old: BTreeMap<String, VersionedDocument>,
    new: BTreeMap<String, VersionedDocument>,
}

pub(crate) struct ReusablePostings {
    directory: ScaledFlatDirectory,
    postings: Vec<PlannedPosting>,
    trained_through: u64,
}

impl ReusablePostings {
    pub(crate) async fn prepare(
        store: &dyn BlobStore,
        id: &IndexId,
        snapshot: &Snapshot,
        changed: &BTreeSet<String>,
        upserts: &BTreeMap<String, VersionedDocument>,
        options: FlatCutTrainingOptions,
        resources: ReuseResources<'_>,
    ) -> Result<Option<Self>> {
        let Some(base) = &snapshot.manifest else {
            return Ok(None);
        };
        let cursor = snapshot.cursor;
        if snapshot.slot_cut.is_none() || changed.is_empty() || cursor <= base.indexed_through {
            return Ok(None);
        }
        let schema = &snapshot.schema;
        let mut input = InputBudget {
            objects_left: options.max_input_objects,
            bytes_left: options.max_input_bytes,
        };
        input.charge(&base.object)?;
        for wal in snapshot
            .wal
            .iter()
            .filter(|wal| wal.token.last_sequence > base.indexed_through)
        {
            input.charge(&wal.object)?;
        }
        let mut checkpoint =
            read_manifest(store, id, schema, base.indexed_through, &base.object).await?;
        let Some(directory) = &checkpoint.scaled_flat else {
            return Ok(None);
        };
        let trained_through = directory
            .reused
            .as_ref()
            .map_or(base.indexed_through, |reused| reused.trained_through);
        // Keep this experiment bounded even across repeated small rebuilds.
        let mutation_budget = (trained_through / 100).clamp(256, 4_096);
        if directory.training != options.trainer || cursor - trained_through > mutation_budget {
            return Ok(None);
        }

        for reference in &directory.centers {
            input.charge(reference)?;
        }
        let changed_keys: BTreeSet<_> = changed.iter().map(String::as_str).collect();
        let ranges = checkpoint
            .record_page_ranges
            .as_ref()
            .expect("validated scaled record ranges");
        for (range, reference) in ranges.iter().zip(&checkpoint.records_pages) {
            if changed_keys
                .range(range.first()..=range.last())
                .next()
                .is_some()
            {
                input.charge(reference)?;
            }
        }
        checkpoint.load_scaled_centers(store).await?;
        let mut clusters = checkpoint
            .centroids
            .take()
            .expect("validated scaled clusters");
        let centers: Vec<_> = clusters
            .iter_mut()
            .map(|cluster| std::mem::take(&mut cluster.center))
            .collect();
        let (old, _) = read_record_pages(
            store,
            id,
            schema,
            base.indexed_through,
            &checkpoint,
            RecordSelection::Keys(&changed_keys),
        )
        .await?;
        let coordinate_work = (old.len() + upserts.len())
            .saturating_mul(centers.len())
            .saturating_mul(schema.dimension) as u64;
        if coordinate_work > options.trainer.max_distance_coordinates.min(256_000_000) {
            return Ok(None);
        }
        let permit = resources
            .cpu
            .try_acquire_owned()
            .map_err(|_| Error::Capacity("CPU operations".into()))?;
        let metric = schema.metric;
        let dimension = schema.dimension;
        let upserts = upserts.clone();
        let mut edits = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            assign_edits(centers, dimension, metric, old, upserts)
        })
        .await
        .map_err(|_| Error::Dependency("scaled posting assignment worker failed".into()))??;
        let directory = checkpoint
            .scaled_flat
            .take()
            .expect("validated scaled directory");
        let mut postings = Vec::with_capacity(clusters.len());
        let mut total_pages = 0;
        for (ordinal, cluster) in clusters.into_iter().enumerate() {
            let posting = match edits.remove(&ordinal) {
                Some(edits) => {
                    for reference in &cluster.pages {
                        input.charge(reference)?;
                    }
                    let Some(posting) = rewrite_posting(
                        store,
                        &checkpoint,
                        &directory,
                        cluster,
                        edits,
                        cursor,
                        resources.pages,
                    )
                    .await?
                    else {
                        // Compacting away an empty cluster would change the identity
                        // of every following cluster and its authenticated references.
                        return Ok(None);
                    };
                    posting
                }
                None => PlannedPosting {
                    pages: cluster
                        .pages
                        .into_iter()
                        .map(|reference| {
                            let watermark =
                                directory.page_watermark(&reference, base.indexed_through);
                            PlannedPage::Retain(reference, watermark)
                        })
                        .collect(),
                    terms: cluster.filter_terms,
                    hints: cluster.filter_hints,
                },
            };
            total_pages += posting.pages.len();
            if total_pages > MAX_SCALED_FLAT_PAGES {
                return Ok(None);
            }
            postings.push(posting);
        }
        Ok(Some(Self {
            directory,
            postings,
            trained_through,
        }))
    }

    pub(in crate::checkpoint) async fn upload(
        mut self,
        store: &dyn BlobStore,
        prefix: &str,
        canonical_pages: usize,
    ) -> Result<(Vec<Cluster>, ScaledFlatDirectory)> {
        let total_pages: usize = self
            .postings
            .iter()
            .map(|posting| posting.pages.len())
            .sum();
        if 1 + canonical_pages + total_pages + self.directory.centers.len()
            > crate::lifecycle::MAX_RETIREMENT_OBJECTS
        {
            return Err(Error::Capacity(
                "scaled flat checkpoint reference count".into(),
            ));
        }
        let mut clusters = Vec::with_capacity(self.postings.len());
        let mut watermarks = BTreeMap::new();
        for (cluster, posting) in self.postings.into_iter().enumerate() {
            let mut pages = Vec::with_capacity(posting.pages.len());
            for (ordinal, planned) in posting.pages.into_iter().enumerate() {
                let reference = match planned {
                    PlannedPage::Retain(reference, watermark) => {
                        watermarks.insert(reference.key.clone(), watermark);
                        reference
                    }
                    PlannedPage::Write(bytes, charge) => {
                        let key = format!("{prefix}/scaled-postings/{cluster}/{ordinal}");
                        let reference = store.put(&key, bytes).await?;
                        checked_reference(&reference, &key)?;
                        drop(charge);
                        reference
                    }
                };
                pages.push(reference);
            }
            clusters.push(Cluster {
                center: Vec::new(),
                pages,
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: posting.terms,
                filter_hints: posting.hints,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            });
        }
        self.directory.reused = Some(ReusedPostingScopes {
            trained_through: self.trained_through,
            watermarks,
        });
        Ok((clusters, self.directory))
    }
}

fn assign_edits(
    centers: Vec<Vec<f64>>,
    dimension: usize,
    metric: crate::model::Metric,
    old: BTreeMap<String, VersionedDocument>,
    upserts: BTreeMap<String, VersionedDocument>,
) -> Result<BTreeMap<usize, Edits>> {
    let mut edits = BTreeMap::<_, Edits>::new();
    let mut scratch = vec![0.0; dimension];
    for (key, record) in old {
        let (cluster, _) =
            FlatCentroids::assign_to(&centers, metric, &record.document.vector, &mut scratch)?;
        edits.entry(cluster).or_default().old.insert(key, record);
    }
    for (key, record) in upserts {
        let (cluster, _) =
            FlatCentroids::assign_to(&centers, metric, &record.document.vector, &mut scratch)?;
        edits.entry(cluster).or_default().new.insert(key, record);
    }
    Ok(edits)
}

async fn rewrite_posting(
    store: &dyn BlobStore,
    checkpoint: &Checkpoint,
    directory: &ScaledFlatDirectory,
    cluster: Cluster,
    mut edits: Edits,
    cursor: u64,
    budget: &BuildPageBudget,
) -> Result<Option<PlannedPosting>> {
    let mut terms = cluster.filter_terms.map(|_| BTreeSet::new());
    let mut hints = cluster.filter_hints.map(|_| ClusterFilterHints::default());
    let mut pages = Vec::with_capacity(cluster.pages.len());
    let page_count = cluster.pages.len();
    for (ordinal, reference) in cluster.pages.into_iter().enumerate() {
        let watermark = directory.page_watermark(&reference, checkpoint.indexed_through);
        let page = centroid_blocks::read_page(
            store,
            &checkpoint.index,
            &checkpoint.schema,
            watermark,
            &reference,
        )
        .await?;
        let mut dirty = false;
        let mut survivors = BTreeMap::new();
        for record in page.records {
            let key = &record.document.key;
            if let Some(previous) = edits.old.remove(key) {
                if previous != record {
                    return Err(corrupt("old posting disagrees with canonical record"));
                }
                dirty = true;
            } else if survivors.insert(key.clone(), record).is_some() {
                return Err(corrupt("duplicate record in scaled flat posting page"));
            }
        }
        if ordinal + 1 == page_count && !edits.new.is_empty() {
            for (key, record) in std::mem::take(&mut edits.new) {
                if survivors.insert(key, record).is_some() {
                    return Err(corrupt("scaled flat insert shadows a retained record"));
                }
            }
            dirty = true;
        }
        if terms.is_some() || hints.is_some() {
            for record in survivors.values() {
                append_filter_terms(&mut terms, record);
                if let Some(hints) = &mut hints {
                    hints.observe_metadata(&record.document.metadata);
                }
            }
        }
        if dirty {
            packed_vectors::encode_pages_emitting(
                &checkpoint.index,
                &checkpoint.schema,
                cursor,
                survivors.values(),
                |bytes, _| {
                    let reservation = budget.try_reserve(bytes.len())?;
                    pages.push(PlannedPage::Write(bytes, reservation));
                    Ok(())
                },
            )?;
        } else {
            pages.push(PlannedPage::Retain(reference, watermark));
        }
    }
    if !edits.old.is_empty() {
        return Err(corrupt(
            "scaled flat posting lacks an edited canonical record",
        ));
    }
    Ok((!pages.is_empty()).then(|| PlannedPosting {
        pages,
        terms: terms.map(|terms| terms.into_iter().collect()),
        hints,
    }))
}
