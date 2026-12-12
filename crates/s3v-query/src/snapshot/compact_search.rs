use super::{
    CachedCandidateBatch, CentroidPageData, CheckpointKey, CheckpointPageKey, Error,
    FilteredQueryPlan, IndexId, MATERIALIZED_READ_CPU_WAIT, MaterializationTiming, PhaseTimer,
    ProtectedCandidateBatch, ProtectedCheckpointView, Records, Result,
    SharedCentroidPageScratchBudget, SharedCompactWorkspaceBudget, SharedWalBatchBudget, Snapshot,
    SnapshotCache, SnapshotReadRef, bounded_read_cpu_permit, centroid_page_budget,
    compact_workspace, json_value_charge, read_cpu_permit, replay_cache, route_plan,
};
use futures::{FutureExt, StreamExt, TryStreamExt};
use s3v_proto::{IndexSchema, ObjectRef, VersionedDocument};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex},
};
use tokio::sync::{Notify, Semaphore};

tokio::task_local! {
    static GLOBAL_RERANK_SLOT: (Arc<GlobalRerankCoordinator>, usize);
}

enum GlobalSlotState {
    Pending,
    Left,
    Submitted {
        encoding: s3v_index::Encoding,
        scores: Vec<(f64, u64, usize)>,
    },
}

struct GlobalRerankInner {
    slots: Vec<GlobalSlotState>,
    pending_count: usize,
    skip_pruning: bool,
    selection: Option<HashMap<usize, BTreeSet<usize>>>,
}

/// Coordinates global top-`global_budget` compact-rerank selection across concurrent shards
/// so distant shards skip expensive canonical rerank page GETs.
pub struct GlobalRerankCoordinator {
    global_budget: usize,
    inner: Mutex<GlobalRerankInner>,
    notify: Notify,
}

impl GlobalRerankCoordinator {
    pub fn new(expected_shards: usize, global_budget: usize) -> Self {
        let slots = (0..expected_shards)
            .map(|_| GlobalSlotState::Pending)
            .collect();
        Self {
            global_budget,
            inner: Mutex::new(GlobalRerankInner {
                slots,
                pending_count: expected_shards,
                skip_pruning: expected_shards <= 1 || global_budget == 0,
                selection: None,
            }),
            notify: Notify::new(),
        }
    }

    fn finalize_locked(inner: &mut GlobalRerankInner, global_budget: usize) {
        if inner.selection.is_some() || inner.skip_pruning {
            return;
        }
        let mut expected_encoding: Option<s3v_index::Encoding> = None;
        let mut combined: Vec<(f64, u64, usize, usize)> = Vec::new();
        for (slot, state) in inner.slots.iter().enumerate() {
            if let GlobalSlotState::Submitted { encoding, scores } = state {
                if let Some(first) = expected_encoding {
                    if *encoding != first {
                        inner.skip_pruning = true;
                        return;
                    }
                } else {
                    expected_encoding = Some(*encoding);
                }
                for &(distance, sequence, local_idx) in scores {
                    combined.push((distance, sequence, slot, local_idx));
                }
            }
        }
        combined.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        combined.truncate(global_budget);
        let mut map: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        for (_, _, slot, local_idx) in combined {
            map.entry(slot).or_default().insert(local_idx);
        }
        inner.selection = Some(map);
    }

    fn leave(&self, slot: usize) {
        let notify = {
            let mut inner = self.inner.lock().expect("global rerank lock");
            let Some(slot_state) = inner.slots.get_mut(slot) else {
                return;
            };
            if matches!(*slot_state, GlobalSlotState::Pending) {
                *slot_state = GlobalSlotState::Left;
                inner.pending_count = inner.pending_count.saturating_sub(1);
                if inner.pending_count == 0 {
                    Self::finalize_locked(&mut inner, self.global_budget);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if notify {
            self.notify.notify_waiters();
        }
    }

    /// Submit one shard's candidate distances `(distance, sequence, local_idx)` and wait until all
    /// participating shards have submitted or exited early. Returns `Some(retained_indices)` or
    /// `None` if cross-shard pruning is disabled/aborted (mixed encodings, etc.).
    pub(super) async fn submit_and_wait(
        &self,
        slot: usize,
        encoding: s3v_index::Encoding,
        scores: Vec<(f64, u64, usize)>,
    ) -> Option<BTreeSet<usize>> {
        let mut notify_now = false;
        let ready = {
            let mut inner = self.inner.lock().expect("global rerank lock");
            let slot_state = inner.slots.get_mut(slot)?;
            if !matches!(*slot_state, GlobalSlotState::Pending) {
                return None;
            }
            *slot_state = GlobalSlotState::Submitted { encoding, scores };
            inner.pending_count = inner.pending_count.saturating_sub(1);
            if inner.pending_count == 0 {
                Self::finalize_locked(&mut inner, self.global_budget);
                notify_now = true;
            }
            notify_now
        };
        if ready {
            self.notify.notify_waiters();
        }
        loop {
            let notified = {
                let inner = self.inner.lock().expect("global rerank lock");
                if inner.pending_count == 0 {
                    if inner.skip_pruning {
                        return None;
                    }
                    return Some(
                        inner
                            .selection
                            .as_ref()
                            .and_then(|map| map.get(&slot).cloned())
                            .unwrap_or_default(),
                    );
                }
                self.notify.notified()
            };
            notified.await;
        }
    }
}

struct ShardRerankGuard {
    coordinator: Arc<GlobalRerankCoordinator>,
    slot: usize,
}

impl Drop for ShardRerankGuard {
    fn drop(&mut self) {
        self.coordinator.leave(self.slot);
    }
}

/// Bind a shard future to a `GlobalRerankCoordinator` slot with an RAII exit guard so early
/// exits or cancellations release waiting sibling shards cleanly.
pub async fn with_global_rerank_shard<F>(
    coordinator: Arc<GlobalRerankCoordinator>,
    shard_slot: usize,
    future: F,
) -> F::Output
where
    F: std::future::Future,
{
    let _guard = ShardRerankGuard {
        coordinator: Arc::clone(&coordinator),
        slot: shard_slot,
    };
    GLOBAL_RERANK_SLOT
        .scope((coordinator, shard_slot), future)
        .await
}

struct RetainedCentroidPage {
    page: Arc<CentroidPageData>,
    _reservation: centroid_page_budget::CentroidPageScratchReservation,
}

impl std::ops::Deref for RetainedCentroidPage {
    type Target = CentroidPageData;

    fn deref(&self) -> &Self::Target {
        &self.page
    }
}

impl RetainedCentroidPage {
    fn new(page: Arc<CentroidPageData>, scratch: &SharedCentroidPageScratchBudget) -> Result<Self> {
        let charge = page.scratch_charge;
        Ok(Self {
            page,
            _reservation: scratch.try_reserve(charge)?,
        })
    }
}

// The two hash sets store one sequence and one owned key per visited posting.
// The per-row allowance covers their entries and table overhead. The per-page
// allowance covers small sets and the reservation entry.
pub(super) fn centroid_identity_charge(records: &[VersionedDocument]) -> usize {
    records
        .iter()
        .fold(0, |charge: usize, record| {
            charge
                .saturating_add(96)
                .saturating_add(record.document.key.len())
        })
        .saturating_add(if records.is_empty() { 0 } else { 512 })
}

#[derive(Default)]
struct PostingScores {
    sequences: HashSet<u64>,
    keys: HashSet<Box<str>>,
    identities: Vec<centroid_page_budget::CentroidPageScratchReservation>,
    best: Vec<(crate::SearchHit, VersionedDocument)>,
}

impl PostingScores {
    fn verify_identities(
        &mut self,
        page: &CentroidPageData,
        scratch: &SharedCentroidPageScratchBudget,
    ) -> Result<()> {
        self.identities
            .push(scratch.try_reserve(centroid_identity_charge(&page.records))?);
        self.sequences.reserve(page.records.len());
        self.keys.reserve(page.records.len());
        for record in &page.records {
            let key = record.document.key.as_str();
            if !self.sequences.insert(record.sequence) || self.keys.contains(key) {
                return Err(Error::Corrupt(
                    "checkpoint duplicate centroid record identity".into(),
                ));
            }
            self.keys.insert(key.into());
        }
        Ok(())
    }

    fn merge(&mut self, ranked: Vec<(&VersionedDocument, f64)>, top_k: usize) {
        for (record, distance) in ranked {
            let key = &record.document.key;
            let index = self.best.partition_point(|(hit, _)| {
                hit.distance
                    .total_cmp(&distance)
                    .then_with(|| hit.key.cmp(key))
                    .is_lt()
            });
            if index == top_k {
                break;
            }
            if self.best.len() == top_k {
                self.best.pop();
            }
            self.best.insert(
                index,
                (
                    crate::SearchHit {
                        key: key.clone(),
                        distance,
                        sequence: record.sequence,
                    },
                    record.clone(),
                ),
            );
        }
    }
}

#[cfg(test)]
#[derive(Clone)]
pub(super) struct CentroidScoringGate {
    started: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
    release: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
}

#[cfg(test)]
impl CentroidScoringGate {
    pub(super) fn channel() -> (
        Self,
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        (
            Self {
                started: Arc::new(Mutex::new(Some(started_tx))),
                release: Arc::new(Mutex::new(Some(release_rx))),
            },
            started_rx,
            release_tx,
        )
    }

    pub(super) fn wait(self) {
        let started = self.started.lock().unwrap().take();
        if let Some(started) = started {
            started.send(()).unwrap();
        }
        let release = self.release.lock().unwrap().take();
        if let Some(release) = release {
            release.recv().unwrap();
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn search_centroid_pages(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    cpu: Arc<Semaphore>,
    ranked: &[&s3v_index::centroid_blocks::Cluster],
    request: crate::CentroidQuery<'_>,
    overlay: Records,
    changed: BTreeSet<String>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed,
        records: overlay,
    });
    search_centroid_pages_overlay(
        blobs, cache, key, checkpoint, cpu, ranked, request, overlay, timing,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_centroid_pages_overlay(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    cpu: Arc<Semaphore>,
    ranked: &[&s3v_index::centroid_blocks::Cluster],
    request: crate::CentroidQuery<'_>,
    overlay: Arc<replay_cache::ReplayOverlay>,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
    let overlay_eligible = match request.filter {
        Some(filter) => overlay
            .records
            .values()
            .filter(|record| s3v_filter::matches(filter, &record.document.metadata))
            .count(),
        None => overlay.records.len(),
    };
    let schema = Arc::new(key.schema.clone());
    let vector: Arc<[f32]> = request.vector.into();
    let filter = request.filter.cloned().map(Arc::new);
    let scores = Arc::new(Mutex::new(PostingScores::default()));
    let top_k = request.top_k;
    let mut posting_wait = cache.posting_cpu_wait_budget;
    let mut remaining = request.probes.min(ranked.len());
    let mut eligible = overlay_eligible;
    let mut encoded_bytes = 0;
    let mut next = 0;
    let work = blobs.route_work();
    // An empty group consumes no probe. Expand only after the originally
    // selected groups have been scored, as in the full materialization path.
    while next < ranked.len() && (remaining > 0 || eligible < top_k) {
        let end = (next + remaining.max(1)).min(ranked.len());
        let mut refs = Vec::new();
        for cluster in &ranked[next..end] {
            for (index, page) in cluster.pages.iter().enumerate() {
                refs.push((index + 1 == cluster.pages.len(), page.clone()));
            }
        }
        let mut group_matches = 0;
        let mut refs = refs.into_iter().peekable();
        let cached_batch_limit = cache.centroid_read_window.max(16);
        loop {
            if refs.peek().is_none() {
                break;
            }
            let fetch = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
            let mut fetched = Vec::new();
            while fetched.len() < cached_batch_limit {
                let Some((_, reference)) = refs.peek() else {
                    break;
                };
                let Some(page) = cache.cached_centroid_page(key, reference) else {
                    break;
                };
                let bytes = reference.bytes;
                let (last, _) = refs.next().expect("peeked ref must exist");
                if let Some(work) = work {
                    work.read_page(bytes);
                }
                fetched.push((last, page));
            }
            if fetched.is_empty() {
                let wave: Vec<_> = refs.by_ref().take(cache.centroid_read_window).collect();
                fetched = futures::stream::iter(wave)
                    .map(|(last, reference)| async move {
                        let bytes = reference.bytes;
                        let page = cache
                            .centroid_page(blobs, checkpoint, key, reference)
                            .await?;
                        if let Some(work) = work {
                            work.read_page(bytes);
                        }
                        Ok::<_, Error>((last, page))
                    })
                    .buffered(cache.centroid_read_window)
                    .try_collect()
                    .await?;
            }
            drop(fetch);

            for (_, page) in &fetched {
                encoded_bytes += page.encoded_bytes as u64;
                if encoded_bytes > checkpoint.full_precision_posting_byte_limit() {
                    return Err(Error::Corrupt("checkpoint centroid byte limit".into()));
                }
            }
            let permit = bounded_read_cpu_permit(
                cpu.clone(),
                timing.as_deref_mut(),
                "posting_scoring",
                cache.centroid_scoring_cpu_wait,
                posting_wait.as_mut(),
            )
            .await?;
            let _score = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.scoring));
            let (state, schema, vector, filter, overlay_ref, scratch) = (
                scores.clone(),
                schema.clone(),
                vector.clone(),
                filter.clone(),
                overlay.clone(),
                cache.centroid_page_scratch.clone(),
            );
            #[cfg(test)]
            let mut scoring_gate = cache.centroid_scoring_gate.clone();
            let counts = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let result = (|| {
                    let mut scores = state.lock().expect("posting scoring state");
                    let mut counts = Vec::with_capacity(fetched.len());
                    for (last, page) in fetched {
                        let page = RetainedCentroidPage::new(page, &scratch)?;
                        #[cfg(test)]
                        if let Some(gate) = scoring_gate.take() {
                            gate.wait();
                        }
                        scores.verify_identities(&page, &scratch)?;
                        let (count, ranked) = crate::rank_prevalidated_centroid_page(
                            &schema,
                            &page.records,
                            page.precomputed_norms(&schema),
                            &overlay_ref.changed,
                            &vector,
                            top_k,
                            filter.as_deref(),
                        )?;
                        scores.merge(ranked, top_k);
                        counts.push((last, count));
                    }
                    Ok::<_, Error>(counts)
                })();
                // A cancelled waiter can leave this worker as the last owner.
                // Release its pages and identity scratch before releasing CPU.
                drop(state);
                result
            })
            .await
            .map_err(|_| Error::Dependency("centroid scoring failed".into()))??;
            for (last, count) in counts {
                eligible += count;
                group_matches += count;
                if last {
                    if let Some(work) = work {
                        work.complete_group();
                    }
                    remaining = remaining.saturating_sub(usize::from(group_matches > 0));
                    group_matches = 0;
                }
            }
        }
        next = end;
    }

    let mut scores = Arc::into_inner(scores)
        .expect("no pending scorer")
        .into_inner()
        .expect("posting scoring state");
    // Once all selected pages pass integrity checks, their identities can drain.
    scores.sequences.clear();
    scores.keys.clear();
    scores.identities.clear();
    if overlay_eligible > 0 {
        let permit = bounded_read_cpu_permit(
            cpu,
            timing.as_deref_mut(),
            "overlay_scoring",
            cache.centroid_scoring_cpu_wait,
            None,
        )
        .await?;
        let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
        scores = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let (_, ranked) =
                crate::rank_records(&schema, &overlay.records, &vector, top_k, filter.as_deref())?;
            scores.merge(ranked, top_k);
            Ok::<_, Error>(scores)
        })
        .await
        .map_err(|_| Error::Dependency("centroid overlay scoring failed".into()))??;
    }
    let mut records = Records::new();
    let hits = scores
        .best
        .into_iter()
        .map(|(hit, record)| {
            records.insert(hit.key.clone(), record);
            hit
        })
        .collect();
    Ok((hits, Arc::new(records)))
}

// Distances can be negative for the one-bit estimator. Use total_cmp to
// keep the max heap ordered by worst candidate, including the tie-break.
pub(super) struct CompactCandidate {
    pub(super) distance: f64,
    pub(super) key: String,
    ordinal: u32,
    cluster: Option<usize>,
    sequence: u64,
}

impl PartialEq for CompactCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for CompactCandidate {}

impl PartialOrd for CompactCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CompactCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.key.cmp(&other.key))
            .then_with(|| self.cluster.cmp(&other.cluster))
            .then_with(|| self.ordinal.cmp(&other.ordinal))
            .then_with(|| self.sequence.cmp(&other.sequence))
    }
}

#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub async fn search_compact_pages(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    request: crate::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: Records,
    changed: &BTreeSet<&str>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: changed.iter().map(|key| (*key).to_owned()).collect(),
        records: overlay,
    });
    search_compact_pages_timed(
        blobs,
        cache,
        cpu,
        workspace,
        key,
        checkpoint,
        encoding,
        clusters,
        &[],
        &[],
        request,
        rerank,
        overlay,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_compact_pages_timed(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    cluster_rotations: &[Option<Arc<[f64]>>],
    cluster_centers: &[Arc<[f64]>],
    request: crate::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: Arc<replay_cache::ReplayOverlay>,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
    use s3v_index::{coordinates, squared_distance};

    let overlay_eligible = match request.filter {
        Some(filter) => overlay
            .records
            .values()
            .filter(|record| s3v_filter::matches(filter, &record.document.metadata))
            .count(),
        None => overlay.records.len(),
    };
    let vector = Arc::new(request.vector.to_vec());
    let coordinates = coordinates(key.schema.metric, &vector);
    let q_rot: Option<Arc<[f64]>> = (encoding == s3v_index::Encoding::RaBitQ)
        .then(|| s3v_index::rabitq::rotate(key.schema.dimension, &coordinates).ok())
        .flatten()
        .map(Arc::from);
    let mut ranked: Vec<(usize, &s3v_index::centroid_blocks::Cluster, f64)> = clusters
        .iter()
        .copied()
        .enumerate()
        .map(|(orig_idx, cluster)| {
            let dist_sq = squared_distance(&cluster.center, &coordinates);
            (orig_idx, cluster, dist_sq)
        })
        .collect();
    ranked.sort_by_key(|a| a.2.to_bits());
    let max_candidates =
        compact_workspace::max_selected_candidates_for_budget(workspace, key.schema.dimension);
    let limit = rerank
        .unwrap_or_else(|| {
            match encoding {
                s3v_index::Encoding::Int8 => 32,
                s3v_index::Encoding::OneBit => 512,
                s3v_index::Encoding::RaBitQ => 128,
            }
            .min(max_candidates)
        })
        .max(request.top_k);
    let mut candidates = workspace.candidates(limit)?;
    let mut bundle_wait = cache.posting_cpu_wait_budget;
    let mut remaining = request.probes.min(ranked.len());
    let mut next = 0;
    while next < ranked.len()
        && (remaining > 0 || candidates.values.len() + overlay_eligible < request.top_k)
    {
        let end = (next + remaining.max(1)).min(ranked.len());
        let cursor = key.manifest.indexed_through;
        let mut positions = HashMap::new();
        let mut refs: Vec<(ObjectRef, Vec<usize>)> = Vec::new();
        for (index, (_, cluster, _)) in ranked.iter().enumerate().take(end).skip(next) {
            for reference in &cluster.pages {
                let position = *positions.entry(reference).or_insert_with(|| {
                    let position = refs.len();
                    refs.push((reference.clone(), Vec::new()));
                    position
                });
                refs[position].1.push(index);
            }
        }
        let cache_candidates = cache.cache_packed_pages && cache.compact_candidates.budget > 0;
        let mut batch_items: Vec<(Vec<usize>, Arc<dyn ProtectedCandidateBatch>)> =
            Vec::with_capacity(refs.len());
        let mut misses: Vec<(ObjectRef, Vec<usize>)> = Vec::new();
        for (reference, indexes) in refs {
            if cache_candidates {
                let page_key = CheckpointPageKey {
                    checkpoint: key.clone(),
                    object: reference.clone(),
                };
                if let Some(cached) = cache.compact_candidates.get(&page_key) {
                    batch_items.push((indexes, Arc::clone(&cached.0)));
                    continue;
                }
            }
            misses.push((reference, indexes));
        }
        if !misses.is_empty() {
            let fetch = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
            let mut pages = futures::stream::iter(misses)
                .map(|(reference, indexes)| async move {
                    let page_key = CheckpointPageKey {
                        checkpoint: key.clone(),
                        object: reference.clone(),
                    };
                    let cached = cache
                        .compact_candidate_loads
                        .get_or_init(page_key.clone(), || {}, async {
                            if cache_candidates
                                && let Some(cached) = cache.compact_candidates.get(&page_key)
                            {
                                return Ok(cached);
                            }
                            let _read = cache
                                .centroid_reads
                                .acquire()
                                .await
                                .expect("cache owns semaphore");
                            let batch = checkpoint
                                .read_candidate_batch(blobs, &reference, encoding)
                                .await?;
                            cache.metrics.observe_compact_page_read("candidate");
                            let wrapped = CachedCandidateBatch(batch);
                            if cache_candidates {
                                let charge = usize::try_from(reference.bytes)
                                    .unwrap_or(usize::MAX)
                                    .max(1024);
                                Ok(cache.compact_candidates.remember(page_key, wrapped, charge))
                            } else {
                                Ok(Arc::new(wrapped))
                            }
                        })
                        .await?;
                    Ok::<_, Error>((indexes, Arc::clone(&cached.0)))
                })
                .buffer_unordered(cache.centroid_read_window);
            while let Some(item) = pages.try_next().await? {
                batch_items.push(item);
            }
            drop(fetch);
        }

        let mut nonempty = vec![false; end - next];
        if !batch_items.is_empty() {
            enum ClusterCenter {
                None,
                Shared(Arc<[f64]>),
                Owned(Vec<f64>),
            }

            impl ClusterCenter {
                fn as_deref(&self) -> Option<&[f64]> {
                    match self {
                        Self::None => None,
                        Self::Shared(arc) => Some(arc.as_ref()),
                        Self::Owned(vec) => Some(vec.as_slice()),
                    }
                }
            }

            struct SelectedClusterTarget {
                index: usize,
                member: usize,
                center: ClusterCenter,
                c_rot: Option<Arc<[f64]>>,
                q_rel_norm_sq: f64,
                local: bool,
                page_count: usize,
            }

            struct ScoredBatchItem {
                clusters: Vec<SelectedClusterTarget>,
                batch: Arc<dyn ProtectedCandidateBatch>,
            }

            let cpu_wait = if cache.centroid_scoring_cpu_wait.is_zero() {
                MATERIALIZED_READ_CPU_WAIT
                    .try_with(|wait| *wait)
                    .unwrap_or_default()
            } else {
                cache.centroid_scoring_cpu_wait
            };
            let permit = bounded_read_cpu_permit(
                cpu.clone(),
                timing.as_deref_mut(),
                "bundle_scoring",
                cpu_wait,
                bundle_wait.as_mut(),
            )
            .await?;
            let _score = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.scoring));
            let scored_batches: Vec<ScoredBatchItem> = batch_items
                .into_iter()
                .map(|(indexes, batch)| {
                    let can_omit_center = q_rot.is_some() && batch.supports_prepared_rabitq();
                    let clusters = indexes
                        .into_iter()
                        .map(|index| {
                            let (orig_idx, cluster, dist_sq) = ranked[index];
                            let local = !cluster.rerank_pages.is_empty();
                            let page_count = if local {
                                cluster.rerank_pages.len()
                            } else {
                                checkpoint.page_count()
                            };
                            let c_rot = cluster_rotations
                                .get(orig_idx)
                                .and_then(|rot| rot.as_ref())
                                .cloned();
                            let center = if can_omit_center
                                && c_rot.is_some()
                                && dist_sq.is_finite()
                                && cluster.center.len() == key.schema.dimension
                            {
                                ClusterCenter::None
                            } else if let Some(shared) = cluster_centers.get(orig_idx) {
                                ClusterCenter::Shared(Arc::clone(shared))
                            } else {
                                ClusterCenter::Owned(cluster.center.clone())
                            };
                            SelectedClusterTarget {
                                index,
                                member: orig_idx,
                                center,
                                c_rot,
                                q_rel_norm_sq: dist_sq,
                                local,
                                page_count,
                            }
                        })
                        .collect();
                    ScoredBatchItem { clusters, batch }
                })
                .collect();
            let vector = vector.clone();
            let q_rot = q_rot.clone();
            let metric = key.schema.metric;
            let overlay_ref = overlay.clone();
            let has_changed = !overlay_ref.changed.is_empty();
            #[cfg(test)]
            let workspace = workspace.clone();
            let (reply, receive) = tokio::sync::oneshot::channel();
            let worker = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let result = (|| {
                    let mut nonempty = Vec::new();
                    let mut cutoff = if candidates.values.len() == limit {
                        candidates.values.peek().expect("non-empty heap").distance
                    } else {
                        f64::INFINITY
                    };
                    for item in scored_batches {
                        let frames = item.batch.frames(item.clusters[0].member)?;
                        for target in item.clusters {
                            let mut found = false;
                            for (_, frame) in frames.iter().filter(|(id, _)| *id == target.member) {
                                found = true;
                                let target_cluster = target.local.then_some(target.index);
                                let eligible = frame.score_threshold_prepared(
                                    target.center.as_deref(),
                                    metric,
                                    &vector,
                                    q_rot.as_deref(),
                                    target.c_rot.as_deref(),
                                    Some(target.q_rel_norm_sq),
                                    target.page_count,
                                    cursor,
                                    &mut cutoff,
                                    has_changed,
                                    |key| overlay_ref.changed.contains(key),
                                    |ordinal, sequence, key, distance, cutoff_ref| {
                                        if candidates.values.len() < limit {
                                            candidates.values.push(CompactCandidate {
                                                distance,
                                                key: key.to_owned(),
                                                ordinal,
                                                cluster: target_cluster,
                                                sequence,
                                            });
                                            if candidates.values.len() == limit {
                                                *cutoff_ref = candidates
                                                    .values
                                                    .peek()
                                                    .expect("non-empty heap")
                                                    .distance;
                                            }
                                            return;
                                        }
                                        if let Some(mut worst) = candidates.values.peek_mut() {
                                            if distance > worst.distance {
                                                return;
                                            }
                                            if distance == worst.distance
                                                && distance
                                                    .total_cmp(&worst.distance)
                                                    .then_with(|| key.cmp(&worst.key))
                                                    .is_ge()
                                            {
                                                return;
                                            }
                                            worst.distance = distance;
                                            worst.key.clear();
                                            worst.key.push_str(key);
                                            worst.ordinal = ordinal;
                                            worst.cluster = target_cluster;
                                            worst.sequence = sequence;
                                        }
                                        *cutoff_ref = candidates
                                            .values
                                            .peek()
                                            .expect("non-empty heap")
                                            .distance;
                                    },
                                )?;
                                if eligible {
                                    nonempty.push(target.index);
                                }
                            }
                            if !found {
                                return Err(Error::Corrupt(
                                    "candidate bundle missing selected centroid".into(),
                                ));
                            }
                        }
                    }
                    Ok(nonempty)
                })();
                #[cfg(test)]
                let result = workspace.complete_scoring_for_test(result, candidates.values.len());
                match result {
                    Ok(nonempty) => {
                        // A successful reply retains the heap and reservation in the
                        // receiver. A closed receiver returns that state to this worker
                        // instead of orphaning it in the detached task's output slot.
                        if let Err(unsent) = reply.send(Ok((candidates, nonempty)))
                            && let Ok((candidates, _)) = unsent
                        {
                            compact_workspace::release_candidates_for_worker(candidates);
                        }
                    }
                    Err(error) => {
                        compact_workspace::release_candidates_for_worker(candidates);
                        let _ = reply.send(Err(error));
                    }
                }
                #[cfg(test)]
                workspace.after_worker_for_test();
            });
            let result = receive
                .await
                .map_err(|_| Error::Dependency("compact candidate scoring failed".into()));
            // Join the worker after receiving its reply so its CPU permit is dropped
            // before the next window or subsequent query tries to acquire CPU.
            // Caller cancellation before `receive.await` resolves still relies on the
            // detached worker's failed-send cleanup path.
            let _ = worker.await;
            let (updated, eligible) = result??;
            candidates = updated;
            for index in eligible {
                nonempty[index - next] = true;
            }
        }
        remaining =
            remaining.saturating_sub(nonempty.into_iter().filter(|eligible| *eligible).count());
        next = end;
    }

    if request.filter.is_none()
        && let Ok((coordinator, slot)) =
            GLOBAL_RERANK_SLOT.try_with(|pair| (Arc::clone(&pair.0), pair.1))
    {
        let mut all: Vec<CompactCandidate> = candidates.values.drain().collect();
        let scores: Vec<(f64, u64, usize)> = all
            .iter()
            .enumerate()
            .map(|(idx, candidate)| (candidate.distance, candidate.sequence, idx))
            .collect();
        let selection = coordinator.submit_and_wait(slot, encoding, scores).await;
        match selection {
            Some(keep) => {
                for (idx, item) in all.drain(..).enumerate() {
                    if keep.contains(&idx) {
                        candidates.values.push(item);
                    }
                }
            }
            None => {
                for item in all {
                    candidates.values.push(item);
                }
            }
        }
    }

    if candidates.values.is_empty() {
        drop(candidates);
        if overlay.records.is_empty() {
            return Ok((Vec::new(), Arc::new(Records::new())));
        }
        let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
        let hits = crate::score_records(
            &key.schema,
            overlay.records.iter(),
            request.vector,
            request.top_k,
            request.filter,
        )?;
        let matched = hits
            .iter()
            .map(|hit| {
                let record = overlay
                    .records
                    .get(&hit.key)
                    .cloned()
                    .expect("scored overlay candidate");
                (hit.key.clone(), record)
            })
            .collect();
        return Ok((hits, Arc::new(matched)));
    }

    let selected_count = candidates.values.len();
    // Reserve a conservative bounded payload for every selected canonical record
    // before its full-precision page read, independently of the replay overlay.
    let _selected_records = workspace.select_records(selected_count, key.schema.dimension)?;
    #[cfg(test)]
    workspace.before_rerank_read_for_test().await;
    let (candidates, _candidate_reservation) = candidates.into_parts();
    let mut groups: BTreeMap<(Option<usize>, usize), Vec<CompactCandidate>> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for candidate in candidates {
        if !seen.insert(candidate.sequence) {
            return Err(Error::Corrupt(
                "duplicate compact candidate sequence".into(),
            ));
        }
        groups
            .entry((candidate.cluster, candidate.ordinal as usize))
            .or_default()
            .push(candidate);
    }
    let requests: Vec<_> = groups
        .into_iter()
        .map(|((cluster, ordinal), candidates)| {
            let local = cluster.map(|cluster| ranked[cluster].1.rerank_pages[ordinal].clone());
            (ordinal, local, candidates)
        })
        .collect();
    let use_rerank_cache = cache.cache_packed_pages && cache.compact_rerank_pages.budget > 0;
    let mut page_records: BTreeMap<String, Arc<VersionedDocument>> = BTreeMap::new();
    let mut cache_misses = Vec::new();
    for (ordinal, local, candidates) in requests {
        if use_rerank_cache && (local.is_some() || checkpoint.packed()) {
            let rerank_object = local
                .clone()
                .unwrap_or_else(|| checkpoint.page_identity(ordinal).object.clone());
            let rerank_key = CheckpointPageKey {
                checkpoint: key.clone(),
                object: rerank_object.clone(),
            };
            if let Some(cached) = cache.compact_rerank_pages.get(&rerank_key) {
                for candidate in candidates {
                    let record = cached
                        .get(&candidate.key)
                        .filter(|record| record.sequence == candidate.sequence)
                        .cloned()
                        .ok_or_else(|| {
                            Error::Corrupt(
                                "compact candidate disagrees with canonical record".into(),
                            )
                        })?;
                    if overlay.records.contains_key(&candidate.key)
                        || page_records.insert(candidate.key, record).is_some()
                    {
                        return Err(Error::Corrupt("duplicate compact candidate key".into()));
                    }
                }
                continue;
            }
            cache_misses.push((ordinal, local, Some(rerank_object), candidates));
        } else {
            cache_misses.push((ordinal, local, None, candidates));
        }
    }
    if !cache_misses.is_empty() {
        let mut pages = futures::stream::iter(cache_misses)
            .map(|(ordinal, local, cache_object, candidates)| async move {
                if let Some(rerank_object) = cache_object {
                    let rerank_key = CheckpointPageKey {
                        checkpoint: key.clone(),
                        object: rerank_object.clone(),
                    };
                    let cached = cache
                        .compact_rerank_loads
                        .get_or_init(rerank_key.clone(), || {}, async {
                            if let Some(cached) = cache.compact_rerank_pages.get(&rerank_key) {
                                return Ok(cached);
                            }
                            let _read = cache
                                .centroid_reads
                                .acquire()
                                .await
                                .expect("cache owns semaphore");
                            let page = if let Some(reference) = local {
                                let list = checkpoint.read_rerank_page(blobs, &reference).await?;
                                for pair in list.windows(2) {
                                    if pair[0].document.key >= pair[1].document.key {
                                        return Err(Error::Corrupt(
                                            "duplicate or unsorted key in compact rerank page"
                                                .into(),
                                        ));
                                    }
                                }
                                super::CachedRerankPage::from_sorted_vec(list)
                            } else {
                                super::CachedRerankPage::from_records(
                                    checkpoint.read_page(blobs, ordinal).await?,
                                )
                            };
                            cache.metrics.observe_compact_page_read("rerank");
                            let charge = rerank_records_charge(&page, rerank_object.bytes);
                            Ok(cache
                                .compact_rerank_pages
                                .remember(rerank_key, page, charge))
                        })
                        .await?;
                    candidates
                        .into_iter()
                        .map(|candidate| {
                            let record = cached
                                .get(&candidate.key)
                                .filter(|record| record.sequence == candidate.sequence)
                                .cloned()
                                .ok_or_else(|| {
                                    Error::Corrupt(
                                        "compact candidate disagrees with canonical record".into(),
                                    )
                                })?;
                            Ok((candidate.key, record))
                        })
                        .collect::<Result<Vec<_>>>()
                } else {
                    let selected_keys: BTreeSet<&str> =
                        candidates.iter().map(|c| c.key.as_str()).collect();
                    let _read = cache
                        .centroid_reads
                        .acquire()
                        .await
                        .expect("cache owns semaphore");
                    let mut page = if let Some(reference) = local {
                        checkpoint
                            .read_selected_rerank_page_with_workspace(
                                blobs,
                                &reference,
                                &selected_keys,
                                workspace,
                            )
                            .await?
                    } else {
                        checkpoint
                            .read_page_with_workspace(blobs, ordinal, workspace)
                            .await?
                    };
                    cache.metrics.observe_compact_page_read("rerank");
                    candidates
                        .into_iter()
                        .map(|candidate| {
                            let record = page
                                .select_record(&candidate.key, candidate.sequence)
                                .ok_or_else(|| {
                                    Error::Corrupt(
                                        "compact candidate disagrees with canonical record".into(),
                                    )
                                })?;
                            Ok((candidate.key, Arc::new(record)))
                        })
                        .collect::<Result<Vec<_>>>()
                }
            })
            .buffer_unordered(cache.centroid_read_window);
        let fetch = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
        while let Some(page) = pages.try_next().await? {
            for (key, record) in page {
                if overlay.records.contains_key(&key) || page_records.insert(key, record).is_some()
                {
                    return Err(Error::Corrupt("duplicate compact candidate key".into()));
                }
            }
        }
        drop(fetch);
    }
    let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
    let hits = crate::score_records(
        &key.schema,
        page_records
            .iter()
            .map(|(k, v)| (k, v.as_ref()))
            .chain(overlay.records.iter()),
        request.vector,
        request.top_k,
        request.filter,
    )?;
    let matched = hits
        .iter()
        .map(|hit| {
            let record = page_records
                .remove(&hit.key)
                .map(Arc::unwrap_or_clone)
                .or_else(|| overlay.records.get(&hit.key).cloned())
                .expect("scored compact candidate");
            (hit.key.clone(), record)
        })
        .collect();
    Ok((hits, Arc::new(matched)))
}

fn rerank_records_charge(records: &super::CachedRerankPage, encoded_bytes: u64) -> usize {
    let mut total = usize::try_from(encoded_bytes)
        .unwrap_or(usize::MAX)
        .max(1024);
    for record in &records.0 {
        let doc_bytes = record
            .document
            .key
            .len()
            .saturating_add(
                record
                    .document
                    .vector
                    .len()
                    .saturating_mul(size_of::<f32>()),
            )
            .saturating_add(
                record
                    .document
                    .metadata
                    .iter()
                    .map(|(k, v)| k.len().saturating_add(json_value_charge(v)))
                    .sum(),
            )
            .saturating_add(record.document.text.as_deref().map_or(0, str::len));
        total = total.saturating_add(doc_bytes.saturating_add(64));
    }
    total
}

fn search_centroids_overlay(
    centroids: &s3v_index::Centroids,
    schema: &IndexSchema,
    base: &Records,
    overlay: &Records,
    changed: &BTreeSet<String>,
    query: crate::CentroidQuery<'_>,
) -> Result<(Vec<crate::SearchHit>, Records)> {
    let crate::CentroidQuery {
        vector,
        top_k,
        probes,
        ..
    } = query;
    let vector_coordinates = s3v_index::coordinates(schema.metric, vector);
    let ranked = centroids.rank(&vector_coordinates);
    let mut candidates = Vec::new();
    let mut nonempty = 0;
    for (i, _) in ranked {
        let before = candidates.len();
        candidates.extend(
            centroids.keys()[i]
                .iter()
                .filter(|key| !changed.contains(key.as_str()))
                .map(|key| (key, &base[key])),
        );
        nonempty += usize::from(candidates.len() != before);
        if nonempty >= probes && candidates.len() + overlay.len() >= top_k {
            break;
        }
    }
    let hits = crate::score_records(
        schema,
        candidates.into_iter().chain(overlay),
        vector,
        top_k,
        None,
    )?;
    let records = hits
        .iter()
        .map(|hit| {
            let record = overlay.get(&hit.key).unwrap_or_else(|| &base[&hit.key]);
            (hit.key.clone(), record.clone())
        })
        .collect();
    Ok((hits, records))
}

pub(super) async fn merge_delta_and_wal_overlay(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    key: &CheckpointKey,
    directory: &dyn ProtectedCheckpointView,
    wal_overlay: Arc<replay_cache::ReplayOverlay>,
) -> Result<Arc<replay_cache::ReplayOverlay>> {
    let delta_overlay = cache.delta_overlay(blobs, directory, key).await?;
    if delta_overlay.changed.is_empty() && delta_overlay.records.is_empty() {
        return Ok(wal_overlay);
    }
    if wal_overlay.changed.is_empty() && wal_overlay.records.is_empty() {
        return Ok(delta_overlay);
    }
    let mut changed = delta_overlay.changed.clone();
    changed.extend(wal_overlay.changed.iter().cloned());

    let mut records = delta_overlay.records.clone();
    records.retain(|doc_key, _| !wal_overlay.changed.contains(doc_key));
    for (doc_key, doc) in &wal_overlay.records {
        records.insert(doc_key.clone(), doc.clone());
    }
    Ok(Arc::new(replay_cache::ReplayOverlay { changed, records }))
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
) -> Result<Option<(Vec<crate::SearchHit>, Arc<Records>)>> {
    search_centroid_snapshot_planned(
        blobs,
        id,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot_planned(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
    plan: Option<&FilteredQueryPlan<'_>>,
) -> Result<Option<(Vec<crate::SearchHit>, Arc<Records>)>> {
    search_centroid_snapshot_observed(
        blobs,
        id,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        plan,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot_observed(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
    plan: Option<&FilteredQueryPlan<'_>>,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<Option<(Vec<crate::SearchHit>, Arc<Records>)>> {
    let Some(manifest) = snapshot.manifest.clone() else {
        cache
            .metrics
            .observe_centroid_query_route("exact_no_checkpoint");
        return Ok(None);
    };
    crate::validate_snapshot_membership(&snapshot)?;
    let key = CheckpointKey {
        index: id.clone(),
        schema: snapshot.schema.clone(),
        manifest: manifest.clone(),
    };
    let directory_load = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
    let loaded;
    let directory = match plan.and_then(|plan| plan.centroid_view(&key)) {
        Some(view) => view.as_ref(),
        None => {
            loaded = cache.centroid_directory(blobs, &key).await?;
            loaded.as_ref().as_ref()
        }
    };
    drop(directory_load);
    let planned_rank = plan.and_then(|plan| plan.ranked_ordinals(&key, request));
    if let Some(l0_centers) = directory.hierarchical_l0_centers() {
        let request = crate::CentroidQuery {
            probes: request
                .probes
                .min(s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES),
            ..request
        };
        return super::hierarchical_search::search_hierarchical_snapshot_observed(
            blobs,
            &snapshot,
            cache,
            budget,
            cpu,
            workspace,
            compact_rerank,
            &key,
            directory,
            l0_centers,
            request,
            None,
            timing,
        )
        .boxed()
        .await
        .map(Some);
    }
    let request = crate::CentroidQuery {
        probes: route_plan::clamp_probes(directory, request.probes),
        ..request
    };
    if directory.compact_encoding().is_some() && request.filter.is_some() {
        cache
            .metrics
            .observe_centroid_query_route("exact_filter_coverage");
        return Ok(None);
    }
    let clusters = match (directory.clusters(), request.filter) {
        (Some(clusters), filter) => Some(match planned_rank {
            Some(ordinals) => ordinals.iter().map(|&ordinal| &clusters[ordinal]).collect(),
            None => clusters
                .iter()
                .filter(|cluster| filter.is_none_or(|filter| cluster.may_match(filter)))
                .collect::<Vec<_>>(),
        }),
        (None, None) if !directory.packed() && cache.centroid_pages.budget != 0 => None,
        (None, _) => {
            cache
                .metrics
                .observe_centroid_query_route("exact_no_directory");
            return Ok(None);
        }
    };
    let wal_overlay = cache
        .ann_overlay(blobs, &key, &snapshot, budget, timing.as_deref_mut())
        .await?;
    let overlay = merge_delta_and_wal_overlay(blobs, cache, &key, directory, wal_overlay).await?;
    if let Some(mut clusters) = clusters {
        let route = match request.filter {
            Some(_) => "ann_filtered_checkpoint",
            None => "ann_checkpoint",
        };
        cache.metrics.observe_centroid_query_route(route);
        if let Some(encoding) = directory.compact_encoding() {
            return search_compact_pages_timed(
                blobs,
                cache,
                cpu,
                workspace,
                &key,
                directory,
                encoding,
                &clusters,
                &[],
                &[],
                request,
                compact_rerank,
                overlay,
                timing,
            )
            .await
            .map(Some);
        }
        if planned_rank.is_none() {
            route_plan::rank_postings(
                key.schema.metric,
                request.vector,
                &mut clusters,
                |cluster| &cluster.center,
            );
        }
        return search_centroid_pages_overlay(
            blobs, cache, &key, directory, cpu, &clusters, request, overlay, timing,
        )
        .await
        .map(Some);
    }
    let load = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
    let base = cache.load(blobs, key.clone()).await?;
    drop(load);
    if base.len() < s3v_index::MIN_RECORDS {
        cache
            .metrics
            .observe_centroid_query_route("exact_small_checkpoint");
        return Ok(None);
    }
    cache.metrics.observe_centroid_query_route("ann_in_memory");

    let permit = read_cpu_permit(cpu, timing.as_deref_mut(), "centroid_scoring")?;
    let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
    let vector = request.vector.to_vec();
    let (top_k, probes) = (request.top_k, request.probes);
    let existing = cache.centroids.get(&key);
    let build_base = Arc::clone(&base);
    let schema = snapshot.schema.clone();
    let (built, hits, candidates) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let built = existing
            .is_none()
            .then(|| s3v_index::Centroids::build(&schema, &build_base))
            .transpose()?;
        let index = existing
            .as_deref()
            .or(built.as_ref())
            .expect("derived centroid index");
        let (hits, candidates) = search_centroids_overlay(
            index,
            &schema,
            &base,
            &overlay.records,
            &overlay.changed,
            crate::CentroidQuery {
                vector: &vector,
                top_k,
                probes,
                filter: None,
            },
        )?;
        Ok::<_, Error>((built, hits, candidates))
    })
    .await
    .map_err(|_| Error::Dependency("centroid worker failed".into()))??;
    if let Some(built) = built {
        let charge = built.estimated_bytes();
        cache.centroids.remember(key, built, charge);
    }
    Ok(Some((hits, Arc::new(candidates))))
}

#[cfg(test)]
mod global_rerank_tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn global_rerank_prunes_weak_shards_to_zero_candidates() {
        let coord = Arc::new(GlobalRerankCoordinator::new(3, 3));
        let (r0, r1, r2) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::RaBitQ,
                        vec![(0.1, 1, 0), (0.3, 2, 1), (0.9, 3, 2)],
                    )
                    .await
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::RaBitQ,
                        vec![(0.2, 4, 0), (1.5, 5, 1)],
                    )
                    .await
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::RaBitQ,
                        vec![(2.0, 6, 0), (3.0, 7, 1)],
                    )
                    .await
            }),
        );
        assert_eq!(r0, Some(BTreeSet::from([0, 1])));
        assert_eq!(r1, Some(BTreeSet::from([0])));
        assert_eq!(r2, Some(BTreeSet::new()));
    }

    #[tokio::test]
    async fn global_rerank_early_exit_sibling_releases_waiters() {
        let coord = Arc::new(GlobalRerankCoordinator::new(2, 2));
        let waiter = with_global_rerank_shard(coord.clone(), 0, async {
            coord
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, vec![(0.4, 10, 0)])
                .await
        });
        let early_exit = with_global_rerank_shard(coord.clone(), 1, async {
            // Simulates a non-compact or empty shard returning before compact search.
            42usize
        });
        let (kept, exited) = tokio::time::timeout(Duration::from_secs(2), async {
            tokio::join!(waiter, early_exit)
        })
        .await
        .expect("early-exit sibling must unblock waiting shard immediately");
        assert_eq!(exited, 42);
        assert_eq!(kept, Some(BTreeSet::from([0])));
    }

    #[tokio::test]
    async fn global_rerank_mixed_encoding_skips_pruning_safely() {
        let coord = Arc::new(GlobalRerankCoordinator::new(2, 1));
        let (r0, r1) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, vec![(0.1, 1, 0)])
                    .await
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(1, s3v_index::Encoding::Int8, vec![(5.0, 2, 0)])
                    .await
            }),
        );
        assert_eq!(r0, None);
        assert_eq!(r1, None);
    }
}
