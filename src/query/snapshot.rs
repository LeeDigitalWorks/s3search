//! Protected checkpoint/WAL execution behind the original Root query API.
//!
//! Authentication, pin ownership, admission and global deadlines remain at
//! Engine. The query crate owns cache/materialization/search over a read-only
//! object port and trusted views from `checkpoint::protected_view`; this façade
//! retains Root errors and text types.
use crate::{
    Error, Result,
    model::{IndexId, Snapshot, VersionedDocument},
    storage::{BlobStore, query::RootQueryStore},
    text::{TextArchive, TextFile},
};
use s3v_query::snapshot::{self, TextArchiveData};
#[cfg(test)]
use s3v_query::snapshot::{ProtectedCheckpointView, ProtectedView};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use tokio::sync::Semaphore;

pub(crate) use s3v_query::snapshot::{
    CentroidPrewarmOutcome, CheckpointKey, MaterializationTiming, SnapshotPrewarmer,
};
pub use s3v_query::snapshot::{
    DEFAULT_CENTROID_PAGE_SCRATCH_BYTES, DEFAULT_COMPACT_WORKSPACE_BYTES,
    DEFAULT_DECODED_CENTROID_PAGE_BYTES, DEFAULT_WAL_BATCH_BUDGET_BYTES,
    DecodedCentroidPageReservation, MAX_ANN_QUERY_WORKSPACE_BYTES, MAX_CENTROID_PAGE_SCRATCH_BYTES,
    MAX_COMPACT_WORKSPACE_BYTES, MAX_DECODED_CENTROID_PAGE_BYTES, MAX_DECODED_VALUE_BYTES,
    MAX_WAL_BATCH_BUDGET_BYTES, SharedAnnQueryWorkspaceBudget, SharedCentroidPageScratchBudget,
    SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget, SharedDecodedValueBudget,
    SharedWalBatchBudget, SnapshotCacheStats, SnapshotRecords,
};

pub fn compact_workspace_budget(
    capacity_bytes: u64,
    metrics: Arc<crate::metrics::Metrics>,
) -> Result<SharedCompactWorkspaceBudget> {
    let capacity_bytes = usize::try_from(capacity_bytes)
        .map_err(|_| Error::Invalid("compact ANN workspace budget exceeds this platform".into()))?;
    SharedCompactWorkspaceBudget::with_capacity(
        capacity_bytes,
        Arc::new(super::metrics::QueryMetrics(metrics)),
    )
    .map_err(Error::from)
}

pub fn decoded_centroid_page_budget(
    capacity_bytes: u64,
    metrics: Arc<crate::metrics::Metrics>,
) -> Result<SharedDecodedCentroidPageBudget> {
    let capacity_bytes = usize::try_from(capacity_bytes)
        .map_err(|_| Error::Invalid("decoded centroid page budget exceeds this platform".into()))?;
    SharedDecodedCentroidPageBudget::with_capacity(
        capacity_bytes,
        Arc::new(super::metrics::QueryMetrics(metrics)),
    )
    .map_err(Error::from)
}

pub fn decoded_wal_batch_budget(
    capacity_bytes: u64,
    metrics: Arc<crate::metrics::Metrics>,
) -> Result<SharedWalBatchBudget> {
    let capacity_bytes = usize::try_from(capacity_bytes)
        .map_err(|_| Error::Invalid("decoded WAL batch budget exceeds this platform".into()))?;
    SharedWalBatchBudget::with_capacity(
        capacity_bytes,
        Arc::new(super::metrics::QueryMetrics(metrics)),
    )
    .map_err(Error::from)
}

pub(crate) fn shared_decoded_value_budget(
    capacity_bytes: usize,
    metrics: Arc<crate::metrics::Metrics>,
) -> Result<(Arc<SharedDecodedValueBudget>, SharedWalBatchBudget)> {
    let owner =
        Arc::new(SharedDecodedValueBudget::with_capacity(capacity_bytes).map_err(Error::from)?);
    let wal = SharedWalBatchBudget::with_shared_budget(
        owner.clone(),
        Arc::new(super::metrics::QueryMetrics(metrics)),
    );
    Ok((owner, wal))
}

pub(crate) fn shared_decoded_centroid_page_budget(
    owner: Arc<SharedDecodedValueBudget>,
    metrics: Arc<crate::metrics::Metrics>,
) -> SharedDecodedCentroidPageBudget {
    SharedDecodedCentroidPageBudget::with_shared_budget(
        owner,
        Arc::new(super::metrics::QueryMetrics(metrics)),
    )
}

pub(crate) fn shared_ann_query_workspace_budget(
    capacity_bytes: usize,
    metrics: Arc<crate::metrics::Metrics>,
) -> Result<(
    Arc<SharedAnnQueryWorkspaceBudget>,
    SharedCompactWorkspaceBudget,
)> {
    let owner = Arc::new(
        SharedAnnQueryWorkspaceBudget::with_capacity(capacity_bytes).map_err(Error::from)?,
    );
    let compact = SharedCompactWorkspaceBudget::with_shared_budget(
        owner.clone(),
        Arc::new(super::metrics::QueryMetrics(metrics)),
    );
    Ok((owner, compact))
}

pub(crate) fn shared_ann_query_workspace_scratch_budget(
    owner: Arc<SharedAnnQueryWorkspaceBudget>,
    metrics: Arc<crate::metrics::Metrics>,
) -> SharedCentroidPageScratchBudget {
    SharedCentroidPageScratchBudget::with_shared_budget(
        owner,
        Arc::new(super::metrics::QueryMetrics(metrics)),
    )
}

type Records = BTreeMap<String, VersionedDocument>;

// One engine and storage configuration must own this cache. Snapshot selection
// and retention remain with the Engine; neither factory nor views grant them.
pub(crate) struct SnapshotCache {
    inner: snapshot::SnapshotCache,
}

impl SnapshotCache {
    #[cfg(test)]
    pub(crate) fn new(budget: usize, metrics: Arc<crate::metrics::Metrics>) -> Self {
        Self::new_with_replay_cache(budget, metrics, false)
    }

    pub(crate) fn new_with_replay_cache(
        budget: usize,
        metrics: Arc<crate::metrics::Metrics>,
        reuse_replay: bool,
    ) -> Self {
        Self {
            inner: snapshot::SnapshotCache::new_with_replay_cache(
                budget,
                Arc::new(crate::checkpoint::protected_view::RootCheckpointFactory),
                Arc::new(super::metrics::QueryMetrics(metrics)),
                reuse_replay,
            ),
        }
    }

    pub(crate) fn set_posting_cpu_wait_budget(&mut self, wait: std::time::Duration) {
        self.inner.set_posting_cpu_wait_budget(wait);
    }

    pub(crate) fn set_centroid_scoring_cpu_wait(&mut self, wait: std::time::Duration) {
        self.inner.set_centroid_scoring_cpu_wait(wait);
    }

    pub(crate) fn set_per_tenant_budget(&mut self, bytes: usize) {
        self.inner.set_per_tenant_budget(bytes);
    }

    pub(crate) fn evict_tenant(&self, tenant: &str) -> usize {
        self.inner.evict_tenant(tenant)
    }

    pub(crate) fn evict_indexes(&self, ids: &std::collections::HashSet<&IndexId>) -> usize {
        self.inner.evict_indexes(ids)
    }

    #[cfg(test)]
    pub(crate) fn bound_shared_wal_fetches(&mut self, slots: std::num::NonZeroUsize) -> Result<()> {
        self.inner
            .bound_shared_wal_fetches(slots)
            .map_err(Error::from)
    }

    pub(crate) fn enable_append_replay(&mut self) {
        self.inner.enable_append_replay();
    }

    pub(crate) fn enable_wal_key_summaries(&mut self) {
        self.inner.enable_wal_key_summaries();
    }

    #[cfg(test)]
    pub(crate) fn verified_wal_decode_directory_usage(&self) -> (usize, usize, usize) {
        self.inner.verified_wal_decode_directory_usage()
    }

    #[cfg(test)]
    pub(crate) fn wal_key_summary_usage(&self) -> (usize, usize) {
        self.inner.wal_key_summary_usage()
    }

    pub(crate) fn enable_newest_first_keys(&mut self) {
        self.inner.enable_newest_first_keys();
    }

    pub(crate) fn new_uncached_with_verified_wal_reuse(
        bytes: usize,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> Self {
        Self {
            inner: snapshot::SnapshotCache::new_uncached_with_verified_wal_reuse(
                bytes,
                Arc::new(crate::checkpoint::protected_view::RootCheckpointFactory),
                Arc::new(super::metrics::QueryMetrics(metrics)),
            ),
        }
    }

    pub(crate) fn set_ann_wal_loader_width(&mut self, width: usize) -> Result<()> {
        Ok(self.inner.set_ann_wal_loader_width(width)?)
    }

    pub(crate) fn enable_protected_ann_wal_group_slots(
        &mut self,
        budget: SharedWalBatchBudget,
        slots: u64,
    ) -> Result<()> {
        self.inner
            .enable_protected_ann_wal_group_slots(budget, slots)?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn protected_same_cut_replay_usage(&self) -> (usize, usize, usize, usize) {
        self.inner.protected_same_cut_replay_usage()
    }

    #[cfg(test)]
    pub(crate) fn enable_protected_same_cut_replay(
        &mut self,
        budget: snapshot::SharedWalBatchBudget,
    ) -> Result<()> {
        self.inner.enable_protected_same_cut_replay(budget)?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn enable_verified_wal_decode_flights(
        &mut self,
        budget: SharedWalBatchBudget,
    ) -> crate::Result<()> {
        self.inner.enable_verified_wal_decode_flights(budget)?;
        Ok(())
    }

    pub(crate) fn enable_verified_wal_decode_reuse(&mut self) {
        self.inner.enable_verified_wal_decode_reuse();
    }

    pub(crate) fn enable_wal_read_sharing(&mut self) {
        self.inner.enable_wal_read_sharing();
    }

    pub(crate) fn with_centroid_read_window(mut self, window: usize) -> Self {
        self.inner = self.inner.with_centroid_read_window(window);
        self
    }

    pub(crate) fn with_protected_ann_reads(mut self, permits: usize) -> Self {
        self.inner = self.inner.with_protected_ann_reads(permits);
        self
    }

    #[cfg(test)]
    pub(crate) fn protected_ann_read_permits(&self) -> (usize, usize) {
        self.inner.protected_ann_read_permits()
    }

    pub(crate) fn with_candidate_decode_limit(mut self, limit: usize) -> Self {
        self.inner = self.inner.with_candidate_decode_limit(limit);
        self
    }

    #[cfg(test)]
    pub(crate) fn candidate_decode_limit(&self) -> usize {
        self.inner.candidate_decode_limit()
    }

    pub(crate) fn set_centroid_page_scratch_budget(
        &mut self,
        bytes: usize,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> Result<()> {
        if self.inner.centroid_page_scratch_budget().reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "centroid page scratch budget replacement has live reservations".into(),
            ));
        }
        let budget = SharedCentroidPageScratchBudget::with_capacity(
            bytes,
            Arc::new(super::metrics::QueryMetrics(metrics)),
        )
        .map_err(Error::from)?;
        self.set_centroid_page_scratch_owner(budget)
    }

    pub(crate) fn set_centroid_page_scratch_owner(
        &mut self,
        budget: SharedCentroidPageScratchBudget,
    ) -> Result<()> {
        self.inner
            .set_centroid_page_scratch_budget(budget)
            .map_err(Error::from)
    }

    pub(crate) fn centroid_page_scratch_budget(&self) -> &SharedCentroidPageScratchBudget {
        self.inner.centroid_page_scratch_budget()
    }

    pub(crate) fn set_decoded_centroid_page_budget(
        &mut self,
        bytes: usize,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> Result<()> {
        if self.inner.decoded_centroid_page_budget().reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "decoded centroid page budget replacement has live values".into(),
            ));
        }
        if self
            .inner
            .decoded_centroid_page_budget()
            .has_shared_budget()
        {
            return Err(Error::Invalid(
                "shared decoded budgets must replace WAL and centroid-page owners together".into(),
            ));
        }
        let budget = SharedDecodedCentroidPageBudget::with_capacity(
            bytes,
            Arc::new(super::metrics::QueryMetrics(metrics)),
        )
        .map_err(Error::from)?;
        self.inner
            .set_decoded_centroid_page_budget(budget)
            .map_err(Error::from)
    }

    /// Used only by Engine's coordinated all-values-idle composition. The
    /// live-value check precedes construction, preserving the existing gauges
    /// and observer attribution if replacement is rejected.
    pub(crate) fn set_shared_decoded_value_budget(
        &mut self,
        owner: Arc<SharedDecodedValueBudget>,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> Result<()> {
        if self.inner.decoded_centroid_page_budget().reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "decoded centroid page budget replacement has live values".into(),
            ));
        }
        let budget = shared_decoded_centroid_page_budget(owner, metrics);
        self.inner
            .set_shared_decoded_value_budget(budget)
            .map_err(Error::from)
    }

    pub(crate) fn decoded_centroid_page_budget(&self) -> &SharedDecodedCentroidPageBudget {
        self.inner.decoded_centroid_page_budget()
    }

    /// Used only by Engine's coordinated both-classes-idle composition. The
    /// live-target check precedes construction, as for shared decoded values.
    pub(crate) fn set_shared_ann_query_workspace_budget(
        &mut self,
        owner: Arc<SharedAnnQueryWorkspaceBudget>,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> Result<()> {
        if self.inner.centroid_page_scratch_budget().reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "centroid page scratch budget replacement has live reservations".into(),
            ));
        }
        let budget = shared_ann_query_workspace_scratch_budget(owner, metrics);
        self.inner
            .set_shared_ann_query_workspace_budget(budget)
            .map_err(Error::from)
    }

    pub(crate) fn share_checkpoint_loads(&mut self, cache_pages: bool) {
        self.inner.share_checkpoint_loads(cache_pages);
    }

    pub(crate) fn prewarmer(&self) -> Option<SnapshotPrewarmer> {
        self.inner.prewarmer()
    }

    pub(crate) fn stats_reporter(&self) -> Arc<dyn Fn() -> SnapshotCacheStats + Send + Sync> {
        self.inner.stats_reporter()
    }

    pub(crate) fn resident_inventory(&self) -> Vec<snapshot::ResidentCacheEntry> {
        self.inner.resident_inventory()
    }

    pub(crate) fn cached_shard_filter_definitely_empty_compiled(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
        compiled: &s3v_format::checkpoint::CompiledPageFilter,
        filter: &crate::query::Filter,
    ) -> bool {
        self.inner
            .cached_shard_filter_definitely_empty_compiled(index, snapshot, compiled, filter)
    }

    pub(crate) fn cached_shard_filter_definitely_empty(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
        filter: &crate::query::Filter,
    ) -> bool {
        self.inner
            .cached_shard_filter_definitely_empty(index, snapshot, filter)
    }

    #[cfg(test)]
    async fn load(&self, store: &dyn BlobStore, key: CheckpointKey) -> Result<Arc<Records>> {
        self.inner
            .load(&RootQueryStore::new(store), key)
            .await
            .map_err(Error::from)
    }

    #[cfg(test)]
    async fn packed_manifest(
        &self,
        store: &dyn BlobStore,
        key: CheckpointKey,
    ) -> Result<Arc<Option<ProtectedView>>> {
        self.inner
            .packed_manifest(&RootQueryStore::new(store), key)
            .await
            .map_err(Error::from)
    }

    #[cfg(test)]
    async fn packed_page(
        &self,
        store: &dyn BlobStore,
        key: &CheckpointKey,
        checkpoint: &dyn ProtectedCheckpointView,
        ordinal: usize,
    ) -> Result<Arc<Records>> {
        self.inner
            .packed_page(&RootQueryStore::new(store), key, checkpoint, ordinal)
            .await
            .map_err(Error::from)
    }

    #[cfg(test)]
    async fn centroid_directory(
        &self,
        store: &dyn BlobStore,
        key: &CheckpointKey,
    ) -> Result<Arc<ProtectedView>> {
        self.inner
            .centroid_directory(&RootQueryStore::new(store), key)
            .await
            .map_err(Error::from)
    }
}

fn text_archive(archive: TextArchiveData) -> TextArchive {
    TextArchive {
        format_version: archive.format_version,
        files: archive
            .files
            .into_iter()
            .map(|file| TextFile {
                name: file.name,
                bytes: file.bytes,
            })
            .collect(),
    }
}

/// Materialize original records and, only without a WAL tail, the original
/// text archive. Tantivy and its archive representation stay at Root.
pub async fn materialize_original_snapshot(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    budget: &SharedWalBatchBudget,
) -> Result<(SnapshotRecords, Option<TextArchive>)> {
    let (records, archive) = snapshot::materialize_original_snapshot(
        &RootQueryStore::new(blobs),
        &crate::checkpoint::protected_view::RootCheckpointFactory,
        id,
        snapshot,
        cpu,
        budget,
    )
    .await
    .map_err(Error::from)?;
    Ok((records, archive.map(text_archive)))
}

pub(crate) async fn materialize_checkpoint_input(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    changed: &mut BTreeSet<String>,
    budget: &SharedWalBatchBudget,
) -> Result<SnapshotRecords> {
    snapshot::materialize_checkpoint_input(
        &RootQueryStore::new(blobs),
        &crate::checkpoint::protected_view::RootCheckpointFactory,
        id,
        snapshot,
        cpu,
        changed,
        budget,
    )
    .await
    .map_err(Error::from)
}

#[cfg(test)]
pub(crate) async fn materialize_vector_snapshot(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    timing: Option<&mut MaterializationTiming>,
) -> Result<(u64, Arc<Records>)> {
    materialize_vector_snapshot_observed(blobs, id, snapshot, cpu, cache, budget, timing, None)
        .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn materialize_vector_snapshot_observed(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    timing: Option<&mut MaterializationTiming>,
    work: Option<&snapshot::QueryRouteWork>,
) -> Result<(u64, Arc<Records>)> {
    snapshot::materialize_vector_snapshot(
        &RootQueryStore::new(blobs).with_route_work(work),
        &crate::checkpoint::protected_view::RootCheckpointFactory,
        id,
        snapshot,
        cpu,
        cache.map(|cache| &cache.inner),
        budget,
        timing,
    )
    .await
    .map_err(Error::from)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn materialize_vector_keys(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    keys: &[String],
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    timing: Option<&mut MaterializationTiming>,
) -> Result<SnapshotRecords> {
    snapshot::materialize_vector_keys(
        &RootQueryStore::new(blobs),
        &crate::checkpoint::protected_view::RootCheckpointFactory,
        id,
        snapshot,
        cpu,
        keys,
        cache.map(|cache| &cache.inner),
        budget,
        timing,
    )
    .await
    .map_err(Error::from)
}

pub(crate) async fn checkpoint_tail(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    budget: &SharedWalBatchBudget,
) -> Result<(BTreeSet<String>, Records)> {
    snapshot::checkpoint_tail(&RootQueryStore::new(blobs), id, snapshot, budget)
        .await
        .map_err(Error::from)
}

pub(crate) async fn materialize_vector_page(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    after: &str,
    limit: usize,
) -> Result<Vec<VersionedDocument>> {
    snapshot::materialize_vector_page(
        &RootQueryStore::new(blobs),
        &crate::checkpoint::protected_view::RootCheckpointFactory,
        id,
        snapshot,
        cache.map(|cache| &cache.inner),
        budget,
        after,
        limit,
    )
    .await
    .map_err(Error::from)
}

pub(crate) async fn plan_filtered_query<'query>(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    request: crate::query::CentroidQuery<'query>,
    work: Option<&snapshot::QueryRouteWork>,
) -> Result<snapshot::FilteredQueryPlan<'query>> {
    snapshot::plan_filtered_query(
        &RootQueryStore::new(blobs).with_route_work(work),
        id,
        snapshot,
        &cache.inner,
        request,
    )
    .await
    .map_err(Error::from)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn search_packed_snapshot_planned(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    request: crate::query::VectorQuery<'_>,
    timing: Option<&mut MaterializationTiming>,
    plan: Option<&snapshot::FilteredQueryPlan<'_>>,
    work: Option<&snapshot::QueryRouteWork>,
) -> Result<Option<(Vec<crate::query::SearchHit>, Arc<Records>)>> {
    snapshot::search_packed_snapshot_planned(
        &RootQueryStore::new(blobs).with_route_work(work),
        &crate::checkpoint::protected_view::RootCheckpointFactory,
        id,
        snapshot,
        cache.map(|cache| &cache.inner),
        budget,
        cpu,
        request,
        timing,
        plan,
    )
    .await
    .map_err(Error::from)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn search_centroid_snapshot(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::query::CentroidQuery<'_>,
) -> Result<Option<(Vec<crate::query::SearchHit>, Arc<Records>)>> {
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
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn search_centroid_snapshot_planned(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::query::CentroidQuery<'_>,
    plan: Option<&snapshot::FilteredQueryPlan<'_>>,
    work: Option<&snapshot::QueryRouteWork>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Option<(Vec<crate::query::SearchHit>, Arc<Records>)>> {
    snapshot::search_centroid_snapshot_observed(
        &RootQueryStore::new(blobs).with_route_work(work),
        id,
        snapshot,
        &cache.inner,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        plan,
        timing,
    )
    .await
    .map_err(Error::from)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
async fn search_compact_pages(
    blobs: &dyn BlobStore,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: crate::checkpoint::CompactEncoding,
    clusters: &[&crate::checkpoint::CentroidCluster],
    request: crate::query::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: Records,
    changed: &BTreeSet<&str>,
) -> Result<(Vec<crate::query::SearchHit>, Arc<Records>)> {
    snapshot::search_compact_pages(
        &RootQueryStore::new(blobs),
        &cache.inner,
        cpu,
        workspace,
        key,
        checkpoint,
        encoding,
        clusters,
        request,
        rerank,
        overlay,
        changed,
    )
    .await
    .map_err(Error::from)
}

// Keep the original storage-backed event sequence tests at this trust boundary.
// Mechanically pure cache/flight limits are tested beside the query implementation.

#[cfg(test)]
mod cache_tests;
