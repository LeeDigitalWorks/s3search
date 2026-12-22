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
pub(crate) use s3v_query::snapshot::{
    DeferredCentroidSearch, ProtectedCheckpointView, ProtectedView, RerankedHit, SearchOutput,
    StageBPageStats, current_shard_key_ownership, skip_matched_records,
    with_shard_key_ownership_sync,
};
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
    SharedWalBatchBudget, SnapshotCacheStats, SnapshotRecords, WalBatchReservation,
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

fn is_root_capacity_error(err: &(dyn std::error::Error + Send + Sync + 'static)) -> bool {
    matches!(err.downcast_ref::<Error>(), Some(Error::Capacity(_)))
        || matches!(
            err.downcast_ref::<s3v_objstore::Error>(),
            Some(s3v_objstore::Error::Capacity(_))
        )
        || matches!(
            err.downcast_ref::<s3v_commit::CommitError>(),
            Some(s3v_commit::CommitError::Capacity(_))
        )
}

fn is_status_boundary(ch: char) -> bool {
    !ch.is_ascii_alphanumeric() && ch != '-' && ch != '_' && ch != '/'
}

fn has_anchored_throttle_status(text: &str) -> bool {
    const CODES: [&str; 2] = ["429", "503"];
    const PREFIXES: [&str; 9] = [
        "status ",
        "status:",
        "status=",
        "status code ",
        "status code:",
        "http ",
        "http/1.1 ",
        "http/2 ",
        "transient ",
    ];
    const SUFFIXES: [&str; 6] = [
        " slowdown",
        " slow down",
        " service unavailable",
        " too many requests",
        " throttled",
        " throttling",
    ];
    for code in CODES {
        let mut offset = 0;
        while let Some(rel) = text[offset..].find(code) {
            let start = offset + rel;
            let end = start + code.len();
            offset = end;

            let right_ok = text[end..].chars().next().is_none_or(is_status_boundary);
            if !right_ok {
                continue;
            }
            let before = &text[..start];
            let trimmed_before = before.trim_end();
            let had_trailing_ws = before.len() > trimmed_before.len();
            let prefix_match = PREFIXES.iter().any(|prefix| {
                if prefix.ends_with(' ') && !had_trailing_ws {
                    return false;
                }
                let p = prefix.trim_end();
                trimmed_before.strip_suffix(p).is_some_and(|rest| {
                    rest.is_empty() || rest.chars().next_back().is_some_and(is_status_boundary)
                })
            });
            let left_ok = before.chars().next_back().is_none_or(is_status_boundary);
            let suffix_match = left_ok
                && SUFFIXES.iter().any(|s| {
                    text[end..].strip_prefix(s).is_some_and(|rest| {
                        rest.chars().next().is_none_or(is_throttle_token_boundary)
                    })
                });
            if prefix_match || suffix_match {
                return true;
            }
        }
    }
    false
}

fn is_throttle_token_boundary(ch: char) -> bool {
    !ch.is_ascii_alphanumeric() && ch != '-' && ch != '_' && ch != '/'
}

fn has_delimited_throttle_token(text: &str, token: &str) -> bool {
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(token) {
        let start = offset + rel;
        let end = start + token.len();
        offset = end;
        let left_ok = text[..start]
            .chars()
            .next_back()
            .is_none_or(is_throttle_token_boundary);
        let right_ok = text[end..]
            .chars()
            .next()
            .is_none_or(is_throttle_token_boundary);
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

fn is_throttle_error_message(raw: &str) -> bool {
    const TOKENS: [&str; 9] = [
        "slowdown",
        "slow down",
        "too many requests",
        "throttled",
        "throttling",
        "requestthrottled",
        "throttlingexception",
        "slowdownexception",
        "serviceunavailable",
    ];
    let text = raw.to_ascii_lowercase();
    TOKENS
        .iter()
        .any(|token| has_delimited_throttle_token(&text, token))
        || has_anchored_throttle_status(&text)
}

fn is_throttle_source_chain(root: &(dyn std::error::Error + 'static)) -> bool {
    // Prefer authoritative structured HTTP status codes before falling back to text matching.
    for err in std::iter::successors(Some(root), |e| e.source()) {
        if let Some(req_err) = err.downcast_ref::<reqwest::Error>()
            && let Some(status) = req_err.status()
        {
            return matches!(status.as_u16(), 429 | 503);
        }
    }
    std::iter::successors(Some(root), |e| e.source())
        .any(|err| is_throttle_error_message(&err.to_string()))
}

fn is_throttle_object_store_error(category: &str, err: &object_store::Error) -> bool {
    if category == "throttled" {
        return true;
    }
    match err {
        object_store::Error::NotFound { .. }
        | object_store::Error::AlreadyExists { .. }
        | object_store::Error::Precondition { .. }
        | object_store::Error::NotModified { .. }
        | object_store::Error::NotImplemented { .. }
        | object_store::Error::NotSupported { .. }
        | object_store::Error::PermissionDenied { .. }
        | object_store::Error::Unauthenticated { .. }
        | object_store::Error::InvalidPath { .. } => false,
        object_store::Error::Generic { source, .. } => is_throttle_source_chain(source.as_ref()),
        _ => is_throttle_source_chain(err),
    }
}

fn classify_root_backend_failure(
    err: &(dyn std::error::Error + Send + Sync + 'static),
) -> snapshot::HydrationFailureReason {
    use snapshot::HydrationFailureReason;
    if is_root_capacity_error(err) {
        return HydrationFailureReason::Capacity;
    }
    if matches!(err.downcast_ref::<Error>(), Some(Error::Corrupt(_)))
        || matches!(
            err.downcast_ref::<s3v_objstore::Error>(),
            Some(s3v_objstore::Error::Corrupt(_))
        )
        || matches!(
            err.downcast_ref::<s3v_commit::CommitError>(),
            Some(s3v_commit::CommitError::Corrupt(_))
        )
        || matches!(
            err.downcast_ref::<s3v_format::layout::LayoutError>(),
            Some(s3v_format::layout::LayoutError::Corrupt(_))
        )
    {
        return HydrationFailureReason::Corrupt;
    }
    if let Some(root_err) = err.downcast_ref::<Error>() {
        return match root_err {
            Error::ObjectStorage { category, source } => {
                if is_throttle_object_store_error(category, source) {
                    HydrationFailureReason::S3Throttle
                } else {
                    HydrationFailureReason::BackendError
                }
            }
            Error::Dependency(_) | Error::LeaseExpired => HydrationFailureReason::Dependency,
            _ => HydrationFailureReason::BackendError,
        };
    }
    if let Some(obj_err) = err.downcast_ref::<s3v_objstore::Error>() {
        return match obj_err {
            s3v_objstore::Error::ObjectStorage { category, source } => {
                if is_throttle_object_store_error(category, source) {
                    HydrationFailureReason::S3Throttle
                } else {
                    HydrationFailureReason::BackendError
                }
            }
            s3v_objstore::Error::Dependency(_) => HydrationFailureReason::Dependency,
            _ => HydrationFailureReason::BackendError,
        };
    }
    HydrationFailureReason::BackendError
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
        let mut inner = snapshot::SnapshotCache::new_with_replay_cache(
            budget,
            Arc::new(
                crate::checkpoint::protected_view::RootCheckpointFactory::with_metrics(Arc::clone(
                    &metrics,
                )),
            ),
            Arc::new(super::metrics::QueryMetrics(metrics)),
            reuse_replay,
        );
        inner.set_backend_capacity_classifier(is_root_capacity_error);
        inner.set_backend_failure_classifier(classify_root_backend_failure);
        Self { inner }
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
        let mut inner = snapshot::SnapshotCache::new_uncached_with_verified_wal_reuse(
            bytes,
            Arc::new(
                crate::checkpoint::protected_view::RootCheckpointFactory::with_metrics(Arc::clone(
                    &metrics,
                )),
            ),
            Arc::new(super::metrics::QueryMetrics(metrics)),
        );
        inner.set_backend_capacity_classifier(is_root_capacity_error);
        inner.set_backend_failure_classifier(classify_root_backend_failure);
        Self { inner }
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

    pub(crate) fn enable_verified_wal_decode_flights_with_participants(
        &mut self,
        budget: SharedWalBatchBudget,
        participants: usize,
    ) -> crate::Result<()> {
        self.inner
            .enable_verified_wal_decode_flights_with_participants(budget, participants)?;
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

    #[inline]
    pub(crate) fn non_evictable_pool_usage(&self) -> (usize, usize) {
        self.inner.non_evictable_pool_usage()
    }

    #[inline]
    pub(crate) fn cold_hydration_pressure(&self) -> s3v_query::snapshot::ColdHydrationPressure {
        self.inner.cold_hydration_pressure()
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

    pub(crate) fn peek_resident_shard_filter_summary(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
    ) -> Option<(
        Option<s3v_format::checkpoint::PageFilter>,
        Option<s3v_index::centroid_blocks::ClusterFilterHints>,
        bool,
    )> {
        self.inner
            .peek_resident_shard_filter_summary(index, snapshot)
    }

    pub(crate) fn shard_hint_upgrade_token(
        &self,
        tenant: &str,
        shards: &[IndexId],
    ) -> s3v_query::snapshot::ShardHintUpgradeToken {
        self.inner.shard_hint_upgrade_token(tenant, shards)
    }

    pub(crate) fn shard_hint_upgraded_since(
        &self,
        tenant: &str,
        shards: &[IndexId],
        last: s3v_query::snapshot::ShardHintUpgradeToken,
    ) -> bool {
        self.inner.shard_hint_upgraded_since(tenant, shards, last)
    }

    #[cfg(test)]
    pub(crate) fn evict_centroid_directories_for_test(&self, id: &IndexId) -> usize {
        self.inner.evict_centroid_directories_for_test(id)
    }

    #[cfg(test)]
    pub(crate) fn override_shard_filter_summary_for_test(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
        page_filter: Option<s3v_format::checkpoint::PageFilter>,
        merged_hints: Option<s3v_index::centroid_blocks::ClusterFilterHints>,
        bump_upgrade_revision: bool,
    ) {
        self.inner.override_shard_filter_summary_for_test(
            index,
            snapshot,
            page_filter,
            merged_hints,
            bump_upgrade_revision,
        );
    }

    #[cfg(test)]
    async fn load(&self, store: &dyn BlobStore, key: CheckpointKey) -> Result<Arc<Records>> {
        self.inner
            .load(&RootQueryStore::new(store), key)
            .await
            .map(|records| Arc::clone(records.as_arc()))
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
            .map(|manifest| Arc::clone(manifest.as_arc()))
            .map_err(Error::from)
    }

    #[cfg(test)]
    async fn packed_page(
        &self,
        store: &dyn BlobStore,
        key: &CheckpointKey,
        checkpoint: &dyn ProtectedCheckpointView,
        ordinal: usize,
    ) -> Result<snapshot::TrackedArc<Records>> {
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
    ) -> Result<snapshot::TrackedArc<ProtectedView>> {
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
        &crate::checkpoint::protected_view::RootCheckpointFactory::default(),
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
        &crate::checkpoint::protected_view::RootCheckpointFactory::default(),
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
) -> Result<(u64, snapshot::TrackedArc<Records>)> {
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
) -> Result<(u64, snapshot::TrackedArc<Records>)> {
    snapshot::materialize_vector_snapshot(
        &RootQueryStore::new(blobs).with_route_work(work),
        &crate::checkpoint::protected_view::RootCheckpointFactory::default(),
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
        &crate::checkpoint::protected_view::RootCheckpointFactory::default(),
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

pub(crate) use s3v_query::snapshot::MaterializedVectorPage;

pub(crate) async fn materialize_vector_page(
    blobs: &dyn BlobStore,
    id: &IndexId,
    snapshot: Snapshot,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    after: &str,
    limit: usize,
) -> Result<MaterializedVectorPage> {
    snapshot::materialize_vector_page(
        &RootQueryStore::new(blobs),
        &crate::checkpoint::protected_view::RootCheckpointFactory::default(),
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
        &crate::checkpoint::protected_view::RootCheckpointFactory::default(),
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

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) async fn search_centroid_snapshot_planned_deferred(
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
) -> Result<Option<DeferredCentroidSearch>> {
    snapshot::search_centroid_snapshot_observed_deferred(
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

#[allow(clippy::too_many_arguments)]
pub(crate) async fn materialize_reranked_hits_with_page_budget(
    winners: &[RerankedHit],
    view: Option<&dyn ProtectedCheckpointView>,
    blobs: Option<&dyn BlobStore>,
    schema: &crate::model::IndexSchema,
    cursor: u64,
    workspace: &SharedCompactWorkspaceBudget,
    page_budget: Option<&Arc<Semaphore>>,
    page_stats: Option<&StageBPageStats>,
) -> Result<Arc<Records>> {
    let store = blobs.map(RootQueryStore::new);
    snapshot::materialize_reranked_hits_with_page_budget(
        winners,
        view,
        store.as_ref().map(|s| s as snapshot::SnapshotReadRef<'_>),
        schema,
        cursor,
        workspace,
        page_budget,
        page_stats,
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
mod backend_error_tests {
    use super::*;
    use crate::model::IndexSchema;
    use s3v_query::QueryError;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    #[derive(Clone, Copy)]
    enum BackendFailureMode {
        RootCapacity,
        ObjstoreCapacity,
        CommitCapacity,
        LayoutCapacity,
        RootNotFound,
        RootDependency,
        RootObjectStorage,
        ObjstoreObjectStorage,
        RootObjectStorageInvalidPath,
        RootObjectStorageBadSegment,
        #[cfg(feature = "lexical-search")]
        RootTextIndex,
        #[cfg(feature = "lexical-search")]
        RootTextIndexSchema,
        #[cfg(feature = "lexical-search")]
        RootTextIndexIo,
        #[cfg(feature = "lexical-search")]
        RootTextIndexAggregation,
        #[cfg(feature = "lexical-search")]
        RootTextIndexDeserialize,
    }

    struct CoalescingErrorFactory {
        mode: BackendFailureMode,
        calls: AtomicUsize,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }

    #[async_trait::async_trait]
    impl snapshot::ProtectedCheckpointFactory for CoalescingErrorFactory {
        async fn original(
            &self,
            _: snapshot::SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &crate::model::ManifestRef,
        ) -> s3v_query::Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }

        async fn records(
            &self,
            _: snapshot::SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &crate::model::ManifestRef,
        ) -> s3v_query::Result<(Records, u64)> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.entered.notify_waiters();
            self.release.notified().await;
            let err = match self.mode {
                BackendFailureMode::RootCapacity => {
                    QueryError::backend(Error::Capacity("root overloaded".into()))
                }
                BackendFailureMode::ObjstoreCapacity => {
                    QueryError::backend(s3v_objstore::Error::Capacity("objstore overloaded".into()))
                }
                BackendFailureMode::CommitCapacity => QueryError::backend(
                    s3v_commit::CommitError::Capacity("commit overloaded".into()),
                ),
                BackendFailureMode::LayoutCapacity => QueryError::backend(
                    s3v_format::layout::LayoutError::Capacity("layout overloaded".into()),
                ),
                BackendFailureMode::RootNotFound => QueryError::backend(Error::NotFound),
                BackendFailureMode::RootDependency => {
                    QueryError::backend(Error::Dependency("s3 timeout".into()))
                }
                BackendFailureMode::RootObjectStorage => {
                    QueryError::backend(Error::ObjectStorage {
                        category: "checkpoint read",
                        source: object_store::Error::Precondition {
                            path: "v1/obj".into(),
                            source: "etag mismatch".into(),
                        },
                    })
                }
                BackendFailureMode::ObjstoreObjectStorage => {
                    QueryError::backend(s3v_objstore::Error::ObjectStorage {
                        category: "range read",
                        source: object_store::Error::NotModified {
                            path: "v1/obj".into(),
                            source: "unchanged".into(),
                        },
                    })
                }
                BackendFailureMode::RootObjectStorageInvalidPath => {
                    QueryError::backend(Error::ObjectStorage {
                        category: "path validation",
                        source: object_store::Error::InvalidPath {
                            source: object_store::path::Error::EmptySegment {
                                path: "v1//obj".into(),
                            },
                        },
                    })
                }
                BackendFailureMode::RootObjectStorageBadSegment => {
                    QueryError::backend(Error::ObjectStorage {
                        category: "path validation",
                        source: object_store::Error::InvalidPath {
                            source: object_store::path::Path::parse("v1/../obj").unwrap_err(),
                        },
                    })
                }
                #[cfg(feature = "lexical-search")]
                BackendFailureMode::RootTextIndex => QueryError::backend(Error::TextIndex {
                    source: tantivy::TantivyError::SystemError("index segment corrupt".into()),
                }),
                #[cfg(feature = "lexical-search")]
                BackendFailureMode::RootTextIndexSchema => QueryError::backend(Error::TextIndex {
                    source: tantivy::TantivyError::SchemaError("missing text field".into()),
                }),
                #[cfg(feature = "lexical-search")]
                BackendFailureMode::RootTextIndexIo => QueryError::backend(Error::TextIndex {
                    source: tantivy::TantivyError::IoError(Arc::new(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "tantivy io timeout",
                    ))),
                }),
                #[cfg(feature = "lexical-search")]
                BackendFailureMode::RootTextIndexAggregation => {
                    QueryError::backend(Error::TextIndex {
                        source: tantivy::TantivyError::AggregationError(
                            tantivy::aggregation::AggregationError::InvalidRequest(
                                "invalid agg".into(),
                            ),
                        ),
                    })
                }
                #[cfg(feature = "lexical-search")]
                BackendFailureMode::RootTextIndexDeserialize => {
                    QueryError::backend(Error::TextIndex {
                        source: tantivy::TantivyError::DeserializeError(
                            tantivy::schema::document::DeserializeError::Custom("bad doc".into()),
                        ),
                    })
                }
            };
            Err(err)
        }

        async fn keys(
            &self,
            _: snapshot::SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &crate::model::ManifestRef,
            _: &BTreeSet<&str>,
        ) -> s3v_query::Result<Records> {
            unreachable!()
        }

        async fn page(
            &self,
            _: snapshot::SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &crate::model::ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> s3v_query::Result<Records> {
            unreachable!()
        }

        async fn open_view(
            &self,
            _: snapshot::SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &crate::model::ManifestRef,
        ) -> s3v_query::Result<ProtectedView> {
            unreachable!()
        }
    }

    struct UnusedRead;
    #[async_trait::async_trait]
    impl snapshot::SnapshotRead for UnusedRead {
        async fn get(&self, _: &crate::model::ObjectRef) -> s3v_query::Result<bytes::Bytes> {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn coalesced_loads_preserve_wrapped_root_errors_and_capacity_telemetry() {
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 4,
            metric: crate::model::Metric::Cosine,
        };
        let key = CheckpointKey::new(
            IndexId {
                tenant: "t-err".into(),
                index: "idx-err".into(),
            },
            schema,
            crate::model::ManifestRef {
                format_version: crate::model::FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: crate::model::ObjectRef {
                    key: "checkpoints/1/manifest".into(),
                    sha256: "a".repeat(64),
                    bytes: 128,
                },
            },
        );

        for (mode, expected_cap_count, expected_dep_count, expected_backend_count) in [
            (BackendFailureMode::RootCapacity, 4u64, 0u64, 0u64),
            (BackendFailureMode::ObjstoreCapacity, 4, 0, 0),
            (BackendFailureMode::CommitCapacity, 4, 0, 0),
            (BackendFailureMode::LayoutCapacity, 4, 0, 0),
            (BackendFailureMode::RootNotFound, 0, 0, 4),
            (BackendFailureMode::RootDependency, 0, 4, 0),
            (BackendFailureMode::RootObjectStorage, 0, 0, 4),
            (BackendFailureMode::ObjstoreObjectStorage, 0, 0, 4),
            (BackendFailureMode::RootObjectStorageInvalidPath, 0, 0, 4),
            (BackendFailureMode::RootObjectStorageBadSegment, 0, 0, 4),
            #[cfg(feature = "lexical-search")]
            (BackendFailureMode::RootTextIndex, 0, 0, 4),
            #[cfg(feature = "lexical-search")]
            (BackendFailureMode::RootTextIndexSchema, 0, 0, 4),
            #[cfg(feature = "lexical-search")]
            (BackendFailureMode::RootTextIndexIo, 0, 0, 4),
            #[cfg(feature = "lexical-search")]
            (BackendFailureMode::RootTextIndexAggregation, 0, 0, 4),
            #[cfg(feature = "lexical-search")]
            (BackendFailureMode::RootTextIndexDeserialize, 0, 0, 4),
        ] {
            let entered = Arc::new(Notify::new());
            let release = Arc::new(Notify::new());
            let factory = Arc::new(CoalescingErrorFactory {
                mode,
                calls: AtomicUsize::new(0),
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            });
            let metrics = Arc::new(crate::metrics::Metrics::default());
            let mut inner = snapshot::SnapshotCache::new_with_replay_cache(
                64 * 1024,
                factory.clone(),
                Arc::new(super::super::metrics::QueryMetrics(metrics)),
                false,
            );
            inner.share_checkpoint_loads(true);
            inner.set_backend_capacity_classifier(is_root_capacity_error);
            inner.set_backend_failure_classifier(classify_root_backend_failure);

            let mut leader = Box::pin(inner.load(&UnusedRead, key.clone()));
            assert!(futures::poll!(&mut leader).is_pending());

            let mut waiters = Vec::new();
            for _ in 0..3 {
                let mut waiter = Box::pin(inner.load(&UnusedRead, key.clone()));
                assert!(futures::poll!(&mut waiter).is_pending());
                waiters.push(waiter);
            }

            release.notify_waiters();
            let leader_err = Error::from(leader.await.unwrap_err());
            let mut all_errors = vec![leader_err];
            for waiter in waiters {
                all_errors.push(Error::from(waiter.await.unwrap_err()));
            }
            assert_eq!(factory.calls.load(Ordering::SeqCst), 1);

            for err in &all_errors {
                match mode {
                    BackendFailureMode::RootCapacity
                    | BackendFailureMode::ObjstoreCapacity
                    | BackendFailureMode::CommitCapacity
                    | BackendFailureMode::LayoutCapacity => {
                        assert!(
                            matches!(err, Error::Capacity(_)),
                            "expected Error::Capacity, got {err:?}"
                        );
                    }
                    BackendFailureMode::RootNotFound => {
                        assert!(
                            matches!(err, Error::NotFound),
                            "expected Error::NotFound, got {err:?}"
                        );
                    }
                    BackendFailureMode::RootDependency => {
                        assert!(
                            matches!(err, Error::Dependency(_)),
                            "expected Error::Dependency, got {err:?}"
                        );
                    }
                    BackendFailureMode::RootObjectStorage => {
                        assert!(
                            matches!(
                                err,
                                Error::ObjectStorage {
                                    category: "checkpoint read",
                                    source: object_store::Error::Precondition { .. },
                                }
                            ),
                            "expected Error::ObjectStorage(Precondition), got {err:?}"
                        );
                    }
                    BackendFailureMode::ObjstoreObjectStorage => {
                        assert!(
                            matches!(
                                err,
                                Error::ObjectStorage {
                                    category: "range read",
                                    source: object_store::Error::NotModified { .. },
                                }
                            ),
                            "expected Error::ObjectStorage(NotModified), got {err:?}"
                        );
                    }
                    BackendFailureMode::RootObjectStorageInvalidPath => {
                        assert!(
                            matches!(
                                err,
                                Error::ObjectStorage {
                                    category: "path validation",
                                    source: object_store::Error::InvalidPath {
                                        source: object_store::path::Error::EmptySegment { .. },
                                    },
                                }
                            ),
                            "expected Error::ObjectStorage(InvalidPath::EmptySegment), got {err:?}"
                        );
                    }
                    BackendFailureMode::RootObjectStorageBadSegment => {
                        assert!(
                            matches!(
                                err,
                                Error::ObjectStorage {
                                    category: "path validation",
                                    source: object_store::Error::InvalidPath {
                                        source: object_store::path::Error::BadSegment { .. },
                                    },
                                }
                            ),
                            "expected Error::ObjectStorage(InvalidPath::BadSegment), got {err:?}"
                        );
                    }
                    #[cfg(feature = "lexical-search")]
                    BackendFailureMode::RootTextIndex => {
                        assert!(
                            matches!(
                                err,
                                Error::TextIndex {
                                    source: tantivy::TantivyError::SystemError(_),
                                }
                            ),
                            "expected Error::TextIndex(SystemError), got {err:?}"
                        );
                    }
                    #[cfg(feature = "lexical-search")]
                    BackendFailureMode::RootTextIndexSchema => {
                        assert!(
                            matches!(
                                err,
                                Error::TextIndex {
                                    source: tantivy::TantivyError::SchemaError(_),
                                }
                            ),
                            "expected Error::TextIndex(SchemaError), got {err:?}"
                        );
                    }
                    #[cfg(feature = "lexical-search")]
                    BackendFailureMode::RootTextIndexIo => {
                        assert!(
                            matches!(
                                err,
                                Error::TextIndex {
                                    source: tantivy::TantivyError::IoError(_),
                                }
                            ),
                            "expected Error::TextIndex(IoError), got {err:?}"
                        );
                    }
                    #[cfg(feature = "lexical-search")]
                    BackendFailureMode::RootTextIndexAggregation => {
                        assert!(
                            matches!(
                                err,
                                Error::TextIndex {
                                    source: tantivy::TantivyError::AggregationError(_),
                                }
                            ),
                            "expected Error::TextIndex(AggregationError), got {err:?}"
                        );
                    }
                    #[cfg(feature = "lexical-search")]
                    BackendFailureMode::RootTextIndexDeserialize => {
                        assert!(
                            matches!(
                                err,
                                Error::TextIndex {
                                    source: tantivy::TantivyError::DeserializeError(_),
                                }
                            ),
                            "expected Error::TextIndex(DeserializeError), got {err:?}"
                        );
                    }
                }
            }
            let stats = inner.stats();
            assert_eq!(stats.hydration_capacity_failures, expected_cap_count);
            assert_eq!(stats.hydration_dependency_failures, expected_dep_count);
            assert_eq!(stats.hydration_backend_failures, expected_backend_count);
        }
    }

    #[test]
    fn throttle_object_store_error_prefers_structured_status_and_anchored_patterns() {
        let cases: Vec<(&str, &str, object_store::Error, bool)> = vec![
            (
                "positive_structured_category",
                "throttled",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("opaque")),
                },
                true,
            ),
            (
                "positive_reqwest_429",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(
                        reqwest::Response::from(
                            axum::http::Response::builder()
                                .status(429)
                                .body("")
                                .unwrap(),
                        )
                        .error_for_status()
                        .unwrap_err(),
                    ),
                },
                true,
            ),
            (
                "positive_reqwest_503",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(
                        reqwest::Response::from(
                            axum::http::Response::builder()
                                .status(503)
                                .body("")
                                .unwrap(),
                        )
                        .error_for_status()
                        .unwrap_err(),
                    ),
                },
                true,
            ),
            (
                "negative_reqwest_404_with_digits",
                "backend_error",
                object_store::Error::Generic {
                    store: "bucket-5030",
                    source: Box::new(
                        reqwest::Response::from(
                            axum::http::Response::builder()
                                .status(404)
                                .body("")
                                .unwrap(),
                        )
                        .error_for_status()
                        .unwrap_err(),
                    ),
                },
                false,
            ),
            (
                "negative_obj_429_503",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("obj-429-503")),
                },
                false,
            ),
            (
                "negative_bucket_5030",
                "backend_error",
                object_store::Error::Generic {
                    store: "bucket-5030",
                    source: Box::new(std::io::Error::other("read failed")),
                },
                false,
            ),
            (
                "negative_key_1429",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("key-1429")),
                },
                false,
            ),
            (
                "negative_not_found_with_digits",
                "not_found",
                object_store::Error::NotFound {
                    path: "obj-429-503/bucket-5030/key-1429".into(),
                    source: Box::new(std::io::Error::other("status 503")),
                },
                false,
            ),
            (
                "positive_status_429_text",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("status 429")),
                },
                true,
            ),
            (
                "positive_http_503_text",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("HTTP 503")),
                },
                true,
            ),
            (
                "negative_unthrottled_index",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("missing unthrottled-index")),
                },
                false,
            ),
            (
                "negative_slowdown_history",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("corrupt slowdown-history")),
                },
                false,
            ),
            (
                "negative_my_throttling_bucket",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("failed my_throttling_bucket")),
                },
                false,
            ),
            (
                "negative_503_slowdown_history",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("missing 503 slowdown-history")),
                },
                false,
            ),
            (
                "negative_503_throttled_bucket",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("503 throttled-bucket")),
                },
                false,
            ),
            (
                "positive_503_throttled",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("503 throttled")),
                },
                true,
            ),
            (
                "positive_slowdown_text",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("503 SlowDown")),
                },
                true,
            ),
            (
                "positive_slow_down_phrase",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("503 Slow Down")),
                },
                true,
            ),
            (
                "positive_throttling_exception",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("ThrottlingException: rate exceeded")),
                },
                true,
            ),
            (
                "positive_too_many_requests",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("Too Many Requests")),
                },
                true,
            ),
            (
                "positive_throttling_text",
                "backend_error",
                object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("RequestThrottled")),
                },
                true,
            ),
        ];
        for (name, category, err, expected) in cases {
            let err_text = err.to_string();
            assert_eq!(
                is_throttle_object_store_error(category, &err),
                expected,
                "case {name}: category={category}, err={err_text}"
            );
            let root_err = Error::ObjectStorage {
                category: if category == "throttled" {
                    "throttled"
                } else {
                    "backend_error"
                },
                source: err,
            };
            let expected_reason = if expected {
                snapshot::HydrationFailureReason::S3Throttle
            } else {
                snapshot::HydrationFailureReason::BackendError
            };
            assert_eq!(
                classify_root_backend_failure(&root_err),
                expected_reason,
                "case {name}: classify_root_backend_failure mismatch for {err_text}"
            );
        }
    }
}

#[cfg(test)]
mod cache_tests;
