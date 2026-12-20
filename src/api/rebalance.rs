//! Versioned online virtual-partition rebalance and shard-split coordinator.
//!
//! Executes non-blocking bounded-page initial copy and iterative catch-up onto newly staged
//! target shards, acquires the exclusive per-index rebalance fence for final parity verification
//! and atomic catalog cutover (reconciling uncertain commit outcomes safely), and reclaims moved
//! keys from donating shards in bounded pages under fence + map-version verification.
use super::{Api, catalog_error_to_engine_error, s3vectors::plan_mutation_chunks};
use crate::{
    Error, Result,
    catalog::{
        CommittedRebalanceReceipt, IndexRecord, PendingRebalance, PendingRebalancePhase,
        RebalancePlan, RebalanceStaging,
    },
    engine::{Principal, VectorReadStage},
    model::{IndexId, MAX_MUTATIONS, Mutation},
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use uuid::Uuid;

const REBALANCE_PAGE_SIZE: usize = 256;

/// Configuration options for executing an online virtual-partition rebalance or shard split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebalanceOptions {
    /// Maximum pre-fence catch-up iterations before acquiring the cutover write barrier.
    pub max_catchup_rounds: usize,
    /// When `true`, deletes moved keys from donating source shards after cutover and drain.
    pub reclaim_source_keys: bool,
    /// Optional caller-supplied identifier and catalog fencing token (`1..=256` bytes).
    pub rebalance_id: Option<String>,
}

impl Default for RebalanceOptions {
    fn default() -> Self {
        Self {
            max_catchup_rounds: 4,
            reclaim_source_keys: true,
            rebalance_id: None,
        }
    }
}

/// Fault-injection hook points across online rebalance lifecycle transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RebalanceFaultPoint {
    AfterPrepare,
    AfterInitialCopy,
    BeforeFenceCommit,
    BeforeCatalogCommit,
    AfterCommitBeforeReclaim,
}

/// Observable execution report returned after a successful online rebalance.
#[derive(Debug, Clone, PartialEq)]
pub struct RebalanceReport {
    pub rebalance_id: String,
    pub fencing_token: String,
    pub from_version: u64,
    pub to_version: u64,
    pub from_shards: usize,
    pub to_shards: usize,
    pub moved_partitions: usize,
    pub initial_copied_keys: usize,
    pub catchup_rounds: usize,
    pub catchup_upserts: usize,
    pub catchup_deletes: usize,
    pub final_upserts: usize,
    pub final_deletes: usize,
    pub reclaimed_keys: usize,
    pub committed_record: IndexRecord,
}

#[derive(Default)]
struct SyncRoundCounts {
    upserts: usize,
    deletes: usize,
}

enum StagedOutcome {
    Committed(Box<IndexRecord>),
    AbortAndFail(Error),
    UnresolvedFail(Error),
}

struct RebalanceTopology<'a> {
    source_record: &'a IndexRecord,
    target_record: IndexRecord,
    target_version: u64,
    executor_epoch: u64,
    source_write_fence_epoch: u64,
    moved_pairs: BTreeSet<(usize, usize)>,
    donating_shards: Vec<usize>,
    receiving_shards: Vec<usize>,
}

impl<'a> RebalanceTopology<'a> {
    fn from_staging(staging: &'a RebalanceStaging, plan: &RebalancePlan) -> Result<Self> {
        let cur_map = staging
            .current_record
            .virtual_partition_map
            .as_ref()
            .ok_or_else(|| Error::Invalid("source index lacks a virtual partition map".into()))?;
        plan.validate_against(cur_map).map_err(Error::Invalid)?;

        let source_shards = staging.current_record.effective_shards().len();
        let target_shards = staging.target_shards.len();
        let mut target_record = staging.current_record.clone();
        target_record.shard_ids = staging.target_shards.clone();
        target_record.shard_buckets = {
            let mut buckets = staging.current_record.shard_buckets.clone();
            if buckets.len() == source_shards && !staging.pending.staged_shard_buckets.is_empty() {
                buckets.extend(staging.pending.staged_shard_buckets.iter().cloned());
            }
            buckets
        };
        target_record.virtual_partition_map = Some(plan.next_map().clone());

        let mut moved_pairs = BTreeSet::new();
        let mut donating_set = BTreeSet::new();
        let mut receiving_set = BTreeSet::new();
        for mv in plan.moves() {
            let from = usize::from(mv.from_shard);
            let to = usize::from(mv.to_shard);
            if from >= source_shards || to >= target_shards {
                return Err(Error::Invalid(format!(
                    "rebalance move partition {} shard {from}->{to} out of bounds",
                    mv.virtual_partition
                )));
            }
            moved_pairs.insert((from, to));
            donating_set.insert(from);
            receiving_set.insert(to);
        }

        Ok(Self {
            source_record: &staging.current_record,
            target_record,
            target_version: plan.next_map().map_version(),
            executor_epoch: staging.pending.executor_epoch,
            source_write_fence_epoch: staging.current_record.write_fence_epoch,
            moved_pairs,
            donating_shards: donating_set.into_iter().collect(),
            receiving_shards: receiving_set.into_iter().collect(),
        })
    }

    fn target_write_epoch(&self, target_shard: usize) -> Option<u64> {
        if target_shard >= self.source_record.effective_shards().len() {
            Some(self.executor_epoch)
        } else {
            (self.source_write_fence_epoch > 0).then_some(self.source_write_fence_epoch)
        }
    }
}

fn inject_fault(active: Option<RebalanceFaultPoint>, target: RebalanceFaultPoint) -> Result<()> {
    if active == Some(target) {
        return Err(Error::Dependency(format!(
            "injected rebalance fault: {target:?}"
        )));
    }
    Ok(())
}

fn rebalance_batch_write_id(
    rebalance_id: &str,
    stage: &str,
    map_version: u64,
    executor_epoch: u64,
    shard_id: &IndexId,
    mutations: &[Mutation],
) -> Result<String> {
    let encoded = serde_json::to_vec(mutations)?;
    let mut hash = Sha256::new();
    hash.update(b"s3search/rebalance-batch/v3");
    for part in [
        rebalance_id,
        stage,
        shard_id.tenant.as_str(),
        shard_id.index.as_str(),
    ] {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part.as_bytes());
    }
    hash.update(map_version.to_le_bytes());
    hash.update(executor_epoch.to_le_bytes());
    hash.update((encoded.len() as u64).to_le_bytes());
    hash.update(&encoded);
    let digest = hash.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Ok(Uuid::from_bytes(bytes).to_string())
}

impl Api {
    /// Returns any durably persisted [`PendingRebalance`] state for `(bucket, index)` to support
    /// crash discovery and recovery.
    pub async fn get_pending_rebalance(
        &self,
        principal: &Principal,
        bucket: &str,
        index: &str,
    ) -> Result<Option<PendingRebalance>> {
        self.catalog
            .get_pending_rebalance(principal.tenant(), bucket, index)
            .await
            .map_err(catalog_error_to_engine_error)
    }

    async fn refresh_after_rebalance_abort(
        &self,
        principal: &Principal,
        bucket: &str,
        index: &str,
    ) {
        if let Ok(current) = self
            .catalog
            .get_index(principal.tenant(), bucket, index)
            .await
        {
            self.refresh_index_after_rebalance(
                principal.tenant(),
                bucket,
                index,
                Arc::new(current),
            );
        } else {
            self.invalidate_index_after_uncertain_rebalance(principal.tenant(), bucket, index);
        }
    }

    /// Aborts a previously staged pending rebalance under the per-index rebalance fence, retiring
    /// and cleaning up any staged shards safely.
    pub async fn abort_pending_rebalance(
        &self,
        principal: &Principal,
        bucket: &str,
        index: &str,
        expected_map_version: u64,
        fencing_token: &str,
    ) -> Result<Vec<IndexId>> {
        let fence = self.rebalance_fence(principal.tenant(), bucket, index);
        let fence_guard = fence.lock.write().await;
        let retired = self
            .catalog
            .abort_index_rebalance(
                principal.tenant(),
                bucket,
                index,
                expected_map_version,
                fencing_token,
                None,
            )
            .await
            .map_err(catalog_error_to_engine_error)?;
        self.refresh_after_rebalance_abort(principal, bucket, index)
            .await;
        drop(fence_guard);
        Ok(retired)
    }

    /// Executes an online [`RebalancePlan`] without mutating existing physical shard IDs or
    /// bucket pins for surviving shards, performing bounded paged initial copy, iterative catch-up,
    /// fenced final parity verification, atomic catalog cutover, and fenced reclamation.
    pub async fn execute_online_rebalance(
        &self,
        principal: &Principal,
        bucket: &str,
        index: &str,
        plan: &RebalancePlan,
        options: RebalanceOptions,
    ) -> Result<RebalanceReport> {
        self.execute_online_rebalance_with_fault(principal, bucket, index, plan, options, None)
            .await
    }

    /// Executes an online [`RebalancePlan`] with an optional [`RebalanceFaultPoint`] for testing
    /// rollback and crash recovery semantics.
    pub async fn execute_online_rebalance_with_fault(
        &self,
        principal: &Principal,
        bucket: &str,
        index: &str,
        plan: &RebalancePlan,
        options: RebalanceOptions,
        fault: Option<RebalanceFaultPoint>,
    ) -> Result<RebalanceReport> {
        let _rebalance_permit = self
            .rebalance_ops
            .try_acquire()
            .map_err(|_| Error::Capacity("concurrent rebalance operations".into()))?;
        let expected_map_version = plan
            .next_map()
            .map_version()
            .checked_sub(1)
            .filter(|&v| v >= 1)
            .ok_or_else(|| Error::Invalid("rebalance plan next map_version must be >= 2".into()))?;
        let rebalance_id = options
            .rebalance_id
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let fencing_token = rebalance_id.clone();

        let staging = self
            .catalog
            .prepare_index_rebalance(
                principal.tenant(),
                bucket,
                index,
                expected_map_version,
                &fencing_token,
                plan,
            )
            .await
            .map_err(catalog_error_to_engine_error)?;

        let topology = match RebalanceTopology::from_staging(&staging, plan) {
            Ok(topology) => topology,
            Err(err) => {
                let _ = self
                    .catalog
                    .abort_index_rebalance(
                        principal.tenant(),
                        bucket,
                        index,
                        expected_map_version,
                        &fencing_token,
                        Some(staging.pending.executor_epoch),
                    )
                    .await;
                self.refresh_after_rebalance_abort(principal, bucket, index)
                    .await;
                return Err(err);
            }
        };

        let mut report = RebalanceReport {
            rebalance_id: rebalance_id.clone(),
            fencing_token: fencing_token.clone(),
            from_version: expected_map_version,
            to_version: topology.target_version,
            from_shards: staging.current_record.effective_shards().len(),
            to_shards: staging.target_shards.len(),
            moved_partitions: plan.moves().len(),
            initial_copied_keys: 0,
            catchup_rounds: 0,
            catchup_upserts: 0,
            catchup_deletes: 0,
            final_upserts: 0,
            final_deletes: 0,
            reclaimed_keys: 0,
            committed_record: staging.current_record.clone(),
        };

        let committed = match self
            .run_staged_rebalance(
                principal,
                bucket,
                index,
                expected_map_version,
                &topology,
                options.max_catchup_rounds,
                &rebalance_id,
                &fencing_token,
                fault,
                &mut report,
            )
            .await
        {
            StagedOutcome::Committed(record) => *record,
            StagedOutcome::AbortAndFail(err) => {
                let _ = self
                    .catalog
                    .abort_index_rebalance(
                        principal.tenant(),
                        bucket,
                        index,
                        expected_map_version,
                        &fencing_token,
                        Some(topology.executor_epoch),
                    )
                    .await;
                self.refresh_after_rebalance_abort(principal, bucket, index)
                    .await;
                return Err(err);
            }
            StagedOutcome::UnresolvedFail(err) => return Err(err),
        };
        report.committed_record = committed;

        inject_fault(fault, RebalanceFaultPoint::AfterCommitBeforeReclaim)?;

        if options.reclaim_source_keys {
            report.reclaimed_keys = self
                .reclaim_moved_source_keys_inner(
                    principal,
                    bucket,
                    index,
                    &topology.donating_shards,
                    topology.target_version,
                    &rebalance_id,
                )
                .await?;
        }
        Ok(report)
    }

    /// Drains any pre-cutover in-flight operations via the per-index rebalance fence, then streams
    /// each donating shard in bounded pages while holding the fence read lock per page and
    /// verifying catalog `index.id`, `map_version == expected_map_version`, and shard identity
    /// before deleting moved keys with content-addressed idempotency IDs.
    pub async fn reclaim_moved_source_keys(
        &self,
        principal: &Principal,
        bucket: &str,
        index: &str,
        donating_shards: &[usize],
        expected_map_version: u64,
        rebalance_id: &str,
    ) -> Result<usize> {
        let _rebalance_permit = self
            .rebalance_ops
            .try_acquire()
            .map_err(|_| Error::Capacity("concurrent rebalance operations".into()))?;
        self.reclaim_moved_source_keys_inner(
            principal,
            bucket,
            index,
            donating_shards,
            expected_map_version,
            rebalance_id,
        )
        .await
    }

    async fn reclaim_moved_source_keys_inner(
        &self,
        principal: &Principal,
        bucket: &str,
        index: &str,
        donating_shards: &[usize],
        expected_map_version: u64,
        rebalance_id: &str,
    ) -> Result<usize> {
        let fence = self.rebalance_fence(principal.tenant(), bucket, index);
        // Drain any readers/writers that started before cutover.
        drop(fence.lock.write().await);

        let initial_committed = self
            .catalog
            .get_index(principal.tenant(), bucket, index)
            .await
            .map_err(catalog_error_to_engine_error)?;
        if initial_committed
            .virtual_partition_map
            .as_ref()
            .map(s3v_format::VirtualPartitionMap::map_version)
            != Some(expected_map_version)
        {
            return Err(Error::Fenced);
        }
        self.refresh_index_after_rebalance(
            principal.tenant(),
            bucket,
            index,
            Arc::new(initial_committed.clone()),
        );
        let expected_index_id = initial_committed.id.clone();
        let expected_shards = initial_committed.effective_shards().to_vec();
        let expected_write_fence_epoch = initial_committed.write_fence_epoch;
        let min_fence_epoch =
            (expected_write_fence_epoch > 0).then_some(expected_write_fence_epoch);
        let unique_sources: BTreeSet<usize> = donating_shards.iter().copied().collect();

        let mut reclaimed = 0usize;
        for source_shard in unique_sources {
            let Some(expected_shard_id) = expected_shards.get(source_shard) else {
                return Err(Error::Invalid(format!(
                    "reclaim shard ordinal {source_shard} out of bounds for {} shards",
                    expected_shards.len()
                )));
            };

            let mut cursor = String::new();
            loop {
                let reclaim_guard = fence.read_owned().await;
                let auth = self
                    .catalog
                    .get_index(principal.tenant(), bucket, index)
                    .await
                    .map_err(catalog_error_to_engine_error)?;
                if auth.id != expected_index_id
                    || auth
                        .virtual_partition_map
                        .as_ref()
                        .map(s3v_format::VirtualPartitionMap::map_version)
                        != Some(expected_map_version)
                    || auth.effective_shards().get(source_shard) != Some(expected_shard_id)
                    || auth.write_fence_epoch != expected_write_fence_epoch
                {
                    return Err(Error::Fenced);
                }

                let mut cut = self
                    .engine
                    .select_list_snapshot(principal, expected_shard_id)
                    .await?;
                cut.slot_cut = None;
                let page = self
                    .engine
                    .read_vector_page(
                        principal,
                        expected_shard_id,
                        &cut,
                        &cursor,
                        REBALANCE_PAGE_SIZE,
                    )
                    .await?;
                let page_len = page.len();
                let next_cursor = page.last().map(|doc| doc.document.key.clone());

                let deletes: Vec<Mutation> = page
                    .iter()
                    .filter(|doc| auth.shard_for_key(&doc.document.key) != source_shard)
                    .map(|doc| Mutation::Delete {
                        key: doc.document.key.clone(),
                    })
                    .collect();
                drop(page);
                if !deletes.is_empty() {
                    let freshness_fence =
                        self.freshness_write_fence(principal.tenant(), bucket, index)?;
                    let freshness_write_guard = Arc::new(freshness_fence.read_owned().await);
                    let binding = Api::freshness_binding_for_record(&auth);
                    let incarnation = Api::freshness_incarnation_for_record(&auth);
                    let freshness_authority_enabled = self.freshness_authority_enabled();
                    let pre_marked_epoch: Option<u64> = if freshness_authority_enabled {
                        match super::sharded::ensure_shards_marked_active_before_write(
                            self.engine.blob_store(),
                            &auth,
                            &incarnation,
                            &[source_shard],
                            self.now_ms(),
                        )
                        .await
                        {
                            Ok(epoch) => epoch,
                            Err(err)
                                if matches!(err, Error::Fenced)
                                    && super::sharded::recover_lagging_freshness_authority(
                                        self.engine.blob_store(),
                                        &auth,
                                        self.now_ms(),
                                    )
                                    .await?
                                    .should_retry_active_mark() =>
                            {
                                super::sharded::ensure_shards_marked_active_before_write(
                                    self.engine.blob_store(),
                                    &auth,
                                    &incarnation,
                                    &[source_shard],
                                    self.now_ms(),
                                )
                                .await?
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        crate::checkpoint::snapshot_freshness::cas_mark_all_shards_active(
                            self.engine.blob_store(),
                            &auth.id.tenant,
                            &auth.id.index,
                            self.now_ms(),
                        )
                        .await?
                    };
                    let shard_freshness_fence = super::group_commit::FreshnessWriteFence {
                        binding,
                        incarnation,
                        shard_ordinal: source_shard,
                        pre_marked_epoch,
                        freshness_authority_enabled,
                    };
                    for chunk in deletes.chunks(MAX_MUTATIONS) {
                        let write_id = rebalance_batch_write_id(
                            rebalance_id,
                            "reclaim",
                            expected_map_version,
                            min_fence_epoch.unwrap_or(0),
                            expected_shard_id,
                            chunk,
                        )?;
                        self.write_fenced_engine_with_freshness_guard(
                            principal,
                            expected_shard_id,
                            &write_id,
                            chunk.to_vec(),
                            None,
                            false,
                            min_fence_epoch,
                            Some(Arc::clone(&reclaim_guard)),
                            Some(Arc::clone(&freshness_write_guard)),
                            Some(shard_freshness_fence.clone()),
                        )
                        .await?;
                    }
                }
                reclaimed = reclaimed.saturating_add(deletes.len());

                if page_len < REBALANCE_PAGE_SIZE {
                    break;
                }
                let Some(next) = next_cursor else {
                    break;
                };
                cursor = next;
            }
        }
        Ok(reclaimed)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_staged_rebalance(
        &self,
        principal: &Principal,
        bucket: &str,
        index: &str,
        expected_map_version: u64,
        topology: &RebalanceTopology<'_>,
        max_catchup_rounds: usize,
        rebalance_id: &str,
        fencing_token: &str,
        fault: Option<RebalanceFaultPoint>,
        report: &mut RebalanceReport,
    ) -> StagedOutcome {
        if let Err(err) = inject_fault(fault, RebalanceFaultPoint::AfterPrepare) {
            return StagedOutcome::AbortAndFail(err);
        }

        let initial = match self
            .sync_moved_shards_round(principal, topology, rebalance_id, "init", false, None)
            .await
        {
            Ok(delta) => delta,
            Err(err) => return StagedOutcome::AbortAndFail(err),
        };
        report.initial_copied_keys = initial.upserts;

        if let Err(err) = inject_fault(fault, RebalanceFaultPoint::AfterInitialCopy) {
            return StagedOutcome::AbortAndFail(err);
        }

        for round in 1..=max_catchup_rounds {
            let round_stage = format!("catchup-{round}");
            let delta = match self
                .sync_moved_shards_round(
                    principal,
                    topology,
                    rebalance_id,
                    &round_stage,
                    true,
                    None,
                )
                .await
            {
                Ok(delta) => delta,
                Err(err) => return StagedOutcome::AbortAndFail(err),
            };
            report.catchup_rounds = round;
            report.catchup_upserts = report.catchup_upserts.saturating_add(delta.upserts);
            report.catchup_deletes = report.catchup_deletes.saturating_add(delta.deletes);
            if delta.upserts == 0 && delta.deletes == 0 {
                break;
            }
        }

        if let Err(err) = inject_fault(fault, RebalanceFaultPoint::BeforeFenceCommit) {
            return StagedOutcome::AbortAndFail(err);
        }

        let fence = self.rebalance_fence(principal.tenant(), bucket, index);
        let fence_guard = Arc::clone(&fence.lock).write_owned().await;

        // Reconcile any lagging freshness authority before advancing the catalog topology.
        if let Err(err) = super::sharded::recover_lagging_freshness_authority(
            self.engine.blob_store(),
            topology.source_record,
            self.now_ms(),
        )
        .await
        {
            return StagedOutcome::AbortAndFail(err);
        }

        let cutover = match self
            .catalog
            .begin_index_rebalance_cutover(
                principal.tenant(),
                bucket,
                index,
                expected_map_version,
                fencing_token,
                topology.executor_epoch,
            )
            .await
        {
            Ok(pending) => pending,
            Err(s3v_catalog::CatalogError::UnknownOutcome) => {
                self.invalidate_index_after_uncertain_rebalance(principal.tenant(), bucket, index);
                return StagedOutcome::UnresolvedFail(Error::UnknownOutcome);
            }
            Err(err) => return StagedOutcome::AbortAndFail(catalog_error_to_engine_error(err)),
        };
        let cutover_fence_epoch = cutover.cutover_fence_epoch;

        let target_shards = topology.target_record.effective_shards();
        let mut participating_shards: BTreeSet<usize> =
            topology.donating_shards.iter().copied().collect();
        participating_shards.extend(topology.receiving_shards.iter().copied());
        for shard_idx in participating_shards {
            let shard_id = &target_shards[shard_idx];
            if let Err(err) = self
                .engine
                .claim_rebalance_fence_epoch(
                    principal,
                    shard_id,
                    &self.config.writer_owner,
                    cutover_fence_epoch,
                )
                .await
            {
                return StagedOutcome::AbortAndFail(err);
            }
        }

        let final_delta = match self
            .sync_moved_shards_round(
                principal,
                topology,
                rebalance_id,
                "final",
                true,
                Some(cutover_fence_epoch),
            )
            .await
        {
            Ok(delta) => delta,
            Err(err) => return StagedOutcome::AbortAndFail(err),
        };
        report.final_upserts = final_delta.upserts;
        report.final_deletes = final_delta.deletes;

        if let Err(err) = self.verify_moved_parity(principal, topology).await {
            return StagedOutcome::AbortAndFail(err);
        }

        if let Err(err) = inject_fault(fault, RebalanceFaultPoint::BeforeCatalogCommit) {
            return StagedOutcome::AbortAndFail(err);
        }

        let expected_receipt = CommittedRebalanceReceipt {
            fencing_token: fencing_token.to_owned(),
            from_version: expected_map_version,
            to_version: topology.target_version,
            executor_epoch: topology.executor_epoch,
        };
        let outcome = match self
            .catalog
            .commit_index_rebalance(
                principal.tenant(),
                bucket,
                index,
                expected_map_version,
                fencing_token,
                topology.executor_epoch,
            )
            .await
        {
            Ok(committed) => {
                let old_binding = Api::freshness_binding_for_record(topology.source_record);
                let new_binding = Api::freshness_binding_for_record(&committed);
                let incarnation = Api::freshness_incarnation_for_record(&committed);
                let _ = crate::checkpoint::snapshot_freshness::transition_freshness_authority_for_topology(
                    self.engine.blob_store(),
                    &old_binding,
                    &new_binding,
                    &incarnation,
                    self.now_ms(),
                )
                .await;
                self.refresh_index_after_rebalance(
                    principal.tenant(),
                    bucket,
                    index,
                    Arc::new(committed.clone()),
                );
                StagedOutcome::Committed(Box::new(committed))
            }
            Err(commit_err) => {
                // Reconcile the authoritative catalog WHILE holding the exclusive write fence so
                // an uncertain commit that succeeded remotely never leaves stale routing cached.
                let mapped = catalog_error_to_engine_error(commit_err);
                match self
                    .catalog
                    .get_index(principal.tenant(), bucket, index)
                    .await
                {
                    Ok(current)
                        if current.id == topology.source_record.id
                            && current.effective_shards()
                                == topology.target_record.effective_shards()
                            && current.virtual_partition_map
                                == topology.target_record.virtual_partition_map
                            && current.last_committed_rebalance.as_ref()
                                == Some(&expected_receipt) =>
                    {
                        self.refresh_index_after_rebalance(
                            principal.tenant(),
                            bucket,
                            index,
                            Arc::new(current.clone()),
                        );
                        let old_binding = Api::freshness_binding_for_record(topology.source_record);
                        let new_binding = Api::freshness_binding_for_record(&current);
                        let incarnation = Api::freshness_incarnation_for_record(&current);
                        let _ = crate::checkpoint::snapshot_freshness::transition_freshness_authority_for_topology(
                            self.engine.blob_store(),
                            &old_binding,
                            &new_binding,
                            &incarnation,
                            self.now_ms(),
                        )
                        .await;
                        StagedOutcome::Committed(Box::new(current))
                    }
                    Ok(current)
                        if current.id == topology.source_record.id
                            && current
                                .virtual_partition_map
                                .as_ref()
                                .map(s3v_format::VirtualPartitionMap::map_version)
                                == Some(expected_map_version)
                            && matches!(
                                self.catalog
                                    .get_pending_rebalance(principal.tenant(), bucket, index)
                                    .await,
                                Ok(Some(pending))
                                    if pending.fencing_token == fencing_token
                                        && pending.expected_map_version == expected_map_version
                                        && pending.executor_epoch == topology.executor_epoch
                                        && matches!(
                                            pending.phase,
                                            PendingRebalancePhase::Staging
                                                | PendingRebalancePhase::CuttingOver
                                        )
                            ) =>
                    {
                        StagedOutcome::AbortAndFail(mapped)
                    }
                    Ok(_) | Err(_) => {
                        self.invalidate_index_after_uncertain_rebalance(
                            principal.tenant(),
                            bucket,
                            index,
                        );
                        StagedOutcome::UnresolvedFail(mapped)
                    }
                }
            }
        };
        drop(fence_guard);
        outcome
    }

    async fn sync_moved_shards_round(
        &self,
        principal: &Principal,
        topology: &RebalanceTopology<'_>,
        rebalance_id: &str,
        stage: &str,
        sync_deletes: bool,
        override_fence_epoch: Option<u64>,
    ) -> Result<SyncRoundCounts> {
        let target_shards = topology.target_record.effective_shards();
        let mut counts = SyncRoundCounts::default();

        for &source_shard in &topology.donating_shards {
            let source_id = &target_shards[source_shard];
            let mut source_cut = self
                .engine
                .select_list_snapshot(principal, source_id)
                .await?;
            source_cut.slot_cut = None;
            let mut cursor = String::new();
            loop {
                let page = self
                    .engine
                    .read_vector_page(
                        principal,
                        source_id,
                        &source_cut,
                        &cursor,
                        REBALANCE_PAGE_SIZE,
                    )
                    .await?;
                let page_len = page.len();
                let next_cursor = page.last().map(|doc| doc.document.key.clone());

                let mut per_target_docs: BTreeMap<usize, Vec<&crate::model::VersionedDocument>> =
                    BTreeMap::new();
                for doc in page.iter() {
                    let mapped_src = topology.source_record.shard_for_key(&doc.document.key);
                    let mapped_dst = topology.target_record.shard_for_key(&doc.document.key);
                    if mapped_src == source_shard
                        && mapped_dst != source_shard
                        && topology.moved_pairs.contains(&(mapped_src, mapped_dst))
                    {
                        per_target_docs.entry(mapped_dst).or_default().push(doc);
                    }
                }

                for (target_shard, docs) in per_target_docs {
                    let target_id = &target_shards[target_shard];
                    let keys: Vec<String> = docs.iter().map(|d| d.document.key.clone()).collect();
                    let mut read_stage = VectorReadStage::default();
                    let target_existing = self
                        .engine
                        .read_vector_keys(principal, target_id, &keys, &mut read_stage)
                        .await?;
                    let mut upserts = Vec::new();
                    for doc in docs {
                        let matches_target = target_existing
                            .records
                            .get(&doc.document.key)
                            .is_some_and(|existing| existing.document == doc.document);
                        if !matches_target {
                            upserts.push(Mutation::Upsert {
                                document: doc.document.clone(),
                            });
                        }
                    }
                    if upserts.is_empty() {
                        continue;
                    }
                    counts.upserts = counts.upserts.saturating_add(upserts.len());
                    let min_fence_epoch =
                        override_fence_epoch.or_else(|| topology.target_write_epoch(target_shard));
                    let chunks = plan_mutation_chunks(&topology.target_record.schema, &upserts)?;
                    for (range, bytes) in chunks {
                        let chunk = upserts[range].to_vec();
                        let write_id = rebalance_batch_write_id(
                            rebalance_id,
                            stage,
                            topology.target_version,
                            topology.executor_epoch,
                            target_id,
                            &chunk,
                        )?;
                        self.write_fenced_engine(
                            principal,
                            target_id,
                            &write_id,
                            chunk,
                            Some(bytes),
                            false,
                            min_fence_epoch,
                            None,
                        )
                        .await?;
                    }
                }

                if page_len < REBALANCE_PAGE_SIZE {
                    break;
                }
                let Some(next) = next_cursor else {
                    break;
                };
                cursor = next;
            }
        }

        if sync_deletes {
            let delete_stage = format!("{stage}-del");
            for &target_shard in &topology.receiving_shards {
                let target_id = &target_shards[target_shard];
                let mut target_cut = self
                    .engine
                    .select_list_snapshot(principal, target_id)
                    .await?;
                target_cut.slot_cut = None;
                let mut cursor = String::new();
                loop {
                    let page = self
                        .engine
                        .read_vector_page(
                            principal,
                            target_id,
                            &target_cut,
                            &cursor,
                            REBALANCE_PAGE_SIZE,
                        )
                        .await?;
                    let page_len = page.len();
                    let next_cursor = page.last().map(|doc| doc.document.key.clone());

                    let mut by_source: BTreeMap<usize, Vec<String>> = BTreeMap::new();
                    for doc in page.iter() {
                        let mapped_src = topology.source_record.shard_for_key(&doc.document.key);
                        let mapped_dst = topology.target_record.shard_for_key(&doc.document.key);
                        if mapped_dst == target_shard
                            && topology.moved_pairs.contains(&(mapped_src, mapped_dst))
                        {
                            by_source
                                .entry(mapped_src)
                                .or_default()
                                .push(doc.document.key.clone());
                        }
                    }

                    let mut deletes = Vec::new();
                    for (source_shard, keys) in by_source {
                        let source_id = &target_shards[source_shard];
                        let mut read_stage = VectorReadStage::default();
                        let source_existing = self
                            .engine
                            .read_vector_keys(principal, source_id, &keys, &mut read_stage)
                            .await?;
                        for key in keys {
                            if !source_existing.records.contains_key(&key) {
                                deletes.push(Mutation::Delete { key });
                            }
                        }
                    }

                    if !deletes.is_empty() {
                        counts.deletes = counts.deletes.saturating_add(deletes.len());
                        let min_fence_epoch = override_fence_epoch
                            .or_else(|| topology.target_write_epoch(target_shard));
                        for chunk in deletes.chunks(MAX_MUTATIONS) {
                            let write_id = rebalance_batch_write_id(
                                rebalance_id,
                                &delete_stage,
                                topology.target_version,
                                topology.executor_epoch,
                                target_id,
                                chunk,
                            )?;
                            self.write_fenced_engine(
                                principal,
                                target_id,
                                &write_id,
                                chunk.to_vec(),
                                None,
                                false,
                                min_fence_epoch,
                                None,
                            )
                            .await?;
                        }
                    }

                    if page_len < REBALANCE_PAGE_SIZE {
                        break;
                    }
                    let Some(next) = next_cursor else {
                        break;
                    };
                    cursor = next;
                }
            }
        }

        Ok(counts)
    }

    async fn verify_moved_parity(
        &self,
        principal: &Principal,
        topology: &RebalanceTopology<'_>,
    ) -> Result<()> {
        let target_shards = topology.target_record.effective_shards();
        for &source_shard in &topology.donating_shards {
            let source_id = &target_shards[source_shard];
            let mut source_cut = self
                .engine
                .select_list_snapshot(principal, source_id)
                .await?;
            source_cut.slot_cut = None;
            let mut cursor = String::new();
            loop {
                let page = self
                    .engine
                    .read_vector_page(
                        principal,
                        source_id,
                        &source_cut,
                        &cursor,
                        REBALANCE_PAGE_SIZE,
                    )
                    .await?;
                let page_len = page.len();
                let next_cursor = page.last().map(|doc| doc.document.key.clone());

                let mut per_target_docs: BTreeMap<usize, Vec<&crate::model::VersionedDocument>> =
                    BTreeMap::new();
                for doc in page.iter() {
                    let mapped_src = topology.source_record.shard_for_key(&doc.document.key);
                    let mapped_dst = topology.target_record.shard_for_key(&doc.document.key);
                    if mapped_src == source_shard
                        && mapped_dst != source_shard
                        && topology.moved_pairs.contains(&(mapped_src, mapped_dst))
                    {
                        per_target_docs.entry(mapped_dst).or_default().push(doc);
                    }
                }
                for (target_shard, docs) in per_target_docs {
                    let target_id = &target_shards[target_shard];
                    let keys: Vec<String> = docs.iter().map(|d| d.document.key.clone()).collect();
                    let mut read_stage = VectorReadStage::default();
                    let target_existing = self
                        .engine
                        .read_vector_keys(principal, target_id, &keys, &mut read_stage)
                        .await?;
                    for doc in docs {
                        let matches = target_existing
                            .records
                            .get(&doc.document.key)
                            .is_some_and(|existing| existing.document == doc.document);
                        if !matches {
                            return Err(Error::Corrupt(format!(
                                "online rebalance parity mismatch copying key {} from shard {source_shard} to {target_shard}",
                                doc.document.key
                            )));
                        }
                    }
                }

                if page_len < REBALANCE_PAGE_SIZE {
                    break;
                }
                let Some(next) = next_cursor else {
                    break;
                };
                cursor = next;
            }
        }

        for &target_shard in &topology.receiving_shards {
            let target_id = &target_shards[target_shard];
            let mut target_cut = self
                .engine
                .select_list_snapshot(principal, target_id)
                .await?;
            target_cut.slot_cut = None;
            let mut cursor = String::new();
            loop {
                let page = self
                    .engine
                    .read_vector_page(
                        principal,
                        target_id,
                        &target_cut,
                        &cursor,
                        REBALANCE_PAGE_SIZE,
                    )
                    .await?;
                let page_len = page.len();
                let next_cursor = page.last().map(|doc| doc.document.key.clone());

                let mut by_source: BTreeMap<usize, Vec<String>> = BTreeMap::new();
                for doc in page.iter() {
                    let mapped_src = topology.source_record.shard_for_key(&doc.document.key);
                    let mapped_dst = topology.target_record.shard_for_key(&doc.document.key);
                    if mapped_dst == target_shard
                        && topology.moved_pairs.contains(&(mapped_src, mapped_dst))
                    {
                        by_source
                            .entry(mapped_src)
                            .or_default()
                            .push(doc.document.key.clone());
                    }
                }
                for (source_shard, keys) in by_source {
                    let source_id = &target_shards[source_shard];
                    let mut read_stage = VectorReadStage::default();
                    let source_existing = self
                        .engine
                        .read_vector_keys(principal, source_id, &keys, &mut read_stage)
                        .await?;
                    for key in keys {
                        if !source_existing.records.contains_key(&key) {
                            return Err(Error::Corrupt(format!(
                                "online rebalance parity mismatch deleting moved key {key} from target shard {target_shard}"
                            )));
                        }
                    }
                }

                if page_len < REBALANCE_PAGE_SIZE {
                    break;
                }
                let Some(next) = next_cursor else {
                    break;
                };
                cursor = next;
            }
        }
        Ok(())
    }
}
