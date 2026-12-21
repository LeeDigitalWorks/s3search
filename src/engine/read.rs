//! Snapshot loading and deadline-bounded vector query orchestration.
use super::{Engine, FilteredQueryRoute, Principal, ReadResult, SearchResult};
use crate::{
    Error, Result,
    metrics::FilteredQueryRoute as ObservedRoute,
    model::{IndexId, Snapshot},
    query::{self, Filter},
    read_trace,
    storage::query::{
        DeadlineQueryStore, VECTOR_QUERY_REQUEST_DEADLINE, check_query_deadline,
        query_deadline_error,
    },
    text::TextArchive,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock, atomic::AtomicU64},
    time::{Duration, Instant},
};

static QUERY_PHASE_TIMING: OnceLock<bool> = OnceLock::new();
const QUERY_PHASE_LOG_BURST: u64 = 5;
const QUERY_PHASE_LOG_SAMPLE_EVERY: u64 = 256;
static QUERY_PHASE_LOG_COUNT: AtomicU64 = AtomicU64::new(0);
const QUERY_DEADLINE: Duration = Duration::from_secs(30);

pub(crate) fn vector_read_deadline() -> tokio::time::Instant {
    let local = tokio::time::Instant::now() + QUERY_DEADLINE;
    VECTOR_QUERY_REQUEST_DEADLINE
        .try_with(|request| local.min(*request))
        .unwrap_or(local)
}

pub(super) struct SnapshotVectorSearch<'a> {
    pub(super) id: &'a IndexId,
    pub(super) snapshot: Snapshot,
    pub(super) vector: &'a [f32],
    pub(super) top_k: usize,
    pub(super) filter: Option<&'a Filter>,
    pub(super) api_probes: Option<usize>,
    pub(super) deadline: tokio::time::Instant,
    pub(super) allow_exact_fallback: bool,
}

pub(super) struct SnapshotSearchContext<'a> {
    pub(super) timing: &'a mut query::snapshot::MaterializationTiming,
    pub(super) scoring: &'a mut Duration,
    pub(super) search_finished: &'a mut Option<Instant>,
    pub(super) observe_metrics: bool,
}

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
enum CheckpointQueryRoute {
    Ann,
    Packed,
}

#[derive(Default)]
pub(crate) enum VectorReadStage {
    #[default]
    Admission,
    SelectSnapshot,
    Materialize,
    Search,
    ValidateSnapshot,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum EngineVectorOutcome {
    HitsOnly(SearchResult),
    Deferred {
        #[cfg(test)]
        cursor: u64,
        hits: Vec<query::snapshot::RerankedHit>,
        view: Option<query::snapshot::ProtectedView>,
        snapshot: Snapshot,
        shard_id: IndexId,
        #[cfg(test)]
        schema: crate::model::IndexSchema,
    },
    Materialized {
        result: SearchResult,
        records: Arc<BTreeMap<String, crate::model::VersionedDocument>>,
    },
}

impl EngineVectorOutcome {
    fn into_materialized_pair(
        self,
    ) -> (
        SearchResult,
        Arc<BTreeMap<String, crate::model::VersionedDocument>>,
    ) {
        match self {
            Self::HitsOnly(result) => (result, Arc::new(BTreeMap::new())),
            Self::Materialized { result, records } => (result, records),
            Self::Deferred { .. } => {
                unreachable!("non-deferred search never returns Deferred outcome")
            }
        }
    }
}

impl VectorReadStage {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Admission => "engine_admission",
            Self::SelectSnapshot => "select_snapshot",
            Self::Materialize => "materialize",
            Self::Search => "search",
            Self::ValidateSnapshot => "validate_snapshot",
        }
    }
}

pub(crate) fn query_phase_timing() -> bool {
    *QUERY_PHASE_TIMING
        .get_or_init(|| std::env::var("S3SEARCH_QUERY_PHASE_TIMING").as_deref() == Ok("1"))
}

impl Engine {
    pub(super) async fn read_observed_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<ReadResult> {
        principal.authorize(id)?;
        let _permit = self.admit()?;
        tokio::time::timeout(
            Duration::from_secs(30),
            self.with_snapshot(id, |snapshot| async move {
                let result = self.load_snapshot(id, snapshot).await?;
                self.check_index_open(id).await?;
                Ok(result)
            }),
        )
        .await
        .map_err(|_| Error::Dependency("read deadline exceeded".into()))?
    }
    pub(crate) async fn read_vector_keys(
        &self,
        principal: &Principal,
        id: &IndexId,
        keys: &[String],
        stage: &mut VectorReadStage,
    ) -> Result<query::snapshot::SnapshotRecords> {
        let observation = self.metrics.start(crate::metrics::Operation::Read);
        let result = async {
            principal.authorize(id)?;
            let _permit = self.admit()?;
            *stage = VectorReadStage::SelectSnapshot;
            let selection = read_trace::phase("selection");
            let deadline = vector_read_deadline();
            check_query_deadline(deadline)?;
            let store = DeadlineQueryStore {
                store: self.blobs.as_ref(),
                #[cfg(test)]
                posting_wait: std::time::Duration::ZERO,
                deadline,
            };
            let mut timing =
                read_trace::active().then(s3v_query::snapshot::MaterializationTiming::default);
            #[cfg(all(test, target_os = "linux"))]
            if let Some(timing) = timing.as_mut() {
                timing.replay_thread_cpu_ns = Some(read_trace::thread_cpu_ns);
            }
            let observed = timing.as_mut();
            let result = tokio::time::timeout_at(deadline, async {
                let (snapshot, _) = s3v_objstore::with_snapshot_pending_wait(
                    self.snapshot_pending_wait,
                    self.select_query_snapshot_admitted(
                        principal,
                        id,
                        super::ReadConsistency::Strong,
                    ),
                )
                .await?;
                drop(selection);
                read_trace::selected(&snapshot);
                s3v_query::snapshot::with_materialized_read_cpu_wait(
                    self.materialized_read_cpu_wait,
                    async move {
                        let _execution = read_trace::phase("execution");
                        *stage = VectorReadStage::Materialize;
                        let result = query::snapshot::materialize_vector_keys(
                            &store,
                            id,
                            snapshot,
                            self.cpu.clone(),
                            keys,
                            self.checkpoint_cache.as_ref(),
                            &self.decoded_wal_batch_budget,
                            observed,
                        )
                        .await?;
                        *stage = VectorReadStage::ValidateSnapshot;
                        Ok::<_, Error>(result)
                    },
                )
                .await
            })
            .await;
            if let Some(timing) = timing {
                read_trace::materialization(&timing);
            }
            let result = result.map_err(|_| query_deadline_error())??;
            check_query_deadline(deadline)?;
            Ok(result)
        }
        .await;
        observation.finish(&result);
        result
    }

    pub(super) fn deadline_query_store(
        &self,
        deadline: tokio::time::Instant,
    ) -> DeadlineQueryStore<'_> {
        DeadlineQueryStore {
            store: self.blobs.as_ref(),
            #[cfg(test)]
            posting_wait: self.posting_pending_wait,
            deadline,
        }
    }

    #[cfg(feature = "lexical-search")]
    pub(super) async fn materialize_keys_on_snapshot(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        keys: &[String],
    ) -> Result<BTreeMap<String, crate::model::VersionedDocument>> {
        if keys.is_empty() {
            return Ok(BTreeMap::new());
        }
        let deadline = vector_read_deadline();
        check_query_deadline(deadline)?;
        let store = self.deadline_query_store(deadline);
        let result = tokio::time::timeout_at(
            deadline,
            query::snapshot::materialize_vector_keys(
                &store,
                id,
                snapshot,
                self.cpu.clone(),
                keys,
                self.checkpoint_cache.as_ref(),
                &self.decoded_wal_batch_budget,
                None,
            ),
        )
        .await
        .map_err(|_| query_deadline_error())??;
        check_query_deadline(deadline)?;
        Ok(result.records)
    }

    pub(crate) async fn select_list_snapshot(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<Snapshot> {
        principal.authorize(id)?;
        let _permit = self.admit()?;
        tokio::time::timeout(QUERY_DEADLINE, self.metadata.snapshot(id))
            .await
            .map_err(|_| Error::Dependency("list snapshot deadline exceeded".into()))?
    }

    pub(crate) async fn read_vector_page(
        &self,
        principal: &Principal,
        id: &IndexId,
        cut: &Snapshot,
        after: &str,
        limit: usize,
    ) -> Result<crate::query::snapshot::MaterializedVectorPage> {
        let observation = self.metrics.start(crate::metrics::Operation::Read);
        let result = async {
            principal.authorize(id)?;
            let _permit = self.admit()?;
            tokio::time::timeout(
                QUERY_DEADLINE,
                query::snapshot::materialize_vector_page(
                    self.blobs.as_ref(),
                    id,
                    cut.clone(),
                    self.checkpoint_cache.as_ref(),
                    &self.decoded_wal_batch_budget,
                    after,
                    limit,
                ),
            )
            .await
            .map_err(|_| Error::Dependency("page read deadline exceeded".into()))?
        }
        .await;
        observation.finish(&result);
        result
    }

    pub(super) async fn load_snapshot(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
    ) -> Result<ReadResult> {
        Ok(self.load_snapshot_with_text(id, snapshot).await?.0)
    }

    pub(super) async fn load_checkpoint_input(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        changed: &mut BTreeSet<String>,
    ) -> Result<ReadResult> {
        if !self.reuse_checkpoint_pages {
            let (result, _) = query::snapshot::materialize_original_snapshot(
                self.blobs.as_ref(),
                id,
                snapshot,
                self.background_cpu.clone(),
                &self.decoded_wal_batch_budget,
            )
            .await?;
            return Ok(ReadResult {
                cursor: result.cursor,
                records: result.records,
            });
        }
        let input = query::snapshot::materialize_checkpoint_input(
            self.blobs.as_ref(),
            id,
            snapshot,
            self.background_cpu.clone(),
            changed,
            &self.decoded_wal_batch_budget,
        )
        .await?;
        Ok(ReadResult {
            cursor: input.cursor,
            records: input.records,
        })
    }
    pub(super) async fn load_snapshot_with_text(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
    ) -> Result<(ReadResult, Option<TextArchive>)> {
        let (result, archive) = query::snapshot::materialize_original_snapshot(
            self.blobs.as_ref(),
            id,
            snapshot,
            self.cpu.clone(),
            &self.decoded_wal_batch_budget,
        )
        .await?;
        Ok((
            ReadResult {
                cursor: result.cursor,
                records: result.records,
            },
            archive,
        ))
    }

    #[cfg(feature = "lexical-search")]
    pub(super) async fn load_checkpoint_base_with_text(
        &self,
        id: &IndexId,
        schema: crate::model::IndexSchema,
        manifest: crate::model::ManifestRef,
    ) -> Result<(ReadResult, Option<TextArchive>)> {
        let base_snapshot = Snapshot {
            wal_floor: manifest.indexed_through,
            cursor: manifest.indexed_through,
            manifest: Some(manifest),
            slot_cut: None,
            wal: Vec::new(),
            schema,
        };
        self.load_snapshot_with_text(id, base_snapshot).await
    }

    #[cfg(feature = "lexical-search")]
    pub(super) async fn load_wal_tail_overlay(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
    ) -> Result<(
        BTreeSet<String>,
        BTreeMap<String, crate::model::VersionedDocument>,
    )> {
        let wal_budget = &self.decoded_wal_batch_budget;
        #[cfg(test)]
        let wal_budget = self.query_wal_batch_budget.as_ref().unwrap_or(wal_budget);
        query::snapshot::checkpoint_tail(self.blobs.as_ref(), id, snapshot, wal_budget).await
    }

    pub(crate) async fn query_vector_documents_on_snapshot(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        stage: &mut VectorReadStage,
    ) -> Result<(
        SearchResult,
        Arc<BTreeMap<String, crate::model::VersionedDocument>>,
    )> {
        let deadline = vector_read_deadline();
        self.query_vector_documents_on_snapshot_with_mode(
            id, snapshot, vector, top_k, filter, deadline, stage, false,
        )
        .await
        .map(EngineVectorOutcome::into_materialized_pair)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn query_vector_documents_deferred_on_snapshot(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        deadline: Option<tokio::time::Instant>,
        stage: &mut VectorReadStage,
    ) -> Result<EngineVectorOutcome> {
        let deadline = deadline.unwrap_or_else(vector_read_deadline);
        self.query_vector_documents_on_snapshot_with_mode(
            id, snapshot, vector, top_k, filter, deadline, stage, true,
        )
        .await
    }

    #[cfg(test)]
    pub(crate) async fn materialize_deferred_shard_winners(
        &self,
        shard_id: &IndexId,
        snapshot: &Snapshot,
        view: Option<&dyn query::snapshot::ProtectedCheckpointView>,
        winners: &[query::snapshot::RerankedHit],
        deadline: tokio::time::Instant,
    ) -> Result<Arc<BTreeMap<String, crate::model::VersionedDocument>>> {
        self.materialize_deferred_shard_winners_with_page_budget(
            shard_id, snapshot, view, winners, deadline, None, None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn materialize_deferred_shard_winners_with_page_budget(
        &self,
        shard_id: &IndexId,
        snapshot: &Snapshot,
        view: Option<&dyn query::snapshot::ProtectedCheckpointView>,
        winners: &[query::snapshot::RerankedHit],
        deadline: tokio::time::Instant,
        page_budget: Option<&Arc<tokio::sync::Semaphore>>,
        page_stats: Option<&query::snapshot::StageBPageStats>,
    ) -> Result<Arc<BTreeMap<String, crate::model::VersionedDocument>>> {
        check_query_deadline(deadline)?;
        let _ = shard_id;
        if winners.is_empty() {
            return Ok(Arc::new(BTreeMap::new()));
        }
        let query_store = self.deadline_query_store(deadline);
        let records = tokio::time::timeout_at(
            deadline,
            query::snapshot::materialize_reranked_hits_with_page_budget(
                winners,
                view,
                Some(&query_store),
                &snapshot.schema,
                snapshot.cursor,
                &self.compact_workspace_budget,
                page_budget,
                page_stats,
            ),
        )
        .await
        .map_err(|_| query_deadline_error())??;
        check_query_deadline(deadline)?;
        Ok(records)
    }

    #[allow(clippy::too_many_arguments)]
    async fn query_vector_documents_on_snapshot_with_mode(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        deadline: tokio::time::Instant,
        stage: &mut VectorReadStage,
        deferred: bool,
    ) -> Result<EngineVectorOutcome> {
        let observation = self.metrics.start(crate::metrics::Operation::Search);
        *stage = VectorReadStage::Search;
        if let Err(err) = check_query_deadline(deadline) {
            let result: Result<EngineVectorOutcome> = Err(err);
            observation.finish(&result);
            return result;
        }
        let query_store = self.deadline_query_store(deadline);
        let api_probes = Some(self.centroid_probes.min(self.scaled_centroid_probe_cap));
        let mut timing = query::snapshot::MaterializationTiming::default();
        let mut scoring = Duration::ZERO;
        let mut search_finished = None;
        let result = tokio::time::timeout_at(
            deadline,
            s3v_query::snapshot::with_cpu_queue_delay_ewma(
                Arc::clone(&self.queue_delay_ewma),
                s3v_query::snapshot::with_materialized_read_cpu_wait(
                    self.materialized_read_cpu_wait,
                    async {
                        let mut ctx = SnapshotSearchContext {
                            timing: &mut timing,
                            scoring: &mut scoring,
                            search_finished: &mut search_finished,
                            observe_metrics: true,
                        };
                        self.search_documents_on_snapshot_with_mode(
                            SnapshotVectorSearch {
                                id,
                                snapshot,
                                vector,
                                top_k,
                                filter,
                                api_probes,
                                deadline,
                                allow_exact_fallback: true,
                            },
                            &query_store,
                            &mut ctx,
                            deferred,
                        )
                        .await
                        .map(|result| {
                            result.expect("allow_exact_fallback=true always returns a result")
                        })
                    },
                ),
            ),
        )
        .await;
        if !matches!(&result, Ok(Ok(_))) && search_finished.is_some() {
            *stage = VectorReadStage::ValidateSnapshot;
        }
        let result = result
            .map_err(|_| query_deadline_error())
            .and_then(|inner| inner)
            .and_then(|outcome| {
                check_query_deadline(deadline)?;
                Ok(outcome)
            });
        observation.finish(&result);
        result
    }

    pub(super) async fn search_observed_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<SearchResult> {
        self.search_documents_inner(principal, id, vector, top_k, filter, None)
            .await
            .map(|(result, _)| result)
    }
    pub(super) async fn search_documents_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        api: Option<(usize, &mut VectorReadStage)>,
    ) -> Result<(
        SearchResult,
        Arc<BTreeMap<String, crate::model::VersionedDocument>>,
    )> {
        self.search_documents_inner_with_mode(
            principal,
            id,
            vector,
            top_k,
            filter,
            api,
            vector_read_deadline(),
            false,
        )
        .await
        .map(EngineVectorOutcome::into_materialized_pair)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn search_documents_deferred_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        api: (usize, &mut VectorReadStage),
        deadline: Option<tokio::time::Instant>,
    ) -> Result<EngineVectorOutcome> {
        self.search_documents_inner_with_mode(
            principal,
            id,
            vector,
            top_k,
            filter,
            Some(api),
            deadline.unwrap_or_else(vector_read_deadline),
            true,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_documents_inner_with_mode(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        api: Option<(usize, &mut VectorReadStage)>,
        deadline: tokio::time::Instant,
        deferred: bool,
    ) -> Result<EngineVectorOutcome> {
        let query_store = self.deadline_query_store(deadline);
        let (api_probes, api_stage) = api.unzip();
        async {
            check_query_deadline(deadline)?;
            principal.authorize(id)?;
            let _permit = self.admit()?;
            let profile = query_phase_timing();
            let trace = read_trace::active();
            let selection = read_trace::phase("selection");
            let started = Instant::now();
            let mut timing = query::snapshot::MaterializationTiming {
                trace_posting_cpu_refusal: trace
                    && s3v_query::snapshot::checkpoint_cpu_trace::enabled(),
                ..Default::default()
            };
            let mut selected_at = None;
            let mut scoring = Duration::ZERO;
            let mut search_finished = None;
            let result = tokio::time::timeout_at(deadline, async {
                let snapshot = if api_stage.is_some() {
                    let (snapshot, _) = s3v_objstore::with_snapshot_pending_wait(
                        self.snapshot_pending_wait,
                        self.select_query_snapshot_admitted(
                            principal,
                            id,
                            super::ReadConsistency::Strong,
                        ),
                    )
                    .await?;
                    snapshot
                } else {
                    s3v_objstore::with_snapshot_pending_wait(
                        self.snapshot_pending_wait,
                        self.metadata.snapshot(id),
                    )
                    .await?
                };
                drop(selection);
                read_trace::selected(&snapshot);
                self.metrics.observe_query_wal_batches(snapshot.wal.len());
                selected_at = Some(Instant::now());
                s3v_query::snapshot::with_cpu_queue_delay_ewma(
                    Arc::clone(&self.queue_delay_ewma),
                    s3v_query::snapshot::with_materialized_read_cpu_wait(
                        self.materialized_read_cpu_wait,
                        async {
                            let mut ctx = SnapshotSearchContext {
                                timing: &mut timing,
                                scoring: &mut scoring,
                                search_finished: &mut search_finished,
                                observe_metrics: true,
                            };
                            self.search_documents_on_snapshot_with_mode(
                                SnapshotVectorSearch {
                                    id,
                                    snapshot,
                                    vector,
                                    top_k,
                                    filter,
                                    api_probes,
                                    deadline,
                                    allow_exact_fallback: true,
                                },
                                &query_store,
                                &mut ctx,
                                deferred,
                            )
                            .await
                            .map(|result| {
                                result.expect("allow_exact_fallback=true always returns a result")
                            })
                        },
                    ),
                )
                .await
            })
            .await;
            if trace {
                if timing.ann_replay_cache_hit {
                    read_trace::event("ann_replay_cache_hit");
                }
                read_trace::materialization(&timing);
                read_trace::observe("scoring", scoring);
                if let Some(search_finished) = search_finished {
                    read_trace::observe("finalization", search_finished.elapsed());
                }
            }
            if !matches!(&result, Ok(Ok(_)))
                && let Some(stage) = api_stage
            {
                *stage = if search_finished.is_some() {
                    VectorReadStage::ValidateSnapshot
                } else if selected_at.is_some() {
                    VectorReadStage::Search
                } else {
                    VectorReadStage::SelectSnapshot
                };
            }
            let result = result.map_err(|_| query_deadline_error())?;
            check_query_deadline(deadline)?;
            if let (Ok(_), Some(search_finished), Some(selected_at)) =
                (&result, search_finished, selected_at)
            {
                self.metrics.observe_search_phases(
                    selected_at.duration_since(started),
                    search_finished.duration_since(selected_at),
                    search_finished.elapsed(),
                );
            }
            if let (true, Ok(_), Some(search_finished), Some(selected_at)) =
                (profile, &result, search_finished, selected_at)
                && crate::diag::sample_burst_log(
                    &QUERY_PHASE_LOG_COUNT,
                    QUERY_PHASE_LOG_BURST,
                    QUERY_PHASE_LOG_SAMPLE_EVERY,
                )
                .is_some()
            {
                let line = format!(
                    "query_phase_us {} {} {} {} {} {} {} {}",
                    selected_at.duration_since(started).as_micros(),
                    timing.checkpoint_load.as_micros(),
                    timing.object_reads.as_micros(),
                    timing.wal_decode.as_micros(),
                    timing.replay.as_micros(),
                    scoring.as_micros(),
                    search_finished.elapsed().as_micros(),
                    started.elapsed().as_micros(),
                );
                crate::diag::emit_stderr_async(line);
            }
            if selected_at.is_none()
                && result.is_err()
                && let Some(observation) = self.metrics.filtered_query(filter.is_some())
            {
                observation.finish(&result);
            }
            result
        }
        .await
    }

    #[cfg(feature = "lexical-search")]
    pub(super) async fn search_documents_on_snapshot(
        &self,
        request: SnapshotVectorSearch<'_>,
        blobs: &DeadlineQueryStore<'_>,
        ctx: &mut SnapshotSearchContext<'_>,
    ) -> Result<
        Option<(
            SearchResult,
            Arc<BTreeMap<String, crate::model::VersionedDocument>>,
        )>,
    > {
        self.search_documents_on_snapshot_with_mode(request, blobs, ctx, false)
            .await
            .map(|opt| opt.map(EngineVectorOutcome::into_materialized_pair))
    }

    fn record_default_route_for_explain(route: CheckpointQueryRoute, filtered: bool) {
        let (decision, reason) = match (route, filtered) {
            (CheckpointQueryRoute::Ann, false) => (
                s3v_query::snapshot::QueryRouteDecision::UnfilteredAnn,
                s3v_query::snapshot::QueryRouteChoiceReason::Unfiltered,
            ),
            (CheckpointQueryRoute::Ann, true) => (
                s3v_query::snapshot::QueryRouteDecision::FilteredAnn,
                s3v_query::snapshot::QueryRouteChoiceReason::MissingStatsFallback,
            ),
            (CheckpointQueryRoute::Packed, _) => (
                s3v_query::snapshot::QueryRouteDecision::PackedExact,
                s3v_query::snapshot::QueryRouteChoiceReason::MissingStatsFallback,
            ),
        };
        s3v_query::snapshot::explain::record_route_default(decision, reason);
    }

    async fn search_documents_on_snapshot_with_mode(
        &self,
        request: SnapshotVectorSearch<'_>,
        blobs: &DeadlineQueryStore<'_>,
        ctx: &mut SnapshotSearchContext<'_>,
        deferred: bool,
    ) -> Result<Option<EngineVectorOutcome>> {
        let SnapshotVectorSearch {
            id,
            snapshot,
            vector,
            top_k,
            filter,
            api_probes,
            deadline,
            allow_exact_fallback,
        } = request;
        let wal_budget = &self.decoded_wal_batch_budget;
        #[cfg(test)]
        let wal_budget = self.query_wal_batch_budget.as_ref().unwrap_or(wal_budget);
        let time_search = query_phase_timing() || read_trace::active();
        let _execution = read_trace::phase("execution");
        let schema = snapshot.schema.clone();
        let mut observation = ctx
            .observe_metrics
            .then(|| self.metrics.filtered_query(filter.is_some()))
            .flatten();
        let result = async {
            // Validate query and filter before downloading any payloads.
            query::exact_search(&schema, &BTreeMap::new(), vector, top_k, filter)?;
            let cursor = snapshot.cursor;
            let probes = api_probes.unwrap_or_default();
            let mode = if !allow_exact_fallback {
                FilteredQueryRoute::AnnFirst
            } else {
                api_probes.map_or(FilteredQueryRoute::AnnFirst, |_| self.filtered_query_route)
            };
            let ann_cache = self.checkpoint_cache.as_ref().filter(|_| probes > 0);
            let packed =
                allow_exact_fallback && api_probes.is_some() && self.vector_only_checkpoints;
            let ann_request = query::CentroidQuery {
                vector,
                top_k,
                probes,
                filter,
            };
            let plan = if mode == FilteredQueryRoute::Planner
                && packed
                && filter.is_some()
                && let Some(cache) = ann_cache
            {
                let plan = s3v_query::snapshot::with_hierarchical_l0_probes(
                    self.hierarchical_l0_probes,
                    query::snapshot::plan_filtered_query(
                        blobs,
                        id,
                        &snapshot,
                        cache,
                        ann_request,
                        observation.as_ref().map(|observation| observation.work()),
                    ),
                )
                .await?;
                if let Some(observation) = observation.as_mut() {
                    observation.set_estimates(&plan);
                }
                Some(plan)
            } else {
                None
            };
            use CheckpointQueryRoute::{Ann, Packed};
            let active_override = self
                .filtered_plan_override
                .or_else(s3v_query::snapshot::active_filtered_plan_override);
            let routes = match (mode, active_override) {
                (FilteredQueryRoute::Exact, _) => [Some(Packed), None],
                (FilteredQueryRoute::Ann, _) => [ann_cache.map(|_| Ann), None],
                (
                    FilteredQueryRoute::Planner,
                    Some(s3v_query::snapshot::FilteredPlanOverride::ForceExact),
                ) => [Some(Packed), ann_cache.map(|_| Ann)],
                (
                    FilteredQueryRoute::Planner,
                    Some(s3v_query::snapshot::FilteredPlanOverride::ForceAnn),
                ) => [ann_cache.map(|_| Ann), packed.then_some(Packed)],
                (FilteredQueryRoute::Planner, None)
                    if plan.as_ref().is_some_and(|plan| plan.prefer_packed()) =>
                {
                    [Some(Packed), ann_cache.map(|_| Ann)]
                }
                _ => [ann_cache.map(|_| Ann), packed.then_some(Packed)],
            };
            for route in routes.into_iter().flatten() {
                check_query_deadline(deadline)?;
                read_trace::event(match route {
                    Ann => "ann",
                    Packed => "packed_exact",
                });
                if let Some(observation) = observation.as_mut() {
                    observation.set_route(match route {
                        Ann => ObservedRoute::FixedAnn,
                        Packed => ObservedRoute::PackedExact,
                    });
                }
                let work = observation.as_ref().map(|observation| observation.work());
                let outcome = match route {
                    Ann if deferred => {
                        let deferred_search = s3v_query::snapshot::with_hierarchical_l0_probes(
                            self.hierarchical_l0_probes,
                            query::snapshot::search_centroid_snapshot_planned_deferred(
                                blobs,
                                id,
                                snapshot.clone(),
                                ann_cache.expect("ANN route requires cache and probes"),
                                wal_budget,
                                self.cpu.clone(),
                                &self.compact_workspace_budget,
                                self.compact_rerank,
                                ann_request,
                                plan.as_ref(),
                                work,
                                time_search.then_some(&mut *ctx.timing),
                            ),
                        )
                        .await?;
                        deferred_search.map(|found| match found.output {
                            query::snapshot::SearchOutput::HitsOnly(hits) => {
                                EngineVectorOutcome::HitsOnly(SearchResult { cursor, hits })
                            }
                            query::snapshot::SearchOutput::Deferred(hits) => {
                                EngineVectorOutcome::Deferred {
                                    #[cfg(test)]
                                    cursor: found.cursor,
                                    hits,
                                    view: found.view,
                                    snapshot: snapshot.clone(),
                                    shard_id: id.clone(),
                                    #[cfg(test)]
                                    schema: found.schema,
                                }
                            }
                            query::snapshot::SearchOutput::Materialized { hits, records } => {
                                EngineVectorOutcome::Materialized {
                                    result: SearchResult { cursor, hits },
                                    records,
                                }
                            }
                        })
                    }
                    Ann => s3v_query::snapshot::with_hierarchical_l0_probes(
                        self.hierarchical_l0_probes,
                        query::snapshot::search_centroid_snapshot_planned(
                            blobs,
                            id,
                            snapshot.clone(),
                            ann_cache.expect("ANN route requires cache and probes"),
                            wal_budget,
                            self.cpu.clone(),
                            &self.compact_workspace_budget,
                            self.compact_rerank,
                            ann_request,
                            plan.as_ref(),
                            work,
                            time_search.then_some(&mut *ctx.timing),
                        ),
                    )
                    .await?
                    .map(|(hits, records)| EngineVectorOutcome::Materialized {
                        result: SearchResult { cursor, hits },
                        records,
                    }),
                    Packed => query::snapshot::search_packed_snapshot_planned(
                        blobs,
                        id,
                        snapshot.clone(),
                        self.checkpoint_cache.as_ref(),
                        wal_budget,
                        self.cpu.clone(),
                        query::VectorQuery {
                            vector,
                            top_k,
                            filter,
                        },
                        time_search.then_some(&mut *ctx.timing),
                        plan.as_ref(),
                        work,
                    )
                    .await?
                    .map(|(hits, records)| {
                        if query::snapshot::skip_matched_records() {
                            EngineVectorOutcome::HitsOnly(SearchResult { cursor, hits })
                        } else {
                            EngineVectorOutcome::Materialized {
                                result: SearchResult { cursor, hits },
                                records,
                            }
                        }
                    }),
                };
                if let Some(outcome) = outcome {
                    if plan.is_none() && s3v_query::snapshot::explain::is_active() {
                        Self::record_default_route_for_explain(route, filter.is_some());
                    }
                    if time_search {
                        *ctx.scoring = ctx.timing.scoring;
                    }
                    *ctx.search_finished = Some(Instant::now());
                    return Ok(Some(outcome));
                }
            }
            if !allow_exact_fallback {
                return Ok(None);
            }
            match mode {
                FilteredQueryRoute::Exact => {
                    return Err(Error::Invalid(
                        "packed exact query route unavailable".into(),
                    ));
                }
                FilteredQueryRoute::Ann => {
                    return Err(Error::Invalid("fixed ANN query route unavailable".into()));
                }
                _ => {}
            }
            if let Some(observation) = observation.as_mut() {
                observation.set_route(ObservedRoute::MaterializedExact);
            }
            read_trace::event("materialized_exact");
            let (_, records) = query::snapshot::materialize_vector_snapshot_observed(
                blobs,
                id,
                snapshot,
                self.cpu.clone(),
                self.checkpoint_cache.as_ref(),
                wal_budget,
                time_search.then_some(&mut *ctx.timing),
                observation.as_ref().map(|observation| observation.work()),
            )
            .await?;
            let vector = vector.to_vec();
            let filter = filter.cloned();
            check_query_deadline(deadline)?;
            let skip_matched = query::snapshot::skip_matched_records();
            let scoring_started = time_search.then(Instant::now);
            let cpu = s3v_query::snapshot::materialized_read_cpu_permit(
                self.cpu.clone(),
                time_search.then_some(&mut *ctx.timing),
                "exact_scoring",
            )
            .await?;
            let ownership = query::snapshot::current_shard_key_ownership();
            // Blocking CPU work keeps its permit and TrackedArc allocation guard until scoring ends.
            let (scored_rows, hits, matched_records) = tokio::task::spawn_blocking(move || {
                let _permit = cpu;
                query::snapshot::with_shard_key_ownership_sync(ownership, || {
                    let (count, hits) = s3v_query::score_records_with_count(
                        &schema,
                        records.iter(),
                        &vector,
                        top_k,
                        filter.as_ref(),
                    )?;
                    let matched_records = if skip_matched {
                        BTreeMap::new()
                    } else {
                        hits.iter()
                            .filter_map(|hit| records.get_key_value(&hit.key))
                            .map(|(key, record)| (key.clone(), record.clone()))
                            .collect::<BTreeMap<_, _>>()
                    };
                    Ok::<_, Error>((count as u64, hits, matched_records))
                })
            })
            .await
            .map_err(|_| Error::Dependency("query worker failed".into()))??;
            s3v_query::snapshot::explain::record_scored_rows(scored_rows);
            if let Some(scoring_started) = scoring_started {
                *ctx.scoring = scoring_started.elapsed();
            }
            *ctx.search_finished = Some(Instant::now());
            if skip_matched {
                Ok(Some(EngineVectorOutcome::HitsOnly(SearchResult {
                    cursor,
                    hits,
                })))
            } else {
                Ok(Some(EngineVectorOutcome::Materialized {
                    result: SearchResult { cursor, hits },
                    records: Arc::new(matched_records),
                }))
            }
        }
        .await;
        if let Some(observation) = observation {
            observation.finish(&result);
        }
        result
    }

    /// Collects resident, fresh, zero-I/O shard summary inputs for building or
    /// refreshing a [`crate::checkpoint::GroupDirectory`].
    ///
    /// Captures matching `eventual_snapshot_cache` entries under a single short
    /// read lock and immediately releases the lock before peeking
    /// `checkpoint_cache.shard_filter_summaries` off-lock. Missing, stale,
    /// manifest-less, non-packed, WAL-dirty, or incomplete shards are omitted so
    /// their groups remain `complete = false` (fail-closed).
    #[cfg(test)]
    pub(crate) fn collect_resident_group_directory_members(
        &self,
        shards: &[IndexId],
        max_staleness_ms: u64,
    ) -> Vec<crate::checkpoint::MemberShardSummaryInput> {
        self.collect_resident_group_directory_members_with_proof(shards, max_staleness_ms, None)
    }

    /// Variant of [`Self::collect_resident_group_directory_members`] that also
    /// accepts an expired resident snapshot when its actual member cut returns
    /// `VerifiedUnchanged` against a still-fresh matching `freshness_proof`.
    /// Never mutates original `fetched_at` timestamps or issues remote GETs.
    pub(crate) fn collect_resident_group_directory_members_with_proof(
        &self,
        shards: &[IndexId],
        max_staleness_ms: u64,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
    ) -> Vec<crate::checkpoint::MemberShardSummaryInput> {
        use crate::metrics::GroupDirectoryMemberCollectOutcome as CollectOutcome;
        if !self.ram_cache_enabled || shards.is_empty() {
            return Vec::new();
        }
        let Some(checkpoint_cache) = self.checkpoint_cache.as_ref() else {
            return Vec::new();
        };
        let max_age = Duration::from_millis(max_staleness_ms);
        let mut collect_counts = [0u64; CollectOutcome::ALL.len()];
        let collected: Vec<(u16, Arc<Snapshot>)> = {
            let cache = self.eventual_snapshot_cache.read();
            let now = Instant::now();
            let proof_fresh = freshness_proof.filter(|p| {
                now.saturating_duration_since(p.verified_at) <= max_age
                    && p.binding.shard_count == shards.len()
            });
            let mut entries = Vec::with_capacity(shards.len());
            for (idx, id) in shards.iter().enumerate() {
                let Ok(shard) = u16::try_from(idx) else {
                    break;
                };
                let Some((fetched_at, snapshot)) = cache.peek(id) else {
                    collect_counts[CollectOutcome::MissingSnapshot as usize] += 1;
                    continue;
                };
                if now.saturating_duration_since(*fetched_at) <= max_age {
                    entries.push((shard, Arc::clone(&snapshot.0)));
                } else if let Some(proof) = proof_fresh
                    && proof.binding.tenant == id.tenant
                    && idx < proof.binding.shard_count
                {
                    let Some(cut) = super::snapshots::snapshot_member_cut(&snapshot.0) else {
                        collect_counts[CollectOutcome::MissingManifest as usize] += 1;
                        continue;
                    };
                    if proof.bitmap.verify_member_unchanged(
                        &proof.binding,
                        proof.epoch,
                        idx,
                        Some(cut),
                    ) == crate::checkpoint::snapshot_freshness::FreshnessVerdict::VerifiedUnchanged
                    {
                        entries.push((shard, Arc::clone(&snapshot.0)));
                    } else {
                        collect_counts[CollectOutcome::StaleWithoutProof as usize] += 1;
                    }
                } else {
                    collect_counts[CollectOutcome::StaleWithoutProof as usize] += 1;
                }
            }
            entries
        };
        let mut members = Vec::with_capacity(collected.len());
        for (shard, snapshot) in collected {
            let Some(manifest) = snapshot.manifest.as_ref() else {
                collect_counts[CollectOutcome::MissingManifest as usize] += 1;
                continue;
            };
            let watermark = manifest.indexed_through;
            let has_newer_wal = snapshot.cursor > watermark
                || snapshot
                    .wal
                    .iter()
                    .any(|entry| entry.token.last_sequence > watermark);
            if has_newer_wal {
                collect_counts[CollectOutcome::NewerWal as usize] += 1;
                continue;
            }
            let shard_id = &shards[usize::from(shard)];
            let Some((page_filter, filter_hints, has_delta_overlay)) =
                checkpoint_cache.peek_resident_shard_filter_summary(shard_id, &snapshot)
            else {
                collect_counts[CollectOutcome::MissingResidentSummary as usize] += 1;
                continue;
            };
            if has_delta_overlay {
                collect_counts[CollectOutcome::DeltaOverlay as usize] += 1;
                members.push(crate::checkpoint::MemberShardSummaryInput {
                    shard,
                    generation: manifest.generation,
                    covered_wal_position: watermark,
                    has_delta_overlay: true,
                    page_filter: None,
                    filter_hints: None,
                });
                continue;
            }
            let (page_filter, filter_hints) = match (page_filter, filter_hints) {
                (Some(pf), Some(fh)) => {
                    if !fh.is_valid() || fh.fields_truncated {
                        collect_counts[CollectOutcome::InvalidOrTruncatedHints as usize] += 1;
                        (pf, None)
                    } else {
                        collect_counts[CollectOutcome::CompleteMember as usize] += 1;
                        (pf, Some(fh))
                    }
                }
                (Some(pf), None) => {
                    collect_counts[CollectOutcome::PageFilterOnly as usize] += 1;
                    (pf, None)
                }
                (None, Some(_)) => {
                    collect_counts[CollectOutcome::MissingPageFilter as usize] += 1;
                    continue;
                }
                (None, None) => {
                    collect_counts[CollectOutcome::MissingBothSummaries as usize] += 1;
                    continue;
                }
            };
            members.push(crate::checkpoint::MemberShardSummaryInput {
                shard,
                generation: manifest.generation,
                covered_wal_position: watermark,
                has_delta_overlay: false,
                page_filter: Some(page_filter),
                filter_hints,
            });
        }
        for outcome in CollectOutcome::ALL {
            self.metrics
                .observe_group_directory_member_collect(outcome, collect_counts[outcome as usize]);
        }
        members
    }

    /// Returns `true` when every shard in `group` is still resident in
    /// `eventual_snapshot_cache` with the exact `(generation, covered_wal_position)`
    /// recorded by `group`. Used only to skip redundant background upgrade retries
    /// on groups already known to be unmergeable for those exact cuts.
    pub(crate) fn group_member_cuts_unchanged(
        &self,
        shards: &[IndexId],
        group: &crate::checkpoint::GroupSummary,
    ) -> bool {
        if group.shards.len() != group.shard_generations.len()
            || group.shards.len() != group.covered_wal_positions.len()
        {
            return false;
        }
        let cache = self.eventual_snapshot_cache.read();
        for (pos, &ord) in group.shards.iter().enumerate() {
            let Some(id) = shards.get(usize::from(ord)) else {
                return false;
            };
            let Some((_, snapshot)) = cache.peek(id) else {
                return false;
            };
            let cut = super::snapshots::snapshot_member_cut(&snapshot.0);
            if !crate::checkpoint::check_member_cut(
                cut,
                group.shard_generations[pos],
                group.covered_wal_positions[pos],
            ) {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod strong_read_coalescing_tests {
    use super::*;
    use crate::{
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct CoalesceProbeMetadata {
        inner: MemoryMetadata,
        calls: AtomicUsize,
        gate_call: AtomicUsize,
        entered: Notify,
        release: Notify,
    }

    impl CoalesceProbeMetadata {
        fn new() -> Self {
            Self {
                inner: MemoryMetadata::default(),
                calls: AtomicUsize::new(0),
                gate_call: AtomicUsize::new(0),
                entered: Notify::new(),
                release: Notify::new(),
            }
        }
    }

    #[async_trait::async_trait]
    impl crate::metadata::Metadata for CoalesceProbeMetadata {
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(
            &self,
            id: &IndexId,
            owner: &str,
        ) -> Result<crate::model::WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<crate::model::CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(
            &self,
            request: crate::metadata::CommitRequest<'_>,
        ) -> Result<crate::model::CommitToken> {
            self.inner.commit(request).await
        }
        async fn retire_resource(&self, id: &IndexId) -> Result<crate::model::ResourceRetirement> {
            self.inner.retire_resource(id).await
        }
        async fn resource_retirement(
            &self,
            id: &IndexId,
        ) -> Result<Option<crate::model::ResourceRetirement>> {
            self.inner.resource_retirement(id).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let snap = self.inner.snapshot(id).await;
            if call == self.gate_call.load(Ordering::SeqCst) {
                let released = self.release.notified();
                tokio::pin!(released);
                released.as_mut().enable();
                self.entered.notify_one();
                released.await;
            }
            snap
        }
    }

    #[tokio::test]
    async fn read_vector_keys_and_search_documents_coalesce_strong_snapshots() {
        let metadata = Arc::new(CoalesceProbeMetadata::new());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Arc::new(Engine::new(metadata.clone(), blobs));
        let principal = Principal::local("tenant-coalesce".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-coalesce".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "writer")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &id,
                &writer,
                "seed",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "k1".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();

        // Gate wave-1 snapshot fetch while two additional GetVectors callers queue into wave 2.
        metadata.gate_call.store(1, Ordering::SeqCst);
        let entered = metadata.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();

        let g1 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                let mut stage = VectorReadStage::default();
                engine
                    .read_vector_keys(&principal, &id, &["k1".into()], &mut stage)
                    .await
            }
        });
        entered.await;

        let g2 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                let mut stage = VectorReadStage::default();
                engine
                    .read_vector_keys(&principal, &id, &["k1".into()], &mut stage)
                    .await
            }
        });
        let g3 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                let mut stage = VectorReadStage::default();
                engine
                    .read_vector_keys(&principal, &id, &["k1".into()], &mut stage)
                    .await
            }
        });
        while engine.strong_snapshot_coalescer.pending_waiters(&id) < 2 {
            tokio::task::yield_now().await;
        }
        metadata.release.notify_one();
        assert_eq!(g1.await.unwrap().unwrap().records.len(), 1);
        assert_eq!(g2.await.unwrap().unwrap().records.len(), 1);
        assert_eq!(g3.await.unwrap().unwrap().records.len(), 1);
        // 3 concurrent strong GetVectors calls -> 1 wave-1 call + 1 coalesced wave-2 call = 2!
        assert_eq!(metadata.calls.load(Ordering::SeqCst), 2);

        // Now verify search_documents_inner coalesces the same way (call #3 is wave 1, #4 is wave 2).
        metadata.gate_call.store(3, Ordering::SeqCst);
        let entered = metadata.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();

        let s1 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                let mut stage = VectorReadStage::default();
                engine
                    .search_documents_inner(
                        &principal,
                        &id,
                        &[1.0, 0.0],
                        1,
                        None,
                        Some((4, &mut stage)),
                    )
                    .await
            }
        });
        entered.await;

        let s2 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                let mut stage = VectorReadStage::default();
                engine
                    .search_documents_inner(
                        &principal,
                        &id,
                        &[1.0, 0.0],
                        1,
                        None,
                        Some((4, &mut stage)),
                    )
                    .await
            }
        });
        let s3 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                let mut stage = VectorReadStage::default();
                engine
                    .search_documents_inner(
                        &principal,
                        &id,
                        &[1.0, 0.0],
                        1,
                        None,
                        Some((4, &mut stage)),
                    )
                    .await
            }
        });
        while engine.strong_snapshot_coalescer.pending_waiters(&id) < 2 {
            tokio::task::yield_now().await;
        }
        metadata.release.notify_one();
        assert_eq!(s1.await.unwrap().unwrap().0.hits.len(), 1);
        assert_eq!(s2.await.unwrap().unwrap().0.hits.len(), 1);
        assert_eq!(s3.await.unwrap().unwrap().0.hits.len(), 1);
        assert_eq!(metadata.calls.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn query_phase_log_sampler_bounds_burst_and_samples_thereafter() {
        let counter = AtomicU64::new(0);
        let mut logged = Vec::new();
        for _ in 0..=512 {
            if let Some(count) = crate::diag::sample_burst_log(
                &counter,
                QUERY_PHASE_LOG_BURST,
                QUERY_PHASE_LOG_SAMPLE_EVERY,
            ) {
                logged.push(count);
            }
        }
        assert_eq!(logged, vec![1, 2, 3, 4, 5, 256, 512]);
    }

    #[tokio::test]
    async fn planner_observes_decision_reason_and_zero_page_packed_end_to_end() {
        use crate::{
            metadata::memory::MemoryMetadata,
            metrics::{FilteredQueryReport, Metrics},
            model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;
        use s3v_query::snapshot::{QueryRouteChoiceReason, QueryRouteDecision};
        use std::sync::Mutex;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let metrics = Arc::new(Metrics::default());
        let reports = Arc::new(Mutex::new(Vec::<FilteredQueryReport>::new()));
        let captured = reports.clone();
        metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
            captured.lock().unwrap().push(report);
        })));

        let id = IndexId {
            tenant: "secret-tenant-e2e".into(),
            index: "secret-idx-e2e".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let engine = Engine::with_metrics(metadata, blobs, metrics.clone())
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache(1024 * 1024)
            .with_centroid_probes(4)
            .with_filtered_query_route(FilteredQueryRoute::Planner);
        engine
            .create_index(
                &principal,
                &id,
                &IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: 2,
                    metric: Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        let writer = engine.claim_writer(&principal, &id, "w").await.unwrap();
        engine
            .apply(
                &principal,
                &id,
                &writer,
                "seed-1",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "k1".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::from([("env".into(), "prod".into())]),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let filter = Filter::Eq {
            field: "env".into(),
            value: "secret-val-e2e".into(),
        };

        // Before checkpoint: manifest missing -> FallbackSafe + MissingStatsFallback.
        let (res, _) = engine
            .query_vector_documents(
                &principal,
                &id,
                &[1.0, 0.0],
                1,
                Some(&filter),
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        assert!(res.hits.is_empty());

        // After checkpoint: zero-page packed match -> PackedExact + PackedZeroPages.
        engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();
        let (res, _) = engine
            .query_vector_documents(
                &principal,
                &id,
                &[1.0, 0.0],
                1,
                Some(&filter),
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        assert!(res.hits.is_empty());

        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].decision, Some(QueryRouteDecision::FallbackSafe));
        assert_eq!(
            reports[0].reason,
            Some(QueryRouteChoiceReason::MissingStatsFallback)
        );
        assert_eq!(reports[1].decision, Some(QueryRouteDecision::PackedExact));
        assert_eq!(
            reports[1].reason,
            Some(QueryRouteChoiceReason::PackedZeroPages)
        );
        assert_eq!(reports[1].packed_estimate.unwrap().pages, 0);

        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(text.contains(
            r#"s3search_filtered_query_planner_decisions_total{decision="fallback_safe",reason="missing_stats_fallback"} 1"#
        ));
        assert!(text.contains(
            r#"s3search_filtered_query_planner_decisions_total{decision="packed_exact",reason="packed_zero_pages"} 1"#
        ));
        assert!(!text.contains("secret-tenant-e2e"));
        assert!(!text.contains("secret-idx-e2e"));
        assert!(!text.contains("secret-val-e2e"));
    }
}

#[cfg(test)]
mod deferred_materialization_tests {
    use super::*;
    use crate::{
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation, ObjectRef},
        storage::{BlobStore, ObjectStoreBlob, PlaintextRangeTarget, PreparedBlob, UploadedObject},
    };
    use bytes::Bytes;
    use object_store::memory::InMemory;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingRangeBlobStore {
        inner: Arc<dyn BlobStore>,
        gets: AtomicUsize,
        ranges: AtomicUsize,
        range_slices: AtomicUsize,
    }

    impl CountingRangeBlobStore {
        fn new(inner: Arc<dyn BlobStore>) -> Self {
            Self {
                inner,
                gets: AtomicUsize::new(0),
                ranges: AtomicUsize::new(0),
                range_slices: AtomicUsize::new(0),
            }
        }

        fn reset(&self) {
            self.gets.store(0, Ordering::SeqCst);
            self.ranges.store(0, Ordering::SeqCst);
            self.range_slices.store(0, Ordering::SeqCst);
        }

        fn totals(&self) -> (usize, usize, usize) {
            (
                self.gets.load(Ordering::SeqCst),
                self.ranges.load(Ordering::SeqCst),
                self.range_slices.load(Ordering::SeqCst),
            )
        }
    }

    #[async_trait::async_trait]
    impl BlobStore for CountingRangeBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }

        async fn put_with_range_descriptor(
            &self,
            key: &str,
            bytes: Bytes,
        ) -> Result<UploadedObject> {
            self.inner.put_with_range_descriptor(key, bytes).await
        }

        async fn put_prepared_with_range_descriptor(
            &self,
            prepared: PreparedBlob,
        ) -> Result<UploadedObject> {
            self.inner
                .put_prepared_with_range_descriptor(prepared)
                .await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            self.inner.get(reference).await
        }

        async fn get_plaintext_ranges(
            &self,
            reference: &ObjectRef,
            ranges: &[std::ops::Range<u64>],
        ) -> Result<Vec<Bytes>> {
            self.ranges.fetch_add(1, Ordering::SeqCst);
            self.range_slices.fetch_add(ranges.len(), Ordering::SeqCst);
            self.inner.get_plaintext_ranges(reference, ranges).await
        }

        async fn get_plaintext_ranges_with_descriptor(
            &self,
            target: PlaintextRangeTarget<'_>,
            ranges: &[std::ops::Range<u64>],
        ) -> Result<Vec<Bytes>> {
            self.ranges.fetch_add(1, Ordering::SeqCst);
            self.range_slices.fetch_add(ranges.len(), Ordering::SeqCst);
            self.inner
                .get_plaintext_ranges_with_descriptor(target, ranges)
                .await
        }

        fn max_concurrent_range_batches(&self) -> usize {
            self.inner.max_concurrent_range_batches()
        }

        async fn read_global_tree_head(
            &self,
            key: &str,
        ) -> Result<Option<(Bytes, Option<String>)>> {
            self.inner.read_global_tree_head(key).await
        }

        async fn cas_put_global_tree_head(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<ObjectRef> {
            self.inner
                .cas_put_global_tree_head(key, bytes, expected_etag)
                .await
        }
    }

    #[tokio::test]
    async fn deferred_stage_a_and_b_materialize_subset_on_exact_cut_and_honor_deadline() {
        let metadata = Arc::new(MemoryMetadata::default());
        let raw_blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let blobs = Arc::new(CountingRangeBlobStore::new(raw_blobs));
        let id = IndexId {
            tenant: "tenant-def".into(),
            index: "idx-def".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        let hier_options = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            seed: 7,
            ..Default::default()
        };
        let writer_engine = Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(hier_options)
            .unwrap()
            .with_rabitq_compact_candidates(Some(20), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F32));
        writer_engine
            .create_index(&principal, &id, &schema)
            .await
            .unwrap();
        let writer = writer_engine
            .claim_writer(&principal, &id, "w-def")
            .await
            .unwrap();
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        for start in (0..total_docs).step_by(32) {
            let mutations = (start..(start + 32).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; schema.dimension];
                    vector[0] = row as f32;
                    vector[1] = (row % 7) as f32;
                    Mutation::Upsert {
                        document: Document {
                            key: format!("def-{row:04}"),
                            vector,
                            text: Some(format!("doc-text-{row}")),
                            metadata: BTreeMap::from([("row".into(), serde_json::json!(row))]),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(
                    &principal,
                    &id,
                    &writer,
                    &format!("seed-{start}"),
                    mutations,
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();

        let reader = Engine::new(metadata.clone(), blobs.clone())
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(20), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F32));

        let query_vec = vec![0.0_f32; schema.dimension];
        let snap = reader
            .select_query_snapshot_admitted(&principal, &id, super::super::ReadConsistency::Strong)
            .await
            .unwrap()
            .0;

        // Warm partition metadata cache, then measure Stage A + Stage B cleanly.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let _ = reader
            .query_vector_documents_deferred_on_snapshot(
                &id,
                snap.clone(),
                &query_vec,
                10,
                None,
                Some(deadline),
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();

        blobs.reset();
        let outcome = reader
            .query_vector_documents_deferred_on_snapshot(
                &id,
                snap.clone(),
                &query_vec,
                10,
                None,
                Some(deadline),
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        let (stage_a_cursor, hits, view, pinned_snap, shard_id, _schema) = match outcome {
            EngineVectorOutcome::Deferred {
                cursor,
                hits,
                view,
                snapshot,
                shard_id,
                schema,
            } => (cursor, hits, view, snapshot, shard_id, schema),
            other => panic!(
                "expected Deferred outcome, got {}",
                match other {
                    EngineVectorOutcome::HitsOnly(_) => "HitsOnly",
                    EngineVectorOutcome::Materialized { .. } => "Materialized",
                    EngineVectorOutcome::Deferred { .. } => unreachable!(),
                }
            ),
        };
        assert_eq!(stage_a_cursor, snap.cursor);
        assert_eq!(hits.len(), 10);
        let stage_a_io = blobs.totals();

        // Advance the live index after Stage A (delete winner 0, overwrite winner 1 at distance 0).
        let deleted_key = hits[0].key().to_owned();
        let overwritten_key = hits[1].key().to_owned();
        let expected_deleted_text = format!(
            "doc-text-{}",
            deleted_key
                .trim_start_matches("def-")
                .parse::<usize>()
                .unwrap()
        );
        let expected_overwritten_text = format!(
            "doc-text-{}",
            overwritten_key
                .trim_start_matches("def-")
                .parse::<usize>()
                .unwrap()
        );
        let overwritten_vec = vec![0.0_f32; schema.dimension];
        writer_engine
            .apply(
                &principal,
                &id,
                &writer,
                "post-stage-a-mutation",
                vec![
                    Mutation::Delete {
                        key: deleted_key.clone(),
                    },
                    Mutation::Upsert {
                        document: Document {
                            key: overwritten_key.clone(),
                            vector: overwritten_vec,
                            text: Some("mutated-after-cut".into()),
                            metadata: BTreeMap::from([("row".into(), serde_json::json!(-1))]),
                        },
                    },
                ],
            )
            .await
            .unwrap();

        // Stage B with an expired deadline fails immediately with 0 I/O.
        blobs.reset();
        let expired = tokio::time::Instant::now() - Duration::from_secs(1);
        let err = reader
            .materialize_deferred_shard_winners(
                &shard_id,
                &pinned_snap,
                view.as_deref(),
                &hits[..2],
                expired,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&err, Error::Dependency(msg) if msg == "query deadline exceeded"),
            "expected query deadline error, got {err:?}"
        );
        assert_eq!(blobs.totals(), (0, 0, 0));

        // Stage B materializes ONLY the 2 passed winners on Stage A's exact snapshot cut.
        blobs.reset();
        let materialized = reader
            .materialize_deferred_shard_winners(
                &shard_id,
                &pinned_snap,
                view.as_deref(),
                &hits[..2],
                deadline,
            )
            .await
            .unwrap();
        assert_eq!(materialized.len(), 2);
        assert_eq!(
            materialized[&deleted_key].document.text.as_deref(),
            Some(expected_deleted_text.as_str())
        );
        assert_eq!(
            materialized[&overwritten_key].document.text.as_deref(),
            Some(expected_overwritten_text.as_str())
        );
        let (stage_b_gets, stage_b_ranges, stage_b_slices) = blobs.totals();
        assert!(
            stage_b_gets == 0 && stage_b_ranges <= 1 && stage_b_slices <= 4,
            "expected Stage B to read only 2 winners' metadata ranges (stage_a={stage_a_io:?}, stage_b=({stage_b_gets}, {stage_b_ranges}, {stage_b_slices}))"
        );

        // `query_vector_documents_deferred` selects Strong snapshot and uses the caller deadline.
        let deferred_strong = reader
            .query_vector_documents_deferred(
                &principal,
                &id,
                &query_vec,
                3,
                None,
                Some(tokio::time::Instant::now() + Duration::from_secs(10)),
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        match deferred_strong {
            EngineVectorOutcome::Deferred {
                hits,
                view,
                snapshot,
                shard_id,
                ..
            } => {
                assert_eq!(hits.len(), 3);
                assert!(!hits.iter().any(|h| h.key() == deleted_key));
                let docs = reader
                    .materialize_deferred_shard_winners(
                        &shard_id,
                        &snapshot,
                        view.as_deref(),
                        &hits,
                        deadline,
                    )
                    .await
                    .unwrap();
                assert_eq!(docs.len(), 3);
                assert_eq!(
                    docs[&overwritten_key].document.text.as_deref(),
                    Some("mutated-after-cut")
                );
            }
            other => panic!(
                "expected Deferred outcome from Strong query, got {}",
                match other {
                    EngineVectorOutcome::HitsOnly(_) => "HitsOnly",
                    EngineVectorOutcome::Materialized { .. } => "Materialized",
                    EngineVectorOutcome::Deferred { .. } => unreachable!(),
                }
            ),
        }

        // `with_skip_matched_records(true, ...)` returns `HitsOnly` on ANN too.
        let ann_hits_only = s3v_query::snapshot::with_skip_matched_records(true, async {
            reader
                .query_vector_documents_deferred_on_snapshot(
                    &id,
                    pinned_snap.clone(),
                    &query_vec,
                    10,
                    None,
                    Some(deadline),
                    &mut VectorReadStage::default(),
                )
                .await
                .unwrap()
        })
        .await;
        match ann_hits_only {
            EngineVectorOutcome::HitsOnly(result) => {
                let expected_keys: Vec<_> = hits.iter().map(|h| h.key().to_owned()).collect();
                let actual_keys: Vec<_> = result.hits.iter().map(|h| h.key.clone()).collect();
                assert_eq!(actual_keys, expected_keys);
            }
            other => panic!(
                "expected HitsOnly under skip_matched_records=true on ANN, got {}",
                match other {
                    EngineVectorOutcome::Deferred { .. } => "Deferred",
                    EngineVectorOutcome::Materialized { .. } => "Materialized",
                    EngineVectorOutcome::HitsOnly(_) => unreachable!(),
                }
            ),
        }
    }

    #[tokio::test]
    async fn skip_matched_records_returns_hits_only_on_materialized_exact_fallback() {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let id = IndexId {
            tenant: "tenant-exact-skip".into(),
            index: "idx-exact-skip".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Euclidean,
        };
        let engine = Engine::new(metadata, blobs);
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&principal, &id, "w").await.unwrap();
        engine
            .apply(
                &principal,
                &id,
                &writer,
                "seed",
                vec![
                    Mutation::Upsert {
                        document: Document {
                            key: "k1".into(),
                            vector: vec![0.0, 0.0, 0.0, 0.0],
                            text: Some("t1".into()),
                            metadata: BTreeMap::from([("k".into(), serde_json::json!(1))]),
                        },
                    },
                    Mutation::Upsert {
                        document: Document {
                            key: "k2".into(),
                            vector: vec![1.0, 0.0, 0.0, 0.0],
                            text: Some("t2".into()),
                            metadata: BTreeMap::from([("k".into(), serde_json::json!(2))]),
                        },
                    },
                ],
            )
            .await
            .unwrap();

        let snap = engine
            .select_query_snapshot_admitted(&principal, &id, super::super::ReadConsistency::Strong)
            .await
            .unwrap()
            .0;
        let query_vec = [0.0_f32; 4];

        let with_docs = s3v_query::snapshot::with_skip_matched_records(false, async {
            engine
                .query_vector_documents_deferred_on_snapshot(
                    &id,
                    snap.clone(),
                    &query_vec,
                    2,
                    None,
                    None,
                    &mut VectorReadStage::default(),
                )
                .await
                .unwrap()
        })
        .await;
        let expected_hits = match with_docs {
            EngineVectorOutcome::Materialized { result, records } => {
                assert_eq!(records.len(), 2);
                result.hits
            }
            _ => panic!("expected Materialized outcome on exact fallback when skip_matched=false"),
        };

        let hits_only = s3v_query::snapshot::with_skip_matched_records(true, async {
            engine
                .query_vector_documents_deferred_on_snapshot(
                    &id,
                    snap.clone(),
                    &query_vec,
                    2,
                    None,
                    None,
                    &mut VectorReadStage::default(),
                )
                .await
                .unwrap()
        })
        .await;
        match hits_only {
            EngineVectorOutcome::HitsOnly(result) => {
                assert_eq!(result.hits, expected_hits);
            }
            _ => panic!("expected HitsOnly outcome on exact fallback when skip_matched=true"),
        }

        let (eager_result, eager_records) =
            s3v_query::snapshot::with_skip_matched_records(true, async {
                engine
                    .query_vector_documents(
                        &principal,
                        &id,
                        &query_vec,
                        2,
                        None,
                        &mut VectorReadStage::default(),
                    )
                    .await
                    .unwrap()
            })
            .await;
        assert_eq!(eager_result.hits, expected_hits);
        assert!(eager_records.is_empty());
    }
}
