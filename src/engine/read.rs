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

pub(super) fn vector_read_deadline() -> tokio::time::Instant {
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
    ) -> Result<Vec<crate::model::VersionedDocument>> {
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
        let observation = self.metrics.start(crate::metrics::Operation::Search);
        let deadline = vector_read_deadline();
        let query_store = self.deadline_query_store(deadline);
        let api_probes = Some(self.centroid_probes.min(self.scaled_centroid_probe_cap));
        let mut timing = query::snapshot::MaterializationTiming::default();
        let mut scoring = Duration::ZERO;
        let mut search_finished = None;
        *stage = VectorReadStage::Search;
        let result = tokio::time::timeout_at(
            deadline,
            s3v_query::snapshot::with_materialized_read_cpu_wait(
                self.materialized_read_cpu_wait,
                async {
                    let mut ctx = SnapshotSearchContext {
                        timing: &mut timing,
                        scoring: &mut scoring,
                        search_finished: &mut search_finished,
                        observe_metrics: true,
                    };
                    self.search_documents_on_snapshot(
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
                    )
                    .await
                    .map(|result| {
                        result.expect("allow_exact_fallback=true always returns a result")
                    })
                },
            ),
        )
        .await;
        if !matches!(&result, Ok(Ok(_))) && search_finished.is_some() {
            *stage = VectorReadStage::ValidateSnapshot;
        }
        let result = result.map_err(|_| query_deadline_error())?;
        if result.is_ok() {
            check_query_deadline(deadline)?;
        }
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
        let deadline = vector_read_deadline();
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
                s3v_query::snapshot::with_materialized_read_cpu_wait(
                    self.materialized_read_cpu_wait,
                    async {
                        let mut ctx = SnapshotSearchContext {
                            timing: &mut timing,
                            scoring: &mut scoring,
                            search_finished: &mut search_finished,
                            observe_metrics: true,
                        };
                        self.search_documents_on_snapshot(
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
                        )
                        .await
                        .map(|result| {
                            result.expect("allow_exact_fallback=true always returns a result")
                        })
                    },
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
            let routes = match mode {
                FilteredQueryRoute::Exact => [Some(Packed), None],
                FilteredQueryRoute::Ann => [ann_cache.map(|_| Ann), None],
                FilteredQueryRoute::Planner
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
                let result = match route {
                    Ann => {
                        s3v_query::snapshot::with_hierarchical_l0_probes(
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
                    }
                    Packed => {
                        query::snapshot::search_packed_snapshot_planned(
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
                    }
                };
                if let Some((hits, records)) = result {
                    if time_search {
                        *ctx.scoring = ctx.timing.scoring;
                    }
                    *ctx.search_finished = Some(Instant::now());
                    return Ok(Some((SearchResult { cursor, hits }, records)));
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
            let scoring_started = time_search.then(Instant::now);
            let cpu = s3v_query::snapshot::materialized_read_cpu_permit(
                self.cpu.clone(),
                time_search.then_some(&mut *ctx.timing),
                "exact_scoring",
            )
            .await?;
            // Blocking CPU work keeps its permit and TrackedArc allocation guard until scoring ends.
            let (hits, matched_records) = tokio::task::spawn_blocking(move || {
                let _permit = cpu;
                let hits = query::exact_search(&schema, &records, &vector, top_k, filter.as_ref())?;
                let matched_records = hits
                    .iter()
                    .filter_map(|hit| records.get_key_value(&hit.key))
                    .map(|(key, record)| (key.clone(), record.clone()))
                    .collect::<BTreeMap<_, _>>();
                Ok::<_, Error>((hits, matched_records))
            })
            .await
            .map_err(|_| Error::Dependency("query worker failed".into()))??;
            if let Some(scoring_started) = scoring_started {
                *ctx.scoring = scoring_started.elapsed();
            }
            *ctx.search_finished = Some(Instant::now());
            Ok(Some((
                SearchResult { cursor, hits },
                Arc::new(matched_records),
            )))
        }
        .await;
        if let Some(observation) = observation {
            observation.finish(&result);
        }
        result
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
