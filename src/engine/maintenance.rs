use super::{CheckpointCadence, Engine, Principal, ResourceCleanup, WorkerTick, checkpoint};
#[cfg(feature = "lexical-search")]
use crate::text::TextIndex;
use crate::{
    Error, Result,
    lifecycle::{self, GcReport},
    metadata::PublishManifestRequest,
    metrics::{Metrics, Operation},
    model::*,
    query,
    storage::BlobStore,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};

/// Structured outcome of an active cleanup ticket-drain attempt so callers
/// never confuse deferral or soft-deadline expiry with an empty ticket queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ActiveCleanupDrain {
    pub drained: usize,
    pub queue_clear: bool,
    pub deferred_grace: bool,
    pub hit_soft_deadline: bool,
}

fn sort_pending_tickets_wal_first(tickets: &mut [RetirementTicket]) {
    tickets.sort_by_key(|ticket| {
        let kind_rank = match ticket.kind {
            RetirementKind::WalCompaction => 0u8,
            RetirementKind::Manifests => 1u8,
        };
        (kind_rank, ticket.revision)
    });
}

enum TicketDrainOutcome {
    Completed,
    DeferredGrace,
    HitSoftDeadline,
    Stopped,
}

impl Engine {
    pub(crate) fn with_checkpoint_failure_recovery(mut self, enabled: bool) -> Self {
        self.deferred_failures = enabled.then(|| {
            let capacity = std::num::NonZeroUsize::new(self.background.available_permits())
                .expect("validated background operation limit");
            parking_lot::Mutex::new(lru::LruCache::new(capacity))
        });
        self
    }

    pub(crate) fn with_unconfirmed_checkpoint_recovery(mut self, enabled: bool) -> Self {
        if enabled && self.deferred_failures.is_none() {
            self = self.with_checkpoint_failure_recovery(true);
        }
        self.reconcile_unconfirmed_jobs = enabled;
        self
    }

    pub(super) fn remember_checkpoint_failure(&self, token: &JobToken, failure: JobFailure) {
        if let Some(cache) = &self.deferred_failures {
            let mut cache = cache.lock();
            if cache.peek(&token.index).is_some_and(|(current, _)| {
                current.job_id == token.job_id && current.epoch > token.epoch
            }) {
                return;
            }
            cache.put(token.index.clone(), (token.clone(), failure));
        }
    }

    pub(super) fn forget_checkpoint_failure(&self, token: &JobToken) {
        if let Some(cache) = &self.deferred_failures {
            let mut cache = cache.lock();
            if cache
                .peek(&token.index)
                .is_some_and(|(current, _)| current == token)
            {
                cache.pop(&token.index);
            }
        }
    }

    pub(super) async fn reconcile_checkpoint_failure(&self, id: &IndexId) -> Result<()> {
        let Some(cache) = &self.deferred_failures else {
            return Ok(());
        };
        let pending = cache.lock().peek(id).cloned();
        let Some((token, failure)) = pending else {
            return Ok(());
        };
        // A lost response can hide a selected failure or an intervening takeover.
        // Read the durable job first and let fail_job recheck the exact token at CAS.
        let observed = if self.reconcile_unconfirmed_jobs {
            match self.metadata.job(id, &token.job_id).await {
                Ok(job) if job.job_id != token.job_id => {
                    return Err(Error::Corrupt("checkpoint job identity mismatch".into()));
                }
                Ok(job)
                    if !job.claim.as_ref().is_some_and(|claim| {
                        claim.epoch == token.epoch && claim.owner == token.owner
                    }) =>
                {
                    Some("checkpoint_failure_record_superseded")
                }
                Ok(job) if job.phase == JobPhase::Failed && job.failure == Some(failure) => {
                    Some("checkpoint_failure_record_confirmed")
                }
                Ok(job) if job.phase != JobPhase::Running => {
                    Some("checkpoint_failure_record_superseded")
                }
                Ok(_) => None,
                Err(Error::NotFound) => Some("checkpoint_failure_record_superseded"),
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let stage = match observed {
            Some(stage) => stage,
            None => match self.metadata.fail_job(&token, failure).await {
                Ok(_) => "checkpoint_failure_record_recovered",
                Err(Error::Fenced | Error::LeaseExpired | Error::NotFound) => {
                    "checkpoint_failure_record_superseded"
                }
                Err(error) => {
                    crate::read_trace::checkpoint_failure_record_unconfirmed(&token, &error);
                    return Err(error);
                }
            },
        };
        crate::read_trace::event(stage);
        crate::read_trace::checkpoint_claim_event(id, &token.job_id, Some(token.epoch), stage);
        self.forget_checkpoint_failure(&token);
        Ok(())
    }

    /// Build immutable canonical/Tantivy objects, then atomically publish their pointer.
    pub(super) async fn checkpoint_observed_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        expected_generation: u64,
    ) -> Result<ManifestRef> {
        principal.authorize(id)?;
        query::validate_request_id(&writer.owner)?;
        if writer.epoch == 0 {
            return Err(Error::Invalid("writer epoch must be positive".into()));
        }
        let generation = expected_generation
            .checked_add(1)
            .ok_or_else(|| Error::Invalid("manifest generation overflow".into()))?;
        let _permit = self.admit()?;
        tokio::time::timeout(
            self.scaled_flat_centroids
                .map_or(Duration::from_secs(30), |options| options.timeout),
            self.with_snapshot(id, |snapshot| async move {
                if snapshot.manifest.as_ref().map_or(0, |m| m.generation) != expected_generation {
                    return Err(Error::GenerationConflict);
                }
                let cursor = snapshot.cursor;
                let schema = snapshot.schema.clone();
                let object = self.build_checkpoint(id, snapshot, None).await?;
                let manifest = ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation,
                    indexed_through: cursor,
                    object,
                };
                let published = self
                    .metadata
                    .publish_manifest(PublishManifestRequest {
                        id,
                        writer,
                        expected_generation,
                        manifest: &manifest,
                    })
                    .await?;
                self.maybe_prewarm_published(id, &schema, &published);
                Ok(published)
            }),
        )
        .await
        .map_err(|_| Error::UnknownOutcome)?
    }

    pub async fn enqueue_job(
        &self,
        principal: &Principal,
        id: &IndexId,
        job_id: &str,
    ) -> Result<JobRecord> {
        let observation = self.metrics.start(Operation::EnqueueJob);
        let result = async {
            principal.authorize(id)?;
            query::validate_request_id(job_id)?;
            let _permit = self.admit()?;
            tokio::time::timeout(
                Duration::from_secs(30),
                self.metadata.enqueue_job(id, job_id),
            )
            .await
            .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }
    pub async fn run_job(
        &self,
        principal: &Principal,
        id: &IndexId,
        job_id: &str,
        owner: &str,
    ) -> Result<ManifestRef> {
        self.run_observed_job(principal, id, job_id, owner, None)
            .await
    }

    pub(crate) fn indexing_item_timeout(&self) -> Duration {
        if let Some(options) = self.scaled_flat_centroids {
            options.timeout.max(Duration::from_secs(300))
        } else if self.hierarchical_ivf.is_some() {
            Duration::from_secs(300)
        } else if self.vector_only_checkpoints && self.build_centroid_blocks {
            Duration::from_secs(120)
        } else {
            Duration::from_secs(30)
        }
    }

    pub(super) async fn run_observed_job(
        &self,
        principal: &Principal,
        id: &IndexId,
        job_id: &str,
        owner: &str,
        observed: Option<&JobRecord>,
    ) -> Result<ManifestRef> {
        let observation = self.metrics.start(Operation::RunJob);
        let result = async {
            principal.authorize(id)?;
            query::validate_request_id(job_id)?;
            query::validate_request_id(owner)?;
            let _background = self
                .background
                .try_acquire()
                .map_err(|_| Error::Capacity("background operations".into()))?;
            let _permit = self.admit()?;
            let (deadline, claim_ttl) = if let Some(options) = self.scaled_flat_centroids {
                (options.timeout, Duration::from_secs(300))
            } else if self.hierarchical_ivf.is_some() {
                (Duration::from_secs(300), Duration::from_secs(300))
            } else if self.vector_only_checkpoints && self.build_centroid_blocks {
                (Duration::from_secs(120), Duration::from_secs(300))
            } else {
                (Duration::from_secs(30), Duration::from_secs(120))
            };
            tokio::time::timeout(deadline, async {
                let fetched;
                let job = match observed {
                    Some(job) => job,
                    None => {
                        fetched = self.metadata.job(id, job_id).await?;
                        &fetched
                    }
                };
                if job.phase == JobPhase::Completed {
                    return job
                        .completed
                        .clone()
                        .ok_or_else(|| Error::Corrupt("completed job lacks manifest".into()));
                }
                let claimed = match self
                    .metadata
                    .claim_job(id, job_id, owner, claim_ttl)
                    .await
                    .inspect_err(|e| crate::read_trace::checkpoint_error(id, "claim", e))
                {
                    Ok(claimed) => claimed,
                    Err(error @ Error::Invalid(_)) => {
                        // A competing worker may have finished since the poll.
                        let latest = self.metadata.job(id, job_id).await?;
                        if latest.phase == JobPhase::Completed {
                            return latest.completed.ok_or_else(|| {
                                Error::Corrupt("completed job lacks manifest".into())
                            });
                        }
                        return Err(error);
                    }
                    Err(error @ Error::Fenced) => {
                        crate::read_trace::checkpoint_claim_event(
                            id,
                            job_id,
                            job.claim.as_ref().map(|c| c.epoch),
                            "fenced_observed",
                        );
                        crate::read_trace::event("checkpoint_claim_fenced");
                        return Err(error);
                    }
                    Err(error) => return Err(error),
                };
                let result = self.build_job_checkpoint(id, &claimed).await;
                if let Err(error) = &result {
                    let failure = match error {
                        Error::GenerationConflict => Some(JobFailure::GenerationConflict),
                        Error::Capacity(_) => Some(JobFailure::Capacity),
                        Error::Corrupt(_) | Error::Invalid(_) => Some(JobFailure::InvalidOutput),
                        Error::Dependency(_) | Error::ObjectStorage { .. } => {
                            Some(JobFailure::Dependency)
                        }
                        #[cfg(feature = "lexical-search")]
                        Error::TextIndex { .. } => Some(JobFailure::Dependency),
                        // Unknown publication outcomes and stale claims must reconcile.
                        _ => None,
                    };
                    if let Some(failure) = failure {
                        if self.reconcile_unconfirmed_jobs {
                            self.remember_checkpoint_failure(&claimed.token, failure);
                        }
                        let recorded = self.metadata.fail_job(&claimed.token, failure).await;
                        crate::read_trace::event(match recorded {
                            Ok(_) => {
                                if self.reconcile_unconfirmed_jobs {
                                    self.forget_checkpoint_failure(&claimed.token);
                                }
                                "checkpoint_failure_recorded"
                            }
                            Err(Error::Capacity(reason))
                                if reason == "storage pending operation limit" =>
                            {
                                crate::read_trace::checkpoint_claim_event(
                                    id,
                                    job_id,
                                    Some(claimed.token.epoch),
                                    "failure_record_storage_refused",
                                );
                                if !self.reconcile_unconfirmed_jobs {
                                    self.remember_checkpoint_failure(&claimed.token, failure);
                                }
                                "checkpoint_failure_record_storage_refused"
                            }
                            Err(error) => {
                                if self.reconcile_unconfirmed_jobs
                                    && !matches!(
                                        &error,
                                        Error::Capacity(_)
                                            | Error::Dependency(_)
                                            | Error::ObjectStorage { .. }
                                            | Error::UnknownOutcome
                                    )
                                {
                                    self.forget_checkpoint_failure(&claimed.token);
                                }
                                crate::read_trace::checkpoint_failure_record_unconfirmed(
                                    &claimed.token,
                                    &error,
                                );
                                "checkpoint_failure_record_unconfirmed"
                            }
                        });
                    }
                }
                result
            })
            .await
            .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }
    pub(super) fn centroid_build(&self) -> checkpoint::CentroidBuild {
        checkpoint::CentroidBuild {
            cpu: self.background_cpu.clone(),
            training_budget: self.centroid_training_budget.clone(),
            encoding: self.compact_encoding,
            local_rerank: self.centroid_local_rerank,
            bundle_profile: self.candidate_bundle_profile,
            scaled: None,
            hierarchical_ivf: self.hierarchical_ivf.map(|options| {
                checkpoint::HierarchicalBuildConfig {
                    options,
                    spill_dir: self.checkpoint_spill_dir.clone(),
                    max_l1_delta_segments: self.max_l1_delta_segments,
                    columnar_rerank: self.columnar_rerank,
                    write_l0_filter_hints: false,
                    allow_text_delta_segments: self.allow_text_delta_segments,
                }
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn save_engine_checkpoint(
        &self,
        store: &dyn BlobStore,
        id: &IndexId,
        schema: &IndexSchema,
        cursor: u64,
        records: &BTreeMap<String, VersionedDocument>,
        archive: &crate::text::TextArchive,
        base: Option<checkpoint::ReusableBase<'_>>,
    ) -> Result<ObjectRef> {
        if self.reuse_checkpoint_pages {
            checkpoint::save_reusable_checkpoint(store, id, schema, cursor, records, archive, base)
                .await
        } else if self.build_centroid_blocks {
            checkpoint::save_centroid_checkpoint(
                store,
                id,
                schema,
                cursor,
                records,
                archive,
                self.centroid_build(),
            )
            .await
        } else {
            checkpoint::save_indexed_checkpoint(store, id, schema, cursor, records, archive).await
        }
    }

    pub(super) async fn build_checkpoint(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        outputs: Option<crate::read_trace::checkpoint_output::Accounting>,
    ) -> Result<ObjectRef> {
        let compact_scaled = self.compact_encoding == Some(checkpoint::CompactEncoding::Int8);
        if self.scaled_flat_centroids.is_some()
            && (!self.vector_only_checkpoints
                || !self.build_centroid_blocks
                || (self.compact_encoding.is_some() && !compact_scaled)
                || self.reuse_checkpoint_pages)
        {
            return Err(Error::Invalid(
                "scaled flat training requires full-precision vector checkpoints".into(),
            ));
        }
        let base_through = snapshot.manifest.as_ref().map_or(0, |m| m.indexed_through);
        let logical_wal_bytes: u64 = snapshot
            .wal
            .iter()
            .filter(|b| b.token.last_sequence > base_through)
            .fold(0u64, |acc, b| acc.saturating_add(b.object.bytes));
        let mut reserved = crate::quota::ReservedBlobStore::new(
            self.blobs.clone(),
            self.metadata.clone(),
            id.clone(),
            crate::quota::UploadClass::Maintenance,
        )
        .with_maintenance_io_limiter(self.maintenance_io_limiter.clone());
        reserved.checkpoint_outputs = outputs;
        let mut vector_skip_reason: Option<checkpoint::IncrementalFallbackReason> = None;
        if self.vector_only_checkpoints {
            if self.hierarchical_ivf.is_some() && self.scaled_flat_centroids.is_some() {
                return Err(Error::Invalid(
                    "hierarchical IVF cannot be combined with scaled flat centroids".into(),
                ));
            }
            let (changed, upserts) = crate::read_trace::time(
                "checkpoint_load_tail",
                query::snapshot::checkpoint_tail(
                    self.blobs.as_ref(),
                    id,
                    snapshot.clone(),
                    &self.decoded_wal_batch_budget,
                ),
            )
            .await
            .inspect_err(|e| crate::read_trace::checkpoint_error(id, "checkpoint_tail", e))?;
            let centroid_build = if let Some(options) = self.scaled_flat_centroids {
                let reused = if self.scaled_posting_reuse && self.compact_encoding.is_none() {
                    checkpoint::scaled_flat::ReusablePostings::prepare(
                        self.blobs.as_ref(),
                        id,
                        &snapshot,
                        &changed,
                        &upserts,
                        options,
                        checkpoint::scaled_flat::ReuseResources {
                            pages: &self.page_budget,
                            cpu: self.background_cpu.clone(),
                        },
                    )
                    .await?
                } else {
                    None
                };
                let scaled = match reused {
                    Some(postings) => Some(checkpoint::ScaledBuild::Reused(postings)),
                    None => self
                        .train_serving_flat_cut(id, snapshot.clone(), options)
                        .await?
                        .map(checkpoint::ScaledBuild::Trained),
                };
                scaled.map(|scaled| checkpoint::CentroidBuild {
                    scaled: Some(scaled),
                    ..self.centroid_build()
                })
            } else {
                self.build_centroid_blocks.then(|| self.centroid_build())
            };
            match checkpoint::save_vector_checkpoint_with_options_observed(
                &reserved,
                id,
                &snapshot,
                &changed,
                upserts,
                &self.page_budget,
                centroid_build,
                self.tree_manifest || self.hierarchical_ivf.is_some(),
            )
            .await
            .inspect_err(|e| crate::read_trace::checkpoint_error(id, "save_vector_checkpoint", e))?
            {
                checkpoint::VectorCheckpointOutcome::Built(outcome) => {
                    self.metrics.observe_checkpoint_build_attribution(
                        outcome.mode.as_label(),
                        outcome.fallback_reason.as_label(),
                        logical_wal_bytes,
                        reserved.uploaded_bytes(),
                        reserved.uploaded_objects(),
                    );
                    if outcome.delta_skip_reason != checkpoint::IncrementalFallbackReason::None {
                        self.metrics
                            .observe_checkpoint_delta_skip(outcome.delta_skip_reason.as_label());
                    }
                    return Ok(outcome.object);
                }
                checkpoint::VectorCheckpointOutcome::Skipped(reason) => {
                    vector_skip_reason = Some(reason);
                }
            }
            if self.scaled_flat_centroids.is_some() {
                return Err(Error::Invalid(
                    "scaled flat training requires a packed vector checkpoint base".into(),
                ));
            }
        }

        let schema = snapshot.schema.clone();
        let base = snapshot.manifest.clone();
        let mut changed = BTreeSet::new();
        let result = self
            .load_checkpoint_input(id, snapshot, &mut changed)
            .await?;
        let cursor = result.cursor;
        let records = result.records;
        #[cfg(feature = "lexical-search")]
        let (records, archive) = {
            let build_schema = schema.clone();
            let cpu = self
                .background_cpu
                .clone()
                .try_acquire_owned()
                .map_err(|_| Error::Capacity("CPU operations".into()))?;
            let cpu = s3v_query::snapshot::checkpoint_cpu_trace::Permit::track(
                cpu,
                "checkpoint_text",
                || "checkpoint_build",
            );
            tokio::task::spawn_blocking(move || {
                let _permit = cpu;
                let archive = TextIndex::build(&build_schema, &records)?.archive()?;
                Ok::<_, Error>((records, archive))
            })
            .await
            .map_err(|_| Error::Dependency("checkpoint worker failed".into()))??
        };
        #[cfg(not(feature = "lexical-search"))]
        let archive = crate::text::TextArchive {
            format_version: FORMAT_VERSION,
            files: Vec::new(),
        };
        let fallback_reason = if !self.vector_only_checkpoints {
            checkpoint::IncrementalFallbackReason::NonVectorOnly
        } else {
            vector_skip_reason.unwrap_or(checkpoint::IncrementalFallbackReason::NoRecordPageRanges)
        };
        let object = self
            .save_engine_checkpoint(
                &reserved,
                id,
                &schema,
                cursor,
                &records,
                &archive,
                base.as_ref().map(|manifest| checkpoint::ReusableBase {
                    manifest,
                    changed: Some(&changed),
                }),
            )
            .await?;
        self.metrics.observe_checkpoint_build_attribution(
            checkpoint::CheckpointBuildMode::LegacyFull.as_label(),
            fallback_reason.as_label(),
            logical_wal_bytes,
            reserved.uploaded_bytes(),
            reserved.uploaded_objects(),
        );
        Ok(object)
    }

    pub(super) async fn build_job_checkpoint(
        &self,
        id: &IndexId,
        job: &ClaimedJob,
    ) -> Result<ManifestRef> {
        let cursor = job.snapshot.cursor;
        crate::read_trace::checkpoint_event(
            id,
            "build_start",
            cursor,
            job.snapshot
                .manifest
                .as_ref()
                .map_or(0, |m| m.indexed_through),
        );
        let mut attempt = crate::read_trace::checkpoint_output::Attempt::start(job);
        let outputs = attempt.as_ref().map(|trace| trace.accounting.clone());
        let object = crate::read_trace::time(
            "checkpoint_build",
            s3v_objstore::with_checkpoint_build_index(
                id,
                s3v_objstore::with_snapshot_pending_wait(
                    self.checkpoint_build_pending_wait,
                    // Keep the checkpoint builder out of the nested tracing and
                    // admission futures on the maintenance thread's stack.
                    Box::pin(crate::read_trace::checkpoint_output::with_cpu_build(
                        attempt.as_ref().map(|trace| trace.attempt),
                        Box::pin(self.build_checkpoint(id, job.snapshot.clone(), outputs)),
                    )),
                ),
            ),
        )
        .await
        .inspect_err(|e| {
            if let Some(trace) = &mut attempt {
                trace.build_failed(e);
            }
            crate::read_trace::checkpoint_error(id, "build", e);
        })?;
        let generation = job
            .record
            .base
            .expected_generation
            .checked_add(1)
            .ok_or_else(|| Error::Corrupt("job generation overflow".into()))?;
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation,
            indexed_through: cursor,
            object,
        };
        if let Some(trace) = &mut attempt {
            trace.publishing();
        }
        let published = crate::read_trace::time(
            "checkpoint_publish",
            self.metadata.publish_job_manifest(&job.token, &manifest),
        )
        .await;
        if let Some(trace) = &mut attempt {
            trace.published(&published);
        }
        let published =
            published.inspect_err(|e| crate::read_trace::checkpoint_error(id, "publish", e))?;
        crate::read_trace::checkpoint_event(id, "published", cursor, published.indexed_through);
        self.maybe_prewarm_published(id, &job.snapshot.schema, &published);
        Ok(published)
    }
    pub async fn pin_snapshot(
        &self,
        principal: &Principal,
        id: &IndexId,
        pin_id: &str,
        kind: PinKind,
        ttl: Duration,
    ) -> Result<SnapshotPin> {
        let observation = self.metrics.start(Operation::PinSnapshot);
        let result = async {
            principal.authorize(id)?;
            if uuid::Uuid::parse_str(pin_id)
                .ok()
                .is_none_or(|parsed| parsed.to_string() != pin_id)
            {
                return Err(Error::Invalid("pin ID must be a canonical UUID".into()));
            }
            let _permit = self.admit()?;
            tokio::time::timeout(
                Duration::from_secs(30),
                self.metadata.acquire_pin(id, pin_id, kind, ttl),
            )
            .await
            .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }
    pub async fn release_pin(
        &self,
        principal: &Principal,
        id: &IndexId,
        token: &PinToken,
    ) -> Result<()> {
        let observation = self.metrics.start(Operation::ReleasePin);
        let result = async {
            principal.authorize(id)?;
            if &token.index != id {
                return Err(Error::Unauthorized);
            }
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(30), self.metadata.release_pin(token))
                .await
                .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }
    pub(super) fn observe_gc_metrics(&self, view: &LifecycleView, report: &GcReport) -> Result<()> {
        let watermark = view
            .current
            .manifest
            .as_ref()
            .map_or(0, |manifest| manifest.indexed_through);
        let lag = view
            .current
            .cursor
            .checked_sub(watermark)
            .ok_or_else(|| Error::Corrupt("lifecycle watermark exceeds cursor".into()))?;
        let queued = view
            .jobs
            .iter()
            .filter(|job| job.record.phase == JobPhase::Queued)
            .count();
        let running = view
            .jobs
            .iter()
            .filter(|job| job.record.phase == JobPhase::Running)
            .count();
        self.metrics.observe_lifecycle(
            lag,
            queued,
            running,
            view.pins.len(),
            report.candidates.len(),
        );
        Ok(())
    }

    pub async fn gc_plan(&self, principal: &Principal, id: &IndexId) -> Result<GcReport> {
        self.gc_plan_observed(principal, id, None).await
    }

    pub(super) async fn gc_plan_observed(
        &self,
        principal: &Principal,
        id: &IndexId,
        observed: Option<LifecycleView>,
    ) -> Result<GcReport> {
        let observation = self.metrics.start(Operation::GcPlan);
        let result = async {
            principal.authorize(id)?;
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(30), async {
                let view = match observed {
                    Some(view) => view,
                    None => self.metadata.lifecycle_view(id).await?,
                };
                let report = lifecycle::plan_gc(self.blobs.as_ref(), id, &view).await?;
                self.observe_gc_metrics(&view, &report)?;
                Ok(report)
            })
            .await
            .map_err(|_| Error::Dependency("reclamation report deadline exceeded".into()))?
        }
        .await;
        observation.finish(&result);
        result
    }

    /// Authenticated native-slot retention planning. The observer supplies exact
    /// Root/cut and request evidence; no pin/job/ticket transition or deletion
    /// is authorized by this read-only report.
    pub async fn gc_slot_plan(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<lifecycle::SlotClosureGcReport> {
        let observation = self.metrics.start(Operation::GcPlan);
        let result = async {
            principal.authorize(id)?;
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(30), async {
                let report = lifecycle::plan_slot_closure(
                    self.blobs.as_ref(),
                    id,
                    &self.metadata.slot_closure(id).await?,
                )
                .await?;
                self.observe_gc_metrics(&report.observation.lifecycle, &report.report)?;
                Ok(report)
            })
            .await
            .map_err(|_| Error::Dependency("reclamation report deadline exceeded".into()))?
        }
        .await;
        observation.finish(&result);
        result
    }

    pub fn metrics(&self) -> Arc<Metrics> {
        self.metrics.clone()
    }
    /// Release covered WAL references atomically; physical deletion uses its ticket.
    pub async fn compact(
        &self,
        principal: &Principal,
        id: &IndexId,
        ticket_id: &str,
    ) -> Result<RetirementTicket> {
        let observation = self.metrics.start(Operation::Compact);
        let result = async {
            principal.authorize(id)?;
            validate_ticket_id(ticket_id)?;
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(30), async {
                self.metadata.compact_current(id, ticket_id).await
            })
            .await
            .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }

    pub async fn compact_if_needed(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<Option<RetirementTicket>> {
        self.check_compaction(principal, id)
            .await
            .map(|(ticket, _)| ticket)
    }

    /// Return the observed view only when no compaction mutation was attempted.
    pub(super) async fn check_compaction(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<(Option<RetirementTicket>, Option<LifecycleView>)> {
        let visit = self.check_compaction_inner(principal, id);
        if crate::read_trace::active() {
            s3v_objstore::trace_retirement_visit(s3v_objstore::with_wal_retirement_index(
                id,
                self.bounded_wal_retirement,
                visit,
            ))
            .await
        } else if self.bounded_wal_retirement {
            s3v_objstore::with_wal_retirement_index(id, self.bounded_wal_retirement, visit).await
        } else {
            visit.await
        }
    }

    pub(super) async fn check_compaction_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<(Option<RetirementTicket>, Option<LifecycleView>)> {
        principal.authorize(id)?;
        let view = {
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(30), self.metadata.compaction_planning_view(id))
                .await
                .map_err(|_| Error::Dependency("compaction metadata deadline exceeded".into()))
                .and_then(|result| result)
                .inspect_err(|error| {
                    if crate::read_trace::active() {
                        eprintln!(
                            "{}",
                            serde_json::json!({"event":"retirement_visit","stage":"view_failed","retirement_visit_id":s3v_objstore::retirement_visit_id(),
                            "cause":crate::read_trace::maintenance_error_cause(error),
                            "index":id, "unix_time_ms":crate::read_trace::unix_time_ms()})
                        );
                    }
                })?
        };
        let checkpoint = view
            .current
            .manifest
            .as_ref()
            .map_or(0, |m| m.indexed_through);
        let mut floor = checkpoint;
        for pin in &view.pins {
            floor = floor.min(
                pin.snapshot
                    .manifest
                    .as_ref()
                    .map_or(0, |m| m.indexed_through),
            );
        }
        for job in &view.jobs {
            if matches!(job.record.phase, JobPhase::Queued | JobPhase::Running) {
                floor = floor.min(
                    job.record
                        .base
                        .manifest
                        .as_ref()
                        .map_or(0, |m| m.indexed_through),
                );
            }
        }
        let archive = view
            .jobs
            .iter()
            .any(|job| matches!(job.record.phase, JobPhase::Completed | JobPhase::Failed));
        let refresh_compacted_cut = view.current.slot_cut.as_ref().is_some_and(|cut| {
            cut.compaction_generation != 0
                && view
                    .current
                    .manifest
                    .as_ref()
                    .is_some_and(|manifest| manifest.generation > cut.compaction_generation)
        });
        let trace = |stage: &'static str, cause: Option<&'static str>| {
            if crate::read_trace::active() {
                eprintln!(
                    "{}",
                    serde_json::json!({"event":"retirement_visit","stage":stage,"index":id,"retirement_visit_id":s3v_objstore::retirement_visit_id(),"cause":cause,
                    "revision":view.revision,"cursor":view.current.cursor,"indexed_through":checkpoint,
                    "wal_floor":view.current.wal_floor,"eligible_floor":floor,"archive":archive,"refresh":refresh_compacted_cut,
                    "unix_time_ms":crate::read_trace::unix_time_ms()})
                );
            }
        };
        trace(
            if floor > view.current.wal_floor {
                "covered"
            } else if archive || refresh_compacted_cut {
                "archive_or_refresh"
            } else if floor < checkpoint {
                "wait_protection"
            } else {
                "wait_checkpoint"
            },
            None,
        );
        self.metrics.observe_compaction(&view, checkpoint, floor);
        if floor <= view.current.wal_floor && !archive && !refresh_compacted_cut {
            return Ok((None, Some(view)));
        }
        if self.compaction_worker_claims {
            let _permit = self.admit().inspect_err(|error| {
                trace(
                    "selection_admission_failed",
                    Some(crate::read_trace::maintenance_error_cause(error)),
                );
            })?;
            let observation = self.metrics.start(Operation::Compact);
            let result = tokio::time::timeout(
                Duration::from_secs(30),
                self.metadata.compact_scheduled(id, view.revision),
            )
            .await;
            let cause = match &result {
                Err(_) => Some("selection_timeout"),
                Ok(Err(error)) => Some(crate::read_trace::maintenance_error_cause(error)),
                Ok(Ok(_)) => None,
            };
            let result = result.unwrap_or(Err(Error::UnknownOutcome));
            trace(
                match &result {
                    Ok(Some(_)) => "selected",
                    Ok(None) => "deferred",
                    Err(_) => "selection_failed",
                },
                cause,
            );
            observation.finish(&result);
            return result.map(|ticket| (ticket, None));
        }
        self.compact(principal, id, &uuid::Uuid::new_v4().to_string())
            .await
            .map(|ticket| (Some(ticket), None))
    }

    /// Retire the selected generations and return the primary ticket.
    /// Large closures also enqueue continuation tickets at the same revision.
    pub async fn retire_manifests(
        &self,
        principal: &Principal,
        id: &IndexId,
        ticket_id: &str,
        generations: &[u64],
    ) -> Result<RetirementTicket> {
        self.retire_manifest_group(principal, id, ticket_id, generations, false)
            .await
    }

    pub(super) async fn retire_manifest_group(
        &self,
        principal: &Principal,
        id: &IndexId,
        ticket_id: &str,
        generations: &[u64],
        prioritize_wal: bool,
    ) -> Result<RetirementTicket> {
        let observation = self.metrics.start(Operation::RetireManifests);
        let result = async {
            principal.authorize(id)?;
            validate_ticket_id(ticket_id)?;
            let mut generations = generations.to_vec();
            generations.sort_unstable();
            if generations.is_empty() || generations.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(Error::Invalid(
                    "retirement requires distinct generations".into(),
                ));
            }
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(30), async {
                // Reconcile the original immutable authority before attempting a new view.
                match self.metadata.retirement_ticket(id, ticket_id).await {
                    Ok(ticket) => {
                        if ticket.kind != RetirementKind::Manifests
                            || ticket.generations != generations
                        {
                            return Err(Error::IdempotencyConflict);
                        }
                        return Ok(ticket);
                    }
                    Err(Error::NotFound) => {}
                    Err(error) => return Err(error),
                }
                let view = self.metadata.lifecycle_view(id).await?;
                let objects =
                    lifecycle::prepare_retirement(self.blobs.as_ref(), id, &view, &generations)
                        .await?;
                let request = crate::metadata::RetirementRequest {
                    id,
                    ticket_id,
                    expected_revision: view.revision,
                    generations: &generations,
                    objects: &objects,
                };
                if prioritize_wal {
                    self.metadata
                        .retire_manifests_with_wal_priority(request)
                        .await
                } else {
                    self.metadata.retire_manifests(request).await
                }
            })
            .await
            .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }

    /// Durable tickets are authority; a dry-run report can never be passed here.
    pub async fn delete_retired(
        &self,
        principal: &Principal,
        id: &IndexId,
        ticket_id: &str,
    ) -> Result<RetirementTicket> {
        let observation = self.metrics.start(Operation::DeleteRetired);
        let result = async {
            principal.authorize(id)?;
            validate_ticket_id(ticket_id)?;
            let _background = self
                .background
                .try_acquire()
                .map_err(|_| Error::Capacity("background operations".into()))?;
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(900), async {
                self.drain_retirement_ticket(id, ticket_id, None).await?;
                self.metadata.retirement_ticket(id, ticket_id).await
            })
            .await
            .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }

    pub(super) async fn advance_retirement_batch(
        &self,
        id: &IndexId,
        ticket_id: &str,
        batch_start: usize,
        next_object: usize,
    ) -> Result<()> {
        let observation = self.metrics.start(Operation::AdvanceRetirementTicket);
        let result = self
            .metadata
            .advance_retirement_ticket_to(id, ticket_id, batch_start, next_object)
            .await;
        observation.finish(&result);
        result
    }

    pub(super) async fn drain_retirement_ticket(
        &self,
        id: &IndexId,
        ticket_id: &str,
        stopped: Option<&tokio::sync::watch::Receiver<bool>>,
    ) -> Result<bool> {
        Ok(matches!(
            self.drain_retirement_ticket_with_grace_limit(id, ticket_id, stopped, None, None)
                .await?,
            TicketDrainOutcome::Completed
        ))
    }

    async fn drain_retirement_ticket_with_grace_limit(
        &self,
        id: &IndexId,
        ticket_id: &str,
        stopped: Option<&tokio::sync::watch::Receiver<bool>>,
        grace_wait_limit: Option<Duration>,
        batch_deadline: Option<tokio::time::Instant>,
    ) -> Result<TicketDrainOutcome> {
        let ticket = self.metadata.retirement_ticket(id, ticket_id).await?;
        lifecycle::validate_retirement_ticket(id, &ticket)?;
        if ticket.completed {
            return Ok(TicketDrainOutcome::Completed);
        }
        let started = crate::read_trace::enabled().then(std::time::Instant::now);
        let record = |stage: &str, position: usize, error: Option<&Error>| {
            if let Some(started) = started {
                eprintln!(
                    "{}",
                    serde_json::json!({
                        "event":"retirement_ticket_drain","index":id,"revision":ticket.revision,
                        "ticket_id":ticket.ticket_id,"kind":ticket.kind,"stage":stage,"position":position,
                        "objects":ticket.objects.len(),"elapsed_us":started.elapsed().as_micros(),
                        "unix_time_ms":crate::read_trace::unix_time_ms(),
                        "cause":error.map(crate::read_trace::maintenance_error_cause),
                    })
                );
            }
        };
        record("started", ticket.next_object, None);
        if ticket.next_object < ticket.objects.len() {
            let _grace = crate::read_trace::phase("retirement_grace_wait");
            // When inline-draining with a bounded grace limit, finish durable grace
            // initialization uncancelled before checking remaining time so slow metadata
            // writes are never aborted mid-flight and reported as ordinary deferral.
            if let Some(limit) = grace_wait_limit
                && let Some(remaining_ms) = self
                    .metadata
                    .retirement_grace_remaining_ms(id, ticket_id)
                    .await
                    .inspect_err(|e| record("grace_failed", ticket.next_object, Some(e)))?
                && Duration::from_millis(remaining_ms) > limit
            {
                crate::read_trace::event("retirement_grace_deferred");
                record("grace_deferred", ticket.next_object, None);
                return Ok(TicketDrainOutcome::DeferredGrace);
            }
            let wait = self.metadata.await_retirement_grace(id, ticket_id);
            match stopped {
                Some(stopped) => {
                    let mut stopped = stopped.clone();
                    // A stopped worker leaves this ticket pending. Once deletion starts,
                    // the active drain still owns the DELETE and durable progress updates.
                    tokio::select! {
                        biased;
                        _ = async {
                            if stopped.wait_for(|&stop| stop).await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        } => {
                            crate::read_trace::event("retirement_grace_interrupted");
                            record("interrupted_grace", ticket.next_object, None);
                            return Ok(TicketDrainOutcome::Stopped);
                        }
                        ready = wait => { ready.inspect_err(|e| record("grace_failed", ticket.next_object, Some(e)))?; }
                    }
                }
                None => {
                    wait.await
                        .inspect_err(|e| record("grace_failed", ticket.next_object, Some(e)))?;
                }
            }
        }
        record("ready", ticket.next_object, None);
        let batch_size = self.retirement_delete_batch.max(1);
        let concurrency = self.retirement_delete_concurrency.max(1).min(batch_size);
        let mut position = ticket.next_object;
        while position < ticket.objects.len() {
            let batch_start = position;
            let batch_end = (batch_start + batch_size).min(ticket.objects.len());
            let mut deleted_in_batch = 0usize;
            while position < batch_end {
                if stopped.is_some_and(|stop| *stop.borrow())
                    || batch_deadline.is_some_and(|d| tokio::time::Instant::now() >= d)
                {
                    let reason = if batch_deadline.is_some_and(|d| tokio::time::Instant::now() >= d)
                    {
                        TicketDrainOutcome::HitSoftDeadline
                    } else {
                        TicketDrainOutcome::Stopped
                    };
                    if deleted_in_batch > 0 {
                        let _ = self
                            .advance_retirement_batch(
                                id,
                                ticket_id,
                                batch_start,
                                batch_start + deleted_in_batch,
                            )
                            .await
                            .inspect_err(|e| record("advance_failed", batch_start, Some(e)));
                    }
                    crate::read_trace::event("retirement_drain_interrupted");
                    record("interrupted_drain", batch_start + deleted_in_batch, None);
                    return Ok(reason);
                }
                let wave_end = (position + concurrency).min(batch_end);
                if !self
                    .maintenance_io_limiter
                    .acquire_with_deadline(
                        crate::maintenance_io::MaintenanceIoKind::Delete,
                        (wave_end - position) as u64,
                        0,
                        batch_deadline,
                    )
                    .await
                {
                    if deleted_in_batch > 0 {
                        let _ = self
                            .advance_retirement_batch(
                                id,
                                ticket_id,
                                batch_start,
                                batch_start + deleted_in_batch,
                            )
                            .await
                            .inspect_err(|e| record("advance_failed", batch_start, Some(e)));
                    }
                    crate::read_trace::event("retirement_drain_interrupted");
                    record("interrupted_drain", batch_start + deleted_in_batch, None);
                    return Ok(TicketDrainOutcome::HitSoftDeadline);
                }
                let outcomes = futures::future::join_all(
                    ticket.objects[position..wave_end]
                        .iter()
                        .map(|object| self.blobs.delete(id, object)),
                )
                .await;
                let mut prefix_ok = 0usize;
                let mut counting_prefix = true;
                let mut first_err: Option<Error> = None;
                for outcome in outcomes {
                    match outcome {
                        Ok(()) => {
                            if counting_prefix {
                                prefix_ok += 1;
                            }
                        }
                        Err(error) => {
                            counting_prefix = false;
                            if first_err.is_none() {
                                first_err = Some(error);
                            }
                        }
                    }
                }
                if prefix_ok > 0 {
                    self.metrics.observe_deleted_objects(prefix_ok as u64);
                }
                deleted_in_batch += prefix_ok;
                position += prefix_ok;
                if let Some(error) = first_err {
                    record("delete_failed", position, Some(&error));
                    if deleted_in_batch > 0 {
                        let _ = self
                            .advance_retirement_batch(
                                id,
                                ticket_id,
                                batch_start,
                                batch_start + deleted_in_batch,
                            )
                            .await
                            .inspect_err(|e| record("advance_failed", batch_start, Some(e)));
                    }
                    return Err(error);
                }
            }
            self.advance_retirement_batch(id, ticket_id, batch_start, batch_end)
                .await
                .inspect_err(|e| record("advance_failed", batch_start, Some(e)))?;
        }
        let observation = self.metrics.start(Operation::CompleteRetirementTicket);
        let result = self
            .metadata
            .complete_retirement_ticket(id, ticket_id)
            .await;
        observation.finish(&result);
        match &result {
            Ok(()) => record("completed", ticket.objects.len(), None),
            Err(error) => record("completion_failed", ticket.objects.len(), Some(error)),
        }
        result.map(|()| TicketDrainOutcome::Completed)
    }

    #[cfg(test)]
    pub(crate) async fn drain_pending_batch(
        &self,
        principal: &Principal,
        id: &IndexId,
        closed: bool,
        stopped: Option<&tokio::sync::watch::Receiver<bool>>,
    ) -> Result<usize> {
        self.drain_pending_batch_with_grace_limit(principal, id, closed, stopped, None, None)
            .await
            .map(|drain| drain.drained)
    }

    /// Drains already-ready retirement tickets without blocking dirty-shard compaction
    /// on young tickets whose grace deadline has not yet elapsed, and stops starting
    /// new tickets once `budget` elapses so recovery cannot monopolize worker slots.
    pub(crate) async fn drain_ready_pending_batch(
        &self,
        principal: &Principal,
        id: &IndexId,
        stopped: Option<&tokio::sync::watch::Receiver<bool>>,
        budget: Duration,
    ) -> Result<usize> {
        let deadline = tokio::time::Instant::now() + budget;
        self.drain_pending_batch_with_grace_limit(
            principal,
            id,
            false,
            stopped,
            Some(Duration::from_millis(500)),
            Some(deadline),
        )
        .await
        .map(|drain| drain.drained)
    }

    /// Drains already-ready retirement tickets without blocking active cleanup
    /// on young tickets whose grace deadline has not yet elapsed, and stops
    /// cooperatively at `soft_deadline` before the outer `item_timeout` fires.
    pub(crate) async fn drain_active_cleanup_batch_with_deadline(
        &self,
        principal: &Principal,
        id: &IndexId,
        stopped: Option<&tokio::sync::watch::Receiver<bool>>,
        soft_deadline: tokio::time::Instant,
    ) -> Result<ActiveCleanupDrain> {
        self.drain_pending_batch_with_grace_limit(
            principal,
            id,
            false,
            stopped,
            Some(Duration::ZERO),
            Some(soft_deadline),
        )
        .await
    }

    async fn drain_pending_batch_with_grace_limit(
        &self,
        principal: &Principal,
        id: &IndexId,
        closed: bool,
        stopped: Option<&tokio::sync::watch::Receiver<bool>>,
        grace_wait_limit: Option<Duration>,
        batch_deadline: Option<tokio::time::Instant>,
    ) -> Result<ActiveCleanupDrain> {
        let _timing = crate::read_trace::phase("drain_pending_tickets");
        principal.authorize(id)?;
        let meta_timeout = batch_deadline
            .map(|d| {
                d.saturating_duration_since(tokio::time::Instant::now())
                    .min(Duration::from_secs(30))
            })
            .unwrap_or(Duration::from_secs(30));
        if meta_timeout.is_zero() {
            return Ok(ActiveCleanupDrain {
                drained: 0,
                queue_clear: false,
                deferred_grace: false,
                hit_soft_deadline: true,
            });
        }
        let view = {
            let _permit = self.admit()?;
            tokio::time::timeout(meta_timeout, async {
                if closed {
                    self.metadata.retired_lifecycle_view(id).await.map(Some)
                } else if self.metadata.resource_retirement(id).await?.is_some() {
                    Ok(None)
                } else {
                    self.metadata.lifecycle_view(id).await.map(Some)
                }
            })
            .await
            .map_err(|_| Error::Dependency("cleanup metadata deadline exceeded".into()))??
        };
        let Some(mut view) = view else {
            return Ok(ActiveCleanupDrain {
                drained: 0,
                queue_clear: false,
                deferred_grace: false,
                hit_soft_deadline: false,
            });
        };
        const TICKETS_PER_CYCLE: usize = 16;
        let total_pending = view.pending_tickets.len();
        let limit = total_pending.min(TICKETS_PER_CYCLE);
        if total_pending == 0 {
            return Ok(ActiveCleanupDrain {
                drained: 0,
                queue_clear: true,
                deferred_grace: false,
                hit_soft_deadline: false,
            });
        }
        sort_pending_tickets_wal_first(&mut view.pending_tickets);
        let _background = self
            .background
            .try_acquire()
            .map_err(|_| Error::Capacity("background operations".into()))?;
        let _permit = self.admit()?;
        tokio::time::timeout(Duration::from_secs(900), async {
            // All selected tickets were already durable before the grace
            // interval starts. Later tickets wait for a subsequent cycle.
            // `batch_deadline` is checked between deletion waves and between
            // tickets so durable progress updates complete before the outer timeout.
            let mut drained = 0;
            let mut deferred_grace = false;
            let mut hit_soft_deadline = false;
            for ticket in view.pending_tickets.iter().take(limit) {
                if batch_deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
                    hit_soft_deadline = true;
                    break;
                }
                if stopped.is_some_and(|stopped| *stopped.borrow()) {
                    break;
                }
                // Once any ticket is still inside grace, probe remaining tickets
                // with zero wait so WAL-first ordering never head-of-line blocks
                // expired Manifests tickets behind a young WalCompaction ticket
                // and inline drain never multiplies grace sleeps.
                let ticket_grace_wait = if deferred_grace {
                    Some(Duration::ZERO)
                } else {
                    grace_wait_limit
                };
                match self
                    .drain_retirement_ticket_with_grace_limit(
                        id,
                        &ticket.ticket_id,
                        stopped,
                        ticket_grace_wait,
                        batch_deadline,
                    )
                    .await?
                {
                    TicketDrainOutcome::Completed => {
                        drained += 1;
                    }
                    TicketDrainOutcome::DeferredGrace => {
                        deferred_grace = true;
                        continue;
                    }
                    TicketDrainOutcome::HitSoftDeadline => {
                        hit_soft_deadline = true;
                        break;
                    }
                    TicketDrainOutcome::Stopped => {
                        break;
                    }
                }
            }
            Ok(ActiveCleanupDrain {
                drained,
                queue_clear: drained == total_pending,
                deferred_grace,
                hit_soft_deadline,
            })
        })
        .await
        .map_err(|_| Error::UnknownOutcome)?
    }

    pub async fn delete_one_pending(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<Option<RetirementTicket>> {
        principal.authorize(id)?;
        let view = {
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(30), async {
                if self.metadata.resource_retirement(id).await?.is_some() {
                    self.metadata.retired_lifecycle_view(id).await
                } else {
                    self.metadata.lifecycle_view(id).await
                }
            })
            .await
            .map_err(|_| Error::Dependency("cleanup metadata deadline exceeded".into()))??
        };
        match view
            .pending_tickets
            .iter()
            .min_by_key(|ticket| ticket.revision)
        {
            Some(ticket) => self
                .delete_retired(principal, id, &ticket.ticket_id)
                .await
                .map(Some),
            None => Ok(None),
        }
    }

    pub async fn reap_readers(&self, principal: &Principal, id: &IndexId) -> Result<usize> {
        self.reap_readers_with_timeout(principal, id, Duration::from_secs(30))
            .await
    }

    async fn reap_readers_with_timeout(
        &self,
        principal: &Principal,
        id: &IndexId,
        timeout: Duration,
    ) -> Result<usize> {
        let observation = self.metrics.start(Operation::ReapReaders);
        let result = async {
            principal.authorize(id)?;
            let _permit = self.admit()?;
            tokio::time::timeout(timeout, self.metadata.reap_expired_readers(id))
                .await
                .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }

    /// Advance bounded cleanup of a permanently closed internal index identity.
    pub async fn retired_worker_cycle(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<ResourceCleanup> {
        self.retired_worker_cycle_with_stop(principal, id, None)
            .await
    }

    pub(crate) async fn retired_worker_cycle_with_stop(
        &self,
        principal: &Principal,
        id: &IndexId,
        stopped: Option<&tokio::sync::watch::Receiver<bool>>,
    ) -> Result<ResourceCleanup> {
        self.retired_worker_cycle_with_deadline(principal, id, stopped, None)
            .await
    }

    pub(crate) async fn retired_worker_cycle_with_deadline(
        &self,
        principal: &Principal,
        id: &IndexId,
        stopped: Option<&tokio::sync::watch::Receiver<bool>>,
        soft_deadline: Option<tokio::time::Instant>,
    ) -> Result<ResourceCleanup> {
        let observation = self.metrics.start(Operation::ResourceCleanup);
        let remaining_meta = || {
            soft_deadline
                .map(|d| {
                    d.saturating_duration_since(tokio::time::Instant::now())
                        .min(Duration::from_secs(30))
                })
                .unwrap_or(Duration::from_secs(30))
        };
        let incomplete = || ResourceCleanup {
            completed: false,
            remaining_wal_batches: 0,
            remaining_generations: 0,
            pending_tickets: 1,
            protected_pins: 0,
        };
        let result = async {
            principal.authorize(id)?;
            let meta_budget = remaining_meta();
            if meta_budget.is_zero() {
                return Ok(incomplete());
            }
            {
                let _permit = self.admit()?;
                let retirement =
                    tokio::time::timeout(meta_budget, self.metadata.resource_retirement(id))
                        .await
                        .map_err(|_| {
                            Error::Dependency("retired resource status deadline exceeded".into())
                        })??;
                if retirement.is_none() {
                    return Err(Error::Invalid("resource is not retired".into()));
                }
                self.evict_index_cache(id);
            }
            let reap_budget = remaining_meta();
            if reap_budget.is_zero() {
                return Ok(incomplete());
            }
            self.reap_readers_with_timeout(principal, id, reap_budget)
                .await?;
            // Drain already-queued pending tickets BEFORE manifest planning so ready
            // tickets (WAL compaction ahead of manifests) reclaim capacity immediately
            // without wasting manifest-tree GETs first.
            // Pass `soft_deadline` so draining stops cleanly between tickets before the outer
            // maintenance item_timeout fires, preserving durable progress without cancelling.
            // Pass `grace_wait_limit = Some(Duration::ZERO)` when `soft_deadline` is set so
            // young tickets durably initialize grace and defer cleanly instead of blocking
            // until the outer `item_timeout` cancels the cycle (root cause of the 97%
            // retirement timeout loop observed on `1.5.78`).
            let drain = self
                .drain_pending_batch_with_grace_limit(
                    principal,
                    id,
                    true,
                    stopped,
                    soft_deadline.map(|_| Duration::ZERO),
                    soft_deadline,
                )
                .await?;
            if drain.hit_soft_deadline || stopped.is_some_and(|s| *s.borrow()) {
                return Ok(incomplete());
            }
            let plan_budget = remaining_meta();
            if plan_budget.is_zero() {
                return Ok(incomplete());
            }
            enum PlanOutcome {
                Continue,
                EarlyReturn(ResourceCleanup),
            }
            let plan_outcome = async {
                let _background = self
                    .background
                    .try_acquire()
                    .map_err(|_| Error::Capacity("background operations".into()))?;
                let _permit = self.admit()?;
                let check_budget = remaining_meta();
                if check_budget.is_zero() {
                    return Ok(PlanOutcome::EarlyReturn(incomplete()));
                }
                let retired =
                    tokio::time::timeout(check_budget, self.metadata.resource_retirement(id))
                        .await
                        .map_err(|_| {
                            Error::Dependency("retired resource status deadline exceeded".into())
                        })??;
                if retired.is_none() {
                    return Err(Error::Invalid("resource is not retired".into()));
                }
                let view_budget = remaining_meta();
                if view_budget.is_zero() {
                    return Ok(PlanOutcome::EarlyReturn(incomplete()));
                }
                let view =
                    tokio::time::timeout(view_budget, self.metadata.retired_lifecycle_view(id))
                        .await
                        .map_err(|_| {
                            Error::Dependency("retired resource status deadline exceeded".into())
                        })??;
                if view.pending_tickets.len() >= s3v_commit::MAX_PENDING_RETIREMENT_TICKETS {
                    return Ok(PlanOutcome::EarlyReturn(ResourceCleanup {
                        completed: false,
                        remaining_wal_batches: view.current.wal.len(),
                        remaining_generations: view.retained_manifests.len(),
                        pending_tickets: view.pending_tickets.len(),
                        protected_pins: view.pins.len(),
                    }));
                }
                let (wal_through, closure) = match crate::resource_lifecycle::plan_verified_closed_retirement_with_deadline(
                    self.blobs.as_ref(),
                    id,
                    &view,
                    soft_deadline,
                )
                .await?
                {
                    crate::resource_lifecycle::ClosedRetirementPlanOutcome::Planned {
                        wal_through,
                        closure,
                    } => (wal_through, closure),
                    crate::resource_lifecycle::ClosedRetirementPlanOutcome::DeadlineExceeded => {
                        return Ok(PlanOutcome::EarlyReturn(incomplete()));
                    }
                };
                if wal_through > view.current.wal_floor {
                    let write_budget = remaining_meta();
                    if write_budget.is_zero() {
                        return Ok(PlanOutcome::EarlyReturn(incomplete()));
                    }
                    // WAL-first, single-inspect: enqueue WAL retirement and finish this cycle
                    // as incomplete without re-scanning all retained manifests a second time.
                    match tokio::time::timeout(
                        write_budget,
                        self.metadata.retire_closed_wal(
                            id,
                            &uuid::Uuid::new_v4().to_string(),
                            view.revision,
                        ),
                    )
                    .await
                    .map_err(|_| Error::UnknownOutcome)?
                    {
                        Ok(_) => return Ok(PlanOutcome::Continue),
                        Err(Error::Capacity(message))
                            if message == s3v_commit::PENDING_RETIREMENT_CAPACITY =>
                        {
                            return Ok(PlanOutcome::EarlyReturn(incomplete()));
                        }
                        Err(err) => return Err(err),
                    }
                }
                if let Some(closure) = closure {
                    let write_budget = remaining_meta();
                    if write_budget.is_zero() {
                        return Ok(PlanOutcome::EarlyReturn(incomplete()));
                    }
                    match tokio::time::timeout(
                        write_budget,
                        self.metadata.retire_verified_closed_manifest(
                            &closure,
                            &uuid::Uuid::new_v4().to_string(),
                        ),
                    )
                    .await
                    .map_err(|_| Error::UnknownOutcome)?
                    {
                        Ok(_) => {}
                        Err(Error::Capacity(message))
                            if message == s3v_commit::PENDING_RETIREMENT_CAPACITY =>
                        {
                            return Ok(PlanOutcome::EarlyReturn(incomplete()));
                        }
                        Err(err) => return Err(err),
                    }
                }
                Ok::<_, Error>(PlanOutcome::Continue)
            }
            .await?;
            if let PlanOutcome::EarlyReturn(cleanup) = plan_outcome {
                return Ok(cleanup);
            }
            let view_budget = remaining_meta();
            if view_budget.is_zero() {
                return Ok(incomplete());
            }
            let _permit = self.admit()?;
            let view = tokio::time::timeout(view_budget, self.metadata.retired_lifecycle_view(id))
                .await
                .map_err(|_| {
                    Error::Dependency("retired resource status deadline exceeded".into())
                })??;
            Ok(ResourceCleanup {
                completed: view.current.wal.is_empty()
                    && view.retained_manifests.is_empty()
                    && view.pending_tickets.is_empty()
                    && view.pins.is_empty(),
                remaining_wal_batches: view.current.wal.len(),
                remaining_generations: view.retained_manifests.len(),
                pending_tickets: view.pending_tickets.len(),
                protected_pins: view.pins.len(),
            })
        }
        .await;
        observation.finish(&result);
        result
    }

    pub async fn worker_cycle(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
    ) -> Result<WorkerTick> {
        if let Some(tick) = self.open_worker_cycle(principal, id, owner, None).await? {
            return Ok(tick);
        }
        let retirement = self.retired_worker_cycle(principal, id).await?;
        Ok(WorkerTick {
            job_id: None,
            manifest: None,
            busy: !retirement.completed,
            retirement: Some(retirement),
        })
    }

    pub(crate) async fn open_worker_cycle(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
        cadence: Option<CheckpointCadence>,
    ) -> Result<Option<WorkerTick>> {
        self.open_worker_cycle_observed(principal, id, owner, cadence)
            .await
            .map(|(tick, _)| tick)
    }

    pub(crate) async fn open_worker_cycle_observed(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
        cadence: Option<CheckpointCadence>,
    ) -> Result<(Option<WorkerTick>, bool)> {
        principal.authorize(id)?;
        query::validate_request_id(owner)?;
        let action = {
            let _permit = self.admit()?;
            tokio::time::timeout(
                Duration::from_secs(30),
                self.metadata.open_worker_action(id),
            )
            .await
            .map_err(|_| Error::Dependency("worker resource status deadline exceeded".into()))??
        };
        match action {
            crate::metadata::OpenWorkerAction::SkipClosed => return Ok((None, false)),
            crate::metadata::OpenWorkerAction::ReapThenRun => {
                crate::read_trace::time("reap_readers", self.reap_readers(principal, id)).await?;
            }
            crate::metadata::OpenWorkerAction::Run => {}
        }
        let indexing = if self.delegated_maintenance.contains(id) {
            Ok(WorkerTick::default())
        } else {
            crate::read_trace::time(
                "checkpoint_worker_tick",
                self.worker_tick_with_cadence(principal, id, owner, cadence),
            )
            .await
        };
        // Cleanup makes independent progress during an indexing dependency outage.
        let cleanup = crate::read_trace::time(
            "maintain_open",
            self.maintain_open(
                principal,
                id,
                cadence.is_none(),
                indexing.as_ref().is_ok_and(|tick| tick.manifest.is_some()),
            ),
        )
        .await;
        let result = indexing?;
        let observed_cursor = cleanup?;
        let behind = result
            .manifest
            .as_ref()
            .is_some_and(|m| observed_cursor > m.indexed_through);
        Ok((Some(result), behind))
    }

    /// Maintenance admission never runs ingestion/indexing jobs or publishes new checkpoints.
    pub async fn maintenance_cycle(
        &self,
        principal: &Principal,
        id: &IndexId,
    ) -> Result<WorkerTick> {
        principal.authorize(id)?;
        let retired = {
            let _permit = self.admit()?;
            tokio::time::timeout(
                Duration::from_secs(30),
                self.metadata.resource_retirement(id),
            )
            .await
            .map_err(|_| {
                Error::Dependency("maintenance resource status deadline exceeded".into())
            })??
        };
        if retired.is_some() {
            let retirement = self.retired_worker_cycle(principal, id).await?;
            return Ok(WorkerTick {
                job_id: None,
                manifest: None,
                busy: !retirement.completed,
                retirement: Some(retirement),
            });
        }
        self.reap_readers(principal, id).await?;
        self.maintain_open(principal, id, true, false).await?;
        Ok(WorkerTick {
            job_id: None,
            manifest: None,
            busy: false,
            retirement: None,
        })
    }
    pub(super) async fn maintain_open(
        &self,
        principal: &Principal,
        id: &IndexId,
        delete_inline: bool,
        published_checkpoint: bool,
    ) -> Result<u64> {
        let compacting = if self.delegated_maintenance.contains(id) {
            Ok((None, None))
        } else {
            crate::read_trace::time("compact_wal", self.check_compaction(principal, id)).await
        };
        let (compacting, observed) = match compacting {
            Ok((_, view)) => (Ok(()), view),
            Err(error) => (Err(error), None),
        };
        let retirement = crate::read_trace::phase("plan_retirement");
        let retiring = async {
            let report = self.gc_plan_observed(principal, id, observed).await?;
            let pending_tickets = report.counts.pending_tickets;
            if self.wal_ticket_priority {
                self.retire_scheduled_group(principal, id, &report, published_checkpoint)
                    .await?;
            } else if !report.retireable_generations.is_empty() {
                self.retire_manifests(
                    principal,
                    id,
                    &uuid::Uuid::new_v4().to_string(),
                    &report.retireable_generations[..1],
                )
                .await?;
            }
            Result::<(u64, usize)>::Ok((report.observed_cursor, pending_tickets))
        }
        .await;
        drop(retirement);
        let compacting_hit_retention_cap = matches!(
            &compacting,
            Err(Error::Capacity(msg))
                if msg == s3v_commit::PENDING_RETIREMENT_CAPACITY
                    || msg == "retained lifecycle jobs"
                    || msg == "retained manifest generations"
        );
        let pending_tickets = retiring.as_ref().map(|(_, n)| *n).unwrap_or(0);
        // Even a full pending-ticket queue must drain rather than deadlock.
        // Dirty-shard compactions also drain inline once tickets accumulate or a
        // retention cap is hit so continuously written shards cannot build unbounded
        // lifecycle metadata debt between catalog sweeps.
        let deleting = if delete_inline {
            self.delete_one_pending(principal, id).await.map(|_| ())
        } else if pending_tickets >= 4 || compacting_hit_retention_cap {
            match self
                .drain_ready_pending_batch(principal, id, None, Duration::from_secs(30))
                .await
            {
                Ok(_) => Ok(()),
                Err(Error::Capacity(msg)) if msg == "background operations" => Ok(()),
                Err(err) => Err(err),
            }
        } else {
            Ok(())
        };
        compacting?;
        let (cursor, _) = retiring?;
        deleting?;
        Ok(cursor)
    }

    pub(super) async fn retire_scheduled_group(
        &self,
        principal: &Principal,
        id: &IndexId,
        report: &GcReport,
        published_checkpoint: bool,
    ) -> Result<()> {
        const GROUP: usize = 4;
        if report.counts.pending_tickets == s3v_commit::MAX_PENDING_RETIREMENT_TICKETS {
            return Ok(());
        }
        let generations: Vec<_> = report
            .retireable_generations
            .iter()
            .copied()
            .filter(|generation| Some(*generation) != report.selected_cut_generation)
            .take(GROUP)
            .collect();
        if generations.is_empty() || (published_checkpoint && generations.len() < GROUP) {
            return Ok(());
        }
        let ticket_id = uuid::Uuid::new_v4().to_string();
        let mut count = generations.len();
        loop {
            match self
                .retire_manifest_group(principal, id, &ticket_id, &generations[..count], true)
                .await
            {
                Ok(_) => return Ok(()),
                // Only definite pre-publication capacity failures may shrink the group.
                Err(Error::Capacity(reason))
                    if count > 1
                        && (reason == "retirement closure exceeds object limit"
                            || reason == s3v_commit::WAL_TICKET_RESERVED
                            || reason == s3v_commit::PENDING_RETIREMENT_CAPACITY) =>
                {
                    count /= 2;
                }
                Err(Error::Capacity(reason)) if reason == s3v_commit::WAL_TICKET_RESERVED => {
                    return Ok(());
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Poll authoritative state, running at most one job per call.
    pub async fn worker_tick(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
    ) -> Result<WorkerTick> {
        self.worker_tick_with_cadence(principal, id, owner, None)
            .await
    }

    pub(super) async fn worker_tick_with_cadence(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
        cadence: Option<CheckpointCadence>,
    ) -> Result<WorkerTick> {
        let observation = self.metrics.start(Operation::WorkerTick);
        let result = async {
            principal.authorize(id)?;
            query::validate_request_id(owner)?;
            let view = {
                let _permit = self.admit()?;
                tokio::time::timeout(Duration::from_secs(30), async {
                    self.reconcile_checkpoint_failure(id).await?;
                    self.metadata.lifecycle_view(id).await
                })
                .await
                .map_err(|_| Error::Dependency("worker metadata deadline exceeded".into()))??
            };
            let lag = view
                .current
                .cursor
                .checked_sub(
                    view.current
                        .manifest
                        .as_ref()
                        .map_or(0, |m| m.indexed_through),
                )
                .ok_or_else(|| Error::Corrupt("worker manifest ahead of cursor".into()))?;
            crate::read_trace::checkpoint_event(
                id,
                "poll",
                view.current.cursor,
                view.current.cursor - lag,
            );
            self.metrics.observe_worker_state(
                lag,
                view.jobs
                    .iter()
                    .filter(|j| j.record.phase == JobPhase::Queued)
                    .count(),
                view.jobs
                    .iter()
                    .filter(|j| j.record.phase == JobPhase::Running)
                    .count(),
                view.pins.len(),
            );
            self.metrics
                .observe_pending_tickets(view.pending_tickets.len());
            let indexed = view.current.cursor - lag;
            let wal_age = self.observe_wal_debt_age(id, indexed, lag);
            let checkpoint_due = cadence.is_none_or(|cadence| {
                let mut unindexed_batches = 0usize;
                let mut unindexed_wal_bytes = 0u64;
                let mut total_wal_bytes = 0u64;
                for batch in &view.current.wal {
                    total_wal_bytes = total_wal_bytes.saturating_add(batch.object.bytes);
                    if batch.token.last_sequence > indexed {
                        unindexed_batches += 1;
                        unindexed_wal_bytes =
                            unindexed_wal_bytes.saturating_add(batch.object.bytes);
                    }
                }
                self.resource_policy.compaction.should_checkpoint(
                    view.current.manifest.is_some(),
                    cadence.flush,
                    cadence.min_batches,
                    unindexed_batches,
                    view.current.wal.len(),
                    unindexed_wal_bytes,
                    total_wal_bytes,
                    wal_age,
                )
            });
            let selected = view
                .jobs
                .iter()
                .find(|job| job.record.phase == JobPhase::Queued)
                .or_else(|| {
                    view.jobs
                        .iter()
                        .find(|job| job.record.phase == JobPhase::Running)
                });
            let job = match selected {
                Some(job) => job.record.clone(),
                None if lag > 0 && checkpoint_due => {
                    let generation = view.current.manifest.as_ref().map_or(0, |m| m.generation);
                    let base_id = format!("worker_{generation}_{}", view.current.cursor);
                    let prior = {
                        let _permit = self.admit()?;
                        tokio::time::timeout(
                            Duration::from_secs(30),
                            self.metadata.job(id, &base_id),
                        )
                        .await
                        .map_err(|_| Error::Dependency("worker receipt deadline exceeded".into()))?
                    };
                    let job_id = match prior {
                        Ok(job) if job.phase == JobPhase::Failed => {
                            format!("{base_id}_{}", uuid::Uuid::new_v4().simple())
                        }
                        Ok(_) | Err(Error::NotFound) => base_id,
                        Err(error) => {
                            crate::read_trace::checkpoint_error(id, "receipt", &error);
                            return Err(error);
                        }
                    };
                    let _permit = self.admit()?;
                    let observation = self.metrics.start(Operation::EnqueueJob);
                    let scheduled = tokio::time::timeout(
                        Duration::from_secs(30),
                        self.metadata.enqueue_scheduled_job(id, &job_id, generation),
                    )
                    .await
                    .unwrap_or(Err(Error::UnknownOutcome));
                    let scheduled = scheduled
                        .inspect_err(|e| crate::read_trace::checkpoint_error(id, "enqueue", e));
                    observation.finish(&scheduled);
                    match scheduled {
                        Ok(job) => job,
                        Err(Error::GenerationConflict) => {
                            return Ok(WorkerTick {
                                retirement: None,
                                job_id: None,
                                manifest: None,
                                busy: false,
                            });
                        }
                        Err(error) => return Err(error),
                    }
                }
                None => {
                    return Ok(WorkerTick {
                        retirement: None,
                        job_id: None,
                        manifest: None,
                        busy: false,
                    });
                }
            };
            let result = self
                .run_observed_job(principal, id, &job.job_id, owner, Some(&job))
                .await;
            let job_id = job.job_id;
            match result {
                Ok(manifest) => Ok(WorkerTick {
                    retirement: None,
                    job_id: Some(job_id),
                    manifest: Some(manifest),
                    busy: false,
                }),
                Err(Error::Fenced) => Ok(WorkerTick {
                    retirement: None,
                    job_id: Some(job_id),
                    manifest: None,
                    busy: true,
                }),
                Err(error) => Err(error),
            }
        }
        .await;
        observation.finish(&result);
        result
    }
}

fn validate_ticket_id(id: &str) -> Result<()> {
    if uuid::Uuid::parse_str(id)
        .ok()
        .is_none_or(|parsed| parsed.to_string() != id)
    {
        return Err(Error::Invalid("ticket ID must be a canonical UUID".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::{Metadata, object::ObjectMetadata};
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use bytes::Bytes;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tokio::sync::Barrier;

    struct TestClock(AtomicU64);

    impl s3v_commit::Clock for TestClock {
        fn now_ms(&self) -> s3v_commit::Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    struct ConcurrentDeleteBlobStore {
        inner: Arc<dyn BlobStore>,
        barrier: Mutex<Option<Arc<Barrier>>>,
        fail_key: Mutex<Option<String>>,
    }

    impl ConcurrentDeleteBlobStore {
        fn new(inner: Arc<dyn BlobStore>, barrier: Option<Arc<Barrier>>) -> Self {
            Self {
                inner,
                barrier: Mutex::new(barrier),
                fail_key: Mutex::new(None),
            }
        }
    }

    #[async_trait::async_trait]
    impl BlobStore for ConcurrentDeleteBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.inner.get(reference).await
        }

        async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
            let barrier = self.barrier.lock().clone();
            if let Some(barrier) = barrier {
                tokio::time::timeout(Duration::from_secs(5), barrier.wait())
                    .await
                    .expect("expected concurrent retirement deletes in wave");
            }
            if self
                .fail_key
                .lock()
                .as_deref()
                .is_some_and(|target| target == reference.key)
            {
                return Err(Error::Dependency("injected retirement delete error".into()));
            }
            self.inner.delete(id, reference).await
        }
    }

    async fn setup_retired_fixture(
        ns: &str,
        num_wal_batches: usize,
        barrier_size: usize,
    ) -> (
        Arc<ObjectMetadata>,
        Arc<ConcurrentDeleteBlobStore>,
        Engine,
        Principal,
        IndexId,
        String,
        Vec<ObjectRef>,
    ) {
        let store = Arc::new(object_store::memory::InMemory::new());
        let inner_blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(store.clone()));
        let blobs = Arc::new(ConcurrentDeleteBlobStore::new(
            inner_blobs,
            Some(Arc::new(Barrier::new(barrier_size))),
        ));
        let clock = Arc::new(TestClock(AtomicU64::new(1_000_000)));
        let metadata = Arc::new(
            ObjectMetadata::new(store, ns, None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let engine = Engine::new(metadata.clone(), blobs.clone())
            .with_retirement_delete_batch(16)
            .with_retirement_delete_concurrency(8);
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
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
        for i in 0..num_wal_batches {
            engine
                .apply(
                    &principal,
                    &id,
                    &writer,
                    &format!("req-{i:03}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{i:03}"),
                            vector: vec![1.0, i as f32],
                            metadata: Default::default(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
        }
        metadata.retire_resource(&id).await.unwrap();
        let revision = metadata.retired_lifecycle_view(&id).await.unwrap().revision;
        let ticket_id = uuid::Uuid::new_v4().to_string();
        let ticket = metadata
            .retire_closed_wal(&id, &ticket_id, revision)
            .await
            .unwrap();
        assert_eq!(ticket.objects.len(), num_wal_batches);
        let grace = metadata.retirement_grace(&id, &ticket_id).await.unwrap();
        clock.0.store(grace, Ordering::SeqCst);
        (
            metadata,
            blobs,
            engine,
            principal,
            id,
            ticket_id,
            ticket.objects,
        )
    }

    #[tokio::test]
    async fn retirement_batch_16_drains_objects_concurrently() {
        let (_metadata, _blobs, engine, principal, id, ticket_id, _) =
            setup_retired_fixture("retire_concurrent_16", 16, 8).await;

        let completed = engine
            .delete_retired(&principal, &id, &ticket_id)
            .await
            .unwrap();
        assert!(completed.completed);
        assert_eq!(completed.next_object, 16);
    }

    #[tokio::test]
    async fn retirement_wave_error_advances_only_contiguous_prefix_without_skipping_failure() {
        let (metadata, faulty_blobs, engine, principal, id, ticket_id, objects) =
            setup_retired_fixture("retire_partial_prefix", 4, 4).await;

        // Inject failure on object #2 while #0, #1, and #3 succeed in the same wave.
        *faulty_blobs.fail_key.lock() = Some(objects[2].key.clone());
        let err = engine
            .delete_retired(&principal, &id, &ticket_id)
            .await
            .expect_err("wave error on #2 must fail");
        assert!(matches!(err, Error::Dependency(_)));

        let partial = metadata.retirement_ticket(&id, &ticket_id).await.unwrap();
        assert!(!partial.completed);
        assert_eq!(
            partial.next_object, 2,
            "next_object must advance only to contiguous prefix #2 without skipping failed object"
        );

        // Clear fault and barrier (retry has 2 remaining objects) and verify clean completion.
        *faulty_blobs.fail_key.lock() = None;
        *faulty_blobs.barrier.lock() = None;
        let completed = engine
            .delete_retired(&principal, &id, &ticket_id)
            .await
            .unwrap();
        assert!(completed.completed);
        assert_eq!(completed.next_object, 4);
    }

    #[tokio::test]
    async fn retirement_partial_wave_counts_only_confirmed_prefix_deletions() {
        let (_metadata, faulty_blobs, engine, principal, id, ticket_id, objects) =
            setup_retired_fixture("retire_partial_metrics", 4, 4).await;

        let parse_deleted_total = |engine: &Engine| -> u64 {
            let metrics_text =
                String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
            metrics_text
                .lines()
                .find_map(|line| {
                    line.strip_prefix("s3search_object_deletions_total ")
                        .and_then(|v| v.trim().parse::<u64>().ok())
                })
                .unwrap_or(0)
        };

        // Fail #2 in the 4-object wave while #0, #1, and #3 return Ok(()). Only #0 and #1 are
        // committed into prefix_ok, so #3 (which will be retried) must not double-count.
        *faulty_blobs.fail_key.lock() = Some(objects[2].key.clone());
        let err = engine
            .delete_retired(&principal, &id, &ticket_id)
            .await
            .expect_err("wave error on #2 must fail");
        assert!(matches!(err, Error::Dependency(_)));
        assert_eq!(
            parse_deleted_total(&engine),
            2,
            "partial wave must only count contiguous prefix deletions (2), not post-failure Ok deletes (3)"
        );

        *faulty_blobs.fail_key.lock() = None;
        *faulty_blobs.barrier.lock() = None;
        let completed = engine
            .delete_retired(&principal, &id, &ticket_id)
            .await
            .unwrap();
        assert!(completed.completed);
        assert_eq!(completed.next_object, 4);
        assert_eq!(
            parse_deleted_total(&engine),
            4,
            "retry completion must bring total confirmed deleted objects to exactly 4"
        );
    }
}

#[cfg(test)]
mod retirement_drain_order_tests {
    use super::*;
    use crate::metadata::{Metadata, object::ObjectMetadata};
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use bytes::Bytes;
    use parking_lot::Mutex;
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TestClock(AtomicU64);

    impl s3v_commit::Clock for TestClock {
        fn now_ms(&self) -> s3v_commit::Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    struct TrackingBlobStore {
        inner: Arc<dyn BlobStore>,
        manifest_keys: Mutex<BTreeSet<String>>,
        manifest_get_delay: Mutex<Option<Duration>>,
        events: Mutex<Vec<(&'static str, String)>>,
    }

    impl TrackingBlobStore {
        fn new(inner: Arc<dyn BlobStore>) -> Self {
            Self {
                inner,
                manifest_keys: Mutex::new(BTreeSet::new()),
                manifest_get_delay: Mutex::new(None),
                events: Mutex::new(Vec::new()),
            }
        }

        fn watch_manifest(&self, key: &str) {
            self.manifest_keys.lock().insert(key.to_string());
        }

        fn set_manifest_get_delay(&self, delay: Option<Duration>) {
            *self.manifest_get_delay.lock() = delay;
        }

        fn clear_events(&self) {
            self.events.lock().clear();
        }

        fn events(&self) -> Vec<(&'static str, String)> {
            self.events.lock().clone()
        }

        fn manifest_get_count(&self) -> usize {
            self.events
                .lock()
                .iter()
                .filter(|(kind, _)| *kind == "get_manifest")
                .count()
        }
    }

    #[async_trait::async_trait]
    impl BlobStore for TrackingBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            let delay = {
                let watched = self.manifest_keys.lock();
                if watched.contains(&reference.key) {
                    self.events
                        .lock()
                        .push(("get_manifest", reference.key.clone()));
                    *self.manifest_get_delay.lock()
                } else {
                    None
                }
            };
            if let Some(delay) = delay {
                tokio::time::sleep(delay).await;
            }
            self.inner.get(reference).await
        }

        async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
            self.events.lock().push(("delete", reference.key.clone()));
            self.inner.delete(id, reference).await
        }
    }

    fn make_engine(
        ns: &str,
    ) -> (
        Arc<ObjectMetadata>,
        Arc<TrackingBlobStore>,
        Arc<TestClock>,
        Engine,
        Principal,
        IndexId,
    ) {
        let store = Arc::new(object_store::memory::InMemory::new());
        let inner_blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(store.clone()));
        let blobs = Arc::new(TrackingBlobStore::new(inner_blobs.clone()));
        let clock = Arc::new(TestClock(AtomicU64::new(1_000_000)));
        let metadata = Arc::new(
            ObjectMetadata::new(store, ns, None)
                .unwrap()
                .with_clock(clock.clone())
                .with_checkpoint_retention_store(inner_blobs),
        );
        let engine = Engine::new(metadata.clone(), blobs.clone());
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        (metadata, blobs, clock, engine, principal, id)
    }

    fn test_schema() -> IndexSchema {
        IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        }
    }

    async fn apply_doc(
        engine: &Engine,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        seq: usize,
    ) {
        engine
            .apply(
                principal,
                id,
                writer,
                &format!("req-{seq:04}"),
                vec![Mutation::Upsert {
                    document: Document {
                        key: format!("doc-{seq:04}"),
                        vector: vec![1.0, seq as f32],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
    }

    fn synthetic_ticket(
        kind: RetirementKind,
        revision: u64,
        ticket_id: &str,
        id: &IndexId,
    ) -> RetirementTicket {
        RetirementTicket {
            next_object: 0,
            kind,
            ticket_id: ticket_id.into(),
            index: id.clone(),
            revision,
            wal_floor: 0,
            generations: if kind == RetirementKind::Manifests {
                vec![revision]
            } else {
                Vec::new()
            },
            objects: Vec::new(),
            completed: false,
        }
    }

    #[tokio::test]
    async fn drain_pending_batch_prioritizes_wal_compaction_tickets_over_manifest_tickets() {
        let (metadata, blobs, clock, engine, principal, id) =
            make_engine("drain_wal_first_priority");

        // Verify sorting contract across multiple tickets of both kinds.
        let mut tickets = vec![
            synthetic_ticket(RetirementKind::Manifests, 2, "m-2", &id),
            synthetic_ticket(RetirementKind::WalCompaction, 9, "w-9", &id),
            synthetic_ticket(RetirementKind::Manifests, 1, "m-1", &id),
            synthetic_ticket(RetirementKind::WalCompaction, 5, "w-5", &id),
        ];
        sort_pending_tickets_wal_first(&mut tickets);
        let ordered: Vec<_> = tickets
            .iter()
            .map(|t| (t.kind, t.revision, t.ticket_id.as_str()))
            .collect();
        assert_eq!(
            ordered,
            vec![
                (RetirementKind::WalCompaction, 5, "w-5"),
                (RetirementKind::WalCompaction, 9, "w-9"),
                (RetirementKind::Manifests, 1, "m-1"),
                (RetirementKind::Manifests, 2, "m-2"),
            ]
        );

        // Verify end-to-end deletion order: newer WalCompaction ticket drains before
        // older Manifests ticket.
        engine
            .create_index(&principal, &id, &test_schema())
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "writer")
            .await
            .unwrap();
        apply_doc(&engine, &principal, &id, &writer, 0).await;
        let gen1 = engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();
        apply_doc(&engine, &principal, &id, &writer, 1).await;
        let _gen2 = engine
            .checkpoint(&principal, &id, &writer, gen1.generation)
            .await
            .unwrap();
        let manifest_ticket_id = uuid::Uuid::new_v4().to_string();
        let manifest_ticket = engine
            .retire_manifests(&principal, &id, &manifest_ticket_id, &[gen1.generation])
            .await
            .unwrap();
        apply_doc(&engine, &principal, &id, &writer, 2).await;
        metadata.retire_resource(&id).await.unwrap();
        let rev = metadata.retired_lifecycle_view(&id).await.unwrap().revision;
        let wal_ticket_id = uuid::Uuid::new_v4().to_string();
        let wal_ticket = metadata
            .retire_closed_wal(&id, &wal_ticket_id, rev)
            .await
            .unwrap();
        assert!(wal_ticket.revision > manifest_ticket.revision);
        assert_eq!(manifest_ticket.kind, RetirementKind::Manifests);
        assert_eq!(wal_ticket.kind, RetirementKind::WalCompaction);

        let manifest_grace = metadata
            .retirement_grace(&id, &manifest_ticket_id)
            .await
            .unwrap();
        let wal_grace = metadata
            .retirement_grace(&id, &wal_ticket_id)
            .await
            .unwrap();
        clock
            .0
            .store(manifest_grace.max(wal_grace), Ordering::SeqCst);

        blobs.clear_events();
        let drain = engine
            .drain_pending_batch_with_grace_limit(
                &principal,
                &id,
                true,
                None,
                Some(Duration::ZERO),
                None,
            )
            .await
            .unwrap();
        assert_eq!(drain.drained, 2);
        assert!(drain.queue_clear);

        let deleted_keys: Vec<_> = blobs
            .events()
            .into_iter()
            .filter_map(|(kind, key)| (kind == "delete").then_some(key))
            .collect();
        let wal_keys: BTreeSet<_> = wal_ticket.objects.iter().map(|o| o.key.clone()).collect();
        let manifest_keys: BTreeSet<_> = manifest_ticket
            .objects
            .iter()
            .map(|o| o.key.clone())
            .collect();
        assert!(!wal_keys.is_empty());
        assert!(!manifest_keys.is_empty());
        let last_wal_pos = deleted_keys
            .iter()
            .rposition(|k| wal_keys.contains(k))
            .expect("expected WAL ticket object deletions");
        let first_manifest_pos = deleted_keys
            .iter()
            .position(|k| manifest_keys.contains(k))
            .expect("expected manifest ticket object deletions");
        assert!(
            last_wal_pos < first_manifest_pos,
            "all WalCompaction deletions ({last_wal_pos}) must run before Manifests deletions ({first_manifest_pos})"
        );
    }

    #[tokio::test]
    async fn retired_worker_cycle_drains_pending_tickets_before_manifest_planning_and_skips_double_inspect()
     {
        // Part A: single-inspect when WAL is retired, and drain runs before manifest planning.
        let (metadata, blobs, clock, engine, principal, id) =
            make_engine("drain_before_plan_single_inspect");
        engine
            .create_index(&principal, &id, &test_schema())
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "writer")
            .await
            .unwrap();
        apply_doc(&engine, &principal, &id, &writer, 0).await;
        let gen1 = engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();
        blobs.watch_manifest(&gen1.object.key);
        apply_doc(&engine, &principal, &id, &writer, 1).await;
        metadata.retire_resource(&id).await.unwrap();

        blobs.clear_events();
        let cycle1 = engine
            .retired_worker_cycle_with_deadline(&principal, &id, None, None)
            .await
            .unwrap();
        assert!(!cycle1.completed);
        assert_eq!(cycle1.pending_tickets, 1);
        assert_eq!(
            blobs.manifest_get_count(),
            1,
            "WAL retirement cycle must inspect retained manifests at most once"
        );

        let view_after_cycle1 = metadata.retired_lifecycle_view(&id).await.unwrap();
        let wal_ticket_id = view_after_cycle1.pending_tickets[0].ticket_id.clone();
        let grace = metadata
            .retirement_grace(&id, &wal_ticket_id)
            .await
            .unwrap();
        clock.0.store(grace, Ordering::SeqCst);

        blobs.clear_events();
        let cycle2 = engine
            .retired_worker_cycle_with_deadline(&principal, &id, None, None)
            .await
            .unwrap();
        assert!(!cycle2.completed);
        let events = blobs.events();
        let first_delete = events
            .iter()
            .position(|(kind, _)| *kind == "delete")
            .expect("expected pending WAL ticket deletion in cycle 2");
        let first_manifest_get = events
            .iter()
            .position(|(kind, _)| *kind == "get_manifest")
            .expect("expected manifest planning GET in cycle 2");
        assert!(
            first_delete < first_manifest_get,
            "drain ({first_delete}) must execute before manifest planning ({first_manifest_get})"
        );
        assert_eq!(
            blobs.manifest_get_count(),
            1,
            "manifest planning cycle must inspect retained manifests once"
        );

        // Part B: full young pending_tickets queue returns Ok(completed: false) without Error::Capacity or inspect.
        let (full_metadata, full_blobs, _full_clock, full_engine, full_principal, full_id) =
            make_engine("full_young_pending_tickets");
        full_engine
            .create_index(&full_principal, &full_id, &test_schema())
            .await
            .unwrap();
        let full_writer = full_engine
            .claim_writer(&full_principal, &full_id, "writer")
            .await
            .unwrap();
        apply_doc(&full_engine, &full_principal, &full_id, &full_writer, 0).await;
        let mut current = full_engine
            .checkpoint(&full_principal, &full_id, &full_writer, 0)
            .await
            .unwrap();
        for _ in 0..s3v_commit::MAX_PENDING_RETIREMENT_TICKETS {
            let next = full_engine
                .checkpoint(&full_principal, &full_id, &full_writer, current.generation)
                .await
                .unwrap();
            let ticket_id = uuid::Uuid::new_v4().to_string();
            full_engine
                .retire_manifests(&full_principal, &full_id, &ticket_id, &[current.generation])
                .await
                .unwrap();
            current = next;
        }
        full_blobs.watch_manifest(&current.object.key);
        full_metadata.retire_resource(&full_id).await.unwrap();

        full_blobs.clear_events();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let full_cycle = full_engine
            .retired_worker_cycle_with_deadline(&full_principal, &full_id, None, Some(deadline))
            .await
            .expect("full young pending ticket queue must return Ok(incomplete), not Capacity");
        assert!(!full_cycle.completed);
        assert_eq!(
            full_cycle.pending_tickets,
            s3v_commit::MAX_PENDING_RETIREMENT_TICKETS
        );
        assert_eq!(
            full_blobs.manifest_get_count(),
            0,
            "full pending queue must skip manifest inspect"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn retired_worker_cycle_stops_cleanly_when_soft_deadline_expires_during_inspect() {
        let (metadata, blobs, _clock, engine, principal, id) =
            make_engine("soft_deadline_during_inspect");
        engine
            .create_index(&principal, &id, &test_schema())
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "writer")
            .await
            .unwrap();
        apply_doc(&engine, &principal, &id, &writer, 0).await;
        let gen1 = engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();
        blobs.watch_manifest(&gen1.object.key);
        blobs.set_manifest_get_delay(Some(Duration::from_secs(5)));
        metadata.retire_resource(&id).await.unwrap();

        let started = tokio::time::Instant::now();
        let soft_deadline = started + Duration::from_millis(200);
        let res = engine
            .retired_worker_cycle_with_deadline(&principal, &id, None, Some(soft_deadline))
            .await
            .expect("soft deadline expiry during inspect must return Ok(incomplete), not timeout");
        let elapsed = started.elapsed();
        assert!(!res.completed);
        assert!(
            elapsed < Duration::from_secs(1),
            "must stop cleanly at soft_deadline (~200ms), not wait 5s/30s (elapsed={elapsed:?})"
        );
    }
}
