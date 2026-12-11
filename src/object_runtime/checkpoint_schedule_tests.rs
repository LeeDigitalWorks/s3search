//! Timed source-only comparison with one directory work window and three tenants.
use super::*;
use crate::storage::{BlobStore, PreparedBlob};
use crate::{
    catalog::Catalog,
    crypto::{LocalKeyManager, SecretKey},
    engine::VectorReadStage,
    metadata::Metadata,
    model::*,
    storage::ImmutableIoBudget,
};
use bytes::Bytes;
use object_store::throttle::{ThrottleConfig, ThrottledStore};
use std::sync::{Mutex, OnceLock};
use tokio::time::{Instant, sleep_until};

const BASE: usize = 128;

// Scoped only to the signed missed-visit experiment. Arm one synthetic
// refusal on the hot writer's checkpoint WAL read after overload has begun.
struct CheckpointMiss {
    retry: bool,
    repair: Option<bool>,
    held: Mutex<Option<tokio::sync::OwnedSemaphorePermit>>,
    start: OnceLock<Instant>,
    observed_ms: OnceLock<u128>,
}

tokio::task_local! {
    static CHECKPOINT_MISS: CheckpointMiss;
    static OBSERVE_WAL: ();
    static START_BASED_DIRECTORY_INTERVAL: bool;
    static TARGETED_REVISIT: bool;
    static PACED_REVISIT: bool;
    static RETAIN_FAILED_REVISIT: bool;
    static CHECKPOINT_ENCRYPTION_WAIT: Duration;
    static ENCRYPTION_REFUSAL: crate::crypto::EncryptionCpuContention;
    static RETIREMENT_CLOCK: Arc<dyn s3v_commit::Clock>;
}

struct CheckpointMissStore(ObjectStoreBlob, ImmutableIoBudget);

#[async_trait::async_trait]
impl BlobStore for CheckpointMissStore {
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        let refuse = reference.key.contains("/wal/slots/")
            && CHECKPOINT_MISS
                .try_with(|experiment| {
                    let elapsed = experiment.start.get()?.elapsed();
                    (elapsed >= Duration::from_secs(45)
                        && experiment.observed_ms.set(elapsed.as_millis()).is_ok())
                    .then_some(())
                })
                .ok()
                .flatten()
                .is_some();
        if refuse && CHECKPOINT_MISS.with(|e| e.repair.is_some()) {
            let held = tokio::time::timeout(
                Duration::from_secs(5),
                self.1
                    .pending_owner()
                    .acquire_many_owned(self.1.capacity().1 as u32),
            )
            .await
            .expect("fixture must reach pending saturation")
            .unwrap();
            CHECKPOINT_MISS.with(|e| *e.held.lock().unwrap() = Some(held));
            // Exercise real admission for both this GET and the failure record.
            return self.0.get(reference).await;
        }
        if refuse {
            return Err(Error::Capacity("storage pending operation limit".into()));
        }
        self.0.get(reference).await
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.0.put(key, bytes).await
    }
    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        self.0.prepare_put(key, payload).await
    }
    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        self.0.put_prepared(prepared).await
    }
    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        self.0.delete(id, reference).await
    }
}

struct Tenant {
    principal: Principal,
    id: IndexId,
    token: WriterToken,
    writer: Arc<Engine>,
    maintenance: Arc<Engine>,
    reader: Arc<Engine>,
    catalog: Arc<ObjectCatalog>,
    metadata: Arc<ObjectMetadata>,
    acknowledged: Mutex<(usize, u64)>,
    store: Arc<crate::object_coordinator::TestStore>,
}

fn doc(i: usize) -> Document {
    Document {
        key: format!("row-{i}"),
        vector: vec![i as f32; 128],
        metadata: Default::default(),
        text: None,
    }
}

fn batch(first: usize, count: usize) -> Vec<Mutation> {
    (first..first + count)
        .map(|i| Mutation::Upsert { document: doc(i) })
        .collect()
}

#[derive(Clone, Copy, Default)]
struct ReadWaits {
    posting_wait: Duration,
    refuse_manifest_once: bool,
    committing_request_version: bool,
    retry_committing_cpu: bool,
    planned_request_version: bool,
    verified_retry_slot: bool,
    precheck_reader_reap: bool,
    create_first: bool,
    reuse_publication_base: bool,
    scoring_cpu: Duration,
    share_wal: bool,
    newest_first_keys: bool,
    reader_cache_bytes: usize,
    wal_key_summaries: bool,
    replay_cache: bool,
    append_replay: bool,
    overlap_writer_reads: bool,
    overlap_control_reads: bool,
    overlap_append_reads: bool,
    overlap_receipt_precheck: bool,
    compaction_receipt_reads: Option<std::num::NonZeroUsize>,
    optimistic_compaction_attempts: usize,
    trace_io_owners: bool,
    compaction_membership_wait: Duration,
    reuse_compaction_membership: bool,
    stale_compaction_hint: bool,
    preload_compaction: bool,
    compaction_append_yield: bool,
    compaction_writer_turn: Duration,
    overlap_compaction_resume_reads: bool,
    independent_claimed_maintenance: Option<bool>,
    owner_compaction: bool,
    preverify_owner_receipts: bool,
    compaction_append_links: Option<u8>,
    compaction_retry_turn: bool,
    cross_visit_compaction_proofs: Option<bool>,
    prompt_retirement_grace: Option<bool>,
    protected_posting_cpu_wait: Option<Duration>,
    retry_predecessor_cas: bool,
    retirement_pages: bool,
    sample_retirement_turnover: bool,
    wal_ticket_priority: bool,
    recover_checkpoint_failure: bool,
    checkpoint_admission: Option<bool>,
    protected_same_cut: bool,
    retirement_ann_candidate: Option<bool>,
    repair_unconfirmed_checkpoint: bool,
    ann_wal_group_slots: Option<u64>,
    ann_wal_loader_width: Option<usize>,
    historical_membership_reads: Option<std::num::NonZeroUsize>,
    append_refresh_identity_precheck: bool,
    fresh_projections: bool,
    wal_fetch_slots: Option<std::num::NonZeroUsize>,
    checkpoint_load_wait: Duration,
    checkpoint_build_wait: Duration,
    reuse_writer_schema: bool,
    reserve_wal: bool,
    snapshot: Duration,
    cpu: Duration,
}

impl Tenant {
    async fn new(name: &str, indexes: usize, io: &ImmutableIoBudget, cpu: &Arc<Semaphore>) -> Self {
        Self::with_admission(
            name,
            indexes,
            io,
            cpu,
            ReadWaits::default(),
            Duration::ZERO,
            4,
        )
        .await
    }

    async fn with_admission(
        name: &str,
        indexes: usize,
        io: &ImmutableIoBudget,
        cpu: &Arc<Semaphore>,
        waits: ReadWaits,
        encryption_wait: Duration,
        posting_window: usize,
    ) -> Self {
        let store = Arc::new(crate::object_coordinator::TestStore::new());
        let backend = Arc::new(ThrottledStore::new(
            store.clone(),
            ThrottleConfig::default(),
        ));
        let keys = LocalKeyManager::new(name.into(), "v1".into(), SecretKey::new([7; 32])).unwrap();
        let mut codec = EnvelopeCodec::with_cpu_budget(Arc::new(keys), cpu.clone())
            .with_encryption_cpu_wait(encryption_wait);
        if let Ok(wait) = CHECKPOINT_ENCRYPTION_WAIT.try_with(|wait| *wait) {
            codec = codec.with_checkpoint_encryption_cpu_wait(wait);
        }
        codec.encryption_cpu_contention = ENCRYPTION_REFUSAL.try_with(Arc::clone).ok();
        let codec = Arc::new(codec);
        let conditional = waits
            .independent_claimed_maintenance
            .map(|_| s3v_objstore::ConditionalOperationBudget::default());
        let open_metadata = |owner: Option<&Arc<ObjectMetadata>>| {
            let metadata = ObjectMetadata::new(backend.clone(), "timed", Some(codec.clone()))
                .unwrap()
                .with_shared_immutable_io_budget(io)
                .with_create_first_publication(waits.create_first)
                .with_reader_reap_precheck(waits.precheck_reader_reap)
                .with_verified_retry_slot(waits.verified_retry_slot)
                .with_planned_request_version(waits.planned_request_version)
                .with_optimistic_compaction_attempts(waits.optimistic_compaction_attempts)
                .with_compaction_membership_wait(waits.compaction_membership_wait)
                .with_compaction_membership_reuse(waits.reuse_compaction_membership)
                .with_stale_compaction_hint(waits.stale_compaction_hint)
                .with_compaction_preload(waits.preload_compaction)
                .with_compaction_append_yield(waits.compaction_append_yield)
                .with_compaction_writer_turn(waits.compaction_writer_turn)
                .with_overlapping_compaction_resume_reads(waits.overlap_compaction_resume_reads)
                .with_overlapping_append_reads(waits.overlap_append_reads)
                .with_overlapping_receipt_precheck(waits.overlap_receipt_precheck)
                .with_overlapping_control_reads(waits.overlap_control_reads)
                .with_fresh_projections(waits.fresh_projections)
                .with_overlapping_writer_reads(waits.overlap_writer_reads)
                .with_committing_request_version(waits.committing_request_version)
                .with_committing_cpu_retry(waits.retry_committing_cpu)
                .with_retirement_pages(waits.retirement_pages)
                .with_checkpoint_load_wait(waits.checkpoint_load_wait);
            let metadata = match waits.historical_membership_reads {
                Some(width) => metadata.with_historical_membership_reads(width),
                None => metadata,
            };
            let metadata = match RETIREMENT_CLOCK.try_with(Arc::clone) {
                Ok(clock) => metadata.with_clock(clock),
                Err(_) => metadata,
            };
            let metadata = match waits.compaction_receipt_reads {
                Some(reads) => metadata.with_compaction_receipt_reads(reads),
                None => metadata,
            };
            let metadata = match owner {
                Some(owner) => metadata
                    .with_compaction_owner(
                        owner,
                        waits.preverify_owner_receipts,
                        waits.compaction_append_links.unwrap_or(1),
                        waits.compaction_retry_turn,
                    )
                    .with_prompt_retirement_grace(waits.prompt_retirement_grace.unwrap_or(false))
                    .with_retry_predecessor_cas(waits.retry_predecessor_cas)
                    .with_cross_visit_compaction_proofs(
                        waits.cross_visit_compaction_proofs.unwrap_or(false),
                    ),
                None => metadata
                    .with_append_refresh_identity_precheck(waits.append_refresh_identity_precheck),
            };
            Arc::new(match &conditional {
                Some(budget) => metadata.with_shared_conditional_budget(budget),
                None => metadata,
            })
        };
        let metadata = open_metadata(None);
        let catalog = ObjectCatalog::new(
            backend.clone(),
            "timed",
            Some(codec.clone()),
            metadata.clone(),
        )
        .unwrap();
        let engine = |metadata: Arc<ObjectMetadata>, inject: bool, observe: bool| {
            let source: Arc<dyn object_store::ObjectStore> = if observe {
                Arc::new(crate::object_coordinator::TestStore::observing_wal(
                    backend.clone(),
                ))
            } else {
                backend.clone()
            };
            let store = ObjectStoreBlob::new(source)
                .with_encryption(codec.clone())
                .with_shared_io_budget(io);
            let blobs: Arc<dyn BlobStore> = if inject {
                Arc::new(CheckpointMissStore(store, io.clone()))
            } else {
                Arc::new(store)
            };
            Engine::new(metadata, blobs).with_shared_cpu(cpu.clone())
        };
        let write_engine = |metadata| {
            let writer = engine(
                metadata,
                name == "hot" && CHECKPOINT_MISS.try_with(|_| ()).is_ok(),
                false,
            )
            .with_wal_ticket_priority(waits.wal_ticket_priority)
            .with_bounded_wal_retirement(waits.retirement_ann_candidate.unwrap_or(false))
            .with_publication_writer_schema(waits.reuse_writer_schema)
            .with_checkpoint_failure_recovery(
                waits.recover_checkpoint_failure
                    || CHECKPOINT_MISS
                        .try_with(|e| e.repair.unwrap_or(false))
                        .unwrap_or(false),
            )
            .with_unconfirmed_checkpoint_recovery(waits.repair_unconfirmed_checkpoint)
            .with_checkpoint_build_pending_wait(waits.checkpoint_build_wait)
            .with_vector_only_checkpoints(true)
            .with_centroid_blocks(true);
            if waits.reuse_publication_base {
                writer.with_publication_base_reuse()
            } else {
                writer
            }
        };
        let writer = Arc::new(write_engine(metadata.clone()));
        let maintenance = match waits.independent_claimed_maintenance {
            Some(independent) => {
                let coordinator = if independent {
                    open_metadata(waits.owner_compaction.then_some(&metadata))
                } else {
                    metadata.clone()
                };
                Arc::new(write_engine(coordinator).with_compaction_worker_claims(true))
            }
            None => writer.clone(),
        };
        let reader = engine(
            metadata.clone(),
            false,
            name == "hot" && OBSERVE_WAL.try_with(|_| ()).is_ok(),
        )
        .with_snapshot_pending_wait(waits.snapshot)
        .with_materialized_read_cpu_wait(waits.cpu)
        .with_uncached_centroid_reads(8, posting_window);
        let reader = if waits.reader_cache_bytes > 0 {
            reader.with_checkpoint_cache_policy(waits.reader_cache_bytes, waits.replay_cache)
        } else {
            reader
        };
        let reader = reader
            .with_centroid_scoring_cpu_wait(waits.scoring_cpu)
            .unwrap()
            .with_wal_fetch_width(2)
            .unwrap();
        let reader = if waits.share_wal {
            reader.with_wal_read_sharing().unwrap()
        } else {
            reader
        };
        let mut reader = reader;
        reader.posting_pending_wait = waits.posting_wait;
        if waits.append_replay {
            reader.enable_append_replay();
        }
        if waits.wal_key_summaries {
            reader.enable_wal_key_summaries();
        }
        if waits.newest_first_keys && !waits.protected_same_cut {
            reader.enable_newest_first_keys();
        }
        if let Some(slots) = waits.wal_fetch_slots {
            reader.bound_shared_wal_fetches(slots).unwrap();
        }
        let principal = Principal::local(name.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 128,
            metric: Metric::Euclidean,
        };
        catalog.create_bucket(name, "bucket").await.unwrap();
        for i in 1..indexes {
            catalog
                .create_index(name, "bucket", &format!("a-{i}"), &schema)
                .await
                .unwrap();
        }
        let id = catalog
            .create_index(name, "bucket", "z-query", &schema)
            .await
            .unwrap()
            .id;
        let token = writer.claim_writer(&principal, &id, "owner").await.unwrap();
        writer
            .apply(
                &principal,
                &id,
                &token,
                "seed",
                (0..BASE)
                    .map(|i| Mutation::Upsert { document: doc(i) })
                    .collect(),
            )
            .await
            .unwrap();
        writer.checkpoint(&principal, &id, &token, 0).await.unwrap();
        backend.config_mut(|c| c.wait_get_per_call = Duration::from_millis(8));
        Self {
            principal,
            id,
            token,
            writer,
            maintenance,
            reader: Arc::new(reader),
            catalog: Arc::new(catalog),
            metadata,
            acknowledged: Mutex::new((BASE - 1, BASE as u64)),
            store,
        }
    }

    async fn query(&self) -> Result<()> {
        let (key, sequence) = *self.acknowledged.lock().unwrap();
        let (r, _) = self
            .reader
            .query_vector_documents(
                &self.principal,
                &self.id,
                &doc(key).vector,
                1,
                None,
                &mut VectorReadStage::default(),
            )
            .await?;
        assert!(r.cursor >= sequence);
        assert_eq!(r.hits[0].key, doc(key).key);
        assert_eq!(r.hits[0].sequence, sequence);
        Ok(())
    }

    async fn points(&self, first: usize, ack: &CommitToken) -> Result<()> {
        let keys: Vec<_> = (first..first + 4).map(|i| doc(i).key).collect();
        let r = self
            .reader
            .read_vector_keys(
                &self.principal,
                &self.id,
                &keys,
                &mut VectorReadStage::default(),
            )
            .await?;
        assert!(r.cursor >= ack.last_sequence);
        for (offset, key) in keys.iter().enumerate() {
            let record = &r.records[key];
            assert_eq!(record.document, doc(first + offset));
            assert_eq!(record.sequence, ack.first_sequence + offset as u64);
        }
        Ok(())
    }
}

async fn arrivals<F, Fut>(
    start: Instant,
    seconds: usize,
    hz: usize,
    op: F,
) -> Vec<(u64, Option<String>)>
where
    F: Fn(usize) -> Fut,
    Fut: std::future::Future<Output = Result<()>>,
{
    futures::future::join_all((0..seconds * hz).map(|i| {
        let op = &op;
        async move {
            let due = start + Duration::from_millis((i * 1000 / hz) as u64);
            sleep_until(due).await;
            let e = op(i).await.err().map(|e| e.to_string());
            (due.elapsed().as_millis() as u64, e)
        }
    }))
    .await
}

type Sample = (u64, Option<String>);

fn percentile(sorted: &[u64], percent: usize) -> Option<u64> {
    let rank = (sorted.len() * percent).div_ceil(100);
    rank.checked_sub(1).map(|i| sorted[i])
}

fn summary(rows: &[Sample]) -> serde_json::Value {
    let mut times: Vec<_> = rows
        .iter()
        .filter(|(_, e)| e.is_none())
        .map(|(ms, _)| *ms)
        .collect();
    times.sort_unstable();
    let mut errors = std::collections::BTreeMap::new();
    for error in rows.iter().filter_map(|(_, e)| e.as_ref()) {
        *errors.entry(error).or_insert(0) += 1;
    }
    serde_json::json!({
        "attempts":rows.len(), "ok":times.len(), "errors":errors,
        "p50_ms":percentile(&times, 50), "p95_ms":percentile(&times, 95),
        "p99_ms":percentile(&times, 99)
    })
}

type ScheduleSamples = (
    [Vec<(u64, u64)>; 3],
    Vec<(u128, std::result::Result<usize, String>)>,
    Vec<(u128, Option<u64>)>,
);
async fn schedule(
    items: usize,
    interval: Duration,
    start: Instant,
    hot: &Tenant,
    peer: &Tenant,
    quiet: &Tenant,
    mut finished: watch::Receiver<bool>,
) -> ScheduleSamples {
    let tenants = [hot, peer, quiet];
    let mut states = tenants.map(|t| (t, None));
    let paced = PACED_REVISIT.try_with(|enabled| *enabled).unwrap_or(false);
    let workers = Semaphore::new(DIRECTORY_MAINTENANCE_CONCURRENCY);
    let tenant_work = tenants.map(|_| Semaphore::new(1));
    let retry_arm = RETAIN_FAILED_REVISIT.try_with(|v| *v).ok();
    let (hints, mut pending) = tokio::sync::mpsc::channel(1);
    let mut paced_stop = finished.clone();
    let mut starts = [Vec::new(), Vec::new(), Vec::new()];
    let mut sampled_wal = Vec::new();
    let mut sampled_floors = Vec::new();
    let mut next = start + interval;
    let (_sender, stop) = watch::channel(false);
    let regular = async {
        loop {
            tokio::select! {
                biased;
                _=finished.changed()=> break,
                _=sleep_until(next)=>{}
            }
            let cycle = Instant::now();
            let observed = hot.metadata.snapshot(&hot.id).await;
            let when = start.elapsed().as_millis();
            sampled_floors.push((when, observed.as_ref().ok().map(|s| s.wal_floor)));
            let tail = observed
                .map(|snapshot| {
                    let watermark = snapshot.manifest.unwrap().indexed_through;
                    snapshot
                        .wal
                        .iter()
                        .filter(|w| w.token.last_sequence > watermark)
                        .count()
                })
                .map_err(|e| e.to_string());
            let hot_has_backlog = tail.as_ref().is_ok_and(|count| *count > 0);
            sampled_wal.push((when, tail));
            let jobs = states
                .iter_mut()
                .zip(starts.iter_mut())
                .enumerate()
                .collect();
            directory_work_window(jobs, |(ordinal, ((t, state), visits))| {
                let stop = stop.clone();
                let workers = &workers;
                let tenant = &tenant_work[ordinal];
                let hints = &hints;
                async move {
                    let _tenant = tenant.acquire().await.unwrap();
                    let _worker = workers.acquire().await.unwrap();
                    visits.push((
                        start.elapsed().as_millis() as u64,
                        cycle.elapsed().as_millis() as u64,
                    ));
                    let mut scheduler = state
                        .as_deref()
                        .map(|b| MaintenanceScheduler::from_hint(t.principal.tenant(), b).unwrap())
                        .unwrap_or_default();
                    scheduler.limit_directory_slice(items);
                    scheduler.collect_revisit = paced;
                    if retry_arm.is_some() && ordinal == 0 && hot_has_backlog {
                        scheduler.observed_backlog_index = Some(t.id.clone());
                    }
                    scheduler.revisit_after_checkpoint =
                        TARGETED_REVISIT.try_with(|v| *v).unwrap_or(false);
                    scheduler.retry_index_on_storage_pressure =
                        CHECKPOINT_MISS.try_with(|e| e.retry).unwrap_or(false);
                    crate::read_trace::maintenance("indexing", async {
                        scheduler
                            .maintain_active(
                                &t.maintenance,
                                t.catalog.as_ref(),
                                &t.principal,
                                ActiveWork::Index {
                                    writer_owner: "owner",
                                    cadence: CheckpointCadence {
                                        min_batches: 1,
                                        flush: false,
                                    },
                                },
                                &stop,
                            )
                            .await
                            .unwrap();
                        true
                    })
                    .await;
                    if t.principal.tenant() == "hot" {
                        let _ = CHECKPOINT_MISS.try_with(|e| e.held.lock().unwrap().take());
                    }
                    if let Some(hint) = scheduler.revisit_hint.take() {
                        let index = hint.2.clone();
                        let queued = hints.try_send((ordinal, hint, false)).is_ok();
                        if retry_arm.is_some() {
                            eprintln!("paced_hint {}", serde_json::json!({"tenant":ordinal,"index":index,"unix_time_ms":crate::read_trace::unix_time_ms(),"source":"catalog","queued":queued,"ms":start.elapsed().as_millis()}));
                        }
                    }
                    if let Some(hint) = scheduler.transient_revisit_hint.take() {
                        let queued = retry_arm == Some(true) && hints.try_send((ordinal, hint, true)).is_ok();
                        eprintln!("paced_hint {}", serde_json::json!({"tenant":ordinal,"index":t.id,"unix_time_ms":crate::read_trace::unix_time_ms(),"source":"catalog_transient","queued":queued,"ms":start.elapsed().as_millis()}));
                    }
                    *state = Some(scheduler.hint().unwrap());
                }
            })
            .await;
            next = if START_BASED_DIRECTORY_INTERVAL
                .try_with(|value| *value)
                .unwrap_or(false)
            {
                cycle + interval
            } else {
                Instant::now() + interval
            };
        }
    };
    // A single independently paced lane shares the regular worker permits.
    // One queued hint bounds memory. The ordinary cursor still visits every index.
    let revisit = async {
        if !paced {
            return;
        }
        while !*paced_stop.borrow() {
            let (ordinal, hint, retry) = tokio::select! {
                biased;
                _ = paced_stop.changed() => break,
                signal = pending.recv() => signal.unwrap(),
            };
            tokio::select! {
                biased;
                _ = paced_stop.changed() => break,
                _ = tokio::time::sleep(interval) => (),
            }
            let t = tenants[ordinal];
            let (bucket, name, id) = &hint;
            let permits = async {
                let tenant = tenant_work[ordinal].acquire().await.unwrap();
                let worker = workers.acquire().await.unwrap();
                (tenant, worker)
            };
            let _permits = tokio::select! {
                biased;
                _ = paced_stop.changed() => break,
                acquired = permits => acquired,
            };
            let visit_ms = start.elapsed().as_millis();
            let visit_wall_ms = crate::read_trace::unix_time_ms();
            let mut outcome = "timeout";
            let behind = crate::read_trace::maintenance("indexing", async {
                crate::read_trace::event("paced_checkpoint_revisit");
                let visit = async {
                    let current = t
                        .catalog
                        .get_index(t.principal.tenant(), bucket, name)
                        .await
                        .map_err(|error| Error::Dependency(error.to_string()))?;
                    if current.id != *id {
                        return Ok(false);
                    }
                    let (_, behind) = t
                        .maintenance
                        .open_worker_cycle_observed(
                            &t.principal,
                            id,
                            "owner",
                            Some(CheckpointCadence {
                                min_batches: 1,
                                flush: false,
                            }),
                        )
                        .await?;
                    Ok::<_, Error>(behind)
                };
                match tokio::time::timeout(Duration::from_secs(30), Box::pin(visit)).await {
                    Ok(Ok(behind)) => {
                        outcome = if behind { "behind" } else { "finished" };
                        behind
                    }
                    Ok(Err(Error::Capacity(reason)))
                        if reason == "storage pending operation limit"
                            || reason == s3v_commit::SLOT_CONTROL_CONTENTION
                            || reason == s3v_commit::COMPACTION_OWNER_DEADLINE =>
                    {
                        outcome = if reason == s3v_commit::COMPACTION_OWNER_DEADLINE {
                            "owner_deadline"
                        } else if reason == s3v_commit::SLOT_CONTROL_CONTENTION {
                            "selection_conflict"
                        } else {
                            "storage_pending"
                        };
                        false
                    }
                    Ok(Err(_)) => {
                        outcome = "other_error";
                        false
                    }
                    Err(_) => false,
                }
            })
            .await;
            let transient = matches!(
                outcome,
                "storage_pending" | "selection_conflict" | "owner_deadline"
            );
            let retry_next = retry_arm == Some(true) && !retry && transient;
            let index = hint.2.clone();
            let queued =
                (behind || retry_next) && hints.try_send((ordinal, hint, retry_next)).is_ok();
            if retry_arm.is_some() {
                eprintln!(
                    "paced_hint {}",
                    serde_json::json!({"tenant":ordinal,"source":"revisit","retry":retry,"index":index,
                    "visit_unix_ms":visit_wall_ms,"unix_time_ms":crate::read_trace::unix_time_ms(),
                    "started_ms":visit_ms,"ms":start.elapsed().as_millis(),"outcome":outcome,"queued":queued})
                );
            }
        }
    };
    tokio::join!(Box::pin(regular), Box::pin(revisit));
    (starts, sampled_wal, sampled_floors)
}

async fn arm(items: usize, phases: &[(usize, usize)]) -> u64 {
    let cpu = Arc::new(Semaphore::new(4));
    let io = ImmutableIoBudget::default();
    let hot = Tenant::new("hot", 7, &io, &cpu).await;
    let peer = Tenant::new("peer", 7, &io, &cpu).await;
    let quiet = Tenant::new("quiet", 1, &io, &cpu).await;
    let start = Instant::now() + Duration::from_millis(100);
    let unknown = Mutex::new(Vec::new());
    let traffic = async {
        let mut all_receipts = Vec::new();
        let mut phase_reports = Vec::new();
        let mut ordinal = 0;
        let mut phase_start = start;
        for &(seconds, puts_per_second) in phases {
            let reads = arrivals(phase_start, seconds, 4, |_| hot.query());
            let quiet_reads = arrivals(phase_start, seconds, 2, |_| quiet.query());
            let receipts = Mutex::new(Vec::new());
            let writes = arrivals(phase_start, seconds, puts_per_second, |i| {
                let (t, receipts, unknown) = (&hot, &receipts, &unknown);
                async move {
                    let first = BASE + 4 * (ordinal + i);
                    let ack = t
                        .writer
                        .apply(
                            &t.principal,
                            &t.id,
                            &t.token,
                            &format!("put-{first}"),
                            batch(first, 4),
                        )
                        .await
                        .inspect_err(|err| {
                            if matches!(err, Error::UnknownOutcome) {
                                unknown.lock().unwrap().push(first);
                            }
                        })?;
                    assert_eq!(ack.last_sequence - ack.first_sequence, 3);
                    {
                        let mut latest = t.acknowledged.lock().unwrap();
                        if ack.last_sequence > latest.1 {
                            *latest = (first + 3, ack.last_sequence);
                        }
                    }
                    let point = Instant::now();
                    let error = t.points(first, &ack).await.err().map(|e| e.to_string());
                    receipts.lock().unwrap().push((
                        first,
                        ack,
                        (point.elapsed().as_millis() as u64, error),
                    ));
                    Ok(())
                }
            });
            let (hot_reads, quiet_reads, puts) = tokio::join!(reads, quiet_reads, writes);
            let receipts = receipts.into_inner().unwrap();
            let points: Vec<_> = receipts
                .iter()
                .map(|(_, _, sample)| sample.clone())
                .collect();
            phase_reports.push(serde_json::json!({"start_ms":(phase_start-start).as_millis(),"seconds":seconds,"vectors_s":4*puts_per_second,"hot":summary(&hot_reads),"quiet":summary(&quiet_reads),"put_and_point":summary(&puts),"point":summary(&points)}));
            all_receipts.extend(receipts.into_iter().map(|(key, token, _)| (key, token)));
            ordinal += seconds * puts_per_second;
            phase_start = Instant::now().max(phase_start + Duration::from_secs(seconds as u64));
        }
        (all_receipts, phase_reports)
    };
    let (done, finished) = watch::channel(false);
    let scheduler = schedule(
        items,
        MAINTENANCE_INTERVAL,
        start,
        &hot,
        &peer,
        &quiet,
        finished,
    );
    let ((mut receipts, reports), (visits, sampled_wal, _)) = tokio::join!(
        async {
            let v = traffic.await;
            done.send(true).unwrap();
            v
        },
        scheduler
    );
    let acks = receipts.len();
    let final_state = hot.reader.read(&hot.principal, &hot.id).await.unwrap();
    let unknown = unknown.into_inner().unwrap();
    let schema = hot.metadata.schema(&hot.id).await.unwrap();
    let mut recovered = 0;
    for first in &unknown {
        let request_id = format!("put-{first}");
        let (_, _, digest) =
            s3v_ingest::prepare_batch(&hot.id, &schema, &request_id, batch(*first, 4))
                .unwrap()
                .into_parts();
        match hot
            .metadata
            .lookup_request(&hot.id, &request_id, &digest)
            .await
            .unwrap()
        {
            Some(token) => {
                assert_eq!(token.last_sequence - token.first_sequence, 3);
                receipts.push((*first, token));
                recovered += 1;
            }
            None => {
                for i in *first..*first + 4 {
                    assert!(!final_state.records.contains_key(&doc(i).key));
                }
            }
        }
    }
    receipts.sort_by_key(|(_, token)| token.first_sequence);
    let mut previous = BASE as u64;
    let mut gaps = 0;
    for (first, ack) in &receipts {
        assert!(ack.first_sequence > previous);
        gaps += ack.first_sequence - previous - 1;
        previous = ack.last_sequence;
        for offset in 0..4 {
            let document = doc(first + offset);
            let record = &final_state.records[&document.key];
            assert_eq!(record.document, document);
            assert_eq!(record.sequence, ack.first_sequence + offset as u64);
        }
    }
    let cursor = final_state.cursor;
    assert!(cursor >= previous);
    gaps += cursor - previous;
    println!(
        "directory_windows {}",
        serde_json::json!({"items":items,"phases":reports,"sampled_wal":sampled_wal,"visits":visits,"verified_acks":acks,"unknown":unknown.len(),"unknown_committed":recovered,"unknown_absent":unknown.len()-recovered,"unmatched_sequences":gaps})
    );
    gaps
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "four timed local directory scheduling windows on SFO2"]
async fn timed_directory_slices() {
    for items in [1, 4, 4, 1] {
        assert_eq!(arm(items, &[(45, 2)]).await, 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "fixed-arrival operating, overload and recovery on SFO2"]
async fn timed_directory_recovery() {
    let mut unmatched = 0;
    for items in [1, 4] {
        unmatched += arm(items, &[(30, 2), (30, 32), (30, 2)]).await;
    }
    assert_eq!(
        unmatched, 0,
        "selected cursor contains unacknowledged sequences"
    );
}

#[path = "signed_checkpoint_schedule.rs"]
mod signed;

#[tokio::test]
async fn discarded_checkpoint_after_native_ticket_grace() {
    use futures::TryStreamExt;
    use object_store::{ObjectStore, ObjectStoreExt, path::Path};
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicU64, Ordering},
    };

    struct Clock(AtomicU64);
    impl s3v_commit::Clock for Clock {
        fn now_ms(&self) -> s3v_commit::Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    let clock = Arc::new(Clock(AtomicU64::new(1_000_000)));
    let io = ImmutableIoBudget::default();
    let tenant = RETIREMENT_CLOCK
        .scope(
            clock.clone(),
            Tenant::new("hot", 1, &io, &Arc::new(Semaphore::new(4))),
        )
        .await;
    let principal = &tenant.principal;
    let id = &tenant.id;
    let ack = tenant
        .writer
        .apply(principal, id, &tenant.token, "after_seed", batch(BASE, 4))
        .await
        .unwrap();
    let failed = crate::metadata::object::REFUSE_MANIFEST_ONCE
        .scope((io, OnceLock::new()), async {
            assert!(
                matches!(tenant.writer.worker_tick(principal, id, "original").await,
                Err(Error::Capacity(reason)) if reason == "storage pending operation limit")
            );
            crate::metadata::object::REFUSE_MANIFEST_ONCE
                .with(|(_, used)| used.get().unwrap().clone())
        })
        .await;
    let prefix = Path::from(failed.object.key.strip_suffix("/manifest").unwrap());
    let inventory = || async {
        let objects = tenant
            .store
            .list(Some(&prefix))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let mut hashes = BTreeMap::new();
        for object in objects {
            let bytes = tenant
                .store
                .get(&object.location)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            hashes.insert(
                object.location.to_string(),
                s3v_format::layout::checksum(&bytes),
            );
        }
        hashes
    };
    let physical = inventory().await;
    assert_eq!(
        physical.get(&failed.object.key),
        Some(&failed.object.sha256)
    );
    assert!(physical.len() > 1, "failed build must have uploaded pages");
    let selected = tenant
        .writer
        .worker_tick(principal, id, "replacement")
        .await
        .unwrap()
        .manifest
        .unwrap();
    assert_eq!(selected.indexed_through, ack.last_sequence);
    assert_ne!(selected.object, failed.object);
    let ticket = tenant
        .writer
        .compact(principal, id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert!(!ticket.objects.is_empty());
    assert!(
        ticket
            .objects
            .iter()
            .all(|o| !physical.contains_key(&o.key))
    );
    let deadline = tenant
        .metadata
        .retirement_grace(id, &ticket.ticket_id)
        .await
        .unwrap();
    assert!(deadline >= clock.0.load(Ordering::SeqCst) + s3v_proto::RECLAIM_GRACE_MS);
    clock.0.store(deadline + 1, Ordering::SeqCst);
    let done = tenant
        .writer
        .delete_retired(principal, id, &ticket.ticket_id)
        .await
        .unwrap();
    assert!(done.completed);
    for object in ticket.objects {
        assert!(matches!(
            tenant.store.head(&Path::from(object.key)).await,
            Err(object_store::Error::NotFound { .. })
        ));
    }
    assert_eq!(inventory().await, physical);
    tenant.points(BASE, &ack).await.unwrap();
    eprintln!(
        "discarded checkpoint objects retained after ticket grace: {}",
        physical.len()
    );
}
