use super::{Write, WriteError, commit_mutations_fresh};
use crate::{
    Error,
    api::{Api, fifo_put_trace, write_admission::WriteLane},
    engine::{Engine, Principal},
    model::{IndexId, MAX_MUTATIONS},
};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, atomic::AtomicU64},
    time::Duration,
};
use tokio::{
    sync::{Notify, OwnedSemaphorePermit, Semaphore, oneshot},
    time::Instant,
};

use s3v_format::queued_group::DEFAULT_MEMBERS;
pub(crate) const DEFAULT_INDEX_WAITERS: usize = 256;
pub(crate) const MAX_CONFIGURABLE_INDEX_WAITERS: usize = 1024;
const MAX_INDEX_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const DEFAULT_POD_WRITES: usize = 256;
pub(crate) const MAX_CONFIGURABLE_POD_WRITES: usize = 4096;
const MAX_POD_BYTES: usize = 32 * 1024 * 1024;
pub(crate) const DEFAULT_QUEUE_GROUP_BYTES: usize = 256 * 1024;
pub(crate) const MAX_QUEUE_GROUP_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy)]
struct GroupLimits {
    members: usize,
    delay: Duration,
    bytes: usize,
    idle_fill: Duration,
}

pub(in crate::api) struct GroupQueue {
    limits: GroupLimits,
    max_index_waiters: usize,
    max_pod_writes: usize,
    slots: Arc<Semaphore>,
    bytes: Arc<Semaphore>,
}

pub(in crate::api) struct IndexQueue {
    pending: Mutex<Pending>,
    changed: Notify,
    bytes: Arc<Semaphore>,
}

impl Default for IndexQueue {
    fn default() -> Self {
        Self {
            pending: Mutex::default(),
            changed: Notify::new(),
            bytes: Arc::new(Semaphore::new(MAX_INDEX_BYTES)),
        }
    }
}

#[derive(Default)]
struct Pending {
    writes: VecDeque<Entry>,
    publishing: bool,
}

struct Entry {
    write: Write,
    bytes: usize,
    queued_at: Instant,
    collection_wait: Duration,
    expires: Instant,
    complete: oneshot::Sender<Result<(), WriteError>>,
    _slot: OwnedSemaphorePermit,
    _pod_bytes: OwnedSemaphorePermit,
    _index_bytes: OwnedSemaphorePermit,
}

impl Entry {
    /// Drops capacity permits (and payload) before returning the completion channel so a
    /// woken caller immediately resubmitting never races against permit release.
    fn into_complete_releasing_permits(self) -> oneshot::Sender<Result<(), WriteError>> {
        let Entry {
            complete,
            _slot,
            _pod_bytes,
            _index_bytes,
            ..
        } = self;
        drop((_slot, _pod_bytes, _index_bytes));
        complete
    }
}

struct Cancellation {
    lane: Arc<WriteLane>,
    id: String,
}

impl Cancellation {
    fn remove(&self) -> bool {
        let mut pending = self.lane.queue.pending.lock().expect("write queue");
        let Some(position) = pending
            .writes
            .iter()
            .position(|entry| entry.write.id == self.id)
        else {
            return false;
        };
        drop(pending.writes.remove(position));
        self.lane.queue.changed.notify_one();
        true
    }
}

impl Drop for Cancellation {
    fn drop(&mut self) {
        self.remove();
    }
}

struct Ticket {
    cancellation: Cancellation,
    receipt: oneshot::Receiver<Result<(), WriteError>>,
    queued_at: Instant,
    expires: Instant,
    start_publisher: bool,
}

impl Ticket {
    async fn wait(mut self, engine: &Engine) -> Result<(), WriteError> {
        let result = match tokio::time::timeout_at(self.expires, &mut self.receipt).await {
            Ok(result) => result,
            Err(_) if self.cancellation.remove() => {
                return Err(WriteError::from_rejection(engine, "wait_timeout"));
            }
            // The publisher already took ownership. Keep waiting for durable
            // publication even when the queue admission deadline has passed.
            Err(_) => (&mut self.receipt).await,
        };
        result.unwrap_or_else(|_| Err(WriteError::from_error(Error::UnknownOutcome)))
    }
}

const QUEUE_TRACE_LOG_BURST: u64 = 5;
const QUEUE_TRACE_LOG_SAMPLE_EVERY: u64 = 256;
static QUEUED_WRITE_FAILURE_LOG_COUNT: AtomicU64 = AtomicU64::new(0);
static PUBLICATION_TRACE_LOG_COUNT: AtomicU64 = AtomicU64::new(0);

fn should_emit_queue_trace(status: u16, counter: &AtomicU64) -> bool {
    status >= 500
        || crate::diag::sample_burst_log(
            counter,
            QUEUE_TRACE_LOG_BURST,
            QUEUE_TRACE_LOG_SAMPLE_EVERY,
        )
        .is_some()
}

impl GroupQueue {
    pub(crate) const DEFAULT_INDEX_WAITERS: usize = DEFAULT_INDEX_WAITERS;
    pub(crate) const MAX_INDEX_WAITERS: usize = MAX_CONFIGURABLE_INDEX_WAITERS;
    pub(crate) const DEFAULT_POD_WRITES: usize = DEFAULT_POD_WRITES;
    pub(crate) const MAX_POD_WRITES: usize = MAX_CONFIGURABLE_POD_WRITES;

    pub(in crate::api) fn new(delay: Duration, bytes: usize, idle_fill: Duration) -> Self {
        let delay = delay.min(Duration::from_secs(2));
        Self {
            limits: GroupLimits {
                members: DEFAULT_MEMBERS,
                delay,
                bytes: bytes.clamp(1, MAX_QUEUE_GROUP_BYTES),
                idle_fill: idle_fill.min(delay),
            },
            max_index_waiters: DEFAULT_INDEX_WAITERS,
            max_pod_writes: DEFAULT_POD_WRITES,
            slots: Arc::new(Semaphore::new(DEFAULT_POD_WRITES)),
            bytes: Arc::new(Semaphore::new(MAX_POD_BYTES)),
        }
    }

    pub(in crate::api) fn set_max_members(&mut self, members: usize) {
        self.limits.members = members;
    }

    pub(in crate::api) fn set_capacity(&mut self, max_index_waiters: usize, max_pod_writes: usize) {
        self.max_index_waiters = max_index_waiters.clamp(1, MAX_CONFIGURABLE_INDEX_WAITERS);
        self.max_pod_writes = max_pod_writes.clamp(1, MAX_CONFIGURABLE_POD_WRITES);
        self.slots = Arc::new(Semaphore::new(self.max_pod_writes));
    }

    pub(in crate::api) async fn drain(&self, deadline: Instant) -> crate::Result<()> {
        let _drained = tokio::time::timeout_at(
            deadline,
            self.slots.acquire_many(self.max_pod_writes as u32),
        )
        .await
        .map_err(|_| Error::Dependency("queued write publication did not drain".into()))?
        .expect("queued write permits are never closed");
        Ok(())
    }

    pub(in crate::api) async fn submit(
        &self,
        api: &Api,
        lane: Arc<WriteLane>,
        principal: &Principal,
        id: &IndexId,
        write: Write,
    ) -> Result<(), WriteError> {
        if principal.tenant() != id.tenant {
            return Err(WriteError::from_error(Error::Unauthorized));
        }
        let bytes = match write.put_bytes {
            Some(bytes) => bytes,
            None => s3v_format::json_encoded_len(&write.mutations).map_err(|_| {
                WriteError::from_error(Error::Invalid("cannot encode write mutations".into()))
            })?,
        };
        let trace = (fifo_put_trace::enabled() || crate::read_trace::enabled())
            .then(|| (write.id.clone(), Instant::now()));
        fifo_put_trace::mark("fifo_enqueue_started");
        let ticket = self
            .enqueue(&lane, write, bytes)
            .map_err(|reason| WriteError::from_rejection(&api.engine, reason))?;
        fifo_put_trace::mark_enqueued(ticket.queued_at.into_std());
        #[cfg(test)]
        if let Ok(pair) = super::ENQUEUED_PAIR.try_with(Arc::clone) {
            pair.wait().await;
        }
        if ticket.start_publisher {
            let publisher = Publisher {
                finish_groups: api
                    .writer_routes
                    .as_ref()
                    .map(|routes| routes.group_collection()),
                engine: api.engine.clone(),
                owner: api.config.writer_owner.clone(),
                principal: principal.clone(),
                id: id.clone(),
            };
            let limits = self.limits;
            let io_tenant: Arc<str> = Arc::from(publisher.id.tenant.as_str());
            tokio::spawn(s3v_objstore::with_io_tenant(
                Arc::clone(&io_tenant),
                s3v_query::snapshot::with_cpu_tenant(io_tenant, async move {
                    publisher.run(lane, limits).await
                }),
            ));
        }
        let result = ticket.wait(&api.engine).await;
        if let (Some((request_id, started)), Err(err)) = (trace, &result)
            && should_emit_queue_trace(err.failure.status, &QUEUED_WRITE_FAILURE_LOG_COUNT)
        {
            let line = serde_json::json!({
                "event": "queued_put_failure",
                "request_id": request_id,
                "status": err.failure.status,
                "unix_time_ms": crate::read_trace::unix_time_ms(),
                "elapsed_us": started.elapsed().as_micros(),
            })
            .to_string();
            crate::diag::emit_stderr_async(line);
        }
        result
    }

    fn enqueue(
        &self,
        lane: &Arc<WriteLane>,
        write: Write,
        bytes: usize,
    ) -> Result<Ticket, &'static str> {
        let mut pending = lane.queue.pending.lock().expect("write queue");
        if pending.writes.len() >= self.max_index_waiters {
            return Err("queue_full");
        }
        // Keep both the queued and publishing payloads charged. A hot index
        // has its own byte budget and occupies only a fraction of Pod capacity.
        let index_bytes = lane
            .queue
            .bytes
            .clone()
            .try_acquire_many_owned(bytes as u32)
            .map_err(|_| "queue_full")?;
        let slot = self
            .slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| "pod_queue_full")?;
        let pod_bytes = self
            .bytes
            .clone()
            .try_acquire_many_owned(bytes as u32)
            .map_err(|_| "pod_queue_full")?;

        let queued_at = Instant::now();
        let expires = queued_at + lane.wait + self.limits.delay;
        let (complete, receipt) = oneshot::channel();
        let cancellation = Cancellation {
            lane: lane.clone(),
            id: write.id.clone(),
        };
        pending.writes.push_back(Entry {
            write,
            bytes,
            queued_at,
            collection_wait: Duration::ZERO,
            expires,
            complete,
            _slot: slot,
            _pod_bytes: pod_bytes,
            _index_bytes: index_bytes,
        });
        let start_publisher = !pending.publishing;
        pending.publishing = true;
        lane.queue.changed.notify_one();
        Ok(Ticket {
            cancellation,
            receipt,
            queued_at,
            expires,
            start_publisher,
        })
    }
}

enum Next {
    Idle,
    Collect(Instant),
    Publish(Vec<Entry>),
}

impl IndexQueue {
    fn record_collection(&self, start: Instant, end: Instant) {
        for entry in &mut self.pending.lock().expect("write queue").writes {
            entry.collection_wait += end.saturating_duration_since(start.max(entry.queued_at));
        }
    }

    fn ready(&self, limits: GroupLimits, engine: &Engine) -> Next {
        let mut expired_senders = Vec::new();
        let next = {
            let mut pending = self.pending.lock().expect("write queue");
            let now = Instant::now();
            while pending
                .writes
                .front()
                .is_some_and(|entry| entry.expires <= now)
            {
                let expired = pending.writes.pop_front().expect("expired queue head");
                expired_senders.push(expired.into_complete_releasing_permits());
            }
            let Some(first) = pending.writes.front() else {
                pending.publishing = false;
                return {
                    drop(pending);
                    for complete in expired_senders {
                        let _ =
                            complete.send(Err(WriteError::from_rejection(engine, "wait_timeout")));
                    }
                    Next::Idle
                };
            };
            if first.write.put_bytes.is_none() || first.bytes > limits.bytes {
                Next::Publish(pending.writes.drain(..1).collect())
            } else {
                let mut members = 1;
                let mut bytes = first.bytes;
                let mut mutations = first.write.mutations.len();
                for entry in pending.writes.iter().skip(1).take(limits.members - 1) {
                    // Replacing the two enclosing array brackets with a comma saves
                    // one encoded byte when joining the members' mutation lists.
                    let next_bytes = bytes + entry.bytes - 1;
                    let next_mutations = mutations + entry.write.mutations.len();
                    if entry.write.predecessor != first.write.predecessor
                        || entry.write.min_fence_epoch != first.write.min_fence_epoch
                        || entry.write.freshness_fence != first.write.freshness_fence
                        || entry.write.put_bytes.is_none()
                        || next_bytes > limits.bytes
                        || next_mutations > MAX_MUTATIONS
                    {
                        break;
                    }
                    members += 1;
                    bytes = next_bytes;
                    mutations = next_mutations;
                }
                let deadline = first.queued_at + limits.idle_fill;
                if members > 1
                    && now < deadline
                    && members == pending.writes.len()
                    && members < limits.members
                    && bytes < limits.bytes
                    && mutations < MAX_MUTATIONS
                {
                    Next::Collect(deadline)
                } else {
                    Next::Publish(pending.writes.drain(..members).collect())
                }
            }
        };
        for complete in expired_senders {
            let _ = complete.send(Err(WriteError::from_rejection(engine, "wait_timeout")));
        }
        next
    }
}

struct Publisher {
    finish_groups: Option<tokio::sync::watch::Receiver<Option<IndexId>>>,
    engine: Arc<Engine>,
    owner: String,
    principal: Principal,
    id: IndexId,
}

impl Publisher {
    async fn run(mut self, lane: Arc<WriteLane>, limits: GroupLimits) {
        super::FOREGROUND_WRITE
            .scope(self.engine.metrics(), async {
                loop {
                    let finish = self
                        .finish_groups
                        .as_mut()
                        .is_some_and(|rx| rx.borrow_and_update().as_ref() == Some(&self.id));
                    let current_limits = if finish {
                        GroupLimits {
                            idle_fill: Duration::ZERO,
                            ..limits
                        }
                    } else {
                        limits
                    };
                    match lane.queue.ready(current_limits, &self.engine) {
                        Next::Idle => return,
                        Next::Collect(deadline) => {
                            let start = (fifo_put_trace::enabled() || crate::read_trace::enabled())
                                .then(Instant::now);
                            tokio::select! {
                                _ = tokio::time::sleep_until(deadline) => {},
                                _ = lane.queue.changed.notified() => {},
                                result = async {
                                    match &mut self.finish_groups {
                                        Some(rx) => rx.changed().await,
                                        None => std::future::pending().await,
                                    }
                                } => if result.is_err() { self.finish_groups = None; },
                            }
                            if let Some(start) = start {
                                lane.queue
                                    .record_collection(start, Instant::now().min(deadline));
                            }
                        }
                        Next::Publish(group) => {
                            self.publish(group).await;
                        }
                    }
                }
            })
            .await;
    }

    /// Number of members acknowledged together, or zero after a failure or singleton fallback.
    async fn publish(&self, group: Vec<Entry>) -> usize {
        let mut singleton_kind = "singleton";
        let group_plan = select_group_plan(self.engine.supports_grouped_manifest_slots(), &group);
        if let Some((id, is_manifest_group)) = group_plan {
            let metrics = self.engine.metrics();
            for entry in &group {
                metrics.observe_commit_wait(entry.write.arrived.elapsed());
            }
            metrics.observe_put_group(group.len());
            let mutations = group
                .iter()
                .flat_map(|entry| entry.write.mutations.iter().cloned())
                .collect();
            let started =
                (fifo_put_trace::enabled() || crate::read_trace::enabled()).then(Instant::now);
            let fresh_members = group_fresh_members(&group);
            let (result, publication_scope_id) = if is_manifest_group {
                let members: Vec<(&str, usize)> = group
                    .iter()
                    .map(|entry| (entry.write.id.as_str(), entry.write.mutations.len()))
                    .collect();
                self.commit_grouped(
                    group[0].write.predecessor.as_ref(),
                    group[0].write.min_fence_epoch,
                    group[0].write.freshness_fence.as_ref(),
                    &id,
                    mutations,
                    &members,
                    fresh_members,
                )
                .await
            } else {
                self.commit(
                    group[0].write.predecessor.as_ref(),
                    group[0].write.min_fence_epoch,
                    group[0].write.freshness_fence.as_ref(),
                    &id,
                    mutations,
                    fresh_members,
                )
                .await
            };
            if let Some(started) = started {
                publication_trace(
                    &id,
                    publication_scope_id,
                    "group",
                    group.iter().map(|entry| entry.bytes).sum(),
                    started,
                    group.iter().map(|entry| {
                        (
                            entry.write.id.as_str(),
                            entry.queued_at,
                            entry.collection_wait,
                        )
                    }),
                    &result,
                );
            }
            // A definite validation or quota failure can be retried in order
            // as individual writes. An ambiguous write is never split.
            if !matches!(&result, Err(err) if err.failure.status == 400) {
                let published_members = if result.is_ok() { group.len() } else { 0 };
                let senders: Vec<_> = group
                    .into_iter()
                    .map(Entry::into_complete_releasing_permits)
                    .collect();
                for complete in senders {
                    let _ = complete.send(result.clone());
                }
                return published_members;
            }
            singleton_kind = "fallback";
        }
        for entry in group {
            let Entry {
                write,
                bytes,
                queued_at,
                collection_wait,
                complete,
                _slot,
                _pod_bytes,
                _index_bytes,
                ..
            } = entry;
            let is_put = write.put_bytes.is_some();
            if is_put {
                self.engine
                    .metrics()
                    .observe_commit_wait(write.arrived.elapsed());
                self.engine.metrics().observe_put_group(1);
            }
            let started = (is_put && fifo_put_trace::enabled()).then(Instant::now);
            let (result, publication_scope_id) = self
                .commit(
                    write.predecessor.as_ref(),
                    write.min_fence_epoch,
                    write.freshness_fence.as_ref(),
                    &write.id,
                    write.mutations,
                    write.fresh_server_id,
                )
                .await;
            if let Some(started) = started {
                publication_trace(
                    &write.id,
                    publication_scope_id,
                    singleton_kind,
                    bytes,
                    started,
                    [(write.id.as_str(), queued_at, collection_wait)],
                    &result,
                );
            }
            drop((_slot, _pod_bytes, _index_bytes));
            let _ = complete.send(result);
        }
        0
    }

    async fn commit(
        &self,
        predecessor: Option<&crate::model::WriterToken>,
        min_fence_epoch: Option<u64>,
        freshness_fence: Option<&super::FreshnessWriteFence>,
        request_id: &str,
        mutations: Vec<crate::model::Mutation>,
        fresh_request: bool,
    ) -> (Result<(), WriteError>, Option<u64>) {
        self.commit_inner(
            predecessor,
            min_fence_epoch,
            freshness_fence,
            request_id,
            mutations,
            fresh_request,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_grouped(
        &self,
        predecessor: Option<&crate::model::WriterToken>,
        min_fence_epoch: Option<u64>,
        freshness_fence: Option<&super::FreshnessWriteFence>,
        request_id: &str,
        mutations: Vec<crate::model::Mutation>,
        members: &[(&str, usize)],
        fresh_members: bool,
    ) -> (Result<(), WriteError>, Option<u64>) {
        self.commit_inner(
            predecessor,
            min_fence_epoch,
            freshness_fence,
            request_id,
            mutations,
            fresh_members,
            Some((members, fresh_members)),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_inner(
        &self,
        predecessor: Option<&crate::model::WriterToken>,
        min_fence_epoch: Option<u64>,
        freshness_fence: Option<&super::FreshnessWriteFence>,
        request_id: &str,
        mutations: Vec<crate::model::Mutation>,
        fresh_solo: bool,
        members: Option<(&[(&str, usize)], bool)>,
    ) -> (Result<(), WriteError>, Option<u64>) {
        let started = Instant::now();
        let (result, publication_scope_id) = match members {
            Some((members, fresh_members)) => {
                super::commit_mutations_grouped_fresh(
                    &self.engine,
                    &self.owner,
                    predecessor,
                    min_fence_epoch,
                    freshness_fence,
                    &self.principal,
                    &self.id,
                    request_id,
                    mutations,
                    members,
                    fresh_members,
                )
                .await
            }
            None => {
                commit_mutations_fresh(
                    &self.engine,
                    &self.owner,
                    predecessor,
                    min_fence_epoch,
                    freshness_fence,
                    &self.principal,
                    &self.id,
                    request_id,
                    mutations,
                    fresh_solo,
                )
                .await
            }
        };
        self.engine
            .metrics()
            .observe_queue_publication(started.elapsed());
        (result, publication_scope_id)
    }
}

fn group_fresh_members(group: &[Entry]) -> bool {
    group.iter().all(|entry| entry.write.fresh_server_id)
}

fn select_group_plan(supports_manifest: bool, group: &[Entry]) -> Option<(String, bool)> {
    if !supports_manifest && (2..=s3v_format::queued_group::MAX_MEMBERS).contains(&group.len()) {
        return s3v_commit::encode_queued_group_id(
            group
                .iter()
                .map(|entry| (entry.write.id.as_str(), entry.write.mutations.len())),
        )
        .ok()
        .map(|id| (id, false));
    }
    (2..=s3v_format::queued_group::MAX_MANIFEST_MEMBERS)
        .contains(&group.len())
        .then(|| {
            (
                s3v_commit::encode_manifest_group_id(uuid::Uuid::new_v4()),
                true,
            )
        })
}

fn publication_trace<'a>(
    publication_id: &str,
    publication_scope_id: Option<u64>,
    kind: &'static str,
    encoded_bytes: usize,
    started: Instant,
    entries: impl IntoIterator<Item = (&'a str, Instant, Duration)>,
    result: &Result<(), WriteError>,
) {
    let status = result.as_ref().err().map_or(200, |err| err.failure.status);
    if !should_emit_queue_trace(status, &PUBLICATION_TRACE_LOG_COUNT) {
        return;
    }
    let elapsed_us = started.elapsed().as_micros();
    let (members, collection): (Vec<_>, Vec<_>) = entries
        .into_iter()
        .map(|(id, queued_at, fill)| {
            (
                (id, started.duration_since(queued_at).as_micros()),
                (id, fill.as_micros()),
            )
        })
        .unzip();
    let line = serde_json::json!({
        "event": "queued_put_publication",
        "publication_id": publication_id,
        "publication_scope_id": publication_scope_id,
        "kind": kind,
        "encoded_bytes": encoded_bytes,
        "members_and_queue_us": members,
        "members_and_collection_us": collection,
        "unix_time_ms": crate::read_trace::unix_time_ms(),
        "elapsed_us": elapsed_us,
        "status": status,
    })
    .to_string();
    crate::diag::emit_stderr_async(line);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api::write_admission::WriteAdmission, metadata::memory::MemoryMetadata, model::Mutation,
        storage::ObjectStoreBlob,
    };

    fn lane(admission: &WriteAdmission, index: usize) -> Arc<WriteLane> {
        admission.lane(&IndexId {
            tenant: "tenant".into(),
            index: index.to_string(),
        })
    }

    fn write(id: usize, mutations: usize) -> Write {
        Write {
            _rebalance_guard: None,
            _freshness_guard: None,
            freshness_fence: None,
            min_fence_epoch: None,
            _route_permit: None,
            predecessor: None,
            id: id.to_string(),
            mutations: vec![Mutation::Delete { key: "key".into() }; mutations],
            arrived: std::time::Instant::now(),
            put_bytes: Some(1),
            fresh_server_id: false,
        }
    }

    fn test_engine() -> Engine {
        Engine::new(
            Arc::new(MemoryMetadata::new()),
            Arc::new(ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            ))),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn collection_trace_charges_only_wait_with_a_pending_member() {
        let admission = WriteAdmission::default();
        let lane = lane(&admission, 0);
        let queue = GroupQueue::new(
            Duration::from_secs(1),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        let _first = queue.enqueue(&lane, write(1, 1), 64).unwrap();
        tokio::time::advance(Duration::from_millis(30)).await;
        let start = Instant::now();
        tokio::time::advance(Duration::from_millis(20)).await;
        let _second = queue.enqueue(&lane, write(2, 1), 64).unwrap();
        tokio::time::advance(Duration::from_millis(10)).await;
        lane.queue.record_collection(start, Instant::now());
        let pending = lane.queue.pending.lock().unwrap();
        assert_eq!(pending.writes[0].collection_wait, Duration::from_millis(30));
        assert_eq!(pending.writes[1].collection_wait, Duration::from_millis(10));
    }

    #[tokio::test(start_paused = true)]
    async fn backlog_policy_drains_lone_put_and_consecutive_groups_without_collecting() {
        let wait = Duration::from_millis(1400);
        let queue = GroupQueue::new(wait, DEFAULT_QUEUE_GROUP_BYTES, Duration::ZERO);
        let admission = WriteAdmission::default();
        let lane = lane(&admission, 0);
        let engine = test_engine();
        for (first, count) in [(0, 1), (1, 2), (3, 3)] {
            let tickets: Vec<_> = (first..first + count)
                .map(|id| queue.enqueue(&lane, write(id, 1), 64).unwrap())
                .collect();
            let Next::Publish(group) = lane.queue.ready(queue.limits, &engine) else {
                panic!("eligible backlog should publish on the first poll");
            };
            for (offset, entry) in group.iter().enumerate() {
                assert_eq!(entry.write.id, (first + offset).to_string());
                assert_eq!(entry.expires - entry.queued_at, lane.wait + wait);
            }
            assert_eq!(group.len(), count);
            drop(tickets);
        }
        assert!(matches!(
            lane.queue.ready(queue.limits, &engine),
            Next::Idle
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn opportunistic_fill_uses_oldest_arrival_for_all_concurrent_groups() {
        let admission = WriteAdmission::default();
        let fill = Duration::from_millis(25);
        let queue = GroupQueue::new(Duration::from_millis(100), DEFAULT_QUEUE_GROUP_BYTES, fill);
        let lane = lane(&admission, 0);
        let engine = test_engine();

        // A lone available put never waits for more work.
        let lone = queue.enqueue(&lane, write(0, 32), 64).unwrap();
        assert!(matches!(
            lane.queue.ready(queue.limits, &engine),
            Next::Publish(group) if group.len() == 1
        ));
        assert!(matches!(
            lane.queue.ready(queue.limits, &engine),
            Next::Idle
        ));
        drop(lone);

        // Any compatible concurrent backlog, not just a group following another
        // multi-put publication, collects against the oldest put's deadline.
        let started = Instant::now();
        let tickets: Vec<_> = (1..=2)
            .map(|id| queue.enqueue(&lane, write(id, 1), 64).unwrap())
            .collect();
        assert!(tickets[0].start_publisher);
        assert!(matches!(
            lane.queue.ready(queue.limits, &engine),
            Next::Collect(deadline) if deadline == started + fill
        ));
        tokio::time::advance(Duration::from_millis(14)).await;
        let third = queue.enqueue(&lane, write(3, 1), 64).unwrap();
        assert!(matches!(
            lane.queue.ready(queue.limits, &engine),
            Next::Collect(deadline) if deadline == started + fill
        ));
        tokio::time::advance(fill).await;
        assert!(matches!(
            lane.queue.ready(queue.limits, &engine),
            Next::Publish(group) if group.len() == 3
        ));
        drop((tickets, third));

        let another_lone = queue.enqueue(&lane, write(4, 1), 64).unwrap();
        assert!(matches!(
            lane.queue.ready(queue.limits, &engine),
            Next::Publish(group) if group.len() == 1
        ));
        drop(another_lone);
    }

    #[tokio::test(start_paused = true)]
    async fn opportunistic_fill_stops_at_byte_and_hard_member_limits() {
        let admission = WriteAdmission::default();
        let engine = test_engine();
        for (index, bodies, group_bytes) in [
            (1, vec![100, 100], 199),
            (2, vec![1; DEFAULT_MEMBERS], DEFAULT_QUEUE_GROUP_BYTES),
        ] {
            let fill = Duration::from_millis(25);
            let queue = GroupQueue::new(Duration::from_millis(100), group_bytes, fill);
            let lane = lane(&admission, index);
            let expected = bodies.len();
            let _tickets: Vec<_> = bodies
                .into_iter()
                .enumerate()
                .map(|(id, bytes)| queue.enqueue(&lane, write(id, 1), bytes).unwrap())
                .collect();
            let Next::Publish(group) = lane.queue.ready(queue.limits, &engine) else {
                panic!("a group at a hard size limit must not enter the fill window");
            };
            assert_eq!(group.len(), expected);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn prepare_wakes_only_the_moving_index_collector() {
        let engine = Arc::new(test_engine());
        let id = IndexId {
            tenant: "tenant".into(),
            index: "idx".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        engine
            .create_index(
                &principal,
                &id,
                &crate::model::IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: crate::model::Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        let (tx, rx) = tokio::sync::watch::channel(None);
        let publisher = Publisher {
            finish_groups: Some(rx),
            engine: engine.clone(),
            owner: "writer".into(),
            principal,
            id: id.clone(),
        };
        let wait = Duration::from_millis(1400);
        let queue = GroupQueue::new(wait, DEFAULT_QUEUE_GROUP_BYTES, wait);
        let lane = lane(&WriteAdmission::default(), 0);
        // The first full group publishes immediately. The remaining pair
        // enters the conditional fill window until its owner starts draining.
        let mut tickets = Vec::new();
        for index in 0..DEFAULT_MEMBERS + 2 {
            let mut member = write(index, 1);
            member.id = uuid::Uuid::new_v4().to_string();
            tickets.push(queue.enqueue(&lane, member, 64).unwrap());
        }
        let task = tokio::spawn(publisher.run(lane.clone(), queue.limits));
        tokio::task::yield_now().await;
        tx.send_replace(Some(IndexId {
            tenant: "other".into(),
            index: id.index.clone(),
        }));
        tokio::time::advance(Duration::from_millis(100)).await;
        tokio::task::yield_now().await;
        assert_eq!(lane.queue.pending.lock().unwrap().writes.len(), 2);
        tx.send_replace(Some(id));
        for ticket in tickets {
            tokio::time::timeout(Duration::from_millis(300), ticket.wait(&engine))
                .await
                .unwrap()
                .unwrap();
        }
        task.await.unwrap();
    }

    #[tokio::test]
    async fn validation_fallback_preserves_ordered_single_results() {
        let engine = Arc::new(test_engine());
        let id = IndexId {
            tenant: "tenant".into(),
            index: "idx".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        engine
            .create_index(
                &principal,
                &id,
                &crate::model::IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: crate::model::Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        let publisher = Publisher {
            finish_groups: None,
            engine,
            owner: "writer".into(),
            principal,
            id,
        };
        let queue = GroupQueue::new(
            Duration::from_millis(100),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        let lane = lane(&WriteAdmission::default(), 0);
        let mut valid = write(1, 1);
        valid.id = "9380e69b-4bfd-49fe-8d84-c57db698444b".into();
        let mut invalid = write(2, 1);
        invalid.id = "127cb6a2-82d6-45c8-a073-13bf34dc9429".into();
        invalid.mutations = vec![Mutation::Delete { key: String::new() }];
        let first = queue.enqueue(&lane, valid, 64).unwrap();
        let second = queue.enqueue(&lane, invalid, 64).unwrap();
        let Next::Publish(group) = lane.queue.ready(queue.limits, &publisher.engine) else {
            panic!("fresh backlog should publish immediately")
        };
        assert_eq!(publisher.publish(group).await, 0);
        first.wait(&publisher.engine).await.unwrap();
        assert_eq!(
            second
                .wait(&publisher.engine)
                .await
                .unwrap_err()
                .failure
                .status,
            400
        );
    }

    #[tokio::test(start_paused = true)]
    async fn index_and_pod_queue_limits_release_after_cancellation() {
        let admission = WriteAdmission::default();
        let queue = GroupQueue::new(
            Duration::from_millis(25),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        let hot = lane(&admission, 0);
        let quiet = lane(&admission, 1);
        let mut tickets: Vec<_> = (0..DEFAULT_INDEX_WAITERS)
            .map(|id| queue.enqueue(&hot, write(id, 1), 64).unwrap())
            .collect();
        assert!(tickets[0].start_publisher);
        assert!(tickets[1..].iter().all(|ticket| !ticket.start_publisher));

        assert_eq!(
            queue
                .enqueue(&hot, write(DEFAULT_INDEX_WAITERS, 1), 64)
                .err(),
            Some("queue_full")
        );
        assert_eq!(
            queue
                .enqueue(&quiet, write(DEFAULT_INDEX_WAITERS, 1), 64)
                .err(),
            Some("pod_queue_full")
        );
        drop(tickets.pop());
        assert!(
            queue
                .enqueue(&quiet, write(DEFAULT_INDEX_WAITERS, 1), 64)
                .is_ok()
        );
        assert!(
            queue
                .enqueue(&hot, write(DEFAULT_INDEX_WAITERS, 1), 64)
                .is_ok()
        );
        tickets.clear();

        let large = MAX_INDEX_BYTES / 2;
        let indexes: Vec<_> = (0..MAX_POD_BYTES / MAX_INDEX_BYTES)
            .map(|index| lane(&admission, index + 2))
            .collect();
        for index in &indexes {
            tickets.push(queue.enqueue(index, write(0, 1), large).unwrap());
            tickets.push(queue.enqueue(index, write(1, 1), large).unwrap());
            assert_eq!(
                queue.enqueue(index, write(2, 1), 64).err(),
                Some("queue_full")
            );
        }
        assert_eq!(
            queue.enqueue(&quiet, write(100, 1), 64).err(),
            Some("pod_queue_full")
        );
        drop(tickets.pop());
        assert!(queue.enqueue(&quiet, write(100, 1), 64).is_ok());
        tickets.clear();

        for id in 0..DEFAULT_POD_WRITES {
            tickets.push(
                queue
                    .enqueue(&lane(&admission, id + 100), write(id, 1), 64)
                    .unwrap(),
            );
        }
        assert_eq!(
            queue.enqueue(&quiet, write(100, 1), 64).err(),
            Some("pod_queue_full")
        );
        drop(tickets.pop());
        assert!(queue.enqueue(&quiet, write(100, 1), 64).is_ok());
        tickets.clear();

        let mut custom = GroupQueue::new(
            Duration::from_millis(25),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        custom.set_capacity(512, 600);
        let custom_tickets: Vec<_> = (0..512)
            .map(|id| custom.enqueue(&hot, write(id, 1), 32).unwrap())
            .collect();
        assert_eq!(
            custom.enqueue(&hot, write(512, 1), 32).err(),
            Some("queue_full")
        );
        let extra_quiet: Vec<_> = (0..88)
            .map(|id| custom.enqueue(&quiet, write(id, 1), 32).unwrap())
            .collect();
        assert_eq!(
            custom.enqueue(&quiet, write(88, 1), 32).err(),
            Some("pod_queue_full")
        );
        drop((custom_tickets, extra_quiet));
    }

    #[tokio::test(start_paused = true)]
    async fn bulk_put_pairs_respect_configured_group_bytes_and_keep_payloads_charged() {
        let engine = test_engine();
        let admission = WriteAdmission::default();
        let member_bytes = 141_825;
        for (index, limit, expected_members) in [(0, 256 * 1024, 1), (1, 512 * 1024, 2)] {
            let queue = GroupQueue::new(Duration::from_millis(140), limit, Duration::ZERO);
            let lane = lane(&admission, index);
            let tickets: Vec<_> = (0..2)
                .map(|id| queue.enqueue(&lane, write(id, 128), member_bytes).unwrap())
                .collect();
            let Next::Publish(active) = lane.queue.ready(queue.limits, &engine) else {
                panic!("bulk backlog should publish immediately");
            };
            assert_eq!(active.len(), expected_members);
            assert_eq!(
                lane.queue.bytes.available_permits(),
                MAX_INDEX_BYTES - 2 * member_bytes
            );
            assert_eq!(
                queue.bytes.available_permits(),
                MAX_POD_BYTES - 2 * member_bytes
            );
            drop((active, tickets));
            assert_eq!(queue.bytes.available_permits(), MAX_POD_BYTES);
        }

        let mib_queue = GroupQueue::new(
            Duration::from_millis(140),
            MAX_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        assert_eq!(mib_queue.limits.bytes, 1024 * 1024);
        assert_eq!(
            GroupQueue::new(
                Duration::from_millis(140),
                MAX_QUEUE_GROUP_BYTES + 1,
                Duration::ZERO,
            )
            .limits
            .bytes,
            MAX_QUEUE_GROUP_BYTES
        );
        let wide_lane = lane(&admission, 2);
        let wide_bytes = 300_000;
        let wide_tickets: Vec<_> = (0..3)
            .map(|id| {
                mib_queue
                    .enqueue(&wide_lane, write(id, 85), wide_bytes)
                    .unwrap()
            })
            .collect();
        let Next::Publish(active) = wide_lane.queue.ready(mib_queue.limits, &engine) else {
            panic!("1 MiB group backlog should publish immediately");
        };
        assert_eq!(active.len(), 3);
        drop((active, wide_tickets));
        assert_eq!(mib_queue.bytes.available_permits(), MAX_POD_BYTES);
    }

    #[tokio::test(start_paused = true)]
    async fn queue_flush_limits_and_expiration_leave_publishing_work_charged() {
        let admission = WriteAdmission::default();
        let delay = Duration::from_millis(100);
        let queue = GroupQueue::new(delay, 199, Duration::ZERO);
        let lane = lane(&admission, 0);
        let engine = test_engine();

        // The first two bodies use the exact group byte allowance.
        let a = queue.enqueue(&lane, write(0, 1), 100).unwrap();

        let b = queue.enqueue(&lane, write(1, 1), 100).unwrap();
        let Next::Publish(active) = lane.queue.ready(queue.limits, &engine) else {
            panic!("byte-limited group did not publish");
        };
        assert_eq!(active.len(), 2);
        drop((a, b));
        assert_eq!(queue.slots.available_permits(), DEFAULT_POD_WRITES - 2);
        let expires = Instant::now() + lane.wait + delay;
        let waiter = queue.enqueue(&lane, write(2, 1), 100).unwrap();
        assert!(!waiter.start_publisher);
        queue.drain(expires).await.unwrap_err();
        assert_eq!(waiter.wait(&engine).await.unwrap_err().failure.status, 429);
        assert!(matches!(
            lane.queue.ready(queue.limits, &engine),
            Next::Idle
        ));
        drop(active);
        queue.drain(Instant::now() + delay).await.unwrap();

        let first = queue
            .enqueue(&lane, write(0, MAX_MUTATIONS - 1), 50)
            .unwrap();
        let second = queue.enqueue(&lane, write(1, 2), 50).unwrap();
        assert!(first.start_publisher);
        let Next::Publish(front) = lane.queue.ready(queue.limits, &engine) else {
            panic!("mutation-limited group did not publish");
        };
        assert_eq!(front.len(), 1);
        assert!(
            matches!(lane.queue.ready(queue.limits, &engine), Next::Publish(group) if group.len() == 1)
        );
        drop((first, second, front));

        let group: Vec<_> = (0..DEFAULT_MEMBERS)
            .map(|id| queue.enqueue(&lane, write(id, 1), 20).unwrap())
            .collect();
        let Next::Publish(publishing) = lane.queue.ready(queue.limits, &engine) else {
            panic!("member-limited group did not publish");
        };
        assert_eq!(publishing.len(), DEFAULT_MEMBERS);
        drop((group, publishing));
    }

    #[tokio::test(start_paused = true)]
    async fn fresh_members_requires_every_entry_to_have_fresh_server_id() {
        let engine = test_engine();
        let admission = WriteAdmission::default();
        let queue = GroupQueue::new(
            Duration::from_millis(100),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );

        let all_fresh_lane = lane(&admission, 0);
        let mut t1 = write(1, 1);
        t1.fresh_server_id = true;
        let mut t2 = write(2, 1);
        t2.fresh_server_id = true;
        let _tickets = (
            queue.enqueue(&all_fresh_lane, t1, 32).unwrap(),
            queue.enqueue(&all_fresh_lane, t2, 32).unwrap(),
        );
        let Next::Publish(all_fresh_group) = all_fresh_lane.queue.ready(queue.limits, &engine)
        else {
            panic!("expected publishable fresh group");
        };
        assert!(group_fresh_members(&all_fresh_group));
        drop(all_fresh_group);

        let mixed_lane = lane(&admission, 1);
        let mut m1 = write(3, 1);
        m1.fresh_server_id = true;
        let m2 = write(4, 1);
        let _mixed_tickets = (
            queue.enqueue(&mixed_lane, m1, 32).unwrap(),
            queue.enqueue(&mixed_lane, m2, 32).unwrap(),
        );
        let Next::Publish(mixed_group) = mixed_lane.queue.ready(queue.limits, &engine) else {
            panic!("expected publishable mixed group");
        };
        assert!(!group_fresh_members(&mixed_group));
    }

    #[tokio::test(start_paused = true)]
    async fn group_plan_uses_g4_for_slot_engines_and_g3_for_small_non_slot_groups() {
        let engine = test_engine();
        let admission = WriteAdmission::default();
        let queue = GroupQueue::new(
            Duration::from_millis(100),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        let group_lane = lane(&admission, 0);
        let mut t1 = write(1, 1);
        t1.id = uuid::Uuid::new_v4().to_string();
        let mut t2 = write(2, 1);
        t2.id = uuid::Uuid::new_v4().to_string();
        let _tickets = (
            queue.enqueue(&group_lane, t1, 32).unwrap(),
            queue.enqueue(&group_lane, t2, 32).unwrap(),
        );
        let Next::Publish(group) = group_lane.queue.ready(queue.limits, &engine) else {
            panic!("expected publishable 2-member group");
        };

        let (slot_id, slot_is_manifest) = select_group_plan(true, &group).unwrap();
        assert!(slot_is_manifest);
        assert!(slot_id.starts_with("g4_"));

        let (mem_id, mem_is_manifest) = select_group_plan(false, &group).unwrap();
        assert!(!mem_is_manifest);
        assert!(mem_id.starts_with("g2_"));
        drop(group);
        drop(_tickets);

        let mut wide_queue = GroupQueue::new(
            Duration::from_millis(100),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        wide_queue.set_max_members(5);
        let wide_lane = lane(&admission, 1);
        let wide_tickets: Vec<_> = (0..5)
            .map(|id| {
                let mut entry = write(id, 1);
                entry.id = uuid::Uuid::new_v4().to_string();
                wide_queue.enqueue(&wide_lane, entry, 32).unwrap()
            })
            .collect();
        let Next::Publish(wide_group) = wide_lane.queue.ready(wide_queue.limits, &engine) else {
            panic!("expected publishable 5-member group");
        };
        assert_eq!(wide_group.len(), 5);
        let (slot_wide_id, slot_wide_manifest) = select_group_plan(true, &wide_group).unwrap();
        assert!(slot_wide_manifest);
        assert!(slot_wide_id.starts_with("g4_"));

        let (mem_wide_id, mem_wide_manifest) = select_group_plan(false, &wide_group).unwrap();
        assert!(!mem_wide_manifest);
        assert!(mem_wide_id.starts_with("g3_queue_"));
        drop((wide_group, wide_tickets));
    }

    #[test]
    fn queue_trace_sampler_rates_non_5xx_and_preserves_5xx() {
        let counter = AtomicU64::new(0);
        let mut emitted = Vec::new();
        for seq in 1..=512u64 {
            if should_emit_queue_trace(200, &counter) {
                emitted.push(seq);
            }
        }
        assert_eq!(emitted, vec![1, 2, 3, 4, 5, 256, 512]);
        assert!(should_emit_queue_trace(503, &counter));
        assert!(should_emit_queue_trace(500, &counter));
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 512);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sequential_writes_with_single_pod_slot_never_hit_spurious_capacity() {
        let engine = Arc::new(test_engine());
        let id = IndexId {
            tenant: "tenant-seq-slot".into(),
            index: "idx".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        engine
            .create_index(
                &principal,
                &id,
                &crate::model::IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: crate::model::Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        let mut queue = GroupQueue::new(
            Duration::from_millis(5),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        queue.set_capacity(1, 1);
        let lane = lane(&WriteAdmission::default(), 0);
        for iter in 0..50usize {
            let mut w = write(iter, 1);
            w.id = uuid::Uuid::new_v4().to_string();
            let ticket = queue
                .enqueue(&lane, w, 64)
                .unwrap_or_else(|err| panic!("iteration {iter} hit spurious {err}"));
            let start_publisher = ticket.start_publisher;
            let publisher = Publisher {
                finish_groups: None,
                engine: engine.clone(),
                owner: "writer".into(),
                principal: principal.clone(),
                id: id.clone(),
            };
            if start_publisher {
                let lane_c = lane.clone();
                let limits = queue.limits;
                tokio::spawn(async move { publisher.run(lane_c, limits).await });
            }
            ticket
                .wait(&engine)
                .await
                .unwrap_or_else(|err| panic!("iteration {iter} failed: {err:?}"));
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct PermitSnapshot {
        slots: usize,
        pod_bytes: usize,
        index_bytes: usize,
        pending_unlocked: bool,
    }

    struct RecordingWaker {
        slots: Arc<Semaphore>,
        pod_bytes: Arc<Semaphore>,
        lane: Arc<WriteLane>,
        snapshots: Arc<Mutex<Vec<(usize, PermitSnapshot)>>>,
        member: usize,
    }

    impl std::task::Wake for RecordingWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            let pending_unlocked = self.lane.queue.pending.try_lock().is_ok();
            let snapshot = PermitSnapshot {
                slots: self.slots.available_permits(),
                pod_bytes: self.pod_bytes.available_permits(),
                index_bytes: self.lane.queue.bytes.available_permits(),
                pending_unlocked,
            };
            self.snapshots.lock().unwrap().push((self.member, snapshot));
        }
    }

    fn register_recording_waker(
        ticket: &mut Ticket,
        queue: &GroupQueue,
        lane: &Arc<WriteLane>,
        snapshots: &Arc<Mutex<Vec<(usize, PermitSnapshot)>>>,
        member: usize,
    ) -> std::task::Waker {
        let waker = std::task::Waker::from(Arc::new(RecordingWaker {
            slots: queue.slots.clone(),
            pod_bytes: queue.bytes.clone(),
            lane: lane.clone(),
            snapshots: snapshots.clone(),
            member,
        }));
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(
            std::pin::Pin::new(&mut ticket.receipt)
                .poll(&mut cx)
                .is_pending(),
            "member {member} receipt must be pending before completion"
        );
        waker
    }

    async fn create_test_index(engine: &Engine, tenant: &str, index: &str) -> (Principal, IndexId) {
        let id = IndexId {
            tenant: tenant.into(),
            index: index.into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        engine
            .create_index(
                &principal,
                &id,
                &crate::model::IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: crate::model::Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        (principal, id)
    }

    #[tokio::test(start_paused = true)]
    async fn singleton_publish_releases_permits_before_waking_receipt() {
        let engine = Arc::new(test_engine());
        let (principal, id) = create_test_index(&engine, "tenant-singleton-waker", "idx").await;
        let mut queue = GroupQueue::new(
            Duration::from_millis(10),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        queue.set_capacity(1, 1);
        let lane = lane(&WriteAdmission::default(), 0);
        let mut w = write(1, 1);
        w.id = uuid::Uuid::new_v4().to_string();
        let mut ticket = queue.enqueue(&lane, w, 64).unwrap();
        assert_eq!(queue.slots.available_permits(), 0);
        assert_eq!(queue.bytes.available_permits(), MAX_POD_BYTES - 64);
        assert_eq!(lane.queue.bytes.available_permits(), MAX_INDEX_BYTES - 64);

        let snapshots = Arc::new(Mutex::new(Vec::new()));
        let waker = register_recording_waker(&mut ticket, &queue, &lane, &snapshots, 0);
        let Next::Publish(group) = lane.queue.ready(queue.limits, &engine) else {
            panic!("expected singleton publish");
        };
        assert_eq!(group.len(), 1);
        let publisher = Publisher {
            finish_groups: None,
            engine: engine.clone(),
            owner: "writer".into(),
            principal,
            id,
        };
        publisher.publish(group).await;

        let recorded = snapshots.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![(
                0,
                PermitSnapshot {
                    slots: 1,
                    pod_bytes: MAX_POD_BYTES,
                    index_bytes: MAX_INDEX_BYTES,
                    pending_unlocked: true,
                }
            )],
            "singleton publish must release all permits before waking the receipt"
        );
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(matches!(
            std::pin::Pin::new(&mut ticket.receipt).poll(&mut cx),
            std::task::Poll::Ready(Ok(Ok(())))
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn grouped_publish_releases_all_member_permits_before_first_waker() {
        let engine = Arc::new(test_engine());
        let (principal, id) = create_test_index(&engine, "tenant-group-waker", "idx").await;
        let mut queue = GroupQueue::new(
            Duration::from_millis(10),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        queue.set_capacity(2, 2);
        let lane = lane(&WriteAdmission::default(), 0);
        let mut w0 = write(1, 1);
        w0.id = uuid::Uuid::new_v4().to_string();
        let mut w1 = write(2, 1);
        w1.id = uuid::Uuid::new_v4().to_string();
        let mut ticket0 = queue.enqueue(&lane, w0, 64).unwrap();
        let mut ticket1 = queue.enqueue(&lane, w1, 80).unwrap();
        assert_eq!(queue.slots.available_permits(), 0);
        assert_eq!(queue.bytes.available_permits(), MAX_POD_BYTES - 144);
        assert_eq!(lane.queue.bytes.available_permits(), MAX_INDEX_BYTES - 144);

        let snapshots = Arc::new(Mutex::new(Vec::new()));
        let waker0 = register_recording_waker(&mut ticket0, &queue, &lane, &snapshots, 0);
        let waker1 = register_recording_waker(&mut ticket1, &queue, &lane, &snapshots, 1);
        let Next::Publish(group) = lane.queue.ready(queue.limits, &engine) else {
            panic!("expected grouped publish");
        };
        assert_eq!(group.len(), 2);
        let publisher = Publisher {
            finish_groups: None,
            engine: engine.clone(),
            owner: "writer".into(),
            principal,
            id,
        };
        assert_eq!(publisher.publish(group).await, 2);

        let recorded = snapshots.lock().unwrap().clone();
        assert_eq!(recorded.len(), 2);
        let expected = PermitSnapshot {
            slots: 2,
            pod_bytes: MAX_POD_BYTES,
            index_bytes: MAX_INDEX_BYTES,
            pending_unlocked: true,
        };
        assert_eq!(
            recorded[0].1, expected,
            "first woken group member must observe all group permits already released"
        );
        assert_eq!(recorded[1].1, expected);

        let mut cx0 = std::task::Context::from_waker(&waker0);
        let mut cx1 = std::task::Context::from_waker(&waker1);
        assert!(matches!(
            std::pin::Pin::new(&mut ticket0.receipt).poll(&mut cx0),
            std::task::Poll::Ready(Ok(Ok(())))
        ));
        assert!(matches!(
            std::pin::Pin::new(&mut ticket1.receipt).poll(&mut cx1),
            std::task::Poll::Ready(Ok(Ok(())))
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn expired_entry_releases_permits_before_signaling_wait_timeout() {
        let engine = Arc::new(test_engine());
        let mut queue = GroupQueue::new(
            Duration::from_millis(10),
            DEFAULT_QUEUE_GROUP_BYTES,
            Duration::ZERO,
        );
        queue.set_capacity(1, 1);
        let lane_idle = lane(&WriteAdmission::default(), 0);
        let mut first_write = write(1, 1);
        first_write.id = uuid::Uuid::new_v4().to_string();
        let mut first_ticket = queue.enqueue(&lane_idle, first_write, 64).unwrap();
        let idle_snapshots = Arc::new(Mutex::new(Vec::new()));
        let idle_waker =
            register_recording_waker(&mut first_ticket, &queue, &lane_idle, &idle_snapshots, 0);
        tokio::time::advance(lane_idle.wait + queue.limits.delay + Duration::from_millis(1)).await;
        assert!(matches!(
            lane_idle.queue.ready(queue.limits, &engine),
            Next::Idle
        ));
        assert_eq!(
            *idle_snapshots.lock().unwrap(),
            vec![(
                0,
                PermitSnapshot {
                    slots: 1,
                    pod_bytes: MAX_POD_BYTES,
                    index_bytes: MAX_INDEX_BYTES,
                    pending_unlocked: true,
                }
            )],
            "idle expiry must release permits and unlock pending before waking wait_timeout"
        );
        let mut cx = std::task::Context::from_waker(&idle_waker);
        let std::task::Poll::Ready(Ok(Err(err))) =
            std::pin::Pin::new(&mut first_ticket.receipt).poll(&mut cx)
        else {
            panic!("expected wait_timeout error on expired ticket");
        };
        assert_eq!(err.failure.status, 429);
        assert_eq!(queue.slots.available_permits(), 1);
        let mut second_write = write(2, 1);
        second_write.id = uuid::Uuid::new_v4().to_string();
        let second_ticket = queue
            .enqueue(&lane_idle, second_write, 64)
            .expect("slot must already be released when wait_timeout is signaled");
        drop((second_ticket, lane_idle));

        // Also cover the non-empty ready() expiration path where a newer entry remains queued.
        queue.set_capacity(2, 2);
        let lane_nonempty = lane(&WriteAdmission::default(), 1);
        let mut expiring = write(3, 1);
        expiring.id = uuid::Uuid::new_v4().to_string();
        let mut expiring_ticket = queue.enqueue(&lane_nonempty, expiring, 64).unwrap();
        tokio::time::advance(Duration::from_millis(5)).await;
        let mut fresh = write(4, 1);
        fresh.id = uuid::Uuid::new_v4().to_string();
        let fresh_ticket = queue.enqueue(&lane_nonempty, fresh, 80).unwrap();
        let nonempty_snapshots = Arc::new(Mutex::new(Vec::new()));
        let nonempty_waker = register_recording_waker(
            &mut expiring_ticket,
            &queue,
            &lane_nonempty,
            &nonempty_snapshots,
            0,
        );
        tokio::time::advance(lane_nonempty.wait + queue.limits.delay - Duration::from_millis(4))
            .await;
        let Next::Publish(group) = lane_nonempty.queue.ready(queue.limits, &engine) else {
            panic!("expected remaining non-expired entry to publish");
        };
        assert_eq!(group.len(), 1);
        assert_eq!(
            *nonempty_snapshots.lock().unwrap(),
            vec![(
                0,
                PermitSnapshot {
                    slots: 1,
                    pod_bytes: MAX_POD_BYTES - 80,
                    index_bytes: MAX_INDEX_BYTES - 80,
                    pending_unlocked: true,
                }
            )],
            "non-empty expiry must release permits and unlock pending before waking wait_timeout"
        );
        let mut cx = std::task::Context::from_waker(&nonempty_waker);
        let std::task::Poll::Ready(Ok(Err(err))) =
            std::pin::Pin::new(&mut expiring_ticket.receipt).poll(&mut cx)
        else {
            panic!("expected wait_timeout error on expiring head");
        };
        assert_eq!(err.failure.status, 429);
        drop((group, fresh_ticket, lane_nonempty));
    }
}
