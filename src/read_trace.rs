//! Opt-in, request-correlated timing for signed vector-read qualification.
use std::{
    cell::RefCell,
    future::Future,
    sync::OnceLock,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::Serialize;
pub(crate) mod checkpoint_output;

tokio::task_local! {
    static TRACE: Scope;
}

#[cfg(test)]
tokio::task_local! {
    pub(crate) static REQUIRE_ANN_SUCCESS: ();
}

#[derive(Default)]
struct Trace {
    phases: Vec<Phase>,
    events: Vec<&'static str>,
    cursor: Option<u64>,
    indexed_through: Option<u64>,
    wal_floor: Option<u64>,
    wal_batches: Option<usize>,
    post_watermark_wal_batches: Option<usize>,
    wal_blob_fetches: Option<u64>,
    cpu_refusal: Option<&'static str>,
    posting_cpu_refusal: Option<s3v_query::snapshot::checkpoint_cpu_trace::Snapshot>,
    read_cpu_waits: u32,
    posting_cpu_waits: u32,
    posting_cpu_wait_us: u128,
    posting_cpu_refusal_after_wait: bool,
    overlay_cpu_waits: u32,
    read_cpu_wait_us: u128,
    pending_get_family: Option<&'static str>,
    wal_cache_hits: Option<u64>,
    ann_prefix_batches: Option<usize>,
    ann_shared_wal_batches: Option<usize>,
    ann_wal_join_wait_us: Option<u128>,
    read_families: ReadFamilies,
    wal_retention: Option<s3v_query::snapshot::WalRetentionTiming>,
    wal_batch_bytes: Option<u64>,
}

// One aggregate per family. busy_us is the union of its active intervals for this
// request, while summed_us includes overlapping reads. Families can overlap each other.
#[derive(Default, Serialize)]
struct ReadFamilies {
    wal: FamilyReads,
    posting: FamilyReads,
    checkpoint: FamilyReads,
    other: FamilyReads,
}

impl ReadFamilies {
    fn get_mut(&mut self, family: s3v_query::snapshot::IoFamily) -> &mut FamilyReads {
        use s3v_query::snapshot::IoFamily;
        match family {
            IoFamily::Wal => &mut self.wal,
            IoFamily::Posting => &mut self.posting,
            IoFamily::Checkpoint => &mut self.checkpoint,
            IoFamily::Other => &mut self.other,
        }
    }
}

#[derive(Default, Serialize)]
struct FamilyReads {
    #[serde(flatten)]
    io: s3v_query::snapshot::IoFamilyCounters,
    summed_us: u128,
    busy_us: u128,
    #[serde(skip)]
    active: usize,
    #[serde(skip)]
    busy_since: Option<Instant>,
}

impl FamilyReads {
    fn begin(&mut self, now: Instant) {
        self.io.begin();
        self.active += 1;
        self.busy_since.get_or_insert(now);
    }

    fn finish(&mut self, started: Instant, now: Instant, bytes: Option<(u64, u64)>) {
        self.active -= 1;
        self.summed_us += (now - started).as_micros();
        if self.active == 0 {
            self.busy_us += (now - self.busy_since.take().unwrap()).as_micros();
        }
        self.io.finish(bytes);
    }
}

pub(crate) struct ObjectRead {
    family: s3v_query::snapshot::IoFamily,
    start: Instant,
    bytes: Option<(u64, u64)>,
}
impl ObjectRead {
    pub(crate) fn success(&mut self, stored: u64, returned: usize) {
        self.bytes = Some((stored, returned as u64));
    }
}
impl Drop for ObjectRead {
    fn drop(&mut self) {
        let now = Instant::now();
        let _ = TRACE.try_with(|scope| {
            scope
                .trace
                .borrow_mut()
                .read_families
                .get_mut(self.family)
                .finish(self.start, now, self.bytes);
        });
    }
}
pub(crate) fn start_object_read(key: &str) -> Option<ObjectRead> {
    if !active() {
        return None;
    }
    let family = s3v_query::snapshot::IoFamily::from_label(object_family(key));
    let start = Instant::now();
    let _ = TRACE.try_with(|scope| {
        scope
            .trace
            .borrow_mut()
            .read_families
            .get_mut(family)
            .begin(start);
    });
    Some(ObjectRead {
        family,
        start,
        bytes: None,
    })
}

#[derive(Serialize)]
struct Phase {
    name: &'static str,
    ended_us: u128,
    elapsed_us: u128,
}

struct Scope {
    started: Instant,
    trace: RefCell<Trace>,
}

impl Scope {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            trace: RefCell::default(),
        }
    }
}

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("S3SEARCH_VECTOR_READ_TRACE").as_deref() == Ok("1"))
}

pub(crate) fn unix_time_ms() -> Option<u128> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|elapsed| elapsed.as_millis())
}

pub(crate) fn request_enabled(operation: &str) -> bool {
    matches!(operation, "GetVectors" | "QueryVectors") && enabled()
}

/// Execute a traced request after dispatch has selected the opt-in path.
pub(crate) async fn request(
    operation: &str,
    run: impl Future<Output = crate::api::ApiResponse>,
) -> crate::api::ApiResponse {
    let unix_started_ms = unix_time_ms();
    let started = Instant::now();
    TRACE
        .scope(Scope::new(), async {
            static CPU_TRACE: OnceLock<bool> = OnceLock::new();
            let capture_cpu = *CPU_TRACE.get_or_init(|| std::env::var("S3SEARCH_READ_CPU_OWNER_TRACE").as_deref() == Ok("1"));
            let io = s3v_objstore::with_read_io_scope(async {
                if s3v_query::snapshot::checkpoint_cpu_trace::enabled() {
                    let owner = match s3v_objstore::cpu_owner_label() {
                        "unclassified" if operation == "GetVectors" => "point_read",
                        "unclassified" => "query",
                        owner => owner,
                    };
                    s3v_query::snapshot::checkpoint_cpu_trace::with_read_owner(owner, run).await
                } else { run.await }
            });
            let ((response, read_scope), cpu_scope) = if capture_cpu {
                let (result, id) = s3v_query::snapshot::with_read_cpu_trace(|event| {
                    eprintln!("{}", serde_json::to_string(&event).expect("serializable CPU event"));
                }, io).await;
                (result, Some(id))
            } else {
                (io.await, None)
            };
            let trace = TRACE.with(|scope| scope.trace.take());
            #[cfg(test)]
            if response.status == 200 && REQUIRE_ANN_SUCCESS.try_with(|_| ()).is_ok() {
                assert_eq!(operation, "QueryVectors");
                assert!(trace.events.contains(&"ann"));
                assert!(!trace.events.iter().any(|e| matches!(*e, "packed_exact" | "materialized_exact")));
                assert!(trace.read_families.posting.io.successes > 0, "expected verified posting reads");
            }
            eprintln!(
                "{}",
                serde_json::json!({
                    "api_version": 1, "event": "vector_read_timing", "operation": operation, "io_read_scope": read_scope, "cpu_scope": cpu_scope,
                    "request_id": response.request_id, "status": response.status,
                    "error_code": response.error_code,
                    "unix_started_ms": unix_started_ms, "unix_time_ms": unix_time_ms(),
                    "elapsed_us": started.elapsed().as_micros(), "phases": trace.phases,
                    "events": trace.events, "cursor": trace.cursor,
                    "indexed_through": trace.indexed_through,
                    "wal_floor": trace.wal_floor, "wal_batches": trace.wal_batches,
                    "post_watermark_wal_batches": trace.post_watermark_wal_batches,
                    "wal_blob_fetches": trace.wal_blob_fetches,
                    "wal_cache_hits": trace.wal_cache_hits,
                    "ann_prefix_batches": trace.ann_prefix_batches,
                    "ann_shared_wal_batches": trace.ann_shared_wal_batches,
                    "ann_wal_join_wait_us": trace.ann_wal_join_wait_us,
                    "read_families": trace.read_families,
                    "wal_retention": trace.wal_retention,
                    "cpu_refusal": trace.cpu_refusal, "posting_cpu_refusal": trace.posting_cpu_refusal,
                    "posting_cpu_wait_us": trace.posting_cpu_wait_us, "posting_cpu_refusal_after_wait": trace.posting_cpu_refusal_after_wait,
                    "posting_cpu_waits": trace.posting_cpu_waits, "overlay_cpu_waits": trace.overlay_cpu_waits,
                    "read_cpu_waits":trace.read_cpu_waits, "read_cpu_wait_us":trace.read_cpu_wait_us,
                    "pending_get_family": trace.pending_get_family,
                    "wal_batch_bytes": trace.wal_batch_bytes,
                })
            );
            response
        })
        .await
}

pub(crate) async fn maintenance(lane: &'static str, run: impl Future<Output = bool>) -> bool {
    if !enabled() {
        return run.await;
    }
    traced_maintenance(lane, run).await
}

pub(crate) async fn traced_maintenance(
    lane: &'static str,
    run: impl Future<Output = bool>,
) -> bool {
    let unix_started_ms = unix_time_ms();
    let started = Instant::now();
    TRACE
        .scope(Scope::new(), async {
            let owner = match lane {
                "indexing" => s3v_objstore::IoOwner::IndexingVisit,
                "cleanup" => s3v_objstore::IoOwner::Cleanup,
                _ => s3v_objstore::IoOwner::Unclassified,
            };
            let scanned = s3v_objstore::with_io_owner(owner, run).await;
            let trace = TRACE.with(|scope| scope.trace.take());
            eprintln!(
                "{}",
                serde_json::json!({
                    "api_version": 1, "event": "writer_maintenance_pass_timing", "lane": lane,
                    "unix_started_ms": unix_started_ms, "unix_time_ms": unix_time_ms(),
                    "elapsed_us": started.elapsed().as_micros(), "scanned": scanned,
                    "phases": trace.phases, "events": trace.events,
                })
            );
            scanned
        })
        .await
}

pub(crate) fn maintenance_error_cause(error: &crate::Error) -> &'static str {
    use crate::Error;
    match error {
        Error::Capacity(reason) => match crate::metrics::capacity_resource(reason) {
            "other_capacity" => "capacity",
            resource => resource,
        },
        Error::GenerationConflict => "generation_conflict",
        Error::Fenced => "fenced",
        Error::LeaseExpired => "lease_expired",
        Error::RecoveryProtected => "recovery_protected",
        Error::UnknownOutcome => "unknown_outcome",
        Error::Dependency(_) | Error::ObjectStorage { .. } => "dependency",
        Error::Corrupt(_) | Error::Invalid(_) => "invalid_or_corrupt",
        _ => "other",
    }
}

/// Record the failing maintenance operation without logging raw backend errors.
pub(crate) fn checkpoint_error(
    id: &crate::model::IndexId,
    stage: &'static str,
    error: &crate::Error,
) {
    if !active() {
        return;
    }
    eprintln!(
        "{}",
        serde_json::json!({
            "api_version":1, "event":"checkpoint_error", "index":id,
            "unix_time_ms":unix_time_ms(), "stage":stage, "cause":maintenance_error_cause(error)
        })
    );
}

/// Attribute a failed attempt to record a build failure to the exact claimed job.
pub(crate) fn checkpoint_failure_record_unconfirmed(
    token: &crate::model::JobToken,
    error: &crate::Error,
) {
    if active() {
        eprintln!(
            "{}",
            serde_json::json!({
                "api_version": 1, "event": "checkpoint_claim_lifecycle", "stage": "failure_record_unconfirmed",
                "index": &token.index, "job_id": &token.job_id, "epoch": token.epoch,
                "cause": maintenance_error_cause(error), "unix_time_ms": unix_time_ms()
            })
        );
    }
}

/// Correlate failure recording and later claim attempts without reading metadata again.
pub(crate) fn checkpoint_claim_event(
    id: &crate::model::IndexId,
    job_id: &str,
    epoch: Option<u64>,
    stage: &'static str,
) {
    if active() {
        eprintln!(
            "{}",
            serde_json::json!({
                "api_version": 1, "event": "checkpoint_claim_lifecycle", "index": id,
                "job_id": job_id, "epoch": epoch, "stage": stage, "unix_time_ms": unix_time_ms()
            })
        );
    }
}

/// One opt-in log per observed checkpoint frontier. Keep index identity out of
/// metric labels and use wall time to join with commit and scheduled-visit logs.
pub(crate) fn checkpoint_event(
    id: &crate::model::IndexId,
    stage: &'static str,
    cursor: u64,
    indexed_through: u64,
) {
    if active() {
        eprintln!(
            "{}",
            serde_json::json!({
                "api_version": 1, "event": "checkpoint_frontier", "stage": stage,
                "unix_time_ms": unix_time_ms(), "index": id,
                "cursor": cursor, "indexed_through": indexed_through,
            })
        );
    }
}

pub(crate) fn observe(name: &'static str, elapsed: Duration) {
    let _ = TRACE.try_with(|scope| {
        scope.trace.borrow_mut().phases.push(Phase {
            name,
            ended_us: scope.started.elapsed().as_micros(),
            elapsed_us: elapsed.as_micros(),
        });
    });
}

#[cfg(all(test, target_os = "linux"))]
pub(crate) fn thread_cpu_ns() -> u64 {
    mod linux_clock {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/linux_clock.rs"
        ));
    }
    linux_clock::clock_ns(libc::CLOCK_THREAD_CPUTIME_ID)
}

pub(crate) fn materialization(timing: &s3v_query::snapshot::MaterializationTiming) {
    for (name, elapsed) in [
        ("checkpoint_load", timing.checkpoint_load),
        ("object_reads", timing.object_reads),
        ("wal_decode", timing.wal_decode),
        ("replay", timing.replay),
    ] {
        observe(name, elapsed);
    }
    if timing.replay_thread_cpu_ns.is_some() {
        for (name, elapsed) in [
            ("wal_replay_worker_queue", timing.replay_worker.queue),
            ("wal_replay_worker_apply", timing.replay_worker.apply),
            ("wal_replay_worker_cleanup", timing.replay_worker.cleanup),
            ("wal_replay_apply_cpu", timing.replay_worker.apply_cpu),
            ("wal_replay_cleanup_cpu", timing.replay_worker.cleanup_cpu),
        ] {
            observe(name, elapsed);
        }
    }
    let _ = TRACE.try_with(|scope| {
        let mut trace = scope.trace.borrow_mut();
        trace.cpu_refusal = timing.cpu_refusal;
        trace
            .posting_cpu_refusal
            .clone_from(&timing.posting_cpu_refusal);
        trace.read_cpu_waits = timing.read_cpu_waits;
        trace.posting_cpu_waits = timing.posting_cpu_waits;
        trace.posting_cpu_wait_us = timing.posting_cpu_wait.as_micros();
        trace.posting_cpu_refusal_after_wait = timing.posting_cpu_refusal_after_wait;
        trace.overlay_cpu_waits = timing.overlay_cpu_waits;
        trace.read_cpu_wait_us = timing.read_cpu_wait.as_micros();
        trace.wal_blob_fetches = Some(timing.wal_blob_fetches);
        trace.wal_cache_hits = Some(timing.wal_cache_hits);
        trace.ann_prefix_batches = Some(timing.ann_prefix_batches);
        trace.ann_shared_wal_batches = Some(timing.ann_shared_wal_batches);
        trace.ann_wal_join_wait_us = Some(timing.ann_wal_join_wait.as_micros());
        trace.wal_retention = Some(timing.wal_retention);
        trace.wal_batch_bytes = Some(timing.wal_batch_bytes);
    });
}

pub(crate) fn object_family(key: &str) -> &'static str {
    let mut parts = key.split('/');
    if parts.next() != Some("v1")
        || parts.next() != Some("tenants")
        || parts.nth(1) != Some("indexes")
    {
        return "other";
    }
    match parts.nth(1) {
        Some("wal") => "wal",
        Some("checkpoints") => match parts.nth(1) {
            Some(
                "centroids" | "packed-centroids" | "compact-centroids" | "scaled-postings"
                | "l1-postings",
            ) => "posting",
            Some("centroid-rerank" | "l1-rerank") => "rerank",
            Some("records" | "packed-records") => "records",
            Some("candidate-bundles") => "candidate_bundle",
            Some("scaled-centers" | "l0-centers" | "l1-centers") => "centers",
            Some("manifest" | "l1-dir" | "l1-filters") => "manifest",
            Some("text") => "text",
            _ => "other",
        },
        _ => "other",
    }
}

/// Record the first refused materialization GET. Keep paths and tenant IDs out of traces.
pub(crate) fn pending_get(key: &str) {
    let _ = TRACE.try_with(|scope| {
        scope
            .trace
            .borrow_mut()
            .pending_get_family
            .get_or_insert_with(|| object_family(key));
    });
}

pub(crate) fn event(name: &'static str) {
    let _ = TRACE.try_with(|scope| scope.trace.borrow_mut().events.push(name));
}

pub(crate) fn selected(snapshot: &crate::model::Snapshot) {
    let _ = TRACE.try_with(|scope| {
        let mut trace = scope.trace.borrow_mut();
        trace.cursor = Some(snapshot.cursor);
        trace.indexed_through = snapshot.manifest.as_ref().map(|m| m.indexed_through);
        trace.wal_floor = Some(snapshot.wal_floor);
        trace.wal_batches = Some(snapshot.wal.len());
        let watermark = trace.indexed_through.unwrap_or(0);
        trace.post_watermark_wal_batches = Some(
            snapshot
                .wal
                .iter()
                .filter(|wal| wal.token.last_sequence > watermark)
                .count(),
        );
    });
}

pub(crate) fn active() -> bool {
    TRACE.try_with(|_| ()).is_ok()
}

pub(crate) fn phase(name: &'static str) -> impl Drop {
    struct Timer(Option<(&'static str, Instant)>);
    impl Drop for Timer {
        fn drop(&mut self) {
            if let Some((name, started)) = self.0 {
                observe(name, started.elapsed());
            }
        }
    }
    Timer(TRACE.try_with(|_| (name, Instant::now())).ok())
}

pub(crate) async fn time<T>(name: &'static str, run: impl Future<Output = T>) -> T {
    let _timer = phase(name);
    run.await
}

#[cfg(test)]
pub(crate) mod posting_uploads {
    use super::*;

    #[derive(Default, Serialize)]
    struct Reservations {
        started: usize,
        completed: usize,
        failed: usize,
        elapsed_us: u128,
        max_us: u128,
    }
    tokio::task_local! {
        static COUNTS: RefCell<Reservations>;
    }

    pub(crate) async fn measure<T>(upload: impl Future<Output = T>) -> T {
        if !active() {
            return upload.await;
        }
        COUNTS.scope(RefCell::default(), async {
            let result = upload.await;
            let counts = COUNTS.with(|c| c.take());
            eprintln!("{}",serde_json::json!({"event":"posting_upload_reservations",
                "shared_window":crate::checkpoint::SHARED_POSTING_UPLOAD_WINDOW.try_with(|s| *s).unwrap_or(false),
                "reservations":counts}));
            result
        }).await
    }

    pub(crate) async fn reservation<T>(
        work: impl Future<Output = crate::Result<T>>,
    ) -> crate::Result<T> {
        let Ok(start) = COUNTS.try_with(|c| {
            c.borrow_mut().started += 1;
            Instant::now()
        }) else {
            return work.await;
        };
        let result = work.await;
        let elapsed = start.elapsed().as_micros();
        COUNTS.with(|c| {
            let mut c = c.borrow_mut();
            c.completed += 1;
            c.failed += usize::from(result.is_err());
            c.elapsed_us += elapsed;
            c.max_us = c.max_us.max(elapsed);
        });
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_reads_measure_overlapping_intervals_once_and_count_cancellation() {
        let mut families = ReadFamilies::default();
        let first = Instant::now();
        let second = first + Duration::from_micros(10);
        let third = second + Duration::from_micros(10);
        let fourth = third + Duration::from_micros(10);
        families
            .get_mut(s3v_query::snapshot::IoFamily::from_label("posting"))
            .begin(first);
        families
            .get_mut(s3v_query::snapshot::IoFamily::from_label("rerank"))
            .begin(second);
        families
            .get_mut(s3v_query::snapshot::IoFamily::from_label("posting"))
            .finish(first, third, Some((23, 40)));
        families
            .get_mut(s3v_query::snapshot::IoFamily::from_label("rerank"))
            .finish(second, fourth, None);
        let posting = families.posting;
        assert_eq!((posting.io.attempts, posting.io.successes), (2, 1));
        assert_eq!((posting.summed_us, posting.busy_us), (40, 30));
        assert_eq!(
            (posting.io.stored_bytes, posting.io.returned_bytes),
            (23, 40)
        );
        assert_eq!(families.checkpoint.io.attempts, 0);
    }

    #[tokio::test]
    async fn first_refused_get_family_is_scoped_to_one_request() {
        use crate::{
            Error, Result,
            model::ObjectRef,
            storage::{BlobStore, query::DeadlineQueryStore},
        };
        use bytes::Bytes;

        struct FullStore;

        #[async_trait::async_trait]
        impl BlobStore for FullStore {
            async fn put(&self, _: &str, _: Bytes) -> Result<ObjectRef> {
                unreachable!()
            }

            async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
                Err(Error::Capacity("storage pending operation limit".into()))
            }
        }

        let store = DeadlineQueryStore {
            store: &FullStore,
            posting_wait: Duration::ZERO,
            deadline: tokio::time::Instant::now() + Duration::from_secs(10),
        };
        for (key, expected) in [
            ("v1/tenants/t/indexes/i/wal/slots/1", "wal"),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/scaled-postings/7/4",
                "posting",
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/packed-centroids/7/4",
                "posting",
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/centroid-rerank/0/0",
                "rerank",
            ),
            ("unexpected/path", "other"),
        ] {
            TRACE
                .scope(Scope::new(), async {
                    let reference = ObjectRef { key: key.into(), sha256: String::new(), bytes: 0 };
                    assert!(matches!(store.get(&reference).await,
                        Err(Error::Capacity(reason)) if reason == "storage pending operation limit"));
                    pending_get("v1/tenants/t/indexes/i/wal/slots/2");
                    assert_eq!(
                        TRACE.with(|scope| scope.trace.take().pending_get_family),
                        Some(expected)
                    );
                })
                .await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_traces_keep_their_phases_when_an_inner_operation_times_out() {
        let (read, maintenance) = tokio::join!(
            TRACE.scope(Scope::new(), async {
                let result = tokio::time::timeout(
                    Duration::from_millis(5),
                    time("selection", std::future::pending::<()>()),
                )
                .await;
                assert!(result.is_err());
                TRACE.with(|scope| scope.trace.take())
            }),
            TRACE.scope(Scope::new(), async {
                time(
                    "maintain_open",
                    tokio::time::sleep(Duration::from_millis(1)),
                )
                .await;
                TRACE.with(|scope| scope.trace.take())
            }),
        );

        assert_eq!(read.phases.len(), 1);
        assert_eq!(read.phases[0].name, "selection");
        assert_eq!(maintenance.phases.len(), 1);
        assert_eq!(maintenance.phases[0].name, "maintain_open");
        assert!(!active());
    }

    #[test]
    fn object_family_attributes_hierarchical_flat_and_unknown_keys() {
        use s3v_query::snapshot::IoFamily;

        const CASES: &[(&str, &str, IoFamily)] = &[
            // Hierarchical IVF checkpoint prefixes
            (
                "v1/tenants/t/indexes/i/checkpoints/c/l1-postings/0/2/1",
                "posting",
                IoFamily::Posting,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/l1-dir/0",
                "manifest",
                IoFamily::Checkpoint,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/l1-filters/0",
                "manifest",
                IoFamily::Checkpoint,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/l0-centers/0",
                "centers",
                IoFamily::Checkpoint,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/l1-centers/0/1",
                "centers",
                IoFamily::Checkpoint,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/l1-rerank/0/2/0",
                "rerank",
                IoFamily::Posting,
            ),
            // Existing flat/WAL checkpoint prefixes
            ("v1/tenants/t/indexes/i/wal/slots/1", "wal", IoFamily::Wal),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/centroids/0/0",
                "posting",
                IoFamily::Posting,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/packed-centroids/0/0",
                "posting",
                IoFamily::Posting,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/compact-centroids/0/0",
                "posting",
                IoFamily::Posting,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/scaled-postings/0/0",
                "posting",
                IoFamily::Posting,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/centroid-rerank/0/0",
                "rerank",
                IoFamily::Posting,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/candidate-bundles/0/0",
                "candidate_bundle",
                IoFamily::Posting,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/records/0",
                "records",
                IoFamily::Checkpoint,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/packed-records/0",
                "records",
                IoFamily::Checkpoint,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/scaled-centers/0",
                "centers",
                IoFamily::Checkpoint,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/manifest",
                "manifest",
                IoFamily::Checkpoint,
            ),
            (
                "v1/tenants/t/indexes/i/checkpoints/c/text/0",
                "text",
                IoFamily::Checkpoint,
            ),
            // Unknown / malformed fallbacks
            (
                "v1/tenants/t/indexes/i/checkpoints/c/unknown-family/0",
                "other",
                IoFamily::Other,
            ),
            ("v1/tenants/t/indexes/i/other/0", "other", IoFamily::Other),
            ("unexpected/path", "other", IoFamily::Other),
            ("", "other", IoFamily::Other),
        ];

        for &(key, expected_label, expected_family) in CASES {
            let label = object_family(key);
            assert_eq!(label, expected_label, "key={key}");
            assert_eq!(IoFamily::from_label(label), expected_family, "key={key}");
        }
    }
}
