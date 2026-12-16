use async_trait::async_trait;
use futures::StreamExt;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use s3search::{catalog::ObjectCatalog, metadata::object::ObjectMetadata, model::*};
use std::{
    error::Error as StdError,
    fmt,
    sync::{Arc, Mutex},
};
use tokio::sync::{Barrier, Notify};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderFailure {
    Transport,
}

#[derive(Debug)]
struct InjectedError {
    failure: ProviderFailure,
    stage: &'static str,
}

impl fmt::Display for InjectedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} injected {}", self.failure, self.stage)
    }
}

impl StdError for InjectedError {}

impl ProviderFailure {
    fn error(self, stage: &'static str) -> object_store::Error {
        let source = Box::new(InjectedError {
            failure: self,
            stage,
        });
        match self {
            Self::Transport => object_store::Error::Generic {
                store: "object coordinator test",
                source,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub put_calls: usize,
    pub put_attempt_bytes: u64,
    /// Response range bytes for non-HEAD GETs, before polling their body streams.
    pub get_response_bytes: u64,
    pub get_calls: usize,
    pub delete_calls: usize,
    pub retirement_page_put_attempts: usize,
    pub retirement_page_put_bytes: u64,
    pub retirement_page_get_calls: usize,
    pub retirement_page_response_bytes: u64,
    pub slot_get_calls: usize,
    pub slot_put_calls: usize,
    pub root_get_calls: usize,
    pub creates: usize,
    pub updates: usize,
    pub updates_without_etag: usize,
    pub overwrites: usize,
    pub accepted: usize,
    pub conditional_rejections: usize,
    pub applied_faults: usize,
}

#[derive(Clone)]
struct PutFault {
    failure: ProviderFailure,
    apply: bool,
    path_contains: Option<String>,
}

struct ReadGate {
    remaining: usize,
    barrier: Arc<Barrier>,
    path: Option<Path>,
    path_contains: Option<String>,
}

struct ReadHold {
    skip: usize,
    path: Path,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

struct DeleteHold {
    skip: usize,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

pub struct HeldDelete {
    pub entered: Arc<Notify>,
    release: Arc<Notify>,
}

impl HeldDelete {
    pub fn release(&self) {
        self.release.notify_one();
    }
}

struct ListHold {
    path: String,
    after: usize,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

pub struct HeldList {
    pub entered: Arc<Notify>,
    release: Arc<Notify>,
}

impl HeldList {
    pub fn release(&self) {
        self.release.notify_one();
    }
}

#[derive(Clone)]
pub struct HeldIo {
    pub entered: Arc<Notify>,
    release: Arc<Notify>,
}

impl HeldIo {
    pub fn release(&self) {
        self.release.notify_one();
    }
}

/// Hold GETs of exact fixture keys at the provider until the test releases the group.
pub struct HeldReads {
    keys: std::collections::BTreeSet<Path>,
    arrivals: tokio::sync::Semaphore,
    resume: tokio::sync::Semaphore,
}

impl HeldReads {
    pub async fn wait_for(&self, count: u32) {
        self.arrivals.acquire_many(count).await.unwrap().forget();
    }

    pub fn release(&self) {
        self.resume.close();
    }
}

#[derive(Clone, Copy)]
enum DeleteFault {
    NotFound,
    Generic,
}

enum AppliedTarget {
    Key(Path),
    Directory(Path),
}

impl AppliedTarget {
    fn matches(&self, location: &Path) -> bool {
        match self {
            Self::Key(key) => key == location,
            Self::Directory(dir) => location
                .as_ref()
                .rsplit_once('/')
                .is_some_and(|(parent, _)| parent == dir.as_ref()),
        }
    }
}

#[derive(Default)]
struct Control {
    put_fault: Option<PutFault>,
    next_reply_etag: Option<Option<String>>,
    put_rejections: Option<(String, usize)>,
    put_rejections_until: Option<(String, tokio::time::Instant)>,
    successful_puts_before_fault: usize,
    reconciliation_read_failures: usize,
    pending_read_failures: usize,
    get_fault_path: Option<String>,
    read_gate: Option<ReadGate>,
    read_hold: Option<ReadHold>,
    held_reads: Option<Arc<HeldReads>>,
    update_hold: Option<(Path, usize, HeldIo)>,
    conditional_response_hold: Option<(AppliedTarget, bool, HeldIo)>,
    list_hold: Option<ListHold>,
    delete_hold: Option<DeleteHold>,
    delete_fault: Option<DeleteFault>,
    consumed_faults: usize,
    stats: StoreStats,
    tracked_get_substrings: Vec<(String, usize)>,
}

// Request-local counters on the backing store, below the optional WAL response wrapper.
#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct BackingReads {
    pub gets: u64,
    pub heads: u64,
    pub returned_gets: u64,
    pub bytes: u64,
    pub slot_gets: u64,
    pub slot_bytes: u64,
}
tokio::task_local! {
    pub static BACKING_READS: std::cell::Cell<BackingReads>;
}

// Successful full-object provider responses captured by one synthetic signed read.
type WalResponse = (u64, u64, u64, u64); // slot, start us, response us, ciphertext bytes
tokio::task_local! {
    pub static WAL_RESPONSES: std::cell::RefCell<Vec<WalResponse>>;
}

fn overlap_clock_us() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

/// The only write path delegates the original options, including Create/Update.
pub struct TestStore {
    inner: Arc<dyn ObjectStore>,
    observe_wal: bool,
    control: Mutex<Control>,
    delete_targets: Arc<Mutex<Vec<String>>>,
    io_delay: std::time::Duration,
    root_read_delay: std::time::Duration,
}

impl TestStore {
    pub fn new() -> Self {
        Self::wrapping(Arc::new(InMemory::new()))
    }

    pub fn wrapping(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            observe_wal: false,
            control: Mutex::new(Control::default()),
            delete_targets: Arc::default(),
            io_delay: std::time::Duration::ZERO,
            root_read_delay: std::time::Duration::ZERO,
        }
    }

    #[allow(dead_code)]
    pub fn with_io_delay(mut self, delay: std::time::Duration) -> Self {
        self.io_delay = delay;
        self
    }

    pub fn observing_wal(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            observe_wal: true,
            ..Self::wrapping(inner)
        }
    }

    pub fn with_root_read_delay(mut self, delay: std::time::Duration) -> Self {
        self.root_read_delay = delay;
        self
    }

    pub fn deleted_targets(&self) -> Vec<String> {
        self.delete_targets.lock().expect("test store lock").clone()
    }

    pub fn stats(&self) -> StoreStats {
        self.control.lock().expect("test store lock").stats
    }

    pub fn reset_stats(&self) {
        self.control.lock().expect("test store lock").stats = StoreStats::default();
    }

    #[allow(dead_code)]
    pub fn track_gets_containing(&self, needle: impl Into<String>) {
        let needle = needle.into();
        let mut control = self.control.lock().expect("test store lock");
        if let Some((_, count)) = control
            .tracked_get_substrings
            .iter_mut()
            .find(|(existing, _)| *existing == needle)
        {
            *count = 0;
        } else {
            control.tracked_get_substrings.push((needle, 0));
        }
    }

    #[allow(dead_code)]
    pub fn tracked_get_calls(&self, needle: &str) -> usize {
        self.control
            .lock()
            .expect("test store lock")
            .tracked_get_substrings
            .iter()
            .find_map(|(existing, count)| (existing == needle).then_some(*count))
            .unwrap_or(0)
    }

    /// Number of injected PUT failures reached, including unapplied failures.
    pub fn consumed_faults(&self) -> usize {
        self.control
            .lock()
            .expect("test store lock")
            .consumed_faults
    }

    pub fn uncertain_commit(&self, reconciliation_read_fails: bool) {
        self.lose_put_response_after(0, reconciliation_read_fails);
    }

    pub fn uncertain_path_put(&self, path_contains: &str) {
        self.lose_path_put_response_after(path_contains, 0);
    }

    /// Apply a selected PUT, lose its response, then fail its reconciliation read.
    pub fn lose_path_put_response_after(&self, path_contains: &str, successful: usize) {
        self.lose_path_put_response_with_read_outage(path_contains, successful, 1);
    }

    pub fn lose_path_put_response_with_read_outage(
        &self,
        path_contains: &str,
        successful: usize,
        failed_reads: usize,
    ) {
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.put_fault.is_none());
        assert_eq!(control.successful_puts_before_fault, 0);
        control.put_fault = Some(PutFault {
            failure: ProviderFailure::Transport,
            apply: true,
            path_contains: Some(path_contains.into()),
        });
        control.successful_puts_before_fault = successful;
        control.reconciliation_read_failures = failed_reads;
    }

    pub fn fail_next_get_at(&self, path_contains: &str) {
        self.control.lock().expect("test store lock").get_fault_path = Some(path_contains.into());
    }

    pub fn reject_conditional_puts_at(&self, path_contains: &str, count: usize) {
        assert_ne!(count, 0);
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.put_rejections.is_none());
        control.put_rejections = Some((path_contains.into(), count));
    }

    pub fn all_counted_rejections_consumed(&self) -> bool {
        self.control
            .lock()
            .expect("test store lock")
            .put_rejections
            .is_none()
    }

    pub fn reject_conditional_puts_until(&self, path_contains: &str, until: tokio::time::Instant) {
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.put_rejections_until.is_none());
        control.put_rejections_until = Some((path_contains.into(), until));
    }

    pub fn clear_read_faults(&self) {
        let mut control = self.control.lock().expect("test store lock");
        control.pending_read_failures = 0;
        control.get_fault_path = None;
    }

    pub fn fail_next_delete(&self) {
        self.control.lock().expect("test store lock").delete_fault = Some(DeleteFault::Generic);
    }

    pub fn missing_next_delete(&self) {
        self.control.lock().expect("test store lock").delete_fault = Some(DeleteFault::NotFound);
    }

    pub fn replace_next_reply_etag(&self, etag: Option<&str>) {
        self.control.lock().unwrap().next_reply_etag = Some(etag.map(str::to_owned));
    }

    pub fn lose_put_response_after(&self, successful_puts: usize, reconciliation_read_fails: bool) {
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.put_fault.is_none());
        assert_eq!(control.successful_puts_before_fault, 0);
        control.put_fault = Some(PutFault {
            failure: ProviderFailure::Transport,
            apply: true,
            path_contains: None,
        });
        control.reconciliation_read_failures = usize::from(reconciliation_read_fails);
        control.successful_puts_before_fault = successful_puts;
    }

    pub fn fail_path_put(&self, path_contains: &str, apply: bool) {
        self.fail_path_put_after(path_contains, 0, apply);
    }

    pub fn fail_path_put_after(&self, path_contains: &str, successful: usize, apply: bool) {
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.put_fault.is_none());
        assert_eq!(control.successful_puts_before_fault, 0);
        control.put_fault = Some(PutFault {
            failure: ProviderFailure::Transport,
            apply,
            path_contains: Some(path_contains.into()),
        });
        control.successful_puts_before_fault = successful;
    }

    pub fn synchronize_control_reads(&self, path: Path) {
        self.control.lock().expect("test store lock").read_gate = Some(ReadGate {
            remaining: 2,
            barrier: Arc::new(Barrier::new(2)),
            path: Some(path),
            path_contains: None,
        });
    }

    /// Require `readers` independent matching reads to arrive before any of
    /// them can finish. Use a bounded application timeout around the operation.
    pub fn synchronize_reads_containing(&self, path: &str, readers: usize) {
        assert!(readers > 0);
        self.control.lock().expect("test store lock").read_gate = Some(ReadGate {
            remaining: readers,
            barrier: Arc::new(Barrier::new(readers)),
            path: None,
            path_contains: Some(path.into()),
        });
    }

    pub fn synchronized_reads_completed(&self) -> bool {
        self.control
            .lock()
            .expect("test store lock")
            .read_gate
            .as_ref()
            .is_some_and(|gate| gate.remaining == 0)
    }

    pub fn hold_next_delete(&self) -> HeldDelete {
        self.hold_delete_after(0)
    }

    /// Pause before a later physical delete without advancing the operation.
    /// A caller must first prove the preceding ticket progress is durable.
    pub fn hold_delete_after(&self, skip: usize) -> HeldDelete {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.delete_hold.is_none());
        control.delete_hold = Some(DeleteHold {
            skip,
            entered: entered.clone(),
            release: release.clone(),
        });
        HeldDelete { entered, release }
    }

    pub fn hold_list_after(&self, path_contains: &str, after: usize) -> HeldList {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.list_hold.is_none());
        control.list_hold = Some(ListHold {
            path: path_contains.into(),
            after,
            entered: entered.clone(),
            release: release.clone(),
        });
        HeldList { entered, release }
    }

    pub fn hold_next_update(&self, path: Path) -> HeldIo {
        self.hold_update_after(path, 0)
    }

    /// Pause a CAS on this exact object before the underlying store sees it.
    pub fn hold_update_after(&self, path: Path, skip: usize) -> HeldIo {
        let hold = HeldIo {
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        };
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.update_hold.is_none());
        control.update_hold = Some((path, skip, hold.clone()));
        hold
    }

    /// Pause the response to the first applied conditional update at this key.
    pub fn hold_applied_update_response(&self, path: Path) -> HeldIo {
        self.hold_applied_response(AppliedTarget::Key(path), false)
    }

    pub fn hold_applied_create_response(&self, path: Path) -> HeldIo {
        self.hold_applied_response(AppliedTarget::Key(path), true)
    }

    pub fn hold_applied_create_in(&self, dir: Path) -> HeldIo {
        self.hold_applied_response(AppliedTarget::Directory(dir), true)
    }

    pub fn hold_applied_update_in(&self, dir: Path) -> HeldIo {
        self.hold_applied_response(AppliedTarget::Directory(dir), false)
    }

    fn hold_applied_response(&self, path: AppliedTarget, create: bool) -> HeldIo {
        let hold = HeldIo {
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        };
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.conditional_response_hold.is_none());
        control.conditional_response_hold = Some((path, create, hold.clone()));
        hold
    }

    pub fn hold_reads_at(&self, keys: impl IntoIterator<Item = Path>) -> Arc<HeldReads> {
        let held = Arc::new(HeldReads {
            keys: keys.into_iter().collect(),
            arrivals: tokio::sync::Semaphore::new(0),
            resume: tokio::sync::Semaphore::new(0),
        });
        self.control.lock().expect("test store lock").held_reads = Some(held.clone());
        held
    }

    /// Pause before reading the first object after `skip` matching reads.
    pub fn hold_get_at(&self, path: Path, skip: usize) -> HeldIo {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let mut control = self.control.lock().expect("test store lock");
        assert!(control.read_hold.is_none());
        control.read_hold = Some(ReadHold {
            skip,
            path,
            entered: entered.clone(),
            release: release.clone(),
        });
        HeldIo { entered, release }
    }
}

impl fmt::Debug for TestStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TestStore").finish_non_exhaustive()
    }
}

impl fmt::Display for TestStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("object coordinator test store")
    }
}

fn unused(operation: &str) -> object_store::Error {
    object_store::Error::NotImplemented {
        operation: operation.into(),
        implementer: "object coordinator test store".into(),
    }
}

#[async_trait]
impl ObjectStore for TestStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        if !self.io_delay.is_zero() {
            tokio::time::sleep(self.io_delay).await;
        }
        if matches!(options.mode, PutMode::Update(_)) {
            let hold = {
                let mut control = self.control.lock().expect("test store lock");
                control.update_hold.take_if(|(path, skip, _)| {
                    if path != location {
                        return false;
                    }
                    if *skip == 0 {
                        return true;
                    }
                    *skip -= 1;
                    false
                })
            };
            if let Some((_, _, hold)) = hold {
                hold.entered.notify_one();
                hold.release.notified().await;
            }
        }
        let fault = {
            let mut control = self.control.lock().expect("test store lock");
            control.stats.put_calls += 1;
            control.stats.slot_put_calls += usize::from(location.as_ref().contains("/wal/slots/"));
            control.stats.put_attempt_bytes += payload.content_length() as u64;
            if location.as_ref().contains("/slot-retirements/") {
                control.stats.retirement_page_put_attempts += 1;
                control.stats.retirement_page_put_bytes += payload.content_length() as u64;
            }
            match &options.mode {
                PutMode::Create => control.stats.creates += 1,
                PutMode::Update(version) => {
                    control.stats.updates += 1;
                    if version.e_tag.is_none() {
                        control.stats.updates_without_etag += 1;
                    }
                }
                PutMode::Overwrite => control.stats.overwrites += 1,
            }
            if let Some((path, remaining)) = &mut control.put_rejections
                && location.as_ref().contains(path.as_str())
                && matches!(options.mode, PutMode::Update(_))
            {
                *remaining -= 1;
                if *remaining == 0 {
                    control.put_rejections = None;
                }
                control.stats.conditional_rejections += 1;
                return Err(object_store::Error::Precondition {
                    path: location.to_string(),
                    source: "controlled conditional write contention".into(),
                });
            }
            if let Some((path, until)) = &control.put_rejections_until
                && location.as_ref().contains(path.as_str())
                && matches!(options.mode, PutMode::Update(_))
            {
                if tokio::time::Instant::now() < *until {
                    control.stats.conditional_rejections += 1;
                    return Err(object_store::Error::Precondition {
                        path: location.to_string(),
                        source: "controlled conditional write contention".into(),
                    });
                }
                control.put_rejections_until = None;
            }
            if control.put_fault.as_ref().is_some_and(|fault| {
                fault
                    .path_contains
                    .as_ref()
                    .is_some_and(|path| !location.as_ref().contains(path))
            }) {
                None
            } else if control.put_fault.is_some() && control.successful_puts_before_fault > 0 {
                control.successful_puts_before_fault -= 1;
                None
            } else {
                control.put_fault.take()
            }
        };
        if fault.is_some() {
            self.control
                .lock()
                .expect("test store lock")
                .consumed_faults += 1;
        }
        let Some(fault) = fault else {
            let is_create = matches!(options.mode, PutMode::Create);
            let conditional = !matches!(options.mode, PutMode::Overwrite);
            let mut result = self.inner.put_opts(location, payload, options).await;
            if conditional && result.is_ok() {
                let hold = self
                    .control
                    .lock()
                    .expect("test store lock")
                    .conditional_response_hold
                    .take_if(|(path, create, _)| path.matches(location) && *create == is_create);
                if let Some((_, _, hold)) = hold {
                    hold.entered.notify_one();
                    hold.release.notified().await;
                }
            }
            let mut control = self.control.lock().expect("test store lock");
            if let Ok(response) = &mut result
                && let Some(etag) = control.next_reply_etag.take()
            {
                response.e_tag = etag;
            }
            match &result {
                Ok(_) => control.stats.accepted += 1,
                Err(
                    object_store::Error::Precondition { .. }
                    | object_store::Error::AlreadyExists { .. },
                ) => control.stats.conditional_rejections += 1,
                Err(_) => {}
            }
            return result;
        };

        let result = if fault.apply {
            self.inner.put_opts(location, payload, options).await
        } else {
            Err(fault.failure.error("before conditional put"))
        };
        let mut control = self.control.lock().expect("test store lock");
        match &result {
            Ok(_) => control.stats.accepted += 1,
            Err(
                object_store::Error::Precondition { .. }
                | object_store::Error::AlreadyExists { .. },
            ) => control.stats.conditional_rejections += 1,
            Err(_) => {}
        }
        if fault.apply && result.is_ok() {
            control.stats.applied_faults += 1;
            control.pending_read_failures = control.reconciliation_read_failures;
            drop(control);
            Err(fault.failure.error("after successful conditional put"))
        } else {
            result
        }
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let head = options.head;
        let metered = !self.observe_wal
            && BACKING_READS
                .try_with(|state| {
                    let mut c = state.get();
                    if head {
                        c.heads += 1;
                    } else {
                        c.gets += 1;
                        if location.as_ref().contains("/wal/slots/") {
                            c.slot_gets += 1;
                        }
                    }
                    state.set(c);
                })
                .is_ok();
        if !self.io_delay.is_zero() {
            tokio::time::sleep(self.io_delay).await;
        }
        let root = location.as_ref().contains("/slot-roots/");
        if root && !self.root_read_delay.is_zero() {
            tokio::time::sleep(self.root_read_delay).await;
        }
        let fail = {
            let mut control = self.control.lock().expect("test store lock");
            control.stats.get_calls += 1;
            if !head {
                let loc_str = location.as_ref();
                for (needle, count) in &mut control.tracked_get_substrings {
                    if loc_str.contains(needle.as_str()) {
                        *count += 1;
                    }
                }
            }
            if !head && location.as_ref().contains("/slot-retirements/") {
                control.stats.retirement_page_get_calls += 1;
            }
            control.stats.root_get_calls += usize::from(root);
            if location.as_ref().contains("/wal/slots/") {
                control.stats.slot_get_calls += 1;
            }
            if control
                .get_fault_path
                .as_ref()
                .is_some_and(|path| location.as_ref().contains(path))
            {
                control.get_fault_path = None;
                true
            } else {
                let failed = control.pending_read_failures > 0;
                control.pending_read_failures = control.pending_read_failures.saturating_sub(1);
                failed
            }
        };
        if fail {
            return Err(ProviderFailure::Transport.error("reconciliation read"));
        }
        let (hold, group) = {
            let mut control = self.control.lock().expect("test store lock");
            let group = control
                .held_reads
                .as_ref()
                .filter(|held| !head && !held.resume.is_closed() && held.keys.contains(location))
                .cloned();
            let hold = if control
                .read_hold
                .as_ref()
                .is_some_and(|hold| hold.path == *location)
            {
                let hold = control.read_hold.as_mut().expect("checked read hold");
                if hold.skip == 0 {
                    control.read_hold.take()
                } else {
                    hold.skip -= 1;
                    None
                }
            } else {
                None
            };
            (hold, group)
        };
        if let Some(group) = group {
            group.arrivals.add_permits(1);
            let _ = group.resume.acquire().await;
        }

        if let Some(hold) = hold {
            hold.entered.notify_one();
            hold.release.notified().await;
        }
        let wal = if self.observe_wal && !options.head && options.range.is_none() {
            location
                .as_ref()
                .split_once("/wal/slots/")
                .and_then(|(_, slot)| slot.parse::<u64>().ok())
                .map(|slot| (slot, overlap_clock_us()))
        } else {
            None
        };
        let result = self.inner.get_opts(location, options).await;
        if metered
            && !head
            && let Ok(response) = &result
        {
            BACKING_READS.with(|state| {
                let mut c = state.get();
                let bytes = response.range.end - response.range.start;
                c.returned_gets += 1;
                c.bytes += bytes;
                if location.as_ref().contains("/wal/slots/") {
                    c.slot_bytes += bytes;
                }
                state.set(c);
            });
        }
        if let (Some((slot, start)), Ok(response)) = (wal, &result) {
            let end = overlap_clock_us();
            let _ = WAL_RESPONSES.try_with(|rows| {
                rows.borrow_mut()
                    .push((slot, start, end, response.meta.size))
            });
        }
        let barrier = {
            let mut control = self.control.lock().expect("test store lock");
            if !head && let Ok(response) = &result {
                let bytes = response.range.end - response.range.start;
                control.stats.get_response_bytes += bytes;
                if location.as_ref().contains("/slot-retirements/") {
                    control.stats.retirement_page_response_bytes += bytes;
                }
            }
            control.read_gate.as_mut().and_then(|gate| {
                if gate.remaining == 0
                    || !gate
                        .path
                        .as_ref()
                        .map_or_else(|| result.is_ok(), |path| path == location)
                    || gate
                        .path_contains
                        .as_ref()
                        .is_some_and(|path| !location.as_ref().contains(path))
                {
                    None
                } else {
                    gate.remaining -= 1;
                    Some(gate.barrier.clone())
                }
            })
        };
        if let Some(barrier) = barrier {
            barrier.wait().await;
        }
        result
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        let (hold, fault) = {
            let mut control = self.control.lock().expect("test store lock");
            control.stats.delete_calls += 1;
            let hold = if control
                .delete_hold
                .as_ref()
                .is_some_and(|hold| hold.skip == 0)
            {
                control.delete_hold.take()
            } else {
                if let Some(hold) = control.delete_hold.as_mut() {
                    hold.skip -= 1;
                }
                None
            };
            (hold, control.delete_fault.take())
        };
        if let Some(fault) = fault {
            let error = match fault {
                DeleteFault::NotFound => object_store::Error::NotFound {
                    path: "controlled-missing-probe".into(),
                    source: Box::new(std::io::Error::other("missing probe object")),
                },
                DeleteFault::Generic => object_store::Error::Generic {
                    store: "object coordinator test",
                    source: Box::new(std::io::Error::other("controlled-probe-deletion-failure")),
                },
            };
            return futures::stream::once(async move { Err(error) }).boxed();
        }
        let targets = self.delete_targets.clone();
        let locations = locations
            .inspect(move |location| {
                if let Ok(path) = location {
                    targets
                        .lock()
                        .expect("test store lock")
                        .push(path.as_ref().into());
                }
            })
            .boxed();
        let deleted = self.inner.delete_stream(locations);
        let Some(hold) = hold else {
            return deleted;
        };
        futures::stream::once(async move {
            hold.entered.notify_one();
            hold.release.notified().await;
            deleted
        })
        .flatten()
        .boxed()
    }

    async fn put_multipart_opts(
        &self,
        _location: &Path,
        _options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(unused("put_multipart_opts"))
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        let hold = {
            let mut control = self.control.lock().expect("test store lock");
            if control.list_hold.as_ref().is_some_and(|hold| {
                prefix.is_some_and(|prefix| prefix.as_ref().contains(&hold.path))
            }) {
                control.list_hold.take()
            } else {
                None
            }
        };
        let listed = self.inner.list(prefix);
        let Some(hold) = hold else {
            return listed;
        };
        listed
            .enumerate()
            .then(move |(position, row)| {
                if position == hold.after {
                    hold.entered.notify_one();
                }
                let pause = position == hold.after;
                let release = hold.release.clone();
                async move {
                    if pause {
                        release.notified().await;
                    }
                    row
                }
            })
            .boxed()
    }

    async fn list_with_delimiter(
        &self,
        _prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
        Err(unused("list_with_delimiter"))
    }

    async fn copy_opts(
        &self,
        _from: &Path,
        _to: &Path,
        _options: CopyOptions,
    ) -> object_store::Result<()> {
        Err(unused("copy_opts"))
    }
}

pub struct Fixture {
    pub store: Arc<TestStore>,
    pub namespace: String,
    pub id: IndexId,
}

impl Fixture {
    pub async fn new(scenario: &str) -> Self {
        let fixture = Self {
            store: Arc::new(TestStore::new()),
            namespace: format!(
                "object_coordinator_{scenario}_{}",
                uuid::Uuid::new_v4().simple()
            ),
            id: IndexId {
                tenant: "tenant".into(),
                index: "index".into(),
            },
        };
        fixture
            .slots()
            .verify_provider(&fixture.id.tenant)
            .await
            .expect("in-memory provider must enforce conditional writes");
        fixture
    }

    pub fn slots(&self) -> Arc<ObjectMetadata> {
        self.publication_slots(false, false, false)
    }

    pub fn publication_slots(
        &self,
        create_first: bool,
        planned_version: bool,
        fresh_projections: bool,
    ) -> Arc<ObjectMetadata> {
        Arc::new(
            ObjectMetadata::new(self.store.clone(), &self.namespace, None)
                .expect("valid slot object metadata fixture")
                .with_create_first_publication(create_first)
                .with_fresh_projections(fresh_projections)
                .with_planned_request_version(planned_version)
                .with_committing_request_version(planned_version),
        )
    }

    pub fn catalog(&self, metadata: Arc<ObjectMetadata>) -> ObjectCatalog {
        ObjectCatalog::new(self.store.clone(), &self.namespace, None, metadata)
            .expect("valid object catalog fixture")
    }
}

pub fn schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
