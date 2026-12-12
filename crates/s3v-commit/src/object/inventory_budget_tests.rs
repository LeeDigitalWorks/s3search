use super::{inventory::InventoryBudget, slots::SlotRuntime};
use bytes::Bytes;
use futures::StreamExt as _;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
    path::Path,
};
use s3v_format::layout;
use s3v_objstore::{
    BlobStore, ImmutableIoBudget, ImmutableIoWaitOutcome, ObjectStoreBlob, StorageObserver,
};
use s3v_proto::ObjectRef;
use sha2::{Digest, Sha256};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

#[derive(Default)]
struct NativeWaitObservations {
    acquired: AtomicUsize,
    cancelled: AtomicUsize,
    deadline: AtomicUsize,
    closed: AtomicUsize,
}

impl NativeWaitObservations {
    fn counts(&self) -> [usize; 4] {
        [
            self.acquired.load(Ordering::SeqCst),
            self.cancelled.load(Ordering::SeqCst),
            self.deadline.load(Ordering::SeqCst),
            self.closed.load(Ordering::SeqCst),
        ]
    }
}

impl StorageObserver for NativeWaitObservations {
    fn observe_checkpoint_upload(&self, _bytes: u64) {}

    fn observe_checkpoint_storage_read(&self, _source: &'static str, _bytes: u64) {}

    fn observe_immutable_io_active_wait(
        &self,
        outcome: ImmutableIoWaitOutcome,
        _elapsed: Duration,
    ) {
        let count = match outcome {
            ImmutableIoWaitOutcome::Acquired => &self.acquired,
            ImmutableIoWaitOutcome::Cancelled => &self.cancelled,
            ImmutableIoWaitOutcome::Deadline => &self.deadline,
            ImmutableIoWaitOutcome::Closed => &self.closed,
        };
        count.fetch_add(1, Ordering::SeqCst);
    }
}

struct BlockedReads {
    inner: InMemory,
    location: Path,
    entered: Arc<tokio::sync::Semaphore>,
    release: Arc<tokio::sync::Semaphore>,
}

impl BlockedReads {
    fn new(location: Path) -> Self {
        Self {
            inner: InMemory::new(),
            location,
            entered: Arc::new(tokio::sync::Semaphore::new(0)),
            release: Arc::new(tokio::sync::Semaphore::new(0)),
        }
    }
}

impl std::fmt::Debug for BlockedReads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("synthetic inventory blocked reads")
    }
}

impl std::fmt::Display for BlockedReads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("synthetic inventory blocked reads")
    }
}

#[async_trait::async_trait]
impl ObjectStore for BlockedReads {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, opts: GetOptions) -> object_store::Result<GetResult> {
        if location == &self.location {
            self.entered.add_permits(1);
            let _ = self.release.acquire().await.unwrap().forget();
        }
        self.inner.get_opts(location, opts).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

struct RawInventoryBackend {
    inner: InMemory,
    gate_prefix: Path,
    gate_at: Option<usize>,
    fail_list: bool,
    entered: Arc<tokio::sync::Semaphore>,
    release: Arc<tokio::sync::Semaphore>,
    list_calls: AtomicUsize,
    head_calls: AtomicUsize,
    matching_calls: AtomicUsize,
}

impl RawInventoryBackend {
    fn new(gate_at: Option<usize>) -> Self {
        Self {
            inner: InMemory::new(),
            gate_prefix: Path::from("slot-control"),
            gate_at,
            fail_list: false,
            entered: Arc::new(tokio::sync::Semaphore::new(0)),
            release: Arc::new(tokio::sync::Semaphore::new(0)),
            list_calls: AtomicUsize::new(0),
            head_calls: AtomicUsize::new(0),
            matching_calls: AtomicUsize::new(0),
        }
    }

    fn failing() -> Self {
        Self {
            fail_list: true,
            ..Self::new(None)
        }
    }

    async fn seed_readiness(&self) {
        self.inner
            .put(
                &Path::from("health/inventory"),
                Bytes::from_static(b"ready").into(),
            )
            .await
            .unwrap();
    }

    async fn seed_page(&self) -> Path {
        let prefix = Path::from("s3search-coordination/v1/raw_read_owner/tenant/slot-control/");
        for ordinal in 0..=64 {
            self.inner
                .put(
                    &prefix.clone().join(format!("{ordinal:03}")),
                    Bytes::from_static(b"row").into(),
                )
                .await
                .unwrap();
        }
        prefix
    }
}

impl std::fmt::Debug for RawInventoryBackend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("synthetic raw inventory backend")
    }
}

impl std::fmt::Display for RawInventoryBackend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("synthetic raw inventory backend")
    }
}

#[async_trait::async_trait]
impl ObjectStore for RawInventoryBackend {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, opts: GetOptions) -> object_store::Result<GetResult> {
        if opts.head {
            self.head_calls.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.get_opts(location, opts).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_calls.fetch_add(1, Ordering::SeqCst);
        let matching = prefix
            .is_some_and(|prefix| prefix.as_ref().contains(self.gate_prefix.as_ref()))
            && self.matching_calls.fetch_add(1, Ordering::SeqCst) == 0;
        if !matching {
            return self.inner.list(prefix);
        }
        if self.fail_list {
            return futures::stream::once(async {
                Err(object_store::Error::Generic {
                    store: "synthetic inventory provider",
                    source: Box::new(std::io::Error::other("must-redact-provider-error")),
                })
            })
            .boxed();
        }
        let entered = self.entered.clone();
        let release = self.release.clone();
        match self.gate_at {
            None => futures::stream::once(async move {
                entered.add_permits(1);
                release.acquire().await.unwrap().forget();
            })
            .filter_map(|_| async { Option::<object_store::Result<ObjectMeta>>::None })
            .chain(self.inner.list(prefix))
            .boxed(),
            Some(gate_at) => self
                .inner
                .list(prefix)
                .enumerate()
                .then(move |(position, row)| {
                    if position == gate_at {
                        entered.add_permits(1);
                    }
                    let release = release.clone();
                    async move {
                        if position == gate_at {
                            release.acquire().await.unwrap().forget();
                        }
                        row
                    }
                })
                .boxed(),
        }
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

fn raw_io(observations: &Arc<NativeWaitObservations>) -> ImmutableIoBudget {
    ImmutableIoBudget::with_concurrency(1)
        .unwrap()
        .with_raw_read_sharing(true)
        .with_io_wait_observer(observations)
}

fn raw_runtime(backend: Arc<RawInventoryBackend>, budget: &ImmutableIoBudget) -> SlotRuntime {
    SlotRuntime::new(backend, "raw_read_owner", None, false)
        .unwrap()
        .with_shared_io_budget(budget)
}

fn assert_available(budget: &ImmutableIoBudget, active: usize, pending: usize) {
    assert_eq!(budget.active_owner().available_permits(), active);
    assert_eq!(budget.pending_owner().available_permits(), pending);
}

#[tokio::test(start_paused = true)]
async fn raw_inventory_and_readiness_share_active_pending_and_wait_observation() {
    let backend = Arc::new(RawInventoryBackend::new(None));
    backend.seed_readiness().await;
    let observations = Arc::new(NativeWaitObservations::default());
    let budget = raw_io(&observations);
    let runtime = Arc::new(raw_runtime(backend.clone(), &budget));
    let inventory = Arc::new(
        runtime
            .inventory_reader(Arc::new(InventoryBudget::new_for_test()))
            .unwrap(),
    );
    assert!(inventory.shares_io_budget_with(&budget));
    assert!(inventory.blobs.io_budget().includes_raw_reads());
    assert_eq!(observations.counts(), [0, 0, 0, 0]);
    assert_eq!(Arc::strong_count(&observations), 1);

    let mut usage = s3v_proto::SlotInventoryUsage::default();
    let mut first = Box::pin(inventory.inventory_resource_page(
        "tenant",
        None,
        inventory.inventory_deadline().unwrap(),
        &mut usage,
    ));
    assert!(futures::poll!(&mut first).is_pending());
    assert!(backend.entered.available_permits() > 0);
    assert_eq!(backend.list_calls.load(Ordering::SeqCst), 2);
    assert_available(&budget, 0, 1);

    // Readiness queues behind the live list stream and has not reached HEAD.
    let key = Path::from("health/inventory");
    let mut probe = Box::pin(inventory.blobs.probe(&key));
    assert!(futures::poll!(&mut probe).is_pending());
    assert_available(&budget, 0, 0);
    assert_eq!(backend.head_calls.load(Ordering::SeqCst), 0);
    assert_eq!(observations.counts(), [2, 0, 0, 0]);

    // A third raw read exhausts pending admission before one more list request.
    let mut other_usage = s3v_proto::SlotInventoryUsage::default();
    let rejected = tokio::time::timeout(
        Duration::from_secs(2),
        inventory.inventory_resource_page(
            "tenant",
            None,
            inventory.inventory_deadline().unwrap(),
            &mut other_usage,
        ),
    )
    .await;
    assert!(matches!(
        rejected,
        Ok(Err(crate::CommitError::Capacity(message))) if message == "storage pending operation limit"
    ));
    assert_eq!(backend.list_calls.load(Ordering::SeqCst), 2);
    assert_eq!(backend.head_calls.load(Ordering::SeqCst), 0);

    drop(probe);
    assert_available(&budget, 0, 1);
    assert_eq!(observations.counts(), [2, 1, 0, 0]);

    let mut timed = Box::pin(inventory.blobs.probe(&key));
    assert!(futures::poll!(&mut timed).is_pending());
    tokio::time::advance(Duration::from_secs(1)).await;
    let error = timed.await.unwrap_err();
    assert!(
        matches!(error, s3v_objstore::Error::Dependency(message) if message == "object readiness check failed")
    );
    assert_eq!(backend.head_calls.load(Ordering::SeqCst), 0);
    assert_eq!(observations.counts(), [2, 1, 1, 0]);

    // Completing the empty inventory list releases the actual stream's guard.
    backend.release.add_permits(1);
    let page = tokio::time::timeout(Duration::from_secs(2), first)
        .await
        .expect("released inventory must complete")
        .unwrap();
    assert!(page.items.is_empty());
    assert!(page.next_after.is_none());
    assert_available(&budget, 1, 2);

    // The first successful HEAD proves actual backend entry and full recovery.
    inventory.blobs.probe(&key).await.unwrap();
    assert_eq!(backend.head_calls.load(Ordering::SeqCst), 1);
    assert_available(&budget, 1, 2);
    assert_eq!(observations.counts(), [3, 1, 1, 0]);
    assert_eq!(Arc::strong_count(&observations), 1);
}

#[tokio::test(start_paused = true)]
async fn raw_inventory_timeout_preserves_deadline_and_releases_ownership() {
    let backend = Arc::new(RawInventoryBackend::new(None));
    let observations = Arc::new(NativeWaitObservations::default());
    let budget = raw_io(&observations);
    let runtime = raw_runtime(backend.clone(), &budget);
    let deadline = runtime.inventory_deadline().unwrap();
    let mut usage = s3v_proto::SlotInventoryUsage::default();
    // Give the operation that owns the stream a later caller deadline. The
    // separately queued read expires at the intended shared deadline below.
    let mut first =
        Box::pin(runtime.inventory_resource_page("tenant", None, deadline + 60_000, &mut usage));
    assert!(futures::poll!(&mut first).is_pending());
    assert!(backend.entered.available_permits() > 0);
    assert_available(&budget, 0, 1);

    let mut waiting_usage = s3v_proto::SlotInventoryUsage::default();
    let mut waiting =
        Box::pin(runtime.inventory_resource_page("tenant", None, deadline, &mut waiting_usage));
    assert!(futures::poll!(&mut waiting).is_pending());
    assert_available(&budget, 0, 0);
    // Queued acquisition has not entered raw listing on the conditional client.
    assert_eq!(backend.list_calls.load(Ordering::SeqCst), 2);
    tokio::time::advance(Duration::from_secs(30)).await;
    let result = waiting.await;
    assert!(matches!(
        result,
        Err(crate::CommitError::GenerationConflict)
    ));
    assert_available(&budget, 0, 1);
    // The inventory owns its deadline. Cancelling its child acquisition reports
    // cancellation, not a second semaphore deadline or provider confirmation.
    assert_eq!(observations.counts(), [2, 1, 0, 0]);

    backend.release.add_permits(1);
    let page = tokio::time::timeout(Duration::from_secs(2), first)
        .await
        .expect("the original stream must finish after release")
        .unwrap();
    assert!(page.items.is_empty());
    assert!(page.next_after.is_none());
    assert_available(&budget, 1, 2);

    let mut usage = s3v_proto::SlotInventoryUsage::default();
    let recovered = runtime
        .inventory_resource_page(
            "tenant",
            None,
            runtime.inventory_deadline().unwrap(),
            &mut usage,
        )
        .await
        .unwrap();
    assert!(recovered.items.is_empty());
    assert!(recovered.next_after.is_none());
    assert_available(&budget, 1, 2);
    assert_eq!(observations.counts(), [4, 1, 0, 0]);
}

#[tokio::test(start_paused = true)]
async fn raw_list_cancel_and_page_break_release_the_stream_and_permits() {
    let backend = Arc::new(RawInventoryBackend::new(Some(64)));
    let prefix = backend.seed_page().await;
    let observations = Arc::new(NativeWaitObservations::default());
    let budget = raw_io(&observations);
    let runtime = raw_runtime(backend.clone(), &budget);
    let charged = Arc::new(AtomicUsize::new(0));
    let page_charge = charged.clone();
    let mut page = Box::pin(runtime.metadata_page_with(&prefix, &prefix, |_| {
        page_charge.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }));
    assert!(futures::poll!(&mut page).is_pending());
    assert_eq!(charged.load(Ordering::SeqCst), 64);
    assert_available(&budget, 0, 1);
    let during = observations.counts();
    drop(page);
    assert_available(&budget, 1, 2);
    // Cancellation after acquisition does not invent another wait event.
    assert_eq!(observations.counts(), during);

    let page_charge = charged.clone();
    let (next, rows) = runtime
        .metadata_page_with(&prefix, &prefix, |_| {
            page_charge.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .await
        .unwrap();
    assert_eq!(
        charged.load(Ordering::SeqCst),
        64 + 65,
        "both page attempts charge their visited rows, including look-ahead"
    );
    assert_eq!(rows.len(), 64);
    assert_eq!(next, Some(prefix.join("063")));
    assert_available(&budget, 1, 2);
    assert_eq!(backend.list_calls.load(Ordering::SeqCst), 2);
}

#[tokio::test(start_paused = true)]
async fn raw_list_provider_errors_remain_redacted_and_release_ownership() {
    let backend = Arc::new(RawInventoryBackend::failing());
    let observations = Arc::new(NativeWaitObservations::default());
    let budget = raw_io(&observations);
    let runtime = raw_runtime(backend.clone(), &budget);
    let mut usage = s3v_proto::SlotInventoryUsage::default();
    let error = match runtime
        .inventory_resource_page(
            "tenant",
            None,
            runtime.inventory_deadline().unwrap(),
            &mut usage,
        )
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("the injected provider failure must be returned"),
    };
    match error {
        crate::CommitError::Object(s3v_objstore::Error::ObjectStorage { category, source }) => {
            assert_eq!(category, "native inventory listing");
            assert!(!source.to_string().contains("must-redact-provider-error"));
        }
        other => panic!("unexpected raw-list provider error: {other:?}"),
    }
    assert_eq!(backend.list_calls.load(Ordering::SeqCst), 2);
    assert_available(&budget, 1, 2);
    assert_eq!(observations.counts(), [2, 0, 0, 0]);
}

#[tokio::test(start_paused = true)]
async fn unselected_raw_reads_bypass_a_fully_occupied_immutable_owner() {
    let backend = Arc::new(RawInventoryBackend::new(None));
    backend.seed_readiness().await;
    let observations = Arc::new(NativeWaitObservations::default());
    let budget = raw_io(&observations).with_raw_read_sharing(false);
    let _active = budget.active_owner().try_acquire_owned().unwrap();
    let _pending = budget.pending_owner().try_acquire_many_owned(2).unwrap();
    let runtime = raw_runtime(backend.clone(), &budget);
    let prefix = Path::from("synthetic-slot-control/");
    let mut page = Box::pin(runtime.metadata_page_with(&prefix, &prefix, |_| Ok(())));
    assert!(futures::poll!(&mut page).is_pending());
    assert_eq!(backend.entered.available_permits(), 1);
    assert_eq!(backend.list_calls.load(Ordering::SeqCst), 1);
    runtime
        .blobs
        .probe(&Path::from("health/inventory"))
        .await
        .unwrap();
    assert_eq!(backend.head_calls.load(Ordering::SeqCst), 1);
    assert_eq!(observations.counts(), [0, 0, 0, 0]);

    backend.release.add_permits(1);
    let (next, rows) = tokio::time::timeout(Duration::from_secs(2), page)
        .await
        .expect("legacy raw listing must complete independently of the busy owner")
        .unwrap();
    assert!(next.is_none());
    assert!(rows.is_empty());
    assert_eq!(observations.counts(), [0, 0, 0, 0]);
}

#[tokio::test(start_paused = true)]
async fn raw_list_and_head_closed_owner_fail_before_provider_entry() {
    let backend = Arc::new(RawInventoryBackend::new(None));
    backend.seed_readiness().await;
    let observations = Arc::new(NativeWaitObservations::default());
    let budget = raw_io(&observations);
    let runtime = raw_runtime(backend.clone(), &budget);
    budget.active_owner().close();
    let prefix = Path::from("synthetic-slot-control/");
    let error = match runtime
        .metadata_page_with(&prefix, &prefix, |_| Ok(()))
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("closed active ownership must reject the raw list"),
    };
    assert!(matches!(
        error,
        crate::CommitError::Object(s3v_objstore::Error::Dependency(message))
            if message == "storage is closed"
    ));
    let error = runtime
        .blobs
        .probe(&Path::from("health/inventory"))
        .await
        .unwrap_err();
    assert!(
        matches!(
            &error,
            s3v_objstore::Error::Dependency(message) if message == "storage is closed"
        ),
        "unexpected closed HEAD result: {error:?}"
    );
    assert_eq!(backend.list_calls.load(Ordering::SeqCst), 0);
    assert_eq!(backend.head_calls.load(Ordering::SeqCst), 0);
    assert_eq!(observations.counts(), [0, 0, 0, 2]);
    assert_eq!(budget.pending_owner().available_permits(), 2);
}

async fn assert_active_wait_forwarded(
    name: &str,
    blobs: &ObjectStoreBlob,
    backend: &BlockedReads,
    immutable_io: &ImmutableIoBudget,
    observations: &NativeWaitObservations,
    reference: &ObjectRef,
    payload: &Bytes,
) {
    assert_eq!(immutable_io.active_owner().available_permits(), 1, "{name}");
    let before = observations.counts();
    let already_entered = backend.entered.available_permits();
    let mut reader = Box::pin(blobs.get(reference));
    assert!(
        futures::poll!(&mut reader).is_pending(),
        "{name}: read must remain in the controlled provider gate"
    );
    tokio::time::timeout(
        Duration::from_secs(2),
        backend
            .entered
            .acquire_many((already_entered + 1).try_into().unwrap()),
    )
    .await
    .unwrap_or_else(|_| panic!("{name}: read must enter the real backend"))
    .unwrap()
    .forget();
    assert_eq!(
        immutable_io.active_owner().available_permits(),
        0,
        "{name}: active ownership must reach the backend gate"
    );
    assert_eq!(
        immutable_io.pending_owner().available_permits(),
        1,
        "{name}"
    );
    let during = observations.counts();
    assert_eq!(during[0], before[0] + 1, "{name}: acquired count");
    assert_eq!(during[1], before[1], "{name}: no cancelled wait");
    assert_eq!(during[2], before[2], "{name}: no acquisition deadline");
    assert_eq!(during[3], before[3], "{name}: no closed owner");

    backend.release.add_permits(1);
    let actual = tokio::time::timeout(Duration::from_secs(2), reader)
        .await
        .unwrap_or_else(|_| panic!("{name}: released read must finish"))
        .unwrap();
    assert_eq!(actual, payload.clone(), "{name}: authenticated payload");
    assert_eq!(immutable_io.active_owner().available_permits(), 1, "{name}");
    assert_eq!(
        immutable_io.pending_owner().available_permits(),
        2,
        "{name}"
    );
    assert_eq!(observations.counts(), during, "{name}: no duplicate event");
}

#[tokio::test(start_paused = true)]
async fn native_root_claims_and_inventory_share_wait_observation() {
    let key = "v1/tenants/synthetic/indexes/claims/wal/inventory-wait-observer";
    let payload = Bytes::from_static(b"native root and claims active wait");
    let encoded = layout::encode_envelope(payload.as_ref()).unwrap();
    let reference = ObjectRef {
        key: key.into(),
        bytes: encoded.len() as u64,
        sha256: s3v_format::encode_hex_lower(&Sha256::digest(encoded.as_ref())),
    };
    let backend = Arc::new(BlockedReads::new(Path::from(key)));
    backend.put(&Path::from(key), encoded.into()).await.unwrap();
    let observations = Arc::new(NativeWaitObservations::default());
    let immutable_io = ImmutableIoBudget::with_concurrency(1)
        .unwrap()
        .with_io_wait_observer(&observations);
    let runtime = Arc::new(
        SlotRuntime::new(backend.clone(), "inventory_io_wait_observer", None, false)
            .unwrap()
            .with_shared_io_budget(&immutable_io),
    );
    assert!(runtime.shares_io_budget_with(&immutable_io));
    let inventory = Arc::new(
        runtime
            .inventory_reader(Arc::new(InventoryBudget::new_for_test()))
            .unwrap(),
    );
    assert!(inventory.shares_io_budget_with(&immutable_io));
    assert_eq!(Arc::strong_count(&observations), 1);

    for (name, blobs) in [
        ("slot Root", &runtime.blobs),
        ("slot claims", &runtime.claims.blobs),
        ("inventory Root", &inventory.blobs),
        ("inventory claims", &inventory.claims.blobs),
    ] {
        assert_active_wait_forwarded(
            name,
            blobs,
            &backend,
            &immutable_io,
            &observations,
            &reference,
            &payload,
        )
        .await;
    }
    assert_eq!(observations.counts(), [4, 0, 0, 0]);
    assert_eq!(Arc::strong_count(&observations), 1);
}

#[tokio::test]
async fn inventory_reader_shares_parent_claims_io_budget() {
    let key = "v1/tenants/synthetic/indexes/claims/wal/inventory-budget";
    let path = Path::from(key);
    let payload = Bytes::from_static(b"claims inventory budget");
    let encoded = layout::encode_envelope(payload.as_ref()).unwrap();
    let reference = ObjectRef {
        key: key.into(),
        bytes: encoded.len() as u64,
        sha256: s3v_format::encode_hex_lower(&Sha256::digest(encoded.as_ref())),
    };
    let backend = Arc::new(BlockedReads::new(path.clone()));
    backend.put(&path, encoded.into()).await.unwrap();
    let immutable_io = ImmutableIoBudget::default();
    let runtime = Arc::new(
        SlotRuntime::new(backend.clone(), "inventory_io_budget", None, false)
            .unwrap()
            .with_shared_io_budget(&immutable_io),
    );
    assert!(runtime.shares_io_budget_with(&immutable_io));
    let parents: Vec<_> = (0..8)
        .map(|_| {
            tokio::spawn({
                let runtime = runtime.clone();
                let reference = reference.clone();
                async move { runtime.claims.blobs.get(&reference).await }
            })
        })
        .collect();
    tokio::time::timeout(Duration::from_secs(2), backend.entered.acquire_many(8))
        .await
        .expect("all parent claims I/O slots must be occupied")
        .unwrap()
        .forget();
    let inventory = Arc::new(
        runtime
            .inventory_reader(Arc::new(InventoryBudget::new_for_test()))
            .unwrap(),
    );
    assert!(inventory.shares_io_budget_with(&immutable_io));
    assert_eq!(immutable_io.active_owner().available_permits(), 0);
    assert_eq!(immutable_io.pending_owner().available_permits(), 8);

    let mut child = Box::pin(inventory.claims.blobs.get(&reference));
    assert!(futures::poll!(&mut child).is_pending());
    assert_eq!(
        backend.entered.available_permits(),
        0,
        "inventory claims must not use a fresh backend pool"
    );
    assert_eq!(immutable_io.pending_owner().available_permits(), 7);
    drop(child);
    assert_eq!(immutable_io.pending_owner().available_permits(), 8);

    // The eight parent claims reads hold active permission and retain pending
    // admission. Mix slot Root and inventory Root readers into the remaining
    // queue before making the final queued read through inventory claims.
    let mut queued = Vec::new();
    for ordinal in 0..7 {
        let blobs = if ordinal % 2 == 0 {
            &runtime.blobs
        } else {
            &inventory.blobs
        };
        let mut read = Box::pin(blobs.get(&reference));
        assert!(futures::poll!(&mut read).is_pending());
        queued.push(read);
    }
    let task_inventory = inventory.clone();
    let inventory_reference = reference.clone();
    let inventory_waiter =
        tokio::spawn(async move { task_inventory.claims.blobs.get(&inventory_reference).await });
    tokio::time::timeout(
        Duration::from_secs(2),
        futures::future::poll_fn(|context| {
            if immutable_io.pending_owner().available_permits() == 0 {
                std::task::Poll::Ready(())
            } else {
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        }),
    )
    .await
    .expect("inventory queued read must gain shared pending admission");

    let error = runtime.blobs.get(&reference).await.unwrap_err();
    assert!(
        matches!(
            error,
            s3v_objstore::Error::Capacity(message)
                if message == "storage pending operation limit"
        ),
        "another adapter must retain the original pending-capacity error"
    );
    assert_eq!(
        backend.entered.available_permits(),
        0,
        "queued and over-capacity reads must not reach the provider"
    );

    // Cancelling one existing waiter makes exactly one queued admission
    // available to a different adapter. No provider release is involved.
    drop(queued.pop().unwrap());
    assert_eq!(immutable_io.pending_owner().available_permits(), 1);
    let root_runtime = runtime.clone();
    let root_reference = reference.clone();
    let root_waiter = tokio::spawn(async move { root_runtime.blobs.get(&root_reference).await });
    tokio::time::timeout(
        Duration::from_secs(2),
        futures::future::poll_fn(|context| {
            if immutable_io.pending_owner().available_permits() == 0 {
                std::task::Poll::Ready(())
            } else {
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        }),
    )
    .await
    .expect("cancelled queued admission must be reusable by slot Root");
    queued.clear();
    assert_eq!(immutable_io.pending_owner().available_permits(), 6);

    // Two parent releases free enough active capacity for both queued
    // replacement readers. They reach the real claims/Root provider
    // implementations without an inventory-specific active or pending pool,
    // then retain active permits until the provider releases their reads.
    backend.release.add_permits(2);
    tokio::time::timeout(Duration::from_secs(2), backend.entered.acquire_many(2))
        .await
        .expect("queued cross-adapter reads must enter shared active I/O")
        .unwrap()
        .forget();
    // Release all eight remaining provider calls after confirming both queued
    // replacements entered. This does not rely on provider waiter ordering.
    backend.release.add_permits(8);
    let (inventory_result, root_result) = tokio::time::timeout(
        Duration::from_secs(2),
        futures::future::join(inventory_waiter, root_waiter),
    )
    .await
    .expect("released active I/O must complete both replacement readers");
    assert_eq!(inventory_result.unwrap().unwrap(), payload);
    assert_eq!(root_result.unwrap().unwrap(), payload);

    for parent in parents {
        assert_eq!(parent.await.unwrap().unwrap(), payload);
    }
    let mut child = Box::pin(inventory.claims.blobs.get(&reference));
    assert!(futures::poll!(&mut child).is_pending());
    backend.release.add_permits(1);
    assert_eq!(child.await.unwrap(), payload);
    assert_eq!(immutable_io.active_owner().available_permits(), 8);
    assert_eq!(immutable_io.pending_owner().available_permits(), 16);
}
