use crate::{
    ClosedRetirementInspector, ClosedRetirementObservation, ObjectMetadata, PublishManifestRequest,
    RetirementRequest,
};
use async_trait::async_trait;
use bytes::Bytes;
use futures::stream;
use object_store::ObjectStoreExt;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use s3v_proto::model::*;
use sha2::{Digest, Sha256};
use std::{
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};
use tokio::sync::Barrier;

struct ProbeStore {
    inner: Arc<InMemory>,
    puts: AtomicUsize,
    accepted: AtomicUsize,
    control_conflicts: AtomicUsize,
    readers: Mutex<Option<(usize, Arc<Barrier>)>>,
}

impl ProbeStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(InMemory::new()),
            puts: AtomicUsize::new(0),
            accepted: AtomicUsize::new(0),
            control_conflicts: AtomicUsize::new(0),
            readers: Mutex::new(None),
        }
    }
    fn puts(&self) -> usize {
        self.puts.load(Ordering::SeqCst)
    }
    fn accepted(&self) -> usize {
        self.accepted.load(Ordering::SeqCst)
    }
    fn synchronize_control_reads(&self, readers: usize) {
        *self.readers.lock().unwrap() = Some((readers, Arc::new(Barrier::new(readers))));
    }
    async fn bytes(&self, key: &str) -> Bytes {
        self.inner
            .get(&Path::from(key))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
    }
}

impl fmt::Debug for ProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProbeStore").finish_non_exhaustive()
    }
}
impl fmt::Display for ProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("closed inspection probe")
    }
}

#[async_trait]
impl ObjectStore for ProbeStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        if location.as_ref().contains("/slot-control/")
            && matches!(options.mode, PutMode::Update(_))
            && self
                .control_conflicts
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
        {
            return Err(object_store::Error::Precondition {
                path: location.to_string(),
                source: std::io::Error::other("injected control contention").into(),
            });
        }
        let result = self.inner.put_opts(location, payload, options).await;
        if result.is_ok() {
            self.accepted.fetch_add(1, Ordering::SeqCst);
        }
        result
    }
    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let result = self.inner.get_opts(location, options).await;
        if result.is_err() || !location.as_ref().contains("/slot-control/") {
            return result;
        }
        let barrier = {
            let mut gate = self.readers.lock().unwrap();
            match std::mem::take(&mut *gate) {
                Some((1, barrier)) => Some(barrier),
                Some((remaining, barrier)) if remaining > 1 => {
                    *gate = Some((remaining - 1, barrier.clone()));
                    Some(barrier)
                }
                _ => None,
            }
        };
        if let Some(barrier) = barrier {
            barrier.wait().await;
        }
        result
    }
    fn delete_stream(
        &self,
        locations: stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }
    async fn put_multipart_opts(
        &self,
        _location: &Path,
        _options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(object_store::Error::NotImplemented {
            operation: "put_multipart_opts".into(),
            implementer: "probe".into(),
        })
    }
    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test]
async fn repairing_a_predecessor_at_the_contention_limit_leaves_budget_for_the_new_append() {
    let store = Arc::new(ProbeStore::new());
    let metadata = ObjectMetadata::new(store.clone(), "append_contention", None).unwrap();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();
    let batch = |request_id: &str| WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: request_id.into(),
        mutations: vec![Mutation::Delete {
            key: request_id.into(),
        }],
    };
    let predecessor = batch("predecessor");
    let fresh = batch("fresh");
    let digest = |batch: &WalBatch| {
        s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(batch).unwrap()))
    };
    let predecessor_digest = digest(&predecessor);
    let fresh_digest = digest(&fresh);

    store.control_conflicts.store(8, Ordering::SeqCst);
    assert!(matches!(
        metadata
            .commit_slot(&id, &writer, &predecessor, &predecessor_digest)
            .await,
        Err(crate::CommitError::UnknownOutcome)
    ));
    assert_eq!(metadata.snapshot(&id).await.unwrap().cursor, 0);
    assert_eq!(store.control_conflicts.load(Ordering::SeqCst), 0);

    store.control_conflicts.store(8, Ordering::SeqCst);
    assert!(matches!(
        metadata
            .commit_slot(&id, &writer, &fresh, &fresh_digest)
            .await,
        Err(crate::CommitError::Capacity(reason)) if reason == "slot request contention"
    ));
    assert_eq!(metadata.snapshot(&id).await.unwrap().cursor, 0);
    assert_eq!(store.control_conflicts.load(Ordering::SeqCst), 0);

    // The eighth predecessor publication now succeeds. The fresh append
    // still needs its own attempt even though the original budget is exhausted.
    store.control_conflicts.store(7, Ordering::SeqCst);
    assert_eq!(
        metadata
            .commit_slot(&id, &writer, &fresh, &fresh_digest)
            .await
            .unwrap(),
        CommitToken {
            first_sequence: 2,
            last_sequence: 2,
        }
    );
    assert_eq!(
        metadata
            .lookup_request(&id, &predecessor.request_id, &predecessor_digest)
            .await
            .unwrap(),
        Some(CommitToken {
            first_sequence: 1,
            last_sequence: 1,
        })
    );
    assert_eq!(metadata.snapshot(&id).await.unwrap().cursor, 2);
}

struct RecordingInspector {
    index: IndexId,
    generations: Vec<u64>,
    objects: Vec<ObjectRef>,
    calls: Arc<Mutex<Vec<u64>>>,
}

impl RecordingInspector {
    fn new(index: &IndexId, generations: Vec<u64>, objects: Vec<ObjectRef>) -> Self {
        Self {
            index: index.clone(),
            generations,
            objects,
            calls: Arc::new(Mutex::new(Vec::new())),
        }
    }
    fn calls(&self) -> Vec<u64> {
        self.calls.lock().unwrap().clone()
    }
}

#[async_trait]
impl ClosedRetirementInspector for RecordingInspector {
    async fn inspect_closed_candidate(
        &self,
        id: &IndexId,
        candidate: &LifecycleView,
        _ticket_id: &str,
    ) -> crate::Result<ClosedRetirementObservation> {
        assert_eq!(id, &self.index);
        self.calls.lock().unwrap().push(candidate.revision);
        Ok((
            self.index.clone(),
            candidate.revision,
            self.generations.clone(),
            self.objects.clone(),
        ))
    }
}

struct Fixture {
    store: Arc<ProbeStore>,
    metadata: ObjectMetadata,
    inspector: Arc<RecordingInspector>,
    id: IndexId,
    manifests: Vec<ManifestRef>,
    view: LifecycleView,
}

async fn fixture(store: Arc<ProbeStore>, shared: bool, inspector_attached: bool) -> Fixture {
    let mut metadata = ObjectMetadata::new(store.clone(), "verified_object_tests", None).unwrap();
    let id = IndexId {
        tenant: "verified".into(),
        index: "retirement".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();
    let first = ObjectRef {
        key: "v1/tenants/verified/indexes/retirement/checkpoints/00000000-0000-0000-0000-000000000001/manifest".into(),
        sha256: "a".repeat(64), bytes: 32,
    };
    let second = ObjectRef {
        key: "v1/tenants/verified/indexes/retirement/checkpoints/00000000-0000-0000-0000-000000000002/manifest".into(),
        sha256: "b".repeat(64), bytes: 32,
    };
    let mut manifests: Vec<ManifestRef> = Vec::new();
    for (generation, object) in [(1, first), (2, second)] {
        let object = if shared && generation == 2 {
            manifests[0].object.clone()
        } else {
            object
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation,
            indexed_through: 0,
            object,
        };
        metadata
            .publish_manifest(PublishManifestRequest {
                id: &id,
                writer: &writer,
                expected_generation: generation - 1,
                manifest: &manifest,
            })
            .await
            .unwrap();
        manifests.push(manifest);
    }
    let full_observation = vec![manifests[0].object.clone()];
    let inspector = Arc::new(RecordingInspector::new(
        &id,
        if shared { vec![1, 2] } else { vec![1] },
        full_observation,
    ));
    if inspector_attached {
        metadata = metadata.with_verified_closed_inspector(inspector.clone());
    }
    metadata.retire_resource(&id).await.unwrap();
    let view = metadata.retired_lifecycle_view(&id).await.unwrap();
    Fixture {
        store,
        metadata,
        inspector,
        id,
        manifests,
        view,
    }
}

impl Fixture {
    fn request<'a>(
        &'a self,
        generations: &'a [u64],
        objects: &'a [ObjectRef],
        ticket_id: &'a str,
    ) -> RetirementRequest<'a> {
        RetirementRequest {
            id: &self.id,
            ticket_id,
            expected_revision: self.view.revision,
            generations,
            objects,
        }
    }
    async fn assert_unchanged(&self) {
        let current = self
            .metadata
            .retired_lifecycle_view(&self.id)
            .await
            .unwrap();
        assert_eq!(current.revision, self.view.revision);
        assert_eq!(current.retained_manifests, self.view.retained_manifests);
        assert!(current.pending_tickets.is_empty());
    }
}

fn ticket(value: u8) -> String {
    uuid::Uuid::from_u128(value as u128).to_string()
}

#[tokio::test]
async fn no_attached_inspector_fails_closed_without_a_write() {
    let store = Arc::new(ProbeStore::new());
    let fixture = fixture(store, false, false).await;
    let generations = [1];
    let objects = [fixture.manifests[0].object.clone()];
    let before = fixture.store.puts();
    let error = fixture
        .metadata
        .retire_verified_closed(fixture.request(&generations, &objects, &ticket(9)))
        .await
        .unwrap_err();
    assert!(
        matches!(error, crate::CommitError::Dependency(message) if message.contains("checkpoint inspector"))
    );
    assert_eq!(fixture.store.puts(), before);
    fixture.assert_unchanged().await;
}

#[tokio::test]
async fn outside_and_shared_descriptors_cannot_override_fresh_observations() {
    let outside_store = Arc::new(ProbeStore::new());
    let outside = fixture(outside_store, false, true).await;
    let injected = ObjectRef {
        key: "v1/tenants/verified/indexes/retirement/checkpoints/00000000-0000-0000-0000-000000000099/manifest".into(),
        sha256: "c".repeat(64), bytes: 32,
    };
    let before = outside.store.puts();
    let genuine = outside.inspector.clone();
    let generations = [1];
    let objects = [outside.manifests[0].object.clone(), injected];
    assert!(matches!(
        outside
            .metadata
            .retire_verified_closed(outside.request(&generations, &objects, &ticket(10)))
            .await,
        Err(crate::CommitError::GenerationConflict)
    ));
    assert_eq!(outside.store.puts(), before);
    outside.assert_unchanged().await;
    assert_eq!(genuine.calls().len(), 1);

    let shared_store = Arc::new(ProbeStore::new());
    let shared = fixture(shared_store, true, true).await;
    let root = &shared.manifests[0].object;
    shared
        .store
        .put_opts(
            &Path::from(root.key.as_str()),
            Bytes::from_static(b"shared immutable bytes").into(),
            PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let before = shared.store.puts();
    let generations = [1];
    let objects = [root.clone()];
    assert!(
        matches!(
            shared
                .metadata
                .retire_verified_closed(shared.request(&generations, &objects, &ticket(11)))
                .await,
            Err(crate::CommitError::GenerationConflict)
        ),
        "shared A+B descriptor cannot be retired by selecting only A"
    );
    assert_eq!(shared.store.puts(), before);
    shared.assert_unchanged().await;
    assert_eq!(
        shared.store.bytes(&root.key).await,
        Bytes::from_static(b"shared immutable bytes")
    );

    // The same genuine observation is valid only when all origins are selected.
    let generations = [1, 2];
    let ticket_id = ticket(12);
    let receipt = shared
        .metadata
        .retire_verified_closed(shared.request(&generations, &objects, &ticket_id))
        .await
        .unwrap();
    assert_eq!(receipt.generations, [1, 2]);
    assert!(receipt.objects.contains(root));
    let inspections = shared.inspector.calls().len();
    let puts = shared.store.puts();
    // Exact replay needs no inspector at all, even with a now-stale revision.
    let reopened =
        ObjectMetadata::new(shared.store.clone(), "verified_object_tests", None).unwrap();
    assert_eq!(
        reopened
            .retire_verified_closed(shared.request(&generations, &objects, &ticket_id))
            .await
            .unwrap(),
        receipt
    );
    assert_eq!(shared.inspector.calls().len(), inspections);
    assert_eq!(shared.store.puts(), puts);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_cas_discards_observations_and_replans_the_winner() {
    let store = Arc::new(ProbeStore::new());
    let fixture = fixture(store, false, true).await;
    let generations = [1];
    let objects = [fixture.manifests[0].object.clone()];
    let puts = fixture.store.puts();
    let accepted = fixture.store.accepted();
    let second = ObjectMetadata::new(fixture.store.clone(), "verified_object_tests", None)
        .unwrap()
        .with_verified_closed_inspector(fixture.inspector.clone());
    fixture.store.synchronize_control_reads(2);
    let left_ticket = ticket(20);
    let right_ticket = ticket(21);
    let (left, right) = tokio::join!(
        fixture.metadata.retire_verified_closed(fixture.request(
            &generations,
            &objects,
            &left_ticket
        )),
        second.retire_verified_closed(fixture.request(&generations, &objects, &right_ticket)),
    );
    match (&left, &right) {
        (Ok(_), Err(crate::CommitError::GenerationConflict))
        | (Err(crate::CommitError::GenerationConflict), Ok(_)) => {}
        other => panic!("unexpected contested inspection outcomes: {other:?}"),
    }
    assert_eq!(
        fixture.inspector.calls(),
        vec![
            fixture.view.revision,
            fixture.view.revision,
            fixture.view.revision + 1
        ]
    );
    assert_eq!(
        fixture.store.puts(),
        puts + 4,
        "two staged Roots, one successful CAS and one rejected stale CAS"
    );
    assert_eq!(fixture.store.accepted(), accepted + 3);
    let current = fixture
        .metadata
        .retired_lifecycle_view(&fixture.id)
        .await
        .unwrap();
    assert_eq!(current.revision, fixture.view.revision + 1);
    assert_eq!(current.pending_tickets.len(), 1);
    assert_eq!(current.retained_manifests.len(), 1);
}

#[tokio::test]
async fn empty_observation_cannot_mint_an_empty_privileged_ticket() {
    let store = Arc::new(ProbeStore::new());
    let fixture = fixture(store, false, false).await;
    let inspector = Arc::new(RecordingInspector::new(&fixture.id, vec![], vec![]));
    let metadata = ObjectMetadata::new(fixture.store.clone(), "verified_object_tests", None)
        .unwrap()
        .with_verified_closed_inspector(inspector.clone());
    let before = fixture.store.puts();
    let result = metadata
        .retire_verified_closed(fixture.request(&[], &[], &ticket(13)))
        .await;
    assert!(matches!(
        result,
        Err(crate::CommitError::Invalid(message)) if message == "manifest retirement must select generations"
    ));
    assert_eq!(fixture.store.puts(), before);
    assert_eq!(inspector.calls(), vec![fixture.view.revision]);
    fixture.assert_unchanged().await;
}
