//! Object-coordinator authority tests. Graph authentication itself is exercised
//! by the root checkpoint-planner tests. These fixtures isolate native candidate
//! selection, observation matching, CAS retries and provider side effects.
use async_trait::async_trait;
use futures::{StreamExt, stream};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use s3v_commit::{
    ClosedRetirementInspector, ClosedRetirementObservation, CommitError, ObjectMetadata,
    PublishManifestRequest, RetirementRequest,
};
use s3v_proto::model::*;
use std::{
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use uuid::Uuid;

struct CountStore {
    inner: Arc<InMemory>,
    put_attempts: Mutex<Vec<Path>>,
    delete_attempts: Arc<AtomicUsize>,
}

impl CountStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(InMemory::new()),
            put_attempts: Mutex::new(Vec::new()),
            delete_attempts: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn reset(&self) {
        self.put_attempts.lock().unwrap().clear();
        self.delete_attempts.store(0, Ordering::SeqCst);
    }

    fn puts(&self) -> usize {
        self.put_attempts.lock().unwrap().len()
    }

    fn put_families(&self) -> Vec<&'static str> {
        self.put_attempts
            .lock()
            .unwrap()
            .iter()
            .map(|path| {
                let path = path.as_ref();
                ["/slot-tickets/", "/slot-roots/", "/slot-control/"]
                    .into_iter()
                    .find(|family| path.contains(family))
                    .unwrap_or_else(|| panic!("unexpected retirement PUT: {path}"))
            })
            .collect()
    }

    fn deletes(&self) -> usize {
        self.delete_attempts.load(Ordering::SeqCst)
    }
}

impl fmt::Debug for CountStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CountStore").finish_non_exhaustive()
    }
}

impl fmt::Display for CountStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("retirement inspection in-memory store")
    }
}

fn unsupported(operation: &str) -> object_store::Error {
    object_store::Error::NotImplemented {
        operation: operation.into(),
        implementer: "retirement inspection test store".into(),
    }
}

#[async_trait]
impl ObjectStore for CountStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.put_attempts.lock().unwrap().push(location.clone());
        assert!(
            matches!(options.mode, PutMode::Create | PutMode::Update(_)),
            "retirement coordination must retain conditional PUT modes"
        );
        self.inner.put_opts(location, payload, options).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        _locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        let deletes = self.delete_attempts.clone();
        stream::once(async move {
            deletes.fetch_add(1, Ordering::SeqCst);
            Err(unsupported("delete_stream"))
        })
        .boxed()
    }

    async fn put_multipart_opts(
        &self,
        _location: &Path,
        _options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(unsupported("put_multipart_opts"))
    }

    fn list(
        &self,
        _prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        stream::once(async { Err(unsupported("list")) }).boxed()
    }

    async fn list_with_delimiter(
        &self,
        _prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
        Err(unsupported("list_with_delimiter"))
    }

    async fn copy_opts(
        &self,
        _from: &Path,
        _to: &Path,
        _options: CopyOptions,
    ) -> object_store::Result<()> {
        Err(unsupported("copy_opts"))
    }
}

struct Fixture {
    store: Arc<CountStore>,
    namespace: String,
    id: IndexId,
    manifest: ManifestRef,
    revision: u64,
}

impl Fixture {
    async fn new() -> Self {
        let store = Arc::new(CountStore::new());
        let namespace = format!("retirement_inspection_{}", Uuid::new_v4().simple());
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let metadata = ObjectMetadata::new(store.clone(), &namespace, None).unwrap();
        metadata
            .create_index(
                &id,
                &IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: 2,
                    metric: Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        let writer = metadata.claim_writer(&id, "writer").await.unwrap();
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 0,
            object: ObjectRef {
                key: "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-0000-0000-000000000001/manifest".into(),
                sha256: "a".repeat(64),
                bytes: 32,
            },
        };
        metadata
            .publish_manifest(PublishManifestRequest {
                id: &id,
                writer: &writer,
                expected_generation: 0,
                manifest: &manifest,
            })
            .await
            .unwrap();
        metadata.retire_resource(&id).await.unwrap();
        let revision = metadata.retired_lifecycle_view(&id).await.unwrap().revision;
        store.reset();
        Self {
            store,
            namespace,
            id,
            manifest,
            revision,
        }
    }

    fn metadata(&self) -> ObjectMetadata {
        ObjectMetadata::new(self.store.clone(), &self.namespace, None).unwrap()
    }

    fn proposal<'a>(
        &'a self,
        ticket_id: &'a str,
        objects: &'a [ObjectRef],
    ) -> RetirementRequest<'a> {
        RetirementRequest {
            id: &self.id,
            ticket_id,
            expected_revision: self.revision,
            generations: std::slice::from_ref(&self.manifest.generation),
            objects,
        }
    }

    async fn assert_rejected(&self, metadata: &ObjectMetadata, ticket_id: &str) {
        let view = metadata.retired_lifecycle_view(&self.id).await.unwrap();
        assert_eq!(view.revision, self.revision);
        assert_eq!(
            view.retained_manifests.as_slice(),
            std::slice::from_ref(&self.manifest)
        );
        assert_eq!(self.store.deletes(), 0, "rejection must not issue deletes");
        assert!(
            view.pending_tickets
                .iter()
                .all(|t| t.ticket_id != ticket_id)
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mismatch {
    Index,
    Revision,
    Generations,
    Objects,
    ProposalExtra,
}

struct PlannedInspector {
    manifest: ManifestRef,
    visits: Arc<AtomicUsize>,
    revisions: Arc<Mutex<Vec<u64>>>,
    mismatch: Option<Mismatch>,
    competitor: Option<Arc<Competitor>>,
}

struct Competitor {
    metadata: ObjectMetadata,
    ticket_id: String,
}

impl PlannedInspector {
    fn new(manifest: &ManifestRef) -> Self {
        Self {
            manifest: manifest.clone(),
            visits: Arc::new(AtomicUsize::new(0)),
            revisions: Arc::new(Mutex::new(Vec::new())),
            mismatch: None,
            competitor: None,
        }
    }

    fn calls(&self) -> Arc<AtomicUsize> {
        self.visits.clone()
    }
}

#[async_trait]
impl ClosedRetirementInspector for PlannedInspector {
    async fn inspect_closed_candidate(
        &self,
        id: &IndexId,
        candidate: &LifecycleView,
        ticket_id: &str,
    ) -> s3v_commit::Result<ClosedRetirementObservation> {
        let mut observed_index = id.clone();
        let mut observed_revision = candidate.revision;
        let mut generations = vec![self.manifest.generation];
        let mut objects = vec![self.manifest.object.clone()];
        assert!(
            candidate.retained_manifests.contains(&self.manifest),
            "fixture candidate must contain its selected immutable root"
        );
        match self.mismatch {
            Some(Mismatch::Index) => observed_index.index = "other".into(),
            Some(Mismatch::Revision) => observed_revision += 1,
            Some(Mismatch::Generations) => generations.clear(),
            Some(Mismatch::Objects) => objects.clear(),
            None | Some(Mismatch::ProposalExtra) => {}
        }
        self.revisions.lock().unwrap().push(candidate.revision);
        let first = self.visits.fetch_add(1, Ordering::SeqCst) == 0;
        if first && let Some(competitor) = &self.competitor {
            // The competing coordinator uses the actual ordinary closed-WAL
            // transition against the same slot control.
            competitor
                .metadata
                .retire_closed_wal(id, &competitor.ticket_id, candidate.revision)
                .await?;
        }
        let _ = ticket_id;
        Ok((observed_index, observed_revision, generations, objects))
    }
}

#[tokio::test]
async fn new_request_without_an_inspector_cannot_mutate_coordination() {
    let fixture = Fixture::new().await;
    let metadata = fixture.metadata();
    let ticket_id = Uuid::new_v4().to_string();
    let objects = [fixture.manifest.object.clone()];
    let result = metadata
        .retire_verified_closed(fixture.proposal(&ticket_id, &objects))
        .await;
    assert!(matches!(result, Err(CommitError::Dependency(_))));
    assert_eq!(
        fixture.store.puts(),
        0,
        "no inspector means no provider mutation"
    );
    fixture.assert_rejected(&metadata, &ticket_id).await;

    let oversized = vec![fixture.manifest.object.clone(); 257];
    let capacity_proposal = RetirementRequest {
        objects: &oversized,
        ..fixture.proposal(&ticket_id, &objects)
    };
    assert!(matches!(
        metadata.retire_closed_manifests(capacity_proposal).await,
        Err(CommitError::Capacity(_))
    ));
    assert_eq!(
        fixture.store.puts(),
        0,
        "ordinary object cap must remain enforced"
    );
    fixture.assert_rejected(&metadata, &ticket_id).await;
}

#[tokio::test]
async fn mismatched_observations_and_proposal_extras_cannot_mutate_coordination() {
    for mismatch in [
        Mismatch::Index,
        Mismatch::Revision,
        Mismatch::Generations,
        Mismatch::Objects,
        Mismatch::ProposalExtra,
    ] {
        let fixture = Fixture::new().await;
        let mut inspector = PlannedInspector::new(&fixture.manifest);
        inspector.mismatch = Some(mismatch);
        let calls = inspector.calls();
        let metadata = fixture
            .metadata()
            .with_verified_closed_inspector(Arc::new(inspector));
        let ticket_id = Uuid::new_v4().to_string();
        let mut objects = vec![fixture.manifest.object.clone()];
        if mismatch == Mismatch::ProposalExtra {
            objects.push(ObjectRef {
                key: fixture
                    .manifest
                    .object
                    .key
                    .replace("/manifest", "/segment.shared"),
                sha256: "b".repeat(64),
                bytes: 64,
            });
        }
        let result = metadata
            .retire_verified_closed(fixture.proposal(&ticket_id, &objects))
            .await;
        assert!(
            matches!(result, Err(CommitError::GenerationConflict)),
            "{mismatch:?}: must reject the mismatched observation/proposal"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1, "{mismatch:?}");
        assert_eq!(
            fixture.store.puts(),
            0,
            "{mismatch:?}: rejected requests cannot write"
        );
        fixture.assert_rejected(&metadata, &ticket_id).await;
    }
}

#[tokio::test]
async fn cas_contention_reinspects_the_new_candidate_without_reusing_stale_proof() {
    let fixture = Fixture::new().await;
    let mut inspector = PlannedInspector::new(&fixture.manifest);
    let competitor = Arc::new(Competitor {
        metadata: fixture.metadata(),
        ticket_id: Uuid::new_v4().to_string(),
    });
    inspector.competitor = Some(competitor.clone());
    let calls = inspector.calls();
    let revisions = inspector.revisions.clone();
    let metadata = fixture
        .metadata()
        .with_verified_closed_inspector(Arc::new(inspector));
    let ticket_id = Uuid::new_v4().to_string();
    let objects = [fixture.manifest.object.clone()];
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        metadata.retire_verified_closed(fixture.proposal(&ticket_id, &objects)),
    )
    .await
    .expect("CAS retry and reinspection must terminate");
    assert!(matches!(result, Err(CommitError::GenerationConflict)));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "one inspection per fresh candidate"
    );
    assert_eq!(
        *revisions.lock().unwrap(),
        vec![fixture.revision, fixture.revision + 1],
        "the second call must inspect the winning candidate"
    );
    assert_eq!(
        fixture.store.put_families(),
        [
            "/slot-roots/",
            "/slot-control/",
            "/slot-tickets/",
            "/slot-roots/",
            "/slot-control/",
        ],
        "the competitor selects its empty ticket before archiving it, then the stale attempt loses CAS"
    );
    let view = metadata.retired_lifecycle_view(&fixture.id).await.unwrap();
    assert_eq!(view.revision, fixture.revision + 1);
    assert!(
        view.pending_tickets
            .iter()
            .all(|t| t.ticket_id != ticket_id)
    );
    let competing_receipt = metadata
        .retirement_ticket(&fixture.id, &competitor.ticket_id)
        .await
        .expect("the completed ordinary receipt must remain directly readable");
    assert_eq!(competing_receipt.kind, RetirementKind::WalCompaction);
    assert_eq!(competing_receipt.revision, fixture.revision + 1);
    assert!(
        competing_receipt.completed,
        "an empty closed-WAL retirement completes immediately and is not a pending ticket"
    );
}

#[tokio::test]
async fn identical_ticket_replay_needs_no_inspector_or_new_provider_write() {
    let fixture = Fixture::new().await;
    let inspector = PlannedInspector::new(&fixture.manifest);
    let calls = inspector.calls();
    let metadata = fixture
        .metadata()
        .with_verified_closed_inspector(Arc::new(inspector));
    let ticket_id = Uuid::new_v4().to_string();
    let objects = [fixture.manifest.object.clone()];
    let issued = metadata
        .retire_verified_closed(fixture.proposal(&ticket_id, &objects))
        .await
        .unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "exactly one new-plan inspection"
    );
    assert_eq!(
        fixture.store.put_families(),
        ["/slot-roots/", "/slot-control/"],
        "stage exactly one Root and publish it with one control CAS"
    );
    assert_eq!(
        fixture.store.deletes(),
        0,
        "ticket publication is not object deletion"
    );

    // Fresh metadata has no inspector at all. An existing identical receipt is
    // still a replay, even though its original expected revision is now stale.
    let replay = fixture.metadata();
    let before = fixture.store.puts();
    let receipt = replay
        .retire_verified_closed(fixture.proposal(&ticket_id, &objects))
        .await
        .unwrap();
    assert_eq!(receipt, issued);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "replay must not inspect again"
    );
    assert_eq!(
        fixture.store.puts(),
        before,
        "replay must not mutate the provider"
    );
}
