use async_trait::async_trait;
use bytes::Bytes;
use s3search::{
    Error, Result,
    engine::{Engine, Principal},
    metadata::{CommitRequest, Metadata, memory::MemoryMetadata},
    model::*,
    storage::{BlobStore, ObjectStoreBlob},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::Semaphore;

fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "documents".into(),
    }
}
fn principal() -> Principal {
    Principal::local("synthetic".into()).unwrap()
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn upsert(value: f32) -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: "a".into(),
            vector: vec![value, 0.],
            text: Some("synthetic".into()),
            metadata: Default::default(),
        },
    }
}

struct FaultBlobs {
    inner: ObjectStoreBlob,
    fail: AtomicBool,
    block: AtomicBool,
    puts: AtomicUsize,
    entered: Semaphore,
    release: Semaphore,
}
impl FaultBlobs {
    fn new(inner: ObjectStoreBlob) -> Self {
        Self {
            inner,
            fail: AtomicBool::new(false),
            block: AtomicBool::new(false),
            puts: AtomicUsize::new(0),
            entered: Semaphore::new(0),
            release: Semaphore::new(0),
        }
    }
}
#[async_trait]
impl BlobStore for FaultBlobs {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        if self.fail.load(Ordering::SeqCst) {
            return Err(Error::Dependency("injected upload failure".into()));
        }
        if self.block.swap(false, Ordering::SeqCst) {
            self.entered.add_permits(1);
            self.release.acquire().await.unwrap().forget();
        }
        self.inner.put(key, bytes).await
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.inner.get(reference).await
    }
}
struct LostAck {
    inner: Arc<dyn Metadata>,
    lose: AtomicBool,
}
#[async_trait]
impl Metadata for LostAck {
    async fn create_index(&self, i: &IndexId, s: &IndexSchema) -> Result<()> {
        self.inner.create_index(i, s).await
    }
    async fn schema(&self, i: &IndexId) -> Result<IndexSchema> {
        self.inner.schema(i).await
    }
    async fn claim_writer(&self, i: &IndexId, o: &str) -> Result<WriterToken> {
        self.inner.claim_writer(i, o).await
    }
    async fn lookup_request(&self, i: &IndexId, r: &str, d: &str) -> Result<Option<CommitToken>> {
        self.inner.lookup_request(i, r, d).await
    }
    async fn snapshot(&self, i: &IndexId) -> Result<Snapshot> {
        self.inner.snapshot(i).await
    }
    async fn commit(&self, r: CommitRequest<'_>) -> Result<CommitToken> {
        let token = self.inner.commit(r).await?;
        if self.lose.swap(false, Ordering::SeqCst) {
            Err(Error::UnknownOutcome)
        } else {
            Ok(token)
        }
    }
}

async fn fixture() -> (Arc<Engine>, Arc<MemoryMetadata>, Arc<FaultBlobs>) {
    let metadata = Arc::new(MemoryMetadata::new());
    let blobs = Arc::new(FaultBlobs::new(ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    ))));
    let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    engine
        .create_index(&principal(), &id(), &schema())
        .await
        .unwrap();
    (engine, metadata, blobs)
}

#[tokio::test]
async fn acknowledged_replacements_deletes_and_duplicate_replay() {
    let (engine, metadata, blobs) = fixture().await;
    let writer = engine
        .claim_writer(&principal(), &id(), "one")
        .await
        .unwrap();
    let first = engine
        .apply(&principal(), &id(), &writer, "r1", vec![upsert(1.)])
        .await
        .unwrap();
    engine
        .apply(&principal(), &id(), &writer, "r2", vec![upsert(2.)])
        .await
        .unwrap();
    assert_eq!(
        engine
            .apply(&principal(), &id(), &writer, "r1", vec![upsert(1.)])
            .await
            .unwrap(),
        first
    );
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 2);
    let restarted = Engine::new(metadata, blobs);
    assert_eq!(
        restarted.read(&principal(), &id()).await.unwrap().records["a"]
            .document
            .vector,
        vec![2., 0.]
    );
    restarted
        .apply(
            &principal(),
            &id(),
            &writer,
            "r3",
            vec![Mutation::Delete { key: "a".into() }],
        )
        .await
        .unwrap();
    assert!(
        restarted
            .read(&principal(), &id())
            .await
            .unwrap()
            .records
            .is_empty()
    );
    assert!(matches!(
        restarted
            .apply(&principal(), &id(), &writer, "r1", vec![upsert(9.)])
            .await,
        Err(Error::IdempotencyConflict)
    ));
}

#[tokio::test]
async fn upload_failure_and_invalid_requests_leave_cursor_unchanged() {
    let (engine, metadata, blobs) = fixture().await;
    let writer = engine
        .claim_writer(&principal(), &id(), "one")
        .await
        .unwrap();
    assert!(matches!(
        engine
            .apply(&principal(), &id(), &writer, "empty", vec![])
            .await,
        Err(Error::Invalid(_))
    ));
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 0);
    let mut malformed_writer = writer.clone();
    malformed_writer.epoch = 0;
    assert!(matches!(
        engine
            .apply(
                &principal(),
                &id(),
                &malformed_writer,
                "zero_epoch",
                vec![upsert(1.)]
            )
            .await,
        Err(Error::Invalid(_))
    ));
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 0);
    blobs.fail.store(true, Ordering::SeqCst);
    assert!(matches!(
        engine
            .apply(&principal(), &id(), &writer, "fail", vec![upsert(1.)])
            .await,
        Err(Error::Dependency(_))
    ));
    assert_eq!(metadata.snapshot(&id()).await.unwrap().cursor, 0);
    assert!(
        engine
            .read(&principal(), &id())
            .await
            .unwrap()
            .records
            .is_empty()
    );
}

#[tokio::test]
async fn takeover_during_blocked_upload_fences_old_writer_and_orphan_is_invisible() {
    let (engine, metadata, blobs) = fixture().await;
    let old = engine
        .claim_writer(&principal(), &id(), "old")
        .await
        .unwrap();
    blobs.block.store(true, Ordering::SeqCst);
    let task = {
        let engine = engine.clone();
        tokio::spawn(async move {
            engine
                .apply(&principal(), &id(), &old, "blocked", vec![upsert(1.)])
                .await
        })
    };
    blobs.entered.acquire().await.unwrap().forget();
    let current = engine
        .claim_writer(&principal(), &id(), "new")
        .await
        .unwrap();
    blobs.release.add_permits(1);
    assert!(matches!(task.await.unwrap(), Err(Error::Fenced)));
    assert_eq!(metadata.snapshot(&id()).await.unwrap().cursor, 0);
    engine
        .apply(&principal(), &id(), &current, "live", vec![upsert(2.)])
        .await
        .unwrap();
    assert_eq!(
        engine.read(&principal(), &id()).await.unwrap().records["a"]
            .document
            .vector,
        vec![2., 0.]
    );
}

#[tokio::test]
async fn concurrent_duplicate_requests_commit_once() {
    let (engine, metadata, blobs) = fixture().await;
    let writer = engine
        .claim_writer(&principal(), &id(), "one")
        .await
        .unwrap();
    blobs.block.store(true, Ordering::SeqCst);
    let task = {
        let e = engine.clone();
        let w = writer.clone();
        tokio::spawn(async move {
            e.apply(&principal(), &id(), &w, "same", vec![upsert(1.)])
                .await
        })
    };
    blobs.entered.acquire().await.unwrap().forget();
    let second = engine
        .apply(&principal(), &id(), &writer, "same", vec![upsert(1.)])
        .await
        .unwrap();
    blobs.release.add_permits(1);
    assert_eq!(task.await.unwrap().unwrap(), second);
    assert_eq!(metadata.snapshot(&id()).await.unwrap().cursor, 1);
}

#[tokio::test]
async fn lost_ack_reconciles_without_overwriting_a_newer_change() {
    let (engine, metadata, blobs) = fixture().await;
    let writer = engine
        .claim_writer(&principal(), &id(), "one")
        .await
        .unwrap();
    let fault = Engine::new(
        Arc::new(LostAck {
            inner: metadata.clone(),
            lose: AtomicBool::new(true),
        }),
        blobs,
    );
    assert!(matches!(
        fault
            .apply(&principal(), &id(), &writer, "lost", vec![upsert(1.)])
            .await,
        Err(Error::UnknownOutcome)
    ));
    engine
        .apply(&principal(), &id(), &writer, "later", vec![upsert(2.)])
        .await
        .unwrap();
    assert_eq!(
        fault
            .apply(&principal(), &id(), &writer, "lost", vec![upsert(1.)])
            .await
            .unwrap()
            .last_sequence,
        1
    );
    assert_eq!(
        engine.read(&principal(), &id()).await.unwrap().records["a"]
            .document
            .vector,
        vec![2., 0.]
    );
    assert_eq!(metadata.snapshot(&id()).await.unwrap().cursor, 2);
}

#[tokio::test]
async fn unauthorized_access_is_denied_before_upload_and_projection() {
    let (engine, _, blobs) = fixture().await;
    let other = Principal::local("other".into()).unwrap();
    assert!(matches!(
        engine.read(&other, &id()).await,
        Err(Error::Unauthorized)
    ));
    assert!(matches!(
        engine.search(&other, &id(), &[0., 0.], 1, None).await,
        Err(Error::Unauthorized)
    ));
    assert!(matches!(
        engine.claim_writer(&other, &id(), "one").await,
        Err(Error::Unauthorized)
    ));
    assert_eq!(blobs.puts.load(Ordering::SeqCst), 0);
}
