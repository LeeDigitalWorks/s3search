use async_trait::async_trait;
use bytes::Bytes;
use s3search::{
    Error, Result,
    engine::{Engine, Principal},
    metadata::{Metadata, memory::MemoryMetadata},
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
        index: "indexing".into(),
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
fn put(key: &str, text: Option<&str>, x: f32) -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: key.into(),
            text: text.map(str::to_owned),
            vector: vec![x, 0.],
            metadata: Default::default(),
        },
    }
}
struct GateBlobs {
    inner: ObjectStoreBlob,
    block_checkpoint: AtomicBool,
    block_read: AtomicBool,
    entered: Semaphore,
    release: Semaphore,
    reads: AtomicUsize,
}
#[async_trait]
impl BlobStore for GateBlobs {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        if key.contains("/checkpoints/") && self.block_checkpoint.swap(false, Ordering::SeqCst) {
            self.entered.add_permits(1);
            self.release.acquire().await.unwrap().forget();
        }
        self.inner.put(key, bytes).await
    }
    async fn get(&self, r: &ObjectRef) -> Result<Bytes> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if self.block_read.swap(false, Ordering::SeqCst) {
            self.entered.add_permits(1);
            self.release.acquire().await.unwrap().forget();
        }
        self.inner.get(r).await
    }
}
async fn fixture() -> (
    Arc<Engine>,
    Arc<MemoryMetadata>,
    Arc<GateBlobs>,
    WriterToken,
) {
    let metadata = Arc::new(MemoryMetadata::new());
    let blobs = Arc::new(GateBlobs {
        inner: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
        block_checkpoint: AtomicBool::new(false),
        block_read: AtomicBool::new(false),
        entered: Semaphore::new(0),
        release: Semaphore::new(0),
        reads: AtomicUsize::new(0),
    });
    let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    engine
        .create_index(&principal(), &id(), &schema())
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal(), &id(), "writer")
        .await
        .unwrap();
    (engine, metadata, blobs, writer)
}
#[tokio::test]
async fn checkpoint_tail_and_rebuilt_rankings_match_after_replacements_deletes_and_text_clear() {
    let (engine, metadata, blobs, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "initial",
            vec![
                put("a", Some("apple apple"), 1.),
                put("b", Some("apple pear"), 2.),
                put("c", Some("banana"), 3.),
            ],
        )
        .await
        .unwrap();
    let before = engine
        .lexical_search(&principal(), &id(), "apple", 10, None)
        .await
        .unwrap();
    let manifest = engine
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    assert_eq!((manifest.generation, manifest.indexed_through), (1, 3));
    let cold = Engine::new(metadata.clone(), blobs.clone());
    assert_eq!(
        cold.lexical_search(&principal(), &id(), "apple", 10, None)
            .await
            .unwrap()
            .hits,
        before.hits
    );
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "replace",
            vec![
                put("a", Some("banana"), 4.),
                Mutation::Delete { key: "b".into() },
                put("c", None, 0.),
                put("d", Some("apple"), 5.),
            ],
        )
        .await
        .unwrap();
    let tail = engine
        .lexical_search(&principal(), &id(), "apple", 10, None)
        .await
        .unwrap();
    assert_eq!(tail.cursor, 7);
    assert_eq!(
        tail.hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["d"]
    );
    let tail_hybrid = engine
        .hybrid_search(&principal(), &id(), &[0., 0.], "apple", 10, None)
        .await
        .unwrap();
    assert!(tail_hybrid.hits.iter().all(|h| h.key != "b"));
    engine
        .checkpoint(&principal(), &id(), &writer, 1)
        .await
        .unwrap();
    let rebuilt = Engine::new(metadata, blobs);
    assert_eq!(
        rebuilt
            .lexical_search(&principal(), &id(), "apple", 10, None)
            .await
            .unwrap()
            .hits,
        tail.hits
    );
    assert_eq!(
        rebuilt
            .hybrid_search(&principal(), &id(), &[0., 0.], "apple", 10, None)
            .await
            .unwrap()
            .hits,
        tail_hybrid.hits
    );
    let records = rebuilt.read(&principal(), &id()).await.unwrap();
    assert_eq!(records.records["c"].document.text, None);
    assert_eq!(records.records["c"].document.vector, vec![0., 0.]);
}
#[tokio::test]
async fn concurrent_write_during_checkpoint_becomes_visible_tail_without_replacing_newer_cursor() {
    let (engine, metadata, blobs, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "initial",
            vec![put("a", Some("old"), 1.)],
        )
        .await
        .unwrap();
    blobs.block_checkpoint.store(true, Ordering::SeqCst);
    let (e, w) = (engine.clone(), writer.clone());
    let task = tokio::spawn(async move { e.checkpoint(&principal(), &id(), &w, 0).await });
    tokio::time::timeout(std::time::Duration::from_secs(10), blobs.entered.acquire())
        .await
        .unwrap()
        .unwrap()
        .forget();
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "new",
            vec![put("a", Some("new"), 2.)],
        )
        .await
        .unwrap();
    blobs.release.add_permits(1);
    let published = task.await.unwrap().unwrap();
    assert_eq!(published.indexed_through, 1);
    let snapshot = metadata.snapshot(&id()).await.unwrap();
    assert_eq!(snapshot.cursor, 2);
    assert_eq!(snapshot.manifest.unwrap(), published);
    let result = engine
        .lexical_search(&principal(), &id(), "new", 10, None)
        .await
        .unwrap();
    assert_eq!(result.cursor, 2);
    assert_eq!(result.hits[0].key, "a");
    assert_eq!(result.hits[0].sequence, 2);
    assert!(
        engine
            .lexical_search(&principal(), &id(), "old", 10, None)
            .await
            .unwrap()
            .hits
            .is_empty()
    );
}
#[tokio::test]
async fn takeover_fences_blocked_checkpoint_and_invalid_query_has_no_blob_reads() {
    let (engine, metadata, blobs, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "initial",
            vec![put("a", Some("apple"), 1.)],
        )
        .await
        .unwrap();
    let before = blobs.reads.load(Ordering::SeqCst);
    assert!(matches!(
        engine
            .lexical_search(&principal(), &id(), &"x".repeat(4097), 10, None)
            .await,
        Err(Error::Invalid(_))
    ));
    assert_eq!(blobs.reads.load(Ordering::SeqCst), before);
    blobs.block_checkpoint.store(true, Ordering::SeqCst);
    let (e, w) = (engine.clone(), writer.clone());
    let task = tokio::spawn(async move { e.checkpoint(&principal(), &id(), &w, 0).await });
    tokio::time::timeout(std::time::Duration::from_secs(10), blobs.entered.acquire())
        .await
        .unwrap()
        .unwrap()
        .forget();
    engine
        .claim_writer(&principal(), &id(), "replacement")
        .await
        .unwrap();
    blobs.release.add_permits(1);
    assert!(matches!(task.await.unwrap(), Err(Error::Fenced)));
    assert!(metadata.snapshot(&id()).await.unwrap().manifest.is_none());
    assert_eq!(
        engine.read(&principal(), &id()).await.unwrap().records["a"]
            .document
            .vector,
        vec![1., 0.]
    );
}

#[tokio::test]
async fn lexical_and_hybrid_keep_selected_snapshot_during_concurrent_replacement() {
    for hybrid in [false, true] {
        let (engine, _, blobs, writer) = fixture().await;
        engine
            .apply(
                &principal(),
                &id(),
                &writer,
                "initial",
                vec![put("a", Some("apple"), 1.)],
            )
            .await
            .unwrap();
        blobs.block_read.store(true, Ordering::SeqCst);
        let e = engine.clone();
        let task = tokio::spawn(async move {
            if hybrid {
                let r = e
                    .hybrid_search(&principal(), &id(), &[0., 0.], "apple", 10, None)
                    .await
                    .unwrap();
                (
                    r.cursor,
                    r.hits
                        .into_iter()
                        .map(|h| (h.key, h.sequence))
                        .collect::<Vec<_>>(),
                )
            } else {
                let r = e
                    .lexical_search(&principal(), &id(), "apple", 10, None)
                    .await
                    .unwrap();
                (
                    r.cursor,
                    r.hits
                        .into_iter()
                        .map(|h| (h.key, h.sequence))
                        .collect::<Vec<_>>(),
                )
            }
        });
        tokio::time::timeout(std::time::Duration::from_secs(10), blobs.entered.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();
        engine
            .apply(
                &principal(),
                &id(),
                &writer,
                "replace",
                vec![put("a", Some("banana"), 2.)],
            )
            .await
            .unwrap();
        blobs.release.add_permits(1);
        assert_eq!(
            task.await.unwrap(),
            (1, vec![("a".into(), 1)]),
            "hybrid={hybrid}"
        );
        assert!(
            engine
                .lexical_search(&principal(), &id(), "apple", 10, None)
                .await
                .unwrap()
                .hits
                .is_empty(),
            "later snapshot hybrid={hybrid}"
        );
    }
}

struct CapturedMetadata(Snapshot);
#[async_trait]
impl Metadata for CapturedMetadata {
    async fn create_index(&self, _: &IndexId, _: &IndexSchema) -> Result<()> {
        Err(Error::Dependency("unused fixture".into()))
    }
    async fn schema(&self, _: &IndexId) -> Result<IndexSchema> {
        Ok(self.0.schema.clone())
    }
    async fn claim_writer(&self, _: &IndexId, _: &str) -> Result<WriterToken> {
        Err(Error::Dependency("unused fixture".into()))
    }
    async fn lookup_request(&self, _: &IndexId, _: &str, _: &str) -> Result<Option<CommitToken>> {
        Err(Error::Dependency("unused fixture".into()))
    }
    async fn commit(&self, _: s3search::metadata::CommitRequest<'_>) -> Result<CommitToken> {
        Err(Error::Dependency("unused fixture".into()))
    }
    async fn snapshot(&self, _: &IndexId) -> Result<Snapshot> {
        Ok(self.0.clone())
    }
}
#[tokio::test]
async fn checkpoint_cannot_hide_duplicate_retained_wal_identity() {
    let (engine, metadata, blobs, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", Some("apple"), 1.)],
        )
        .await
        .unwrap();
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "second",
            vec![put("b", Some("pear"), 2.)],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    let mut snapshot = metadata.snapshot(&id()).await.unwrap();
    snapshot.wal[0].request_id = snapshot.wal[1].request_id.clone();
    let cold = Engine::new(Arc::new(CapturedMetadata(snapshot)), blobs);
    assert!(
        matches!(
            cold.lexical_search(&principal(), &id(), "apple", 10, None)
                .await,
            Err(Error::Corrupt(_))
        ),
        "checkpoint must not hide duplicate committed request identity"
    );
}

#[tokio::test]
async fn new_search_and_checkpoint_methods_reject_cross_tenant_before_object_access() {
    let (engine, metadata, blobs, writer) = fixture().await;
    let other = Principal::local("other".into()).unwrap();
    assert!(matches!(
        engine
            .lexical_search(&other, &id(), "apple", 10, None)
            .await,
        Err(Error::Unauthorized)
    ));
    assert!(matches!(
        engine
            .hybrid_search(&other, &id(), &[0., 0.], "apple", 10, None)
            .await,
        Err(Error::Unauthorized)
    ));
    assert!(matches!(
        engine.checkpoint(&other, &id(), &writer, 0).await,
        Err(Error::Unauthorized)
    ));
    assert_eq!(blobs.reads.load(Ordering::SeqCst), 0);
    assert!(metadata.snapshot(&id()).await.unwrap().manifest.is_none());
}
