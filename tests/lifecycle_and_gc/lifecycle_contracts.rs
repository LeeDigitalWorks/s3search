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
        index: "lifecycle_contracts".into(),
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
    Arc<FakeClock>,
    WriterToken,
) {
    let clock = Arc::new(FakeClock(std::sync::atomic::AtomicU64::new(1_000)));
    let metadata = Arc::new(MemoryMetadata::with_clock(clock.clone()));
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
    (engine, metadata, blobs, clock, writer)
}

struct FakeClock(std::sync::atomic::AtomicU64);
impl s3search::metadata::Clock for FakeClock {
    fn now_ms(&self) -> Result<u64> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}
#[tokio::test]
async fn job_captures_cursor_without_fencing_ingestion_and_retry_reconciles() {
    let (engine, metadata, blobs, _, writer) = fixture().await;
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
    let job = engine
        .enqueue_job(&principal(), &id(), "job1")
        .await
        .unwrap();
    assert_eq!(job.base.cursor, 1);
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
    let manifest = engine
        .run_job(&principal(), &id(), "job1", "worker")
        .await
        .unwrap();
    assert_eq!(manifest.indexed_through, 1);
    let cold = Engine::new(metadata.clone(), blobs);
    assert_eq!(
        cold.run_job(&principal(), &id(), "job1", "other")
            .await
            .unwrap(),
        manifest
    );
    assert_eq!(
        cold.read(&principal(), &id()).await.unwrap().records.len(),
        2
    );
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "third",
            vec![put("c", None, 3.)],
        )
        .await
        .unwrap();
    assert_eq!(
        metadata.lifecycle_view(&id()).await.unwrap().jobs[0]
            .record
            .phase,
        JobPhase::Completed
    );
}
#[tokio::test]
async fn conflicting_publication_marks_job_failed_without_replacing_pointer() {
    let (engine, metadata, _, _, writer) = fixture().await;
    engine
        .enqueue_job(&principal(), &id(), "stale")
        .await
        .unwrap();
    let winner = engine
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    assert!(matches!(
        engine.run_job(&principal(), &id(), "stale", "worker").await,
        Err(Error::GenerationConflict)
    ));
    let view = metadata.lifecycle_view(&id()).await.unwrap();
    assert_eq!(view.current.manifest, Some(winner));
    assert_eq!(
        view.jobs[0].record.failure,
        Some(JobFailure::GenerationConflict)
    );
}
#[tokio::test(start_paused = true)]
async fn reader_deadline_and_cancellation_leave_no_retention_state() {
    let (engine, metadata, blobs, _, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "initial",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    blobs.block_read.store(true, Ordering::SeqCst);
    let task = tokio::spawn({
        let engine = engine.clone();
        async move { engine.read(&principal(), &id()).await }
    });
    blobs.entered.acquire().await.unwrap().forget();
    assert!(
        metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .pins
            .is_empty()
    );
    tokio::time::advance(std::time::Duration::from_secs(30)).await;
    assert!(matches!(task.await.unwrap(), Err(Error::Dependency(_))));
    assert!(
        metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .pins
            .is_empty()
    );
    blobs.block_read.store(true, Ordering::SeqCst);
    let task = tokio::spawn({
        let engine = engine.clone();
        async move { engine.read(&principal(), &id()).await }
    });
    blobs.entered.acquire().await.unwrap().forget();
    task.abort();
    assert!(matches!(task.await, Err(error) if error.is_cancelled()));
    assert!(
        metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .pins
            .is_empty()
    );
}
#[tokio::test]
async fn report_protects_pinned_generation_and_never_authorizes_deletion() {
    let (engine, _, _, _, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "initial",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    let old = engine
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    let pin = engine
        .pin_snapshot(
            &principal(),
            &id(),
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            std::time::Duration::from_secs(120),
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal(), &id(), &writer, 1)
        .await
        .unwrap();
    let report = engine.gc_plan(&principal(), &id()).await.unwrap();
    assert!(!report.deletion_authorized);
    assert!(report.protected.contains(&old.object));
    assert!(report.candidates.is_empty());
    engine
        .release_pin(&principal(), &id(), &pin.token)
        .await
        .unwrap();
    let report = engine.gc_plan(&principal(), &id()).await.unwrap();
    assert!(report.candidates.contains(&old.object));
    assert!(report.protected.iter().any(|r| r.key.contains("/wal/")));
    assert_eq!(
        engine
            .read(&principal(), &id())
            .await
            .unwrap()
            .records
            .len(),
        1
    );
}

#[tokio::test]
async fn malformed_pin_id_rejects_before_missing_index_lookup() {
    let engine = Engine::new(
        Arc::new(MemoryMetadata::new()),
        Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        ))),
    );
    for pin_id in ["not_uuid", "550E8400-E29B-41D4-A716-446655440000"] {
        assert!(
            matches!(
                engine
                    .pin_snapshot(
                        &principal(),
                        &id(),
                        pin_id,
                        PinKind::Reader,
                        std::time::Duration::from_secs(120)
                    )
                    .await,
                Err(Error::Invalid(_))
            ),
            "{pin_id}"
        );
    }
    assert!(matches!(
        engine
            .pin_snapshot(
                &principal(),
                &id(),
                &uuid::Uuid::new_v4().to_string(),
                PinKind::Reader,
                std::time::Duration::from_secs(120)
            )
            .await,
        Err(Error::NotFound)
    ));
}
