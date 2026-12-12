use async_trait::async_trait;
use s3search::{
    Error, Result,
    engine::{Engine, Principal},
    metadata::{CommitRequest, Metadata, memory::MemoryMetadata},
    model::*,
    storage::ObjectStoreBlob,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::sync::Semaphore;

/// Count every metadata boundary and stop queries at a deterministic snapshot event.
struct BlockedSnapshots {
    inner: MemoryMetadata,
    calls: AtomicUsize,
    entered: Semaphore,
    release: Semaphore,
}
#[async_trait]
impl Metadata for BlockedSnapshots {
    async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.create_index(id, schema).await
    }
    async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.schema(id).await
    }
    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.claim_writer(id, owner).await
    }
    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.lookup_request(id, request_id, digest).await
    }
    async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.commit(request).await
    }
    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.entered.add_permits(1);
        self.release.acquire().await.unwrap().forget();
        self.inner.snapshot(id).await
    }
}

#[tokio::test]
async fn search_admission_precedes_metadata_and_cancellation_releases_capacity() {
    // Timeout is only a test failure watchdog; synchronization uses semaphore events.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let id = IndexId {
            tenant: "synthetic".into(),
            index: "admission".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let metadata = Arc::new(BlockedSnapshots {
            inner: MemoryMetadata::new(),
            calls: AtomicUsize::new(0),
            entered: Semaphore::new(0),
            release: Semaphore::new(0),
        });
        metadata
            .inner
            .create_index(
                &id,
                &IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        let engine = Arc::new(Engine::new(
            metadata.clone(),
            Arc::new(ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            ))),
        ));
        let spawn_query = || {
            let engine = engine.clone();
            let principal = principal.clone();
            let id = id.clone();
            tokio::spawn(async move { engine.search(&principal, &id, &[0., 0.], 1, None).await })
        };
        let mut tasks = (0..16).map(|_| spawn_query()).collect::<Vec<_>>();
        metadata.entered.acquire_many(16).await.unwrap().forget();
        let calls_before_rejection = metadata.calls.load(Ordering::SeqCst);
        assert!(matches!(
            engine.search(&principal, &id, &[0., 0.], 1, None).await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(
            metadata.calls.load(Ordering::SeqCst),
            calls_before_rejection,
            "overflow query performed metadata I/O"
        );

        let cancelled = tasks.remove(0);
        cancelled.abort();
        assert!(matches!(cancelled.await, Err(error) if error.is_cancelled()));
        let replacement = spawn_query();
        metadata.entered.acquire().await.unwrap().forget();
        assert_eq!(
            metadata.calls.load(Ordering::SeqCst),
            calls_before_rejection + 1,
            "replacement query should acquire one snapshot after cancellation"
        );
        // All 15 original searches plus the replacement can now complete.
        metadata.release.add_permits(16);
        tasks.push(replacement);
        for task in tasks {
            let result = task.await.unwrap().unwrap();
            assert_eq!(result.cursor, 0);
            assert!(result.hits.is_empty());
        }
        // Completion also releases admission for subsequent operations.
        metadata.release.add_permits(1);
        let result = engine
            .search(&principal, &id, &[0., 0.], 1, None)
            .await
            .unwrap();
        assert_eq!(result.cursor, 0);
    })
    .await
    .expect("admission regression exceeded test watchdog");
}
