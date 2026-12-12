//! Catalog/engine overlap: retirement fences work that resolved before deletion.
use async_trait::async_trait;
use bytes::Bytes;
use s3search::{
    Error, Result,
    catalog::{Catalog, MemoryCatalog},
    engine::{Engine, Principal},
    metadata::{Metadata, memory::MemoryMetadata},
    model::{Document, IndexSchema, Metric, Mutation, ObjectRef},
    storage::{BlobStore, ObjectStoreBlob},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::Semaphore;
struct Gate {
    armed: AtomicBool,
    entered: Semaphore,
    release: Semaphore,
}
impl Gate {
    fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            entered: Semaphore::new(0),
            release: Semaphore::new(0),
        }
    }
    async fn pause(&self) {
        if self.armed.swap(false, Ordering::SeqCst) {
            self.entered.add_permits(1);
            self.release.acquire().await.unwrap().forget();
        }
    }
    async fn wait(&self) {
        tokio::time::timeout(Duration::from_secs(5), self.entered.acquire())
            .await
            .expect("operation must reach dependency gate")
            .unwrap()
            .forget();
    }
}
struct GateBlobs {
    inner: ObjectStoreBlob,
    put: Gate,
    get: Gate,
    puts: AtomicUsize,
    gets: AtomicUsize,
}
#[async_trait]
impl BlobStore for GateBlobs {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        self.put.pause().await;
        self.inner.put(key, bytes).await
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.gets.fetch_add(1, Ordering::SeqCst);
        self.get.pause().await;
        self.inner.get(reference).await
    }
}
struct Fixture {
    engine: Arc<Engine>,
    metadata: Arc<MemoryMetadata>,
    catalog: Arc<MemoryCatalog>,
    blobs: Arc<GateBlobs>,
    principal: Principal,
    record: s3search::catalog::IndexRecord,
}
async fn fixture() -> Fixture {
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let blobs = Arc::new(GateBlobs {
        inner: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
        put: Gate::new(),
        get: Gate::new(),
        puts: AtomicUsize::new(0),
        gets: AtomicUsize::new(0),
    });
    let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    let principal = Principal::local("synthetic".into()).unwrap();
    catalog
        .create_bucket("synthetic", "overlap-bucket")
        .await
        .unwrap();
    let record = catalog
        .create_index(
            "synthetic",
            "overlap-bucket",
            "overlap-index",
            &IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Euclidean,
            },
        )
        .await
        .unwrap();
    Fixture {
        engine,
        metadata,
        catalog,
        blobs,
        principal,
        record,
    }
}
fn upsert() -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: "synthetic_key".into(),
            vector: vec![1., 0.],
            metadata: Default::default(),
            text: None,
        },
    }
}
async fn retire(f: &Fixture, recreate: bool) {
    f.catalog
        .guarded_delete_index("synthetic", "overlap-bucket", "overlap-index", &f.record.id)
        .await
        .unwrap();
    assert!(matches!(
        f.catalog
            .get_index("synthetic", "overlap-bucket", "overlap-index")
            .await,
        Err(s3search::catalog::CatalogError::NotFound)
    ));
    if recreate {
        let fresh = f
            .catalog
            .create_index(
                "synthetic",
                "overlap-bucket",
                "overlap-index",
                &f.record.schema,
            )
            .await
            .unwrap();
        assert_ne!(fresh.id, f.record.id);
        assert!(
            f.engine
                .read(&f.principal, &fresh.id)
                .await
                .unwrap()
                .records
                .is_empty()
        );
    }
}
#[tokio::test]
async fn in_flight_upload_cannot_commit_after_catalog_retirement() {
    for recreate in [false, true] {
        let f = fixture().await;
        let writer = f
            .engine
            .claim_writer(&f.principal, &f.record.id, "synthetic_writer")
            .await
            .unwrap();
        f.blobs.put.armed.store(true, Ordering::SeqCst);
        let pending = tokio::spawn({
            let engine = f.engine.clone();
            let principal = f.principal.clone();
            let id = f.record.id.clone();
            async move {
                engine
                    .apply(&principal, &id, &writer, "overlap_write", vec![upsert()])
                    .await
            }
        });
        f.blobs.put.wait().await;
        retire(&f, recreate).await;
        let closed = f
            .metadata
            .retired_lifecycle_view(&f.record.id)
            .await
            .unwrap();
        assert_eq!(closed.current.cursor, 0);
        assert!(closed.current.wal.is_empty());
        f.blobs.put.release.add_permits(1);
        let result = tokio::time::timeout(Duration::from_secs(5), pending)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(result, Err(Error::NotFound)),
            "recreate={recreate}: {result:?}"
        );
        let closed = f
            .metadata
            .retired_lifecycle_view(&f.record.id)
            .await
            .unwrap();
        assert_eq!(closed.current.cursor, 0);
        assert!(closed.current.wal.is_empty());
        assert_eq!(f.blobs.puts.load(Ordering::SeqCst), 1); // One uploaded orphan, no authoritative commit.
        assert!(matches!(
            f.metadata.snapshot(&f.record.id).await,
            Err(Error::NotFound)
        ));
    }
}
#[tokio::test]
async fn in_flight_read_cannot_accept_records_after_catalog_retirement() {
    for recreate in [false, true] {
        let f = fixture().await;
        let writer = f
            .engine
            .claim_writer(&f.principal, &f.record.id, "synthetic_writer")
            .await
            .unwrap();
        f.engine
            .apply(&f.principal, &f.record.id, &writer, "seed", vec![upsert()])
            .await
            .unwrap();
        f.blobs.get.armed.store(true, Ordering::SeqCst);
        let pending = tokio::spawn({
            let engine = f.engine.clone();
            let principal = f.principal.clone();
            let id = f.record.id.clone();
            async move { engine.read(&principal, &id).await }
        });
        f.blobs.get.wait().await;
        let active = f.metadata.lifecycle_view(&f.record.id).await.unwrap();
        assert!(active.pins.is_empty());
        assert_eq!(active.current.cursor, 1);
        retire(&f, recreate).await;
        let closed = f
            .metadata
            .retired_lifecycle_view(&f.record.id)
            .await
            .unwrap();
        assert!(closed.pins.is_empty());
        f.blobs.get.release.add_permits(1);
        let result = tokio::time::timeout(Duration::from_secs(5), pending)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(result, Err(Error::NotFound)),
            "recreate={recreate}: reader accepted retired records"
        );
        let closed = f
            .metadata
            .retired_lifecycle_view(&f.record.id)
            .await
            .unwrap();
        assert!(
            closed.pins.is_empty(),
            "reads create no durable protection state"
        );
        assert_eq!(closed.current.cursor, 1);
        assert_eq!(closed.current.wal.len(), 1);
        assert_eq!(f.blobs.gets.load(Ordering::SeqCst), 1);
        assert_eq!(f.blobs.puts.load(Ordering::SeqCst), 1);
    }
}
