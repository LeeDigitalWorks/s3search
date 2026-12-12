use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
    path::Path,
};
use s3search::{
    Error,
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    model::IndexId,
    storage::{BlobStore, ObjectStoreBlob},
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct Counters {
    gets: AtomicUsize,
    puts: AtomicUsize,
    stalled: AtomicUsize,
}
struct Backend {
    inner: Arc<InMemory>,
    counts: Arc<Counters>,
}
impl std::fmt::Debug for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SyntheticCiphertextReadBackend")
    }
}
impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("synthetic ciphertext read backend")
    }
}
impl Backend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            counts: Arc::new(Counters {
                gets: AtomicUsize::new(0),
                puts: AtomicUsize::new(0),
                stalled: AtomicUsize::new(0),
            }),
        })
    }
}
#[async_trait]
impl ObjectStore for Backend {
    async fn put_opts(
        &self,
        p: &Path,
        b: PutPayload,
        o: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.put_opts(p, b, o).await
    }
    async fn put_multipart_opts(
        &self,
        p: &Path,
        o: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(p, o).await
    }
    async fn get_opts(&self, p: &Path, o: GetOptions) -> object_store::Result<GetResult> {
        self.counts.gets.fetch_add(1, Ordering::SeqCst);
        if self.counts.stalled.load(Ordering::SeqCst) != 0 {
            return std::future::pending().await;
        }
        self.inner.get_opts(p, o).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(paths)
    }
    fn list(&self, p: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(p)
    }
    async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(p).await
    }
    async fn copy_opts(&self, a: &Path, b: &Path, o: CopyOptions) -> object_store::Result<()> {
        self.inner.copy_opts(a, b, o).await
    }
}

fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "read".into(),
    }
}
fn key() -> String {
    "v1/tenants/synthetic/indexes/read/checkpoints/11111111-1111-4111-8111-111111111111/records/0"
        .into()
}
fn store(backend: Arc<Backend>) -> ObjectStoreBlob {
    ObjectStoreBlob::new(backend).with_encryption(Arc::new(EnvelopeCodec::new(Arc::new(
        LocalKeyManager::new("synthetic".into(), "key:1".into(), SecretKey::new([7; 32])).unwrap(),
    ))))
}
#[tokio::test]
async fn scoped_original_ciphertext_read_is_readonly_and_exact() {
    let backend = Backend::new();
    let store = store(backend.clone());
    let object = store
        .put(&key(), Bytes::from_static(b"original opaque payload"))
        .await
        .unwrap();
    let original = backend
        .inner
        .get(&Path::from(object.key.clone()))
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let before_gets = backend.counts.gets.load(Ordering::SeqCst);
    let before_puts = backend.counts.puts.load(Ordering::SeqCst);
    assert_eq!(
        store
            .read_encrypted_ciphertext(&id(), &object)
            .await
            .unwrap(),
        original
    );
    assert_eq!(backend.counts.gets.load(Ordering::SeqCst) - before_gets, 1);
    assert_eq!(backend.counts.puts.load(Ordering::SeqCst), before_puts);
    assert_eq!(
        store.get(&object).await.unwrap(),
        Bytes::from_static(b"original opaque payload"),
        "existing decodedget preserved"
    );
}
#[tokio::test]
async fn invalid_scope_and_reference_fail_before_backend() {
    for name in ["foreign_index", "traversal", "oversize", "digest"] {
        let backend = Backend::new();
        let store = store(backend.clone());
        let object = store
            .put(&key(), Bytes::from_static(b"original"))
            .await
            .unwrap();
        let mut target = id();
        let mut reference = object.clone();
        match name {
            "foreign_index" => target.index = "foreign".into(),
            "traversal" => reference.key = reference.key.replace("/records/0", "/records/../0"),
            "oversize" => reference.bytes = s3search::storage::MAX_OBJECT_BYTES as u64 + 1,
            _ => reference.sha256 = "bad".into(),
        }
        let before = backend.counts.gets.load(Ordering::SeqCst);
        let result = store.read_encrypted_ciphertext(&target, &reference).await;
        assert!(
            if name == "foreign_index" {
                matches!(result, Err(Error::Unauthorized))
            } else {
                matches!(result, Err(Error::Invalid(_)))
            },
            "{name}"
        );
        assert_eq!(backend.counts.gets.load(Ordering::SeqCst), before, "{name}");
    }
}
#[tokio::test]
async fn missing_tamper_and_legacy_reject_without_writes() {
    for name in ["missing", "tamper", "legacy"] {
        let backend = Backend::new();
        let store = if name == "legacy" {
            ObjectStoreBlob::new(backend.clone())
        } else {
            store(backend.clone())
        };
        let object = store
            .put(&key(), Bytes::from_static(b"original"))
            .await
            .unwrap();
        let path = Path::from(object.key.clone());
        if name == "missing" {
            backend.inner.delete(&path).await.unwrap();
        }
        if name == "tamper" {
            backend
                .inner
                .put(&path, Bytes::from_static(b"changed").into())
                .await
                .unwrap();
        }
        let before = backend.counts.puts.load(Ordering::SeqCst);
        assert!(
            matches!(
                store.read_encrypted_ciphertext(&id(), &object).await,
                Err(Error::Corrupt(_))
            ),
            "{name}"
        );
        assert_eq!(backend.counts.puts.load(Ordering::SeqCst), before, "{name}");
    }
}
#[tokio::test]
async fn stalled_read_is_bounded_without_mutation() {
    let backend = Backend::new();
    let store = store(backend.clone());
    let object = store
        .put(&key(), Bytes::from_static(b"original"))
        .await
        .unwrap();
    backend.counts.stalled.store(1, Ordering::SeqCst);
    let before = backend.counts.puts.load(Ordering::SeqCst);
    tokio::time::pause();
    assert!(
        matches!(store.read_encrypted_ciphertext(&id(),&object).await,Err(Error::Dependency(reason)) if reason=="encrypted ciphertext read deadline exceeded")
    );
    assert_eq!(backend.counts.puts.load(Ordering::SeqCst), before);
}
