use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
    path::Path,
};
use s3search::{
    Error, Result,
    crypto::*,
    metadata::{Metadata, memory::MemoryMetadata},
    model::*,
    policy::{memory::MemoryPolicy, *},
    quota::{ReservedBlobStore, UploadClass},
    storage::{BlobStore, ObjectStoreBlob, PreparedBlob},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
const TENANT: &str = "synthetic_encryption";
fn id() -> IndexId {
    IndexId {
        tenant: TENANT.into(),
        index: "index".into(),
    }
}
fn key() -> String {
    format!("v1/tenants/{TENANT}/indexes/index/wal/11111111-1111-4111-8111-111111111111")
}
struct CountedKeys {
    inner: LocalKeyManager,
    generate: AtomicUsize,
}
impl CountedKeys {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: LocalKeyManager::new(
                TENANT.into(),
                "synthetic:k1".into(),
                SecretKey::new([41; 32]),
            )
            .unwrap(),
            generate: AtomicUsize::new(0),
        })
    }
}
#[async_trait]
impl KeyManager for CountedKeys {
    async fn generate_data_key(&self, c: &KeyContext) -> Result<DataKey> {
        self.generate.fetch_add(1, Ordering::SeqCst);
        self.inner.generate_data_key(c).await
    }
    async fn unwrap_data_key(&self, c: &KeyContext, w: &WrappedKey) -> Result<SecretKey> {
        self.inner.unwrap_data_key(c, w).await
    }
}
struct CountedBackend {
    inner: InMemory,
    puts: AtomicUsize,
    quota: Option<Arc<MemoryMetadata>>,
}
impl std::fmt::Debug for CountedBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SyntheticCountedBackend")
    }
}
impl std::fmt::Display for CountedBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("synthetic memory backend")
    }
}
impl CountedBackend {
    fn new(quota: Option<Arc<MemoryMetadata>>) -> Arc<Self> {
        Arc::new(Self {
            inner: InMemory::new(),
            puts: AtomicUsize::new(0),
            quota,
        })
    }
}
#[async_trait]
impl ObjectStore for CountedBackend {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if let Some(metadata) = &self.quota {
            let usage = metadata.quota_usage(TENANT).await.unwrap();
            assert!(
                usage.reserved_physical_bytes >= payload.content_length() as u64,
                "backend PUT must follow exact physical reservation"
            );
        }
        self.puts.fetch_add(1, Ordering::SeqCst);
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
        self.inner.get_opts(location, opts).await
    }
    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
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
fn encrypted(backend: Arc<CountedBackend>, keys: Arc<CountedKeys>) -> Arc<ObjectStoreBlob> {
    Arc::new(ObjectStoreBlob::new(backend).with_encryption(Arc::new(EnvelopeCodec::new(keys))))
}
async fn metadata(max_physical: u64) -> Arc<MemoryMetadata> {
    let policy = Arc::new(MemoryPolicy::new());
    let mut limits = Limits::development();
    limits.quotas.max_reserved_physical_bytes = max_physical;
    let tier = TierRef {
        tenant: None,
        id: "synthetic".into(),
        version: 1,
    };
    let change = |name: &str| AdminChange {
        operation_id: name.into(),
        actor: AdminActor {
            id: "synthetic_admin".into(),
            tenant: None,
        },
        reason: "synthetic encrypted accounting".into(),
    };
    policy
        .publish_tier(
            &change("tier"),
            &TierDefinition {
                tier: tier.clone(),
                limits,
            },
        )
        .await
        .unwrap();
    policy
        .set_policy(
            &change("policy"),
            TENANT,
            0,
            &TenantPolicy {
                tier,
                status: TenantStatus::Active,
                override_limits: None,
                revoked_access_keys: vec![],
            },
        )
        .await
        .unwrap();
    let metadata = Arc::new(
        MemoryMetadata::new()
            .with_quota_policy(policy)
            .with_encryption_required(true),
    );
    metadata
        .create_index(
            &id(),
            &IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Euclidean,
            },
        )
        .await
        .unwrap();
    metadata
}
#[tokio::test]
async fn preparation_yields_exact_cipher_reference_without_put_and_retries_reuse_cipher() {
    let keys = CountedKeys::new();
    let backend = CountedBackend::new(None);
    let blob = encrypted(backend.clone(), keys.clone());
    let payload = Bytes::from_static(b"synthetic payload");
    let prepared = blob.prepare_put(&key(), payload.clone()).await.unwrap();
    let expected = prepared.reference().clone();
    assert_eq!(backend.puts.load(Ordering::SeqCst), 0);
    assert_eq!(keys.generate.load(Ordering::SeqCst), 1);
    let actual = blob.put_prepared(prepared).await.unwrap();
    assert_eq!(actual, expected);
    let raw = backend
        .get(&Path::from(key()))
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(raw.len() as u64, actual.bytes);
    assert!(raw.starts_with(b"S3SE"));
    assert_eq!(
        actual.sha256,
        s3v_format::encode_hex_lower(&sha2::Sha256::digest(&raw))
    );
    let object_key = key();
    let (one, two) = tokio::join!(
        blob.put(&object_key, payload.clone()),
        blob.put(&object_key, payload.clone())
    );
    assert_eq!(one.unwrap(), actual);
    assert_eq!(two.unwrap(), actual);
    assert_eq!(
        keys.generate.load(Ordering::SeqCst),
        1,
        "same adapter existing-object retries must not generate new randomized ciphertext"
    );
    assert_eq!(
        backend.puts.load(Ordering::SeqCst),
        1,
        "identical retries must not PUT again"
    );
    assert_eq!(blob.get(&actual).await.unwrap(), payload);
    assert!(matches!(
        blob.put(&key(), Bytes::from_static(b"changed")).await,
        Err(Error::IdempotencyConflict)
    ));
    assert_eq!(backend.puts.load(Ordering::SeqCst), 1);
}
#[tokio::test]
async fn fresh_concurrent_puts_share_one_key_generation_and_one_backend_put() {
    let keys = CountedKeys::new();
    let backend = CountedBackend::new(None);
    let blob = encrypted(backend.clone(), keys.clone());
    let object_key = key();
    let (one, two) = tokio::join!(
        blob.put(&object_key, Bytes::from_static(b"synthetic")),
        blob.put(&object_key, Bytes::from_static(b"synthetic"))
    );
    assert_eq!(one.unwrap(), two.unwrap());
    assert_eq!(keys.generate.load(Ordering::SeqCst), 1);
    assert_eq!(backend.puts.load(Ordering::SeqCst), 1);
}
struct Legacy {
    inner: ObjectStoreBlob,
    puts: AtomicUsize,
}
#[async_trait]
impl BlobStore for Legacy {
    async fn put(&self, key: &str, payload: Bytes) -> Result<ObjectRef> {
        self.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.put(key, payload).await
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.inner.get(reference).await
    }
}
#[tokio::test]
async fn prepared_owner_and_default_legacy_fallback_reject_cipher_before_put() {
    let keys = CountedKeys::new();
    let backend = CountedBackend::new(None);
    let owner = encrypted(backend.clone(), keys.clone());
    let other = encrypted(backend.clone(), keys);
    let prepared = owner
        .prepare_put(&key(), Bytes::from_static(b"synthetic"))
        .await
        .unwrap();
    assert!(matches!(
        other.put_prepared(prepared).await,
        Err(Error::Invalid(_))
    ));
    assert_eq!(backend.puts.load(Ordering::SeqCst), 0);
    let legacy = Legacy {
        inner: ObjectStoreBlob::new(backend.clone()),
        puts: AtomicUsize::new(0),
    };
    let prepared = owner
        .prepare_put(&key(), Bytes::from_static(b"synthetic"))
        .await
        .unwrap();
    assert!(matches!(
        legacy.put_prepared(prepared).await,
        Err(Error::Invalid(_))
    ));
    assert_eq!(legacy.puts.load(Ordering::SeqCst), 0);
    let prepared = legacy
        .prepare_put(&key(), Bytes::from_static(b"synthetic"))
        .await
        .unwrap();
    let expected = prepared.reference().clone();
    assert_eq!(legacy.put_prepared(prepared).await.unwrap(), expected);
    assert_eq!(legacy.puts.load(Ordering::SeqCst), 1);
}
#[tokio::test]
async fn quota_charges_ciphertext_including_overhead_and_denies_before_backend_put() {
    let payload = Bytes::from_static(b"synthetic physical accounting");
    // A single short object remains raw: all cipher overhead must be charged.
    let legacy_bytes = payload.len() as u64 + 16;
    let probe = encrypted(CountedBackend::new(None), CountedKeys::new());
    let prepared = probe.prepare_put(&key(), payload.clone()).await.unwrap();
    let cipher_bytes = prepared.reference().bytes;
    drop(prepared);
    assert!(cipher_bytes > legacy_bytes);
    for (name, limit, accepted) in [
        ("old_v1_prediction", legacy_bytes, false),
        ("one_below_cipher", cipher_bytes - 1, false),
        ("exact_cipher", cipher_bytes, true),
        ("one_above_cipher", cipher_bytes + 1, true),
    ] {
        let metadata = metadata(limit).await;
        let backend = CountedBackend::new(Some(metadata.clone()));
        let blob = encrypted(backend.clone(), CountedKeys::new());
        let reserved =
            ReservedBlobStore::new(blob.clone(), metadata.clone(), id(), UploadClass::Write);
        let result = reserved.put(&key(), payload.clone()).await;
        if accepted {
            let reference = result.unwrap();
            assert_eq!(reference.bytes, cipher_bytes, "{name}");
            assert_eq!(
                metadata
                    .quota_usage(TENANT)
                    .await
                    .unwrap()
                    .reserved_physical_bytes,
                reference.bytes,
                "{name}"
            );
            assert_eq!(backend.puts.load(Ordering::SeqCst), 1);
            assert_eq!(blob.get(&reference).await.unwrap(), payload);
            assert_eq!(
                reserved.put(&key(), payload.clone()).await.unwrap(),
                reference
            );
            assert_eq!(
                metadata
                    .quota_usage(TENANT)
                    .await
                    .unwrap()
                    .reserved_physical_bytes,
                reference.bytes,
                "retry must charge exact original cipher once"
            );
            assert_eq!(backend.puts.load(Ordering::SeqCst), 1);
        } else {
            assert!(matches!(result, Err(Error::QuotaExceeded(_))), "{name}");
            assert_eq!(backend.puts.load(Ordering::SeqCst), 0);
            assert_eq!(
                metadata
                    .quota_usage(TENANT)
                    .await
                    .unwrap()
                    .reserved_physical_bytes,
                0
            );
        }
    }
}
use sha2::Digest;

// Fault injection is after the adapter confirms PUT, before its caller sees the
// acknowledgment. It models an ambiguous caller outcome, not a wire timeout.
struct LostAcknowledgment {
    inner: Arc<ObjectStoreBlob>,
    first: AtomicBool,
}
#[async_trait]
impl BlobStore for LostAcknowledgment {
    async fn put(&self, key: &str, payload: Bytes) -> Result<ObjectRef> {
        let prepared = self.prepare_put(key, payload).await?;
        self.put_prepared(prepared).await
    }
    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        self.inner.prepare_put(key, payload).await
    }
    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        let reference = self.inner.put_prepared(prepared).await?;
        if self.first.swap(false, Ordering::SeqCst) {
            return Err(Error::UnknownOutcome);
        }
        Ok(reference)
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.inner.get(reference).await
    }
}
#[tokio::test]
async fn lost_acknowledgment_retry_preserves_cipher_and_single_physical_charge() {
    let metadata = metadata(100_000).await;
    let backend = CountedBackend::new(Some(metadata.clone()));
    let keys = CountedKeys::new();
    let blob = encrypted(backend.clone(), keys.clone());
    let fault = Arc::new(LostAcknowledgment {
        inner: blob,
        first: AtomicBool::new(true),
    });
    let reserved = ReservedBlobStore::new(fault, metadata.clone(), id(), UploadClass::Write);
    let payload = Bytes::from_static(b"synthetic lost acknowledgment");
    assert!(matches!(
        reserved.put(&key(), payload.clone()).await,
        Err(Error::UnknownOutcome)
    ));
    let committed_raw = backend
        .get(&Path::from(key()))
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let charge = metadata
        .quota_usage(TENANT)
        .await
        .unwrap()
        .reserved_physical_bytes;
    assert_eq!(charge, committed_raw.len() as u64);
    let reference = reserved.put(&key(), payload.clone()).await.unwrap();
    assert_eq!(reference.bytes, charge);
    assert_eq!(
        reference.sha256,
        s3v_format::encode_hex_lower(&sha2::Sha256::digest(&committed_raw))
    );
    assert_eq!(reserved.get(&reference).await.unwrap(), payload);
    assert_eq!(
        metadata
            .quota_usage(TENANT)
            .await
            .unwrap()
            .reserved_physical_bytes,
        charge
    );
    assert_eq!(keys.generate.load(Ordering::SeqCst), 1);
    assert_eq!(backend.puts.load(Ordering::SeqCst), 1);
}
