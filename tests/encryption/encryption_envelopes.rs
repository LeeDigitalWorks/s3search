use async_trait::async_trait;
use bytes::Bytes;
use proptest::prelude::*;
use s3search::{
    Error, Result,
    crypto::*,
    model::{IndexId, MAX_BATCH_BYTES},
    storage::{BlobStore, ObjectStoreBlob},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
fn context() -> KeyContext {
    KeyContext {
        index: IndexId {
            tenant: "synthetic_crypto".into(),
            index: "index".into(),
        },
        object_key:
            "v1/tenants/synthetic_crypto/indexes/index/wal/11111111-1111-4111-8111-111111111111"
                .into(),
    }
}
fn development_keys() -> Arc<LocalKeyManager> {
    Arc::new(
        LocalKeyManager::new(
            "synthetic_crypto".into(),
            "dev:key:1".into(),
            SecretKey::new([41u8; 32]),
        )
        .unwrap(),
    )
}
struct CountedKeys {
    inner: Arc<LocalKeyManager>,
    generate: AtomicUsize,
    unwrap: AtomicUsize,
    outage: AtomicBool,
}
impl CountedKeys {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: development_keys(),
            generate: AtomicUsize::new(0),
            unwrap: AtomicUsize::new(0),
            outage: AtomicBool::new(false),
        })
    }
}
#[async_trait]
impl KeyManager for CountedKeys {
    async fn generate_data_key(&self, c: &KeyContext) -> Result<DataKey> {
        self.generate.fetch_add(1, Ordering::SeqCst);
        if self.outage.load(Ordering::SeqCst) {
            return Err(Error::Dependency("synthetic key outage".into()));
        }
        self.inner.generate_data_key(c).await
    }
    async fn unwrap_data_key(&self, c: &KeyContext, w: &WrappedKey) -> Result<SecretKey> {
        self.unwrap.fetch_add(1, Ordering::SeqCst);
        if self.outage.load(Ordering::SeqCst) {
            return Err(Error::Dependency("synthetic key outage".into()));
        }
        self.inner.unwrap_data_key(c, w).await
    }
}
#[tokio::test]
async fn plaintext_boundaries_roundtrip_independent_chunks_and_compression() {
    let codec = EnvelopeCodec::new(development_keys());
    for (name, size) in [
        ("empty", 0),
        ("one", 1),
        ("below_chunk", CHUNK_BYTES - 1),
        ("chunk", CHUNK_BYTES),
        ("above_chunk", CHUNK_BYTES + 1),
        ("below_object", MAX_BATCH_BYTES - 1),
        ("object", MAX_BATCH_BYTES),
    ] {
        let plain = vec![53u8; size];
        let encoded = codec.encrypt(&context(), &plain).await.unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(info.plaintext_bytes, size as u64, "{name}");
        assert_eq!(
            info.chunks.len(),
            size.div_ceil(CHUNK_BYTES).max(1),
            "{name}"
        );
        assert!(encoded.len() <= MAX_ENCRYPTED_BYTES, "{name}");
        assert_eq!(
            codec.decrypt(&context(), &encoded).await.unwrap().as_ref(),
            plain.as_slice(),
            "{name}"
        );
        if size >= CHUNK_BYTES {
            assert!(info.chunks[0].compressed, "{name}");
            if size % CHUNK_BYTES == 1 {
                assert!(
                    !info.chunks.last().unwrap().compressed,
                    "one-byte tail stays raw: {name}"
                );
            }
        }
    }
    assert!(matches!(
        codec
            .encrypt(&context(), &vec![0; MAX_BATCH_BYTES + 1])
            .await,
        Err(Error::Invalid(_))
    ));
}
#[tokio::test]
async fn incompressible_chunks_use_raw_and_new_objects_get_fresh_ciphertext() {
    use aes_gcm::aead::{OsRng, rand_core::RngCore};
    let mut plain = vec![0u8; 2 * CHUNK_BYTES];
    OsRng.try_fill_bytes(&mut plain).unwrap();
    let codec = EnvelopeCodec::new(development_keys());
    let first = codec.encrypt(&context(), &plain).await.unwrap();
    let second = codec.encrypt(&context(), &plain).await.unwrap();
    assert_ne!(first, second);
    let info = inspect_envelope(&first).unwrap();
    assert!(info.chunks.iter().all(|chunk| !chunk.compressed));
    assert_eq!(
        codec.decrypt(&context(), &first).await.unwrap().as_ref(),
        plain
    );
    let mut swapped = first.to_vec();
    let start = info.header_bytes as usize;
    let length = info.chunks[0].ciphertext_bytes as usize;
    let a = swapped[start..start + length].to_vec();
    let b = swapped[start + length..start + 2 * length].to_vec();
    swapped[start..start + length].copy_from_slice(&b);
    swapped[start + length..start + 2 * length].copy_from_slice(&a);
    assert!(inspect_envelope(&swapped).is_ok());
    assert!(matches!(
        codec.decrypt(&context(), &swapped).await,
        Err(Error::Corrupt(_))
    ));
}
#[tokio::test]
async fn malformed_structures_fail_before_key_manager_and_payload_authentication_fails_closed() {
    let keys = CountedKeys::new();
    let codec = EnvelopeCodec::new(keys.clone());
    let valid = codec
        .encrypt(&context(), b"private synthetic data")
        .await
        .unwrap();
    let header = inspect_envelope(&valid).unwrap().header_bytes as usize;
    let directory = header - 16;
    let mut cases: Vec<(String, Vec<u8>)> = Vec::new();
    for length in (0..64).chain([64, header - 1, header, valid.len() - 1]) {
        cases.push((format!("truncated_{length}"), valid[..length].to_vec()));
    }
    for (name, at, value) in [
        ("magic", 0, 0),
        ("version", 4, 3),
        ("algorithm", 8, 2),
        ("flags", 10, 1),
        ("reserved", 48, 1),
        ("directory_reserved", directory + 13, 1),
        ("codec", directory + 12, 2),
    ] {
        let mut bytes = valid.to_vec();
        bytes[at] = value;
        cases.push((name.into(), bytes));
    }
    for (name, at, value) in [
        ("header_overflow", 12, u32::MAX),
        ("chunk_size", 24, 1),
        ("chunk_count", 28, u32::MAX),
        ("offset", directory, 1),
        ("cipher_length", directory + 4, u32::MAX),
        ("plain_length", directory + 8, u32::MAX),
    ] {
        let mut bytes = valid.to_vec();
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        cases.push((name.into(), bytes));
    }
    let mut extra = valid.to_vec();
    extra.push(0);
    cases.push(("trailing_bytes".into(), extra));
    for (name, bytes) in cases {
        assert!(
            matches!(inspect_envelope(&bytes), Err(Error::Corrupt(_))),
            "{name}"
        );
        assert!(
            matches!(
                codec.decrypt(&context(), &bytes).await,
                Err(Error::Corrupt(_))
            ),
            "{name}"
        );
    }
    assert_eq!(keys.unwrap.load(Ordering::SeqCst), 0);
    for at in [32, 64 + "dev:key:1".len(), valid.len() - 1] {
        let mut bytes = valid.to_vec();
        bytes[at] ^= 1;
        assert!(
            inspect_envelope(&bytes).is_ok(),
            "authentication-only mutation at {at}"
        );
        assert!(
            matches!(
                codec.decrypt(&context(), &bytes).await,
                Err(Error::Corrupt(_))
            ),
            "mutation at {at}"
        );
    }
    assert_eq!(keys.unwrap.load(Ordering::SeqCst), 3);
}
#[tokio::test]
async fn scope_is_bound_before_unwrap_and_rotation_retains_old_key_reads() {
    let keys = CountedKeys::new();
    let codec = EnvelopeCodec::new(keys.clone());
    let old = codec
        .encrypt(&context(), b"synthetic old key")
        .await
        .unwrap();
    keys.inner
        .rotate("dev:key:2".into(), SecretKey::new([42u8; 32]))
        .await
        .unwrap();
    let new = codec
        .encrypt(&context(), b"synthetic new key")
        .await
        .unwrap();
    assert_eq!(inspect_envelope(&old).unwrap().key_id, "dev:key:1");
    assert_eq!(inspect_envelope(&new).unwrap().key_id, "dev:key:2");
    assert_eq!(
        codec.decrypt(&context(), &old).await.unwrap().as_ref(),
        b"synthetic old key"
    );
    assert_eq!(
        codec.decrypt(&context(), &new).await.unwrap().as_ref(),
        b"synthetic new key"
    );
    let unwraps = keys.unwrap.load(Ordering::SeqCst);
    for (name, mut wrong) in [
        ("tenant", context()),
        ("index", context()),
        ("object", context()),
    ] {
        match name {
            "tenant" => {
                wrong.index.tenant = "another_tenant".into();
                wrong.object_key = wrong
                    .object_key
                    .replace("synthetic_crypto", "another_tenant");
            }
            "index" => {
                wrong.index.index = "another_index".into();
                wrong.object_key = wrong
                    .object_key
                    .replace("/indexes/index/", "/indexes/another_index/");
            }
            _ => {
                wrong.object_key = wrong.object_key.replace(
                    "11111111-1111-4111-8111-111111111111",
                    "22222222-2222-4222-8222-222222222222",
                )
            }
        }
        assert!(
            matches!(codec.decrypt(&wrong, &old).await, Err(Error::Corrupt(_))),
            "{name}"
        );
    }
    assert_eq!(keys.unwrap.load(Ordering::SeqCst), unwraps);
    let missing = EnvelopeCodec::new(development_keys());
    assert!(matches!(
        missing.decrypt(&context(), &new).await,
        Err(Error::Dependency(_))
    ));
}
#[tokio::test]
async fn mandatory_mode_rejects_plaintext_and_key_outage_never_downgrades() {
    let plain_store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let reference = plain_store
        .put(
            &context().object_key,
            Bytes::from_static(b"synthetic legacy"),
        )
        .await
        .unwrap();
    // Obtain the real v1 object through an explicit local backend, not a fabricated decoder fixture.
    let backend = Arc::new(object_store::memory::InMemory::new());
    let plain_store = ObjectStoreBlob::new(backend.clone());
    let reference2 = plain_store
        .put(&reference.key, Bytes::from_static(b"synthetic plaintext"))
        .await
        .unwrap();
    use object_store::ObjectStoreExt;
    let encoded = backend
        .get(&object_store::path::Path::from(reference2.key))
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let keys = CountedKeys::new();
    let strict = EnvelopeCodec::new(keys.clone());
    assert!(matches!(
        strict.decrypt(&context(), &encoded).await,
        Err(Error::Corrupt(_))
    ));
    assert_eq!(keys.unwrap.load(Ordering::SeqCst), 0);
    let encrypted = strict
        .encrypt(&context(), b"synthetic encrypted")
        .await
        .unwrap();
    keys.outage.store(true, Ordering::SeqCst);
    assert!(matches!(
        strict.encrypt(&context(), b"must never be plaintext").await,
        Err(Error::Dependency(_))
    ));
    assert!(matches!(
        strict.decrypt(&context(), &encrypted).await,
        Err(Error::Dependency(_))
    ));
    let unwraps = keys.unwrap.load(Ordering::SeqCst);
    assert!(matches!(
        strict.decrypt(&context(), &encoded).await,
        Err(Error::Corrupt(_))
    ));
    assert_eq!(keys.unwrap.load(Ordering::SeqCst), unwraps);
}
struct BlockingKeys {
    entered: tokio::sync::Semaphore,
    release: tokio::sync::Semaphore,
    calls: AtomicUsize,
}
#[async_trait]
impl KeyManager for BlockingKeys {
    async fn generate_data_key(&self, _: &KeyContext) -> Result<DataKey> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.entered.add_permits(1);
        self.release.acquire().await.unwrap().forget();
        Err(Error::Dependency("synthetic blocked provider".into()))
    }
    async fn unwrap_data_key(&self, _: &KeyContext, _: &WrappedKey) -> Result<SecretKey> {
        Err(Error::Dependency("synthetic blocked provider".into()))
    }
}
#[tokio::test]
async fn encryption_admission_is_bounded_and_cancellation_releases_waiting_operation() {
    let keys = Arc::new(BlockingKeys {
        entered: tokio::sync::Semaphore::new(0),
        release: tokio::sync::Semaphore::new(0),
        calls: AtomicUsize::new(0),
    });
    let codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let mut tasks = Vec::new();
    for _ in 0..16 {
        let codec = codec.clone();
        tasks.push(tokio::spawn(async move {
            codec.encrypt(&context(), b"bounded").await
        }));
    }
    keys.entered.acquire_many(16).await.unwrap().forget();
    assert!(matches!(
        codec.encrypt(&context(), b"overflow").await,
        Err(Error::Capacity(_))
    ));
    assert_eq!(keys.calls.load(Ordering::SeqCst), 16);
    tasks[0].abort();
    assert!(tasks.remove(0).await.unwrap_err().is_cancelled());
    let c = codec.clone();
    let replacement = tokio::spawn(async move { c.encrypt(&context(), b"replacement").await });
    keys.entered.acquire().await.unwrap().forget();
    assert_eq!(keys.calls.load(Ordering::SeqCst), 17);
    replacement.abort();
    let _ = replacement.await;
    for task in tasks {
        task.abort();
        let _ = task.await;
    }
}
#[tokio::test(start_paused = true)]
async fn key_call_deadline_is_bounded_and_does_not_fallback() {
    let keys = Arc::new(BlockingKeys {
        entered: tokio::sync::Semaphore::new(0),
        release: tokio::sync::Semaphore::new(0),
        calls: AtomicUsize::new(0),
    });
    let codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let c = codec.clone();
    let task = tokio::spawn(async move { c.encrypt(&context(), b"deadline").await });
    keys.entered.acquire().await.unwrap().forget();
    tokio::time::advance(std::time::Duration::from_secs(2)).await;
    assert!(
        matches!(task.await.unwrap(),Err(Error::Dependency(message)) if message=="key manager deadline exceeded")
    );
    assert_eq!(keys.calls.load(Ordering::SeqCst), 1);
}
proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn arbitrary_envelope_parser_never_panics(bytes in prop::collection::vec(any::<u8>(),0..131072)) {
        let _=inspect_envelope(&bytes);
    }
}

struct DescriptorKeys {
    key_id: String,
    wrapped_bytes: usize,
}
#[async_trait]
impl KeyManager for DescriptorKeys {
    async fn generate_data_key(&self, _: &KeyContext) -> Result<DataKey> {
        Ok(DataKey {
            plaintext: SecretKey::new([7u8; 32]),
            wrapped: WrappedKey {
                key_id: self.key_id.clone(),
                bytes: vec![9; self.wrapped_bytes],
            },
        })
    }
    async fn unwrap_data_key(&self, _: &KeyContext, _: &WrappedKey) -> Result<SecretKey> {
        Ok(SecretKey::new([7u8; 32]))
    }
}
#[tokio::test]
async fn wrapped_key_descriptor_limits_and_largest_incompressible_envelope() {
    for (name, key_len, wrapped_len, valid) in [
        ("empty_key", 0, 60, false),
        ("key_at", 128, 60, true),
        ("key_above", 129, 60, false),
        ("empty_wrap", 9, 0, false),
        ("wrap_one", 9, 1, true),
        ("wrap_at", 9, 6144, true),
        ("wrap_above", 9, 6145, false),
    ] {
        let codec = EnvelopeCodec::new(Arc::new(DescriptorKeys {
            key_id: "k".repeat(key_len),
            wrapped_bytes: wrapped_len,
        }));
        let result = codec.encrypt(&context(), b"synthetic").await;
        if valid {
            let encoded = result.unwrap();
            assert_eq!(
                codec.decrypt(&context(), &encoded).await.unwrap().as_ref(),
                b"synthetic",
                "{name}"
            );
        } else {
            assert!(matches!(result, Err(Error::Corrupt(_))), "{name}");
        }
    }
    use aes_gcm::aead::{OsRng, rand_core::RngCore};
    let mut plain = vec![0; MAX_BATCH_BYTES];
    OsRng.try_fill_bytes(&mut plain).unwrap();
    let codec = EnvelopeCodec::new(Arc::new(DescriptorKeys {
        key_id: "k".repeat(128),
        wrapped_bytes: 6144,
    }));
    let encrypted = codec.encrypt(&context(), &plain).await.unwrap();
    assert!(encrypted.len() <= MAX_ENCRYPTED_BYTES);
    assert_eq!(inspect_envelope(&encrypted).unwrap().chunks.len(), 16);
    assert_eq!(
        codec
            .decrypt(&context(), &encrypted)
            .await
            .unwrap()
            .as_ref(),
        plain.as_slice()
    );
}

fn golden_envelope() -> &'static Bytes {
    static GOLDEN: std::sync::OnceLock<Bytes> = std::sync::OnceLock::new();
    GOLDEN.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                EnvelopeCodec::new(development_keys())
                    .encrypt(&context(), b"synthetic golden envelope")
                    .await
                    .unwrap()
            })
    })
}
proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    #[test]
    fn mutated_valid_envelope_header_and_payload_parser_never_panics(position in 0usize..256, value in any::<u8>(), cut in 0usize..256) {
        let mut encoded=golden_envelope().to_vec();
        let index=position % encoded.len();encoded[index]=value;
        if cut<encoded.len() {encoded.truncate(cut);}
        let _=inspect_envelope(&encoded);
    }
}

#[tokio::test]
async fn encrypted_engine_checkpoint_rotation_and_exact_physical_quota_pipeline() {
    use futures::TryStreamExt;
    use object_store::{ObjectStore, ObjectStoreExt, path::Path};
    use s3search::{
        engine::{Engine, Principal},
        metadata::{Metadata, memory::MemoryMetadata},
        model::{Document, IndexSchema, Metric, Mutation},
        policy::{memory::MemoryPolicy, *},
    };
    let policy = Arc::new(MemoryPolicy::new());
    let tier = TierRef {
        tenant: None,
        id: "synthetic_crypto".into(),
        version: 1,
    };
    let change = |id: &str| AdminChange {
        operation_id: id.into(),
        actor: AdminActor {
            id: "synthetic_admin".into(),
            tenant: None,
        },
        reason: "synthetic encrypted integration".into(),
    };
    policy
        .publish_tier(
            &change("tier"),
            &TierDefinition {
                tier: tier.clone(),
                limits: Limits::development(),
            },
        )
        .await
        .unwrap();
    policy
        .set_policy(
            &change("policy"),
            "synthetic_crypto",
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
    let metadata = Arc::new(MemoryMetadata::new().with_quota_policy(policy));
    let backend = Arc::new(object_store::memory::InMemory::new());
    let provider = development_keys();
    let codec = Arc::new(EnvelopeCodec::new(provider.clone()));
    let store = Arc::new(ObjectStoreBlob::new(backend.clone()).with_encryption(codec));
    let engine = Engine::new(metadata.clone(), store);
    let id = context().index;
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(
            &principal,
            &id,
            &IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Euclidean,
            },
        )
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "encrypted_writer")
        .await
        .unwrap();
    let upsert = |key: &str, vector: Vec<f32>, text: &str| Mutation::Upsert {
        document: Document {
            key: key.into(),
            vector,
            metadata: Default::default(),
            text: Some(text.into()),
        },
    };
    let commit = engine
        .apply(
            &principal,
            &id,
            &writer,
            "base",
            vec![
                upsert("blue", vec![1., 0.], "synthetic blue journal"),
                upsert("red", vec![0., 1.], "synthetic red journal"),
            ],
        )
        .await
        .unwrap();
    let wal = metadata.snapshot(&id).await.unwrap().wal[0].object.clone();
    let before = metadata.quota_usage(&id.tenant).await.unwrap();
    provider
        .rotate("dev:key:2".into(), SecretKey::new([42u8; 32]))
        .await
        .unwrap();
    let checkpoint = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    assert_eq!(checkpoint.indexed_through, commit.last_sequence);
    let fresh_store = Arc::new(
        ObjectStoreBlob::new(backend.clone())
            .with_encryption(Arc::new(EnvelopeCodec::new(provider))),
    );
    let fresh = Engine::new(metadata.clone(), fresh_store);
    assert_eq!(fresh.read(&principal, &id).await.unwrap().records.len(), 2);
    assert_eq!(
        fresh
            .search(&principal, &id, &[1., 0.], 1, None)
            .await
            .unwrap()
            .hits[0]
            .key,
        "blue"
    );
    assert_eq!(
        fresh
            .lexical_search(&principal, &id, "blue", 1, None)
            .await
            .unwrap()
            .hits[0]
            .key,
        "blue"
    );
    let prefix = Path::from(format!("v1/tenants/{}/indexes/{}/", id.tenant, id.index));
    let objects: Vec<_> = backend.list(Some(&prefix)).try_collect().await.unwrap();
    assert!(
        objects.len() >= 5,
        "WAL, manifest, records and native index chunks"
    );
    let mut physical = 0u64;
    let mut derived = 0u64;
    for object in objects {
        let encoded = backend
            .get(&object.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let info = inspect_envelope(&encoded).unwrap();
        assert_eq!(info.index, id);
        assert_eq!(info.object_key, object.location.as_ref());
        assert!(
            !encoded
                .windows(b"synthetic blue journal".len())
                .any(|w| w == b"synthetic blue journal")
        );
        physical += encoded.len() as u64;
        if object.location.as_ref() == wal.key {
            assert_eq!(info.key_id, "dev:key:1");
            assert_eq!(encoded.len() as u64, wal.bytes);
        } else {
            assert_eq!(info.key_id, "dev:key:2");
            derived += encoded.len() as u64;
        }
    }
    let usage = metadata.quota_usage(&id.tenant).await.unwrap();
    assert_eq!(usage.reserved_physical_bytes, physical);
    assert_eq!(usage.maintenance_reserved_physical_bytes, derived);
    assert_eq!(
        usage.reserved_physical_bytes - before.reserved_physical_bytes,
        derived
    );
    assert_eq!(
        (usage.live_records, usage.logical_bytes),
        (before.live_records, before.logical_bytes)
    );
}
