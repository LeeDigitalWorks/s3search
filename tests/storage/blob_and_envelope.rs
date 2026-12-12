use bytes::Bytes;
use object_store::{
    ObjectStore, ObjectStoreExt, local::LocalFileSystem, memory::InMemory, path::Path,
};
use proptest::prelude::*;
use s3search::{
    Error,
    model::{IndexId, MAX_BATCH_BYTES, ObjectRef},
    storage::{
        BlobStore, MAX_OBJECT_BYTES, ObjectStoreBlob, checksum, decode_envelope, encode_envelope,
    },
};
use std::sync::Arc;

fn deletion_index() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "deletion".into(),
    }
}

#[tokio::test]
async fn scoped_immutable_deletion_is_idempotent_and_preserves_other_objects() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let uuid = uuid::Uuid::new_v4();
    let prefix = "v1/tenants/synthetic/indexes/deletion";
    let untouched = store
        .put("unrelated/object", Bytes::from_static(b"retained"))
        .await
        .unwrap();
    for suffix in [
        format!("wal/{uuid}"),
        format!("checkpoints/{uuid}/manifest"),
        format!("checkpoints/{uuid}/records/0"),
        format!("checkpoints/{uuid}/packed-records/0"),
        format!("checkpoints/{uuid}/compact-centroids/0/0"),
        format!("checkpoints/{uuid}/centroid-rerank/0/0"),
        format!("checkpoints/{uuid}/candidate-bundles/0"),
        format!("checkpoints/{uuid}/text/0/0"),
    ] {
        let key = format!("{prefix}/{suffix}");
        let reference = store
            .put(&key, Bytes::from_static(b"synthetic retired data"))
            .await
            .unwrap();
        store.delete(&deletion_index(), &reference).await.unwrap();
        store.delete(&deletion_index(), &reference).await.unwrap();
        assert!(matches!(
            backend.get(&Path::from(key)).await,
            Err(object_store::Error::NotFound { .. })
        ));
    }
    assert_eq!(store.get(&untouched).await.unwrap(), b"retained".as_slice());
}

#[tokio::test]
async fn deletion_rejects_scope_path_and_identity_mismatches_without_removal() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let uuid = uuid::Uuid::new_v4();
    let key = format!("v1/tenants/synthetic/indexes/deletion/checkpoints/{uuid}/manifest");
    let reference = store
        .put(&key, Bytes::from_static(b"retired"))
        .await
        .unwrap();
    for case in [
        "tenant",
        "index",
        "arbitrary",
        "traversal",
        "non_uuid",
        "leading_zero",
        "page_limit",
        "packed_page_limit",
        "packed_centroid_limit",
        "packed_centroid_page_limit",
        "hash",
        "length",
    ] {
        let mut bad = reference.clone();
        match case {
            "tenant" => bad.key = bad.key.replace("/synthetic/", "/other/"),
            "index" => bad.key = bad.key.replace("/deletion/", "/other/"),
            "arbitrary" => bad.key = "unrelated/object".into(),
            "traversal" => {
                bad.key =
                    format!("v1/tenants/synthetic/indexes/deletion/checkpoints/{uuid}/../manifest")
            }
            "non_uuid" => bad.key = bad.key.replace(&uuid.to_string(), "not_uuid"),
            "leading_zero" => bad.key = bad.key.replace("/manifest", "/records/00"),
            "page_limit" => bad.key = bad.key.replace("/manifest", "/records/32"),
            "packed_page_limit" => bad.key = bad.key.replace("/manifest", "/packed-records/65536"),
            "packed_centroid_limit" => {
                bad.key = bad.key.replace("/manifest", "/packed-centroids/64/0")
            }
            "packed_centroid_page_limit" => {
                bad.key = bad.key.replace("/manifest", "/packed-centroids/0/896")
            }
            "hash" => bad.sha256 = "0".repeat(64),
            "length" => bad.bytes += 1,
            _ => unreachable!(),
        }
        let result = store.delete(&deletion_index(), &bad).await;
        let category_valid = if matches!(case, "hash" | "length") {
            matches!(result, Err(Error::Corrupt(_)))
        } else if matches!(case, "tenant" | "index" | "arbitrary") {
            matches!(result, Err(Error::Unauthorized))
        } else {
            matches!(result, Err(Error::Invalid(_)))
        };
        assert!(category_valid, "{case}: {result:?}");
        assert_eq!(
            store.get(&reference).await.unwrap(),
            b"retired".as_slice(),
            "{case}"
        );
    }
    let invalid = Bytes::from_static(b"S3SW\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    backend
        .put(&Path::from(key), invalid.clone().into())
        .await
        .unwrap();
    let corrupt = ObjectRef {
        sha256: checksum(&invalid),
        bytes: invalid.len() as u64,
        ..reference
    };
    assert!(matches!(
        store.delete(&deletion_index(), &corrupt).await,
        Err(Error::Corrupt(_))
    ));
    assert_eq!(
        backend
            .get(&Path::from(corrupt.key))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap(),
        invalid
    );
}

#[tokio::test]
async fn roundtrip_and_idempotent_put_are_immutable() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    for (name, payload) in [
        ("empty", Bytes::new()),
        ("normal", Bytes::from_static(b"synthetic")),
        ("limit", Bytes::from(vec![1; MAX_BATCH_BYTES])),
    ] {
        let reference = store.put(name, payload.clone()).await.unwrap();
        assert_eq!(store.get(&reference).await.unwrap(), payload, "{name}");
        assert_eq!(
            store.put(name, payload.clone()).await.unwrap(),
            reference,
            "{name}"
        );
        assert!(
            matches!(
                store.put(name, Bytes::from_static(b"different")).await,
                Err(Error::IdempotencyConflict)
            ),
            "{name}"
        );
        assert_eq!(
            store.get(&reference).await.unwrap(),
            payload,
            "{name} overwritten"
        );
    }
}

#[tokio::test]
async fn local_files_survive_adapter_restart() {
    let directory = tempfile::tempdir().unwrap();
    let reference = {
        let store = ObjectStoreBlob::local(directory.path()).unwrap();
        store
            .put("wal/synthetic", Bytes::from_static(b"survives restart"))
            .await
            .unwrap()
    };
    let store = ObjectStoreBlob::local(directory.path()).unwrap();
    assert_eq!(
        store.get(&reference).await.unwrap(),
        b"survives restart".as_slice()
    );
}

#[tokio::test]
async fn local_filesystem_probe_rejects_cas_and_cleans_the_winner() {
    use futures::TryStreamExt;

    let directory = tempfile::tempdir().unwrap();
    let backend = Arc::new(LocalFileSystem::new_with_prefix(directory.path()).unwrap());
    let metadata = s3search::metadata::object::ObjectMetadata::new(
        backend.clone(),
        "filesystem-conditional-probe",
        None,
    )
    .unwrap();
    let error = metadata.verify_provider("synthetic").await.unwrap_err();
    assert!(
        matches!(
            error,
            Error::ObjectStorage {
                category: "conditional write unavailable",
                ..
            }
        ),
        "filesystem must not be accepted without CAS support: {error}"
    );
    let remaining = backend
        .list(None)
        .try_collect::<Vec<_>>()
        .await
        .expect("the isolated temporary prefix must remain readable");
    assert!(
        remaining.is_empty(),
        "unsupported CAS must not leave probe objects behind"
    );
    println!(
        "LOCAL_FILESYSTEM_CONDITIONAL_PROBE capability=cas-unavailable cleanup=complete objects_remaining=0"
    );
}

#[tokio::test]
async fn missing_corrupt_and_oversized_objects_fail_closed() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let reference = store
        .put("wal/missing", Bytes::from_static(b"correct"))
        .await
        .unwrap();
    backend.delete(&Path::from("wal/missing")).await.unwrap();
    assert!(matches!(
        store.get(&reference).await,
        Err(Error::Corrupt(_))
    ));
    let reference = store
        .put("wal/corrupt", Bytes::from_static(b"correct"))
        .await
        .unwrap();
    backend
        .put(
            &Path::from("wal/corrupt"),
            Bytes::from_static(b"bad contents").into(),
        )
        .await
        .unwrap();
    assert!(matches!(
        store.get(&reference).await,
        Err(Error::Corrupt(_))
    ));
    backend
        .put(
            &Path::from("wal/oversized"),
            Bytes::from(vec![0; MAX_OBJECT_BYTES + 1]).into(),
        )
        .await
        .unwrap();
    let reference = ObjectRef {
        key: "wal/oversized".into(),
        bytes: 16,
        sha256: "0".repeat(64),
    };
    assert!(matches!(
        store.get(&reference).await,
        Err(Error::Corrupt(_))
    ));
}

#[tokio::test]
async fn invalid_writes_make_no_objects() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    for key in ["", "/root", "wal/../x", "wal//x", "wal/x/", "wal\\x"] {
        assert!(
            matches!(store.put(key, Bytes::new()).await, Err(Error::Invalid(_))),
            "{key}"
        );
    }
    assert!(matches!(
        store
            .put("large", Bytes::from(vec![0; MAX_BATCH_BYTES + 1]))
            .await,
        Err(Error::Capacity(_))
    ));
    use futures::TryStreamExt;
    assert!(
        backend
            .list(None)
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn simultaneous_same_key_writers_cannot_overwrite_known_bytes() {
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(ObjectStoreBlob::new(backend));
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let mut tasks = Vec::new();
    for payload in [Bytes::from_static(b"one"), Bytes::from_static(b"two")] {
        let store = store.clone();
        let barrier = barrier.clone();
        tasks.push(tokio::spawn(async move {
            barrier.wait().await;
            store.put("wal/shared", payload).await
        }));
    }
    barrier.wait().await;
    let first = tasks.remove(0).await.unwrap();
    let second = tasks.remove(0).await.unwrap();
    match (first, second) {
        (Ok(reference), Err(Error::IdempotencyConflict))
        | (Err(Error::IdempotencyConflict), Ok(reference)) => {
            let payload = store.get(&reference).await.unwrap();
            assert!(payload == b"one".as_slice() || payload == b"two".as_slice());
        }
        results => panic!("expected one winner and one conflict: {results:?}"),
    }
}

#[test]
fn envelope_golden_and_malformed_cases() {
    let golden = Bytes::from_static(b"S3SW\x01\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00abc");
    assert_eq!(encode_envelope(b"abc").unwrap(), golden);
    assert_eq!(decode_envelope(golden.clone()).unwrap(), b"abc".as_slice());
    let mut cases = Vec::new();
    for size in 0..golden.len() {
        cases.push((format!("truncated {size}"), golden.slice(..size)));
    }
    let mut bad_magic = golden.to_vec();
    bad_magic[0] = b'X';
    cases.push(("magic".into(), bad_magic.into()));
    let mut bad_version = golden.to_vec();
    bad_version[4] = 2;
    cases.push(("version".into(), bad_version.into()));
    let mut overflow = golden.to_vec();
    overflow[8..16].fill(255);
    cases.push(("length overflow".into(), overflow.into()));
    let mut gap = golden.to_vec();
    gap[8] = 10;
    cases.push(("header plus payload gap".into(), gap.into()));
    let mut extra = golden.to_vec();
    extra.push(0);
    cases.push(("trailing bytes".into(), extra.into()));
    for (name, input) in cases {
        assert!(
            matches!(decode_envelope(input), Err(Error::Corrupt(_))),
            "{name}"
        );
    }
}

#[tokio::test]
async fn valid_checksum_cannot_hide_invalid_envelope() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let invalid = Bytes::from_static(b"S3SW\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    backend
        .put(&Path::from("wal/version"), invalid.clone().into())
        .await
        .unwrap();
    let reference = ObjectRef {
        key: "wal/version".into(),
        sha256: checksum(&invalid),
        bytes: invalid.len() as u64,
    };
    assert!(matches!(
        store.get(&reference).await,
        Err(Error::Corrupt(_))
    ));
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(proptest::test_runner::FileFailurePersistence::Direct("tests/storage.proptest-regressions"))),
        ..ProptestConfig::default()
    })]
    #[test]
    fn arbitrary_envelope_never_panics(input in prop::collection::vec(any::<u8>(), 0..4096)) {
        let _ = decode_envelope(Bytes::from(input));
    }
    #[test]
    fn payload_roundtrip(input in prop::collection::vec(any::<u8>(), 0..4096)) {
        let output = decode_envelope(encode_envelope(&input).unwrap()).unwrap();
        prop_assert_eq!(output.as_ref(), input.as_slice());
    }
}

#[test]
fn spaces_configuration_rejects_bucket_mismatch_without_exposing_endpoint_secrets() {
    use s3search::storage::S3Config;
    for (name, endpoint, bucket, virtual_hosted_style) in [
        (
            "bucket mismatch",
            "https://other.sfo3.digitaloceanspaces.com",
            "synthetic",
            true,
        ),
        (
            "qualified path style",
            "https://synthetic.sfo3.digitaloceanspaces.com",
            "synthetic",
            false,
        ),
        (
            "query secret",
            "https://sfo3.digitaloceanspaces.com?credential=DO_NOT_EXPOSE",
            "synthetic",
            true,
        ),
        (
            "userinfo secret",
            "https://user:DO_NOT_EXPOSE@sfo3.digitaloceanspaces.com",
            "synthetic",
            true,
        ),
        (
            "invalid bucket",
            "https://sfo3.digitaloceanspaces.com",
            "../bad",
            true,
        ),
    ] {
        let result = ObjectStoreBlob::s3(S3Config {
            endpoint: endpoint.into(),
            region: "sfo3".into(),
            bucket: bucket.into(),
            access_key_id: "synthetic".into(),
            secret_access_key: "DO_NOT_EXPOSE".into(),
            allow_http: false,
            virtual_hosted_style,
        });
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("{name}: unsafe configuration accepted"),
        };
        assert!(matches!(error, Error::Invalid(_)), "{name}");
        assert!(
            !error.to_string().contains("DO_NOT_EXPOSE"),
            "{name}: secret exposed"
        );
    }
}

#[test]
fn virtual_spaces_bucket_name_boundaries() {
    use s3search::storage::S3Config;
    for (name, bucket, valid) in [
        ("below minimum", "a".repeat(2), false),
        ("minimum", "a".repeat(3), true),
        ("below maximum", "a".repeat(62), true),
        ("maximum", "a".repeat(63), true),
        ("above maximum", "a".repeat(64), false),
        ("uppercase", "Synthetic".into(), false),
        ("period", "synthetic.bucket".into(), false),
        ("leading hyphen", "-synthetic".into(), false),
        ("trailing hyphen", "synthetic-".into(), false),
        ("valid digits hyphen", "synthetic-123".into(), true),
    ] {
        let result = ObjectStoreBlob::s3(S3Config {
            endpoint: "https://sfo3.digitaloceanspaces.com".into(),
            region: "sfo3".into(),
            bucket,
            access_key_id: "synthetic".into(),
            secret_access_key: "synthetic".into(),
            allow_http: false,
            virtual_hosted_style: true,
        });
        assert_eq!(result.is_ok(), valid, "{name}");
        if !valid {
            assert!(matches!(result, Err(Error::Invalid(_))), "{name}");
        }
    }
}

#[derive(Debug)]
struct BarrierPutBackend {
    inner: InMemory,
    barrier: Arc<tokio::sync::Barrier>,
}

impl std::fmt::Display for BarrierPutBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("synthetic concurrent distinct-key object store")
    }
}

#[async_trait::async_trait]
impl ObjectStore for BarrierPutBackend {
    async fn put_opts(
        &self,
        location: &Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.barrier.wait().await;
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        opts: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.inner.get_opts(location, opts).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

#[derive(Debug)]
struct SerialSameKeyBackend {
    inner: InMemory,
    in_flight: std::sync::atomic::AtomicUsize,
    max_in_flight: std::sync::atomic::AtomicUsize,
    get_calls: std::sync::atomic::AtomicUsize,
    first_entered: tokio::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    release_first: tokio::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
}

impl std::fmt::Display for SerialSameKeyBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("synthetic serialized same-key object store")
    }
}

#[async_trait::async_trait]
impl ObjectStore for SerialSameKeyBackend {
    async fn put_opts(
        &self,
        location: &Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        use std::sync::atomic::Ordering;
        let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(current, Ordering::SeqCst);
        if let Some(entered) = self.first_entered.lock().await.take() {
            let _ = entered.send(());
            if let Some(release) = self.release_first.lock().await.take() {
                let _ = release.await;
            }
        }
        let result = self.inner.put_opts(location, payload, opts).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        opts: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.get_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.get_opts(location, opts).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

#[tokio::test]
async fn concurrent_puts_to_distinct_keys_enter_store_simultaneously() {
    let backend = Arc::new(BarrierPutBackend {
        inner: InMemory::new(),
        barrier: Arc::new(tokio::sync::Barrier::new(2)),
    });
    let store = ObjectStoreBlob::new(backend);
    let (first, second) = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        futures::future::join(
            store.put(
                "v1/tenants/synthetic/indexes/index/wal/distinct-a",
                Bytes::from_static(b"alpha"),
            ),
            store.put(
                "v1/tenants/synthetic/indexes/index/wal/distinct-b",
                Bytes::from_static(b"beta"),
            ),
        ),
    )
    .await
    .expect("distinct-key puts must enter the object store concurrently");
    let first = first.unwrap();
    let second = second.unwrap();
    assert_eq!(store.get(&first).await.unwrap(), b"alpha".as_slice());
    assert_eq!(store.get(&second).await.unwrap(), b"beta".as_slice());
}

#[tokio::test]
async fn concurrent_puts_to_same_key_serialize_strictly() {
    use std::sync::atomic::Ordering;
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let backend = Arc::new(SerialSameKeyBackend {
        inner: InMemory::new(),
        in_flight: Default::default(),
        max_in_flight: Default::default(),
        get_calls: Default::default(),
        first_entered: tokio::sync::Mutex::new(Some(entered_tx)),
        release_first: tokio::sync::Mutex::new(Some(release_rx)),
    });
    let store = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let key = "v1/tenants/synthetic/indexes/index/wal/same-key";

    let first_store = store.clone();
    let first =
        tokio::spawn(async move { first_store.put(key, Bytes::from_static(b"payload")).await });
    tokio::time::timeout(std::time::Duration::from_secs(5), entered_rx)
        .await
        .expect("first put must enter underlying put_opts")
        .unwrap();
    assert_eq!(backend.get_calls.load(Ordering::SeqCst), 1);

    let mut second = Box::pin(store.put(key, Bytes::from_static(b"payload")));
    assert!(
        futures::poll!(&mut second).is_pending(),
        "second put on same key must block on the per-key lock"
    );
    assert_eq!(
        backend.get_calls.load(Ordering::SeqCst),
        1,
        "second put must not enter backend preflight while first holds the key lock"
    );
    assert_eq!(backend.max_in_flight.load(Ordering::SeqCst), 1);

    release_tx.send(()).unwrap();
    let first_ref = tokio::time::timeout(std::time::Duration::from_secs(5), first)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let second_ref = tokio::time::timeout(std::time::Duration::from_secs(5), second)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first_ref, second_ref);
    assert_eq!(backend.max_in_flight.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn delete_orphan_enforces_prefix_grace_control_revision_and_planned_only_contracts() {
    use s3search::{
        metadata::{Metadata, object::ObjectMetadata},
        model::{FORMAT_VERSION, IndexSchema, Metric, Mutation},
        storage::{ORPHAN_GRACE_MS, VerifiedOrphanProof},
    };
    use s3v_format::layout::{
        CoordinationKind, coordination_context, request_coordination_context, slot_key,
    };

    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let namespace = "orphan_storage_contract";
    let metadata = ObjectMetadata::new(backend.clone(), namespace, None).unwrap();
    let id = deletion_index();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        &id,
        &schema,
        "committed-req",
        vec![Mutation::Delete { key: "k1".into() }],
    )
    .unwrap()
    .into_parts();
    assert!(
        metadata
            .commit_slot(&id, &writer, &batch, &digest, &[])
            .await
            .unwrap()
            .is_some()
    );
    let rev = metadata.slot_closure(&id).await.unwrap().control.revision;

    let abandoned_key = slot_key(&id, 777).unwrap();
    let abandoned_ref = store
        .put(&abandoned_key, Bytes::from_static(b"abandoned-pre-cas"))
        .await
        .unwrap();
    let meta = backend
        .head(&Path::from(abandoned_key.clone()))
        .await
        .unwrap();
    let modified_ms: u64 = meta.last_modified.timestamp_millis().try_into().unwrap();
    let aged_now_ms = modified_ms + ORPHAN_GRACE_MS + 1_000;

    // 1. Out-of-scope, protected control/root paths, and younger-than-ORPHAN_GRACE proofs fail.
    let control_key = coordination_context(namespace, &id, CoordinationKind::SlotControl)
        .unwrap()
        .object_key;
    assert!(
        VerifiedOrphanProof::new(
            id.clone(),
            schema.clone(),
            namespace,
            rev,
            control_key.clone(),
            modified_ms,
            aged_now_ms,
            None,
        )
        .is_err()
    );
    let other_id = IndexId {
        tenant: "synthetic".into(),
        index: "other".into(),
    };
    assert!(
        VerifiedOrphanProof::new(
            other_id.clone(),
            schema.clone(),
            namespace,
            rev,
            abandoned_key.clone(),
            modified_ms,
            aged_now_ms,
            None,
        )
        .is_err()
    );
    assert!(
        VerifiedOrphanProof::new(
            id.clone(),
            schema.clone(),
            namespace,
            rev,
            abandoned_key.clone(),
            modified_ms,
            modified_ms + ORPHAN_GRACE_MS - 1,
            None,
        )
        .is_err()
    );

    // 2. Committed request receipts cannot be deleted via delete_orphan.
    let committed_req_key = request_coordination_context(namespace, &id, "committed-req")
        .unwrap()
        .object_key;
    let committed_proof = VerifiedOrphanProof::new(
        id.clone(),
        schema.clone(),
        namespace,
        rev,
        committed_req_key.clone(),
        modified_ms,
        aged_now_ms,
        None,
    )
    .unwrap();
    assert!(store.delete_orphan(&id, &committed_proof).await.is_err());
    assert!(backend.head(&Path::from(committed_req_key)).await.is_ok());

    // 2b. Sealed slots (<= control.sealed_cut.terminal_slot) cannot be deleted via delete_orphan.
    let sealed_slot_proof = VerifiedOrphanProof::new(
        id.clone(),
        schema.clone(),
        namespace,
        rev,
        slot_key(&id, 1).unwrap(),
        modified_ms,
        aged_now_ms,
        None,
    )
    .unwrap();
    assert!(store.delete_orphan(&id, &sealed_slot_proof).await.is_err());

    // 3. Stale slot-control revision is rejected after another commit bumps revision.
    let stale_proof = VerifiedOrphanProof::new(
        id.clone(),
        schema.clone(),
        namespace,
        rev,
        abandoned_key.clone(),
        modified_ms,
        aged_now_ms,
        None,
    )
    .unwrap();
    let (batch2, _, digest2) = s3v_ingest::prepare_batch(
        &id,
        &schema,
        "committed-req-2",
        vec![Mutation::Delete { key: "k2".into() }],
    )
    .unwrap()
    .into_parts();
    assert!(
        metadata
            .commit_slot(&id, &writer, &batch2, &digest2, &[])
            .await
            .unwrap()
            .is_some()
    );
    assert!(store.delete_orphan(&id, &stale_proof).await.is_err());
    assert!(store.get(&abandoned_ref).await.is_ok());

    // 4. Fresh slot-control revision + aged abandoned object succeeds and is idempotent.
    let fresh_rev = metadata.slot_closure(&id).await.unwrap().control.revision;
    let fresh_proof = VerifiedOrphanProof::new(
        id.clone(),
        schema,
        namespace,
        fresh_rev,
        abandoned_key,
        modified_ms,
        aged_now_ms,
        None,
    )
    .unwrap();
    store.delete_orphan(&id, &fresh_proof).await.unwrap();
    store.delete_orphan(&id, &fresh_proof).await.unwrap();
    assert!(store.get(&abandoned_ref).await.is_err());
    assert!(backend.head(&Path::from(control_key)).await.is_ok());
}

#[tokio::test(start_paused = true)]
async fn immutable_io_budget_lane_fairness_protects_publication_and_point_reads() {
    use s3search::storage::ImmutableIoBudget;
    use s3v_objstore::{
        IoOwner, with_checkpoint_build_index, with_io_owner, with_snapshot_pending_wait,
    };

    let budget = ImmutableIoBudget::with_concurrency(8).unwrap();
    let store = ObjectStoreBlob::with_limits(
        Arc::new(InMemory::new()),
        8,
        std::time::Duration::from_secs(10),
    )
    .unwrap()
    .with_shared_io_budget(&budget);
    let id = deletion_index();
    let read_ref = store
        .put(
            "v1/tenants/synthetic/indexes/deletion/wal/shared-cut",
            Bytes::from_static(b"cut"),
        )
        .await
        .unwrap();

    // Hold all 8 active permits so pending slots remain occupied cleanly until released.
    let active = budget.active_owner().try_acquire_many_owned(8).unwrap();

    let mut queries = Vec::new();
    for _ in 0..8 {
        let mut fut = Box::pin(with_io_owner(IoOwner::QuietQuery, store.get(&read_ref)));
        assert!(futures::poll!(&mut fut).is_pending());
        queries.push(fut);
    }
    assert_eq!(budget.available_pending(), 8);

    let mut checkpoints = Vec::new();
    for i in 0..3 {
        let key = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-0000-0000-000000000001/records/{i}",
            id.tenant, id.index
        );
        let mut fut = Box::pin(async {
            let key = key;
            with_checkpoint_build_index(&id, store.put(&key, Bytes::from_static(b"cp"))).await
        });
        assert!(futures::poll!(&mut fut).is_pending());
        checkpoints.push(fut);
    }
    // Only 2 of 3 checkpoint uploads entered pending; 6 pending slots stay free for priority.
    assert_eq!(budget.available_pending(), 6);

    let mut paced_query = Box::pin(with_snapshot_pending_wait(
        std::time::Duration::from_millis(25),
        with_io_owner(IoOwner::HotQuery, store.get(&read_ref)),
    ));
    assert!(futures::poll!(&mut paced_query).is_pending());
    assert_eq!(budget.available_pending(), 6);

    let mut priority_puts = Vec::new();
    for i in 0..3 {
        let key = format!(
            "v1/tenants/{}/indexes/{}/wal/pub-priority-{i}",
            id.tenant, id.index
        );
        let mut fut = Box::pin(async {
            let key = key;
            with_io_owner(
                IoOwner::Publication,
                store.put(&key, Bytes::from_static(b"pub")),
            )
            .await
        });
        assert!(futures::poll!(&mut fut).is_pending());
        priority_puts.push(fut);
    }
    let mut point_reads = Vec::new();
    for _ in 0..3 {
        let mut fut = Box::pin(with_io_owner(IoOwner::PointRead, store.get(&read_ref)));
        assert!(futures::poll!(&mut fut).is_pending());
        point_reads.push(fut);
    }
    assert_eq!(budget.available_pending(), 0);

    drop(active);
    let (q_res, paced_res, cp_res, pub_res, point_res) = tokio::join!(
        futures::future::try_join_all(queries),
        paced_query,
        futures::future::try_join_all(checkpoints),
        futures::future::try_join_all(priority_puts),
        futures::future::try_join_all(point_reads),
    );
    for body in q_res.unwrap() {
        assert_eq!(body.as_ref(), b"cut");
    }
    assert_eq!(paced_res.unwrap().as_ref(), b"cut");
    cp_res.unwrap();
    pub_res.unwrap();
    for body in point_res.unwrap() {
        assert_eq!(body.as_ref(), b"cut");
    }
    assert_eq!(budget.available_pending(), 16);

    // Cleanup holding background_pending awaits saturated shared pending instead of failing fast.
    let cleanup_ref = store
        .put(
            &s3v_format::layout::slot_key(&id, 1).unwrap(),
            Bytes::from_static(b"retire"),
        )
        .await
        .unwrap();
    let held_pending = budget.pending_owner().try_acquire_many_owned(16).unwrap();
    let mut blocked_cleanup = Box::pin(with_io_owner(
        IoOwner::Cleanup,
        store.delete(&id, &cleanup_ref),
    ));
    assert!(futures::poll!(&mut blocked_cleanup).is_pending());
    drop(held_pending);
    blocked_cleanup.await.unwrap();
    assert_eq!(budget.available_pending(), 16);
}
