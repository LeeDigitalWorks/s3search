use super::*;
use futures::poll;
use object_store::memory::InMemory;

#[test]
fn spaces_regional_endpoint_is_bucket_qualified_for_virtual_addressing() {
    let config = S3Config {
        endpoint: "https://sfo3.digitaloceanspaces.com".into(),
        region: "sfo3".into(),
        bucket: "synthetic".into(),
        access_key_id: "synthetic".into(),
        secret_access_key: "synthetic".into(),
        allow_http: false,
        virtual_hosted_style: true,
    };
    assert_eq!(
        s3_endpoint(&config).unwrap(),
        "https://synthetic.sfo3.digitaloceanspaces.com"
    );
}

fn explicit_s3_config(access_key_id: &str, region: &str) -> S3Config {
    S3Config {
        endpoint: "https://synthetic.invalid".into(),
        region: region.into(),
        bucket: "synthetic".into(),
        access_key_id: access_key_id.into(),
        secret_access_key: "sensitive-synthetic-secret-not-for-logs".into(),
        allow_http: false,
        virtual_hosted_style: false,
    }
}

#[test]
fn s3_authorization_fields_are_validated_before_client_construction() {
    for (name, field, value, region) in [
        ("empty access key", "access key ID", "".to_string(), "sfo3"),
        (
            "header-delimited access key",
            "access key ID",
            "prefix-not-for-logs\r\nAuthorization: forged".into(),
            "sfo3",
        ),
        (
            "non-ASCII access key",
            "access key ID",
            "synthetic-é".into(),
            "sfo3",
        ),
        (
            "overlong access key",
            "access key ID",
            "k".repeat(129),
            "sfo3",
        ),
        (
            "header-delimited region",
            "region",
            "synthetic".into(),
            "sfo3\nsuffix-not-for-logs",
        ),
        ("empty region", "region", "synthetic".into(), ""),
        (
            "overlong region",
            "region",
            "synthetic".into(),
            "r".repeat(129).as_str(),
        ),
    ] {
        let config = explicit_s3_config(&value, region);
        let Err(error) = ObjectStoreBlob::s3(config) else {
            panic!("{name}: invalid {field} was accepted");
        };
        assert!(
            matches!(&error, Error::Invalid(_)),
            "{name}: incorrect error category: {error:?}"
        );
        let diagnostic = format!("{error} {error:?}");
        if !value.is_empty() {
            assert!(!diagnostic.contains(&value), "{name}");
        }
        assert!(
            !diagnostic.contains("sensitive-synthetic-secret-not-for-logs"),
            "{name}"
        );
    }
}

#[test]
fn s3_authorization_fields_accept_bounded_identifiers() {
    for (access_key_id, region) in [
        ("synthetic_ACCESS-key".into(), "sfo3".into()),
        ("k".repeat(128), "r".repeat(128)),
    ] {
        let result = ObjectStoreBlob::s3(explicit_s3_config(&access_key_id, &region));
        assert!(result.is_ok(), "valid bounded identifiers were rejected");
    }
}

#[tokio::test(start_paused = true)]
async fn inventory_fork_shares_active_and_pending_capacity() {
    let store = ObjectStoreBlob::with_limits(Arc::new(InMemory::new()), 1, Duration::from_secs(30))
        .unwrap();
    let reference = store
        .put(
            "v1/tenants/synthetic/indexes/index/wal/budget",
            Bytes::from_static(b"inventory budget"),
        )
        .await
        .unwrap();
    let inventory = store.for_inventory();
    let occupied = store.permits.acquire().await.unwrap();

    let mut inventory_read = Box::pin(inventory.get(&reference));
    assert!(
        poll!(&mut inventory_read).is_pending(),
        "inventory must not create an independent active permit"
    );
    let mut waiting_read = Box::pin(store.get(&reference));
    assert!(poll!(&mut waiting_read).is_pending());
    assert!(matches!(
        store.get(&reference).await,
        Err(Error::Capacity(_))
    ));

    drop(waiting_read);
    {
        let replacement = Box::pin(store.get(&reference));
        let mut replacement = replacement;
        assert!(
            poll!(&mut replacement).is_pending(),
            "cancelling a queued read must restore shared pending admission"
        );
    }
    drop(inventory_read);
    drop(occupied);

    assert_eq!(
        store.get(&reference).await.unwrap(),
        Bytes::from_static(b"inventory budget")
    );
    assert_eq!(
        inventory.get(&reference).await.unwrap(),
        Bytes::from_static(b"inventory budget")
    );
}

#[derive(Default)]
struct CacheObservations {
    events: std::sync::Mutex<Vec<(&'static str, &'static str)>>,
    reads: std::sync::Mutex<Vec<(&'static str, u64)>>,
    gauges: std::sync::Mutex<std::collections::BTreeMap<&'static str, u64>>,
}

impl StorageObserver for CacheObservations {
    fn observe_checkpoint_upload(&self, _bytes: u64) {}

    fn observe_checkpoint_storage_read(&self, source: &'static str, bytes: u64) {
        self.reads.lock().unwrap().push((source, bytes));
    }

    fn observe_checkpoint_disk_cache(&self, operation: &'static str, outcome: &'static str) {
        self.events.lock().unwrap().push((operation, outcome));
    }

    fn set_checkpoint_disk_cache_gauge(&self, kind: &'static str, value: u64) {
        self.gauges.lock().unwrap().insert(kind, value);
    }
}

struct SyntheticCipher;

#[async_trait]
impl ObjectCipher for SyntheticCipher {
    async fn encrypt(
        &self,
        _context: &s3v_format::layout::ScopedContext,
        _plaintext: &[u8],
    ) -> Result<Bytes> {
        unreachable!("test reads only synthetic ciphertext")
    }

    async fn decrypt(
        &self,
        _context: &s3v_format::layout::ScopedContext,
        _encoded: Bytes,
    ) -> Result<Bytes> {
        unreachable!("read_committed returns encoded bytes")
    }

    fn inspect(_encoded: &[u8]) -> Result<crate::CipherIdentity> {
        Ok(crate::CipherIdentity {
            index: IndexId {
                tenant: "synthetic".into(),
                index: "index".into(),
            },
            object_key: "synthetic".into(),
        })
    }
}

#[tokio::test(start_paused = true)]
async fn refused_get_observes_live_holders_and_cancellation_across_adapters() {
    let budget = ImmutableIoBudget::with_concurrency(1)
        .unwrap()
        .with_admission_trace();
    let parent = ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&budget);
    let sibling = parent.for_inventory();
    let reference = parent.put("cut", Bytes::from_static(b"cut")).await.unwrap();
    let active = with_io_owner(
        IoOwner::Publication,
        parent.acquire_active_at(tokio::time::Instant::now() + Duration::from_secs(5)),
    )
    .await
    .unwrap();
    let mut hot = Box::pin(with_io_owner(IoOwner::HotQuery, parent.get(&reference)));
    let mut point = Box::pin(with_io_owner(IoOwner::PointRead, sibling.get(&reference)));
    assert!(poll!(&mut hot).is_pending());
    assert!(poll!(&mut point).is_pending());
    assert!(matches!(
        with_io_owner(IoOwner::QuietQuery, parent.get(&reference)).await,
        Err(Error::Capacity(_))
    ));
    let (samples, dropped) = budget.admission_refusals().unwrap();
    assert_eq!((samples.len(), dropped), (1, 0));
    let first = &samples[0];
    assert_eq!(first.requester, IoOwner::QuietQuery);
    assert_eq!((first.active_used, first.pending_used), (1, 2));
    assert_eq!(first.holders[&IoOwner::HotQuery].pending, 1);
    assert_eq!(first.holders[&IoOwner::PointRead].pending, 1);
    assert_eq!(first.holders[&IoOwner::Publication].active, 1);
    drop(point);
    let mut quiet = Box::pin(with_io_owner(IoOwner::QuietQuery, sibling.get(&reference)));
    assert!(poll!(&mut quiet).is_pending());
    for _ in 0..256 {
        assert!(matches!(
            parent.get(&reference).await,
            Err(Error::Capacity(_))
        ));
    }
    let (samples, dropped) = budget.admission_refusals().unwrap();
    assert_eq!((samples.len(), dropped), (256, 1));
    assert_eq!(samples[1].holders[&IoOwner::PointRead].pending, 0);
    assert_eq!(samples[1].holders[&IoOwner::QuietQuery].pending, 1);
    drop(quiet);
    drop(active);
    assert_eq!(hot.await.unwrap().as_ref(), b"cut");
    assert_eq!(budget.available_pending(), 2);
}

#[tokio::test(start_paused = true)]
async fn raw_list_holds_both_traced_permits_until_stream_drop() {
    let budget = ImmutableIoBudget::with_concurrency(1)
        .unwrap()
        .with_raw_read_sharing(true)
        .with_admission_trace();
    let store = ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&budget);
    let stream = with_io_owner(
        IoOwner::IndexingVisit,
        store.inventory_list_with_offset(None, &Path::from("after")),
    )
    .await
    .unwrap();
    let key = Path::from("missing");
    let mut head = Box::pin(with_io_owner(IoOwner::QuietQuery, store.probe(&key)));
    assert!(poll!(&mut head).is_pending());
    assert!(budget.try_owned_pending().is_err());
    let (samples, dropped) = budget.admission_refusals().unwrap();
    assert_eq!((samples.len(), dropped), (1, 0));
    let sample = &samples[0];
    assert_eq!((sample.active_used, sample.pending_used), (1, 2));
    let list = sample.holders[&IoOwner::IndexingVisit];
    assert_eq!((list.active, list.pending), (1, 1));
    assert_eq!(sample.holders[&IoOwner::QuietQuery].pending, 1);
    assert_eq!(sample.holders[&IoOwner::QuietQuery].acquiring_active, 1);
    drop(stream);
    // Tokio has assigned the permit to the waiting HEAD, which has not
    // been polled again. The LIST no longer owns it.
    let _pending = budget.try_owned_pending().unwrap();
    assert!(budget.try_owned_pending().is_err());
    let (samples, _) = budget.admission_refusals().unwrap();
    let handoff = &samples[1];
    assert_eq!(handoff.active_used, 1);
    assert_eq!(handoff.holders.values().map(|h| h.active).sum::<usize>(), 0);
    assert_eq!(handoff.holders[&IoOwner::QuietQuery].acquiring_active, 1);
    drop(_pending);
    drop(head);
    assert_eq!(
        (
            budget.active_owner().available_permits(),
            budget.available_pending()
        ),
        (1, 2)
    );
}

#[tokio::test(start_paused = true)]
async fn snapshot_waiters_share_the_owner_and_release_on_cancel_or_timeout() {
    let parent = ObjectStoreBlob::new(Arc::new(InMemory::new()));
    let sibling = parent.for_inventory();
    let tenant_store =
        ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&parent.io_budget());
    let bytes = Bytes::from_static(b"snapshot cut");
    let reference = parent.put("test-cut", bytes.clone()).await.unwrap();
    let pending = parent.admission.acquire_many(16).await.unwrap();
    let wait = Duration::from_millis(20);
    assert!(parent.get(&reference).await.is_err());
    let mut first = Box::pin(with_snapshot_pending_wait(wait, parent.get(&reference)));
    let mut second = Box::pin(with_snapshot_pending_wait(wait, sibling.get(&reference)));
    assert!(futures::poll!(&mut first).is_pending());
    assert!(futures::poll!(&mut second).is_pending());
    let mut excess = Box::pin(with_snapshot_pending_wait(
        wait,
        tenant_store.get(&reference),
    ));
    assert!(
        matches!(futures::poll!(&mut excess), std::task::Poll::Ready(Err(Error::Capacity(reason))) if reason == "storage pending operation limit")
    );
    drop(first);
    assert_eq!(parent.snapshot_waiters.available_permits(), 1);
    tokio::time::advance(wait).await;
    assert!(second.await.is_err());
    assert_eq!(parent.snapshot_waiters.available_permits(), 2);
    let mut third = Box::pin(with_snapshot_pending_wait(wait, sibling.get(&reference)));
    assert!(futures::poll!(&mut third).is_pending());
    drop(pending);
    assert_eq!(third.await.unwrap(), bytes);
    assert_eq!(parent.permits.available_permits(), 8);
    assert_eq!(parent.admission.available_permits(), 16);
}

#[tokio::test]
async fn checkpoint_fill_reuse_is_scoped_to_the_disk_cache_owner() {
    let backend = Arc::new(InMemory::new());
    let local = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();
    let observed = Arc::new(CacheObservations::default());
    let adapter = || {
        ObjectStoreBlob::new(backend.clone())
            .with_encryption(Arc::new(SyntheticCipher))
            .with_metrics(observed.clone())
    };
    let disk = |root: &std::path::Path| {
        adapter()
            .with_checkpoint_disk_cache_limits(
                root,
                CheckpointDiskCacheLimits {
                    capacity_bytes: 4096,
                    minimum_available_bytes: 0,
                },
            )
            .unwrap()
    };
    let first = disk(local.path());
    let shared = adapter().with_shared_checkpoint_disk_cache(&first).unwrap();
    let independent = disk(other.path());
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/shared";
    let path = Path::from(key);
    let encoded = Bytes::from_static(b"S3SE-synthetic-ciphertext");
    backend.put(&path, encoded.clone().into()).await.unwrap();
    let reference = ObjectRef {
        key: key.into(),
        bytes: encoded.len() as u64,
        sha256: checksum(&encoded),
    };
    for (store, tier) in [
        (&first, "object"),
        (&shared, "disk"),
        (&independent, "object"),
        (&independent, "disk"),
    ] {
        assert_eq!(
            store.read_committed(&path, &reference).await.unwrap(),
            encoded
        );
        store.checkpoint_disk_cache_idle().await;
        assert_eq!(
            observed.reads.lock().unwrap().last(),
            Some(&(tier, reference.bytes))
        );
    }
    assert_eq!(observed.reads.lock().unwrap().len(), 4);
    assert_eq!(
        observed
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| **e == ("write", "stored"))
            .count(),
        2
    );
}

#[tokio::test]
async fn disk_cache_failures_fall_back_to_verified_objects() {
    let backend = Arc::new(InMemory::new());
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(Arc::new(SyntheticCipher))
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 4096,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/budget";
    let encoded = Bytes::from_static(b"S3SE-synthetic-ciphertext");
    backend
        .put(&Path::from(key), encoded.clone().into())
        .await
        .unwrap();
    let reference = ObjectRef {
        key: key.into(),
        bytes: encoded.len() as u64,
        sha256: checksum(&encoded),
    };
    let path = Path::from(key);
    let disk = store.checkpoint_disk.as_ref().unwrap();
    let event_count = |operation, outcome| {
        observer
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|entry| **entry == (operation, outcome))
            .count()
    };
    let read_count = |source| {
        observer
            .reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(tier, _)| *tier == source)
            .count()
    };

    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    assert_eq!(read_count("object"), 1);
    disk.idle().await;
    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    assert_eq!(read_count("disk"), 1);
    assert_eq!(read_count("object"), 1);

    let occupied = disk
        .operations_for_test()
        .try_acquire_many_owned(8)
        .unwrap();
    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    assert_eq!(event_count("read", "busy"), 1);
    assert_eq!(event_count("write", "busy"), 1);
    assert_eq!(read_count("object"), 2);
    drop(occupied);

    let cached = disk.cached_file(&reference).unwrap();
    std::fs::write(&cached, b"S3SE-tampered").unwrap();
    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    assert_eq!(event_count("read", "corrupt"), 1);
    assert_eq!(read_count("object"), 3);
    disk.idle().await;
    // Repair replaced the old TempPath; remove the current replacement.
    std::fs::remove_file(disk.cached_file(&reference).unwrap()).unwrap();
    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    assert_eq!(event_count("read", "missing"), 1);
    assert_eq!(read_count("object"), 4);
    disk.idle().await;

    let mut wrong_digest = reference.clone();
    wrong_digest.sha256 = "00".repeat(32);
    assert!(matches!(
        store.read_committed(&path, &wrong_digest).await,
        Err(Error::Corrupt(_))
    ));
    assert_eq!(read_count("object"), 4);
    assert_eq!(event_count("write", "stored"), 3);
}

#[tokio::test]
async fn delayed_cache_write_cannot_discard_verified_object_bytes() {
    let backend = Arc::new(InMemory::new());
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let mut store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(Arc::new(SyntheticCipher))
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 4096,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = tokio::sync::mpsc::unbounded_channel();
    Arc::get_mut(store.checkpoint_disk.as_mut().unwrap())
        .unwrap()
        .gate_writes_for_test(entered_tx, release_rx);
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/slow-write";
    let encoded = Bytes::from_static(b"S3SE-delayed-fill");
    backend
        .put(&Path::from(key), encoded.clone().into())
        .await
        .unwrap();
    let reference = ObjectRef {
        key: key.into(),
        bytes: encoded.len() as u64,
        sha256: checksum(&encoded),
    };
    let path = Path::from(key);
    let actual = tokio::time::timeout(
        Duration::from_secs(2),
        store.read_committed(&path, &reference),
    )
    .await
    .expect("optional persistence must not hold the authoritative read")
    .unwrap();
    assert_eq!(actual, encoded);
    entered_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("the fill must acquire its permit and reach the controlled writer");
    assert_eq!(
        store
            .checkpoint_disk
            .as_ref()
            .unwrap()
            .operations_for_test()
            .available_permits(),
        7,
        "detaching the caller must not release the running worker's permit"
    );
    release_tx.send(()).unwrap();
    let disk = store.checkpoint_disk.as_ref().unwrap();
    tokio::time::timeout(Duration::from_secs(2), disk.idle())
        .await
        .unwrap();
    assert_eq!(
        disk.cached_file(&reference)
            .unwrap()
            .metadata()
            .unwrap()
            .len(),
        encoded.len() as u64
    );
    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    assert_eq!(
        observer
            .reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(source, _)| *source == "object")
            .count(),
        1
    );
    assert!(
        observer
            .events
            .lock()
            .unwrap()
            .contains(&("write", "stored"))
    );
}

#[tokio::test]
async fn late_cache_observer_receives_existing_index() {
    let backend = Arc::new(InMemory::new());
    let root = tempfile::tempdir().unwrap();
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(Arc::new(SyntheticCipher))
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 4096,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/late-observer";
    let encoded = Bytes::from_static(b"S3SE-late-observer");
    backend
        .put(&Path::from(key), encoded.clone().into())
        .await
        .unwrap();
    let reference = ObjectRef {
        key: key.into(),
        bytes: encoded.len() as u64,
        sha256: checksum(&encoded),
    };
    assert_eq!(
        store
            .read_committed(&Path::from(key), &reference)
            .await
            .unwrap(),
        encoded
    );
    store.checkpoint_disk.as_ref().unwrap().idle().await;
    let observer = Arc::new(CacheObservations::default());
    let store = store.with_metrics(observer.clone());
    assert_eq!(observer.gauges.lock().unwrap()["entries"], 1);
    assert_eq!(observer.gauges.lock().unwrap()["charged_bytes"], 4096);
    assert_eq!(observer.gauges.lock().unwrap()["capacity_bytes"], 4096);
    assert_eq!(
        store
            .read_committed(&Path::from(key), &reference)
            .await
            .unwrap(),
        encoded
    );
    assert_eq!(
        *observer.reads.lock().unwrap(),
        vec![("disk", encoded.len() as u64)]
    );
}

#[tokio::test(start_paused = true)]
async fn prepare_encoded_rejects_expired_absolute_deadline() {
    let store = ObjectStoreBlob::new(Arc::new(InMemory::new()));
    let active = store.permits.acquire().await.unwrap();
    let key = "v1/tenants/synthetic/indexes/index/wal/progress";
    let key_lock = store.writes.acquire(Path::from(key).as_ref());
    let write = key_lock.mutex().lock().await;
    let deadline = tokio::time::Instant::now();
    tokio::time::advance(Duration::from_secs(1)).await;
    let result = store
        .prepare_encoded_locked(
            &active,
            &write,
            key,
            &Path::from(key),
            &Bytes::new(),
            deadline,
        )
        .await;
    // Normal encoding still cannot produce a usable value after its
    // original preparation deadline; no storage operation was started.
    assert!(matches!(
        result,
        Err(Error::Dependency(message))
            if message == "object preparation deadline exceeded"
    ));
}

#[test]
fn spaces_endpoint_normalization_is_scoped_and_checks_bucket_identity() {
    for (name, endpoint, virtual_hosted_style, expected) in [
        (
            "regional_virtual",
            "https://sfo3.digitaloceanspaces.com",
            true,
            Some("https://synthetic.sfo3.digitaloceanspaces.com"),
        ),
        (
            "regional_slash",
            "https://sfo3.digitaloceanspaces.com/",
            true,
            Some("https://synthetic.sfo3.digitaloceanspaces.com"),
        ),
        (
            "regional_path_style",
            "https://sfo3.digitaloceanspaces.com",
            false,
            Some("https://sfo3.digitaloceanspaces.com"),
        ),
        (
            "qualified_virtual",
            "https://synthetic.sfo3.digitaloceanspaces.com",
            true,
            Some("https://synthetic.sfo3.digitaloceanspaces.com"),
        ),
        (
            "wrong_bucket",
            "https://other.sfo3.digitaloceanspaces.com",
            true,
            None,
        ),
        (
            "qualified_path_style",
            "https://synthetic.sfo3.digitaloceanspaces.com",
            false,
            None,
        ),
        (
            "wrong_path",
            "https://sfo3.digitaloceanspaces.com/objects",
            true,
            None,
        ),
        (
            "query",
            "https://sfo3.digitaloceanspaces.com?secret=synthetic",
            true,
            None,
        ),
        (
            "fragment",
            "https://sfo3.digitaloceanspaces.com#fragment",
            true,
            None,
        ),
        (
            "user_info",
            "https://synthetic:secret@sfo3.digitaloceanspaces.com",
            true,
            None,
        ),
        (
            "remote_http",
            "http://sfo3.digitaloceanspaces.com",
            true,
            None,
        ),
        (
            "port",
            "https://sfo3.digitaloceanspaces.com:8443",
            true,
            None,
        ),
        (
            "generic_virtual",
            "https://s3.example.test",
            true,
            Some("https://s3.example.test"),
        ),
        (
            "generic_path",
            "https://s3.example.test/prefix",
            false,
            Some("https://s3.example.test/prefix"),
        ),
        (
            "local",
            "http://127.0.0.1:4900",
            false,
            Some("http://127.0.0.1:4900"),
        ),
        (
            "cdn_out_of_scope",
            "https://synthetic.sfo3.cdn.digitaloceanspaces.com",
            true,
            Some("https://synthetic.sfo3.cdn.digitaloceanspaces.com"),
        ),
        (
            "lookalike",
            "https://sfo3.digitaloceanspaces.com.example.test",
            true,
            Some("https://sfo3.digitaloceanspaces.com.example.test"),
        ),
    ] {
        let config = S3Config {
            endpoint: endpoint.into(),
            region: "sfo3".into(),
            bucket: "synthetic".into(),
            access_key_id: "synthetic".into(),
            secret_access_key: "synthetic".into(),
            allow_http: false,
            virtual_hosted_style,
        };
        let result = s3_endpoint(&config);
        match expected {
            Some(expected) => assert_eq!(result.unwrap(), expected, "{name}"),
            None => assert!(matches!(result, Err(Error::Invalid(_))), "{name}"),
        }
    }
}

#[test]
fn plaintext_http_s3_endpoint_requires_loopback_host() {
    for (endpoint, expected_ok) in [
        ("http://127.0.0.1:9000", true),
        ("http://localhost:9000", true),
        ("http://[::1]:9000", true),
        ("http://synthetic.invalid", false),
        ("http://10.0.0.5:9000", false),
    ] {
        let result = ObjectStoreBlob::s3(S3Config {
            endpoint: endpoint.into(),
            region: "us-east-1".into(),
            bucket: "synthetic".into(),
            access_key_id: "synthetic".into(),
            secret_access_key: "synthetic".into(),
            allow_http: true,
            virtual_hosted_style: false,
        });
        if expected_ok {
            assert!(
                result.is_ok(),
                "loopback endpoint {endpoint} should be accepted"
            );
        } else {
            assert!(
                matches!(result, Err(Error::Invalid(_))),
                "non-loopback HTTP endpoint {endpoint} should fail with Error::Invalid"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn checkpoint_admission_shares_pending_slots_and_attributes_blockers() {
    let budget = ImmutableIoBudget::with_bounded_checkpoint_admission(1)
        .unwrap()
        .with_admission_trace();
    let store = ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&budget);
    let sibling =
        ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&store.io_budget());
    let id = IndexId {
        tenant: "test".into(),
        index: "hot".into(),
    };
    let key = s3v_format::layout::slot_key(&id, 1).unwrap();
    let wal = store.put(&key, Bytes::from_static(b"wal")).await.unwrap();
    let out = format!(
        "{}/manifest",
        s3v_format::layout::checkpoint_prefix(&id, uuid::Uuid::new_v4()).unwrap()
    );
    let read = with_io_owner(IoOwner::HotQuery, async {
        budget.try_owned_pending().unwrap()
    })
    .await;
    let point = with_io_owner(IoOwner::PointRead, async {
        budget.try_owned_pending().unwrap()
    })
    .await;
    let active = with_io_owner(IoOwner::HotQuery, budget.acquire_owned_active_at(None))
        .await
        .unwrap();
    assert_eq!(budget.capacity(), (1, 2));
    let mut queued = Box::pin(with_checkpoint_build_index(&id, store.get(&wal)));
    assert!(futures::poll!(&mut queued).is_pending());
    let write = || sibling.prepare_put(&out, Bytes::from_static(b"output"));
    assert!(matches!(
        with_checkpoint_build_index(&id, write()).await,
        Err(Error::Capacity(_))
    ));
    let (samples, dropped) = budget.take_checkpoint_admission_samples();
    assert_eq!(dropped, 0);
    assert_eq!(samples.len(), 2);
    assert_eq!(
        (samples[0].operation, samples[0].outcome),
        ("wal_get", "waiting")
    );
    assert_eq!(
        (samples[1].operation, samples[1].outcome),
        ("checkpoint_put", "waiter_busy")
    );
    assert_eq!((samples[0].pending_used, samples[0].active_used), (2, 1));
    assert_eq!(samples[0].holders[&IoOwner::HotQuery].active, 1);
    assert_eq!(samples[0].holders[&IoOwner::PointRead].pending, 1);
    drop(queued);
    assert!(matches!(
        sibling
            .put(&out, Bytes::from_static(b"outside build"))
            .await,
        Err(Error::Capacity(_))
    ));
    assert!(matches!(
        with_checkpoint_build_index(&id, write()).await,
        Err(Error::Capacity(_))
    ));
    let (samples, _) = budget.take_checkpoint_admission_samples();
    assert_eq!(samples.last().unwrap().outcome, "wait_failed");
    let mut queued = Box::pin(with_checkpoint_build_index(&id, write()));
    assert!(futures::poll!(&mut queued).is_pending());
    drop(point);
    assert!(futures::poll!(&mut queued).is_pending());
    drop(active);
    let prepared = queued.await.unwrap();
    assert_eq!(budget.available_pending(), 0);
    drop(prepared);
    drop(read);
    assert_eq!(budget.available_pending(), 2);
    let (samples, _) = budget.take_checkpoint_admission_samples();
    assert_eq!(samples.last().unwrap().outcome, "admitted");
}

#[tokio::test(start_paused = true)]
async fn retirement_root_wait_shares_checkpoint_slot_and_stays_in_index() {
    let budget = ImmutableIoBudget::with_bounded_checkpoint_admission(1)
        .unwrap()
        .with_admission_trace();
    let store = ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&budget);
    let id = IndexId {
        tenant: "test".into(),
        index: "hot".into(),
    };
    let other = IndexId {
        tenant: "other".into(),
        index: "hot".into(),
    };
    let root = store
        .put(
            "v1/tenants/test/indexes/hot/slot-roots/00000000000000000001/ff",
            Bytes::from_static(b"root"),
        )
        .await
        .unwrap();
    let wal = store
        .put(
            &s3v_format::layout::slot_key(&id, 1).unwrap(),
            Bytes::from_static(b"payload"),
        )
        .await
        .unwrap();
    let a = budget.try_owned_pending().unwrap();
    let b = budget.try_owned_pending().unwrap();
    assert!(matches!(
        with_wal_retirement_index(&id, false, store.get(&root)).await,
        Err(Error::Capacity(_))
    ));
    assert!(matches!(
        with_wal_retirement_index(&other, true, store.get(&root)).await,
        Err(Error::Capacity(_))
    ));
    assert!(matches!(
        with_wal_retirement_index(&id, true, store.get(&wal)).await,
        Err(Error::Capacity(_))
    ));
    let mut queued = Box::pin(with_wal_retirement_index(&id, true, store.get(&root)));
    assert!(futures::poll!(&mut queued).is_pending());
    assert!(matches!(
        with_checkpoint_build_index(&id, store.get(&wal)).await,
        Err(Error::Capacity(_))
    ));
    drop(a);
    assert_eq!(queued.await.unwrap(), Bytes::from_static(b"root"));
    drop(b);
    assert_eq!(budget.available_pending(), 2);
    let (samples, dropped) = budget.take_checkpoint_admission_samples();
    assert_eq!(dropped, 0);
    assert_eq!(
        samples
            .iter()
            .map(|s| (s.operation, s.outcome))
            .collect::<Vec<_>>(),
        [
            ("retirement_root_get", "refused_immediately"),
            ("retirement_root_get", "waiting"),
            ("wal_get", "waiter_busy"),
            ("retirement_root_get", "admitted")
        ]
    );
}

#[tokio::test]
async fn checkpoint_wal_reserve_shares_total_capacity_and_releases_on_cancel() {
    let budget = ImmutableIoBudget::with_checkpoint_wal_reserve(1, true).unwrap();
    let store = ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&budget);
    let other =
        ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&store.io_budget());
    let id = IndexId {
        tenant: "test".into(),
        index: "hot".into(),
    };
    let key = s3v_format::layout::slot_key(&id, 1).unwrap();
    let wal = store.put(&key, Bytes::from_static(b"wal")).await.unwrap();
    let page = store
        .put("page", Bytes::from_static(b"page"))
        .await
        .unwrap();
    let ordinary = budget.pending_owner().try_acquire_owned().unwrap();
    let active = budget.active_owner().try_acquire_owned().unwrap();
    assert_eq!(budget.capacity(), (1, 2));
    assert_eq!(budget.available_pending(), 1);
    assert!(matches!(store.get(&wal).await, Err(Error::Capacity(_))));
    assert!(matches!(
        with_checkpoint_build_index(&id, store.get(&page)).await,
        Err(Error::Capacity(_))
    ));
    let other_id = IndexId {
        index: "peer".into(),
        ..id.clone()
    };
    assert!(matches!(
        with_checkpoint_build_index(&other_id, store.get(&wal)).await,
        Err(Error::Capacity(_))
    ));
    let mut waiting = Box::pin(with_checkpoint_build_index(&id, store.get(&wal)));
    assert!(poll!(&mut waiting).is_pending());
    assert_eq!(budget.available_pending(), 0);
    assert!(matches!(
        with_checkpoint_build_index(&id, other.get(&wal)).await,
        Err(Error::Capacity(_))
    ));
    drop(waiting);
    assert_eq!(budget.available_pending(), 1);
    drop(active);
    assert_eq!(
        with_checkpoint_build_index(&id, store.get(&wal))
            .await
            .unwrap(),
        Bytes::from_static(b"wal")
    );
    assert_eq!(budget.checkpoint_wal_grants(), (2, 2));
    drop(ordinary);
    assert_eq!(budget.available_pending(), 2);
}

#[tokio::test]
async fn pending_call_capacity_is_bounded_before_io() {
    let store =
        ObjectStoreBlob::with_limits(Arc::new(InMemory::new()), 1, Duration::from_secs(1)).unwrap();
    let permit = store.permits.acquire().await.unwrap();
    let mut first = Box::pin(store.put("first", Bytes::new()));
    let mut second = Box::pin(store.put("second", Bytes::new()));
    assert!(poll!(&mut first).is_pending());
    assert!(poll!(&mut second).is_pending());
    assert!(matches!(
        store.put("third", Bytes::new()).await,
        Err(Error::Capacity(_))
    ));
    drop(first);
    drop(second);
    drop(permit);
    // Cancellation releases admission and active permits immediately.
    let reference = store.put("third", Bytes::new()).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), Bytes::new());
}

#[tokio::test(start_paused = true)]
async fn shared_budget_keeps_adapter_prepared_upload_ownership() {
    let store = ObjectStoreBlob::with_limits(Arc::new(InMemory::new()), 1, Duration::from_secs(30))
        .unwrap();
    let sibling =
        ObjectStoreBlob::with_limits(Arc::new(InMemory::new()), 1, Duration::from_secs(30))
            .unwrap();
    let owner = sibling.owner;
    let writes = sibling.writes.clone();
    let timeout = sibling.timeout;
    let sibling = sibling.with_shared_io_budget(&store.io_budget());
    assert_eq!(sibling.owner, owner);
    assert_eq!(sibling.timeout, timeout);
    assert!(Arc::ptr_eq(&sibling.writes, &writes));

    let key = "v1/tenants/synthetic/indexes/index/wal/shared-budget";
    let payload = Bytes::from_static(b"shared immutable I/O");
    let foreign = sibling.prepare_put(key, payload.clone()).await.unwrap();
    assert!(store.shares_io_budget(&sibling.io_budget()));
    assert_eq!(store.admission.available_permits(), 1);
    assert!(matches!(
        store.put_prepared(foreign).await,
        Err(Error::Invalid(message)) if message == "prepared object belongs to another adapter"
    ));
    assert_eq!(store.admission.available_permits(), 2);

    let prepared = sibling.prepare_put(key, payload.clone()).await.unwrap();
    let reference = sibling.put_prepared(prepared).await.unwrap();
    assert_eq!(sibling.get(&reference).await.unwrap(), payload);
    assert_eq!(store.permits.available_permits(), 1);
    assert_eq!(store.admission.available_permits(), 2);

    let expired = sibling.prepare_put(key, payload).await.unwrap();
    tokio::time::advance(Duration::from_secs(30)).await;
    assert!(matches!(
        sibling.put_prepared(expired).await,
        Err(Error::Dependency(message)) if message == "prepared upload expired before transfer"
    ));
    assert_eq!(store.admission.available_permits(), 2);
}

#[tokio::test(start_paused = true)]
async fn write_deadline_is_unknown_and_read_deadline_is_dependency_error() {
    let store =
        ObjectStoreBlob::with_limits(Arc::new(InMemory::new()), 1, Duration::from_millis(1))
            .unwrap();
    let reference = ObjectRef {
        key: "waiting".into(),
        bytes: 16,
        sha256: "0".repeat(64),
    };
    let _permit = store.permits.acquire().await.unwrap();
    assert!(matches!(
        store.put("waiting", Bytes::new()).await,
        Err(Error::UnknownOutcome)
    ));
    assert!(matches!(
        store.get(&reference).await,
        Err(Error::Dependency(message)) if message == "object read deadline exceeded"
    ));
    let sibling =
        ObjectStoreBlob::with_limits(Arc::new(InMemory::new()), 1, Duration::from_millis(1))
            .unwrap()
            .with_shared_io_budget(&store.io_budget());
    assert!(matches!(
        sibling.get(&reference).await,
        Err(Error::Dependency(message)) if message == "object read deadline exceeded"
    ));
    assert!(sibling.shares_io_budget(&store.io_budget()));
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "deadline".into(),
    };
    let deletion_ref = ObjectRef {
        key: format!(
            "v1/tenants/synthetic/indexes/deadline/wal/{}",
            uuid::Uuid::new_v4()
        ),
        ..reference
    };
    assert!(matches!(
        store.delete(&id, &deletion_ref).await,
        Err(Error::UnknownOutcome)
    ));
    assert_eq!(store.admission.available_permits(), 2);
}

#[tokio::test]
async fn key_locks_reclaim_dead_entries_after_drop_and_contention() {
    let store = ObjectStoreBlob::new(Arc::new(InMemory::new()));
    assert_eq!(store.writes.len(), 0);

    {
        let first = store.writes.acquire("k1");
        let second = store.writes.acquire("k2");
        assert_eq!(store.writes.len(), 2);

        let contended = store.writes.acquire("k1");
        assert_eq!(store.writes.len(), 2);
        assert!(Arc::ptr_eq(&first.lock, &contended.lock));

        drop(first);
        // Contended holder keeps the same entry alive until the last handle drops.
        assert_eq!(store.writes.len(), 2);
        drop(contended);
        assert_eq!(store.writes.len(), 1);
        drop(second);
    }
    assert_eq!(store.writes.len(), 0);

    for i in 0..128 {
        let key = format!("v1/tenants/synthetic/indexes/index/wal/reclaim-{i}");
        store
            .put(&key, Bytes::from_static(b"payload"))
            .await
            .unwrap();
    }
    assert_eq!(store.writes.len(), 0);
}

#[tokio::test(start_paused = true)]
async fn lane_fairness_reserves_priority_pending_slots_and_paces_background_and_queries() {
    let budget = ImmutableIoBudget::with_concurrency(8)
        .unwrap()
        .with_admission_trace();
    assert_eq!(budget.capacity(), (8, 16));
    assert_eq!(
        budget
            .background_pending
            .as_ref()
            .map(|s| s.available_permits()),
        Some(2)
    );
    assert_eq!(
        budget.query_pending.as_ref().map(|s| s.available_permits()),
        Some(8)
    );

    let store = ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&budget);
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "fairness".into(),
    };
    let reference = store
        .put(
            "v1/tenants/synthetic/indexes/fairness/wal/cut",
            Bytes::from_static(b"cut"),
        )
        .await
        .unwrap();
    let delete_refs: Vec<_> = futures::future::try_join_all((0..4).map(|i| {
        let store = &store;
        let id = &id;
        async move {
            let key = s3v_format::layout::slot_key(id, (i + 1) as u64).unwrap();
            store.put(&key, Bytes::from_static(b"retire")).await
        }
    }))
    .await
    .unwrap();

    // Hold all 8 active permits so admitted calls remain parked in pending admission.
    let active = budget.active_owner().try_acquire_many_owned(8).unwrap();

    // 1. 8 HotQuery calls saturate query_pending (8/8) and leave 8 pending free.
    let mut hot_queries = Vec::new();
    for _ in 0..8 {
        let mut fut = Box::pin(with_io_owner(IoOwner::HotQuery, store.get(&reference)));
        assert!(poll!(&mut fut).is_pending());
        hot_queries.push(fut);
    }
    assert_eq!(budget.available_pending(), 8);

    // 2. A 9th HotQuery without SNAPSHOT_PENDING_WAIT fails fast without consuming reserved slots.
    assert!(matches!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference)).await,
        Err(Error::Capacity(_))
    ));
    assert_eq!(budget.available_pending(), 8);

    // 3. 2 CheckpointBuild uploads take background_pending (2/2) -> total 10/16 used, leaving 6 free.
    let mut cp_puts = Vec::new();
    for i in 0..2 {
        let key = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-0000-0000-000000000001/records/{i}",
            id.tenant, id.index
        );
        let mut fut = Box::pin(async {
            let key = key;
            with_checkpoint_build_index(&id, store.put(&key, Bytes::from_static(b"cp"))).await
        });
        assert!(poll!(&mut fut).is_pending());
        cp_puts.push(fut);
    }
    assert_eq!(budget.available_pending(), 6);

    // 4. A 3rd CheckpointBuild upload awaits background_pending instead of failing with Capacity.
    let third_cp_key = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-0000-0000-000000000001/records/2",
        id.tenant, id.index
    );
    let mut third_cp = Box::pin(with_checkpoint_build_index(
        &id,
        store.put(&third_cp_key, Bytes::from_static(b"cp-3")),
    ));
    assert!(poll!(&mut third_cp).is_pending());
    assert_eq!(budget.available_pending(), 6);

    // 5. A 9th HotQuery WITH SNAPSHOT_PENDING_WAIT awaits query_pending without touching the 6 reserved slots.
    let mut paced_query = Box::pin(with_snapshot_pending_wait(
        Duration::from_millis(25),
        with_io_owner(IoOwner::HotQuery, store.get(&reference)),
    ));
    assert!(poll!(&mut paced_query).is_pending());
    assert_eq!(budget.available_pending(), 6);

    // 6. Publication (3) and PointRead (3) immediately acquire all 6 remaining reserved slots!
    let mut priority = Vec::new();
    for i in 0..3 {
        let key = format!("v1/tenants/{}/indexes/{}/wal/pub-{i}", id.tenant, id.index);
        let mut put_fut = Box::pin(async {
            let key = key;
            with_io_owner(
                IoOwner::Publication,
                store.put(&key, Bytes::from_static(b"pub")),
            )
            .await
        });
        assert!(poll!(&mut put_fut).is_pending());
        priority.push(put_fut);
    }
    let mut point_reads = Vec::new();
    for _ in 0..3 {
        let mut get_fut = Box::pin(with_io_owner(IoOwner::PointRead, store.get(&reference)));
        assert!(poll!(&mut get_fut).is_pending());
        point_reads.push(get_fut);
    }
    assert_eq!(budget.available_pending(), 0);

    // Release active permits: drive all admitted and paced operations concurrently so
    // Tokio's FIFO active semaphore never stalls behind unpolled waiters.
    drop(active);
    let (hot_res, paced_res, cp_res, third_cp_res, pub_res, point_res) = tokio::join!(
        futures::future::try_join_all(hot_queries),
        paced_query,
        futures::future::try_join_all(cp_puts),
        third_cp,
        futures::future::try_join_all(priority),
        futures::future::try_join_all(point_reads),
    );
    for body in hot_res.unwrap() {
        assert_eq!(body.as_ref(), b"cut");
    }
    assert_eq!(paced_res.unwrap().as_ref(), b"cut");
    cp_res.unwrap();
    third_cp_res.unwrap();
    pub_res.unwrap();
    for body in point_res.unwrap() {
        assert_eq!(body.as_ref(), b"cut");
    }
    assert_eq!(budget.available_pending(), 16);

    // 7. 3 concurrent Cleanup deletes pace smoothly through background_pending (2) without Capacity errors.
    let active = budget.active_owner().try_acquire_many_owned(8).unwrap();
    let mut cleanups = Vec::new();
    for obj in &delete_refs[..3] {
        let mut fut = Box::pin(with_io_owner(IoOwner::Cleanup, store.delete(&id, obj)));
        assert!(poll!(&mut fut).is_pending());
        cleanups.push(fut);
    }
    // Only 2 of 3 Cleanup deletes entered shared pending; 3rd waits on background_pending.
    assert_eq!(budget.available_pending(), 14);
    drop(active);
    for fut in cleanups.drain(..) {
        fut.await.unwrap();
    }
    assert_eq!(budget.available_pending(), 16);

    // 8. When shared pending is temporarily saturated (16/16), Query fails fast without waiting on
    // self.admission/snapshot_waiters, while Cleanup awaits self.admission cleanly up to 200ms.
    let held_pending = budget.pending_owner().try_acquire_many_owned(16).unwrap();
    let mut query_on_full = Box::pin(with_snapshot_pending_wait(
        Duration::from_millis(25),
        with_io_owner(IoOwner::HotQuery, store.get(&reference)),
    ));
    assert!(matches!(
        poll!(&mut query_on_full),
        std::task::Poll::Ready(Err(Error::Capacity(_)))
    ));
    let mut blocked_cleanup = Box::pin(with_io_owner(
        IoOwner::Cleanup,
        store.delete(&id, &delete_refs[3]),
    ));
    assert!(poll!(&mut blocked_cleanup).is_pending());
    drop(held_pending);
    blocked_cleanup.await.unwrap();
    assert_eq!(budget.available_pending(), 16);
}

#[tokio::test(start_paused = true)]
async fn lane_fairness_preserves_small_budget_semantics() {
    let budget = ImmutableIoBudget::with_concurrency(1).unwrap();
    assert_eq!(budget.capacity(), (1, 2));
    assert!(budget.background_pending.is_none());
    assert!(budget.query_pending.is_none());

    let store = ObjectStoreBlob::new(Arc::new(InMemory::new())).with_shared_io_budget(&budget);
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "small".into(),
    };
    let reference = store
        .put("wal/small", Bytes::from_static(b"small"))
        .await
        .unwrap();
    let active = budget.active_owner().try_acquire_owned().unwrap();
    let mut q = Box::pin(with_io_owner(IoOwner::HotQuery, store.get(&reference)));
    let mut cp = Box::pin(with_checkpoint_build_index(
        &id,
        store.put("checkpoints/cp", Bytes::from_static(b"cp")),
    ));
    assert!(poll!(&mut q).is_pending());
    assert!(poll!(&mut cp).is_pending());
    assert_eq!(budget.available_pending(), 0);
    drop(active);
    assert_eq!(q.await.unwrap().as_ref(), b"small");
    cp.await.unwrap();
    assert_eq!(budget.available_pending(), 2);
}

#[tokio::test]
async fn create_verified_projection_skips_readback_on_confirmed_create_and_verifies_conflicts() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, PutMultipartOptions,
        PutPayload, PutResult, memory::InMemory,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Debug)]
    struct InstrumentedProjectionStore {
        inner: InMemory,
        puts: AtomicUsize,
        gets: AtomicUsize,
        fail_next_put_unknown: AtomicBool,
    }

    impl std::fmt::Display for InstrumentedProjectionStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("InstrumentedProjectionStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for InstrumentedProjectionStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.puts.fetch_add(1, Ordering::SeqCst);
            let result = self.inner.put_opts(location, payload, opts).await?;
            if self.fail_next_put_unknown.swap(false, Ordering::SeqCst) {
                return Err(object_store::Error::Generic {
                    store: "instrumented",
                    source: Box::new(std::io::Error::other("ambiguous post-put")),
                });
            }
            Ok(result)
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            self.inner.get_opts(location, options).await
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
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    let backend = Arc::new(InstrumentedProjectionStore {
        inner: InMemory::new(),
        puts: AtomicUsize::new(0),
        gets: AtomicUsize::new(0),
        fail_next_put_unknown: AtomicBool::new(false),
    });
    let store = ObjectStoreBlob::new(backend.clone()).with_conditional_blobs();
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "proj".into(),
    };
    let key1 =
        s3v_format::layout::slot_cut_object_key(&id, 1, "12d85177-a661-4a3a-9419-b734aa207090")
            .unwrap();
    let payload = Bytes::from_static(b"projection-payload");

    // Confirmed create succeeds with 1 conditional put and 0 readback GETs.
    let created = store
        .create_verified_projection(key1.clone(), payload.clone())
        .await
        .unwrap();
    assert_eq!(backend.puts.load(Ordering::SeqCst), 1);
    assert_eq!(backend.gets.load(Ordering::SeqCst), 0);

    // IdempotencyConflict reads back via observe_object and confirms identical winner.
    let replayed = store
        .create_verified_projection(key1.clone(), payload.clone())
        .await
        .unwrap();
    assert_eq!(replayed, created);
    assert_eq!(backend.gets.load(Ordering::SeqCst), 1);

    // IdempotencyConflict with differing payload rejects cleanly after readback.
    assert!(matches!(
        store
            .create_verified_projection(key1.clone(), Bytes::from_static(b"different"))
            .await,
        Err(Error::IdempotencyConflict)
    ));
    assert_eq!(backend.gets.load(Ordering::SeqCst), 3);

    // Corrupted existing payload at projection key fails closed on readback.
    let key_corrupt =
        s3v_format::layout::slot_cut_object_key(&id, 2, "12d85177-a661-4a3a-9419-b734aa207090")
            .unwrap();
    backend
        .inner
        .put(
            &Path::from(key_corrupt.as_str()),
            Bytes::from_static(b"bad").into(),
        )
        .await
        .unwrap();
    assert!(matches!(
        store
            .create_verified_projection(key_corrupt, payload.clone())
            .await,
        Err(Error::Corrupt(_))
    ));

    // UnknownOutcome recovers via observe_object readback.
    let key_unknown =
        s3v_format::layout::slot_cut_object_key(&id, 3, "12d85177-a661-4a3a-9419-b734aa207090")
            .unwrap();
    backend.fail_next_put_unknown.store(true, Ordering::SeqCst);
    let recovered = store
        .create_verified_projection(key_unknown, payload)
        .await
        .unwrap();
    assert_eq!(recovered.bytes, created.bytes);
}

#[tokio::test(start_paused = true)]
async fn hedged_immutable_get_cuts_tail_latency_and_recovers_errors_within_active_budget() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, PutMultipartOptions,
        PutPayload, PutResult, memory::InMemory,
    };
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    enum GetBehavior {
        Fast,
        Delay(Duration),
        DelayThenError(Duration),
    }

    #[derive(Debug)]
    struct HedgedTestStore {
        inner: InMemory,
        gets: AtomicUsize,
        plan: std::sync::Mutex<VecDeque<GetBehavior>>,
    }

    impl std::fmt::Display for HedgedTestStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("HedgedTestStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for HedgedTestStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            let behavior = self
                .plan
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(GetBehavior::Fast);
            match behavior {
                GetBehavior::Fast => self.inner.get_opts(location, options).await,
                GetBehavior::Delay(d) => {
                    tokio::time::sleep(d).await;
                    self.inner.get_opts(location, options).await
                }
                GetBehavior::DelayThenError(d) => {
                    tokio::time::sleep(d).await;
                    Err(object_store::Error::Generic {
                        store: "hedged-test",
                        source: Box::new(std::io::Error::other("transient io failure")),
                    })
                }
            }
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
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    let backend = Arc::new(HedgedTestStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
        plan: std::sync::Mutex::new(VecDeque::new()),
    });
    let store = ObjectStoreBlob::with_limits(backend.clone(), 2, Duration::from_secs(10))
        .unwrap()
        .with_immutable_get_hedge(Some(Duration::from_millis(100)));
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "hedge".into(),
    };
    let key = s3v_format::layout::wal_key(
        &id,
        uuid::Uuid::parse_str("12d85177-a661-4a3a-9419-b734aa207091").unwrap(),
    )
    .unwrap();
    let payload = Bytes::from_static(b"immutable-hedge-payload");
    let reference = store.put(&key, payload.clone()).await.unwrap();

    // 1. Fast primary fires 0 hedge GETs.
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([GetBehavior::Fast]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 1);

    // 2. Slow primary triggers hedge GET at 100ms and completes via fast hedge.
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([
        GetBehavior::Delay(Duration::from_secs(2)),
        GetBehavior::Fast,
    ]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 2);

    // 3. Primary fails transiently while hedge succeeds.
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([
        GetBehavior::DelayThenError(Duration::from_millis(150)),
        GetBehavior::Delay(Duration::from_millis(100)),
    ]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 2);

    // 4. Saturated active permit budget (only 1 free for primary) skips hedging gracefully.
    let held = store
        .io_budget()
        .active_owner()
        .acquire_owned()
        .await
        .unwrap();
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() =
        VecDeque::from([GetBehavior::Delay(Duration::from_millis(250))]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 1);
    drop(held);
}

#[tokio::test(start_paused = true)]
async fn hedged_immutable_get_respects_foreground_budget_slowdown_and_probe_gates() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, PutMultipartOptions,
        PutPayload, PutResult, memory::InMemory,
    };
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    enum Step {
        Fast,
        Delay(Duration),
        SlowDownError(Duration),
        CorruptPayload,
    }

    #[derive(Debug)]
    struct ScriptedStore {
        inner: InMemory,
        gets: AtomicUsize,
        plan: std::sync::Mutex<VecDeque<Step>>,
    }

    impl std::fmt::Display for ScriptedStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("ScriptedStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ScriptedStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            let step = self.plan.lock().unwrap().pop_front().unwrap_or(Step::Fast);
            match step {
                Step::Fast => self.inner.get_opts(location, options).await,
                Step::Delay(d) => {
                    tokio::time::sleep(d).await;
                    self.inner.get_opts(location, options).await
                }
                Step::SlowDownError(d) => {
                    tokio::time::sleep(d).await;
                    Err(object_store::Error::Generic {
                        store: "scripted-s3",
                        source: Box::new(std::io::Error::other("503 SlowDown")),
                    })
                }
                Step::CorruptPayload => {
                    let temp = Path::from(format!("{}.corrupt", location.as_ref()));
                    self.inner
                        .put(&temp, Bytes::from_static(b"tampered-bytes").into())
                        .await?;
                    self.inner.get_opts(&temp, options).await
                }
            }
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
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[derive(Default)]
    struct HedgeCounterObserver {
        outcomes: std::sync::Mutex<std::collections::BTreeMap<&'static str, usize>>,
    }

    impl HedgeCounterObserver {
        fn count(&self, label: &str) -> usize {
            *self.outcomes.lock().unwrap().get(label).unwrap_or(&0)
        }
    }

    impl StorageObserver for HedgeCounterObserver {
        fn observe_checkpoint_upload(&self, _bytes: u64) {}
        fn observe_checkpoint_storage_read(&self, _source: &'static str, _bytes: u64) {}
        fn observe_immutable_hedge(&self, outcome: HedgeOutcome) {
            *self
                .outcomes
                .lock()
                .unwrap()
                .entry(outcome.label())
                .or_default() += 1;
        }
    }

    let backend = Arc::new(ScriptedStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
        plan: std::sync::Mutex::new(VecDeque::new()),
    });
    let observer = Arc::new(HedgeCounterObserver::default());
    // Delay below 20 ms clamps cleanly up to 20 ms.
    let store = ObjectStoreBlob::with_limits(backend.clone(), 4, Duration::from_secs(10))
        .unwrap()
        .with_metrics(observer.clone())
        .with_immutable_get_hedge(Some(Duration::from_millis(5)));
    assert_eq!(store.immutable_get_hedge, Some(Duration::from_millis(20)));

    let id = IndexId {
        tenant: "synthetic".into(),
        index: "hedge-gates".into(),
    };
    let key = s3v_format::layout::wal_key(
        &id,
        uuid::Uuid::parse_str("12d85177-a661-4a3a-9419-b734aa207092").unwrap(),
    )
    .unwrap();
    let payload = Bytes::from_static(b"immutable-payload");
    let reference = store.put(&key, payload.clone()).await.unwrap();

    // 1. Mutable slot/claim absence probes and non-foreground owners never hedge.
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([Step::Delay(Duration::from_millis(100))]);
    assert!(
        with_io_owner(IoOwner::HotQuery, store.observe_slot(&id, 1))
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 1);

    for non_foreground in [Some(IoOwner::CheckpointBuild), Some(IoOwner::Cleanup), None] {
        backend.gets.store(0, Ordering::SeqCst);
        *backend.plan.lock().unwrap() = VecDeque::from([Step::Delay(Duration::from_millis(100))]);
        let actual = match non_foreground {
            Some(owner) => with_io_owner(owner, store.get(&reference)).await.unwrap(),
            None => store.get(&reference).await.unwrap(),
        };
        assert_eq!(actual, payload);
        assert_eq!(backend.gets.load(Ordering::SeqCst), 1);
    }

    // 2. Spend initial burst (2 hedges) cleanly: one Won, one Lost (primary wins race).
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() =
        VecDeque::from([Step::Delay(Duration::from_millis(200)), Step::Fast]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 2);
    assert_eq!(observer.count("won"), 1);

    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([
        Step::Delay(Duration::from_millis(30)),
        Step::Delay(Duration::from_millis(200)),
    ]);
    assert_eq!(
        with_io_owner(IoOwner::QuietQuery, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 2);
    assert_eq!(observer.count("lost"), 1);

    // 3. Exhausted token budget suppresses hedges until 10 eligible reads refill 1 token.
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([Step::Delay(Duration::from_millis(100))]);
    assert_eq!(
        with_io_owner(IoOwner::PointRead, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 1);
    assert_eq!(observer.count("suppressed_budget"), 1);

    for _ in 0..8 {
        assert_eq!(
            with_io_owner(IoOwner::HotQuery, store.get(&reference))
                .await
                .unwrap(),
            payload
        );
    }
    // 10th eligible read restores budget and hedges cleanly.
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() =
        VecDeque::from([Step::Delay(Duration::from_millis(200)), Step::Fast]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 2);
    assert_eq!(observer.count("won"), 2);

    // 4. 503 SlowDown enters cooldown and suppresses subsequent hedges until cooldown expires.
    for _ in 0..10 {
        let _ = with_io_owner(IoOwner::HotQuery, store.get(&reference)).await;
    }
    *backend.plan.lock().unwrap() = VecDeque::from([Step::SlowDownError(Duration::ZERO)]);
    assert!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference))
            .await
            .is_err()
    );
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([Step::Delay(Duration::from_millis(100))]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference))
            .await
            .unwrap(),
        payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 1);
    assert_eq!(observer.count("suppressed_slowdown"), 1);

    // After cooldown expires and checksum corrupt payload arrives, read still fails closed.
    tokio::time::advance(Duration::from_secs(6)).await;
    *backend.plan.lock().unwrap() = VecDeque::from([
        Step::Delay(Duration::from_millis(200)),
        Step::CorruptPayload,
    ]);
    assert!(matches!(
        with_io_owner(IoOwner::HotQuery, store.get(&reference)).await,
        Err(Error::Corrupt(_))
    ));
}

#[tokio::test]
async fn io_context_captures_and_restores_across_tokio_spawn() {
    let index = IndexId {
        tenant: "synthetic".into(),
        index: "ctx-idx".into(),
    };
    let captured_in_outer = with_io_owner(
        IoOwner::CheckpointBuild,
        with_checkpoint_build_index(
            &index,
            with_snapshot_pending_wait(Duration::from_millis(75), async {
                let ctx = IoContext::capture();
                let check_idx = index.clone();
                tokio::spawn(ctx.scope(async move {
                    (
                        current_io_owner(),
                        building_checkpoint_for(&check_idx),
                        current_snapshot_pending_wait(),
                    )
                }))
                .await
                .unwrap()
            }),
        ),
    )
    .await;

    assert_eq!(
        captured_in_outer,
        (
            Some(IoOwner::CheckpointBuild),
            true,
            Some(Duration::from_millis(75)),
        )
    );
}

fn synthetic_io_index(name: &str) -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: name.into(),
    }
}

fn ambient_outer_io_context(fenced: bool) -> IoContext {
    IoContext {
        owner: Some(IoOwner::QuietQuery),
        read_scope: Some(11),
        snapshot_pending_wait: Some(Duration::from_millis(25)),
        checkpoint_build: Some((synthetic_io_index("outer-ckpt"), 22)),
        wal_retirement: Some((synthetic_io_index("outer-wal"), true)),
        retirement_visit_id: Some(33),
        fenced_retirement_release: fenced,
    }
}

fn full_inner_io_context() -> IoContext {
    IoContext {
        owner: Some(IoOwner::HotQuery),
        read_scope: Some(101),
        snapshot_pending_wait: Some(Duration::from_millis(75)),
        checkpoint_build: Some((synthetic_io_index("inner-ckpt"), 202)),
        wal_retirement: Some((synthetic_io_index("inner-wal"), false)),
        retirement_visit_id: Some(303),
        fenced_retirement_release: true,
    }
}

#[tokio::test]
async fn io_context_scope_is_send_and_bounded_size() {
    fn assert_send<F: Future + Send>(_: &F) {}

    let empty_ctx = IoContext::default();
    let empty_fut = empty_ctx.scope(async {});
    assert_send(&empty_fut);
    let empty_size = std::mem::size_of_val(&empty_fut);

    let full_ctx = full_inner_io_context();
    let full_fut = full_ctx.clone().scope(async {});
    assert_send(&full_fut);
    let full_size = std::mem::size_of_val(&full_fut);

    eprintln!("IoContext::scope(async {{}}) size_of_val: empty={empty_size}B, full={full_size}B");
    assert!(
        empty_size <= 1024 && full_size <= 1024,
        "IoContext::scope future frame exceeded expected stack budget: empty={empty_size}, full={full_size}"
    );
    assert_eq!(empty_size, full_size);

    let big = [7u8; 4096];
    let raw_big = async move { std::hint::black_box(big[0]) };
    let raw_big_size = std::mem::size_of_val(&raw_big);
    assert!(
        raw_big_size >= 4096,
        "expected >=4KiB captured future, got {raw_big_size}"
    );
    let scoped_big = full_ctx.clone().scope(raw_big);
    let scoped_big_size = std::mem::size_of_val(&scoped_big);
    eprintln!(
        "IoContext::scope(4KiB future) size_of_val: raw={raw_big_size}B, scoped={scoped_big_size}B"
    );
    let max_scoped_size = raw_big_size * 2 + 1024;
    assert!(
        scoped_big_size <= max_scoped_size,
        "IoContext::scope added excessive frame overhead for 4KiB future: raw={raw_big_size}, scoped={scoped_big_size}, max={max_scoped_size}"
    );

    let local_value = 42u64;
    let borrowed = full_ctx
        .clone()
        .scope(async { (&local_value, IoContext::capture()) })
        .await;
    assert_eq!(*borrowed.0, 42);
    assert_eq!(borrowed.1, full_ctx);

    let spawned_empty = tokio::spawn(IoContext::default().scope(async { IoContext::capture() }))
        .await
        .unwrap();
    assert_eq!(spawned_empty, IoContext::default());

    let spawned_full = tokio::spawn(full_ctx.clone().scope(async { IoContext::capture() }))
        .await
        .unwrap();
    assert_eq!(spawned_full, full_ctx);
}

#[tokio::test]
async fn io_context_scope_propagates_and_restores_table_driven() {
    struct Case {
        name: &'static str,
        outer: IoContext,
        scoped: IoContext,
        expected_inside: IoContext,
    }

    let outer_all = ambient_outer_io_context(true);
    let outer_unfenced = ambient_outer_io_context(false);
    let inner_all = full_inner_io_context();

    let cases = [
        Case {
            name: "empty default preserves ambient outer",
            outer: outer_all.clone(),
            scoped: IoContext::default(),
            expected_inside: outer_all.clone(),
        },
        Case {
            name: "owner only propagates from clean ambient",
            outer: IoContext::default(),
            scoped: IoContext {
                owner: inner_all.owner,
                ..Default::default()
            },
            expected_inside: IoContext {
                owner: inner_all.owner,
                ..Default::default()
            },
        },
        Case {
            name: "owner only overrides outer without clobbering others",
            outer: outer_all.clone(),
            scoped: IoContext {
                owner: inner_all.owner,
                ..Default::default()
            },
            expected_inside: IoContext {
                owner: inner_all.owner,
                ..outer_all.clone()
            },
        },
        Case {
            name: "read_scope only propagates from clean ambient",
            outer: IoContext::default(),
            scoped: IoContext {
                read_scope: inner_all.read_scope,
                ..Default::default()
            },
            expected_inside: IoContext {
                read_scope: inner_all.read_scope,
                ..Default::default()
            },
        },
        Case {
            name: "read_scope only overrides outer without clobbering others",
            outer: outer_all.clone(),
            scoped: IoContext {
                read_scope: inner_all.read_scope,
                ..Default::default()
            },
            expected_inside: IoContext {
                read_scope: inner_all.read_scope,
                ..outer_all.clone()
            },
        },
        Case {
            name: "snapshot_pending_wait only propagates from clean ambient",
            outer: IoContext::default(),
            scoped: IoContext {
                snapshot_pending_wait: inner_all.snapshot_pending_wait,
                ..Default::default()
            },
            expected_inside: IoContext {
                snapshot_pending_wait: inner_all.snapshot_pending_wait,
                ..Default::default()
            },
        },
        Case {
            name: "snapshot_pending_wait only overrides outer without clobbering others",
            outer: outer_all.clone(),
            scoped: IoContext {
                snapshot_pending_wait: inner_all.snapshot_pending_wait,
                ..Default::default()
            },
            expected_inside: IoContext {
                snapshot_pending_wait: inner_all.snapshot_pending_wait,
                ..outer_all.clone()
            },
        },
        Case {
            name: "checkpoint_build only propagates from clean ambient",
            outer: IoContext::default(),
            scoped: IoContext {
                checkpoint_build: inner_all.checkpoint_build.clone(),
                ..Default::default()
            },
            expected_inside: IoContext {
                checkpoint_build: inner_all.checkpoint_build.clone(),
                ..Default::default()
            },
        },
        Case {
            name: "checkpoint_build only overrides outer without clobbering others",
            outer: outer_all.clone(),
            scoped: IoContext {
                checkpoint_build: inner_all.checkpoint_build.clone(),
                ..Default::default()
            },
            expected_inside: IoContext {
                checkpoint_build: inner_all.checkpoint_build.clone(),
                ..outer_all.clone()
            },
        },
        Case {
            name: "wal_retirement only propagates from clean ambient",
            outer: IoContext::default(),
            scoped: IoContext {
                wal_retirement: inner_all.wal_retirement.clone(),
                ..Default::default()
            },
            expected_inside: IoContext {
                wal_retirement: inner_all.wal_retirement.clone(),
                ..Default::default()
            },
        },
        Case {
            name: "wal_retirement only overrides outer without clobbering others",
            outer: outer_all.clone(),
            scoped: IoContext {
                wal_retirement: inner_all.wal_retirement.clone(),
                ..Default::default()
            },
            expected_inside: IoContext {
                wal_retirement: inner_all.wal_retirement.clone(),
                ..outer_all.clone()
            },
        },
        Case {
            name: "retirement_visit_id only propagates from clean ambient",
            outer: IoContext::default(),
            scoped: IoContext {
                retirement_visit_id: inner_all.retirement_visit_id,
                ..Default::default()
            },
            expected_inside: IoContext {
                retirement_visit_id: inner_all.retirement_visit_id,
                ..Default::default()
            },
        },
        Case {
            name: "retirement_visit_id only overrides outer without clobbering others",
            outer: outer_all.clone(),
            scoped: IoContext {
                retirement_visit_id: inner_all.retirement_visit_id,
                ..Default::default()
            },
            expected_inside: IoContext {
                retirement_visit_id: inner_all.retirement_visit_id,
                ..outer_all.clone()
            },
        },
        Case {
            name: "fenced_retirement_release only propagates from clean ambient",
            outer: IoContext::default(),
            scoped: IoContext {
                fenced_retirement_release: true,
                ..Default::default()
            },
            expected_inside: IoContext {
                fenced_retirement_release: true,
                ..Default::default()
            },
        },
        Case {
            name: "fenced_retirement_release only sets flag without clobbering other outer fields",
            outer: outer_unfenced.clone(),
            scoped: IoContext {
                fenced_retirement_release: true,
                ..Default::default()
            },
            expected_inside: IoContext {
                fenced_retirement_release: true,
                ..outer_unfenced.clone()
            },
        },
        Case {
            name: "all seven fields populated override outer and restore on exit",
            outer: outer_all.clone(),
            scoped: inner_all.clone(),
            expected_inside: inner_all.clone(),
        },
    ];

    for case in cases {
        let name = case.name;
        let outer_expected = case.outer.clone();
        let scoped = case.scoped.clone();
        let (inside, after) = case
            .outer
            .scope(async move {
                let inside = scoped.scope(async { IoContext::capture() }).await;
                let after = IoContext::capture();
                (inside, after)
            })
            .await;

        assert_eq!(inside, case.expected_inside, "{name}: inside mismatch");
        assert_eq!(after, outer_expected, "{name}: outer restore mismatch");
    }
}

#[tokio::test]
async fn io_context_scope_cancellation_destructor_observes_expected_context_and_restores_ambient() {
    use std::pin::Pin;
    use std::sync::Mutex;
    use std::task::{Context, Poll, Waker};

    struct PendingCaptureOnDrop {
        observed: Arc<Mutex<Option<IoContext>>>,
    }

    impl Future for PendingCaptureOnDrop {
        type Output = ();

        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
            Poll::Pending
        }
    }

    impl Drop for PendingCaptureOnDrop {
        fn drop(&mut self) {
            *self.observed.lock().expect("observed lock") = Some(IoContext::capture());
        }
    }

    let outer = ambient_outer_io_context(true);
    let inner = full_inner_io_context();

    // 1. Cancellation before first poll: lazy async scope must destroy the inner future
    // under the ambient context without exposing unpolled captured inner fields.
    let pre_poll_observed = Arc::new(Mutex::new(None));
    let (pre_poll_drop_ctx, pre_poll_after) = outer
        .clone()
        .scope(async {
            let scoped = inner.clone().scope(PendingCaptureOnDrop {
                observed: Arc::clone(&pre_poll_observed),
            });
            drop(scoped);
            let dropped_under = pre_poll_observed
                .lock()
                .expect("observed lock")
                .take()
                .expect("drop must have run before first poll");
            (dropped_under, IoContext::capture())
        })
        .await;
    assert_eq!(pre_poll_drop_ctx, outer);
    assert_eq!(pre_poll_after, outer);

    // 2. Cancellation after `Poll::Pending`: destructor sees captured inner fields while
    // dropping, and outer ambient context is restored cleanly afterward.
    let post_poll_observed = Arc::new(Mutex::new(None));
    let (post_poll_drop_ctx, post_poll_after) = outer
        .clone()
        .scope(async {
            let mut scoped = Box::pin(inner.clone().scope(PendingCaptureOnDrop {
                observed: Arc::clone(&post_poll_observed),
            }));
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            assert!(scoped.as_mut().poll(&mut cx).is_pending());
            drop(scoped);
            let dropped_under = post_poll_observed
                .lock()
                .expect("observed lock")
                .take()
                .expect("drop must have run after Pending");
            (dropped_under, IoContext::capture())
        })
        .await;
    assert_eq!(post_poll_drop_ctx, inner);
    assert_eq!(post_poll_after, outer);
}

#[tokio::test]
async fn io_context_individual_helpers_preserve_unrelated_ambient_fields() {
    let outer = ambient_outer_io_context(false);
    let ckpt_idx = synthetic_io_index("helper-ckpt");
    let wal_idx = synthetic_io_index("helper-wal");

    let (
        inside_owner,
        (inside_read, read_id),
        inside_zero_wait,
        inside_wait,
        inside_ckpt,
        inside_wal,
        inside_visit,
        inside_fenced,
        after_all,
    ) = outer
        .clone()
        .scope(async {
            let inside_owner =
                with_io_owner(IoOwner::Publication, async { IoContext::capture() }).await;
            let (inside_read, read_id) = with_read_io_scope(async { IoContext::capture() }).await;
            let inside_zero_wait =
                with_snapshot_pending_wait(Duration::ZERO, async { IoContext::capture() }).await;
            let inside_wait = with_snapshot_pending_wait(Duration::from_millis(90), async {
                IoContext::capture()
            })
            .await;
            let inside_ckpt =
                with_checkpoint_build_index(&ckpt_idx, async { IoContext::capture() }).await;
            let inside_wal =
                with_wal_retirement_index(&wal_idx, false, async { IoContext::capture() }).await;
            let inside_visit = trace_retirement_visit(async { IoContext::capture() }).await;
            let inside_fenced =
                with_fenced_retirement_release(async { IoContext::capture() }).await;
            (
                inside_owner,
                (inside_read, read_id),
                inside_zero_wait,
                inside_wait,
                inside_ckpt,
                inside_wal,
                inside_visit,
                inside_fenced,
                IoContext::capture(),
            )
        })
        .await;

    assert_eq!(
        inside_owner,
        IoContext {
            owner: Some(IoOwner::Publication),
            ..outer.clone()
        }
    );
    assert_eq!(
        inside_read,
        IoContext {
            read_scope: Some(read_id),
            ..outer.clone()
        }
    );
    assert_eq!(inside_zero_wait, outer);
    assert_eq!(
        inside_wait,
        IoContext {
            snapshot_pending_wait: Some(Duration::from_millis(90)),
            ..outer.clone()
        }
    );
    assert_eq!(
        inside_ckpt.checkpoint_build.as_ref().map(|(id, _)| id),
        Some(&ckpt_idx)
    );
    assert_eq!(
        IoContext {
            checkpoint_build: outer.checkpoint_build.clone(),
            ..inside_ckpt
        },
        outer
    );
    assert_eq!(
        inside_wal,
        IoContext {
            wal_retirement: Some((wal_idx, false)),
            ..outer.clone()
        }
    );
    assert!(inside_visit.retirement_visit_id.is_some());
    assert_eq!(
        IoContext {
            retirement_visit_id: outer.retirement_visit_id,
            ..inside_visit
        },
        outer
    );
    assert_eq!(
        inside_fenced,
        IoContext {
            fenced_retirement_release: true,
            ..outer.clone()
        }
    );
    assert_eq!(after_all, outer);
}

#[tokio::test]
async fn io_context_partial_scope_dynamically_inherits_changing_ambient_across_polls_and_drop() {
    use std::future::poll_fn;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::pin::Pin;
    use std::sync::Mutex;
    use std::task::{Context, Poll, Waker};

    struct MultiPollCapture {
        remaining_pending: usize,
        poll_captures: Arc<Mutex<Vec<IoContext>>>,
        drop_capture: Arc<Mutex<Option<IoContext>>>,
    }

    impl Future for MultiPollCapture {
        type Output = IoContext;

        fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
            let captured = IoContext::capture();
            self.poll_captures
                .lock()
                .expect("poll lock")
                .push(captured.clone());
            if self.remaining_pending > 0 {
                self.remaining_pending -= 1;
                Poll::Pending
            } else {
                Poll::Ready(captured)
            }
        }
    }

    impl Drop for MultiPollCapture {
        fn drop(&mut self) {
            *self.drop_capture.lock().expect("drop lock") = Some(IoContext::capture());
        }
    }

    let ckpt_a = ambient_outer_io_context(true);
    let mut ckpt_b = ambient_outer_io_context(false);
    ckpt_b.checkpoint_build = Some((synthetic_io_index("ckpt-B"), 99));
    let mut ckpt_c = ambient_outer_io_context(false);
    ckpt_c.checkpoint_build = Some((synthetic_io_index("ckpt-C"), 333));

    for use_helper in [false, true] {
        let poll_captures = Arc::new(Mutex::new(Vec::new()));
        let drop_capture = Arc::new(Mutex::new(None));
        let inner = MultiPollCapture {
            remaining_pending: 3,
            poll_captures: Arc::clone(&poll_captures),
            drop_capture: Arc::clone(&drop_capture),
        };
        let mut scoped: Pin<Box<dyn Future<Output = IoContext> + Send>> = if use_helper {
            Box::pin(with_io_owner(IoOwner::HotQuery, inner))
        } else {
            Box::pin(
                IoContext {
                    owner: Some(IoOwner::HotQuery),
                    ..Default::default()
                }
                .scope(inner),
            )
        };

        // Poll #1 under ckpt_a
        let poll1 = ckpt_a
            .clone()
            .scope(poll_fn(|cx| {
                Poll::Ready(scoped.as_mut().poll(cx).is_pending())
            }))
            .await;
        assert!(poll1);
        assert_eq!(IoContext::capture(), IoContext::default());

        // Poll #2 under ckpt_b (different checkpoint_build + unfenced)
        let poll2 = ckpt_b
            .clone()
            .scope(poll_fn(|cx| {
                Poll::Ready(scoped.as_mut().poll(cx).is_pending())
            }))
            .await;
        assert!(poll2);

        // Poll #3 under empty ambient (no checkpoint_build)
        assert!(poll_fn(|cx| Poll::Ready(scoped.as_mut().poll(cx).is_pending())).await);

        // Cancel while still Pending under ckpt_c: destructor must observe HotQuery + ckpt_c
        let after_drop = ckpt_c
            .clone()
            .scope(async move {
                drop(scoped);
                IoContext::capture()
            })
            .await;
        assert_eq!(after_drop, ckpt_c);

        let polls = poll_captures.lock().expect("poll lock");
        assert_eq!(polls.len(), 3);
        assert_eq!(
            polls[0],
            IoContext {
                owner: Some(IoOwner::HotQuery),
                ..ckpt_a.clone()
            }
        );
        assert_eq!(
            polls[1],
            IoContext {
                owner: Some(IoOwner::HotQuery),
                ..ckpt_b.clone()
            }
        );
        assert_eq!(
            polls[2],
            IoContext {
                owner: Some(IoOwner::HotQuery),
                ..Default::default()
            }
        );
        let dropped = drop_capture
            .lock()
            .expect("drop lock")
            .take()
            .expect("cancelled inner future must drop");
        assert_eq!(
            dropped,
            IoContext {
                owner: Some(IoOwner::HotQuery),
                ..ckpt_c.clone()
            }
        );
    }

    // Normal Ready completion under changing ambient + drop visibility
    let ready_polls = Arc::new(Mutex::new(Vec::new()));
    let ready_drop = Arc::new(Mutex::new(None));
    let mut ready_fut = Box::pin(
        IoContext {
            owner: Some(IoOwner::HotQuery),
            ..Default::default()
        }
        .scope(MultiPollCapture {
            remaining_pending: 1,
            poll_captures: Arc::clone(&ready_polls),
            drop_capture: Arc::clone(&ready_drop),
        }),
    );
    assert!(
        ckpt_a
            .clone()
            .scope(poll_fn(|cx| Poll::Ready(
                ready_fut.as_mut().poll(cx).is_pending()
            )))
            .await
    );
    let ready_out = ckpt_b
        .clone()
        .scope(poll_fn(|cx| match ready_fut.as_mut().poll(cx) {
            Poll::Ready(out) => Poll::Ready(out),
            Poll::Pending => panic!("expected Ready on second poll"),
        }))
        .await;
    drop(ready_fut);
    assert_eq!(
        ready_out,
        IoContext {
            owner: Some(IoOwner::HotQuery),
            ..ckpt_b.clone()
        }
    );
    assert_eq!(
        ready_drop.lock().expect("drop lock").take(),
        Some(IoContext {
            owner: Some(IoOwner::HotQuery),
            ..ckpt_b.clone()
        })
    );
    assert_eq!(IoContext::capture(), IoContext::default());

    // Panic inside poll unwinds cleanly without leaving stale TLS overrides behind.
    struct PanicOnPoll;
    impl Future for PanicOnPoll {
        type Output = ();
        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
            panic!("synthetic poll panic");
        }
    }
    let panic_drop = Arc::new(Mutex::new(None));
    struct RecordAmbientOnDrop(Arc<Mutex<Option<IoContext>>>);
    impl Drop for RecordAmbientOnDrop {
        fn drop(&mut self) {
            *self.0.lock().expect("drop lock") = Some(IoContext::capture());
        }
    }
    let mut panic_fut = Box::pin(
        IoContext {
            owner: Some(IoOwner::HotQuery),
            ..Default::default()
        }
        .scope(async {
            let _rec = RecordAmbientOnDrop(Arc::clone(&panic_drop));
            PanicOnPoll.await;
        }),
    );
    let unwind_result = ckpt_a
        .clone()
        .scope(async {
            let res = catch_unwind(AssertUnwindSafe(|| {
                let waker = Waker::noop();
                let mut cx = Context::from_waker(waker);
                let _ = panic_fut.as_mut().poll(&mut cx);
            }));
            (res.is_err(), IoContext::capture())
        })
        .await;
    assert!(unwind_result.0);
    assert_eq!(unwind_result.1, ckpt_a);
    // Unwinding through scope_io_context drops the inner future right before returning from poll(),
    // so `_rec`'s destructor runs under the active poll context (`HotQuery` + `ckpt_a`) and
    // unwinds `tls.current` cleanly back to `ckpt_a` before `ckpt_a.scope` exits.
    assert_eq!(
        panic_drop.lock().expect("drop lock").take(),
        Some(IoContext {
            owner: Some(IoOwner::HotQuery),
            ..ckpt_a.clone()
        })
    );
    assert_eq!(IoContext::capture(), IoContext::default());
    drop(panic_fut);
    assert_eq!(IoContext::capture(), IoContext::default());
}

#[tokio::test]
async fn io_context_panicking_destructor_and_nested_reentrant_drop_restore_ambient() {
    use std::future::poll_fn;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::pin::Pin;
    use std::sync::Mutex;
    use std::task::{Context, Poll};

    struct PendingThenPanicOnDrop(Arc<Mutex<Option<IoContext>>>);
    impl Future for PendingThenPanicOnDrop {
        type Output = ();
        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
            Poll::Pending
        }
    }
    impl Drop for PendingThenPanicOnDrop {
        fn drop(&mut self) {
            *self.0.lock().expect("drop lock") = Some(IoContext::capture());
            panic!("synthetic destructor panic");
        }
    }

    let outer = ambient_outer_io_context(false);
    let inner_override = IoContext {
        owner: Some(IoOwner::HotQuery),
        read_scope: Some(505),
        ..Default::default()
    };

    // 1. Custom future destructor panics between `DropEnterGuard` and `DropRestoreGuard`.
    let panic_drop_seen = Arc::new(Mutex::new(None));
    let mut panicking_scoped = Box::pin(
        inner_override
            .clone()
            .scope(PendingThenPanicOnDrop(Arc::clone(&panic_drop_seen))),
    );
    let after_panic = outer
        .clone()
        .scope(async {
            assert!(
                poll_fn(|cx| Poll::Ready(panicking_scoped.as_mut().poll(cx).is_pending())).await
            );
            let res = catch_unwind(AssertUnwindSafe(move || {
                drop(panicking_scoped);
            }));
            assert!(res.is_err());
            IoContext::capture()
        })
        .await;
    assert_eq!(after_panic, outer);
    assert_eq!(IoContext::capture(), IoContext::default());
    assert_eq!(
        panic_drop_seen.lock().expect("drop lock").take(),
        Some(IoContext {
            owner: inner_override.owner,
            read_scope: inner_override.read_scope,
            ..outer.clone()
        })
    );

    // 2. Nested scoped destruction (`outer_partial -> inner_partial`) plus a re-entrant
    // third scoped poll & drop running inside the inner destructor while `drop_saved` is populated.
    struct PendingCapture(Arc<Mutex<Option<IoContext>>>);
    impl Future for PendingCapture {
        type Output = ();
        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
            Poll::Pending
        }
    }
    impl Drop for PendingCapture {
        fn drop(&mut self) {
            *self.0.lock().expect("drop lock") = Some(IoContext::capture());
        }
    }

    struct ReentrantDropChild {
        outer_seen_on_drop: Arc<Mutex<Option<IoContext>>>,
        reentrant_seen_on_drop: Arc<Mutex<Option<IoContext>>>,
        after_reentrant_seen: Arc<Mutex<Option<IoContext>>>,
    }
    impl Future for ReentrantDropChild {
        type Output = ();
        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
            Poll::Pending
        }
    }
    impl Drop for ReentrantDropChild {
        fn drop(&mut self) {
            *self.outer_seen_on_drop.lock().expect("drop lock") = Some(IoContext::capture());
            let reentrant_partial = IoContext {
                snapshot_pending_wait: Some(Duration::from_millis(123)),
                ..Default::default()
            };
            let mut nested = Box::pin(
                reentrant_partial.scope(PendingCapture(Arc::clone(&self.reentrant_seen_on_drop))),
            );
            let waker = std::task::Waker::noop();
            let mut cx = Context::from_waker(waker);
            assert!(nested.as_mut().poll(&mut cx).is_pending());
            drop(nested);
            *self.after_reentrant_seen.lock().expect("drop lock") = Some(IoContext::capture());
        }
    }

    let outer_partial = IoContext {
        owner: Some(IoOwner::HotQuery),
        ..Default::default()
    };
    let inner_partial = IoContext {
        read_scope: Some(808),
        ..Default::default()
    };
    let outer_seen_on_drop = Arc::new(Mutex::new(None));
    let reentrant_seen_on_drop = Arc::new(Mutex::new(None));
    let after_reentrant_seen = Arc::new(Mutex::new(None));

    let mut nested_scoped =
        Box::pin(outer_partial.scope(inner_partial.scope(ReentrantDropChild {
            outer_seen_on_drop: Arc::clone(&outer_seen_on_drop),
            reentrant_seen_on_drop: Arc::clone(&reentrant_seen_on_drop),
            after_reentrant_seen: Arc::clone(&after_reentrant_seen),
        })));

    let after_nested_drop = outer
        .clone()
        .scope(async {
            assert!(poll_fn(|cx| Poll::Ready(nested_scoped.as_mut().poll(cx).is_pending())).await);
            drop(nested_scoped);
            IoContext::capture()
        })
        .await;

    let expected_mid = IoContext {
        owner: Some(IoOwner::HotQuery),
        read_scope: Some(808),
        ..outer.clone()
    };
    assert_eq!(after_nested_drop, outer);
    assert_eq!(IoContext::capture(), IoContext::default());
    assert_eq!(
        outer_seen_on_drop.lock().expect("drop lock").take(),
        Some(expected_mid.clone())
    );
    assert_eq!(
        reentrant_seen_on_drop.lock().expect("drop lock").take(),
        Some(IoContext {
            snapshot_pending_wait: Some(Duration::from_millis(123)),
            ..expected_mid.clone()
        })
    );
    assert_eq!(
        after_reentrant_seen.lock().expect("drop lock").take(),
        Some(expected_mid)
    );
}

#[ignore = "release microbenchmark"]
#[tokio::test]
async fn io_context_scope_zero_alloc_microbench() {
    const ITERATIONS: usize = 100_000;

    let empty_start = std::time::Instant::now();
    for i in 0..ITERATIONS {
        let out = IoContext::default()
            .scope(async move { std::hint::black_box(i) })
            .await;
        std::hint::black_box(out);
    }
    let empty_elapsed = empty_start.elapsed();

    // Pre-allocate full IoContext values outside the timed section so `full_ctx.clone()`
    // string allocations do not obscure `scope()` execution cost.
    let full_ctx = full_inner_io_context();
    let full_contexts: Vec<IoContext> = (0..ITERATIONS).map(|_| full_ctx.clone()).collect();
    let full_start = std::time::Instant::now();
    for (i, ctx) in full_contexts.into_iter().enumerate() {
        let out = ctx.scope(async move { std::hint::black_box(i) }).await;
        std::hint::black_box(out);
    }
    let full_elapsed = full_start.elapsed();

    let empty_ns_per_op = empty_elapsed.as_nanos() as f64 / ITERATIONS as f64;
    let full_ns_per_op = full_elapsed.as_nanos() as f64 / ITERATIONS as f64;
    let empty_fut = IoContext::default().scope(async {});
    let full_fut = full_ctx.scope(async {});
    println!(
        "io_context_scope_zero_alloc_microbench ({ITERATIONS} polls): \
         empty={empty_elapsed:?} ({empty_ns_per_op:.1} ns/op, size={}B), \
         full7={full_elapsed:?} ({full_ns_per_op:.1} ns/op, size={}B)",
        std::mem::size_of_val(&empty_fut),
        std::mem::size_of_val(&full_fut),
    );
}

#[tokio::test]
async fn persistent_disk_cache_survives_store_restart_and_falls_back_on_corruption() {
    let backend = Arc::new(InMemory::new());
    let root = tempfile::tempdir().unwrap();
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/persistent";
    let path = Path::from(key);
    let encoded = Bytes::from_static(b"S3SE-persistent-checkpoint-bytes");
    backend.put(&path, encoded.clone().into()).await.unwrap();
    let reference = ObjectRef {
        key: key.into(),
        bytes: encoded.len() as u64,
        sha256: checksum(&encoded),
    };
    let limits = CheckpointDiskCacheLimits {
        capacity_bytes: 64 * 1024,
        minimum_available_bytes: 0,
    };

    let build_store = |observer: Arc<CacheObservations>| {
        ObjectStoreBlob::new(backend.clone())
            .with_encryption(Arc::new(SyntheticCipher))
            .with_metrics(observer)
            .with_checkpoint_disk_cache_persistent(true)
            .with_checkpoint_disk_cache_limits(root.path(), limits)
            .unwrap()
    };
    let read_count = |observer: &CacheObservations, source: &'static str| {
        observer
            .reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(tier, _)| *tier == source)
            .count()
    };

    // Session 1: populate persistent L2 cache from object storage.
    let obs1 = Arc::new(CacheObservations::default());
    {
        let store1 = build_store(obs1.clone());
        assert_eq!(
            store1.read_committed(&path, &reference).await.unwrap(),
            encoded
        );
        assert_eq!(read_count(&obs1, "object"), 1);
        store1.checkpoint_disk_cache_idle().await;
        assert_eq!(
            Arc::strong_count(store1.checkpoint_disk.as_ref().unwrap()),
            1
        );
    }

    // Session 2: cold process restart hits local persistent L2 disk with zero S3 reads.
    let obs2 = Arc::new(CacheObservations::default());
    let cached_blob_path = {
        let store2 = build_store(obs2.clone());
        assert_eq!(
            store2.read_committed(&path, &reference).await.unwrap(),
            encoded
        );
        assert_eq!(read_count(&obs2, "disk"), 1);
        assert_eq!(read_count(&obs2, "object"), 0);
        store2
            .checkpoint_disk
            .as_ref()
            .unwrap()
            .cached_file(&reference)
            .unwrap()
    };

    // Corrupt cached ciphertext on disk before Session 3 starts: mandatory SHA-256
    // verification detects tampering, falls back to authoritative object storage, and
    // self-heals the persistent cache entry.
    std::fs::write(&cached_blob_path, b"S3SE-corrupted-after-restart").unwrap();
    let obs3 = Arc::new(CacheObservations::default());
    {
        let store3 = build_store(obs3.clone());
        assert_eq!(
            store3.read_committed(&path, &reference).await.unwrap(),
            encoded
        );
        assert_eq!(read_count(&obs3, "object"), 1);
        assert!(obs3.events.lock().unwrap().contains(&("read", "corrupt")));
        store3.checkpoint_disk_cache_idle().await;
        assert_eq!(
            Arc::strong_count(store3.checkpoint_disk.as_ref().unwrap()),
            1
        );
    }

    // Session 4: healed persistent entry serves directly from disk again.
    let obs4 = Arc::new(CacheObservations::default());
    let store4 = build_store(obs4.clone());
    assert_eq!(
        store4.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    assert_eq!(read_count(&obs4, "disk"), 1);
    assert_eq!(read_count(&obs4, "object"), 0);
}

#[tokio::test]
async fn immutable_get_hedge_gates_on_payload_size_and_permit_headroom() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, PutMultipartOptions,
        PutPayload, PutResult, memory::InMemory, path::Path,
    };
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct PlannedDelayStore {
        inner: InMemory,
        gets: AtomicUsize,
        plan: std::sync::Mutex<VecDeque<Duration>>,
    }

    impl std::fmt::Display for PlannedDelayStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("PlannedDelayStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for PlannedDelayStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            let delay = self
                .plan
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Duration::ZERO);
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            self.inner.get_opts(location, options).await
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
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[derive(Default)]
    struct HedgeCounter(std::sync::Mutex<std::collections::BTreeMap<&'static str, usize>>);

    impl StorageObserver for HedgeCounter {
        fn observe_checkpoint_upload(&self, _bytes: u64) {}
        fn observe_checkpoint_storage_read(&self, _source: &'static str, _bytes: u64) {}
        fn observe_immutable_hedge(&self, outcome: HedgeOutcome) {
            *self.0.lock().unwrap().entry(outcome.label()).or_insert(0) += 1;
        }
    }

    tokio::time::pause();
    let backend = Arc::new(PlannedDelayStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
        plan: std::sync::Mutex::new(VecDeque::new()),
    });
    let observer = Arc::new(HedgeCounter::default());
    let store = ObjectStoreBlob::with_limits(backend.clone(), 4, Duration::from_secs(10))
        .unwrap()
        .with_metrics(observer.clone())
        .with_immutable_get_hedge(Some(Duration::from_millis(20)));

    let id = IndexId {
        tenant: "synthetic".into(),
        index: "hedge-size-headroom".into(),
    };
    let large_key = s3v_format::layout::wal_key(
        &id,
        uuid::Uuid::parse_str("12d85177-a661-4a3a-9419-b734aa207093").unwrap(),
    )
    .unwrap();
    let large_payload = Bytes::from(vec![0xAB; 300 * 1024]);
    let large_ref = store.put(&large_key, large_payload.clone()).await.unwrap();

    // 1. Oversize (>256 KiB) objects bypass speculative hedging cleanly.
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([Duration::from_millis(200)]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&large_ref))
            .await
            .unwrap(),
        large_payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 1);

    // 2. Small objects suppress hedging as SuppressedPermit without burning budget when
    //    only 1 permit remains on a 4-permit store (2 permits held externally + 1 primary = 1 free).
    let small_key = s3v_format::layout::wal_key(
        &id,
        uuid::Uuid::parse_str("12d85177-a661-4a3a-9419-b734aa207094").unwrap(),
    )
    .unwrap();
    let small_payload = Bytes::from_static(b"small-hedge-payload");
    let small_ref = store.put(&small_key, small_payload.clone()).await.unwrap();

    let held1 = store.permits.clone().acquire_owned().await.unwrap();
    let held2 = store.permits.clone().acquire_owned().await.unwrap();
    backend.gets.store(0, Ordering::SeqCst);
    *backend.plan.lock().unwrap() = VecDeque::from([Duration::from_millis(100)]);
    assert_eq!(
        with_io_owner(IoOwner::HotQuery, store.get(&small_ref))
            .await
            .unwrap(),
        small_payload
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 1);
    assert_eq!(
        observer
            .0
            .lock()
            .unwrap()
            .get("suppressed_permit")
            .copied()
            .unwrap_or(0),
        1
    );
    drop((held1, held2));

    // Confirm budget was refunded when SuppressedPermit occurred: full 2-burst still fires!
    for _ in 0..2 {
        backend.gets.store(0, Ordering::SeqCst);
        *backend.plan.lock().unwrap() =
            VecDeque::from([Duration::from_millis(200), Duration::ZERO]);
        assert_eq!(
            with_io_owner(IoOwner::HotQuery, store.get(&small_ref))
                .await
                .unwrap(),
            small_payload
        );
        assert_eq!(backend.gets.load(Ordering::SeqCst), 2);
    }
    assert_eq!(
        observer.0.lock().unwrap().get("won").copied().unwrap_or(0),
        2
    );
}
