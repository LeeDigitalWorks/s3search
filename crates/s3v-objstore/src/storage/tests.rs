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
    let occupied_writes = disk
        .write_operations_for_test()
        .try_acquire_many_owned(4)
        .unwrap();
    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    assert_eq!(event_count("read", "busy"), 1);
    assert_eq!(event_count("write", "busy"), 1);
    assert_eq!(read_count("object"), 2);
    drop(occupied);
    drop(occupied_writes);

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
            .write_operations_for_test()
            .available_permits(),
        3,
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
    let active = store
        .acquire_active_at(tokio::time::Instant::now() + Duration::from_secs(5))
        .await
        .unwrap();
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
async fn write_deadline_is_unknown_and_active_saturation_read_deadline_is_capacity_error() {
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
        Err(Error::Capacity(message)) if message == "object read admission exhausted"
    ));
    let sibling =
        ObjectStoreBlob::with_limits(Arc::new(InMemory::new()), 1, Duration::from_millis(1))
            .unwrap()
            .with_shared_io_budget(&store.io_budget());
    assert!(matches!(
        sibling.get(&reference).await,
        Err(Error::Capacity(message)) if message == "object read admission exhausted"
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
        tenant_io_key: Some(Arc::from("outer-tenant")),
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
        tenant_io_key: Some(Arc::from("inner-tenant")),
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

    // Same-length ciphertext tampering before Session 3 starts: mandatory SHA-256
    // verification detects tampering, falls back to authoritative object storage, and
    // self-heals the persistent cache entry.
    std::fs::write(&cached_blob_path, b"S3SE-corrupted-checkpoint-bytez!").unwrap();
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

struct ChunkedTestCipher;

impl ChunkedTestCipher {
    const HEADER_BYTES: usize = 16;
    const TAG_BYTES: usize = 64;
    const CHUNK_SIZE: usize = 64 * 1024;

    fn chunk_tag(context: &s3v_format::layout::ScopedContext, idx: usize, pt: &[u8]) -> String {
        let mut input = Vec::with_capacity(context.object_key.len() + 8 + pt.len());
        input.extend_from_slice(context.object_key.as_bytes());
        input.extend_from_slice(&(idx as u64).to_le_bytes());
        input.extend_from_slice(pt);
        checksum(&input)
    }

    fn encode_chunked(context: &s3v_format::layout::ScopedContext, plaintext: &[u8]) -> Bytes {
        let mut out = Vec::with_capacity(
            Self::HEADER_BYTES
                + plaintext.len()
                + plaintext.len().div_ceil(Self::CHUNK_SIZE) * Self::TAG_BYTES,
        );
        out.extend_from_slice(b"S3SE");
        out.extend_from_slice(b"CHK1");
        out.extend_from_slice(&(Self::CHUNK_SIZE as u32).to_le_bytes());
        out.extend_from_slice(&(plaintext.len() as u32).to_le_bytes());
        for (idx, chunk) in plaintext.chunks(Self::CHUNK_SIZE).enumerate() {
            let mask = 0x5Au8 ^ (idx as u8);
            for &b in chunk {
                out.push(b ^ mask);
            }
            let tag = Self::chunk_tag(context, idx, chunk);
            out.extend_from_slice(tag.as_bytes());
        }
        Bytes::from(out)
    }

    fn encode_legacy(context: &s3v_format::layout::ScopedContext, plaintext: &[u8]) -> Bytes {
        let mut out = Vec::with_capacity(8 + plaintext.len() + Self::TAG_BYTES);
        out.extend_from_slice(b"S3SE");
        out.extend_from_slice(b"LEG1");
        for &b in plaintext {
            out.push(b ^ 0xA5);
        }
        out.extend_from_slice(Self::chunk_tag(context, 0, plaintext).as_bytes());
        Bytes::from(out)
    }
}

#[async_trait]
impl ObjectCipher for ChunkedTestCipher {
    async fn encrypt(
        &self,
        context: &s3v_format::layout::ScopedContext,
        plaintext: &[u8],
    ) -> Result<Bytes> {
        Ok(Self::encode_chunked(context, plaintext))
    }

    async fn decrypt(
        &self,
        context: &s3v_format::layout::ScopedContext,
        encoded: Bytes,
    ) -> Result<Bytes> {
        if encoded.len() < 8 || &encoded[..4] != b"S3SE" {
            return Err(Error::Corrupt("invalid magic".into()));
        }
        if &encoded[4..8] == b"LEG1" {
            if encoded.len() < 8 + Self::TAG_BYTES {
                return Err(Error::Corrupt("truncated legacy payload".into()));
            }
            let body_end = encoded.len() - Self::TAG_BYTES;
            let plaintext: Vec<u8> = encoded[8..body_end].iter().map(|b| b ^ 0xA5).collect();
            let expected_tag = Self::chunk_tag(context, 0, &plaintext);
            if &encoded[body_end..] != expected_tag.as_bytes() {
                return Err(Error::Corrupt("legacy tag mismatch".into()));
            }
            return Ok(Bytes::from(plaintext));
        }
        if &encoded[4..8] != b"CHK1" || encoded.len() < Self::HEADER_BYTES {
            return Err(Error::Corrupt("unknown ciphertext version".into()));
        }
        let chunk_size = u32::from_le_bytes(encoded[8..12].try_into().unwrap()) as usize;
        let pt_len = u32::from_le_bytes(encoded[12..16].try_into().unwrap()) as usize;
        let mut plaintext = Vec::with_capacity(pt_len);
        let mut pos = Self::HEADER_BYTES;
        let mut idx = 0usize;
        while plaintext.len() < pt_len {
            let take = chunk_size.min(pt_len - plaintext.len());
            if pos + take + Self::TAG_BYTES > encoded.len() {
                return Err(Error::Corrupt("truncated chunk".into()));
            }
            let mask = 0x5Au8 ^ (idx as u8);
            let chunk_pt: Vec<u8> = encoded[pos..pos + take].iter().map(|b| b ^ mask).collect();
            let tag = Self::chunk_tag(context, idx, &chunk_pt);
            if &encoded[pos + take..pos + take + Self::TAG_BYTES] != tag.as_bytes() {
                return Err(Error::Corrupt("chunk tag mismatch".into()));
            }
            plaintext.extend_from_slice(&chunk_pt);
            pos += take + Self::TAG_BYTES;
            idx += 1;
        }
        Ok(Bytes::from(plaintext))
    }

    async fn decrypt_ranges(
        &self,
        context: &s3v_format::layout::ScopedContext,
        store: &dyn ObjectStore,
        path: &Path,
        expected_bytes: u64,
        _expected_header_sha256: Option<[u8; 32]>,
        ranges: &[std::ops::Range<u64>],
    ) -> std::result::Result<Option<Vec<Bytes>>, crate::RangeDecryptError> {
        use crate::RangeDecryptError;

        let header = store
            .get_range(path, 0..Self::HEADER_BYTES as u64)
            .await
            .map_err(|e| RangeDecryptError::Other(dependency(e)))?;
        if &header[..4] != b"S3SE" {
            return Err(RangeDecryptError::CiphertextCorrupt(Error::Corrupt(
                "invalid magic".into(),
            )));
        }
        if &header[4..8] == b"LEG1" {
            return Ok(None);
        }
        if &header[4..8] != b"CHK1" {
            return Err(RangeDecryptError::CiphertextCorrupt(Error::Corrupt(
                "unknown chunk header".into(),
            )));
        }
        let chunk_size = u32::from_le_bytes(header[8..12].try_into().unwrap()) as u64;
        let pt_len = u32::from_le_bytes(header[12..16].try_into().unwrap()) as u64;
        if chunk_size == 0 || pt_len == 0 {
            return Err(RangeDecryptError::CiphertextCorrupt(Error::Corrupt(
                "invalid chunk metadata".into(),
            )));
        }
        let num_chunks = pt_len.div_ceil(chunk_size);
        let expected_total =
            Self::HEADER_BYTES as u64 + pt_len + num_chunks * Self::TAG_BYTES as u64;
        if expected_total != expected_bytes {
            return Err(RangeDecryptError::CiphertextCorrupt(Error::Corrupt(
                "chunked length mismatch".into(),
            )));
        }

        let mut needed_chunks = std::collections::BTreeSet::new();
        for r in ranges {
            if r.end > pt_len {
                return Err(RangeDecryptError::Other(Error::Corrupt(
                    "plaintext range out of bounds".into(),
                )));
            }
            if r.start < r.end {
                let first = r.start / chunk_size;
                let last = (r.end - 1) / chunk_size;
                for c in first..=last {
                    needed_chunks.insert(c);
                }
            }
        }
        let chunk_indices: Vec<u64> = needed_chunks.into_iter().collect();
        let chunk_byte_ranges: Vec<std::ops::Range<u64>> = chunk_indices
            .iter()
            .map(|&idx| {
                let chunk_pt_len = chunk_size.min(pt_len - idx * chunk_size);
                let start = Self::HEADER_BYTES as u64 + idx * (chunk_size + Self::TAG_BYTES as u64);
                let end = start + chunk_pt_len + Self::TAG_BYTES as u64;
                start..end
            })
            .collect();
        let fetched = store
            .get_ranges(path, &chunk_byte_ranges)
            .await
            .map_err(|e| RangeDecryptError::Other(dependency(e)))?;
        let mut decoded_chunks = std::collections::BTreeMap::new();
        for (idx, raw) in chunk_indices.into_iter().zip(fetched) {
            let chunk_pt_len = chunk_size.min(pt_len - idx * chunk_size) as usize;
            if raw.len() != chunk_pt_len + Self::TAG_BYTES {
                return Err(RangeDecryptError::CiphertextCorrupt(Error::Corrupt(
                    "fetched chunk length mismatch".into(),
                )));
            }
            let mask = 0x5Au8 ^ (idx as u8);
            let chunk_pt: Vec<u8> = raw[..chunk_pt_len].iter().map(|b| b ^ mask).collect();
            let expected_tag = Self::chunk_tag(context, idx as usize, &chunk_pt);
            if &raw[chunk_pt_len..] != expected_tag.as_bytes() {
                return Err(RangeDecryptError::CiphertextCorrupt(Error::Corrupt(
                    "chunk AEAD/tag mismatch".into(),
                )));
            }
            decoded_chunks.insert(idx, Bytes::from(chunk_pt));
        }

        let mut out = Vec::with_capacity(ranges.len());
        for r in ranges {
            if r.start == r.end {
                out.push(Bytes::new());
                continue;
            }
            let first = r.start / chunk_size;
            let last = (r.end - 1) / chunk_size;
            let mut slice = Vec::with_capacity((r.end - r.start) as usize);
            for idx in first..=last {
                let chunk_start = idx * chunk_size;
                let chunk_end = chunk_start + decoded_chunks[&idx].len() as u64;
                let sub_start = (r.start.max(chunk_start) - chunk_start) as usize;
                let sub_end = (r.end.min(chunk_end) - chunk_start) as usize;
                slice.extend_from_slice(&decoded_chunks[&idx][sub_start..sub_end]);
            }
            out.push(Bytes::from(slice));
        }
        Ok(Some(out))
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

#[derive(Debug)]
struct CountingRemoteStore {
    inner: InMemory,
    gets: std::sync::atomic::AtomicUsize,
}

impl std::fmt::Display for CountingRemoteStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CountingRemoteStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for CountingRemoteStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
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
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.get_ranges(location, ranges).await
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
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test]
async fn sparse_nvme_chunked_range_reads_bypass_remote_and_recover_from_corruption_truncation_and_busy()
 {
    use object_store::ObjectStoreExt;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const HEADER_BYTES: usize = ChunkedTestCipher::HEADER_BYTES;
    const TAG_BYTES: usize = ChunkedTestCipher::TAG_BYTES;
    const CHUNK_SIZE: usize = ChunkedTestCipher::CHUNK_SIZE;

    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
    });
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(Arc::new(ChunkedTestCipher))
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 8 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();

    // 1 MiB deterministic plaintext payload.
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/chunked-1mib";
    let plaintext = Bytes::from(
        (0..1024 * 1024)
            .map(|i| ((i * 31 + 7) & 0xff) as u8)
            .collect::<Vec<_>>(),
    );
    let reference = store.put(key, plaintext.clone()).await.unwrap();
    assert!(reference.bytes > 1024 * 1024);

    // Populate the disk cache with one full-object read, then reset counters.
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    assert!(store.checkpoint_cached_on_disk(&reference));
    backend.gets.store(0, Ordering::SeqCst);
    observer.reads.lock().unwrap().clear();
    observer.events.lock().unwrap().clear();

    // 1. Selective 2-range read on cached 1 MiB object:
    //    - strictly < 256 KiB read locally from disk_backend
    //    - 0 remote backend calls
    //    - exact plaintext slices returned
    let r1 = 100u64..2100u64; // chunk 0
    let r2 = 900_000u64..902_000u64; // chunk 13
    let ranges = [r1.clone(), r2.clone()];
    let slices = store
        .get_plaintext_ranges(&reference, &ranges)
        .await
        .unwrap();
    assert_eq!(slices.len(), 2);
    assert_eq!(
        slices[0],
        plaintext.slice(r1.start as usize..r1.end as usize)
    );
    assert_eq!(
        slices[1],
        plaintext.slice(r2.start as usize..r2.end as usize)
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 0);
    {
        let reads = observer.reads.lock().unwrap();
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].0, "disk");
        assert!(
            reads[0].1 < 256 * 1024,
            "expected sparse disk read < 256 KiB, got {} bytes",
            reads[0].1
        );
        assert!(reads[0].1 > 0);
    }
    assert!(observer.events.lock().unwrap().contains(&("read", "hit")));

    // Transient Busy during DiskRangeBackend / open_for_range_reads falls back to remote without
    // evicting the valid disk cache entry.
    let disk = store.checkpoint_disk.as_ref().unwrap();
    let held_permits = disk
        .operations_for_test()
        .try_acquire_many_owned(8)
        .unwrap();
    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    observer.reads.lock().unwrap().clear();
    let slices = store
        .get_plaintext_ranges(&reference, &ranges)
        .await
        .unwrap();
    assert_eq!(
        slices[0],
        plaintext.slice(r1.start as usize..r1.end as usize)
    );
    assert_eq!(
        slices[1],
        plaintext.slice(r2.start as usize..r2.end as usize)
    );
    assert!(backend.gets.load(Ordering::SeqCst) > 0);
    assert!(observer.events.lock().unwrap().contains(&("read", "busy")));
    {
        let reads = observer.reads.lock().unwrap();
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].0, "object");
        let expected_encoded_bytes = (HEADER_BYTES + 2 * (CHUNK_SIZE + TAG_BYTES)) as u64;
        assert_eq!(reads[0].1, expected_encoded_bytes);
    }
    assert!(
        store.checkpoint_cached_on_disk(&reference),
        "transient Busy must not evict a valid disk cache entry"
    );
    drop(held_permits);

    // Confirm the entry is still cached and serves from disk again with 0 remote calls.
    backend.gets.store(0, Ordering::SeqCst);
    let slices = store
        .get_plaintext_ranges(&reference, &ranges)
        .await
        .unwrap();
    assert_eq!(
        slices[0],
        plaintext.slice(r1.start as usize..r1.end as usize)
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 0);

    // 2. Corrupt a byte inside a requested chunk (chunk 13) on the cached NVMe file:
    //    local validation fails -> cache entry evicted -> seamless fallback to remote S3 ->
    //    subsequent read misses disk until reinserted.
    let cached_path = disk.cached_file(&reference).unwrap();
    let corrupt_offset = (HEADER_BYTES + 13 * (CHUNK_SIZE + TAG_BYTES) + 512) as u64;
    {
        use std::io::{Read, Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&cached_path)
            .unwrap();
        f.seek(SeekFrom::Start(corrupt_offset)).unwrap();
        let mut byte = [0u8; 1];
        f.read_exact(&mut byte).unwrap();
        byte[0] ^= 0xff;
        f.seek(SeekFrom::Start(corrupt_offset)).unwrap();
        f.write_all(&byte).unwrap();
        f.flush().unwrap();
    }
    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    let slices = store
        .get_plaintext_ranges(&reference, &ranges)
        .await
        .unwrap();
    assert_eq!(
        slices[0],
        plaintext.slice(r1.start as usize..r1.end as usize)
    );
    assert_eq!(
        slices[1],
        plaintext.slice(r2.start as usize..r2.end as usize)
    );
    assert!(backend.gets.load(Ordering::SeqCst) > 0);
    assert!(
        !store.checkpoint_cached_on_disk(&reference),
        "corrupt cached chunk must evict the entry"
    );
    assert!(
        observer
            .events
            .lock()
            .unwrap()
            .contains(&("read", "corrupt"))
    );
    assert!(
        observer
            .events
            .lock()
            .unwrap()
            .contains(&("eviction", "corrupt"))
    );

    // Subsequent range read misses disk and hits remote until reinserted.
    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    let slices = store
        .get_plaintext_ranges(&reference, &ranges)
        .await
        .unwrap();
    assert_eq!(
        slices[0],
        plaintext.slice(r1.start as usize..r1.end as usize)
    );
    assert_eq!(
        slices[1],
        plaintext.slice(r2.start as usize..r2.end as usize)
    );
    assert!(backend.gets.load(Ordering::SeqCst) > 0);
    assert!(observer.events.lock().unwrap().contains(&("read", "miss")));

    // Reinsert via full get(), then test 3a: truncated local cache file.
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    assert!(store.checkpoint_cached_on_disk(&reference));
    let truncated_path = disk.cached_file(&reference).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&truncated_path)
        .unwrap()
        .set_len(reference.bytes / 2)
        .unwrap();
    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    let slices = store
        .get_plaintext_ranges(&reference, &ranges)
        .await
        .unwrap();
    assert_eq!(
        slices[0],
        plaintext.slice(r1.start as usize..r1.end as usize)
    );
    assert_eq!(
        slices[1],
        plaintext.slice(r2.start as usize..r2.end as usize)
    );
    assert!(backend.gets.load(Ordering::SeqCst) > 0);
    assert!(!store.checkpoint_cached_on_disk(&reference));
    assert!(
        observer
            .events
            .lock()
            .unwrap()
            .contains(&("read", "corrupt"))
    );

    // Reinsert, then test 3b: missing (unlinked) local cache file.
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    assert!(store.checkpoint_cached_on_disk(&reference));
    let missing_path = disk.cached_file(&reference).unwrap();
    std::fs::remove_file(&missing_path).unwrap();
    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    let slices = store
        .get_plaintext_ranges(&reference, &ranges)
        .await
        .unwrap();
    assert_eq!(
        slices[0],
        plaintext.slice(r1.start as usize..r1.end as usize)
    );
    assert_eq!(
        slices[1],
        plaintext.slice(r2.start as usize..r2.end as usize)
    );
    assert!(backend.gets.load(Ordering::SeqCst) > 0);
    assert!(!store.checkpoint_cached_on_disk(&reference));
    assert!(
        observer
            .events
            .lock()
            .unwrap()
            .contains(&("read", "missing"))
    );

    // 4. Legacy non-chunked format (`decrypt_ranges` returns `Ok(None)`) falls back
    //    to existing `disk.get(reference)` whole-object path with 0 remote calls.
    let legacy_key = "v1/tenants/synthetic/indexes/index/checkpoints/legacy-obj";
    let legacy_pt = Bytes::from_static(b"legacy-checkpoint-payload-for-whole-disk-fallback");
    let legacy_ctx = encryption_context(legacy_key).unwrap();
    let legacy_encoded = ChunkedTestCipher::encode_legacy(&legacy_ctx, &legacy_pt);
    backend
        .inner
        .put(&Path::from(legacy_key), legacy_encoded.clone().into())
        .await
        .unwrap();
    let legacy_ref = ObjectRef {
        key: legacy_key.into(),
        bytes: legacy_encoded.len() as u64,
        sha256: checksum(&legacy_encoded),
    };
    assert_eq!(store.get(&legacy_ref).await.unwrap(), legacy_pt);
    store.checkpoint_disk_cache_idle().await;
    assert!(store.checkpoint_cached_on_disk(&legacy_ref));
    backend.gets.store(0, Ordering::SeqCst);
    observer.reads.lock().unwrap().clear();
    let legacy_slices = store
        .get_plaintext_ranges(&legacy_ref, &[0..6, 17..27])
        .await
        .unwrap();
    assert_eq!(legacy_slices[0], Bytes::from_static(b"legacy"));
    assert_eq!(legacy_slices[1], Bytes::from_static(b"-payload-f"));
    assert_eq!(backend.gets.load(Ordering::SeqCst), 0);
    assert_eq!(
        *observer.reads.lock().unwrap(),
        vec![("disk", legacy_ref.bytes)]
    );
}

#[tokio::test]
async fn disk_range_backend_validates_bounds_timeout_not_implemented_and_persistent_eviction() {
    use object_store::{ObjectStoreExt, PutMode, PutOptions, PutPayload};

    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let cache = ciphertext_cache::CiphertextCache::new_with_options(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: 64 * 1024,
            minimum_available_bytes: 0,
        },
        Some(observer.clone()),
        4,
        true,
    )
    .unwrap();

    let payload = Bytes::from(vec![0x55u8; 8192]);
    let mut framed = Vec::with_capacity(4 + payload.len());
    framed.extend_from_slice(b"S3SE");
    framed.extend_from_slice(&payload);
    let encoded = Bytes::from(framed);
    let reference = ObjectRef {
        key: "v1/tenants/synthetic/indexes/index/checkpoints/bounds".into(),
        bytes: encoded.len() as u64,
        sha256: checksum(&encoded),
    };
    assert_eq!(
        cache.insert(&reference, encoded.clone()).await,
        ciphertext_cache::CacheWriteOutcome::Stored
    );

    let ciphertext_cache::OpenRangeReadOutcome::Hit(backend) =
        cache.open_for_range_reads(&reference, false).await
    else {
        panic!("expected cache hit");
    };
    let path = Path::from(reference.key.as_str());

    // Empty ranges succeed with 0 bytes read.
    assert!(backend.get_ranges(&path, &[]).await.unwrap().is_empty());
    assert_eq!(
        backend
            .get_ranges(&path, std::slice::from_ref(&(10..10)))
            .await
            .unwrap(),
        vec![Bytes::new()]
    );
    assert_eq!(backend.bytes_read(), 0);

    // Inverted, EOF-offset, and out-of-bounds ranges fail cleanly without invalidating valid entry.
    for bad in [
        std::ops::Range { start: 10, end: 5 },
        0..(reference.bytes + 1),
        u64::MAX - 1..u64::MAX,
    ] {
        assert!(
            backend
                .get_ranges(&path, std::slice::from_ref(&bad))
                .await
                .is_err()
        );
        assert_eq!(
            backend.failure_kind(),
            ciphertext_cache::LocalDiskFailure::InvalidRequest
        );
    }
    assert!(
        backend
            .get_opts(
                &path,
                object_store::GetOptions {
                    range: Some(object_store::GetRange::Offset(reference.bytes)),
                    ..Default::default()
                },
            )
            .await
            .is_err()
    );
    assert_eq!(
        backend.failure_kind(),
        ciphertext_cache::LocalDiskFailure::InvalidRequest
    );
    let tail = backend
        .get_opts(
            &path,
            object_store::GetOptions {
                range: Some(object_store::GetRange::Offset(reference.bytes - 1)),
                ..Default::default()
            },
        )
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(tail.as_ref(), &encoded[encoded.len() - 1..]);
    assert!(cache.contains(&reference));

    // Unimplemented ObjectStore methods return NotImplemented.
    assert!(matches!(
        backend
            .put_opts(
                &path,
                PutPayload::new(),
                PutOptions::from(PutMode::Overwrite)
            )
            .await,
        Err(object_store::Error::NotImplemented { .. })
    ));
    assert!(matches!(
        backend.list_with_delimiter(None).await,
        Err(object_store::Error::NotImplemented { .. })
    ));
    assert!(matches!(
        backend.copy_opts(&path, &path, Default::default()).await,
        Err(object_store::Error::NotImplemented { .. })
    ));
    assert!(matches!(
        backend.delete(&path).await,
        Err(object_store::Error::NotImplemented { .. })
    ));

    // Transient Busy on DiskRangeBackend is classified accurately without evicting valid entry.
    let held = cache
        .operations_for_test()
        .try_acquire_many_owned(4)
        .unwrap();
    assert!(backend.get_range(&path, 0..16).await.is_err());
    assert_eq!(
        backend.failure_kind(),
        ciphertext_cache::LocalDiskFailure::Busy
    );
    drop(held);
    assert_eq!(
        backend.get_range(&path, 0..16).await.unwrap(),
        encoded.slice(0..16)
    );
    assert_eq!(
        backend.failure_kind(),
        ciphertext_cache::LocalDiskFailure::None
    );

    // Timeout on DiskRangeBackend is classified as transient (does not evict valid entry).
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut gated_cache = ciphertext_cache::CiphertextCache::new(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: 64 * 1024,
            minimum_available_bytes: 0,
        },
        None,
    )
    .unwrap();
    assert_eq!(
        gated_cache.insert(&reference, encoded.clone()).await,
        ciphertext_cache::CacheWriteOutcome::Stored
    );
    let gated_mut = Arc::get_mut(&mut gated_cache).unwrap();
    gated_mut.set_read_wait_for_test(Duration::from_millis(100));
    gated_mut.gate_reads_for_test(entered_tx, release_rx);
    let ciphertext_cache::OpenRangeReadOutcome::Hit(gated_backend) =
        gated_cache.open_for_range_reads(&reference, false).await
    else {
        panic!("expected hit on gated cache");
    };
    let timed_out = gated_backend.get_range(&path, 0..16).await;
    assert!(timed_out.is_err());
    assert_eq!(
        gated_backend.failure_kind(),
        ciphertext_cache::LocalDiskFailure::Timeout
    );
    entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
    drop(release_tx);
    gated_cache.idle().await;
    assert!(gated_cache.contains(&reference));

    // Persistent invalidate_corrupt_resident removes file, updates gauges, and persists across reload.
    let persistent_blob = cache.cached_file(&reference).unwrap();
    assert!(persistent_blob.exists());
    cache
        .invalidate_corrupt_resident(&reference.sha256, backend.resident_id())
        .await;
    assert!(!cache.contains(&reference));
    assert!(!persistent_blob.exists());
    assert_eq!(observer.gauges.lock().unwrap()["entries"], 0);
    assert_eq!(observer.gauges.lock().unwrap()["charged_bytes"], 0);
    drop(backend);
    drop(cache);

    let reloaded = ciphertext_cache::CiphertextCache::new_with_options(
        root.path(),
        CheckpointDiskCacheLimits {
            capacity_bytes: 64 * 1024,
            minimum_available_bytes: 0,
        },
        None,
        4,
        true,
    )
    .unwrap();
    assert!(!reloaded.contains(&reference));
}

#[tokio::test]
async fn stale_reader_corrupt_invalidation_never_evicts_newer_resident_in_persistent_or_ephemeral_cache()
 {
    for persistent in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let observer = Arc::new(CacheObservations::default());
        let cache = ciphertext_cache::CiphertextCache::new_with_options(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 64 * 1024,
                minimum_available_bytes: 0,
            },
            Some(observer.clone()),
            4,
            persistent,
        )
        .unwrap();

        let mut raw = Vec::with_capacity(4 + 4096);
        raw.extend_from_slice(b"S3SE");
        raw.extend_from_slice(&[0x3Cu8; 4096]);
        let encoded = Bytes::from(raw);
        let reference = ObjectRef {
            key: "v1/tenants/synthetic/indexes/index/checkpoints/fencing".into(),
            bytes: encoded.len() as u64,
            sha256: checksum(&encoded),
        };
        let path = Path::from(reference.key.as_str());

        assert_eq!(
            cache.insert(&reference, encoded.clone()).await,
            ciphertext_cache::CacheWriteOutcome::Stored
        );
        let id1 = cache.resident_id(&reference).unwrap();
        assert_eq!(id1, 1);

        let stale_path = cache.cached_file(&reference).unwrap();
        let ciphertext_cache::OpenRangeReadOutcome::Hit(stale_backend) =
            cache.open_for_range_reads(&reference, false).await
        else {
            panic!("expected hit for resident 1 (persistent={persistent})");
        };
        assert_eq!(stale_backend.resident_id(), id1);

        // Truncate the opened file for resident 1 (still held open by `stale_backend`),
        // then let a writer install a healthy replacement (`resident_id = 2`).
        std::fs::OpenOptions::new()
            .write(true)
            .open(&stale_path)
            .unwrap()
            .set_len(128)
            .unwrap();
        assert_eq!(
            cache.insert(&reference, encoded.clone()).await,
            ciphertext_cache::CacheWriteOutcome::Stored
        );
        let id2 = cache.resident_id(&reference).unwrap();
        assert_eq!(id2, 2);

        // Stale reader reads from its opened corrupt fd -> observes Corrupt -> tries to
        // invalidate with `id1`, which MUST NOT evict `id2`.
        assert!(stale_backend.get_range(&path, 0..16).await.is_err());
        assert_eq!(
            stale_backend.failure_kind(),
            ciphertext_cache::LocalDiskFailure::Corrupt
        );
        cache
            .invalidate_corrupt_resident(&reference.sha256, stale_backend.resident_id())
            .await;

        assert!(
            cache.contains(&reference),
            "stale invalidation must not evict newer resident (persistent={persistent})"
        );
        assert_eq!(cache.resident_id(&reference), Some(id2));
        assert!(
            !observer
                .events
                .lock()
                .unwrap()
                .contains(&("eviction", "corrupt"))
        );

        let ciphertext_cache::OpenRangeReadOutcome::Hit(fresh_backend) =
            cache.open_for_range_reads(&reference, false).await
        else {
            panic!("expected hit for healthy resident 2 (persistent={persistent})");
        };
        assert_eq!(fresh_backend.resident_id(), id2);
        assert_eq!(
            fresh_backend
                .get_range(&path, 0..encoded.len() as u64)
                .await
                .unwrap(),
            encoded
        );
        drop(stale_backend);
        drop(fresh_backend);
        drop(cache);

        if persistent {
            let reloaded = ciphertext_cache::CiphertextCache::new_with_options(
                root.path(),
                CheckpointDiskCacheLimits {
                    capacity_bytes: 64 * 1024,
                    minimum_available_bytes: 0,
                },
                None,
                4,
                true,
            )
            .unwrap();
            assert!(reloaded.contains(&reference));
            assert_eq!(reloaded.resident_id(&reference), Some(1));
            assert_eq!(
                reloaded.get(&reference).await,
                ciphertext_cache::CacheReadOutcome::Hit(encoded)
            );
        }
    }
}

#[tokio::test]
async fn missing_file_between_lookup_and_open_uses_resident_id_fencing_and_timeout_does_not_evict()
{
    for persistent in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let observer = Arc::new(CacheObservations::default());
        let mut cache = ciphertext_cache::CiphertextCache::new_with_options(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 64 * 1024,
                minimum_available_bytes: 0,
            },
            Some(observer.clone()),
            4,
            persistent,
        )
        .unwrap();

        let encoded = Bytes::from_static(b"S3SE-missing-race-fencing-payload");
        let reference = ObjectRef {
            key: "v1/tenants/synthetic/indexes/index/checkpoints/missing-fence".into(),
            bytes: encoded.len() as u64,
            sha256: checksum(&encoded),
        };
        assert_eq!(
            cache.insert(&reference, encoded.clone()).await,
            ciphertext_cache::CacheWriteOutcome::Stored
        );
        let id1 = cache.resident_id(&reference).unwrap();
        let path1 = cache.cached_file(&reference).unwrap();

        // 1. Pause reader 1 between state lookup (`id1`, `path1`) and `File::open(&path1)`.
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = tokio::sync::mpsc::unbounded_channel();
        {
            let cache_mut = Arc::get_mut(&mut cache).unwrap();
            cache_mut.set_read_wait_for_test(Duration::from_secs(5));
            cache_mut.gate_opens_for_test(entered_tx, release_rx);
        }

        let reader_cache = Arc::clone(&cache);
        let reader_ref = reference.clone();
        let open_handle =
            tokio::spawn(
                async move { reader_cache.open_for_range_reads(&reader_ref, false).await },
            );
        tokio::task::spawn_blocking(move || entered_rx.recv_timeout(Duration::from_secs(1)))
            .await
            .unwrap()
            .expect("open_for_range_reads must reach open gate after state lookup");

        // Remove `path1` and install a healthy replacement (`id2`) while reader 1 is paused.
        let _ = std::fs::remove_file(&path1);
        assert_eq!(
            cache.insert(&reference, encoded.clone()).await,
            ciphertext_cache::CacheWriteOutcome::Stored
        );
        let id2 = cache.resident_id(&reference).unwrap();
        let path2 = cache.cached_file(&reference).unwrap();
        assert_eq!(id2, id1 + 1);
        assert!(path2.exists());

        drop(release_tx);
        let outcome = open_handle.await.unwrap();
        assert!(
            matches!(outcome, ciphertext_cache::OpenRangeReadOutcome::Missing(_)),
            "expected Missing from stale path1 open, got {outcome:?}"
        );
        assert!(
            cache.contains(&reference),
            "stale Missing invalidation must not evict newer resident (persistent={persistent})"
        );
        assert_eq!(cache.resident_id(&reference), Some(id2));
        assert!(path2.exists());
        assert_eq!(
            cache.get(&reference).await,
            ciphertext_cache::CacheReadOutcome::Hit(encoded.clone())
        );

        // 2. Verify open_for_range_reads timeout observes "timeout", keeps permit until
        //    blocking open finishes, and NEVER evicts the healthy resident.
        drop(cache);
        let timeout_root = tempfile::tempdir().unwrap();
        let timeout_obs = Arc::new(CacheObservations::default());
        let mut timeout_cache = ciphertext_cache::CiphertextCache::new_with_options(
            timeout_root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 64 * 1024,
                minimum_available_bytes: 0,
            },
            Some(timeout_obs.clone()),
            4,
            persistent,
        )
        .unwrap();
        assert_eq!(
            timeout_cache.insert(&reference, encoded.clone()).await,
            ciphertext_cache::CacheWriteOutcome::Stored
        );
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = tokio::sync::mpsc::unbounded_channel();
        let timeout_mut = Arc::get_mut(&mut timeout_cache).unwrap();
        timeout_mut.set_read_wait_for_test(Duration::from_millis(100));
        timeout_mut.gate_opens_for_test(entered_tx, release_rx);

        let timed_out = timeout_cache.open_for_range_reads(&reference, false).await;
        assert!(matches!(
            timed_out,
            ciphertext_cache::OpenRangeReadOutcome::Timeout(_)
        ));
        entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(timeout_cache.operations_for_test().available_permits(), 3);
        assert!(
            timeout_obs
                .events
                .lock()
                .unwrap()
                .contains(&("read", "timeout"))
        );
        assert!(timeout_cache.contains(&reference));

        drop(release_tx);
        timeout_cache.idle().await;
        assert_eq!(timeout_cache.operations_for_test().available_permits(), 4);
        assert!(timeout_cache.contains(&reference));
    }
}

#[tokio::test]
async fn invalidate_corrupt_resident_skips_when_permits_saturated_and_evicts_once_released() {
    for persistent in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let observer = Arc::new(CacheObservations::default());
        let concurrency = 4usize;
        let cache = ciphertext_cache::CiphertextCache::new_with_options(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 64 * 1024,
                minimum_available_bytes: 0,
            },
            Some(observer.clone()),
            concurrency,
            persistent,
        )
        .unwrap();

        let encoded = Bytes::from_static(b"S3SE-h1-permit-saturation-payload");
        let reference = ObjectRef {
            key: "v1/tenants/synthetic/indexes/index/checkpoints/h1-saturated".into(),
            bytes: encoded.len() as u64,
            sha256: checksum(&encoded),
        };
        assert_eq!(
            cache.insert(&reference, encoded.clone()).await,
            ciphertext_cache::CacheWriteOutcome::Stored
        );
        let resident_id = cache.resident_id(&reference).unwrap();
        let cached_path = cache.cached_file(&reference).unwrap();
        assert!(cache.contains(&reference));
        assert!(cached_path.exists());

        let held = cache
            .operations_for_test()
            .acquire_many_owned(concurrency as u32)
            .await
            .unwrap();
        tokio::time::timeout(
            Duration::from_secs(1),
            cache.invalidate_corrupt_resident(&reference.sha256, resident_id),
        )
        .await
        .expect("invalidate_corrupt_resident must not deadlock while permits are saturated");

        assert!(
            cache.contains(&reference),
            "resident must remain untouched while permits are saturated (persistent={persistent})"
        );
        assert!(
            cached_path.exists(),
            "cached file must remain on disk while permits are saturated (persistent={persistent})"
        );
        assert!(
            !observer
                .events
                .lock()
                .unwrap()
                .contains(&("eviction", "corrupt"))
        );

        drop(held);
        cache
            .invalidate_corrupt_resident(&reference.sha256, resident_id)
            .await;
        cache.idle().await;

        assert!(
            !cache.contains(&reference),
            "resident must be evicted once permits are available (persistent={persistent})"
        );
        assert!(
            !cached_path.exists(),
            "cached file must be unlinked once permits are available (persistent={persistent})"
        );
        assert!(
            observer
                .events
                .lock()
                .unwrap()
                .contains(&("eviction", "corrupt"))
        );
    }
}

#[tokio::test]
async fn cipher_error_during_cached_range_read_propagates_without_evicting_resident() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CipherErrorRangeCipher;

    #[async_trait]
    impl ObjectCipher for CipherErrorRangeCipher {
        async fn encrypt(
            &self,
            context: &s3v_format::layout::ScopedContext,
            plaintext: &[u8],
        ) -> Result<Bytes> {
            ChunkedTestCipher.encrypt(context, plaintext).await
        }

        async fn decrypt(
            &self,
            context: &s3v_format::layout::ScopedContext,
            encoded: Bytes,
        ) -> Result<Bytes> {
            ChunkedTestCipher.decrypt(context, encoded).await
        }

        async fn decrypt_ranges(
            &self,
            _context: &s3v_format::layout::ScopedContext,
            _store: &dyn ObjectStore,
            _path: &Path,
            _expected_bytes: u64,
            _expected_header_sha256: Option<[u8; 32]>,
            _ranges: &[std::ops::Range<u64>],
        ) -> std::result::Result<Option<Vec<Bytes>>, crate::RangeDecryptError> {
            Err(crate::RangeDecryptError::Other(Error::Cipher(Box::new(
                std::io::Error::new(std::io::ErrorKind::NotFound, "missing tenant key"),
            ))))
        }

        fn inspect(encoded: &[u8]) -> Result<crate::CipherIdentity> {
            ChunkedTestCipher::inspect(encoded)
        }
    }

    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
    });
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(Arc::new(CipherErrorRangeCipher))
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 8 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();

    let key = "v1/tenants/synthetic/indexes/index/checkpoints/m1-cipher-err";
    let plaintext = Bytes::from(vec![0xABu8; 128 * 1024]);
    let reference = store.put(key, plaintext.clone()).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    let disk = store.checkpoint_disk.as_ref().unwrap();
    assert!(disk.contains(&reference));

    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    let err = store
        .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..16)))
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Cipher(_)),
        "expected Error::Cipher, got {err:?}"
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 0);
    assert!(disk.contains(&reference));
    assert_eq!(
        observer
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|&&ev| ev == ("eviction", "corrupt"))
            .count(),
        0
    );
}

#[tokio::test]
async fn mismatched_reference_bytes_with_matching_sha256_does_not_evict_cached_resident() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
    });
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(Arc::new(ChunkedTestCipher))
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 8 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();

    let key = "v1/tenants/synthetic/indexes/index/checkpoints/m2-bytes-mismatch";
    let plaintext = Bytes::from(vec![0x42u8; 128 * 1024]);
    let reference = store.put(key, plaintext.clone()).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    let disk = store.checkpoint_disk.as_ref().unwrap();
    assert!(disk.contains(&reference));
    let cached_path = disk.cached_file(&reference).unwrap();
    assert!(cached_path.exists());

    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();

    let malformed = ObjectRef {
        key: reference.key.clone(),
        bytes: reference.bytes - 7,
        sha256: reference.sha256.clone(),
    };
    assert!(matches!(
        disk.open_for_range_reads(&malformed, false).await,
        ciphertext_cache::OpenRangeReadOutcome::LengthMismatch
    ));
    let err = store
        .get_plaintext_ranges(&malformed, std::slice::from_ref(&(0..16)))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, Error::Corrupt(msg) if msg == "object reference length mismatch"),
        "expected Error::Corrupt(object reference length mismatch), got {err:?}"
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 0);
    assert!(disk.contains(&reference));
    assert!(cached_path.exists());
    assert_eq!(
        observer
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|&&ev| ev == ("eviction", "corrupt"))
            .count(),
        0
    );

    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    let slices = store
        .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..16)))
        .await
        .unwrap();
    assert_eq!(slices, vec![plaintext.slice(0..16)]);
    assert_eq!(backend.gets.load(Ordering::SeqCst), 0);
    assert!(observer.events.lock().unwrap().contains(&("read", "hit")));
}

#[tokio::test]
async fn fallback_preserves_resident_header_digest_across_pre_and_post_open_busy() {
    use std::sync::{
        Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
    };

    struct HeaderDigestRecordingCipher {
        seen_header_sha: StdMutex<Vec<Option<[u8; 32]>>>,
        post_open_busy_once: StdMutex<Option<Arc<tokio::sync::Semaphore>>>,
        digest: [u8; 32],
    }

    #[async_trait]
    impl crate::ObjectCipher for HeaderDigestRecordingCipher {
        async fn encrypt(
            &self,
            context: &s3v_format::layout::ScopedContext,
            plaintext: &[u8],
        ) -> Result<Bytes> {
            ChunkedTestCipher.encrypt(context, plaintext).await
        }

        async fn decrypt(
            &self,
            context: &s3v_format::layout::ScopedContext,
            encoded: Bytes,
        ) -> Result<Bytes> {
            ChunkedTestCipher.decrypt(context, encoded).await
        }

        async fn decrypt_ranges(
            &self,
            context: &s3v_format::layout::ScopedContext,
            store: &dyn ObjectStore,
            path: &Path,
            expected_bytes: u64,
            expected_header_sha256: Option<[u8; 32]>,
            ranges: &[std::ops::Range<u64>],
        ) -> std::result::Result<Option<Vec<Bytes>>, crate::RangeDecryptError> {
            self.seen_header_sha
                .lock()
                .unwrap()
                .push(expected_header_sha256);
            let post_open = self.post_open_busy_once.lock().unwrap().take();
            if let Some(sem) = post_open {
                let held = sem.try_acquire_many_owned(4).unwrap();
                let res = ChunkedTestCipher
                    .decrypt_ranges(
                        context,
                        store,
                        path,
                        expected_bytes,
                        expected_header_sha256,
                        ranges,
                    )
                    .await;
                drop(held);
                return res;
            }
            ChunkedTestCipher
                .decrypt_ranges(
                    context,
                    store,
                    path,
                    expected_bytes,
                    expected_header_sha256,
                    ranges,
                )
                .await
        }

        fn verified_header_sha256(&self, _encoded: &[u8]) -> Option<[u8; 32]> {
            Some(self.digest)
        }

        fn requires_verified_header_for_disk_ranges(&self) -> bool {
            true
        }

        fn inspect(encoded: &[u8]) -> Result<crate::CipherIdentity> {
            ChunkedTestCipher::inspect(encoded)
        }
    }

    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
    });
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let cipher = Arc::new(HeaderDigestRecordingCipher {
        seen_header_sha: StdMutex::new(Vec::new()),
        post_open_busy_once: StdMutex::new(None),
        digest: [0x77; 32],
    });
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(cipher.clone())
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_concurrency(4)
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 8 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();

    let key = "v1/tenants/synthetic/indexes/index/checkpoints/h81-busy-header";
    let plaintext = Bytes::from(vec![0x3Cu8; 128 * 1024]);
    let reference = store.put(key, plaintext.clone()).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    let disk = store.checkpoint_disk.as_ref().unwrap();
    assert!(disk.contains(&reference));

    // 1. Pre-open Busy: open_for_range_reads returns Busy(Some(digest)); remote fallback MUST
    //    still receive Some([0x77; 32]) and healthy NVMe resident stays intact.
    backend.gets.store(0, Ordering::SeqCst);
    cipher.seen_header_sha.lock().unwrap().clear();
    observer.events.lock().unwrap().clear();
    let held = disk
        .operations_for_test()
        .try_acquire_many_owned(4)
        .unwrap();
    let got_pre = store
        .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..32)))
        .await
        .unwrap();
    drop(held);
    assert_eq!(got_pre, vec![plaintext.slice(0..32)]);
    assert_eq!(
        *cipher.seen_header_sha.lock().unwrap(),
        vec![Some([0x77; 32])]
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 2);
    assert!(disk.contains(&reference));
    assert!(observer.events.lock().unwrap().contains(&("read", "busy")));
    assert_eq!(
        observer
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|&&ev| ev == ("eviction", "corrupt"))
            .count(),
        0
    );

    // 2. Post-open Busy: open_for_range_reads succeeds, then DiskRangeBackend hits Busy before
    //    reading header; remote fallback STILL receives Some([0x77; 32]) without evicting.
    backend.gets.store(0, Ordering::SeqCst);
    cipher.seen_header_sha.lock().unwrap().clear();
    observer.events.lock().unwrap().clear();
    *cipher.post_open_busy_once.lock().unwrap() = Some(disk.operations_for_test());
    let got_post = store
        .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..32)))
        .await
        .unwrap();
    assert_eq!(got_post, vec![plaintext.slice(0..32)]);
    assert_eq!(
        *cipher.seen_header_sha.lock().unwrap(),
        vec![Some([0x77; 32]), Some([0x77; 32])]
    );
    assert_eq!(backend.gets.load(Ordering::SeqCst), 2);
    assert!(disk.contains(&reference));
    assert!(observer.events.lock().unwrap().contains(&("read", "busy")));
    assert_eq!(
        observer
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|&&ev| ev == ("eviction", "corrupt"))
            .count(),
        0
    );
}

#[tokio::test]
async fn backend_invalid_range_and_batch_overflow_preserve_healthy_nvme_resident_without_remote_io()
{
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

    struct BackendRangeFaultCipher {
        mode: AtomicU8,
    }

    #[async_trait]
    impl crate::ObjectCipher for BackendRangeFaultCipher {
        async fn encrypt(
            &self,
            context: &s3v_format::layout::ScopedContext,
            plaintext: &[u8],
        ) -> Result<Bytes> {
            ChunkedTestCipher.encrypt(context, plaintext).await
        }

        async fn decrypt(
            &self,
            context: &s3v_format::layout::ScopedContext,
            encoded: Bytes,
        ) -> Result<Bytes> {
            ChunkedTestCipher.decrypt(context, encoded).await
        }

        async fn decrypt_ranges(
            &self,
            _context: &s3v_format::layout::ScopedContext,
            store: &dyn ObjectStore,
            path: &Path,
            expected_bytes: u64,
            _expected_header_sha256: Option<[u8; 32]>,
            _ranges: &[std::ops::Range<u64>],
        ) -> std::result::Result<Option<Vec<Bytes>>, crate::RangeDecryptError> {
            let err = match self.mode.load(Ordering::SeqCst) {
                // Invalid range against DiskRangeBackend.
                1 => store
                    .get_ranges(path, std::slice::from_ref(&(0..(expected_bytes + 1))))
                    .await
                    .unwrap_err(),
                // EOF offset request against DiskRangeBackend (must match object_store `start >= len`).
                3 => store
                    .get_opts(
                        path,
                        object_store::GetOptions {
                            range: Some(object_store::GetRange::Offset(expected_bytes)),
                            ..Default::default()
                        },
                    )
                    .await
                    .unwrap_err(),
                // Aggregate batch exceeding MAX_OBJECT_BYTES * 4 on DiskRangeBackend.
                _ => {
                    let per_range = 0..expected_bytes;
                    let count = (MAX_OBJECT_BYTES * 4) / (expected_bytes as usize) + 1;
                    let batch = vec![per_range; count];
                    store.get_ranges(path, &batch).await.unwrap_err()
                }
            };
            Err(crate::RangeDecryptError::Other(Error::Invalid(format!(
                "backend validation rejected request: {err}"
            ))))
        }

        fn inspect(encoded: &[u8]) -> Result<crate::CipherIdentity> {
            ChunkedTestCipher::inspect(encoded)
        }
    }

    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
    });
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let cipher = Arc::new(BackendRangeFaultCipher {
        mode: AtomicU8::new(1),
    });
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(cipher.clone())
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 8 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();

    let key = "v1/tenants/synthetic/indexes/index/checkpoints/m81-invalid-request";
    let plaintext = Bytes::from(vec![0x6Au8; 256 * 1024]);
    let reference = store.put(key, plaintext.clone()).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    let disk = store.checkpoint_disk.as_ref().unwrap();
    assert!(disk.contains(&reference));

    for mode in [1u8, 2u8, 3u8] {
        cipher.mode.store(mode, Ordering::SeqCst);
        backend.gets.store(0, Ordering::SeqCst);
        observer.events.lock().unwrap().clear();

        let err = store
            .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..32)))
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Invalid(_)),
            "expected Error::Invalid for mode {mode}, got {err:?}"
        );
        assert_eq!(backend.gets.load(Ordering::SeqCst), 0);
        assert!(disk.contains(&reference));
        let events = observer.events.lock().unwrap();
        assert!(
            !events.contains(&("read", "corrupt")) && !events.contains(&("eviction", "corrupt")),
            "mode {mode} must not mark healthy resident corrupt: {events:?}"
        );
    }
}

#[tokio::test]
async fn local_range_decrypt_cardinality_mismatch_fails_closed_without_evicting_or_retrying_remote()
{
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CardinalityMismatchCipher {
        decrypt_calls: AtomicUsize,
    }

    #[async_trait]
    impl crate::ObjectCipher for CardinalityMismatchCipher {
        async fn encrypt(
            &self,
            context: &s3v_format::layout::ScopedContext,
            plaintext: &[u8],
        ) -> Result<Bytes> {
            ChunkedTestCipher.encrypt(context, plaintext).await
        }

        async fn decrypt(
            &self,
            context: &s3v_format::layout::ScopedContext,
            encoded: Bytes,
        ) -> Result<Bytes> {
            ChunkedTestCipher.decrypt(context, encoded).await
        }

        async fn decrypt_ranges(
            &self,
            context: &s3v_format::layout::ScopedContext,
            store: &dyn ObjectStore,
            path: &Path,
            expected_bytes: u64,
            expected_header_sha256: Option<[u8; 32]>,
            ranges: &[std::ops::Range<u64>],
        ) -> std::result::Result<Option<Vec<Bytes>>, crate::RangeDecryptError> {
            let call = self.decrypt_calls.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                // Wrong number of slices on first (local) call: contract violation, not disk corruption.
                return Ok(Some(Vec::new()));
            }
            ChunkedTestCipher
                .decrypt_ranges(
                    context,
                    store,
                    path,
                    expected_bytes,
                    expected_header_sha256,
                    ranges,
                )
                .await
        }

        fn inspect(encoded: &[u8]) -> Result<crate::CipherIdentity> {
            ChunkedTestCipher::inspect(encoded)
        }
    }

    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
    });
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let cipher = Arc::new(CardinalityMismatchCipher {
        decrypt_calls: AtomicUsize::new(0),
    });
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(cipher.clone())
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 8 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();

    let key = "v1/tenants/synthetic/indexes/index/checkpoints/m101-cardinality-mismatch";
    let plaintext = Bytes::from(vec![0x3Bu8; 128 * 1024]);
    let reference = store.put(key, plaintext.clone()).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    let disk = store.checkpoint_disk.as_ref().unwrap();
    assert!(disk.contains(&reference));

    backend.gets.store(0, Ordering::SeqCst);
    observer.events.lock().unwrap().clear();

    let err = store
        .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..32)))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, Error::Corrupt(msg) if msg == "decrypted range count mismatch"),
        "expected Error::Corrupt(decrypted range count mismatch), got {err:?}"
    );
    assert_eq!(cipher.decrypt_calls.load(Ordering::SeqCst), 1);
    assert_eq!(backend.gets.load(Ordering::SeqCst), 0);
    assert!(disk.contains(&reference));
    let events = observer.events.lock().unwrap();
    assert!(
        !events.contains(&("read", "corrupt")) && !events.contains(&("eviction", "corrupt")),
        "cardinality mismatch must not mark or evict healthy resident as corrupt: {events:?}"
    );
}

#[test]
fn disk_cache_concurrency_one_caps_max_concurrent_range_batches_to_one() {
    let backend = Arc::new(InMemory::new());
    let root = tempfile::tempdir().unwrap();
    let store = ObjectStoreBlob::new(backend)
        .with_encryption(Arc::new(ChunkedTestCipher))
        .with_checkpoint_disk_cache_concurrency(1)
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 8 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();
    assert_eq!(store.max_concurrent_range_batches(), 1);
}

#[tokio::test(start_paused = true)]
async fn indexing_visit_uses_background_pending_lane_without_starving_foreground_reads() {
    use crate::storage::budget::{PendingLane, current_pending_lane};
    with_io_owner(IoOwner::IndexingVisit, async {
        assert!(matches!(current_pending_lane(), PendingLane::Background));
    })
    .await;

    // Concurrency 4 -> active = 4, pending = 8, background_pending = 2, query_pending = 4.
    let budget = ImmutableIoBudget::with_concurrency(4).unwrap();
    assert_eq!(budget.capacity(), (4, 8));
    assert_eq!(
        budget
            .background_pending
            .as_ref()
            .map(|s| s.available_permits()),
        Some(2)
    );
    assert_eq!(
        budget.query_pending.as_ref().map(|s| s.available_permits()),
        Some(4)
    );

    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone()).with_shared_io_budget(&budget);
    let bg_ref_1 = store
        .put("bg-held-1", Bytes::from_static(b"bg-1"))
        .await
        .unwrap();
    let bg_ref_2 = store
        .put("bg-held-2", Bytes::from_static(b"bg-2"))
        .await
        .unwrap();
    let bg_ref_3 = store
        .put("bg-held-3", Bytes::from_static(b"bg-3"))
        .await
        .unwrap();
    let fg_hot_ref = store
        .put("fg-hot", Bytes::from_static(b"hot"))
        .await
        .unwrap();
    let fg_pt_ref = store
        .put("fg-pt", Bytes::from_static(b"point"))
        .await
        .unwrap();

    // Hold all 4 active permits so admitted operations remain parked after pending admission.
    let active = budget.active_owner().try_acquire_many_owned(4).unwrap();

    // 1. Two IndexingVisit reads saturate background_pending (2/2) and consume 2/8 pending slots.
    let mut bg_reads = Vec::new();
    for obj in [&bg_ref_1, &bg_ref_2] {
        let mut fut = Box::pin(with_io_owner(IoOwner::IndexingVisit, store.get(obj)));
        assert!(poll!(&mut fut).is_pending());
        bg_reads.push(fut);
    }
    assert_eq!(
        budget
            .background_pending
            .as_ref()
            .map(|s| s.available_permits()),
        Some(0)
    );
    assert_eq!(budget.available_pending(), 6);

    // 2. A 3rd IndexingVisit read paces on background_pending without touching the 6 remaining slots.
    let mut third_bg = Box::pin(with_io_owner(IoOwner::IndexingVisit, store.get(&bg_ref_3)));
    assert!(poll!(&mut third_bg).is_pending());
    assert_eq!(
        budget
            .background_pending
            .as_ref()
            .map(|s| s.available_permits()),
        Some(0)
    );
    assert_eq!(budget.available_pending(), 6);
    bg_reads.push(third_bg);

    // 3. 4 HotQuery and 2 PointRead foreground reads acquire all 6 remaining pending slots immediately.
    let mut hot_queries = Vec::new();
    for _ in 0..4 {
        let mut fut = Box::pin(with_io_owner(IoOwner::HotQuery, store.get(&fg_hot_ref)));
        assert!(poll!(&mut fut).is_pending());
        hot_queries.push(fut);
    }
    let mut point_reads = Vec::new();
    for _ in 0..2 {
        let mut fut = Box::pin(with_io_owner(IoOwner::PointRead, store.get(&fg_pt_ref)));
        assert!(poll!(&mut fut).is_pending());
        point_reads.push(fut);
    }
    assert_eq!(
        budget.query_pending.as_ref().map(|s| s.available_permits()),
        Some(0)
    );
    assert_eq!(budget.available_pending(), 0);

    // Drive all admitted/paced futures concurrently so Tokio's FIFO active semaphore drains cleanly.
    drop(active);
    let (hot_res, point_res, bg_res) = tokio::join!(
        futures::future::try_join_all(hot_queries),
        futures::future::try_join_all(point_reads),
        futures::future::try_join_all(bg_reads),
    );
    for body in hot_res.unwrap() {
        assert_eq!(body, Bytes::from_static(b"hot"));
    }
    for body in point_res.unwrap() {
        assert_eq!(body, Bytes::from_static(b"point"));
    }
    assert_eq!(
        bg_res.unwrap(),
        vec![
            Bytes::from_static(b"bg-1"),
            Bytes::from_static(b"bg-2"),
            Bytes::from_static(b"bg-3"),
        ]
    );
    assert_eq!(budget.available_pending(), 8);

    // 4. With background_pending saturated, a short-deadline IndexingVisit read fails with Capacity
    // when it expires waiting for a local background lane permit, leaving the 6 non-background slots untouched.
    let active = budget.active_owner().try_acquire_many_owned(4).unwrap();
    let mut held_bg = Vec::new();
    for obj in [&bg_ref_1, &bg_ref_2] {
        let mut fut = Box::pin(with_io_owner(IoOwner::IndexingVisit, store.get(obj)));
        assert!(poll!(&mut fut).is_pending());
        held_bg.push(fut);
    }
    assert_eq!(
        budget
            .background_pending
            .as_ref()
            .map(|s| s.available_permits()),
        Some(0)
    );
    assert_eq!(budget.available_pending(), 6);

    let short_timeout_store = ObjectStoreBlob::with_limits(backend, 4, Duration::from_millis(50))
        .unwrap()
        .with_shared_io_budget(&budget);
    let timed_out_bg =
        with_io_owner(IoOwner::IndexingVisit, short_timeout_store.get(&bg_ref_3)).await;
    assert!(
        matches!(
            timed_out_bg,
            Err(Error::Capacity(ref msg)) if msg == "storage pending operation limit"
        ),
        "3rd IndexingVisit read must fail with local Capacity while background_pending is saturated, got {timed_out_bg:?}"
    );
    assert_eq!(budget.available_pending(), 6);

    drop(active);
    let held_res = futures::future::try_join_all(held_bg).await.unwrap();
    assert_eq!(
        held_res,
        vec![Bytes::from_static(b"bg-1"), Bytes::from_static(b"bg-2")]
    );
    assert_eq!(budget.available_pending(), 8);
}

#[tokio::test(start_paused = true)]
async fn active_permit_saturation_timeout_on_get_and_ranges_returns_capacity_with_zero_provider_gets()
 {
    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: std::sync::atomic::AtomicUsize::new(0),
    });
    let store = ObjectStoreBlob::with_limits(backend.clone(), 1, Duration::from_millis(5)).unwrap();
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/active-cap";
    let payload = Bytes::from_static(b"payload-for-active-saturation");
    let reference = store.put(key, payload).await.unwrap();
    backend.gets.store(0, std::sync::atomic::Ordering::SeqCst);

    let _active = store.permits.acquire().await.unwrap();
    assert!(matches!(
        store.get(&reference).await,
        Err(Error::Capacity(msg)) if msg == "object read admission exhausted"
    ));
    assert_eq!(backend.gets.load(std::sync::atomic::Ordering::SeqCst), 0);

    assert!(matches!(
        store
            .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..4)))
            .await,
        Err(Error::Capacity(msg)) if msg == "object read admission exhausted"
    ));
    assert_eq!(backend.gets.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test]
async fn busy_resident_nvme_yields_once_and_hits_disk_without_remote_get() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: std::sync::atomic::AtomicUsize::new(0),
    });
    let observer = Arc::new(CacheObservations::default());
    let store = ObjectStoreBlob::with_limits(backend.clone(), 4, Duration::from_secs(2))
        .unwrap()
        .with_encryption(Arc::new(ChunkedTestCipher))
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_concurrency(1)
        .with_checkpoint_disk_cache_limits(
            dir.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();

    let key = "v1/tenants/synthetic/indexes/index/checkpoints/busy-yield";
    let plaintext = Bytes::from(vec![0x5Au8; 64 * 1024]);
    let reference = store.put(key, plaintext.clone()).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), plaintext);
    store.checkpoint_disk_cache_idle().await;
    let disk = store.checkpoint_disk.as_ref().unwrap();
    assert!(disk.contains_digest(&reference));

    // Saturate the single NVMe permit so get() hits Busy, parks on acquire_busy_slot,
    // and hits NVMe directly once the permit is released.
    backend.gets.store(0, std::sync::atomic::Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    let permit = disk.operations_for_test().try_acquire_owned().unwrap();
    let mut get_fut = std::pin::pin!(store.get(&reference));
    assert!(futures::poll!(&mut get_fut).is_pending());
    let saw_busy = observer.events.lock().unwrap().contains(&("read", "busy"));
    drop(permit);
    assert!(saw_busy);
    assert_eq!(get_fut.await.unwrap(), plaintext);
    assert_eq!(backend.gets.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(observer.events.lock().unwrap().contains(&("read", "hit")));

    // Same for get_plaintext_ranges(): NVMe busy parks on acquire_busy_slot and serves from NVMe.
    observer.events.lock().unwrap().clear();
    let permit = disk.operations_for_test().try_acquire_owned().unwrap();
    let mut ranges_fut =
        std::pin::pin!(store.get_plaintext_ranges(&reference, std::slice::from_ref(&(0..32))));
    assert!(futures::poll!(&mut ranges_fut).is_pending());
    let saw_busy = observer.events.lock().unwrap().contains(&("read", "busy"));
    drop(permit);
    assert!(saw_busy);
    let slices = ranges_fut.await.unwrap();
    assert_eq!(slices, vec![plaintext.slice(0..32)]);
    assert_eq!(backend.gets.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(observer.events.lock().unwrap().contains(&("read", "hit")));
}

#[tokio::test]
async fn foreground_cold_read_backend_routes_query_lane_and_clears_on_routed_backends() {
    let mut store = ObjectStoreBlob::s3_with_pool_limit(
        S3Config {
            endpoint: "http://127.0.0.1:9000".into(),
            region: "us-east-1".into(),
            bucket: "synthetic".into(),
            access_key_id: "synthetic_ak".into(),
            secret_access_key: "synthetic_sk".into(),
            allow_http: true,
            virtual_hosted_style: false,
        },
        Some(4),
    )
    .unwrap();
    let fg = store
        .foreground_backend
        .clone()
        .expect("s3 constructor must configure foreground_backend");
    assert!(Arc::ptr_eq(store.cold_read_backend(), &store.backend));
    let routed_fg = with_io_owner(IoOwner::HotQuery, async {
        Arc::ptr_eq(store.cold_read_backend(), &fg)
    })
    .await;
    assert!(routed_fg);
    let routed_bg = with_io_owner(IoOwner::CheckpointBuild, async {
        Arc::ptr_eq(store.cold_read_backend(), &store.backend)
    })
    .await;
    assert!(routed_bg);

    let custom_reads = Arc::new(InMemory::new());
    let custom_cond = Arc::new(InMemory::new());
    store = store.with_routed_backends(custom_reads.clone(), custom_cond);
    assert!(store.foreground_backend.is_none());
    let routed_after = with_io_owner(IoOwner::HotQuery, async {
        Arc::ptr_eq(
            store.cold_read_backend(),
            &(custom_reads as Arc<dyn ObjectStore>),
        )
    })
    .await;
    assert!(routed_after);
}

#[tokio::test(start_paused = true)]
async fn get_plaintext_ranges_fallback_shares_single_busy_window_with_open_range_reads() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: std::sync::atomic::AtomicUsize::new(0),
    });
    let observer = Arc::new(CacheObservations::default());
    let store = ObjectStoreBlob::with_limits(backend.clone(), 4, Duration::from_secs(2))
        .unwrap()
        .with_encryption(Arc::new(ChunkedTestCipher))
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_concurrency(1)
        .with_checkpoint_disk_cache_limits(
            dir.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();

    let legacy_key = "v1/tenants/synthetic/indexes/index/checkpoints/legacy-busy-fallback";
    let legacy_pt = Bytes::from(vec![0x3Cu8; 1024]);
    let legacy_ctx = encryption_context(legacy_key).unwrap();
    let legacy_encoded = ChunkedTestCipher::encode_legacy(&legacy_ctx, &legacy_pt);
    backend
        .inner
        .put(&Path::from(legacy_key), legacy_encoded.clone().into())
        .await
        .unwrap();
    let legacy_ref = ObjectRef {
        key: legacy_key.into(),
        bytes: legacy_encoded.len() as u64,
        sha256: checksum(&legacy_encoded),
    };
    assert_eq!(store.get(&legacy_ref).await.unwrap(), legacy_pt);
    store.checkpoint_disk_cache_idle().await;
    let disk = store.checkpoint_disk.as_ref().unwrap();
    assert!(disk.contains_digest(&legacy_ref));

    backend.gets.store(0, std::sync::atomic::Ordering::SeqCst);
    observer.events.lock().unwrap().clear();
    let started = tokio::time::Instant::now();
    let permit = disk.operations_for_test().try_acquire_owned().unwrap();
    let mut ranges_fut =
        std::pin::pin!(store.get_plaintext_ranges(&legacy_ref, std::slice::from_ref(&(0..32))));
    assert!(futures::poll!(&mut ranges_fut).is_pending());

    // Advance just past the single 25ms busy_deadline while keeping the disk permit saturated:
    // read_committed_inner must reuse the expired busy_deadline instead of waiting another 25ms.
    tokio::time::advance(Duration::from_millis(26)).await;
    let slices = tokio::time::timeout(Duration::from_millis(1), &mut ranges_fut)
        .await
        .expect("fallback must not wait for a second 25ms busy window")
        .unwrap();
    assert_eq!(slices, vec![legacy_pt.slice(0..32)]);
    assert_eq!(started.elapsed(), Duration::from_millis(26));
    assert_eq!(
        observer
            .events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| **e == ("read", "busy"))
            .count(),
        2
    );
    assert!(backend.gets.load(std::sync::atomic::Ordering::SeqCst) >= 1);
    drop(permit);
}

#[tokio::test]
async fn unencrypted_blob_store_returns_none_descriptor_and_fails_closed_on_supplied_descriptor() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend);
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/plain-desc-test";
    let payload = Bytes::from(vec![0x5Au8; 4096]);

    let uploaded = store
        .put_with_range_descriptor(key, payload.clone())
        .await
        .unwrap();
    assert!(uploaded.range_descriptor.is_none());

    // Descriptor = None delegates cleanly to normal range slicing.
    let slices = store
        .get_plaintext_ranges_with_descriptor(
            PlaintextRangeTarget::new(&uploaded.reference),
            std::slice::from_ref(&(128..256)),
        )
        .await
        .unwrap();
    assert_eq!(slices, vec![payload.slice(128..256)]);

    // Supplying a descriptor to an unencrypted store fails closed before reading.
    let obj_sha = s3v_format::decode_hex_sha256(&uploaded.reference.sha256).unwrap();
    let bogus = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
        uploaded.reference.bytes,
        payload.len() as u64,
        obj_sha,
        Bytes::from_static(b"S3SE-fake-header"),
    )
    .unwrap();
    let err = store
        .get_plaintext_ranges_with_descriptor(
            PlaintextRangeTarget::with_checkpoint_descriptor(&uploaded.reference, Some(&bogus)),
            std::slice::from_ref(&(0..64)),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Corrupt(_)), "got {err:?}");
}

#[tokio::test]
async fn object_store_blob_descriptor_precheck_rejects_mismatched_identity_with_zero_io() {
    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: std::sync::atomic::AtomicUsize::new(0),
    });
    let store = ObjectStoreBlob::new(backend.clone()).with_encryption(Arc::new(ChunkedTestCipher));
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/precheck-desc";
    let payload = Bytes::from(vec![0x42u8; 2048]);
    let reference = store.put(key, payload.clone()).await.unwrap();
    let obj_sha = s3v_format::decode_hex_sha256(&reference.sha256).unwrap();

    backend.gets.store(0, std::sync::atomic::Ordering::SeqCst);

    // 1. Mismatched object_sha256 fails closed before any backend read.
    let wrong_obj_sha = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
        reference.bytes,
        payload.len() as u64,
        [0xEE; 32],
        Bytes::from_static(b"S3SE-header"),
    )
    .unwrap();
    let err = store
        .get_plaintext_ranges_with_descriptor(
            PlaintextRangeTarget::with_checkpoint_descriptor(&reference, Some(&wrong_obj_sha)),
            std::slice::from_ref(&(0..64)),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Corrupt(_)), "got {err:?}");
    assert_eq!(backend.gets.load(std::sync::atomic::Ordering::SeqCst), 0);

    // 2. Mismatched encoded_bytes fails closed before any backend read.
    let wrong_len = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
        reference.bytes + 1,
        payload.len() as u64,
        obj_sha,
        Bytes::from_static(b"S3SE-header"),
    )
    .unwrap();
    let err = store
        .get_plaintext_ranges_with_descriptor(
            PlaintextRangeTarget::with_checkpoint_descriptor(&reference, Some(&wrong_len)),
            std::slice::from_ref(&(0..64)),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Corrupt(_)), "got {err:?}");
    assert_eq!(backend.gets.load(std::sync::atomic::Ordering::SeqCst), 0);

    // 3. Unsupported version fails closed before any backend read.
    let bad_ver = s3v_format::EnvelopeRangeDescriptor::from_wire_parts(
        99,
        reference.bytes,
        payload.len() as u64,
        obj_sha,
        [0x11; 32],
        Bytes::from_static(b"S3SE-header"),
    );
    let err = store
        .get_plaintext_ranges_with_descriptor(
            PlaintextRangeTarget::with_checkpoint_descriptor(&reference, Some(&bad_ver)),
            std::slice::from_ref(&(0..64)),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Corrupt(_)), "got {err:?}");
    assert_eq!(backend.gets.load(std::sync::atomic::Ordering::SeqCst), 0);

    // 4. Checkpoint-provenance descriptor on a WAL key fails closed before any backend read.
    let wal_key = "v1/tenants/synthetic/indexes/index/wal/11111111-1111-4111-8111-111111111111";
    let wal_ref = store.put(wal_key, payload.clone()).await.unwrap();
    let wal_sha = s3v_format::decode_hex_sha256(&wal_ref.sha256).unwrap();
    let wal_desc = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
        wal_ref.bytes,
        payload.len() as u64,
        wal_sha,
        Bytes::from_static(b"S3SE-header"),
    )
    .unwrap();
    backend.gets.store(0, std::sync::atomic::Ordering::SeqCst);
    let err = store
        .get_plaintext_ranges_with_descriptor(
            PlaintextRangeTarget::with_checkpoint_descriptor(&wal_ref, Some(&wal_desc)),
            std::slice::from_ref(&(0..64)),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Corrupt(_)), "got {err:?}");
    assert_eq!(backend.gets.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[derive(Default)]
struct RecordingPhysicalIo {
    attempts: std::sync::atomic::AtomicU64,
    successes: std::sync::atomic::AtomicU64,
    failures: std::sync::atomic::AtomicU64,
    stored_bytes: std::sync::atomic::AtomicU64,
    disk_cache_hits: std::sync::atomic::AtomicU64,
}

impl RecordingPhysicalIo {
    fn reset(&self) {
        use std::sync::atomic::Ordering::SeqCst;
        self.attempts.store(0, SeqCst);
        self.successes.store(0, SeqCst);
        self.failures.store(0, SeqCst);
        self.stored_bytes.store(0, SeqCst);
        self.disk_cache_hits.store(0, SeqCst);
    }

    fn snapshot(&self) -> (u64, u64, u64, u64, u64) {
        use std::sync::atomic::Ordering::SeqCst;
        (
            self.attempts.load(SeqCst),
            self.successes.load(SeqCst),
            self.failures.load(SeqCst),
            self.stored_bytes.load(SeqCst),
            self.disk_cache_hits.load(SeqCst),
        )
    }
}

impl crate::PhysicalIoObserver for RecordingPhysicalIo {
    fn begin_get(&self, _key: &str) -> u8 {
        self.attempts
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        1
    }

    fn add_get_bytes(&self, _tag: u8, bytes: u64) {
        self.stored_bytes
            .fetch_add(bytes, std::sync::atomic::Ordering::SeqCst);
    }

    fn finish_get(&self, _tag: u8, succeeded: bool) {
        if succeeded {
            self.successes
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        } else {
            self.failures
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    fn record_disk_cache_hit(&self, _key: &str) {
        self.disk_cache_hits
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[tokio::test]
async fn physical_io_observer_tracks_disk_hit_admission_rejection_range_and_stored_bytes() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
    });
    let root = tempfile::tempdir().unwrap();
    let store = ObjectStoreBlob::with_limits(backend.clone(), 4, Duration::from_secs(5))
        .unwrap()
        .with_encryption(Arc::new(ChunkedTestCipher))
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 8 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/phys-io-1mib";
    let plaintext = Bytes::from(
        (0..1024 * 1024)
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect::<Vec<_>>(),
    );
    let reference = store.put(key, plaintext.clone()).await.unwrap();
    let rec = Arc::new(RecordingPhysicalIo::default());

    // 1. Cold encrypted sparse range read attributes actual stored ciphertext bytes (> plaintext length).
    backend.gets.store(0, SeqCst);
    let slices = crate::with_physical_io_observer(
        rec.clone(),
        store.get_plaintext_ranges(&reference, &[0..16, 1024..1040]),
    )
    .await
    .unwrap();
    assert_eq!(slices[0].len(), 16);
    assert_eq!(slices[1].len(), 16);
    let (attempts, successes, failures, stored_bytes, disk_hits) = rec.snapshot();
    assert_eq!(attempts, backend.gets.load(SeqCst) as u64);
    assert!(attempts >= 1, "cold range read must record backend GETs");
    assert_eq!(successes, attempts);
    assert_eq!(failures, 0);
    assert_eq!(disk_hits, 0);
    // Requested plaintext was only 32 bytes; encrypted chunk framing transfers strictly more.
    assert!(
        stored_bytes > 32,
        "expected encrypted stored_bytes > 32, got {stored_bytes}"
    );

    // 2. Cold whole-object read warms disk cache and records exact reference.bytes.
    rec.reset();
    backend.gets.store(0, SeqCst);
    assert_eq!(
        crate::with_physical_io_observer(rec.clone(), store.get(&reference))
            .await
            .unwrap(),
        plaintext
    );
    store.checkpoint_disk_cache_idle().await;
    assert_eq!(
        rec.snapshot(),
        (1, 1, 0, reference.bytes, 0),
        "cold whole-object read must record 1 GET and exact stored object bytes"
    );

    // 3. Verified disk-cache hit reports 0 backend GETs, 0 stored bytes, 1 disk_cache_hit.
    rec.reset();
    backend.gets.store(0, SeqCst);
    let cached_slices = crate::with_physical_io_observer(
        rec.clone(),
        store.get_plaintext_ranges(&reference, std::slice::from_ref(&(0..16))),
    )
    .await
    .unwrap();
    assert_eq!(cached_slices[0], &plaintext[0..16]);
    assert_eq!(backend.gets.load(SeqCst), 0);
    assert_eq!(rec.snapshot(), (0, 0, 0, 0, 1));

    // 4. Admission rejection reports 0 backend GETs, 0 failures, 0 stored bytes.
    rec.reset();
    backend.gets.store(0, SeqCst);
    let _held = store
        .admission
        .acquire_many(store.admission.available_permits() as u32)
        .await
        .unwrap();
    let err = crate::with_physical_io_observer(
        rec.clone(),
        store.get_plaintext_ranges(&reference, std::slice::from_ref(&(0..16))),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::Capacity(_)), "got {err:?}");
    assert_eq!(backend.gets.load(SeqCst), 0);
    assert_eq!(rec.snapshot(), (0, 0, 0, 0, 0));
}

#[tokio::test]
async fn physical_io_observer_counts_both_hedged_backend_gets() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    struct StallingFirstGetStore {
        inner: InMemory,
        armed: std::sync::atomic::AtomicBool,
        calls: AtomicUsize,
        release_first: Arc<tokio::sync::Notify>,
    }

    impl std::fmt::Display for StallingFirstGetStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "StallingFirstGetStore")
        }
    }

    impl std::fmt::Debug for StallingFirstGetStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("StallingFirstGetStore").finish()
        }
    }

    #[async_trait]
    impl ObjectStore for StallingFirstGetStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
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
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if self.armed.load(SeqCst) {
                let call = self.calls.fetch_add(1, SeqCst);
                if call == 0 {
                    self.release_first.notified().await;
                }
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

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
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
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::RenameOptions,
        ) -> object_store::Result<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    let backend = Arc::new(StallingFirstGetStore {
        inner: InMemory::new(),
        armed: std::sync::atomic::AtomicBool::new(false),
        calls: AtomicUsize::new(0),
        release_first: Arc::new(tokio::sync::Notify::new()),
    });
    let store = ObjectStoreBlob::with_limits(backend.clone(), 4, Duration::from_secs(5))
        .unwrap()
        .with_immutable_get_hedge(Some(Duration::from_millis(20)));
    let payload = Bytes::from_static(b"hedged-read-payload");
    let reference = store
        .put(
            "v1/tenants/synthetic/indexes/index/wal/hedge-test",
            payload.clone(),
        )
        .await
        .unwrap();
    backend.armed.store(true, SeqCst);
    let rec = Arc::new(RecordingPhysicalIo::default());
    let got = crate::with_physical_io_observer(
        rec.clone(),
        crate::with_io_owner(IoOwner::HotQuery, store.get(&reference)),
    )
    .await
    .unwrap();
    assert_eq!(got, payload);
    assert_eq!(backend.calls.load(SeqCst), 2);
    assert_eq!(
        rec.snapshot(),
        (2, 1, 1, reference.bytes, 0),
        "hedged read must count 2 backend GET attempts, 1 winner success, 1 cancelled loser"
    );
}

#[tokio::test]
async fn physical_io_observer_tracks_conditional_gets_and_not_found_and_bytes() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    struct FailAllGetStore;
    impl std::fmt::Display for FailAllGetStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("FailAllGetStore")
        }
    }
    impl std::fmt::Debug for FailAllGetStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("FailAllGetStore")
        }
    }
    #[async_trait::async_trait]
    impl ObjectStore for FailAllGetStore {
        async fn put_opts(
            &self,
            _: &Path,
            _: object_store::PutPayload,
            _: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            unreachable!()
        }
        async fn put_multipart_opts(
            &self,
            _: &Path,
            _: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            unreachable!()
        }
        async fn get_opts(
            &self,
            _: &Path,
            _: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            Err(object_store::Error::Generic {
                store: "fail-get",
                source: Box::new(std::io::Error::other("injected failure")),
            })
        }
        fn delete_stream(
            &self,
            _: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            unreachable!()
        }
        fn list(
            &self,
            _: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            unreachable!()
        }
        async fn list_with_delimiter(
            &self,
            _: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            unreachable!()
        }
        async fn copy_opts(
            &self,
            _: &Path,
            _: &Path,
            _: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            unreachable!()
        }
        async fn rename_opts(
            &self,
            _: &Path,
            _: &Path,
            _: object_store::RenameOptions,
        ) -> object_store::Result<()> {
            unreachable!()
        }
    }

    let backend = Arc::new(CountingRemoteStore {
        inner: InMemory::new(),
        gets: AtomicUsize::new(0),
    });
    let cond =
        crate::ConditionalState::new::<ChunkedTestCipher>(backend.clone(), "cond-phys-io", None)
            .unwrap();
    let id = s3v_proto::IndexId {
        tenant: "tenant-a".into(),
        index: "idx-a".into(),
    };
    let payload = Bytes::from_static(b"conditional-coordination-payload");
    assert!(
        cond.write(&id, "slot-control", None, payload.clone())
            .await
            .unwrap()
    );
    let encoded_len = {
        let context = s3v_format::layout::coordination_context(
            "cond-phys-io",
            &id,
            s3v_format::layout::CoordinationKind::SlotControl,
        )
        .unwrap();
        let meta = backend
            .head(&Path::from(context.object_key.as_str()))
            .await
            .unwrap();
        meta.size
    };

    // 1. Existing coordination object attributes exact GET count and streamed stored bytes.
    let rec = Arc::new(RecordingPhysicalIo::default());
    backend.gets.store(0, SeqCst);
    let read = crate::with_physical_io_observer(rec.clone(), cond.read(&id, "slot-control"))
        .await
        .unwrap()
        .expect("coordination object present");
    assert_eq!(read.bytes, payload);
    assert_eq!(backend.gets.load(SeqCst), 1);
    assert_eq!(rec.snapshot(), (1, 1, 0, encoded_len, 0));

    // 2. Missing coordination object (NotFound) counts 1 completed attempt and 0 bytes.
    rec.reset();
    backend.gets.store(0, SeqCst);
    let missing = crate::with_physical_io_observer(rec.clone(), cond.read(&id, "head"))
        .await
        .unwrap();
    assert!(missing.is_none());
    assert_eq!(backend.gets.load(SeqCst), 1);
    assert_eq!(rec.snapshot(), (1, 1, 0, 0, 0));

    // 3. Backend read error counts 1 failed attempt and 0 bytes.
    let fail_cond = cond.with_read_backend(Arc::new(FailAllGetStore));
    rec.reset();
    let err =
        match crate::with_physical_io_observer(rec.clone(), fail_cond.read(&id, "slot-control"))
            .await
        {
            Err(err) => err,
            Ok(_) => panic!("expected backend error"),
        };
    assert!(matches!(err, Error::ObjectStorage { .. }), "got {err:?}");
    assert_eq!(rec.snapshot(), (1, 0, 1, 0, 0));
}

#[tokio::test]
async fn disk_cache_saturated_writes_do_not_starve_foreground_reads() {
    let backend = Arc::new(InMemory::new());
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(CacheObservations::default());
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(Arc::new(SyntheticCipher))
        .with_metrics(observer.clone())
        .with_checkpoint_disk_cache_limits(
            root.path(),
            CheckpointDiskCacheLimits {
                capacity_bytes: 16 * 1024 * 1024,
                minimum_available_bytes: 0,
            },
        )
        .unwrap();
    let key = "v1/tenants/synthetic/indexes/index/checkpoints/page-0";
    let encoded = Bytes::from_static(b"S3SE-synthetic-ciphertext-page-0");
    let path = Path::from(key);
    backend.put(&path, encoded.clone().into()).await.unwrap();
    let reference = ObjectRef {
        key: key.into(),
        sha256: checksum(&encoded),
        bytes: encoded.len() as u64,
    };
    let disk = store.checkpoint_disk.as_ref().unwrap();
    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    disk.idle().await;

    // Occupy all background write permits; foreground reads must still hit NVMe cleanly.
    let write_permits = disk
        .write_operations_for_test()
        .try_acquire_many_owned(4)
        .unwrap();
    assert_eq!(
        store.read_committed(&path, &reference).await.unwrap(),
        encoded
    );
    let read_busy = observer
        .events
        .lock()
        .unwrap()
        .iter()
        .filter(|entry| **entry == ("read", "busy"))
        .count();
    let disk_reads = observer
        .reads
        .lock()
        .unwrap()
        .iter()
        .filter(|(tier, _)| *tier == "disk")
        .count();
    assert_eq!(read_busy, 0);
    assert_eq!(disk_reads, 1);
    drop(write_permits);
}

#[tokio::test]
async fn tenant_io_fairness_isolates_quiet_tenant_pending_and_active_from_noisy_neighbor() {
    use super::budget::{ActiveAcquireError, TenantIoFairness};

    let budget = ImmutableIoBudget::with_concurrency(16).unwrap();
    let noisy: Arc<str> = Arc::from("iso-noisy");
    let atl1: Arc<str> = Arc::from("atl1");
    let quiet: Arc<str> = Arc::from("iso-quiet");

    // 1. H1: staggered 3-tenant arrival preserves reserve even if B attempts to drain it.
    //    concurrency=16 -> active_reserve=2 (pool=14), pending_capacity=32 -> pending_reserve=4 (pool=28).
    let mut noisy_pending = Vec::new();
    for _ in 0..28 {
        noisy_pending.push(
            with_io_tenant(noisy.clone(), async { budget.try_owned_pending().unwrap() }).await,
        );
    }
    let overflow = with_io_tenant(noisy.clone(), async { budget.try_owned_pending() }).await;
    assert!(matches!(
        overflow,
        Err(Error::Capacity(ref msg)) if msg == "storage pending operation limit"
    ));

    // Second tenant arrives and gets 1 foothold slot from the reserve, but cannot drain the rest.
    let atl1_pending =
        with_io_tenant(atl1.clone(), async { budget.try_owned_pending().unwrap() }).await;
    let atl1_second = with_io_tenant(atl1.clone(), async { budget.try_owned_pending() }).await;
    assert!(matches!(
        atl1_second,
        Err(Error::Capacity(ref msg)) if msg == "storage pending operation limit"
    ));
    // Third tenant still gets immediate foothold slot even with noisy at 28 and atl1 at 1.
    let quiet_pending =
        with_io_tenant(quiet.clone(), async { budget.try_owned_pending().unwrap() }).await;
    assert!(budget.available_pending() >= 2);

    // 2. Active gate under 3-tenant contention: pool=14 / 3 = 4 each; reserve still untouched.
    let mut noisy_active = Vec::new();
    for _ in 0..4 {
        noisy_active.push(
            with_io_tenant(
                noisy.clone(),
                budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
            )
            .await
            .unwrap(),
        );
    }
    // H2: Tenant-gate timeout returns TenantCapacity -> Error::Capacity, not Deadline/UnknownOutcome.
    let timeout_err = with_io_tenant(
        noisy.clone(),
        budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
    )
    .await
    .err()
    .expect("5th noisy active slot must fail with TenantCapacity");
    assert!(matches!(timeout_err, ActiveAcquireError::TenantCapacity));
    assert!(matches!(
        timeout_err.into_error(|| Error::UnknownOutcome),
        Error::Capacity(_)
    ));

    // M3: Noisy's 5th waiter parks in FIFO queue; a newly arriving noisy caller cannot jump ahead.
    let mut blocked_noisy = Box::pin(with_io_tenant(
        noisy.clone(),
        budget.acquire_owned_active_at(None),
    ));
    assert!(futures::poll!(&mut blocked_noisy).is_pending());
    assert!(matches!(
        with_io_tenant(
            noisy.clone(),
            budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
        )
        .await,
        Err(ActiveAcquireError::TenantCapacity)
    ));

    // Quiet tenant acquires active permits immediately despite noisy being parked.
    let quiet_active = with_io_tenant(
        quiet.clone(),
        budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
    )
    .await
    .unwrap();

    // 3. Background maintenance lane bypasses tenant fairness even while noisy is saturated.
    let bg_active = with_io_tenant(
        noisy.clone(),
        with_io_owner(
            IoOwner::CheckpointBuild,
            budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
        ),
    )
    .await
    .unwrap();

    // 4. Unscoped calls bypass tenant fairness.
    let unscoped_active = budget
        .acquire_owned_active_at(Some(tokio::time::Instant::now()))
        .await
        .unwrap();

    // 5. Cancellation after tenant pending/active acquisition and while parked leaks zero permits.
    drop(blocked_noisy);
    let fairness: &TenantIoFairness = budget.tenant_fairness.as_ref().unwrap();
    assert_eq!(fairness.active_waiters(), 0);
    let mut retry_noisy = Box::pin(with_io_tenant(
        noisy.clone(),
        budget.acquire_owned_active_at(None),
    ));
    assert!(futures::poll!(&mut retry_noisy).is_pending());
    assert_eq!(fairness.active_waiters(), 1);
    drop(noisy_active.pop());
    let granted = tokio::time::timeout(Duration::from_secs(1), retry_noisy)
        .await
        .expect("releasing one noisy active slot must wake parked noisy waiter")
        .unwrap();
    drop((
        granted,
        noisy_active,
        quiet_active,
        bg_active,
        unscoped_active,
        noisy_pending,
        atl1_pending,
        quiet_pending,
    ));
    assert_eq!(budget.active_owner().available_permits(), 16);
    assert_eq!(budget.available_pending(), 32);
    assert_eq!(fairness.active_waiters(), 0);
}

#[tokio::test]
async fn tenant_io_fairness_respects_query_lane_reserve_for_hot_and_quiet_queries() {
    let budget = ImmutableIoBudget::with_concurrency(16).unwrap();
    let hot: Arc<str> = Arc::from("iso-noisy");
    let quiet: Arc<str> = Arc::from("iso-quiet");

    // Query lane capacity = 16 -> q_reserve = 2, q_pool = 14 -> sole HotQuery caps at 14.
    let mut hot_permits = Vec::new();
    for _ in 0..14 {
        hot_permits.push(
            with_io_tenant(
                hot.clone(),
                with_io_owner(IoOwner::HotQuery, async {
                    budget.try_owned_pending().unwrap()
                }),
            )
            .await,
        );
    }
    let refused = with_io_tenant(
        hot.clone(),
        with_io_owner(IoOwner::HotQuery, async { budget.try_owned_pending() }),
    )
    .await;
    assert!(matches!(
        refused,
        Err(Error::Capacity(ref msg)) if msg == "storage pending operation limit"
    ));

    // Arriving QuietQuery succeeds immediately from the query-lane arrival reserve.
    let quiet_permit = with_io_tenant(
        quiet.clone(),
        with_io_owner(IoOwner::QuietQuery, async {
            budget.try_owned_pending().unwrap()
        }),
    )
    .await;
    drop((quiet_permit, hot_permits));
    assert_eq!(budget.available_pending(), 32);
}

#[tokio::test(start_paused = true)]
async fn tenant_io_fairness_wakes_waiter_when_neighbor_hold_expires() {
    let budget = ImmutableIoBudget::with_concurrency(16).unwrap();
    let a: Arc<str> = Arc::from("tenant-a");
    let b: Arc<str> = Arc::from("tenant-b");

    // B touches the fairness gate briefly then goes idle (enters 2s hold window).
    let b_p = with_io_tenant(b.clone(), async { budget.try_owned_pending().unwrap() }).await;
    drop(b_p);

    // Under B's hold (n=2), A caps at 14 / 2 = 7 active permits.
    let mut a_active = Vec::new();
    for _ in 0..7 {
        a_active.push(
            with_io_tenant(
                a.clone(),
                budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
            )
            .await
            .unwrap(),
        );
    }

    let mut waiting = Box::pin(with_io_tenant(
        a.clone(),
        budget.acquire_owned_active_at(None),
    ));
    assert!(futures::poll!(&mut waiting).is_pending());

    // Advancing past the 2s hold wakes A's waiter and grants the 8th slot without A releasing any.
    tokio::time::advance(Duration::from_secs(2) + Duration::from_millis(1)).await;
    let granted = tokio::time::timeout(Duration::from_millis(50), waiting)
        .await
        .expect("hold expiry must wake parked waiter")
        .unwrap();
    drop((granted, a_active));
    assert_eq!(budget.active_owner().available_permits(), 16);
}

#[tokio::test]
async fn tenant_io_fairness_enforces_fifo_no_jump_and_head_cancel() {
    let budget = ImmutableIoBudget::with_concurrency(16).unwrap();
    let t: Arc<str> = Arc::from("fifo-tenant");

    // Sole tenant pool = 14 active slots.
    let mut held = Vec::new();
    for _ in 0..14 {
        held.push(
            with_io_tenant(
                t.clone(),
                budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
            )
            .await
            .unwrap(),
        );
    }

    // Park waiter A at front of FIFO queue.
    let mut waiter_a = Box::pin(with_io_tenant(
        t.clone(),
        budget.acquire_owned_active_at(None),
    ));
    assert!(futures::poll!(&mut waiter_a).is_pending());

    // Release 1 active slot WITHOUT polling A: newcomer B MUST NOT jump ahead of A.
    drop(held.pop());
    let mut newcomer_b = Box::pin(with_io_tenant(
        t.clone(),
        budget.acquire_owned_active_at(None),
    ));
    assert!(futures::poll!(&mut newcomer_b).is_pending());

    // Polling A grants A first while B stays pending.
    let grant_a = tokio::time::timeout(Duration::from_secs(1), waiter_a)
        .await
        .expect("head waiter A must acquire first")
        .unwrap();
    assert!(futures::poll!(&mut newcomer_b).is_pending());

    // Park waiter C behind B; release A FIRST leaving B unpolled, then cancel B:
    // C MUST wake purely from B's cancellation wakeup with zero additional releases.
    let mut waiter_c = Box::pin(with_io_tenant(
        t.clone(),
        budget.acquire_owned_active_at(None),
    ));
    assert!(futures::poll!(&mut waiter_c).is_pending());
    drop(grant_a);
    // B is now notified as head but intentionally unpolled; dropping B must promote C.
    drop(newcomer_b);
    let grant_c = tokio::time::timeout(Duration::from_secs(1), waiter_c)
        .await
        .expect("cancelling notified head waiter B must promote waiter C")
        .unwrap();
    drop((grant_c, held));
    assert_eq!(budget.active_owner().available_permits(), 16);
    assert_eq!(budget.tenant_fairness.as_ref().unwrap().active_waiters(), 0);
}

#[tokio::test]
async fn tenant_io_fairness_paces_cold_query_fanout_at_concurrency_8() {
    #[derive(Debug)]
    struct GateStore {
        inner: Arc<InMemory>,
        in_flight: std::sync::atomic::AtomicUsize,
        six_entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
        gate_enabled: std::sync::atomic::AtomicBool,
    }
    impl std::fmt::Display for GateStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("GateStore")
        }
    }
    #[async_trait::async_trait]
    impl ObjectStore for GateStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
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
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if self.gate_enabled.load(std::sync::atomic::Ordering::SeqCst) {
                let n = self
                    .in_flight
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                    + 1;
                if n == 6 {
                    self.six_entered.notify_waiters();
                }
                let mut wait = Box::pin(self.release.notified());
                wait.as_mut().enable();
                if self.gate_enabled.load(std::sync::atomic::Ordering::SeqCst) {
                    wait.await;
                }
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
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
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

    let backend = Arc::new(GateStore {
        inner: Arc::new(InMemory::new()),
        in_flight: 0.into(),
        six_entered: Arc::new(tokio::sync::Notify::new()),
        release: Arc::new(tokio::sync::Notify::new()),
        gate_enabled: false.into(),
    });
    let store = ObjectStoreBlob::with_limits(backend.clone(), 8, Duration::from_secs(5)).unwrap();
    let payload = Bytes::from_static(b"cold-fanout-payload");
    let mut refs = Vec::new();
    for i in 0..8 {
        refs.push(
            store
                .put(
                    &format!("v1/tenants/t/indexes/i/pages/{i}"),
                    payload.clone(),
                )
                .await
                .unwrap(),
        );
    }
    backend
        .gate_enabled
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let tenant: Arc<str> = Arc::from("sole-fanout-tenant");
    let fairness = store.io_budget().tenant_fairness.unwrap();
    let mut six_wait = Box::pin(backend.six_entered.notified());
    six_wait.as_mut().enable();

    let mut set = tokio::task::JoinSet::new();
    for r in refs {
        let store = store.for_inventory();
        let tenant = tenant.clone();
        set.spawn(async move {
            with_io_tenant(tenant, with_io_owner(IoOwner::HotQuery, store.get(&r))).await
        });
    }
    tokio::time::timeout(Duration::from_secs(1), six_wait)
        .await
        .expect("first 6 GETs must enter backend concurrently");
    tokio::time::timeout(Duration::from_secs(1), async {
        while fairness.pending_waiters() < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("remaining 2 GETs must queue in pending_waiters");

    // H1: Priority write admission MUST still succeed while Query waiters are parked.
    let priority_write_permit = with_io_tenant(tenant.clone(), async {
        store.io_budget().try_owned_pending().unwrap()
    })
    .await;
    drop(priority_write_permit);

    // Release backend gate: all 8 overlapping cold GETs must complete cleanly.
    backend
        .gate_enabled
        .store(false, std::sync::atomic::Ordering::SeqCst);
    backend.release.notify_waiters();
    while let Some(res) = set.join_next().await {
        assert_eq!(res.unwrap().unwrap(), payload);
    }
    assert_eq!(store.io_budget().active_owner().available_permits(), 8);
    assert_eq!(store.io_budget().available_pending(), 16);
    assert_eq!(fairness.pending_waiters(), 0);
    assert_eq!(fairness.active_waiters(), 0);
}

#[tokio::test(start_paused = true)]
async fn tenant_io_fairness_cancelling_final_pending_waiter_wakes_other_tenant_active_waiter() {
    let budget = ImmutableIoBudget::with_concurrency(8).unwrap();
    let a: Arc<str> = Arc::from("tenant-a");
    let b: Arc<str> = Arc::from("tenant-b");

    // B holds 6 Query pending permits (its sole cap at concurrency=8) and parks a 7th Query waiter.
    let mut b_pending = Vec::new();
    for _ in 0..6 {
        b_pending.push(
            with_io_tenant(
                b.clone(),
                with_io_owner(IoOwner::HotQuery, async {
                    budget.try_owned_pending().unwrap()
                }),
            )
            .await,
        );
    }
    let fairness = budget.tenant_fairness.as_ref().unwrap().clone();
    let b_deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let mut b_waiter = Box::pin(with_io_tenant(
        b.clone(),
        with_io_owner(IoOwner::HotQuery, fairness.acquire_pending_at(b_deadline)),
    ));
    assert!(futures::poll!(&mut b_waiter).is_pending());
    assert_eq!(fairness.pending_waiters(), 1);

    // While B is busy, A caps at (8 - 2) / 2 = 3 active permits and parks a 4th active waiter.
    let mut a_active = Vec::new();
    for _ in 0..3 {
        a_active.push(
            with_io_tenant(
                a.clone(),
                budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
            )
            .await
            .unwrap(),
        );
    }
    let mut a_waiter = Box::pin(with_io_tenant(
        a.clone(),
        budget.acquire_owned_active_at(None),
    ));
    assert!(futures::poll!(&mut a_waiter).is_pending());

    // B releases all permits while its final pending waiter stays registered, then cancels it.
    drop(b_pending);
    drop(b_waiter);
    assert_eq!(fairness.pending_waiters(), 0);

    // A MUST be woken to schedule B's 2s hold expiry and acquire its 4th slot after 2s elapse.
    tokio::time::advance(Duration::from_secs(2) + Duration::from_millis(1)).await;
    let granted = tokio::time::timeout(Duration::from_millis(50), a_waiter)
        .await
        .expect("cancelling B's final pending waiter must wake A to schedule hold expiry")
        .unwrap();
    drop((granted, a_active));
    assert_eq!(budget.active_owner().available_permits(), 8);
    assert_eq!(budget.available_pending(), 16);
    assert_eq!(fairness.active_waiters(), 0);
}

#[tokio::test]
async fn io_contention_tracker_flags_only_queued_multitenant_waiters() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let budget = ImmutableIoBudget::with_concurrency(8).unwrap();
    let noisy: Arc<str> = Arc::from("noisy");
    let quiet: Arc<str> = Arc::from("quiet");

    // Single-tenant active pool = 8 - 2 = 6; 7th active waits with other_active == 0 -> flag false.
    let mut noisy_active = Vec::new();
    for _ in 0..6 {
        noisy_active.push(
            with_io_tenant(
                noisy.clone(),
                budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
            )
            .await
            .unwrap(),
        );
    }
    let single_flag = Arc::new(AtomicBool::new(false));
    let mut single_wait = Box::pin(with_io_contention_tracker(
        Arc::clone(&single_flag),
        with_io_tenant(noisy.clone(), budget.acquire_owned_active_at(None)),
    ));
    assert!(futures::poll!(&mut single_wait).is_pending());
    assert!(
        !single_flag.load(Ordering::Relaxed),
        "single-tenant IO wait must leave contention flag false"
    );
    drop(single_wait);

    // Multi-tenant: peer granted immediately stays false; queued noisy waiter sets true.
    let quiet_flag = Arc::new(AtomicBool::new(false));
    let quiet_permit = with_io_contention_tracker(
        Arc::clone(&quiet_flag),
        with_io_tenant(
            quiet.clone(),
            budget.acquire_owned_active_at(Some(tokio::time::Instant::now())),
        ),
    )
    .await
    .unwrap();
    assert!(
        !quiet_flag.load(Ordering::Relaxed),
        "immediately granted peer must leave IO contention flag false"
    );

    let noisy_flag = Arc::new(AtomicBool::new(false));
    let mut noisy_wait = Box::pin(with_io_contention_tracker(
        Arc::clone(&noisy_flag),
        with_io_tenant(noisy.clone(), budget.acquire_owned_active_at(None)),
    ));
    assert!(futures::poll!(&mut noisy_wait).is_pending());
    assert!(
        noisy_flag.load(Ordering::Relaxed),
        "queued IO waiter under multi-tenant contention must set contention flag true"
    );
    drop(noisy_wait);

    // Same for pending lane (query cap = 6 when quiet is active? No, quiet has active=1 so noisy query cap is 3).
    // Verify with 6 noisy pending permits -> 7th waits while quiet is active -> flag true.
    let mut noisy_pending = Vec::new();
    for _ in 0..3 {
        noisy_pending.push(
            with_io_tenant(
                noisy.clone(),
                with_io_owner(IoOwner::HotQuery, async {
                    budget.try_owned_pending().unwrap()
                }),
            )
            .await,
        );
    }
    let fairness = budget.tenant_fairness.as_ref().unwrap().clone();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let pending_flag = Arc::new(AtomicBool::new(false));
    let mut pending_wait = Box::pin(with_io_contention_tracker(
        Arc::clone(&pending_flag),
        with_io_tenant(
            noisy.clone(),
            with_io_owner(IoOwner::HotQuery, fairness.acquire_pending_at(deadline)),
        ),
    ));
    assert!(futures::poll!(&mut pending_wait).is_pending());
    assert!(
        pending_flag.load(Ordering::Relaxed),
        "queued pending IO waiter under multi-tenant contention must set contention flag true"
    );
    drop(pending_wait);
    drop(noisy_pending);
    drop(quiet_permit);
    drop(noisy_active);
}
