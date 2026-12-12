//! Native durable recovery inventories over the actual Root/request implementation.
use async_trait::async_trait;
use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use object_store::{
    CopyOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use s3v_commit::{Clock, CommitError, ObjectMetadata, PublishManifestRequest};
use s3v_format::layout;
use s3v_proto::*;
use sha2::{Digest, Sha256};
use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
use tokio::sync::watch;

fn schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn id(tenant: &str, index: &str) -> IndexId {
    IndexId {
        tenant: tenant.into(),
        index: index.into(),
    }
}
fn batch(id: &IndexId, request: &str) -> (WalBatch, String) {
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: 1,
        request_id: request.into(),
        mutations: vec![Mutation::Upsert {
            document: Document {
                key: request.into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    (batch, digest)
}

struct TestClock(AtomicU64);
impl Clock for TestClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}

#[tokio::test]
async fn resource_inventory_paginates_across_reopen_and_expires_at_the_same_deadline() {
    const NAMESPACE: &str = "native_inventory_resources";
    let backend = Arc::new(InMemory::new());
    let clock = Arc::new(TestClock(AtomicU64::new(1_000)));
    let metadata = ObjectMetadata::new(backend.clone(), NAMESPACE, None)
        .unwrap()
        .with_clock(clock.clone());
    for n in 0..66 {
        metadata
            .create_index(&id("tenant", &format!("index-{n:03}")), &schema())
            .await
            .unwrap();
    }
    let deadline = 31_000;
    let first = metadata
        .inventory_slot_resource_page("tenant", None, deadline, SlotInventoryUsage::default())
        .await
        .unwrap();
    assert_eq!(first.items.len(), SLOT_INVENTORY_PAGE_SIZE);
    assert_eq!(first.next_after.as_deref(), Some("index-063"));
    assert!(first.usage.rows > 0 && first.usage.bytes > 0);

    let reopened = ObjectMetadata::new(backend.clone(), NAMESPACE, None)
        .unwrap()
        .with_clock(clock.clone());
    let second = reopened
        .inventory_slot_resource_page("tenant", first.next_after.as_deref(), deadline, first.usage)
        .await
        .unwrap();
    assert_eq!(second.next_after, None);
    assert_eq!(second.items.len(), 2);
    assert!(second.usage.rows > first.usage.rows);
    assert!(second.usage.bytes > first.usage.bytes);
    let combined = first
        .items
        .into_iter()
        .chain(second.items)
        .collect::<Vec<_>>();
    let complete = reopened.inventory_slot_resources("tenant").await.unwrap();
    assert_eq!(combined, complete);

    clock.0.store(deadline, Ordering::SeqCst);
    assert!(matches!(
        reopened
            .inventory_slot_resource_page("tenant", Some("index-063"), deadline, second.usage,)
            .await,
        Err(CommitError::GenerationConflict)
    ));

    let head = layout::coordination_context(
        NAMESPACE,
        &id("tenant", "index-000"),
        layout::CoordinationKind::Head,
    )
    .unwrap();
    backend
        .put(
            &Path::from(head.object_key),
            PutPayload::from_static(b"legacy"),
        )
        .await
        .unwrap();
    // A fresh walk does not silently resume an expired cursor, but it must also
    // reject a legacy head rather than treating it as an empty native resource.
    assert!(matches!(
        reopened.inventory_slot_resources("tenant").await,
        Err(CommitError::AlreadyExists)
    ));
}

#[tokio::test]
async fn complete_resource_inventory_enforces_cardinality_and_cumulative_scan_limits() {
    const NAMESPACE: &str = "native_inventory_limits";
    let backend = Arc::new(InMemory::new());
    let metadata = ObjectMetadata::new(backend, NAMESPACE, None).unwrap();
    for n in 0..=SLOT_INVENTORY_MAX_RESOURCES {
        metadata
            .create_index(&id("limit", &format!("index-{n:03}")), &schema())
            .await
            .unwrap();
        if n + 1 == SLOT_INVENTORY_MAX_RESOURCES {
            let inventory = metadata.inventory_slot_resources("limit").await.unwrap();
            assert_eq!(inventory.len(), SLOT_INVENTORY_MAX_RESOURCES);
        }
    }
    assert!(matches!(
        metadata.inventory_slot_resources("limit").await,
        Err(CommitError::Capacity(_))
    ));
    let deadline = metadata.inventory_slot_deadline().unwrap();
    for usage in [
        SlotInventoryUsage {
            rows: SLOT_INVENTORY_MAX_ROWS,
            bytes: 0,
        },
        SlotInventoryUsage {
            rows: 0,
            bytes: SLOT_INVENTORY_MAX_BYTES - 1,
        },
        SlotInventoryUsage {
            rows: SLOT_INVENTORY_MAX_ROWS + 1,
            bytes: 0,
        },
    ] {
        assert!(matches!(
            metadata
                .inventory_slot_resource_page("limit", None, deadline, usage)
                .await,
            Err(CommitError::Capacity(_))
        ));
    }
    let overflow = id("limit", &format!("index-{SLOT_INVENTORY_MAX_RESOURCES:03}"));
    assert_eq!(metadata.snapshot(&overflow).await.unwrap().cursor, 0);
}

#[tokio::test]
async fn request_inventory_returns_sorted_authenticated_receipts_after_retirement_and_reopen() {
    const NAMESPACE: &str = "native_inventory_requests";
    let backend = Arc::new(InMemory::new());
    let metadata = ObjectMetadata::new(backend.clone(), NAMESPACE, None).unwrap();
    let active = id("tenant", "retired_native_neighbor");
    let retired = id("tenant", "retired_native");
    for target in [&active, &retired] {
        metadata.create_index(target, &schema()).await.unwrap();
        let writer = metadata
            .claim_writer(target, "inventory_writer")
            .await
            .unwrap();
        for request in ["z_original", "a_original"] {
            let (batch, digest) = batch(target, request);
            metadata
                .commit_slot(target, &writer, &batch, &digest)
                .await
                .unwrap();
        }
    }
    let expected = metadata.inventory_slot_requests(&retired).await.unwrap();
    assert_eq!(
        expected
            .iter()
            .map(|r| r.request_id.as_str())
            .collect::<Vec<_>>(),
        vec!["a_original", "z_original"]
    );
    assert_eq!(expected[0].token.first_sequence, 2);
    assert_eq!(expected[1].token.first_sequence, 1);
    let checkpoint_writer = metadata
        .claim_writer(&retired, "checkpoint_inventory")
        .await
        .unwrap();
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &retired,
            writer: &checkpoint_writer,
            expected_generation: 0,
            manifest: &ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 2,
                object: ObjectRef {
                    key: format!(
                        "v1/tenants/tenant/indexes/retired_native/checkpoints/{}/manifest",
                        uuid::Uuid::new_v4()
                    ),
                    sha256: "c".repeat(64),
                    bytes: 256,
                },
            },
        })
        .await
        .unwrap();
    assert_eq!(
        metadata.inventory_slot_requests(&retired).await.unwrap(),
        expected,
        "receipts must be reconstructed from exact historical sealed cuts"
    );
    for receipt in &expected {
        assert_eq!(
            metadata
                .lookup_request(&retired, &receipt.request_id, &receipt.digest)
                .await
                .unwrap(),
            Some(receipt.token.clone())
        );
    }
    metadata.retire_resource(&retired).await.unwrap();
    assert_eq!(
        metadata.inventory_slot_requests(&retired).await.unwrap(),
        expected
    );

    let reopened = ObjectMetadata::new(backend.clone(), NAMESPACE, None).unwrap();
    assert_eq!(
        reopened.inventory_slot_requests(&retired).await.unwrap(),
        expected
    );
    assert!(matches!(
        reopened
            .inventory_slot_requests(&id("tenant", "absent"))
            .await,
        Err(CommitError::NotFound)
    ));
    let resources = reopened.inventory_slot_resources("tenant").await.unwrap();
    assert_eq!(resources.len(), 2);
    assert!(
        resources
            .iter()
            .find(|resource| resource.index == active)
            .is_some_and(|resource| resource.retirement.is_none())
    );
    assert!(
        resources
            .iter()
            .find(|resource| resource.index == retired)
            .is_some_and(|resource| resource.retirement.is_some())
    );

    let malformed =
        layout::request_coordination_context(NAMESPACE, &retired, "bad_record").unwrap();
    backend
        .put(
            &Path::from(malformed.object_key),
            PutPayload::from_static(b"not a conditional request envelope"),
        )
        .await
        .unwrap();
    assert!(matches!(
        reopened.inventory_slot_requests(&retired).await,
        Err(CommitError::Corrupt(_)) | Err(CommitError::Object(_))
    ));
}

#[derive(Debug)]
struct PausedFirstControlPage {
    inner: Arc<InMemory>,
    armed: AtomicBool,
    started: watch::Sender<bool>,
    resume: watch::Sender<bool>,
}
impl PausedFirstControlPage {
    fn new(inner: Arc<InMemory>) -> Self {
        let (started, _) = watch::channel(false);
        let (resume, _) = watch::channel(false);
        Self {
            inner,
            armed: AtomicBool::new(true),
            started,
            resume,
        }
    }
}
impl fmt::Display for PausedFirstControlPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("paused first native control page")
    }
}
#[async_trait]
impl ObjectStore for PausedFirstControlPage {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }
    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }
    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let pause = prefix.is_some_and(|path| path.as_ref().ends_with("/slot-control"))
            && self.armed.swap(false, Ordering::SeqCst);
        if !pause {
            return self.inner.list(prefix);
        }
        let listed = self.inner.list(prefix).try_collect::<Vec<_>>();
        let started = self.started.clone();
        let mut resume = self.resume.subscribe();
        stream::once(async move {
            let rows = match listed.await {
                Ok(rows) => rows.into_iter().map(Ok).collect::<Vec<_>>(),
                Err(error) => vec![Err(error)],
            };
            started.send_replace(true);
            while !*resume.borrow_and_update() {
                let _ = resume.changed().await;
            }
            stream::iter(rows)
        })
        .flatten()
        .boxed()
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn get_opts(
        &self,
        location: &Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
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

#[tokio::test]
async fn complete_inventory_detects_insertion_behind_a_consumed_cursor() {
    const NAMESPACE: &str = "native_inventory_insertion";
    let raw = Arc::new(InMemory::new());
    let observing = Arc::new(PausedFirstControlPage::new(raw.clone()));
    let metadata = ObjectMetadata::new(observing.clone(), NAMESPACE, None).unwrap();
    for n in 0..64 {
        metadata
            .create_index(&id("tenant", &format!("index-{n:03}")), &schema())
            .await
            .unwrap();
    }
    let observed = {
        let metadata = ObjectMetadata::new(observing.clone(), NAMESPACE, None).unwrap();
        tokio::spawn(async move { metadata.inventory_slot_resources("tenant").await })
    };
    let mut started = observing.started.subscribe();
    while !*started.borrow_and_update() {
        started.changed().await.unwrap();
    }
    // This sorts before the first cursor but is a complete, genuinely published
    // Root, not a synthetic inventory row or Root substitute.
    let hidden = id("tenant", "index-0000");
    let concurrent = ObjectMetadata::new(raw, NAMESPACE, None).unwrap();
    concurrent.create_index(&hidden, &schema()).await.unwrap();
    observing.resume.send_modify(|resume| *resume = true);
    assert!(matches!(
        tokio::time::timeout(std::time::Duration::from_secs(20), observed)
            .await
            .expect("verification bounded")
            .unwrap(),
        Err(CommitError::GenerationConflict)
    ));
    let stable = ObjectMetadata::new(observing, NAMESPACE, None)
        .unwrap()
        .inventory_slot_resources("tenant")
        .await
        .unwrap();
    assert_eq!(stable.len(), 65);
    assert!(stable.iter().any(|resource| resource.index == hidden));
}
