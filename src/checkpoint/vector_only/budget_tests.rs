use super::*;
use crate::{
    engine::Engine,
    metadata::memory::MemoryMetadata,
    metrics::Metrics,
    model::{Document, ManifestRef, Metric, Snapshot},
    storage::{BlobStore, ObjectStoreBlob},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::{Mutex, oneshot, watch};

struct BuildFixture {
    id: IndexId,
    snapshot: Snapshot,
    records: BTreeMap<String, VersionedDocument>,
    encoded: Vec<(Bytes, RecordPageRange)>,
}

fn build_fixture() -> BuildFixture {
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 1,
        metric: Metric::Euclidean,
    };
    let records = (0..32)
        .map(|sequence| {
            let key = format!("key_{sequence}");
            (
                key.clone(),
                VersionedDocument {
                    sequence: sequence + 1,
                    document: Document {
                        key,
                        vector: vec![1.0],
                        text: Some("p".repeat(60 * 1024)),
                        metadata: BTreeMap::new(),
                    },
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let snapshot = Snapshot {
        schema,
        cursor: records.len() as u64,
        wal_floor: 0,
        manifest: None,
        slot_cut: None,
        wal: vec![],
    };
    let encoded = s3v_format::checkpoint::encode_packed_pages(
        &id,
        &snapshot.schema,
        snapshot.cursor,
        records.values(),
    )
    .unwrap();
    assert!(encoded.len() > 1, "the contract test needs multiple pages");
    BuildFixture {
        id,
        snapshot,
        records,
        encoded,
    }
}

fn page_bytes(pages: &[(Bytes, RecordPageRange)]) -> usize {
    pages.iter().fold(0_usize, |total, (page, _)| {
        total.checked_add(page.len()).unwrap()
    })
}

fn engine_with_page_budget(
    store: Arc<dyn BlobStore>,
    metrics: Arc<Metrics>,
    capacity: u64,
) -> Engine {
    Engine::with_metrics(Arc::new(MemoryMetadata::new()), store, metrics)
        .with_checkpoint_page_budget(capacity)
        .unwrap()
}

async fn assert_same_vector_checkpoint(
    store: &dyn BlobStore,
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    first: &ObjectRef,
    second: &ObjectRef,
) {
    let first = read_manifest(store, id, schema, cursor, first)
        .await
        .unwrap();
    let second = read_manifest(store, id, schema, cursor, second)
        .await
        .unwrap();
    assert_eq!(first.format_version, second.format_version);
    assert_eq!(first.indexed_through, second.indexed_through);
    assert!(first.record_page_ranges == second.record_page_ranges);
    assert_eq!(first.page_watermarks, second.page_watermarks);
    assert!(first.text_files.is_empty() && second.text_files.is_empty());
    assert!(first.centroids.is_none() && second.centroids.is_none());
    assert_eq!(first.records_pages.len(), second.records_pages.len());
    for (first, second) in first.records_pages.iter().zip(&second.records_pages) {
        assert_eq!((&first.sha256, first.bytes), (&second.sha256, second.bytes));
        // Fresh checkpoint keys are intentionally different; exact retained page
        // bytes prove the same content rather than the same generated location.
        assert_eq!(
            store.get(first).await.unwrap(),
            store.get(second).await.unwrap()
        );
    }
}

struct GatedStore {
    inner: ObjectStoreBlob,
    started: Mutex<Option<oneshot::Sender<()>>>,
    release: watch::Receiver<bool>,
    canonical_puts: AtomicUsize,
}

impl GatedStore {
    fn new(started: oneshot::Sender<()>, release: watch::Receiver<bool>) -> Self {
        Self {
            inner: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
            started: Mutex::new(Some(started)),
            release,
            canonical_puts: AtomicUsize::new(0),
        }
    }
}

#[async_trait::async_trait]
impl BlobStore for GatedStore {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        if key.contains("/packed-records/") {
            self.canonical_puts.fetch_add(1, Ordering::SeqCst);
            if let Some(started) = self.started.lock().await.take() {
                started.send(()).unwrap();
            }
            let mut release = self.release.clone();
            release
                .wait_for(|&released| released)
                .await
                .expect("one held upload");
        }
        self.inner.put(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.inner.get(reference).await
    }
}

#[tokio::test]
async fn page_reservations_cover_contention_and_cancelled_uploads() {
    for cancel in [false, true] {
        let BuildFixture {
            id,
            snapshot,
            records,
            encoded,
        } = build_fixture();
        let bytes = page_bytes(&encoded);
        let budget = BuildPageBudget::new(bytes as u64, Arc::new(Metrics::default())).unwrap();
        let (started, start) = oneshot::channel();
        let (release, released) = watch::channel(false);
        let store = Arc::new(GatedStore::new(started, released));
        let task_budget = budget.clone();
        let task_store = store.clone();
        let task_id = id.clone();
        let task = tokio::spawn(async move {
            save_vector_checkpoint(
                task_store.as_ref(),
                &task_id,
                &snapshot,
                &BTreeSet::new(),
                records,
                &task_budget,
                None,
            )
            .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), start)
            .await
            .expect("the first canonical upload must start")
            .unwrap();
        assert_eq!(budget.available_bytes(), 0);
        let in_flight_bound = 1..=encoded.len().min(RECORD_PAGE_UPLOAD_WIDTH);
        assert!(in_flight_bound.contains(&store.canonical_puts.load(Ordering::SeqCst)));

        if cancel {
            task.abort();
            assert!(task.await.unwrap_err().is_cancelled());
            assert!(in_flight_bound.contains(&store.canonical_puts.load(Ordering::SeqCst)));
        } else {
            for _ in 0..3 {
                let BuildFixture {
                    snapshot, records, ..
                } = build_fixture();
                let error = save_vector_checkpoint(
                    store.as_ref(),
                    &id,
                    &snapshot,
                    &BTreeSet::new(),
                    records,
                    &budget,
                    None,
                )
                .await
                .unwrap_err();
                assert!(BuildPageBudget::is_budget_error(&error));
                assert!(in_flight_bound.contains(&store.canonical_puts.load(Ordering::SeqCst)));
            }
            release.send(true).unwrap();
            let manifest = task.await.unwrap().unwrap().unwrap();
            assert!(!manifest.key.is_empty());
            assert_eq!(store.canonical_puts.load(Ordering::SeqCst), encoded.len());
        }
        assert_eq!(budget.available_bytes(), bytes);

        // A later admitted build can finish after either outcome; immediate
        // rejection of competitors must not consume the original reservations.
        let fresh_store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let BuildFixture {
            snapshot, records, ..
        } = build_fixture();
        save_vector_checkpoint(
            &fresh_store,
            &id,
            &snapshot,
            &BTreeSet::new(),
            records,
            &budget,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(budget.available_bytes(), bytes);
    }
}

#[tokio::test]
async fn aggregate_page_count_precedes_budget_admission() {
    let BuildFixture {
        id,
        snapshot,
        records,
        encoded,
    } = build_fixture();
    let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let reference = store
        .put("reuse-fixture", Bytes::from_static(b"reference"))
        .await
        .unwrap();
    let mut pages = (0..MAX_PACKED_RECORD_PAGES - 1)
        .map(|_| {
            (
                RecordPageRange::new("key_0".into(), "key_0".into(), 1),
                PlannedPage::Reuse(reference.clone(), snapshot.cursor),
            )
        })
        .collect::<Vec<_>>();
    let first_page = encoded[0].0.len();
    let budget = BuildPageBudget::new(first_page as u64, Arc::new(Metrics::default())).unwrap();
    let error = encode_for_build_with_limit(
        &id,
        &snapshot.schema,
        snapshot.cursor,
        records.values(),
        &mut pages,
        &budget,
        MAX_PACKED_RECORD_PAGES,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        Error::Capacity(message) if message == RECORD_PAGE_COUNT_ERROR
    ));
    assert_eq!(pages.len(), MAX_PACKED_RECORD_PAGES);
    assert_eq!(budget.available_bytes(), 0);
    drop(pages);
    assert_eq!(budget.available_bytes(), first_page);
}

#[tokio::test]
async fn reused_pages_require_no_additional_reservation() {
    let BuildFixture {
        id,
        mut snapshot,
        records,
        encoded,
    } = build_fixture();
    let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let full_budget =
        BuildPageBudget::new(page_bytes(&encoded) as u64, Arc::new(Metrics::default())).unwrap();
    let object = save_vector_checkpoint(
        &store,
        &id,
        &snapshot,
        &BTreeSet::new(),
        records.clone(),
        &full_budget,
        None,
    )
    .await
    .unwrap()
    .unwrap();

    let unchanged = Snapshot {
        manifest: Some(ManifestRef {
            format_version: FILTERED_PACKED_MANIFEST_VERSION,
            generation: 1,
            indexed_through: snapshot.cursor,
            object,
        }),
        ..snapshot.clone()
    };
    let reused_budget = BuildPageBudget::new(1, Arc::new(Metrics::default())).unwrap();
    save_vector_checkpoint(
        &store,
        &id,
        &unchanged,
        &BTreeSet::new(),
        BTreeMap::new(),
        &reused_budget,
        None,
    )
    .await
    .expect("the unchanged base manifest must remain readable")
    .expect("unchanged base pages must produce a checkpoint");
    assert_eq!(reused_budget.available_bytes(), 1);

    // Repacking one affected page leaves the second exact base page reusable.
    // The new first page fits exactly; no additional capacity is needed for it.
    let mut changed_record = records.get("key_0").unwrap().clone();
    changed_record.sequence = snapshot.cursor.checked_add(1).unwrap();
    snapshot.cursor = changed_record.sequence;
    let incremental = Snapshot {
        manifest: unchanged.manifest,
        ..snapshot
    };
    let mut updated_records = records.clone();
    updated_records.insert("key_0".into(), changed_record.clone());
    let updated_encoding = s3v_format::checkpoint::encode_packed_pages(
        &id,
        &incremental.schema,
        incremental.cursor,
        updated_records.values(),
    )
    .expect("direct incremental records satisfy the cursor");
    let first_page = updated_encoding[0].0.len() as u64;
    let incremental_budget =
        BuildPageBudget::new(first_page, Arc::new(Metrics::default())).unwrap();
    save_vector_checkpoint(
        &store,
        &id,
        &incremental,
        &BTreeSet::from(["key_0".into()]),
        BTreeMap::from([("key_0".into(), changed_record)]),
        &incremental_budget,
        None,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(incremental_budget.available_bytes(), first_page as usize);
}

#[tokio::test]
async fn page_budget_replacement_fences_live_uploads() {
    for candidate in [None, Some(0)] {
        let BuildFixture {
            id,
            snapshot,
            records,
            encoded,
        } = build_fixture();
        let bytes = page_bytes(&encoded);
        let candidate = candidate.unwrap_or(bytes as u64 + 1);
        let metrics = Arc::new(Metrics::default());
        let (started, start) = oneshot::channel();
        let (release, released) = watch::channel(false);
        let store = Arc::new(GatedStore::new(started, released));
        let engine = engine_with_page_budget(store.clone(), metrics.clone(), bytes as u64);
        let budget = engine.checkpoint_page_budget().clone();
        let task_budget = budget.clone();
        let task_store = store.clone();
        let task_id = id.clone();
        let task = tokio::spawn(async move {
            save_vector_checkpoint(
                task_store.as_ref(),
                &task_id,
                &snapshot,
                &BTreeSet::new(),
                records,
                &task_budget,
                None,
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), start)
            .await
            .expect("the first canonical upload must start")
            .unwrap();
        assert_eq!(budget.available_bytes(), 0);

        // Selecting the independent training owner must not inspect or replace
        // this Engine's occupied page owner. Snapshot after that successful
        // composition so the following rejection has an exact metric baseline.
        let engine = engine
            .with_centroid_training_budget(DEFAULT_TRAINING_BUDGET_BYTES)
            .unwrap();
        assert!(budget.shares_budget_with(engine.checkpoint_page_budget()));
        let selected = engine.checkpoint_page_budget().clone();
        let before = metrics.encode_for_test().unwrap();
        let error = engine.with_checkpoint_page_budget(candidate).err().unwrap();
        assert!(
            matches!(error, Error::Invalid(message) if message == "canonical page budget replacement has live reservations")
        );
        assert_eq!(budget.capacity_bytes(), bytes as u64);
        assert_eq!(budget.available_bytes(), 0);
        assert!(selected.shares_budget_with(&budget));
        assert_eq!(metrics.encode_for_test().unwrap(), before);

        release.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the released checkpoint must finish")
            .expect("the checkpoint task must join")
            .expect("the checkpoint must upload")
            .expect("this fixture must produce a manifest");
        assert_eq!(store.canonical_puts.load(Ordering::SeqCst), encoded.len());
        assert_eq!(budget.available_bytes(), bytes);
    }
}

#[tokio::test]
async fn page_budget_replacement_recovers_after_drain() {
    let BuildFixture {
        id,
        snapshot,
        records,
        encoded,
    } = build_fixture();
    let bytes = page_bytes(&encoded);
    let metrics = Arc::new(Metrics::default());
    let store = Arc::new(ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let engine = engine_with_page_budget(store.clone(), metrics.clone(), bytes as u64);
    let previous = engine.checkpoint_page_budget().clone();
    let first = save_vector_checkpoint(
        store.as_ref(),
        &id,
        &snapshot,
        &BTreeSet::new(),
        records.clone(),
        engine.checkpoint_page_budget(),
        None,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(previous.available_bytes(), bytes);

    let engine = engine
        .with_checkpoint_page_budget(bytes as u64 + 1)
        .unwrap();
    let replacement = engine.checkpoint_page_budget().clone();
    assert!(!previous.shares_budget_with(&replacement));
    assert_eq!(replacement.capacity_bytes(), bytes as u64 + 1);
    let second = save_vector_checkpoint(
        store.as_ref(),
        &id,
        &snapshot,
        &BTreeSet::new(),
        records,
        &replacement,
        None,
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(replacement.available_bytes(), bytes + 1);
    assert_same_vector_checkpoint(
        store.as_ref(),
        &id,
        &snapshot.schema,
        snapshot.cursor,
        &first,
        &second,
    )
    .await;

    let fresh_store: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    for capacity in [0, MAX_PAGE_BUDGET_BYTES + 1] {
        let error = Engine::with_metrics(
            Arc::new(MemoryMetadata::new()),
            fresh_store.clone(),
            metrics.clone(),
        )
        .with_checkpoint_page_budget(capacity)
        .err()
        .unwrap();
        assert!(
            matches!(error, Error::Invalid(message) if message == "canonical page budget must be 1 byte..1 TiB")
        );
    }
}
