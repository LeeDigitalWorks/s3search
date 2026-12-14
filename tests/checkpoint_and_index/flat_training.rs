use async_trait::async_trait;
use bytes::Bytes;
use object_store::{ObjectStoreExt, memory::InMemory, path::Path};
use s3search::{
    Error, Result,
    api::{Api, ApiConfig},
    catalog::{Catalog, MemoryCatalog},
    engine::{Engine, FlatCutTrainingOptions, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::{
        Document, FORMAT_VERSION, IndexId, IndexSchema, MAX_BATCH_BYTES, Metric, Mutation,
        ObjectRef, PinKind,
    },
    storage::{BlobStore, ObjectStoreBlob},
};
use s3v_commit::Clock;
use s3v_index::FlatTrainingOptions;
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::Notify;

#[derive(Default)]
struct Scan {
    paused: AtomicBool,
    reached: Notify,
    resume: Notify,
    objects: AtomicUsize,
    bytes: AtomicU64,
    l1_dir_gets: AtomicUsize,
    l1_delta_gets: AtomicUsize,
}

struct Store {
    inner: ObjectStoreBlob,
    scan: Scan,
}

#[async_trait]
impl BlobStore for Store {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.scan.objects.fetch_add(1, Ordering::SeqCst);
        self.scan.bytes.fetch_add(reference.bytes, Ordering::SeqCst);
        if reference.key.contains("/l1-dir/") {
            self.scan.l1_dir_gets.fetch_add(1, Ordering::SeqCst);
        }
        if reference.key.contains("/l1-deltas/") {
            self.scan.l1_delta_gets.fetch_add(1, Ordering::SeqCst);
        }
        if reference.key.contains("/packed-records/")
            && self.scan.paused.swap(false, Ordering::SeqCst)
        {
            self.scan.reached.notify_one();
            self.scan.resume.notified().await;
        }
        self.inner.get(reference).await
    }
}

// Many duplicate-heavy rows have the same length on disk; distinctive
// coordinates keep both metric paths nontrivial and cosine rows nonzero.
fn document(row: usize, dimension: usize) -> Document {
    let mut vector = vec![0.0; dimension];
    vector[row % dimension] = 1.0 + (row % 7) as f32;
    vector[(row / dimension + 17) % dimension] += 2.0;
    Document {
        key: format!("row-{row:05}"),
        vector,
        metadata: BTreeMap::new(),
        text: None,
    }
}

async fn qualify_cut(
    dimension: usize,
    metric: Metric,
    population: usize,
    target_bytes: usize,
    minimum_k: usize,
    verify_rejections: bool,
) {
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()),
        scan: Scan::default(),
    });
    let metadata = Arc::new(ObjectMetadata::new(backend, "flat_training", None).unwrap());
    let engine = Engine::new(metadata.clone(), store.clone())
        .with_vector_only_checkpoints(true)
        .with_centroid_training_budget(96 * 1024 * 1024)
        .unwrap();
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "flat".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension,
        metric,
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    for first in (0..population).step_by(128) {
        let batch = (first..(first + 128).min(population))
            .map(|row| Mutation::Upsert {
                document: document(row, dimension),
            })
            .collect();
        engine
            .apply(&principal, &id, &writer, &format!("batch-{first}"), batch)
            .await
            .unwrap();
    }
    let manifest = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    let replacement = Document {
        key: document(1, dimension).key,
        ..document(population + 5, dimension)
    };
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "selected-tail",
            vec![
                Mutation::Delete {
                    key: document(0, dimension).key,
                },
                Mutation::Upsert {
                    document: replacement.clone(),
                },
                Mutation::Upsert {
                    document: document(population, dimension),
                },
            ],
        )
        .await
        .unwrap();
    let selected = metadata.snapshot(&id).await.unwrap();
    assert_eq!(selected.manifest, Some(manifest.clone()));
    let selected_cut = selected.slot_cut.unwrap();

    let options = FlatCutTrainingOptions {
        trainer: FlatTrainingOptions {
            target_posting_bytes: target_bytes,
            samples_per_centroid: 2,
            max_distance_coordinates: 40_000_000_000,
            seed: 2026,
        },
        max_input_objects: 1000,
        max_input_bytes: 64 * 1024 * 1024,
        timeout: Duration::from_secs(95),
    };
    if verify_rejections {
        assert!(matches!(
            engine.train_flat_centroids(&principal, &id, FlatCutTrainingOptions {
                max_input_objects: 1, ..options
            }).await,
            Err(Error::Capacity(message)) if message == "flat centroid input read budget"
        ));
        assert!(matches!(
            engine.train_flat_centroids(&principal, &id, FlatCutTrainingOptions {
                trainer: FlatTrainingOptions { max_distance_coordinates: 1, ..options.trainer },
                ..options
            }).await,
            Err(Error::Capacity(message)) if message == "flat centroid distance work"
        ));
        let pressure = Engine::new(metadata.clone(), store.clone())
            .with_centroid_training_budget(1)
            .unwrap();
        assert!(matches!(
            pressure.train_flat_centroids(&principal, &id, options).await,
            Err(Error::Capacity(message)) if message == "build centroid training bytes"
        ));
        assert!(metadata.lifecycle_view(&id).await.unwrap().pins.is_empty());
    }

    store.scan.objects.store(0, Ordering::SeqCst);
    store.scan.bytes.store(0, Ordering::SeqCst);
    store.scan.paused.store(true, Ordering::SeqCst);
    let training = engine.train_flat_centroids(&principal, &id, options);
    tokio::pin!(training);
    tokio::select! {
        result = &mut training => panic!("training finished before the protected page: {result:?}"),
        result = tokio::time::timeout(Duration::from_secs(5), store.scan.reached.notified()) => result.unwrap(),
    }
    let view = metadata.lifecycle_view(&id).await.unwrap();
    assert!(view.pins.is_empty());
    assert_eq!(view.current.slot_cut.as_ref(), Some(&selected_cut));
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "later-write",
            vec![
                Mutation::Delete {
                    key: document(1, dimension).key,
                },
                Mutation::Upsert {
                    document: document(population + 1, dimension),
                },
            ],
        )
        .await
        .unwrap();
    store.scan.resume.notify_one();

    let trained = training.await.unwrap();
    assert_eq!(trained.cut, selected_cut);
    assert_eq!(trained.cursor, selected.cursor);
    assert!(
        trained.centers.len() >= minimum_k,
        "{} centroids",
        trained.centers.len()
    );
    assert_eq!(trained.centers.len(), trained.plan.clusters());
    assert_eq!(trained.assigned_rows, population);
    assert_eq!(
        trained.input_objects,
        store.scan.objects.load(Ordering::SeqCst)
    );
    assert_eq!(trained.input_bytes, store.scan.bytes.load(Ordering::SeqCst));
    assert!(trained.training_passes.iter().all(|pass| {
        pass.rows == population.min(2 * trained.centers.len()) && pass.loss.is_finite()
    }));
    if metric == Metric::Cosine {
        assert!(
            trained
                .centers
                .iter()
                .all(|center| { (center.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-10 })
        );
    }
    let mut oracle = vec![0; trained.centers.len()];
    let mut loss = 0.0;
    for document in (2..=population)
        .map(|row| document(row, dimension))
        .chain([replacement])
    {
        let coordinates = s3v_index::coordinates(metric, &document.vector);
        let (cluster, distance) = trained
            .centers
            .iter()
            .enumerate()
            .map(|(i, center)| (i, s3v_index::squared_distance(center, &coordinates)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        oracle[cluster] += 1;
        loss += distance;
    }
    assert_eq!(
        trained
            .postings
            .iter()
            .map(|posting| posting.rows)
            .collect::<Vec<_>>(),
        oracle
    );
    assert!((trained.assignment_loss - loss).abs() < 1e-6);
    assert!(
        trained
            .postings
            .iter()
            .all(|posting| posting.largest_page_bytes <= MAX_BATCH_BYTES)
    );
    let after = metadata.lifecycle_view(&id).await.unwrap();
    assert!(after.pins.is_empty());
    assert_ne!(after.current.slot_cut.as_ref(), Some(&trained.cut));
    assert_eq!(after.current.manifest, Some(manifest));
    let occupied = trained
        .postings
        .iter()
        .filter(|posting| posting.rows > 0)
        .count();
    assert!(
        occupied >= minimum_k * 3 / 4,
        "{occupied} occupied clusters"
    );
    eprintln!(
        "dimension={dimension} metric={metric:?} rows={population} k={} occupied={occupied} work_bytes={} input_objects={} input_bytes={} elapsed_ms={} training_ms={} assignment_ms={}",
        trained.centers.len(),
        trained.plan.working_bytes(),
        trained.input_objects,
        trained.input_bytes,
        trained.elapsed_ms,
        trained.training_ms,
        trained.assignment_ms,
    );
}

#[tokio::test]
async fn flat_training_uses_one_protected_cut_and_assigns_every_live_row() {
    qualify_cut(128, Metric::Euclidean, 3072, 8192, 192, true).await;
    qualify_cut(768, Metric::Cosine, 1152, 32768, 100, false).await;
}

#[tokio::test]
#[ignore = "larger synthetic sealed-cut scale check; run with --release"]
async fn realistic_flat_centroid_count_on_a_sealed_cut() {
    qualify_cut(768, Metric::Cosine, 4096, 12288, 1024, false).await;
}

#[tokio::test]
async fn scaled_checkpoint_publishes_the_protected_cut_and_preserves_it_on_failed_rebuild() {
    let backend = Arc::new(InMemory::new());
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let metadata = Arc::new(ObjectMetadata::new(backend, "scaled_checkpoint", None).unwrap());
    let canonical = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "scaled".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 16,
        metric: Metric::Euclidean,
    };
    canonical
        .create_index(&principal, &id, &schema)
        .await
        .unwrap();
    let writer = canonical
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    for first in (0..2048).step_by(128) {
        let mutations = (first..first + 128)
            .map(|row| Mutation::Upsert {
                document: document(row, schema.dimension),
            })
            .collect();
        canonical
            .apply(
                &principal,
                &id,
                &writer,
                &format!("batch-{first}"),
                mutations,
            )
            .await
            .unwrap();
    }
    let base = canonical
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    let replacement = Document {
        key: document(1, schema.dimension).key,
        metadata: BTreeMap::from([("rare".into(), serde_json::json!(true))]),
        ..document(3000, schema.dimension)
    };
    canonical
        .apply(
            &principal,
            &id,
            &writer,
            "tail",
            vec![
                Mutation::Delete {
                    key: document(0, schema.dimension).key,
                },
                Mutation::Upsert {
                    document: replacement.clone(),
                },
            ],
        )
        .await
        .unwrap();
    let selected = metadata.snapshot(&id).await.unwrap();

    let defaults = FlatCutTrainingOptions::default();
    let options = FlatCutTrainingOptions {
        trainer: FlatTrainingOptions {
            target_posting_bytes: 2048,
            ..defaults.trainer
        },
        ..defaults
    };
    let scaled = Engine::new(metadata.clone(), blobs.clone())
        .with_scaled_flat_centroids(options)
        .unwrap();
    let published = scaled
        .checkpoint(&principal, &id, &writer, base.generation)
        .await
        .unwrap();
    let after = metadata.snapshot(&id).await.unwrap();
    assert_eq!(after.slot_cut, selected.slot_cut);
    assert_eq!(after.manifest.as_ref(), Some(&published));
    assert_eq!(published.indexed_through, selected.cursor);

    let graph = s3search::checkpoint::checkpoint_references(
        blobs.as_ref(),
        &id,
        &schema,
        published.indexed_through,
        &published.object,
    )
    .await
    .unwrap();
    assert_eq!(
        graph
            .iter()
            .filter(|item| item.key.contains("/scaled-centers/"))
            .count(),
        1
    );
    assert!(
        graph
            .iter()
            .filter(|item| item.key.contains("/scaled-postings/"))
            .count()
            > 64
    );
    // The full read verifies every posting against the canonical checkpoint,
    // including the filtered replacement selected from the sealed WAL tail.
    let read = scaled.read(&principal, &id).await.unwrap();
    assert_eq!(read.records.len(), 2047);
    assert!(
        !read
            .records
            .contains_key(&document(0, schema.dimension).key)
    );
    assert_eq!(read.records[&replacement.key].document, replacement);

    let rejected = Engine::new(metadata.clone(), blobs)
        .with_scaled_flat_centroids(FlatCutTrainingOptions {
            trainer: FlatTrainingOptions {
                max_distance_coordinates: 1,
                ..options.trainer
            },
            ..options
        })
        .unwrap();
    assert!(matches!(
        rejected
            .checkpoint(&principal, &id, &writer, published.generation)
            .await,
        Err(Error::Capacity(_))
    ));
    let current = metadata.lifecycle_view(&id).await.unwrap();
    assert_eq!(current.current.manifest, Some(published));
    assert!(current.pins.is_empty());
}

struct FixtureClock(std::time::Instant, AtomicU64);

impl Clock for FixtureClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        Ok(100_000 + self.0.elapsed().as_millis() as u64 + self.1.load(Ordering::SeqCst))
    }
}

struct ServingCut {
    backend: Arc<InMemory>,
    clock: Arc<FixtureClock>,
    catalog: Arc<MemoryCatalog>,
    engine: Engine,
    metadata: Arc<ObjectMetadata>,
    blobs: Arc<ObjectStoreBlob>,
    id: IndexId,
    schema: IndexSchema,
    principal: Principal,
    writer: s3search::model::WriterToken,
}

impl ServingCut {
    async fn new(target: usize, samples: usize) -> Self {
        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
        let clock = Arc::new(FixtureClock(std::time::Instant::now(), AtomicU64::new(0)));
        let metadata = Arc::new(
            ObjectMetadata::new(backend.clone(), "serving_cut", None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let defaults = FlatCutTrainingOptions::default();
        let engine = Engine::new(metadata.clone(), blobs.clone())
            .with_scaled_flat_centroids(FlatCutTrainingOptions {
                trainer: FlatTrainingOptions {
                    target_posting_bytes: target,
                    samples_per_centroid: samples,
                    ..defaults.trainer
                },
                ..defaults
            })
            .unwrap();
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        catalog
            .create_bucket("synthetic", "stress-bucket")
            .await
            .unwrap();
        let principal = Principal::local("synthetic".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 1,
            metric: Metric::Euclidean,
        };
        let id = catalog
            .create_index("synthetic", "stress-bucket", "stress", &schema)
            .await
            .unwrap()
            .id;
        let writer = engine
            .claim_writer(&principal, &id, "writer")
            .await
            .unwrap();
        Self {
            backend,
            clock,
            catalog,
            engine,
            metadata,
            blobs,
            id,
            schema,
            principal,
            writer,
        }
    }

    async fn insert(&self, rows: std::ops::Range<usize>, duplicates: usize, padding: usize) {
        for first in (rows.start..rows.end).step_by(64) {
            let batch = (first..(first + 64).min(rows.end))
                .map(|row| {
                    let mut record = document(row, 1);
                    record.vector[0] = if row < duplicates {
                        0.0
                    } else {
                        row as f32 + 1.0
                    };
                    if row < duplicates && row % 170 == 50 {
                        record
                            .metadata
                            .insert("sample".into(), serde_json::json!(true));
                    }
                    if padding > 0 {
                        record.metadata.insert(
                            "payload".into(),
                            serde_json::Value::String("x".repeat(padding)),
                        );
                    }
                    Mutation::Upsert { document: record }
                })
                .collect();
            self.engine
                .apply(
                    &self.principal,
                    &self.id,
                    &self.writer,
                    &format!("batch-{first}"),
                    batch,
                )
                .await
                .unwrap();
        }
    }

    async fn publish(&self, generation: u64) -> Result<s3search::model::ManifestRef> {
        self.engine
            .checkpoint(&self.principal, &self.id, &self.writer, generation)
            .await
    }

    async fn layout(&self, manifest: &s3search::model::ManifestRef) -> BTreeMap<String, ObjectRef> {
        s3search::checkpoint::checkpoint_references(
            self.blobs.as_ref(),
            &self.id,
            &self.schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap()
        .into_iter()
        .filter_map(|object| {
            let (_, name) = object.key.split_once("/scaled-")?;
            Some((name.to_string(), object))
        })
        .collect()
    }
}

#[tokio::test]
#[ignore = "publishes a large flat directory; run the release qualification"]
async fn scaled_posting_page_boundary_preserves_the_previous_manifest() {
    let cut = ServingCut::new(1, 1).await;
    cut.insert(0..1024, 2, 0).await;
    let start = std::time::Instant::now();
    let manifest = cut.publish(0).await.unwrap();
    let layout = cut.layout(&manifest).await;
    assert_eq!(
        layout
            .keys()
            .filter(|key| key.starts_with("postings/"))
            .count(),
        1023
    );
    eprintln!(
        "rows=1024 occupied=1023 pages=1023 publish_ms={}",
        start.elapsed().as_millis()
    );
    cut.insert(1024..1025, 0, 0).await;
    let error = cut.publish(manifest.generation).await.unwrap_err();
    assert!(
        matches!(error, Error::Capacity(ref reason) if reason.contains("build canonical page bytes")),
        "{error:?}"
    );
    assert_eq!(
        cut.metadata
            .snapshot(&cut.id)
            .await
            .unwrap()
            .manifest
            .as_ref(),
        Some(&manifest)
    );
    // Once the changed canonical page is committed, its bytes can be reused.
    // The same 1,024 posting reservations then fit in the default owner.
    let canonical = Engine::new(cut.metadata.clone(), cut.blobs.clone())
        .with_vector_only_checkpoints(true)
        .checkpoint(&cut.principal, &cut.id, &cut.writer, manifest.generation)
        .await
        .unwrap();
    let manifest = cut.publish(canonical.generation).await.unwrap();
    let layout = cut.layout(&manifest).await;
    assert_eq!(
        layout
            .keys()
            .filter(|key| key.starts_with("postings/"))
            .count(),
        1024
    );

    cut.insert(1025..1026, 0, 0).await;
    let error = cut.publish(manifest.generation).await.unwrap_err();
    assert!(
        matches!(error, Error::Capacity(ref reason) if reason.contains("posting page count")),
        "{error:?}"
    );
    let state = cut.metadata.lifecycle_view(&cut.id).await.unwrap();
    assert_eq!(state.current.manifest.as_ref(), Some(&manifest));
    assert!(state.current.cursor > manifest.indexed_through);
    assert!(state.pins.is_empty());
    let readable = cut.engine.read(&cut.principal, &cut.id).await.unwrap();
    assert_eq!(readable.records.len(), 1026);
    assert!(readable.records.contains_key(&document(1025, 1).key));
}

#[tokio::test]
async fn duplicate_postings_split_deterministically_across_publications() {
    const ROWS: usize = 2048;
    const DUPLICATES: usize = 1792;
    let cut = ServingCut::new(64 * 1024, 16).await;
    cut.insert(0..ROWS, DUPLICATES, 1536).await;
    let first = cut.publish(0).await.unwrap();
    let second = cut.publish(first.generation).await.unwrap();
    assert_eq!(first.indexed_through, second.indexed_through);
    assert!(second.generation > first.generation);
    let layout = cut.layout(&first).await;
    let rebuilt = cut.layout(&second).await;
    assert!(!layout.is_empty());
    assert_eq!(
        layout
            .iter()
            .map(|(name, object)| (name, &object.sha256))
            .collect::<Vec<_>>(),
        rebuilt
            .iter()
            .map(|(name, object)| (name, &object.sha256))
            .collect::<Vec<_>>()
    );
    let mut all_rows = std::collections::BTreeSet::new();
    let mut duplicate_pages = std::collections::BTreeSet::new();
    let mut duplicate_clusters = std::collections::BTreeSet::new();
    let mut duplicates = 0;
    let mut pages = 0;
    let mut largest_page = 0;
    let mut largest_object = 0;
    for (name, object) in &layout {
        let Some(address) = name.strip_prefix("postings/") else {
            continue;
        };
        let (cluster, _) = address.split_once('/').unwrap();
        pages += 1;
        largest_object = largest_object.max(object.bytes);
        let payload = cut.blobs.get(object).await.unwrap();
        largest_page = largest_page.max(payload.len());
        assert!(payload.len() <= MAX_BATCH_BYTES);
        for record in s3v_format::checkpoint::decode_packed_records(
            &payload,
            &cut.id,
            &cut.schema,
            first.indexed_through,
        )
        .unwrap()
        {
            if record.document.vector[0] == 0.0 {
                duplicate_clusters.insert(cluster);
                duplicate_pages.insert(address);
                duplicates += 1;
            }
            assert!(all_rows.insert(record.document.key));
        }
    }
    assert_eq!(duplicates, DUPLICATES);
    assert_eq!(duplicate_clusters.len(), 1);
    assert!(duplicate_pages.len() > 1);
    assert_eq!(
        all_rows,
        (0..ROWS).map(|row| document(row, 1).key).collect()
    );
    // The ten selected ties span the split posting, including the last page.
    let api_for = |blobs: Arc<dyn BlobStore>| {
        let reader = Engine::new(cut.metadata.clone(), blobs)
            .with_uncached_centroid_reads(1, 4)
            .with_filtered_query_route(s3search::engine::FilteredQueryRoute::Ann);
        Api::new(
            Arc::new(reader),
            cut.catalog.clone(),
            ApiConfig {
                region: "sfo3".into(),
                account_id: "000000000000".into(),
                writer_owner: "reader".into(),
            },
        )
        .unwrap()
    };
    let request = serde_json::json!({
        "vectorBucketName":"stress-bucket", "indexName":"stress", "topK":10,
        "queryVector":{"float32":[0.0]}, "filter":{"sample":{"$eq":true}}
    });
    let body = serde_json::to_vec(&request).unwrap();
    let result = api_for(cut.blobs.clone())
        .dispatch(&cut.principal, "QueryVectors", &body)
        .await;
    assert_eq!(result.status, 200, "{}", result.body);
    let keys: Vec<_> = result.body["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|hit| hit["key"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        keys,
        (50..DUPLICATES)
            .step_by(170)
            .take(10)
            .map(|row| document(row, 1).key)
            .collect::<Vec<_>>()
    );
    // Inject a refusal on the last required page of the currently published group.
    let last_page = format!("postings/{}", duplicate_pages.last().unwrap());
    let unavailable = Arc::new(RejectPostingRead {
        inner: cut.blobs.clone(),
        target: rebuilt[&last_page].clone(),
        reached: AtomicBool::new(false),
    });
    let rejected = api_for(unavailable.clone())
        .dispatch(&cut.principal, "QueryVectors", &body)
        .await;
    assert!(unavailable.reached.load(Ordering::SeqCst));
    assert_eq!(rejected.status, 503, "{}", rejected.body);
    assert!(rejected.body.get("vectors").is_none());
    eprintln!(
        "skew rows={ROWS} identical={duplicates} physical_pages={pages} hot_group_pages={} max_page_bytes={largest_page} max_object_bytes={largest_object}",
        duplicate_pages.len()
    );
}

struct RejectPostingRead {
    inner: Arc<ObjectStoreBlob>,
    target: ObjectRef,
    reached: AtomicBool,
}

#[async_trait]
impl BlobStore for RejectPostingRead {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn get(&self, object: &ObjectRef) -> Result<Bytes> {
        if object == &self.target {
            self.reached.store(true, Ordering::SeqCst);
            return Err(Error::Capacity(
                "injected posting page admission failure".into(),
            ));
        }
        self.inner.get(object).await
    }
}

struct FailCenterUpload {
    inner: Arc<ObjectStoreBlob>,
    postings: std::sync::Mutex<Vec<ObjectRef>>,
}

#[async_trait]
impl BlobStore for FailCenterUpload {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        if key.ends_with("/scaled-centers/0") {
            return Err(Error::Dependency("injected center upload failure".into()));
        }
        let stored = self.inner.put(key, bytes).await?;
        if key.contains("/scaled-postings/") {
            self.postings.lock().unwrap().push(stored.clone());
        }
        Ok(stored)
    }

    async fn get(&self, object: &ObjectRef) -> Result<Bytes> {
        self.inner.get(object).await
    }
}

#[tokio::test]
async fn partial_scaled_upload_preserves_visibility_and_rebuilds_in_a_fresh_prefix() {
    let cut = ServingCut::new(MAX_BATCH_BYTES, 16).await;
    cut.insert(0..1024, 0, 0).await;
    let base = cut.publish(0).await.unwrap();
    cut.insert(1024..1025, 0, 0).await;
    let selected = cut.metadata.snapshot(&cut.id).await.unwrap();
    let faulty_blobs = Arc::new(FailCenterUpload {
        inner: cut.blobs.clone(),
        postings: std::sync::Mutex::new(Vec::new()),
    });
    let faulty = Engine::new(cut.metadata.clone(), faulty_blobs.clone())
        .with_scaled_flat_centroids(FlatCutTrainingOptions::default())
        .unwrap();
    let error = faulty
        .checkpoint(&cut.principal, &cut.id, &cut.writer, base.generation)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::Dependency(ref message) if message == "injected center upload failure"),
        "{error:?}"
    );
    let uploaded = faulty_blobs.postings.lock().unwrap().clone();
    assert!(!uploaded.is_empty());
    for posting in &uploaded {
        assert!(!cut.blobs.get(posting).await.unwrap().is_empty());
    }

    let view = cut.metadata.lifecycle_view(&cut.id).await.unwrap();
    assert_eq!(view.current.manifest.as_ref(), Some(&base));
    assert_eq!(view.current.slot_cut, selected.slot_cut);
    assert!(view.pins.is_empty());
    let visible = cut.engine.read(&cut.principal, &cut.id).await.unwrap();
    assert_eq!(visible.records.len(), 1025);
    assert!(visible.records.contains_key(&document(1024, 1).key));

    let gc = cut.engine.gc_plan(&cut.principal, &cut.id).await.unwrap();
    assert!(uploaded.iter().all(|object| !gc.protected.contains(object)));
    eprintln!(
        "failed format 14 upload left {} posting objects, {} in the reference-only GC candidate list",
        uploaded.len(),
        uploaded
            .iter()
            .filter(|object| gc.candidates.contains(object))
            .count()
    );

    let writer = cut
        .engine
        .claim_writer(&cut.principal, &cut.id, "retry-worker")
        .await
        .unwrap();
    let replacement = cut
        .engine
        .checkpoint(&cut.principal, &cut.id, &writer, base.generation)
        .await
        .unwrap();
    assert!(writer.epoch > cut.writer.epoch);
    assert_eq!(replacement.indexed_through, selected.cursor);
    let graph = cut.layout(&replacement).await;
    let failed_prefix = uploaded[0].key.split_once("/scaled-postings/").unwrap().0;
    assert!(
        graph
            .values()
            .all(|object| !object.key.starts_with(failed_prefix))
    );
    assert_eq!(
        cut.metadata.snapshot(&cut.id).await.unwrap().manifest,
        Some(replacement)
    );
}

#[tokio::test]
async fn reused_scaled_postings_survive_gc_and_restore_with_old_and_new_scopes() {
    let mut cut = ServingCut::new(48 * 1024, 4).await;
    cut.engine = cut.engine.with_scaled_posting_reuse(true);
    // The zero-coordinate cluster spans multiple pages. Editing a single row
    // leaves a page in the affected cluster as well as entire clusters intact.
    cut.insert(0..1536, 1100, 1100).await;
    let old = cut.publish(0).await.unwrap();
    let old_graph = cut.layout(&old).await;
    let pin = cut
        .engine
        .pin_snapshot(
            &cut.principal,
            &cut.id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            Duration::from_secs(120),
        )
        .await
        .unwrap();

    let replacement = Document {
        key: document(50, 1).key,
        vector: vec![1500.],
        metadata: BTreeMap::from([("new".into(), serde_json::json!(true))]),
        text: None,
    };
    let deleted = document(51, 1).key;
    cut.engine
        .apply(
            &cut.principal,
            &cut.id,
            &cut.writer,
            "change",
            vec![
                Mutation::Delete {
                    key: deleted.clone(),
                },
                Mutation::Upsert {
                    document: replacement.clone(),
                },
                Mutation::Upsert {
                    document: Document {
                        vector: vec![2000.],
                        ..document(1536, 1)
                    },
                },
            ],
        )
        .await
        .unwrap();
    let new = cut.publish(old.generation).await.unwrap();
    let new_graph = cut.layout(&new).await;
    let manifest: serde_json::Value =
        serde_json::from_slice(&cut.blobs.get(&new.object).await.unwrap()).unwrap();
    assert_eq!(manifest["format_version"], 15);
    assert_eq!(
        manifest["scaled_flat"]["reused"]["trained_through"],
        old.indexed_through
    );
    let shared: Vec<_> = old_graph
        .iter()
        .filter(|(_, object)| new_graph.values().any(|other| other == *object))
        .collect();
    assert!(shared.iter().any(|(role, _)| role.starts_with("centers/")));
    let mut edited_cluster = None;
    for (role, reference) in &old_graph {
        if let Some(address) = role.strip_prefix("postings/") {
            let body = cut.blobs.get(reference).await.unwrap();
            let records = s3v_format::checkpoint::decode_packed_records(
                &body,
                &cut.id,
                &cut.schema,
                old.indexed_through,
            )
            .unwrap();
            if records.iter().any(|record| record.document.key == deleted) {
                edited_cluster = Some(address.split_once('/').unwrap().0);
                assert!(!new_graph.values().any(|new| new == reference));
                break;
            }
        }
    }
    let edited_prefix = format!(
        "postings/{}/",
        edited_cluster.expect("deleted key's cluster")
    );
    assert!(
        shared
            .iter()
            .any(|(role, _)| role.starts_with(&edited_prefix))
    );
    assert!(new_graph.iter().any(|(name, object)| {
        name.starts_with("postings/") && !old_graph.values().any(|old| old == object)
    }));

    let ticket_id = uuid::Uuid::new_v4().to_string();
    assert!(
        cut.engine
            .retire_manifests(&cut.principal, &cut.id, &ticket_id, &[old.generation])
            .await
            .is_err()
    );
    let load = async |manifest: &s3search::model::ManifestRef| {
        s3search::checkpoint::load_checkpoint(
            cut.blobs.as_ref(),
            &cut.id,
            &cut.schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap()
        .0
    };
    let original = load(&old).await;
    assert!(original.contains_key(&deleted));
    assert_eq!(original[&replacement.key].document.vector, vec![0.]);
    cut.engine
        .release_pin(&cut.principal, &cut.id, &pin.token)
        .await
        .unwrap();
    let ticket = cut
        .engine
        .retire_manifests(&cut.principal, &cut.id, &ticket_id, &[old.generation])
        .await
        .unwrap();
    assert!(ticket.objects.contains(&old.object));
    assert!(
        shared
            .iter()
            .all(|(_, object)| !ticket.objects.contains(object))
    );
    let deadline = cut
        .metadata
        .retirement_grace(&cut.id, &ticket_id)
        .await
        .unwrap();
    cut.clock.1.fetch_add(
        deadline.saturating_sub(cut.clock.now_ms().unwrap()),
        Ordering::SeqCst,
    );
    let completed = cut
        .engine
        .delete_retired(&cut.principal, &cut.id, &ticket_id)
        .await
        .unwrap();
    assert!(completed.completed);
    let old_path = Path::from(old.object.key.clone());
    assert!(matches!(
        cut.backend.head(&old_path).await,
        Err(object_store::Error::NotFound { .. })
    ));

    let restored = load(&new).await;
    assert!(!restored.contains_key(&deleted));
    assert_eq!(restored[&replacement.key].document, replacement);
    assert!(restored.contains_key(&document(1536, 1).key));
    assert_eq!(restored.len(), original.len());
    let cold = Engine::new(cut.metadata.clone(), cut.blobs.clone());
    assert_eq!(
        cold.read(&cut.principal, &cut.id).await.unwrap().records,
        restored
    );

    cut.engine
        .apply(
            &cut.principal,
            &cut.id,
            &cut.writer,
            "absent-delete",
            vec![Mutation::Delete {
                key: "absent".into(),
            }],
        )
        .await
        .unwrap();
    let third = cut.publish(new.generation).await.unwrap();
    assert_eq!(third.indexed_through, new.indexed_through + 1);
    assert_eq!(cut.layout(&third).await, new_graph);
    assert_eq!(load(&third).await, restored);
}

#[tokio::test]
async fn reused_scaled_postings_serve_mutations_on_packed_and_ann_routes() {
    use s3search::{
        engine::FilteredQueryRoute,
        metrics::{FilteredQueryReport, FilteredQueryRoute as ObservedRoute, Metrics},
    };
    use std::sync::Mutex;

    const ROWS: usize = 1536;
    const DUPLICATES: usize = 1100;
    const PADDING: usize = 1100;
    const TOP_K: usize = 3;
    const PROBES: usize = s3v_format::layout::MAX_SCALED_FLAT_CLUSTERS;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Edit {
        Identical,
        Delete,
        AbsentDelete,
        MetadataOnly,
        MoveOut,
        MoveIn,
        Insert,
        RepeatedReuse,
        Overflow,
    }
    let cases = [
        (Edit::Identical, "identical document replacement"),
        (Edit::Delete, "delete"),
        (Edit::AbsentDelete, "absent delete"),
        (Edit::MetadataOnly, "metadata-only replacement"),
        (Edit::MoveOut, "move out of duplicate cluster"),
        (Edit::MoveIn, "move into duplicate cluster"),
        (Edit::Insert, "insert new key"),
        (Edit::RepeatedReuse, "reuse a format-15 generation again"),
        (Edit::Overflow, "unknown overflow summary"),
    ];
    for (case, case_name) in cases {
        let mut cut = ServingCut::new(48 * 1024, 4).await;
        cut.engine = cut.engine.with_scaled_posting_reuse(true);
        cut.insert(0..ROWS, DUPLICATES, PADDING).await;
        let base = cut.publish(0).await.unwrap();
        let mut expected: BTreeMap<String, Document> = cut
            .engine
            .read(&cut.principal, &cut.id)
            .await
            .unwrap()
            .records
            .into_iter()
            .map(|(key, record)| (key, record.document))
            .collect();
        let waves = {
            let edited = |row: usize, vector: f32| {
                let mut record = expected[&document(row, 1).key].clone();
                record.vector = vec![vector];
                record.metadata.insert("moved".into(), true.into());
                record
            };
            match case {
                Edit::Identical => vec![vec![Mutation::Upsert {
                    document: expected[&document(0, 1).key].clone(),
                }]],
                Edit::Delete => vec![vec![Mutation::Delete {
                    key: document(0, 1).key,
                }]],
                Edit::AbsentDelete => vec![vec![Mutation::Delete {
                    key: document(ROWS + 1, 1).key,
                }]],
                Edit::MetadataOnly => vec![vec![Mutation::Upsert {
                    document: edited(0, 0.0),
                }]],
                Edit::MoveOut => vec![vec![Mutation::Upsert {
                    document: edited(1, 2500.0),
                }]],
                Edit::MoveIn => vec![vec![Mutation::Upsert {
                    document: edited(1500, 0.0),
                }]],
                Edit::Insert => vec![vec![Mutation::Upsert {
                    document: Document {
                        key: "inserted".into(),
                        vector: vec![1.0],
                        text: None,
                        metadata: BTreeMap::from([
                            ("moved".into(), true.into()),
                            ("payload".into(), "x".repeat(PADDING).into()),
                        ]),
                    },
                }]],
                Edit::RepeatedReuse => {
                    let mut second = edited(1, 0.0);
                    second.metadata.remove("moved");
                    second.metadata.insert("second_reuse".into(), true.into());
                    vec![
                        vec![Mutation::Upsert {
                            document: edited(0, 0.0),
                        }],
                        vec![Mutation::Upsert { document: second }],
                    ]
                }
                Edit::Overflow => vec![
                    (0..=s3v_index::centroid_blocks::MAX_FILTER_TERMS)
                        .map(|row| {
                            let mut record = edited(row, 0.0);
                            record.metadata.insert("overflow_value".into(), row.into());
                            Mutation::Upsert { document: record }
                        })
                        .collect(),
                ],
            }
        };
        let mutation_count: usize = waves.iter().map(Vec::len).sum();
        let mut previous = base.clone();
        for (ordinal, mutations) in waves.iter().enumerate() {
            for mutation in mutations {
                match mutation {
                    Mutation::Upsert { document } => {
                        expected.insert(document.key.clone(), document.clone());
                    }
                    Mutation::Delete { key } => {
                        expected.remove(key);
                    }
                }
            }
            let selected = cut.metadata.snapshot(&cut.id).await.unwrap().cursor;
            let token = cut
                .engine
                .apply(
                    &cut.principal,
                    &cut.id,
                    &cut.writer,
                    &format!("mutation-{ordinal}"),
                    mutations.clone(),
                )
                .await
                .unwrap();
            assert_eq!(
                token.last_sequence - token.first_sequence + 1,
                mutations.len() as u64
            );
            assert_eq!(token.last_sequence, selected + mutations.len() as u64);
            if case == Edit::RepeatedReuse && ordinal == 0 {
                previous = cut.publish(previous.generation).await.unwrap();
                let manifest: serde_json::Value =
                    serde_json::from_slice(&cut.blobs.get(&previous.object).await.unwrap())
                        .unwrap();
                assert_eq!(manifest["format_version"], 15, "{case_name}");
            }
        }
        let manifest = cut.publish(previous.generation).await.unwrap();
        let encoded_manifest: serde_json::Value =
            serde_json::from_slice(&cut.blobs.get(&manifest.object).await.unwrap()).unwrap();
        assert_eq!(encoded_manifest["format_version"], 15, "{case_name}");
        // Reuse retains the original centroid-training watermark, not this
        // manifest's newer indexed cursor.
        assert_eq!(
            encoded_manifest["scaled_flat"]["reused"]["trained_through"], base.indexed_through,
            "{case_name}"
        );
        assert_eq!(
            manifest.indexed_through,
            base.indexed_through + mutation_count as u64
        );
        let previous_graph = cut.layout(&previous).await;
        let current_graph = cut.layout(&manifest).await;
        assert!(
            current_graph
                .values()
                .any(|object| previous_graph.values().any(|old| old == object)),
            "{case_name} did not retain an immutable posting or center reference"
        );
        let actual = Engine::new(cut.metadata.clone(), cut.blobs.clone())
            .read(&cut.principal, &cut.id)
            .await
            .unwrap();
        let projected: BTreeMap<String, Document> = actual
            .records
            .into_iter()
            .map(|(key, record)| (key, record.document))
            .collect();
        assert_eq!(projected, expected, "{case_name}: live document map");

        let extra = match case {
            Edit::Overflow => ("overflow_value", 64.into()),
            Edit::Identical | Edit::Delete | Edit::AbsentDelete => ("sample", true.into()),
            _ => ("moved", true.into()),
        };
        for (field, value) in [
            ("payload", serde_json::Value::String("x".repeat(PADDING))),
            extra,
        ] {
            let mut expected_hits: Vec<_> = expected
                .values()
                .filter(|record| record.metadata.get(field) == Some(&value))
                .map(|record| (record, f64::from(record.vector[0]).abs()))
                .collect();
            expected_hits.sort_by(|(left, left_distance), (right, right_distance)| {
                left_distance
                    .total_cmp(right_distance)
                    .then_with(|| left.key.cmp(&right.key))
            });
            expected_hits.truncate(TOP_K);
            let filter = serde_json::json!({ "$eq": value });
            let filter = serde_json::Value::Object([(field.into(), filter)].into_iter().collect());
            let request = serde_json::to_vec(&serde_json::json!({
                "vectorBucketName": "stress-bucket",
                "indexName": "stress",
                "topK": TOP_K,
                "queryVector": {"float32": [0.0]},
                "filter": filter,
                "returnDistance": true,
                "returnMetadata": true,
            }))
            .unwrap();
            for (mode, expected_route) in [
                (FilteredQueryRoute::Exact, ObservedRoute::PackedExact),
                (FilteredQueryRoute::Ann, ObservedRoute::FixedAnn),
            ] {
                let reports = Arc::new(Mutex::new(Vec::<FilteredQueryReport>::new()));
                let captured = reports.clone();
                let metrics = Arc::new(Metrics::default());
                metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
                    captured.lock().unwrap().push(report);
                })));
                let reader = Engine::with_metrics(cut.metadata.clone(), cut.blobs.clone(), metrics)
                    .with_vector_only_checkpoints(true)
                    .with_scaled_centroid_probe_cap(PROBES)
                    .unwrap()
                    .with_uncached_centroid_reads(PROBES, 4)
                    .with_filtered_query_route(mode);
                let api = Api::new(
                    Arc::new(reader),
                    cut.catalog.clone(),
                    ApiConfig {
                        region: "sfo3".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "reader".into(),
                    },
                )
                .unwrap();
                let response = api.dispatch(&cut.principal, "QueryVectors", &request).await;
                assert_eq!(
                    response.status, 200,
                    "{case_name}/{field}: {}",
                    response.body
                );
                let hits = response.body["vectors"].as_array().unwrap();
                assert_eq!(hits.len(), expected_hits.len(), "{case_name}/{field}");
                for (hit, (expected_document, expected_distance)) in
                    hits.iter().zip(expected_hits.iter())
                {
                    assert_eq!(hit["key"], expected_document.key, "{case_name}/{field}");
                    assert_eq!(
                        hit["distance"].as_f64().unwrap(),
                        f64::from(*expected_distance as f32),
                        "{case_name}/{field}: distance"
                    );
                    assert_eq!(
                        hit["metadata"],
                        serde_json::to_value(&expected_document.metadata).unwrap(),
                        "{case_name}/{field}: metadata"
                    );
                }
                let reports = reports.lock().unwrap();
                assert_eq!(
                    reports.len(),
                    1,
                    "{case_name}/{field}: missing route report"
                );
                assert_eq!(reports[0].route, expected_route, "{case_name}/{field}");
            }
        }
    }
}

#[tokio::test]
async fn accumulated_changes_retrain_scaled_centers_and_restart_reuse() {
    let mut cut = ServingCut::new(48 * 1024, 4).await;
    cut.engine = cut.engine.with_scaled_posting_reuse(true);
    cut.insert(0..1536, 1100, 1100).await;
    let mut manifest = cut.publish(0).await.unwrap();
    let mut trained_at = manifest.indexed_through;
    let mut next = 1536;
    for (count, expect_reuse) in [(128, true), (128, true), (1, false), (1, true)] {
        cut.insert(next..next + count, 0, 0).await;
        next += count;
        manifest = cut.publish(manifest.generation).await.unwrap();
        assert_eq!(manifest.indexed_through, next as u64);
        let encoded: serde_json::Value =
            serde_json::from_slice(&cut.blobs.get(&manifest.object).await.unwrap()).unwrap();
        if expect_reuse {
            assert_eq!(encoded["format_version"], 15);
            assert_eq!(
                encoded["scaled_flat"]["reused"]["trained_through"],
                trained_at
            );
        } else {
            assert_eq!(encoded["format_version"], 14);
            assert!(encoded["scaled_flat"]["reused"].is_null());
            trained_at = manifest.indexed_through;
        }
        let read = cut.engine.read(&cut.principal, &cut.id).await.unwrap();
        assert_eq!(read.cursor, manifest.indexed_through);
        assert_eq!(read.records.len(), next);
        for row in 1536..next {
            let value = &read.records[&document(row, 1).key];
            assert_eq!(value.sequence, (row + 1) as u64);
            assert_eq!(value.document.vector, [(row + 1) as f32]);
        }
    }
}

#[tokio::test]
async fn scaled_flat_int8_1024d_cosine_writes_compact_postings_and_hits_snapshot_cache() {
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()).with_conditional_blobs(),
        scan: Scan::default(),
    });
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "scaled_int8_1024d", None).unwrap());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mut flat = FlatCutTrainingOptions::default();
    flat.trainer.target_posting_bytes = 1024 * 1024;
    let seed_engine = Arc::new(s3search::object_runtime::configure_int8_compact_candidates(
        Engine::new(metadata.clone(), store.clone())
            .with_vector_only_checkpoints(true)
            .with_scaled_flat_centroids(flat)
            .unwrap()
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
        Some(32),
        true,
    ));

    let tenant = "tenant";
    let bucket = "scaled-int8-1024d-bucket";
    let index_name = "scaled-int8-1024d";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 1024,
        metric: Metric::Cosine,
    };
    let record = catalog
        .create_index(tenant, bucket, index_name, &schema)
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "writer")
        .await
        .unwrap();

    let count = s3v_index::MIN_RECORDS * 2;
    let mut docs = Vec::with_capacity(count);
    for i in 0..count {
        let mut vec = vec![0.02_f32; schema.dimension];
        let cluster = i % 8;
        for d in 0..64 {
            vec[(cluster * 64 + d) % schema.dimension] = 1.0 + (i % 5) as f32 * 0.1;
        }
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut vec {
            *v /= norm;
        }
        docs.push(Document {
            key: format!("doc-{i:04}"),
            vector: vec,
            metadata: BTreeMap::from([
                ("cluster".into(), serde_json::json!(cluster)),
                (
                    "group".into(),
                    serde_json::json!(if i % 2 == 0 { "even" } else { "odd" }),
                ),
            ]),
            text: None,
        });
    }
    let mut expected_generation = 0u64;
    let mut seeded = 0usize;
    let total = docs.len();
    for (chunk_idx, chunk) in docs.chunks(32).enumerate() {
        let mutations = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_idx:03}"),
                mutations,
            )
            .await
            .unwrap();
        seeded += chunk.len();
        if seeded.is_multiple_of(256) || seeded == total {
            expected_generation = seed_engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            seed_engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }
    drop(seed_engine);

    let snapshot = metadata.snapshot(&record.id).await.unwrap();
    let manifest = snapshot.manifest.expect("published scaled flat manifest");
    let encoded: serde_json::Value =
        serde_json::from_slice(&store.get(&manifest.object).await.unwrap()).unwrap();
    assert_eq!(encoded["format_version"], 14);
    assert_eq!(
        encoded["scaled_flat"]["recipe"], 2,
        "1024d ScaledFlat Int8 must emit RECIPE_COMPACT=2, got: {}",
        encoded["scaled_flat"]
    );
    let centroids = encoded["centroids"].as_array().unwrap();
    assert!(!centroids.is_empty());
    assert!(
        centroids.iter().all(|cluster| cluster["encoding"] == "int8"
            && !cluster["rerank_pages"].as_array().unwrap().is_empty()),
        "every scaled flat compact cluster must carry int8 encoding and rerank_pages"
    );
    let canonical_bytes: u64 = encoded["records_pages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|page| page["bytes"].as_u64().unwrap())
        .sum();

    let reader = Arc::new(
        Engine::new(metadata, store.clone())
            .with_vector_only_checkpoints(true)
            .with_centroid_probes(2)
            .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Api::new(
        reader,
        catalog,
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "reader".into(),
        },
    )
    .unwrap();

    let request = serde_json::to_vec(&serde_json::json!({
        "vectorBucketName": bucket,
        "indexName": index_name,
        "topK": 10,
        "queryVector": { "float32": docs[17].vector },
        "returnDistance": true
    }))
    .unwrap();

    store.scan.objects.store(0, Ordering::SeqCst);
    store.scan.bytes.store(0, Ordering::SeqCst);
    let cold = api.dispatch(&principal, "QueryVectors", &request).await;
    assert_eq!(cold.status, 200, "cold query failed: {}", cold.body);
    let cold_objects = store.scan.objects.load(Ordering::SeqCst);
    let cold_bytes = store.scan.bytes.load(Ordering::SeqCst);
    assert!(cold_objects > 0);
    assert!(
        cold_bytes < canonical_bytes,
        "cold compact scaled flat bytes ({cold_bytes}) must stay below canonical scan ({canonical_bytes})"
    );
    let cold_hits = cold.body["vectors"].as_array().unwrap();
    assert_eq!(cold_hits.len(), 10);
    assert_eq!(cold_hits[0]["key"], docs[17].key);

    store.scan.objects.store(0, Ordering::SeqCst);
    store.scan.bytes.store(0, Ordering::SeqCst);
    let warm = api.dispatch(&principal, "QueryVectors", &request).await;
    assert_eq!(warm.status, 200, "warm query failed: {}", warm.body);
    assert_eq!(
        store.scan.objects.load(Ordering::SeqCst),
        0,
        "warm query must hit SnapshotCache with zero backing object reads"
    );
    assert_eq!(store.scan.bytes.load(Ordering::SeqCst), 0);
    assert_eq!(warm.body["vectors"], cold.body["vectors"]);
}

#[tokio::test]
async fn scaled_flat_int8_768d_cosine_canonical_rerank_writes_compact_postings_and_queries_accurately()
 {
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()).with_conditional_blobs(),
        scan: Scan::default(),
    });
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "scaled_int8_768d_canonical", None).unwrap());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mut flat = FlatCutTrainingOptions::default();
    flat.trainer.target_posting_bytes = 512 * 1024;
    let seed_engine = Arc::new(s3search::object_runtime::configure_int8_compact_candidates(
        Engine::new(metadata.clone(), store.clone())
            .with_vector_only_checkpoints(true)
            .with_scaled_flat_centroids(flat)
            .unwrap()
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
        Some(64),
        false,
    ));

    let tenant = "tenant";
    let bucket = "scaled-int8-768d-bucket";
    let index_name = "scaled-int8-768d";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let record = catalog
        .create_index(tenant, bucket, index_name, &schema)
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "writer")
        .await
        .unwrap();

    let count = s3v_index::MIN_RECORDS * 2;
    let mut docs = Vec::with_capacity(count);
    for i in 0..count {
        let mut vec = vec![0.02_f32; schema.dimension];
        let cluster = i % 8;
        for d in 0..64 {
            vec[(cluster * 64 + d) % schema.dimension] = 1.0 + (i % 5) as f32 * 0.1;
        }
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut vec {
            *v /= norm;
        }
        docs.push(Document {
            key: format!("doc-{i:04}"),
            vector: vec,
            metadata: BTreeMap::from([
                ("cluster".into(), serde_json::json!(cluster)),
                (
                    "group".into(),
                    serde_json::json!(if i % 2 == 0 { "even" } else { "odd" }),
                ),
            ]),
            text: None,
        });
    }
    let mut expected_generation = 0u64;
    let mut seeded = 0usize;
    let total = docs.len();
    for (chunk_idx, chunk) in docs.chunks(32).enumerate() {
        let mutations = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_idx:03}"),
                mutations,
            )
            .await
            .unwrap();
        seeded += chunk.len();
        if seeded.is_multiple_of(256) || seeded == total {
            expected_generation = seed_engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            seed_engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }
    drop(seed_engine);

    let snapshot = metadata.snapshot(&record.id).await.unwrap();
    let manifest = snapshot.manifest.expect("published scaled flat manifest");
    let encoded: serde_json::Value =
        serde_json::from_slice(&store.get(&manifest.object).await.unwrap()).unwrap();
    assert_eq!(encoded["format_version"], 14);
    assert_eq!(encoded["scaled_flat"]["recipe"], 2);
    let centroids = encoded["centroids"].as_array().unwrap();
    assert!(!centroids.is_empty());
    assert!(
        centroids.iter().all(|cluster| cluster["encoding"] == "int8"
            && cluster
                .get("rerank_pages")
                .is_none_or(|pages| pages.as_array().is_some_and(Vec::is_empty))),
        "canonical-rerank scaled_flat Int8 must emit int8 with empty rerank_pages"
    );
    let canonical_bytes: u64 = encoded["records_pages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|page| page["bytes"].as_u64().unwrap())
        .sum();
    let listed: Vec<_> =
        futures::TryStreamExt::try_collect(object_store::ObjectStore::list(backend.as_ref(), None))
            .await
            .unwrap();
    assert!(
        listed
            .iter()
            .all(|meta| !meta.location.as_ref().contains("/centroid-rerank/")),
        "canonical-rerank mode must upload zero /centroid-rerank/ objects"
    );

    let reader = Arc::new(
        Engine::new(metadata, store.clone())
            .with_vector_only_checkpoints(true)
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Api::new(
        reader,
        catalog,
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "reader".into(),
        },
    )
    .unwrap();

    let exact_top10 = |query: &[f32], filter_cluster: Option<usize>| -> Vec<String> {
        let mut exact: Vec<(f64, String)> = docs
            .iter()
            .filter(|doc| {
                filter_cluster.is_none_or(|c| {
                    doc.metadata.get("cluster").and_then(|v| v.as_u64()) == Some(c as u64)
                })
            })
            .map(|doc| {
                let dot: f64 = doc
                    .vector
                    .iter()
                    .zip(query)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                (1.0 - dot, doc.key.clone())
            })
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        exact.into_iter().take(10).map(|(_, k)| k).collect()
    };

    // Cold + warm unfiltered queries across multiple clusters verify recall@10 >= 0.95 and SnapshotCache hits.
    let mut cold_overlap_total = 0usize;
    let query_indices = [0usize, 1, 2, 3, 4, 5, 6, 7, 17, 25];
    for (pos, &doc_idx) in query_indices.iter().enumerate() {
        let req = serde_json::to_vec(&serde_json::json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "topK": 10,
            "queryVector": { "float32": docs[doc_idx].vector },
            "returnDistance": true
        }))
        .unwrap();
        if pos == 0 {
            store.scan.objects.store(0, Ordering::SeqCst);
            store.scan.bytes.store(0, Ordering::SeqCst);
        }
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200, "cold query failed: {}", resp.body);
        if pos == 0 {
            let cold_objects = store.scan.objects.load(Ordering::SeqCst);
            let cold_bytes = store.scan.bytes.load(Ordering::SeqCst);
            assert!(cold_objects > 0);
            assert!(
                cold_bytes < canonical_bytes,
                "cold canonical-rerank compact bytes ({cold_bytes}) must stay below full canonical scan ({canonical_bytes})"
            );
        }
        let hits: std::collections::BTreeSet<String> = resp.body["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let truth: std::collections::BTreeSet<String> = exact_top10(&docs[doc_idx].vector, None)
            .into_iter()
            .collect();
        cold_overlap_total += hits.intersection(&truth).count();
    }
    let cold_recall = cold_overlap_total as f64 / (query_indices.len() * 10) as f64;
    assert!(
        cold_recall >= 0.95,
        "expected cold recall@10 >= 0.95, got {cold_recall:.4}"
    );

    // Warm queries hit SnapshotCache with zero backing object reads.
    store.scan.objects.store(0, Ordering::SeqCst);
    store.scan.bytes.store(0, Ordering::SeqCst);
    let mut warm_overlap_total = 0usize;
    for &doc_idx in &query_indices {
        let req = serde_json::to_vec(&serde_json::json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "topK": 10,
            "queryVector": { "float32": docs[doc_idx].vector },
            "returnDistance": true
        }))
        .unwrap();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200, "warm query failed: {}", resp.body);
        let hits: std::collections::BTreeSet<String> = resp.body["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let truth: std::collections::BTreeSet<String> = exact_top10(&docs[doc_idx].vector, None)
            .into_iter()
            .collect();
        warm_overlap_total += hits.intersection(&truth).count();
    }
    assert_eq!(store.scan.objects.load(Ordering::SeqCst), 0);
    assert_eq!(store.scan.bytes.load(Ordering::SeqCst), 0);
    let warm_recall = warm_overlap_total as f64 / (query_indices.len() * 10) as f64;
    assert!(
        warm_recall >= 0.95,
        "expected warm recall@10 >= 0.95, got {warm_recall:.4}"
    );

    // Filtered query works cleanly over the same Int8 scaled_flat checkpoint.
    let filtered_req = serde_json::to_vec(&serde_json::json!({
        "vectorBucketName": bucket,
        "indexName": index_name,
        "topK": 10,
        "queryVector": { "float32": docs[19].vector },
        "filter": { "cluster": { "$eq": 3 } },
        "returnDistance": true,
        "returnMetadata": true
    }))
    .unwrap();
    let filtered = api
        .dispatch(&principal, "QueryVectors", &filtered_req)
        .await;
    assert_eq!(
        filtered.status, 200,
        "filtered query failed: {}",
        filtered.body
    );
    let filtered_hits = filtered.body["vectors"].as_array().unwrap();
    assert_eq!(filtered_hits.len(), 10);
    assert!(
        filtered_hits
            .iter()
            .all(|v| v["metadata"]["cluster"] == serde_json::json!(3))
    );
    let filtered_keys: Vec<String> = filtered_hits
        .iter()
        .map(|v| v["key"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(filtered_keys, exact_top10(&docs[19].vector, Some(3)));
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn scaled_flat_int8_768d_cosine_filtered_hybrid_routes_through_packed_without_corrupt() {
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()).with_conditional_blobs(),
        scan: Scan::default(),
    });
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), "scaled_int8_768d_filtered_hybrid", None).unwrap(),
    );
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mut flat = FlatCutTrainingOptions::default();
    flat.trainer.target_posting_bytes = 512 * 1024;
    let seed_engine = Arc::new(s3search::object_runtime::configure_int8_compact_candidates(
        Engine::new(metadata.clone(), store.clone())
            .with_vector_only_checkpoints(true)
            .with_scaled_flat_centroids(flat)
            .unwrap()
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
        Some(64),
        false,
    ));

    let tenant = "tenant";
    let bucket = "scaled-int8-768d-hyb-bucket";
    let index_name = "scaled-int8-768d-hyb";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let record = catalog
        .create_index(tenant, bucket, index_name, &schema)
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "writer")
        .await
        .unwrap();

    let count = s3v_index::MIN_RECORDS * 2;
    let mut docs = Vec::with_capacity(count);
    for i in 0..count {
        let mut vec = vec![0.02_f32; schema.dimension];
        let cluster = i % 8;
        for d in 0..64 {
            vec[(cluster * 64 + d) % schema.dimension] = 1.0 + (i % 5) as f32 * 0.1;
        }
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut vec {
            *v /= norm;
        }
        let text = if cluster == 3 {
            "aurora storage checkpoint compaction needle"
        } else {
            "aurora storage background segment"
        };
        docs.push(Document {
            key: format!("hyb-{i:04}"),
            vector: vec,
            metadata: BTreeMap::from([
                ("cluster".into(), serde_json::json!(cluster)),
                (
                    "group".into(),
                    serde_json::json!(if i % 2 == 0 { "even" } else { "odd" }),
                ),
            ]),
            text: Some(text.into()),
        });
    }
    let mut expected_generation = 0u64;
    let mut seeded = 0usize;
    let total = docs.len();
    for (chunk_idx, chunk) in docs.chunks(32).enumerate() {
        let mutations = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("hyb-seed-{chunk_idx:03}"),
                mutations,
            )
            .await
            .unwrap();
        seeded += chunk.len();
        if seeded.is_multiple_of(256) || seeded == total {
            expected_generation = seed_engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            seed_engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }
    drop(seed_engine);

    let snapshot = metadata.snapshot(&record.id).await.unwrap();
    let manifest = snapshot.manifest.expect("published scaled flat manifest");
    let encoded: serde_json::Value =
        serde_json::from_slice(&store.get(&manifest.object).await.unwrap()).unwrap();
    assert_eq!(encoded["format_version"], 14);
    assert_eq!(encoded["scaled_flat"]["recipe"], 2);
    assert!(encoded["lexical_pack"].is_object());

    let reader = Arc::new(
        Engine::new(metadata, store)
            .with_vector_only_checkpoints(true)
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let filter = s3search::query::Filter::Eq {
        field: "cluster".into(),
        value: serde_json::json!(3),
    };
    let res = reader
        .hybrid_search(
            &principal,
            &record.id,
            &docs[19].vector,
            "compaction needle",
            10,
            Some(&filter),
        )
        .await
        .expect("filtered hybrid on scaled_flat Int8 must route cleanly without Corrupt");
    assert_eq!(res.hits.len(), 10);
    assert!(res.hits.iter().all(|hit| {
        docs.iter()
            .any(|d| d.key == hit.key && d.metadata["cluster"] == 3)
    }));
}

#[tokio::test]
async fn scaled_flat_int8_above_max_clusters_emits_scaled_rerank_and_queries_warm_from_cache() {
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()).with_conditional_blobs(),
        scan: Scan::default(),
    });
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), "scaled_int8_768d_scaled_rerank", None).unwrap(),
    );
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mut flat = FlatCutTrainingOptions::default();
    flat.trainer.target_posting_bytes = 40 * 1024;
    let seed_engine = Arc::new(s3search::object_runtime::configure_int8_compact_candidates(
        Engine::new(metadata.clone(), store.clone())
            .with_vector_only_checkpoints(true)
            .with_scaled_flat_centroids(flat)
            .unwrap()
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(256 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
        Some(64),
        true,
    ));

    let tenant = "tenant";
    let bucket = "scaled-int8-scaled-rerank-bucket";
    let index_name = "scaled-int8-scaled-rerank";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let record = catalog
        .create_index(tenant, bucket, index_name, &schema)
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "writer")
        .await
        .unwrap();

    let count = s3v_index::MIN_RECORDS * 2;
    let mut docs = Vec::with_capacity(count);
    for i in 0..count {
        let mut vec = vec![0.02_f32; schema.dimension];
        let cluster = i % 96;
        for d in 0..8 {
            vec[(cluster * 8 + d) % schema.dimension] = 1.0 + (i % 5) as f32 * 0.1;
        }
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut vec {
            *v /= norm;
        }
        docs.push(Document {
            key: format!("sr-{i:04}"),
            vector: vec,
            metadata: BTreeMap::from([
                ("cluster".into(), serde_json::json!(cluster)),
                (
                    "group".into(),
                    serde_json::json!(if i % 2 == 0 { "even" } else { "odd" }),
                ),
            ]),
            text: None,
        });
    }
    let mut expected_generation = 0u64;
    let mut seeded = 0usize;
    let total = docs.len();
    for (chunk_idx, chunk) in docs.chunks(32).enumerate() {
        let mutations = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_idx:03}"),
                mutations,
            )
            .await
            .unwrap();
        seeded += chunk.len();
        if seeded == s3v_index::MIN_RECORDS || seeded == total {
            expected_generation = seed_engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            seed_engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }
    drop(seed_engine);

    let snapshot = metadata.snapshot(&record.id).await.unwrap();
    let manifest = snapshot.manifest.expect("published scaled flat manifest");
    let encoded: serde_json::Value =
        serde_json::from_slice(&store.get(&manifest.object).await.unwrap()).unwrap();
    assert_eq!(encoded["format_version"], 14);
    assert_eq!(encoded["scaled_flat"]["recipe"], 2);
    let centroids = encoded["centroids"].as_array().unwrap();
    assert!(
        centroids.len() > s3v_format::layout::MAX_CLUSTERS,
        "expected > {} clusters, got {}",
        s3v_format::layout::MAX_CLUSTERS,
        centroids.len()
    );
    assert!(
        centroids.iter().all(|cluster| {
            let pages = cluster["rerank_pages"].as_array();
            cluster["encoding"] == "int8"
                && pages.is_some_and(|list| {
                    !list.is_empty()
                        && list.iter().all(|page| {
                            page["key"]
                                .as_str()
                                .is_some_and(|key| key.contains("/scaled-rerank/"))
                        })
                })
        }),
        "above-MAX_CLUSTERS local-rerank Int8 checkpoint must emit /scaled-rerank/ pages per cluster"
    );
    let canonical_bytes: u64 = encoded["records_pages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|page| page["bytes"].as_u64().unwrap())
        .sum();
    let listed: Vec<_> =
        futures::TryStreamExt::try_collect(object_store::ObjectStore::list(backend.as_ref(), None))
            .await
            .unwrap();
    assert!(
        listed
            .iter()
            .any(|meta| meta.location.as_ref().contains("/scaled-rerank/")),
        "scaled-rerank mode must upload /scaled-rerank/ objects"
    );
    assert!(
        listed
            .iter()
            .all(|meta| !meta.location.as_ref().contains("/centroid-rerank/")),
        "scaled-rerank mode must upload zero /centroid-rerank/ objects"
    );

    let reader = Arc::new(
        Engine::new(metadata, store.clone())
            .with_vector_only_checkpoints(true)
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(256 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Api::new(
        reader,
        catalog,
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "reader".into(),
        },
    )
    .unwrap();

    let exact_top10 = |query: &[f32]| -> Vec<String> {
        let mut exact: Vec<(f64, String)> = docs
            .iter()
            .map(|doc| {
                let dot: f64 = query
                    .iter()
                    .zip(&doc.vector)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                (1.0 - dot, doc.key.clone())
            })
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        exact.into_iter().take(10).map(|(_, k)| k).collect()
    };

    let mut cold_overlap_total = 0usize;
    let query_indices = [0usize, 11, 23, 37, 51, 67, 79, 95, 113, 131];
    for (pos, &doc_idx) in query_indices.iter().enumerate() {
        let req = serde_json::to_vec(&serde_json::json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "topK": 10,
            "queryVector": { "float32": docs[doc_idx].vector },
            "returnDistance": true
        }))
        .unwrap();
        if pos == 0 {
            store.scan.objects.store(0, Ordering::SeqCst);
            store.scan.bytes.store(0, Ordering::SeqCst);
        }
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200, "cold query failed: {}", resp.body);
        if pos == 0 {
            let cold_objects = store.scan.objects.load(Ordering::SeqCst);
            let cold_bytes = store.scan.bytes.load(Ordering::SeqCst);
            assert!(cold_objects > 0);
            assert!(
                cold_bytes < canonical_bytes,
                "cold scaled-rerank bytes ({cold_bytes}) must stay below canonical scan ({canonical_bytes})"
            );
        }
        let hits: std::collections::BTreeSet<String> = resp.body["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let truth: std::collections::BTreeSet<String> =
            exact_top10(&docs[doc_idx].vector).into_iter().collect();
        cold_overlap_total += hits.intersection(&truth).count();
    }
    let cold_recall = cold_overlap_total as f64 / (query_indices.len() * 10) as f64;
    assert!(
        cold_recall >= 0.95,
        "expected cold recall@10 >= 0.95, got {cold_recall:.4}"
    );

    store.scan.objects.store(0, Ordering::SeqCst);
    store.scan.bytes.store(0, Ordering::SeqCst);
    let mut warm_overlap_total = 0usize;
    for &doc_idx in &query_indices {
        let req = serde_json::to_vec(&serde_json::json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "topK": 10,
            "queryVector": { "float32": docs[doc_idx].vector },
            "returnDistance": true
        }))
        .unwrap();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200, "warm query failed: {}", resp.body);
        let hits: std::collections::BTreeSet<String> = resp.body["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let truth: std::collections::BTreeSet<String> =
            exact_top10(&docs[doc_idx].vector).into_iter().collect();
        warm_overlap_total += hits.intersection(&truth).count();
    }
    assert_eq!(store.scan.objects.load(Ordering::SeqCst), 0);
    assert_eq!(store.scan.bytes.load(Ordering::SeqCst), 0);
    let warm_recall = warm_overlap_total as f64 / (query_indices.len() * 10) as f64;
    assert!(
        warm_recall >= 0.95,
        "expected warm recall@10 >= 0.95, got {warm_recall:.4}"
    );
}

#[tokio::test]
async fn hierarchical_ivf_int8_local_rerank_spill_queries_with_cold_l1_dir_bound_and_wal_filters() {
    let spill_dir = tempfile::TempDir::new().unwrap();
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()).with_conditional_blobs(),
        scan: Scan::default(),
    });
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "hier_ivf_int8_spill", None).unwrap());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let hier_options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 512,
        l0_clusters: 16,
        l1_per_l0: 16,
        samples_per_centroid: 64,
        max_distance_coordinates: 100_000_000_000,
        seed: 2026,
        ..Default::default()
    };
    let seed_engine = Arc::new(s3search::object_runtime::configure_int8_compact_candidates(
        Engine::new(metadata.clone(), store.clone())
            .with_hierarchical_ivf(hier_options)
            .unwrap()
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_checkpoint_spill_dir(spill_dir.path())
            .with_centroid_probes(8)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
        Some(64),
        true,
    ));

    let tenant = "tenant";
    let bucket = "hier-int8-bucket";
    let index_name = "hier-int8";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 64,
        metric: Metric::Cosine,
    };
    let record = catalog
        .create_index(tenant, bucket, index_name, &schema)
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "writer")
        .await
        .unwrap();

    // Build 512 vectors cleanly partitioned into 16 orthogonal clusters (32 vectors each) so
    // emeans forms 16 L0 partitions deterministically.
    let mut docs = Vec::with_capacity(512);
    for i in 0..512 {
        let cluster = i % 16;
        let sub = (i / 16) % 4;
        let mut vec = vec![0.005_f32; schema.dimension];
        vec[cluster * 4] = 4.0 + (sub as f32) * 0.2;
        vec[cluster * 4 + 1] = 0.5 + ((i % 7) as f32) * 0.05;
        vec[cluster * 4 + 2] = 0.25 + (sub as f32) * 0.1;
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut vec {
            *v /= norm;
        }
        docs.push(Document {
            key: format!("h8-{i:04}"),
            vector: vec,
            metadata: BTreeMap::from([
                (
                    "tier".into(),
                    serde_json::json!(if i % 3 == 0 { "pro" } else { "free" }),
                ),
                ("cluster".into(), serde_json::json!(cluster)),
            ]),
            text: None,
        });
    }
    for (chunk_idx, chunk) in docs.chunks(64).enumerate() {
        let mutations = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_idx:03}"),
                mutations,
            )
            .await
            .unwrap();
    }
    seed_engine
        .checkpoint(&principal, &record.id, &writer, 0)
        .await
        .unwrap();
    seed_engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();
    drop(seed_engine);

    // Encrypted NVMe spill dir must leave zero leftover files/directories after build.
    assert_eq!(
        std::fs::read_dir(spill_dir.path()).unwrap().count(),
        0,
        "spill directory must be completely cleaned up after hierarchical build"
    );

    let snapshot = metadata.snapshot(&record.id).await.unwrap();
    let manifest = snapshot.manifest.expect("published hierarchical manifest");
    let encoded: serde_json::Value =
        serde_json::from_slice(&store.get(&manifest.object).await.unwrap()).unwrap();
    assert_eq!(encoded["format_version"], 16);
    assert!(encoded["hierarchical_ivf"].is_object());
    let l1_partitions = encoded["hierarchical_ivf"]["l1_partitions"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(l1_partitions, 16, "expected 16 L0 partitions");

    let listed: Vec<_> =
        futures::TryStreamExt::try_collect(object_store::ObjectStore::list(backend.as_ref(), None))
            .await
            .unwrap();
    for needle in [
        "/l0-centers/",
        "/l1-dir/",
        "/l1-postings/",
        "/l1-rerank/",
        "/record-dir/",
    ] {
        assert!(
            listed.iter().any(|m| m.location.as_ref().contains(needle)),
            "missing hierarchical object {needle}"
        );
    }

    let reader = Arc::new(
        Engine::new(metadata.clone(), store.clone())
            .with_vector_only_checkpoints(true)
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_centroid_probes(8)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Api::new(
        reader.clone(),
        catalog.clone(),
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "reader".into(),
        },
    )
    .unwrap();

    let exact_top10 = |query: &[f32], allowed: Option<&dyn Fn(&Document) -> bool>| -> Vec<String> {
        let mut exact: Vec<(f64, String)> = docs
            .iter()
            .filter(|doc| allowed.is_none_or(|pred| pred(doc)))
            .map(|doc| {
                let dot: f64 = query
                    .iter()
                    .zip(&doc.vector)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                (1.0 - dot, doc.key.clone())
            })
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        exact.into_iter().take(10).map(|(_, k)| k).collect()
    };

    // Cold unfiltered query must read ONLY l0_probes = 2 L1 partition directories.
    let first_req = serde_json::to_vec(&serde_json::json!({
        "vectorBucketName": bucket,
        "indexName": index_name,
        "topK": 10,
        "queryVector": { "float32": docs[0].vector },
        "returnDistance": true
    }))
    .unwrap();
    store.scan.l1_dir_gets.store(0, Ordering::SeqCst);
    store.scan.objects.store(0, Ordering::SeqCst);
    let cold_resp = api.dispatch(&principal, "QueryVectors", &first_req).await;
    assert_eq!(cold_resp.status, 200, "{}", cold_resp.body);
    assert_eq!(
        store.scan.l1_dir_gets.load(Ordering::SeqCst),
        2,
        "cold query with l0_probes=2 across 16 L0 partitions must read only 2 /l1-dir/ objects"
    );

    let mut overlap_total = 0usize;
    let query_indices = [0usize, 17, 35, 52, 71, 89, 108, 127, 145, 163];
    for &idx in &query_indices {
        let req = serde_json::to_vec(&serde_json::json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "topK": 10,
            "queryVector": { "float32": docs[idx].vector },
            "returnDistance": true
        }))
        .unwrap();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200, "{}", resp.body);
        let hits: std::collections::BTreeSet<String> = resp.body["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let truth: std::collections::BTreeSet<String> =
            exact_top10(&docs[idx].vector, None).into_iter().collect();
        overlap_total += hits.intersection(&truth).count();
    }
    let recall = overlap_total as f64 / (query_indices.len() * 10) as f64;
    assert!(
        recall >= 0.95,
        "expected hierarchical Int8 recall@10 >= 0.95, got {recall:.4}"
    );

    // Filtered query requiring expansion beyond l0_probes=2 (cluster == 15 while querying
    // cluster 0 vector) exercises L0 partition expansion when filtered results underfill topK.
    let filter_req = serde_json::to_vec(&serde_json::json!({
        "vectorBucketName": bucket,
        "indexName": index_name,
        "topK": 5,
        "queryVector": { "float32": docs[0].vector },
        "filter": { "cluster": 15 },
        "returnMetadata": true,
        "returnDistance": true
    }))
    .unwrap();
    let filter_resp = api.dispatch(&principal, "QueryVectors", &filter_req).await;
    assert_eq!(filter_resp.status, 200, "{}", filter_resp.body);
    let filter_hits = filter_resp.body["vectors"].as_array().unwrap();
    assert_eq!(filter_hits.len(), 5);
    assert!(
        filter_hits
            .iter()
            .all(|v| v["metadata"]["cluster"] == serde_json::json!(15))
    );

    // WAL overlay upsert + tombstone over hierarchical base.
    reader
        .apply(
            &principal,
            &record.id,
            &writer,
            "wal-hier-overlay",
            vec![
                Mutation::Delete {
                    key: docs[0].key.clone(),
                },
                Mutation::Upsert {
                    document: Document {
                        key: "00-wal-hier-top".into(),
                        vector: docs[0].vector.clone(),
                        metadata: BTreeMap::from([("tier".into(), serde_json::json!("pro"))]),
                        text: None,
                    },
                },
            ],
        )
        .await
        .unwrap();
    let wal_resp = api.dispatch(&principal, "QueryVectors", &first_req).await;
    assert_eq!(wal_resp.status, 200, "{}", wal_resp.body);
    let wal_keys: Vec<&str> = wal_resp.body["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap())
        .collect();
    assert_eq!(wal_keys[0], "00-wal-hier-top");
    assert!(!wal_keys.contains(&docs[0].key.as_str()));
}

#[tokio::test]
async fn hierarchical_ivf_full_precision_spill_queries_recall_filters_and_wal_overlay() {
    let spill_dir = tempfile::TempDir::new().unwrap();
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()).with_conditional_blobs(),
        scan: Scan::default(),
    });
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "hier_ivf_f32_spill", None).unwrap());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let hier_options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: 12,
        l1_per_l0: 4,
        samples_per_centroid: 64,
        max_distance_coordinates: 100_000_000_000,
        seed: 7,
        ..Default::default()
    };
    let seed_engine = Arc::new(
        Engine::new(metadata.clone(), store.clone())
            .with_hierarchical_ivf(hier_options)
            .unwrap()
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_checkpoint_spill_dir(spill_dir.path())
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
    );

    let tenant = "tenant";
    let bucket = "hier-f32-bucket";
    let index_name = "hier-f32";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 64,
        metric: Metric::Euclidean,
    };
    let record = catalog
        .create_index(tenant, bucket, index_name, &schema)
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "writer")
        .await
        .unwrap();

    let mut docs = Vec::with_capacity(384);
    for i in 0..384 {
        let cluster = i % 12;
        let sub = (i / 12) % 4;
        let mut vec = vec![0.0_f32; schema.dimension];
        vec[cluster * 5] = 10.0 + (sub as f32) * 0.5;
        vec[cluster * 5 + 1] = (i % 8) as f32 * 0.25;
        docs.push(Document {
            key: format!("hf32-{i:04}"),
            vector: vec,
            metadata: BTreeMap::from([
                ("bucket".into(), serde_json::json!(cluster)),
                ("keep".into(), serde_json::json!((i / 12) % 2 == 0)),
            ]),
            text: None,
        });
    }
    for (chunk_idx, chunk) in docs.chunks(64).enumerate() {
        let mutations = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_idx:03}"),
                mutations,
            )
            .await
            .unwrap();
    }
    seed_engine
        .checkpoint(&principal, &record.id, &writer, 0)
        .await
        .unwrap();
    seed_engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();
    drop(seed_engine);

    assert_eq!(std::fs::read_dir(spill_dir.path()).unwrap().count(), 0);
    let listed: Vec<_> =
        futures::TryStreamExt::try_collect(object_store::ObjectStore::list(backend.as_ref(), None))
            .await
            .unwrap();
    assert!(
        listed
            .iter()
            .any(|m| m.location.as_ref().contains("/l1-postings/"))
    );
    assert!(
        !listed
            .iter()
            .any(|m| m.location.as_ref().contains("/l1-rerank/"))
    );

    let reader = Arc::new(
        Engine::new(metadata, store.clone())
            .with_vector_only_checkpoints(true)
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Api::new(
        reader.clone(),
        catalog.clone(),
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "reader".into(),
        },
    )
    .unwrap();

    let exact_top10 = |query: &[f32]| -> Vec<String> {
        let mut exact: Vec<(f64, String)> = docs
            .iter()
            .map(|doc| {
                let d: f64 = query
                    .iter()
                    .zip(&doc.vector)
                    .map(|(a, b)| {
                        let diff = f64::from(*a) - f64::from(*b);
                        diff * diff
                    })
                    .sum();
                (d, doc.key.clone())
            })
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        exact.into_iter().take(10).map(|(_, k)| k).collect()
    };

    let first_req = serde_json::to_vec(&serde_json::json!({
        "vectorBucketName": bucket,
        "indexName": index_name,
        "topK": 10,
        "queryVector": { "float32": docs[0].vector },
        "returnDistance": true
    }))
    .unwrap();
    store.scan.l1_dir_gets.store(0, Ordering::SeqCst);
    let cold_resp = api.dispatch(&principal, "QueryVectors", &first_req).await;
    assert_eq!(cold_resp.status, 200, "{}", cold_resp.body);
    assert_eq!(store.scan.l1_dir_gets.load(Ordering::SeqCst), 2);

    let mut overlap_total = 0usize;
    let query_indices = [0usize, 13, 27, 41, 55, 69, 83, 97, 111, 125];
    for &idx in &query_indices {
        let req = serde_json::to_vec(&serde_json::json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "topK": 10,
            "queryVector": { "float32": docs[idx].vector },
            "returnDistance": true
        }))
        .unwrap();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200, "{}", resp.body);
        let hits: std::collections::BTreeSet<String> = resp.body["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let truth: std::collections::BTreeSet<String> =
            exact_top10(&docs[idx].vector).into_iter().collect();
        overlap_total += hits.intersection(&truth).count();
    }
    let recall = overlap_total as f64 / (query_indices.len() * 10) as f64;
    assert!(
        recall >= 0.95,
        "expected hierarchical full-precision recall@10 >= 0.95, got {recall:.4}"
    );

    // Filtered underfill triggers L0 expansion; returned records match filter + WAL overlay.
    let filter_req = serde_json::to_vec(&serde_json::json!({
        "vectorBucketName": bucket,
        "indexName": index_name,
        "topK": 5,
        "queryVector": { "float32": docs[0].vector },
        "filter": { "$and": [{ "bucket": 11 }, { "keep": true }] },
        "returnMetadata": true
    }))
    .unwrap();
    let filter_resp = api.dispatch(&principal, "QueryVectors", &filter_req).await;
    assert_eq!(filter_resp.status, 200, "{}", filter_resp.body);
    let filter_hits = filter_resp.body["vectors"].as_array().unwrap();
    assert_eq!(filter_hits.len(), 5);
    assert!(filter_hits.iter().all(|v| {
        v["metadata"]["bucket"] == serde_json::json!(11)
            && v["metadata"]["keep"] == serde_json::json!(true)
    }));

    reader
        .apply(
            &principal,
            &record.id,
            &writer,
            "wal-f32-overlay",
            vec![
                Mutation::Delete {
                    key: docs[0].key.clone(),
                },
                Mutation::Upsert {
                    document: Document {
                        key: "00-wal-f32-top".into(),
                        vector: docs[0].vector.clone(),
                        metadata: BTreeMap::from([("keep".into(), serde_json::json!(true))]),
                        text: None,
                    },
                },
            ],
        )
        .await
        .unwrap();
    let wal_resp = api.dispatch(&principal, "QueryVectors", &first_req).await;
    assert_eq!(wal_resp.status, 200, "{}", wal_resp.body);
    let wal_keys: Vec<&str> = wal_resp.body["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap())
        .collect();
    assert_eq!(wal_keys[0], "00-wal-f32-top");
    assert!(!wal_keys.contains(&docs[0].key.as_str()));
}

#[tokio::test]
async fn hierarchical_ivf_rabitq_local_rerank_high_recall_and_compact_size() {
    let spill_dir = tempfile::TempDir::new().unwrap();
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()).with_conditional_blobs(),
        scan: Scan::default(),
    });
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "hier_ivf_rabitq_768d", None).unwrap());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let hier_options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: 16,
        l1_per_l0: 4,
        samples_per_centroid: 64,
        max_distance_coordinates: 100_000_000_000,
        seed: 2027,
        ..Default::default()
    };
    let seed_engine = Arc::new(
        Engine::new(metadata.clone(), store.clone())
            .with_hierarchical_ivf(hier_options)
            .unwrap()
            .with_hierarchical_l0_probes(4)
            .unwrap()
            .with_checkpoint_spill_dir(spill_dir.path())
            .with_rabitq_compact_candidates(Some(64), true)
            .with_centroid_probes(12)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
    );

    let tenant = "tenant";
    let bucket = "hier-rabitq-bucket";
    let index_name = "hier-rabitq";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 768,
        metric: Metric::Cosine,
    };
    let record = catalog
        .create_index(tenant, bucket, index_name, &schema)
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "writer")
        .await
        .unwrap();

    let count = 512usize;
    let mut prng = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_signed = || -> f32 {
        prng ^= prng << 13;
        prng ^= prng >> 7;
        prng ^= prng << 17;
        ((prng & 0xFFFF) as f32 / 32_768.0) - 1.0
    };
    let l0_basis: Vec<Vec<f32>> = (0..16)
        .map(|_| {
            let mut v: Vec<f32> = (0..schema.dimension).map(|_| next_signed()).collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            v
        })
        .collect();
    let mut docs = Vec::with_capacity(count);
    for i in 0..count {
        let cluster = i % 16;
        let sub = (i / 16) % 4;
        let mut vec = vec![0.0_f32; schema.dimension];
        for (d, val) in vec.iter_mut().enumerate() {
            *val = l0_basis[cluster][d]
                + 0.25 * l0_basis[(cluster + sub + 1) % 16][d]
                + 0.08 * next_signed();
        }
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut vec {
            *v /= norm;
        }
        docs.push(Document {
            key: format!("rq-{i:04}"),
            vector: vec,
            metadata: BTreeMap::from([
                ("cluster".into(), serde_json::json!(cluster)),
                (
                    "group".into(),
                    serde_json::json!(if i % 2 == 0 { "even" } else { "odd" }),
                ),
            ]),
            text: None,
        });
    }
    for (chunk_idx, chunk) in docs.chunks(32).enumerate() {
        let mutations = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_idx:03}"),
                mutations,
            )
            .await
            .unwrap();
    }
    seed_engine
        .checkpoint(&principal, &record.id, &writer, 0)
        .await
        .unwrap();
    seed_engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();
    drop(seed_engine);

    assert_eq!(std::fs::read_dir(spill_dir.path()).unwrap().count(), 0);
    let snapshot = metadata.snapshot(&record.id).await.unwrap();
    let manifest = snapshot.manifest.expect("published RaBitQ manifest");
    let encoded: serde_json::Value =
        serde_json::from_slice(&store.get(&manifest.object).await.unwrap()).unwrap();
    assert_eq!(encoded["format_version"], 16);
    assert_eq!(encoded["hierarchical_ivf"]["recipe"], 3);
    assert_eq!(encoded["hierarchical_ivf"]["compact_encoding"], "rabitq");

    // RaBitQ compact postings (~136 B/row for 768d) must be much smaller than Int8 (~776 B/row).
    let listed: Vec<_> =
        futures::TryStreamExt::try_collect(object_store::ObjectStore::list(backend.as_ref(), None))
            .await
            .unwrap();
    let postings_bytes: u64 = listed
        .iter()
        .filter(|m| m.location.as_ref().contains("/l1-postings/"))
        .map(|m| m.size)
        .sum();
    let rerank_bytes: u64 = listed
        .iter()
        .filter(|m| m.location.as_ref().contains("/l1-rerank/"))
        .map(|m| m.size)
        .sum();
    assert!(postings_bytes > 0);
    assert!(rerank_bytes > 0);
    assert!(
        postings_bytes < (count as u64) * 200,
        "RaBitQ postings ({postings_bytes} B) should stay compact (< 200 B/vec vs ~776 B/vec Int8)"
    );

    let reader = Arc::new(
        Engine::new(metadata, store.clone())
            .with_vector_only_checkpoints(true)
            .with_hierarchical_l0_probes(4)
            .unwrap()
            .with_rabitq_compact_candidates(Some(64), true)
            .with_centroid_probes(12)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Api::new(
        reader,
        catalog,
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "reader".into(),
        },
    )
    .unwrap();

    let exact_top10 = |query: &[f32]| -> Vec<String> {
        let mut exact: Vec<(f64, String)> = docs
            .iter()
            .map(|doc| {
                let dot: f64 = query
                    .iter()
                    .zip(&doc.vector)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                (1.0 - dot, doc.key.clone())
            })
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        exact.into_iter().take(10).map(|(_, k)| k).collect()
    };

    let mut overlap_total = 0usize;
    let query_indices = [0usize, 19, 41, 67, 93, 117, 143, 171, 203, 241];
    for &idx in &query_indices {
        let req = serde_json::to_vec(&serde_json::json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "topK": 10,
            "queryVector": { "float32": docs[idx].vector },
            "returnDistance": true
        }))
        .unwrap();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200, "{}", resp.body);
        let hits: std::collections::BTreeSet<String> = resp.body["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let truth: std::collections::BTreeSet<String> =
            exact_top10(&docs[idx].vector).into_iter().collect();
        overlap_total += hits.intersection(&truth).count();
    }
    let recall = overlap_total as f64 / (query_indices.len() * 10) as f64;
    assert!(
        recall >= 0.95,
        "expected RaBitQ hierarchical recall@10 >= 0.95, got {recall:.4}"
    );

    // Filtered topK=100 under default 64 MiB compact_workspace must stay bounded and return 0 Capacity errors.
    let filtered_req = serde_json::to_vec(&serde_json::json!({
        "vectorBucketName": bucket,
        "indexName": index_name,
        "topK": 100,
        "queryVector": { "float32": docs[0].vector },
        "filter": { "group": "even" },
        "returnMetadata": true
    }))
    .unwrap();
    let filtered_resp = api
        .dispatch(&principal, "QueryVectors", &filtered_req)
        .await;
    assert_eq!(filtered_resp.status, 200, "{}", filtered_resp.body);
    let filtered_hits = filtered_resp.body["vectors"].as_array().unwrap();
    assert_eq!(filtered_hits.len(), 100);
    for hit in filtered_hits {
        assert_eq!(hit["metadata"]["group"], serde_json::json!("even"));
    }
}

#[tokio::test]
async fn hierarchical_ivf_l1_delta_append_preserves_l0_centers_layers_deletes_and_compacts_to_l2() {
    let spill_dir = tempfile::TempDir::new().unwrap();
    let backend = Arc::new(InMemory::new());
    let store = Arc::new(Store {
        inner: ObjectStoreBlob::new(backend.clone()).with_conditional_blobs(),
        scan: Scan::default(),
    });
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "hier_ivf_l1_deltas", None).unwrap());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let hier_options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: 12,
        l1_per_l0: 4,
        samples_per_centroid: 64,
        max_distance_coordinates: 100_000_000_000,
        seed: 19,
        ..Default::default()
    };
    let seed_engine = Arc::new(
        Engine::new(metadata.clone(), store.clone())
            .with_hierarchical_ivf(hier_options)
            .unwrap()
            .with_max_l1_delta_segments(2)
            .unwrap()
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_checkpoint_spill_dir(spill_dir.path())
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
    );

    let tenant = "tenant";
    let bucket = "hier-delta-bucket";
    let index_name = "hier-delta";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 64,
        metric: Metric::Euclidean,
    };
    let record = catalog
        .create_index(tenant, bucket, index_name, &schema)
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "writer")
        .await
        .unwrap();

    let mut docs = Vec::with_capacity(384);
    for i in 0..384 {
        let cluster = i % 12;
        let sub = (i / 12) % 4;
        let mut vec = vec![0.0_f32; schema.dimension];
        vec[cluster * 5] = 10.0 + (sub as f32) * 0.5;
        vec[cluster * 5 + 1] = ((i / 12) + 1) as f32 * 0.1;
        docs.push(Document {
            key: format!("hd-{i:04}"),
            vector: vec,
            metadata: BTreeMap::from([
                ("bucket".into(), serde_json::json!(cluster)),
                ("stage".into(), serde_json::json!("l2")),
            ]),
            text: None,
        });
    }
    for (chunk_idx, chunk) in docs.chunks(64).enumerate() {
        let mutations = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_idx:03}"),
                mutations,
            )
            .await
            .unwrap();
    }
    let cp0_gen = seed_engine
        .checkpoint(&principal, &record.id, &writer, 0)
        .await
        .unwrap()
        .generation;
    seed_engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();

    let cp0_snap = metadata.snapshot(&record.id).await.unwrap();
    let cp0_manifest = cp0_snap.manifest.unwrap();
    let cp0_json: serde_json::Value =
        serde_json::from_slice(&store.get(&cp0_manifest.object).await.unwrap()).unwrap();
    assert!(cp0_json["delta_segments"].is_null());
    let cp0_l0_centers = cp0_json["hierarchical_ivf"]["l0_centers"].clone();
    let cp0_l1_parts = cp0_json["hierarchical_ivf"]["l1_partitions"].clone();

    // Delta checkpoint cp1: update hd-0000, delete hd-0012 (same cluster 0), insert 00-delta1-top.
    let updated_vec_0 = docs[12].vector.clone();
    seed_engine
        .apply(
            &principal,
            &record.id,
            &writer,
            "delta-1",
            vec![
                Mutation::Upsert {
                    document: Document {
                        key: "hd-0000".into(),
                        vector: updated_vec_0.clone(),
                        metadata: BTreeMap::from([("stage".into(), serde_json::json!("l1-d1"))]),
                        text: None,
                    },
                },
                Mutation::Delete {
                    key: "hd-0012".into(),
                },
                Mutation::Upsert {
                    document: Document {
                        key: "00-delta1-top".into(),
                        vector: docs[0].vector.clone(),
                        metadata: BTreeMap::from([("stage".into(), serde_json::json!("l1-d1"))]),
                        text: None,
                    },
                },
            ],
        )
        .await
        .unwrap();
    let cp1_gen = seed_engine
        .checkpoint(&principal, &record.id, &writer, cp0_gen)
        .await
        .unwrap()
        .generation;
    seed_engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();

    let cp1_snap = metadata.snapshot(&record.id).await.unwrap();
    let cp1_manifest = cp1_snap.manifest.unwrap();
    let cp1_json: serde_json::Value =
        serde_json::from_slice(&store.get(&cp1_manifest.object).await.unwrap()).unwrap();
    assert_eq!(cp1_json["delta_segments"].as_array().unwrap().len(), 1);
    assert_eq!(
        cp1_json["hierarchical_ivf"]["l0_centers"], cp0_l0_centers,
        "L1 delta append must reuse L2 l0_centers without rebuilding L2"
    );
    assert_eq!(
        cp1_json["hierarchical_ivf"]["l1_partitions"], cp0_l1_parts,
        "L1 delta append must reuse L2 l1_partitions without rebuilding L2"
    );

    let reader = Arc::new(
        Engine::new(metadata.clone(), store.clone())
            .with_vector_only_checkpoints(true)
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Api::new(
        reader.clone(),
        catalog.clone(),
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "reader".into(),
        },
    )
    .unwrap();

    // Point-read GetVectors across L2 + L1 delta + tombstone warms SnapshotCache::delta_overlays once.
    store.scan.l1_delta_gets.store(0, Ordering::SeqCst);
    let get_resp = api
        .dispatch(
            &principal,
            "GetVectors",
            &serde_json::to_vec(&serde_json::json!({
                "vectorBucketName": bucket,
                "indexName": index_name,
                "keys": ["hd-0000", "hd-0012", "00-delta1-top", "hd-0024"],
                "returnMetadata": true
            }))
            .unwrap(),
        )
        .await;
    assert_eq!(get_resp.status, 200, "{}", get_resp.body);
    assert!(
        store.scan.l1_delta_gets.load(Ordering::SeqCst) >= 1,
        "cold GetVectors on delta checkpoint must read /l1-deltas/ once"
    );
    let got_keys: BTreeMap<String, serde_json::Value> = get_resp.body["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| (v["key"].as_str().unwrap().to_owned(), v["metadata"].clone()))
        .collect();
    assert_eq!(got_keys["hd-0000"]["stage"], serde_json::json!("l1-d1"));
    assert_eq!(
        got_keys["00-delta1-top"]["stage"],
        serde_json::json!("l1-d1")
    );
    assert_eq!(got_keys["hd-0024"]["stage"], serde_json::json!("l2"));
    assert!(!got_keys.contains_key("hd-0012"));

    // QueryVectors over cp1 observes L1 delta upsert + tombstone and reuses cached delta overlay (0 delta reads).
    let q_req = serde_json::to_vec(&serde_json::json!({
        "vectorBucketName": bucket,
        "indexName": index_name,
        "topK": 5,
        "queryVector": { "float32": docs[0].vector },
        "returnMetadata": true
    }))
    .unwrap();
    store.scan.l1_delta_gets.store(0, Ordering::SeqCst);
    let q_cp1 = api.dispatch(&principal, "QueryVectors", &q_req).await;
    assert_eq!(q_cp1.status, 200, "{}", q_cp1.body);
    assert_eq!(
        store.scan.l1_delta_gets.load(Ordering::SeqCst),
        0,
        "warm QueryVectors must reuse cached SnapshotCache::delta_overlays"
    );

    // Fresh reader without prior GetVectors loads /l1-deltas/ on first QueryVectors, then 0 on warm repeat.
    let q_reader = Arc::new(
        Engine::new(metadata.clone(), store.clone())
            .with_vector_only_checkpoints(true)
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let q_api = Api::new(
        q_reader,
        catalog.clone(),
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "q-reader".into(),
        },
    )
    .unwrap();
    store.scan.l1_delta_gets.store(0, Ordering::SeqCst);
    let q_cold = q_api.dispatch(&principal, "QueryVectors", &q_req).await;
    assert_eq!(q_cold.status, 200, "{}", q_cold.body);
    assert!(store.scan.l1_delta_gets.load(Ordering::SeqCst) >= 1);
    store.scan.l1_delta_gets.store(0, Ordering::SeqCst);
    let q_warm = q_api.dispatch(&principal, "QueryVectors", &q_req).await;
    assert_eq!(q_warm.status, 200, "{}", q_warm.body);
    assert_eq!(
        store.scan.l1_delta_gets.load(Ordering::SeqCst),
        0,
        "second warm QueryVectors must perform 0 /l1-deltas/ gets"
    );
    let q_cp1_keys: Vec<&str> = q_cp1.body["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap())
        .collect();
    assert_eq!(q_cp1_keys[0], "00-delta1-top");
    assert!(!q_cp1_keys.contains(&"hd-0012"));

    // Apply L0 WAL mutations overwriting 00-delta1-top (metadata change) & deleting hd-0024 ->
    // verify L2 < L1 < L0 precedence BEFORE cp2.
    seed_engine
        .apply(
            &principal,
            &record.id,
            &writer,
            "wal-on-delta1",
            vec![
                Mutation::Upsert {
                    document: Document {
                        key: "00-delta1-top".into(),
                        vector: docs[0].vector.clone(),
                        metadata: BTreeMap::from([("stage".into(), serde_json::json!("l0-wal"))]),
                        text: None,
                    },
                },
                Mutation::Delete {
                    key: "hd-0024".into(),
                },
                Mutation::Upsert {
                    document: Document {
                        key: "00-wal-over-l1".into(),
                        vector: docs[0].vector.clone(),
                        metadata: BTreeMap::from([("stage".into(), serde_json::json!("l0-wal"))]),
                        text: None,
                    },
                },
            ],
        )
        .await
        .unwrap();

    let q_wal = api.dispatch(&principal, "QueryVectors", &q_req).await;
    assert_eq!(q_wal.status, 200, "{}", q_wal.body);
    let q_wal_items = q_wal.body["vectors"].as_array().unwrap();
    let d1_top_entry = q_wal_items
        .iter()
        .find(|v| v["key"] == serde_json::json!("00-delta1-top"))
        .unwrap();
    assert_eq!(
        d1_top_entry["metadata"]["stage"],
        serde_json::json!("l0-wal")
    );
    assert!(
        q_wal_items
            .iter()
            .any(|v| v["key"] == serde_json::json!("00-wal-over-l1"))
    );
    assert!(
        !q_wal_items
            .iter()
            .any(|v| v["key"] == serde_json::json!("hd-0024"))
    );

    // Checkpoint cp2 appends L1 delta segment #2 (still == max_l1_delta_segments = 2, no L2 rebuild).
    let cp2_gen = seed_engine
        .checkpoint(&principal, &record.id, &writer, cp1_gen)
        .await
        .unwrap()
        .generation;
    seed_engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();
    let cp2_snap = metadata.snapshot(&record.id).await.unwrap();
    let cp2_json: serde_json::Value =
        serde_json::from_slice(&store.get(&cp2_snap.manifest.unwrap().object).await.unwrap())
            .unwrap();
    assert_eq!(cp2_json["delta_segments"].as_array().unwrap().len(), 2);
    assert_eq!(cp2_json["hierarchical_ivf"]["l0_centers"], cp0_l0_centers);

    // Trigger cp3 when existing_deltas.len() == max_l1_delta_segments (2) -> folds cleanly into fresh L2.
    seed_engine
        .apply(
            &principal,
            &record.id,
            &writer,
            "delta-fold-trigger",
            vec![Mutation::Upsert {
                document: Document {
                    key: "hd-fold-extra".into(),
                    vector: docs[1].vector.clone(),
                    metadata: BTreeMap::from([("stage".into(), serde_json::json!("folded"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    seed_engine
        .checkpoint(&principal, &record.id, &writer, cp2_gen)
        .await
        .unwrap();
    seed_engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();
    drop(seed_engine);

    let cp3_snap = metadata.snapshot(&record.id).await.unwrap();
    let cp3_json: serde_json::Value =
        serde_json::from_slice(&store.get(&cp3_snap.manifest.unwrap().object).await.unwrap())
            .unwrap();
    assert!(
        cp3_json["delta_segments"].is_null(),
        "L2 compaction at max_l1_delta_segments must clear delta_segments"
    );
    assert_ne!(
        cp3_json["hierarchical_ivf"]["l0_centers"], cp0_l0_centers,
        "L2 compaction must publish a fresh L2 hierarchical index"
    );

    // Cold reader over compacted L2 preserves all prior L1 delta upserts & tombstones.
    let cold_reader = Arc::new(
        Engine::new(metadata, store)
            .with_vector_only_checkpoints(true)
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_centroid_probes(4)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let cold_api = Api::new(
        cold_reader,
        catalog,
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: "cold-reader".into(),
        },
    )
    .unwrap();

    // GetVectors on compacted L2 sees folded upserts & omits tombstones.
    let cold_get = cold_api
        .dispatch(
            &principal,
            "GetVectors",
            &serde_json::to_vec(&serde_json::json!({
                "vectorBucketName": bucket,
                "indexName": index_name,
                "keys": [
                    "hd-0000",
                    "hd-0012",
                    "hd-0024",
                    "00-delta1-top",
                    "00-wal-over-l1",
                    "hd-fold-extra"
                ],
                "returnMetadata": true
            }))
            .unwrap(),
        )
        .await;
    assert_eq!(cold_get.status, 200, "{}", cold_get.body);
    let cold_got: BTreeMap<String, serde_json::Value> = cold_get.body["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| (v["key"].as_str().unwrap().to_owned(), v["metadata"].clone()))
        .collect();
    assert_eq!(cold_got["hd-0000"]["stage"], serde_json::json!("l1-d1"));
    assert_eq!(
        cold_got["00-delta1-top"]["stage"],
        serde_json::json!("l0-wal")
    );
    assert_eq!(
        cold_got["00-wal-over-l1"]["stage"],
        serde_json::json!("l0-wal")
    );
    assert_eq!(
        cold_got["hd-fold-extra"]["stage"],
        serde_json::json!("folded")
    );
    assert!(!cold_got.contains_key("hd-0012"));
    assert!(!cold_got.contains_key("hd-0024"));

    // Paginated ListVectors sees exact live key set (384 - 2 tombstones + 3 inserts = 385).
    let mut listed_keys = std::collections::BTreeSet::new();
    let mut next_token: Option<String> = None;
    loop {
        let mut body = serde_json::json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "maxResults": 256
        });
        if let Some(token) = next_token.as_ref() {
            body["nextToken"] = serde_json::json!(token);
        }
        let resp = cold_api
            .dispatch(
                &principal,
                "ListVectors",
                &serde_json::to_vec(&body).unwrap(),
            )
            .await;
        assert_eq!(resp.status, 200, "{}", resp.body);
        for item in resp.body["vectors"].as_array().unwrap() {
            listed_keys.insert(item["key"].as_str().unwrap().to_owned());
        }
        match resp.body["nextToken"].as_str() {
            Some(token) => next_token = Some(token.to_owned()),
            None => break,
        }
    }
    assert_eq!(listed_keys.len(), 385);
    assert!(!listed_keys.contains("hd-0012"));
    assert!(!listed_keys.contains("hd-0024"));
    assert!(listed_keys.contains("00-delta1-top"));
    assert!(listed_keys.contains("00-wal-over-l1"));
    assert!(listed_keys.contains("hd-fold-extra"));

    // Build ground truth over post-compaction live vectors & verify QueryVectors recall@10.
    let mut live_vectors: BTreeMap<String, Vec<f32>> = docs
        .iter()
        .map(|d| (d.key.clone(), d.vector.clone()))
        .collect();
    live_vectors.insert("hd-0000".into(), updated_vec_0);
    live_vectors.remove("hd-0012");
    live_vectors.remove("hd-0024");
    live_vectors.insert("00-delta1-top".into(), docs[0].vector.clone());
    live_vectors.insert("00-wal-over-l1".into(), docs[0].vector.clone());
    live_vectors.insert("hd-fold-extra".into(), docs[1].vector.clone());

    let mut hits = 0usize;
    let query_count = 8usize;
    for q_idx in 0..query_count {
        let query = &docs[q_idx * 41].vector;
        let mut exact: Vec<(f64, &str)> = live_vectors
            .iter()
            .map(|(k, v)| {
                let dist_sq: f64 = query
                    .iter()
                    .zip(v)
                    .map(|(a, b)| {
                        let d = f64::from(*a) - f64::from(*b);
                        d * d
                    })
                    .sum();
                (dist_sq, k.as_str())
            })
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        let top10_exact: std::collections::BTreeSet<&str> =
            exact.into_iter().take(10).map(|(_, k)| k).collect();

        let q_resp = cold_api
            .dispatch(
                &principal,
                "QueryVectors",
                &serde_json::to_vec(&serde_json::json!({
                    "vectorBucketName": bucket,
                    "indexName": index_name,
                    "topK": 10,
                    "queryVector": { "float32": query }
                }))
                .unwrap(),
            )
            .await;
        assert_eq!(q_resp.status, 200, "{}", q_resp.body);
        for item in q_resp.body["vectors"].as_array().unwrap() {
            if top10_exact.contains(item["key"].as_str().unwrap()) {
                hits += 1;
            }
        }
    }
    let recall_at_10 = hits as f64 / (query_count * 10) as f64;
    assert!(
        recall_at_10 >= 0.90,
        "compacted L2 hierarchical_ivf recall@10 dropped to {recall_at_10:.3}"
    );

    // Filtered QueryVectors finds folded delta entry accurately.
    let filtered = cold_api
        .dispatch(
            &principal,
            "QueryVectors",
            &serde_json::to_vec(&serde_json::json!({
                "vectorBucketName": bucket,
                "indexName": index_name,
                "topK": 5,
                "queryVector": { "float32": docs[1].vector },
                "filter": { "stage": "folded" }
            }))
            .unwrap(),
        )
        .await;
    assert_eq!(filtered.status, 200, "{}", filtered.body);
    let filtered_keys: Vec<&str> = filtered.body["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap())
        .collect();
    assert_eq!(filtered_keys, vec!["hd-fold-extra"]);
}
