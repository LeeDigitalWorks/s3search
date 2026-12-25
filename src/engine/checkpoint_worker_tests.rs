use super::*;

#[tokio::test]
async fn stale_queued_job_returns_the_winning_manifest() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let metadata = Arc::new(
        crate::metadata::object::ObjectMetadata::new(store.clone(), "worker_race", None).unwrap(),
    );
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(crate::storage::ObjectStoreBlob::new(store)),
    );
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "put",
            vec![Mutation::Delete {
                key: "absent".into(),
            }],
        )
        .await
        .unwrap();
    let observed = engine.enqueue_job(&principal, &id, "job").await.unwrap();
    assert_eq!(observed.phase, JobPhase::Queued);
    let published = engine
        .run_job(&principal, &id, "job", "worker-a")
        .await
        .unwrap();
    assert_eq!(published.indexed_through, 1);
    let replay = engine
        .run_observed_job(&principal, &id, "job", "worker-b", Some(&observed))
        .await
        .unwrap();
    assert_eq!(replay, published);
    assert_eq!(
        metadata.snapshot(&id).await.unwrap().manifest,
        Some(published)
    );
}

#[tokio::test]
async fn proactive_compaction_triggers_at_wal_batch_threshold() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let metadata = Arc::new(
        crate::metadata::object::ObjectMetadata::new(store.clone(), "proactive_wal", None).unwrap(),
    );
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(crate::storage::ObjectStoreBlob::new(store)),
    );
    let id = IndexId {
        tenant: "tenant".into(),
        index: "proactive".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "seed-0",
            vec![Mutation::Upsert {
                document: Document {
                    key: "doc-0".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let first = engine
        .open_worker_cycle(
            &principal,
            &id,
            "worker",
            Some(CheckpointCadence {
                min_batches: 1,
                flush: true,
            }),
        )
        .await
        .unwrap()
        .unwrap();
    assert!(first.manifest.is_some());

    let trigger = engine.resource_policy().compaction.wal_batch_trigger();
    for batch in 1..trigger {
        engine
            .apply(
                &principal,
                &id,
                &writer,
                &format!("put-{batch}"),
                vec![Mutation::Delete {
                    key: "absent".into(),
                }],
            )
            .await
            .unwrap();
    }
    let high_cadence = Some(CheckpointCadence {
        min_batches: trigger + 32,
        flush: false,
    });
    let below = engine
        .open_worker_cycle(&principal, &id, "worker", high_cadence)
        .await
        .unwrap()
        .unwrap();
    assert!(below.manifest.is_none());

    engine
        .apply(
            &principal,
            &id,
            &writer,
            "put-threshold",
            vec![Mutation::Delete {
                key: "absent".into(),
            }],
        )
        .await
        .unwrap();
    let at_threshold = engine
        .open_worker_cycle(&principal, &id, "worker", high_cadence)
        .await
        .unwrap()
        .unwrap();
    assert!(at_threshold.manifest.is_some());
}

#[tokio::test]
async fn nvme_l2_disk_cache_serves_encrypted_int8_and_scaled_flat_without_object_reads() {
    use crate::{
        crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
        storage::ObjectStoreBlob,
    };
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };
    use std::{
        fmt,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct CountingStore {
        inner: Arc<object_store::memory::InMemory>,
        checkpoint_gets: AtomicUsize,
    }

    impl fmt::Display for CountingStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("CountingStore")
        }
    }

    impl fmt::Debug for CountingStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("CountingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            if l.as_ref().contains("/checkpoints/") {
                self.checkpoint_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(l, o).await
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locs)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(p).await
        }
        async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    for scaled_flat in [false, true] {
        let backing = Arc::new(CountingStore {
            inner: Arc::new(object_store::memory::InMemory::new()),
            checkpoint_gets: AtomicUsize::new(0),
        });
        let disk_dir = tempfile::tempdir().unwrap();
        let codec = Arc::new(EnvelopeCodec::new(Arc::new(
            LocalKeyManager::new(
                "tenant".into(),
                "test-key".into(),
                SecretKey::new([7u8; 32]),
            )
            .unwrap(),
        )));
        let blobs = Arc::new(
            ObjectStoreBlob::new(backing.clone())
                .with_conditional_blobs()
                .with_encryption(codec.clone())
                .with_checkpoint_disk_cache(disk_dir.path())
                .unwrap(),
        );
        let metadata = Arc::new(
            crate::metadata::object::ObjectMetadata::new(
                backing.clone(),
                if scaled_flat { "l2_scaled" } else { "l2_int8" },
                Some(codec),
            )
            .unwrap(),
        );
        let mut build = Engine::new(metadata.clone(), blobs.clone())
            .with_vector_only_checkpoints(true)
            .with_centroid_blocks(true)
            .with_centroid_probes(4)
            .with_centroid_training_budget(32 * 1024 * 1024)
            .unwrap();
        if scaled_flat {
            let mut flat = FlatCutTrainingOptions::default();
            flat.trainer.target_posting_bytes = 32 * 1024;
            build = build.with_scaled_flat_centroids(flat).unwrap();
        }
        let build = crate::object_runtime::configure_int8_compact_candidates(build, Some(32), true);

        let id = IndexId {
            tenant: "tenant".into(),
            index: if scaled_flat { "scaled" } else { "int8" }.into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 32,
            metric: Metric::Cosine,
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        build.create_index(&principal, &id, &schema).await.unwrap();
        let writer = build
            .ensure_api_writer(&principal, &id, "writer")
            .await
            .unwrap();

        let mut query_vec = Vec::new();
        for chunk_idx in 0..8 {
            let mut batch = Vec::with_capacity(128);
            for offset in 0..128 {
                let i = chunk_idx * 128 + offset;
                let mut vec = vec![0.05_f32; 32];
                vec[i % 16] = 1.0;
                vec[(i * 5 + 1) % 32] += 0.3;
                if i == 0 {
                    query_vec = vec.clone();
                }
                batch.push(Mutation::Upsert {
                    document: Document {
                        key: format!("k-{i:04}"),
                        vector: vec,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                });
            }
            build
                .apply(&principal, &id, &writer, &format!("w-{chunk_idx}"), batch)
                .await
                .unwrap();
        }
        build.checkpoint(&principal, &id, &writer, 0).await.unwrap();
        build.compact_if_needed(&principal, &id).await.unwrap();

        let mut uncached_reader = Engine::new(metadata, blobs.clone())
            .with_checkpoint_cache(0)
            .with_centroid_probes(4);
        uncached_reader = crate::object_runtime::configure_int8_compact_candidates(
            uncached_reader,
            Some(32),
            true,
        );
        let (warm_res, _) = uncached_reader
            .query_vector_documents(
                &principal,
                &id,
                &query_vec,
                5,
                None,
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        assert!(!warm_res.hits.is_empty());
        blobs.checkpoint_disk_cache_idle().await;
        assert!(backing.checkpoint_gets.swap(0, Ordering::SeqCst) > 0);

        // Second read with 0 RAM cache must hit NVMe L2 with 0 backing ObjectStore GETs.
        let (l2_res, _) = uncached_reader
            .query_vector_documents(
                &principal,
                &id,
                &query_vec,
                5,
                None,
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        assert_eq!(l2_res.hits, warm_res.hits);
        assert_eq!(
            backing.checkpoint_gets.load(Ordering::SeqCst),
            0,
            "scaled_flat={scaled_flat}: expected 0 backing checkpoint GETs from NVMe L2"
        );
    }
}

struct PrewarmCountingStore {
    inner: Arc<object_store::memory::InMemory>,
    checkpoint_gets: std::sync::atomic::AtomicUsize,
}

impl PrewarmCountingStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(object_store::memory::InMemory::new()),
            checkpoint_gets: std::sync::atomic::AtomicUsize::new(0),
        })
    }
}

impl std::fmt::Display for PrewarmCountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PrewarmCountingStore")
    }
}

impl std::fmt::Debug for PrewarmCountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PrewarmCountingStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for PrewarmCountingStore {
    async fn put_opts(
        &self,
        l: &object_store::path::Path,
        p: object_store::PutPayload,
        o: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(l, p, o).await
    }
    async fn put_multipart_opts(
        &self,
        l: &object_store::path::Path,
        o: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(l, o).await
    }
    async fn get_opts(
        &self,
        l: &object_store::path::Path,
        o: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        if l.as_ref().contains("/checkpoints/") {
            self.checkpoint_gets
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        self.inner.get_opts(l, o).await
    }
    fn delete_stream(
        &self,
        locs: futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locs)
    }
    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(
        &self,
        p: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(p).await
    }
    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test]
async fn prewarm_on_publish_populates_cache_and_cuts_first_query_reads() {
    use std::sync::atomic::Ordering;

    async fn run_arm(prewarm_enabled: bool) -> (usize, usize) {
        let backing = PrewarmCountingStore::new();
        let metadata = Arc::new(
            crate::metadata::object::ObjectMetadata::new(backing.clone(), "prewarm_vec", None)
                .unwrap(),
        );
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(backing.clone()));
        let engine = crate::object_runtime::configure_int8_compact_candidates(
            Engine::new(metadata, blobs)
                .with_vector_only_checkpoints(true)
                .with_centroid_blocks(true)
                .with_centroid_probes(2)
                .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
                .with_shared_checkpoint_loads(true)
                .with_prewarm_on_publish(prewarm_enabled),
            Some(32),
            true,
        );
        let id = IndexId {
            tenant: "tenant".into(),
            index: if prewarm_enabled { "warm" } else { "cold" }.into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 32,
            metric: Metric::Euclidean,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "writer")
            .await
            .unwrap();
        let docs: Vec<Mutation> = (0..s3v_index::MIN_RECORDS)
            .map(|i| {
                let mut v = vec![0.0_f32; schema.dimension];
                v[i % schema.dimension] = (i % 7 + 1) as f32;
                Mutation::Upsert {
                    document: Document {
                        key: format!("doc-{i:04}"),
                        vector: v,
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }
            })
            .collect();
        for (chunk_idx, chunk) in docs.chunks(128).enumerate() {
            engine
                .apply(
                    &principal,
                    &id,
                    &writer,
                    &format!("seed-{chunk_idx:03}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();
        engine.wait_for_prewarm_for_test(&id).await;

        backing.checkpoint_gets.store(0, Ordering::SeqCst);
        let mut query_vec = vec![0.0_f32; schema.dimension];
        query_vec[0] = 1.0;
        let (first_res, _) = engine
            .query_vector_documents(
                &principal,
                &id,
                &query_vec,
                5,
                None,
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        assert!(!first_res.hits.is_empty());
        let first_query_gets = backing.checkpoint_gets.swap(0, Ordering::SeqCst);

        let (second_res, _) = engine
            .query_vector_documents(
                &principal,
                &id,
                &query_vec,
                5,
                None,
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        assert_eq!(second_res.hits, first_res.hits);
        assert_eq!(backing.checkpoint_gets.load(Ordering::SeqCst), 0);

        let evicted = engine.evict_index_cache(&id);
        assert!(evicted > 0);
        engine.wait_for_prewarm_for_test(&id).await;
        (first_query_gets, evicted)
    }

    let (prewarm_gets, _) = run_arm(true).await;
    let (cold_gets, _) = run_arm(false).await;
    assert!(
        prewarm_gets < cold_gets,
        "expected prewarm_on_publish(true) first query GETs ({prewarm_gets}) < prewarm_on_publish(false) ({cold_gets})"
    );
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn prewarm_on_publish_warms_lexical_base_index_without_cold_query_gets() {
    use std::sync::atomic::Ordering;

    let backing = PrewarmCountingStore::new();
    let metadata = Arc::new(
        crate::metadata::object::ObjectMetadata::new(backing.clone(), "prewarm_lex", None).unwrap(),
    );
    let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(backing.clone()));
    let engine = Engine::new(metadata, blobs)
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(16 * 1024 * 1024, true)
        .with_prewarm_on_publish(true);
    let id = IndexId {
        tenant: "tenant".into(),
        index: "lex".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Euclidean,
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "seed",
            vec![Mutation::Upsert {
                document: Document {
                    key: "doc-001".into(),
                    vector: vec![1.0; schema.dimension],
                    metadata: BTreeMap::new(),
                    text: Some("prewarm lexical checkpoint pack index".into()),
                },
            }],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    engine.wait_for_prewarm_for_test(&id).await;
    // Non-delta Format 16 manifests store both pack-identity and manifest-alias keys
    // sharing one refcounted Arc<TextIndex> charge in base_text_index_cache.
    assert_eq!(engine.base_text_index_cache.len(), 2);

    backing.checkpoint_gets.store(0, Ordering::SeqCst);
    let res = engine
        .lexical_search(&principal, &id, "lexical checkpoint", 5, None)
        .await
        .unwrap();
    assert_eq!(res.hits.len(), 1);
    assert_eq!(res.hits[0].key, "doc-001");
    assert_eq!(
        backing.checkpoint_gets.load(Ordering::SeqCst),
        0,
        "prewarmed lexical pack must serve first query with 0 checkpoint GETs"
    );
}
