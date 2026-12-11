use super::*;

#[tokio::test]
async fn dedicated_background_cpu_budget_isolates_checkpoint_builds_and_startup_prewarm_warms_fresh_engine()
 {
    let store = Arc::new(object_store::memory::InMemory::new());
    let metadata = Arc::new(
        crate::metadata::object::ObjectMetadata::new(store.clone(), "prewarm-test", None).unwrap(),
    );
    let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(store));
    let fg_cpu = Arc::new(Semaphore::new(1));
    let bg_cpu = Arc::new(Semaphore::new(1));
    let writer_engine = Engine::with_limits_and_metrics(
        metadata.clone(),
        blobs.clone(),
        EngineLimits {
            cpu_tasks: 1,
            background_operations: 1,
            ..EngineLimits::default()
        },
        Arc::new(Metrics::default()),
    )
    .unwrap()
    .with_shared_cpu(fg_cpu.clone())
    .with_background_cpu_budget(bg_cpu);

    let id = IndexId {
        tenant: "tenant".into(),
        index: "warm-idx".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };
    writer_engine
        .create_index(&principal, &id, &schema)
        .await
        .unwrap();
    let writer = writer_engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    writer_engine
        .apply(
            &principal,
            &id,
            &writer,
            "put-1",
            vec![Mutation::Upsert {
                document: Document {
                    key: "k1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: Some("cold start prewarm vector search".into()),
                },
            }],
        )
        .await
        .unwrap();

    // Exhaust foreground CPU permits; checkpoint build still completes via isolated bg_cpu.
    let _held_fg = fg_cpu.clone().acquire_owned().await.unwrap();
    let manifest = writer_engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .expect("checkpoint should not block on exhausted foreground cpu");
    assert_eq!(manifest.generation, 1);
    drop(_held_fg);

    // Fresh reader engine with RAM cache warms directly from storage on startup.
    let fresh_reader = Engine::new(metadata, blobs)
        .with_checkpoint_cache(16 * 1024 * 1024)
        .with_centroid_blocks(true);
    assert!(fresh_reader.prewarm_index_from_storage(&id).await);
}

#[tokio::test]
async fn prewarm_uses_background_cpu_and_indexing_visit_io_owner_and_cancels_on_invalidation() {
    use std::sync::Mutex;
    use tokio::sync::Notify;

    struct IoSpyBlobStore {
        inner: Arc<dyn BlobStore>,
        owners: Mutex<Vec<Option<s3v_objstore::IoOwner>>>,
        pause_key_substr: Option<&'static str>,
        paused_entered: Arc<Notify>,
        paused_release: Arc<Notify>,
    }

    #[async_trait::async_trait]
    impl BlobStore for IoSpyBlobStore {
        async fn put(&self, prefix: &str, data: bytes::Bytes) -> Result<ObjectRef> {
            self.inner.put(prefix, data).await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
            self.owners
                .lock()
                .unwrap()
                .push(s3v_objstore::current_io_owner());
            if self
                .pause_key_substr
                .is_some_and(|sub| reference.key.contains(sub))
            {
                self.paused_entered.notify_waiters();
                self.paused_release.notified().await;
            }
            self.inner.get(reference).await
        }
    }

    let store = Arc::new(object_store::memory::InMemory::new());
    let metadata = Arc::new(
        crate::metadata::object::ObjectMetadata::new(store.clone(), "bg-prewarm", None).unwrap(),
    );
    let raw_blobs: Arc<dyn BlobStore> = Arc::new(crate::storage::ObjectStoreBlob::new(store));
    let fg_cpu = Arc::new(Semaphore::new(1));
    let bg_cpu = Arc::new(Semaphore::new(1));
    let paused_entered = Arc::new(Notify::new());
    let paused_release = Arc::new(Notify::new());

    let writer_engine = Engine::with_limits_and_metrics(
        metadata.clone(),
        raw_blobs.clone(),
        EngineLimits {
            cpu_tasks: 1,
            background_operations: 1,
            ..EngineLimits::default()
        },
        Arc::new(Metrics::default()),
    )
    .unwrap()
    .with_shared_cpu(fg_cpu.clone())
    .with_background_cpu_budget(bg_cpu.clone());

    let id = IndexId {
        tenant: "tenant".into(),
        index: "bg-warm-idx".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };
    writer_engine
        .create_index(&principal, &id, &schema)
        .await
        .unwrap();
    let writer = writer_engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    writer_engine
        .apply(
            &principal,
            &id,
            &writer,
            "put-1",
            vec![Mutation::Upsert {
                document: Document {
                    key: "k1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: Some("background cpu prewarm verification".into()),
                },
            }],
        )
        .await
        .unwrap();
    let manifest = writer_engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();

    // Exhaust foreground CPU; prewarm must still succeed via background_cpu and tag
    // reads with IoOwner::IndexingVisit even when invoked from a HotQuery scope.
    let spy_blobs = Arc::new(IoSpyBlobStore {
        inner: raw_blobs.clone(),
        owners: Mutex::new(Vec::new()),
        pause_key_substr: None,
        paused_entered: paused_entered.clone(),
        paused_release: paused_release.clone(),
    });
    let reader_engine = Engine::with_limits_and_metrics(
        metadata.clone(),
        spy_blobs.clone(),
        EngineLimits {
            cpu_tasks: 1,
            background_operations: 1,
            ..EngineLimits::default()
        },
        Arc::new(Metrics::default()),
    )
    .unwrap()
    .with_shared_cpu(fg_cpu.clone())
    .with_background_cpu_budget(bg_cpu.clone())
    .with_checkpoint_cache(16 * 1024 * 1024)
    .with_centroid_blocks(true);

    let _held_fg = fg_cpu.clone().acquire_owned().await.unwrap();
    let warmed = s3v_objstore::with_io_owner(
        s3v_objstore::IoOwner::HotQuery,
        reader_engine.prewarm_index_from_storage(&id),
    )
    .await;
    assert!(warmed);
    let owners = spy_blobs.owners.lock().unwrap().clone();
    assert!(!owners.is_empty());
    assert!(
        owners
            .iter()
            .all(|owner| *owner == Some(s3v_objstore::IoOwner::IndexingVisit)),
        "expected prewarm I/O to carry IndexingVisit owner, got {owners:?}"
    );

    // Published prewarm spawned from a HotQuery scope also runs on background_cpu +
    // IndexingVisit and cancels cleanly on PrewarmTracker invalidation.
    let blocking_blobs = Arc::new(IoSpyBlobStore {
        inner: raw_blobs,
        owners: Mutex::new(Vec::new()),
        pause_key_substr: Some(""),
        paused_entered: paused_entered.clone(),
        paused_release,
    });
    let bg_publish_engine = Engine::with_limits_and_metrics(
        metadata,
        blocking_blobs.clone(),
        EngineLimits {
            cpu_tasks: 1,
            background_operations: 1,
            ..EngineLimits::default()
        },
        Arc::new(Metrics::default()),
    )
    .unwrap()
    .with_shared_cpu(fg_cpu)
    .with_background_cpu_budget(bg_cpu)
    .with_checkpoint_cache(16 * 1024 * 1024);
    s3v_objstore::with_io_owner(s3v_objstore::IoOwner::HotQuery, async {
        bg_publish_engine.maybe_prewarm_published(&id, &schema, &manifest);
    })
    .await;
    while blocking_blobs.owners.lock().unwrap().is_empty() {
        tokio::task::yield_now().await;
    }
    assert_eq!(bg_publish_engine.prewarm_tracker.active_count(), 1);
    let owners = blocking_blobs.owners.lock().unwrap().clone();
    assert!(
        owners
            .iter()
            .all(|owner| *owner == Some(s3v_objstore::IoOwner::IndexingVisit)),
        "expected spawned prewarm I/O to carry IndexingVisit owner, got {owners:?}"
    );
    bg_publish_engine.prewarm_tracker.invalidate_index(&id);
    bg_publish_engine.wait_for_prewarm_for_test(&id).await;
    assert_eq!(bg_publish_engine.prewarm_tracker.active_count(), 0);
}

#[tokio::test]
async fn eventual_snapshot_miss_coalesces_concurrent_requests_and_preserves_monotonic_cursor() {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct EventualCoalesceMetadata {
        inner: crate::metadata::memory::MemoryMetadata,
        snapshot_calls: AtomicUsize,
        pause_snapshot: AtomicBool,
        forced_cursor: AtomicU64,
        snapshot_release: Notify,
    }

    #[async_trait::async_trait]
    impl Metadata for EventualCoalesceMetadata {
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }

        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }

        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }

        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }

        async fn commit(&self, request: crate::metadata::CommitRequest<'_>) -> Result<CommitToken> {
            self.inner.commit(request).await
        }

        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.snapshot_calls.fetch_add(1, Ordering::SeqCst);
            while self.pause_snapshot.load(Ordering::SeqCst) {
                let released = self.snapshot_release.notified();
                if !self.pause_snapshot.load(Ordering::SeqCst) {
                    break;
                }
                released.await;
            }
            let mut snap = self.inner.snapshot(id).await?;
            let forced = self.forced_cursor.load(Ordering::SeqCst);
            if forced != u64::MAX {
                snap.cursor = forced;
            }
            Ok(snap)
        }
    }

    let metadata = Arc::new(EventualCoalesceMetadata {
        inner: crate::metadata::memory::MemoryMetadata::new(),
        snapshot_calls: AtomicUsize::new(0),
        pause_snapshot: AtomicBool::new(true),
        forced_cursor: AtomicU64::new(u64::MAX),
        snapshot_release: Notify::new(),
    });
    let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            blobs,
            EngineLimits {
                operations: 16,
                ..EngineLimits::default()
            },
        )
        .unwrap()
        .with_checkpoint_cache(4 * 1024 * 1024),
    );
    let id = IndexId {
        tenant: "tenant".into(),
        index: "eventual-coalesce".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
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
            "put-1",
            vec![Mutation::Upsert {
                document: Document {
                    key: "doc-1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();

    // 1. Concurrent cold eventual misses coalesce onto one metadata.snapshot call.
    let mut tasks = Vec::new();
    for _ in 0..4 {
        let eng = Arc::clone(&engine);
        let p = principal.clone();
        let idx = id.clone();
        tasks.push(tokio::spawn(async move {
            eng.select_query_snapshot(
                &p,
                &idx,
                ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
            )
            .await
        }));
    }
    while engine
        .eventual_snapshot_flights
        .lock()
        .unwrap()
        .get(&id)
        .and_then(std::sync::Weak::upgrade)
        .is_none_or(|flight| Arc::strong_count(&flight) < 5)
    {
        tokio::task::yield_now().await;
    }
    metadata.pause_snapshot.store(false, Ordering::SeqCst);
    metadata.pause_snapshot.store(false, Ordering::SeqCst);
    metadata.snapshot_release.notify_waiters();
    for task in tasks {
        let (snap, _) = task.await.unwrap().unwrap();
        assert_eq!(snap.cursor, 1);
    }
    assert_eq!(metadata.snapshot_calls.load(Ordering::SeqCst), 1);

    // 2. A stale snapshot response (cursor 5) finishing after a newer cursor (cursor 9) is
    // already cached must not regress eventual_snapshot_cache.
    metadata.forced_cursor.store(5, Ordering::SeqCst);
    metadata.pause_snapshot.store(true, Ordering::SeqCst);
    {
        let mut cache = engine.eventual_snapshot_cache.lock().unwrap();
        let (_, existing) = cache.peek(&id).unwrap().clone();
        cache.put(
            id.clone(),
            (
                std::time::Instant::now() - Duration::from_secs(10),
                existing,
            ),
        );
    }
    let target_calls = metadata.snapshot_calls.load(Ordering::SeqCst) + 1;
    let stale_miss = {
        let eng = Arc::clone(&engine);
        let p = principal.clone();
        let idx = id.clone();
        tokio::spawn(async move {
            eng.select_query_snapshot(
                &p,
                &idx,
                ReadConsistency::Eventual {
                    max_staleness_ms: 100,
                },
            )
            .await
        })
    };
    while metadata.snapshot_calls.load(Ordering::SeqCst) < target_calls {
        tokio::task::yield_now().await;
    }
    {
        let mut cache = engine.eventual_snapshot_cache.lock().unwrap();
        let mut newer = cache.peek(&id).unwrap().1.clone();
        newer.cursor = 9;
        cache.put(id.clone(), (std::time::Instant::now(), newer));
    }
    metadata.pause_snapshot.store(false, Ordering::SeqCst);
    metadata.snapshot_release.notify_waiters();
    let (stale_returned, _) = stale_miss.await.unwrap().unwrap();
    assert_eq!(stale_returned.cursor, 5);
    let (cached_after, _) = engine
        .select_query_snapshot(
            &principal,
            &id,
            ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            },
        )
        .await
        .unwrap();
    assert_eq!(cached_after.cursor, 9);
}

#[tokio::test(start_paused = true)]
async fn worker_tick_triggers_proactive_compaction_on_wal_byte_and_age_debt() {
    let store = Arc::new(object_store::memory::InMemory::new());
    let metadata = Arc::new(
        crate::metadata::object::ObjectMetadata::new(store.clone(), "wal_debt", None).unwrap(),
    );
    let engine = Engine::new(
        metadata,
        Arc::new(crate::storage::ObjectStoreBlob::new(store)),
    );
    let id = IndexId {
        tenant: "tenant".into(),
        index: "debt-idx".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 128,
        metric: Metric::Cosine,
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
            "seed-init",
            vec![Mutation::Upsert {
                document: Document {
                    key: "k-init".into(),
                    vector: vec![1.0; 128],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let initial = engine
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
    assert!(initial.manifest.is_some());

    // Part A (age debt): 1 small batch with high min_batches does not trigger initially,
    // then triggers once unindexed WAL age debt reaches PROACTIVE_WAL_AGE_DEBT_SECS.
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "age-seed",
            vec![Mutation::Upsert {
                document: Document {
                    key: "k-age".into(),
                    vector: vec![1.0; 128],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let high_cadence = Some(CheckpointCadence {
        min_batches: 64,
        flush: false,
    });
    let first_tick = engine
        .open_worker_cycle(&principal, &id, "worker", high_cadence)
        .await
        .unwrap()
        .unwrap();
    assert!(first_tick.manifest.is_none());

    tokio::time::advance(Duration::from_secs(PROACTIVE_WAL_AGE_DEBT_SECS)).await;
    let aged_tick = engine
        .open_worker_cycle(&principal, &id, "worker", high_cadence)
        .await
        .unwrap()
        .unwrap();
    assert!(aged_tick.manifest.is_some());

    // Part B (byte debt): 4 large batches (~1.6 MiB unindexed) contribute > 24 byte-debt
    // batch-equivalents plus 4 batches >= min_batches=16 even though batch count 4 < 16.
    for b in 0..4 {
        let docs: Vec<Mutation> = (0..250)
            .map(|i| Mutation::Upsert {
                document: Document {
                    key: format!("big-{b}-{i}"),
                    vector: vec![0.5; 128],
                    metadata: BTreeMap::from([("pad".into(), serde_json::json!("x".repeat(256)))]),
                    text: None,
                },
            })
            .collect();
        engine
            .apply(&principal, &id, &writer, &format!("big-{b}"), docs)
            .await
            .unwrap();
    }
    let byte_debt_cadence = Some(CheckpointCadence {
        min_batches: 16,
        flush: false,
    });
    let byte_tick = engine
        .open_worker_cycle(&principal, &id, "worker", byte_debt_cadence)
        .await
        .unwrap()
        .unwrap();
    assert!(byte_tick.manifest.is_some());
}

#[tokio::test]
async fn eviction_epoch_fence_blocks_stale_eventual_and_lexical_cache_fills() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct PausedSnapshotMetadata {
        inner: crate::metadata::memory::MemoryMetadata,
        snapshot_entered: AtomicUsize,
        pause_snapshot: AtomicBool,
        snapshot_release: Notify,
    }

    #[async_trait::async_trait]
    impl Metadata for PausedSnapshotMetadata {
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }

        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }

        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }

        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }

        async fn commit(&self, request: crate::metadata::CommitRequest<'_>) -> Result<CommitToken> {
            self.inner.commit(request).await
        }

        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            if self.pause_snapshot.load(Ordering::SeqCst) {
                self.snapshot_entered.fetch_add(1, Ordering::SeqCst);
                while self.pause_snapshot.load(Ordering::SeqCst) {
                    let released = self.snapshot_release.notified();
                    if !self.pause_snapshot.load(Ordering::SeqCst) {
                        break;
                    }
                    released.await;
                }
            }
            self.inner.snapshot(id).await
        }
    }

    async fn wait_within(label: &str, mut ready: impl FnMut() -> bool) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !ready() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for {label}"
            );
            tokio::task::yield_now().await;
        }
    }

    // 1. Pre-eviction in-flight Eventual snapshot read cannot repopulate eventual_snapshot_cache.
    let metadata = Arc::new(PausedSnapshotMetadata {
        inner: crate::metadata::memory::MemoryMetadata::new(),
        snapshot_entered: AtomicUsize::new(0),
        pause_snapshot: AtomicBool::new(false),
        snapshot_release: Notify::new(),
    });
    let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let eventual_engine =
        Arc::new(Engine::new(metadata.clone(), blobs).with_checkpoint_cache(4 * 1024 * 1024));
    let eventual_id = IndexId {
        tenant: "tenant-fence".into(),
        index: "idx-ev".into(),
    };
    let principal = Principal::local(eventual_id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };
    eventual_engine
        .create_index(&principal, &eventual_id, &schema)
        .await
        .unwrap();

    metadata.pause_snapshot.store(true, Ordering::SeqCst);
    let epoch_before = eventual_engine.tenant_eviction_epoch(&eventual_id.tenant);
    let reader_engine = Arc::clone(&eventual_engine);
    let reader_principal = principal.clone();
    let reader_id = eventual_id.clone();
    let inflight_eventual = tokio::spawn(async move {
        reader_engine
            .select_query_snapshot(
                &reader_principal,
                &reader_id,
                ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
            )
            .await
    });
    wait_within("paused eventual snapshot read", || {
        metadata.snapshot_entered.load(Ordering::SeqCst) >= 1
    })
    .await;
    eventual_engine.evict_tenant_cache(&eventual_id.tenant);
    assert!(eventual_engine.tenant_eviction_epoch(&eventual_id.tenant) > epoch_before);
    metadata.pause_snapshot.store(false, Ordering::SeqCst);
    metadata.snapshot_release.notify_waiters();
    assert!(inflight_eventual.await.unwrap().is_ok());
    assert_eq!(
        eventual_engine
            .eventual_snapshot_cache
            .lock()
            .unwrap()
            .len(),
        0,
        "stale pre-eviction eventual read must not populate eventual_snapshot_cache"
    );

    // Subsequent post-eviction read at the new epoch populates eventual_snapshot_cache normally.
    eventual_engine
        .select_query_snapshot(
            &principal,
            &eventual_id,
            ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        eventual_engine
            .eventual_snapshot_cache
            .lock()
            .unwrap()
            .len(),
        1
    );

    // 2. Pre-eviction in-flight lexical load cannot repopulate TextIndexCache,
    //    BaseTextIndexCache, or staged disk directory after evict_tenant_cache.
    #[cfg(feature = "lexical-search")]
    {
        struct PausedLexicalBlobStore {
            inner: Arc<dyn BlobStore>,
            entered: AtomicUsize,
            pause: AtomicBool,
            release: Notify,
        }

        #[async_trait::async_trait]
        impl BlobStore for PausedLexicalBlobStore {
            async fn put(&self, key: &str, bytes: bytes::Bytes) -> Result<ObjectRef> {
                self.inner.put(key, bytes).await
            }

            async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
                if reference.key.contains("/checkpoints/") && self.pause.load(Ordering::SeqCst) {
                    self.entered.fetch_add(1, Ordering::SeqCst);
                    while self.pause.load(Ordering::SeqCst) {
                        let released = self.release.notified();
                        if !self.pause.load(Ordering::SeqCst) {
                            break;
                        }
                        released.await;
                    }
                }
                self.inner.get(reference).await
            }
        }

        let tmp = tempfile::TempDir::new().unwrap();
        let obj_store = Arc::new(object_store::memory::InMemory::new());
        let obj_meta = Arc::new(
            crate::metadata::object::ObjectMetadata::new(obj_store.clone(), "fence-lex", None)
                .unwrap(),
        );
        let raw_blobs: Arc<dyn BlobStore> =
            Arc::new(crate::storage::ObjectStoreBlob::new(obj_store));
        let paused_blobs = Arc::new(PausedLexicalBlobStore {
            inner: raw_blobs,
            entered: AtomicUsize::new(0),
            pause: AtomicBool::new(false),
            release: Notify::new(),
        });
        let lex_engine = Arc::new(
            Engine::new(obj_meta, paused_blobs.clone())
                .with_vector_only_checkpoints(true)
                .with_prewarm_on_publish(false)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_lexical_cache_dir(tmp.path()),
        );
        let lex_id = IndexId {
            tenant: "tenant-fence".into(),
            index: "idx-lex".into(),
        };
        lex_engine
            .create_index(&principal, &lex_id, &schema)
            .await
            .unwrap();
        let writer = lex_engine
            .claim_writer(&principal, &lex_id, "writer")
            .await
            .unwrap();
        lex_engine
            .apply(
                &principal,
                &lex_id,
                &writer,
                "seed-lex",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "doc-1".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: Some("epoch fence lexical alpha".into()),
                    },
                }],
            )
            .await
            .unwrap();
        lex_engine
            .checkpoint(&principal, &lex_id, &writer, 0)
            .await
            .unwrap();
        lex_engine.evict_tenant_cache(&lex_id.tenant);

        paused_blobs.pause.store(true, Ordering::SeqCst);
        let reader_engine = Arc::clone(&lex_engine);
        let reader_principal = principal.clone();
        let reader_id = lex_id.clone();
        let inflight_lex = tokio::spawn(async move {
            reader_engine
                .lexical_search(&reader_principal, &reader_id, "alpha", 5, None)
                .await
        });
        wait_within("paused lexical checkpoint read", || {
            paused_blobs.entered.load(Ordering::SeqCst) >= 1
        })
        .await;
        lex_engine.evict_tenant_cache(&lex_id.tenant);
        paused_blobs.pause.store(false, Ordering::SeqCst);
        paused_blobs.release.notify_waiters();

        let res = inflight_lex.await.unwrap().unwrap();
        assert_eq!(res.hits[0].key, "doc-1");
        assert_eq!(lex_engine.base_text_index_cache.len(), 0);
        assert_eq!(lex_engine.text_index_cache.len(), 0);
        assert_eq!(
            std::fs::read_dir(tmp.path()).unwrap().count(),
            0,
            "stale pre-eviction lexical read must not repopulate disk cache after purge"
        );

        // Post-eviction lexical read repopulates base + snapshot caches normally.
        let fresh = lex_engine
            .lexical_search(&principal, &lex_id, "alpha", 5, None)
            .await
            .unwrap();
        assert_eq!(fresh.hits[0].key, "doc-1");
        assert_eq!(lex_engine.base_text_index_cache.len(), 1);
        assert_eq!(lex_engine.text_index_cache.len(), 1);
    }
}
