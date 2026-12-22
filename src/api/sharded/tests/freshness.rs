use super::*;

#[tokio::test]
async fn gate3_freshness_insert_into_empty_shard_strong_and_eventual() {
    use crate::model::{Document, Mutation};

    let (_, _, engine, api, principal, record, shards) =
        setup_freshness_sharded_fixture("tenant-gate3-insert", 1).await;
    let initial_snaps =
        warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

    let alpha_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

    // Baseline: shards 1 and 2 are proven empty in both snapshot and cached eventual views.
    assert!(engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[1],
        &initial_snaps[&1],
        &compiled,
        &alpha_filter,
    ));
    assert!(
        engine
            .shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[1],
                30_000,
                &compiled,
                &alpha_filter,
            )
            .is_some()
    );

    // Insert a matching document into previously empty shard 1 (WAL tail > indexed_through).
    let writer1 = engine
        .claim_writer(&principal, &shards[1], "w1")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &shards[1],
            &writer1,
            "insert-s1-alpha",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s1-fresh-alpha".into(),
                    vector: vec![0.0, 1.0, 0.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();

    // Strong read path: zero false exclusions on snapshot + eligibility + full sharded query.
    let (strong_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[1],
        &strong_snaps[1],
        &compiled,
        &alpha_filter,
    ));
    let strong_elig = ShardFilterEligibility::from_snapshots(
        &engine,
        &shards,
        &strong_snaps,
        Some(&alpha_filter),
    )
    .unwrap();
    assert!(strong_elig.allows(1));
    let (strong_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &strong_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 1.0, 0.0, 0.0], alpha_filter.clone()),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        strong_resp.hits.iter().any(|h| h.key == "s1-fresh-alpha"),
        "strong query must return newly inserted s1 match, got {:?}",
        strong_resp.hits
    );

    // Eventual path: expired staleness refuses stale exclusion, refreshes snapshot with WAL tail,
    // and subsequent Eventual queries also see WAL tail > indexed_through with zero false exclusions.
    tokio::time::sleep(std::time::Duration::from_millis(110)).await;
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual_compiled(
            &shards[1],
            100,
            &compiled,
            &alpha_filter,
        ),
        None
    );
    let expired_elig =
        ShardFilterEligibility::from_eventual_cache(&engine, &shards, 100, Some(&alpha_filter))
            .unwrap();
    assert!(expired_elig.allows(1));

    let (fresh_eventual_snaps, fresh_age) = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 100,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual_compiled(
            &shards[1],
            30_000,
            &compiled,
            &alpha_filter,
        ),
        None,
        "refreshed cached eventual snapshot with WAL tail must never exclude shard 1"
    );
    let refreshed_elig =
        ShardFilterEligibility::from_eventual_cache(&engine, &shards, 30_000, Some(&alpha_filter))
            .unwrap();
    assert!(refreshed_elig.allows(1));
    let (ev_resp, _, _) = execute_native_vector_query_sharded_with_eligibility(
        &api,
        &principal,
        &record,
        Some(vec![0]),
        BTreeMap::from([(0usize, fresh_eventual_snaps[&0].clone())]),
        ReadConsistency::Eventual {
            max_staleness_ms: 30_000,
        },
        fresh_age,
        Some(refreshed_elig),
        make_alpha_query_request(&record.name, vec![0.0, 1.0, 0.0, 0.0], alpha_filter),
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        ev_resp.hits.iter().any(|h| h.key == "s1-fresh-alpha"),
        "eventual query after refresh must return s1 match, got {:?}",
        ev_resp.hits
    );
}

#[tokio::test]
async fn gate3_freshness_metadata_update_and_compaction_transition() {
    use crate::model::{Document, Mutation};

    let (_, _, engine, api, principal, record, shards) =
        setup_freshness_sharded_fixture("tenant-gate3-update-compact", 1).await;
    let _initial_snaps =
        warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

    let alpha_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

    // 1. Metadata update turning a previously non-matching doc in shard 2 into a match.
    let writer2 = engine
        .claim_writer(&principal, &shards[2], "w1")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &shards[2],
            &writer2,
            "update-s2-to-alpha",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s2-doc-0000".into(),
                    vector: vec![0.0, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();

    let (strong_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &strong_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    let strong_elig = ShardFilterEligibility::from_snapshots(
        &engine,
        &shards,
        &strong_snaps,
        Some(&alpha_filter),
    )
    .unwrap();
    assert!(strong_elig.allows(2));

    tokio::time::sleep(std::time::Duration::from_millis(110)).await;
    let _ = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 100,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual_compiled(
            &shards[2],
            30_000,
            &compiled,
            &alpha_filter,
        ),
        None
    );

    let (strong_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &strong_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter.clone()),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        strong_resp.hits.iter().any(|h| h.key == "s2-doc-0000"),
        "metadata update to match must be returned on Strong, got {:?}",
        strong_resp.hits
    );

    // 2. Delete + re-insert followed by checkpoint compaction transition.
    engine
        .apply(
            &principal,
            &shards[2],
            &writer2,
            "delete-s2-doc-0000",
            vec![Mutation::Delete {
                key: "s2-doc-0000".into(),
            }],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &shards[2], &writer2, 1)
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &shards[2],
            &writer2,
            "reinsert-s2-doc-0000",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s2-doc-0000".into(),
                    vector: vec![0.0, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &shards[2], &writer2, 2)
        .await
        .unwrap();

    let (post_cp_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    // Before directory warmup on new manifest C2: cache miss must fail open (not exclude).
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &post_cp_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    // Warm new checkpoint C2 directory and refresh eventual snapshot cache.
    tokio::time::sleep(std::time::Duration::from_millis(110)).await;
    let _ = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 100,
        },
        None,
    )
    .await
    .unwrap();
    let mut stage = VectorReadStage::default();
    let _ = engine
        .query_vector_documents_on_snapshot(
            &shards[2],
            post_cp_snaps[2].clone(),
            &[0.0, 0.0, 1.0, 0.0],
            4,
            None,
            &mut stage,
        )
        .await
        .unwrap();

    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &post_cp_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual_compiled(
            &shards[2],
            30_000,
            &compiled,
            &alpha_filter,
        ),
        None
    );
    let post_cp_elig =
        ShardFilterEligibility::from_eventual_cache(&engine, &shards, 30_000, Some(&alpha_filter))
            .unwrap();
    assert!(post_cp_elig.allows(2));

    let (post_cp_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &post_cp_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        post_cp_resp.hits.iter().any(|h| h.key == "s2-doc-0000"),
        "compacted post-reinsert match must be returned, got {:?}",
        post_cp_resp.hits
    );
}

#[tokio::test(start_paused = true)]
async fn gate3_freshness_global_read_tree_refresh_and_writer_lease_handoff() {
    use crate::{
        checkpoint::build_and_publish_global_read_tree,
        model::{Document, Mutation},
    };

    let (metadata, blobs, engine, api, principal, record, shards) =
        setup_freshness_sharded_fixture("tenant-gate3-tree-handoff", 1).await;

    let tree1 = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        &shards,
        3,
        1,
    )
    .await
    .unwrap();
    assert_eq!(tree1.shard_count, 3);

    // Warm GlobalReadTree cache (v1) and shard directories + eventual snapshot cache.
    let loaded1 = api
        .load_cached_global_tree(principal.tenant(), &record.id.index)
        .await
        .unwrap()
        .expect("tree v1 cached");
    let _ = warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

    let alpha_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

    // Writer loss / lease handoff: new owner w2 claims lease on shard 2, fencing old owner w1.
    let stale_w1 = engine
        .claim_writer(&principal, &shards[2], "w1")
        .await
        .unwrap();
    let w2 = engine
        .claim_writer(&principal, &shards[2], "w2")
        .await
        .unwrap();
    assert!(
        engine
            .apply(
                &principal,
                &shards[2],
                &stale_w1,
                "fenced-write",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s2-fenced".into(),
                        vector: vec![0.0, 0.0, 1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .is_err(),
        "old writer w1 must be fenced after lease handoff to w2"
    );

    engine
        .apply(
            &principal,
            &shards[2],
            &w2,
            "handoff-w2-alpha",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s2-w2-handoff-alpha".into(),
                    vector: vec![0.0, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();

    // Verify Strong path sees w2 write immediately before checkpoint or tree refresh.
    let (strong_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &strong_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    let strong_elig = ShardFilterEligibility::from_snapshots(
        &engine,
        &shards,
        &strong_snaps,
        Some(&alpha_filter),
    )
    .unwrap();
    assert!(strong_elig.allows(2));
    let (pre_tree_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &strong_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter.clone()),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        pre_tree_resp
            .hits
            .iter()
            .any(|h| h.key == "s2-w2-handoff-alpha"),
        "stale GlobalReadTree v1 must still expand to w2 handoff doc, got {:?}",
        pre_tree_resp.hits
    );

    // Checkpoint via w2 and publish refreshed GlobalReadTree v2.
    engine
        .checkpoint(&principal, &shards[2], &w2, 1)
        .await
        .unwrap();
    let tree2 = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        &shards,
        3,
        1,
    )
    .await
    .unwrap();

    // Advance tokio clock past GlobalTreeCache TTL so api loads refreshed GlobalReadTree v2.
    tokio::time::advance(std::time::Duration::from_secs(61)).await;
    let loaded2 = api
        .load_cached_global_tree(principal.tenant(), &record.id.index)
        .await
        .unwrap()
        .expect("tree v2 loaded after TTL");
    assert!(!Arc::ptr_eq(&loaded1, &loaded2));
    assert!(loaded2.manifest.created_at_ms >= loaded1.manifest.created_at_ms);
    assert_eq!(loaded2.manifest.shard_count, tree2.shard_count);

    // Refresh Strong snapshots and verify post-checkpoint + post-tree-refresh query returns w2 match.
    let (post_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &post_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    let (post_tree_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &post_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        post_tree_resp
            .hits
            .iter()
            .any(|h| h.key == "s2-w2-handoff-alpha"),
        "refreshed GlobalReadTree v2 query must return w2 match, got {:?}",
        post_tree_resp.hits
    );
}

#[derive(Debug, Default)]
struct FreshnessTestCounters {
    snapshot_calls: std::sync::atomic::AtomicUsize,
    freshness_gets: std::sync::atomic::AtomicUsize,
    pause_snapshot: std::sync::atomic::AtomicBool,
    snapshot_entered: tokio::sync::Notify,
    snapshot_release: tokio::sync::Notify,
}

impl FreshnessTestCounters {
    fn reset(&self) {
        self.snapshot_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);
        self.freshness_gets
            .store(0, std::sync::atomic::Ordering::SeqCst);
    }

    fn snapshot_calls(&self) -> usize {
        self.snapshot_calls
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn freshness_gets(&self) -> usize {
        self.freshness_gets
            .load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct FreshnessCountingStore {
    inner: Arc<object_store::memory::InMemory>,
    counters: Arc<FreshnessTestCounters>,
}

impl std::fmt::Display for FreshnessCountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FreshnessCountingStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for FreshnessCountingStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let is_head = opts.head;
        let res = self.inner.get_opts(location, opts).await?;
        if !is_head && location.as_ref().contains("/snapshot-freshness/") {
            self.counters
                .freshness_gets
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

struct FreshnessCountingMetadata {
    inner: Arc<crate::metadata::memory::MemoryMetadata>,
    counters: Arc<FreshnessTestCounters>,
}

#[async_trait::async_trait]
impl crate::metadata::Metadata for FreshnessCountingMetadata {
    fn freshness_write_fence(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> Option<Arc<tokio::sync::RwLock<()>>> {
        self.inner.freshness_write_fence(tenant, bucket, name)
    }

    async fn create_index(&self, id: &IndexId, schema: &crate::model::IndexSchema) -> Result<()> {
        self.inner.create_index(id, schema).await
    }

    async fn schema(&self, id: &IndexId) -> Result<crate::model::IndexSchema> {
        self.inner.schema(id).await
    }

    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<crate::model::WriterToken> {
        self.inner.claim_writer(id, owner).await
    }

    async fn ensure_api_writer(
        &self,
        id: &IndexId,
        owner: &str,
    ) -> Result<crate::model::WriterToken> {
        self.inner.ensure_api_writer(id, owner).await
    }

    async fn assigned_api_writer(
        &self,
        id: &IndexId,
        expected: &crate::model::WriterToken,
        successor: &str,
    ) -> Result<crate::model::WriterToken> {
        self.inner
            .assigned_api_writer(id, expected, successor)
            .await
    }

    async fn claim_writer_for_fence_epochs(
        &self,
        id: &IndexId,
        owner: &str,
        required: s3v_commit::WriterFenceEpochs,
    ) -> Result<crate::model::WriterToken> {
        self.inner
            .claim_writer_for_fence_epochs(id, owner, required)
            .await
    }

    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<crate::model::CommitToken>> {
        self.inner.lookup_request(id, request_id, digest).await
    }

    async fn commit(
        &self,
        request: crate::metadata::CommitRequest<'_>,
    ) -> Result<crate::model::CommitToken> {
        self.inner.commit(request).await
    }

    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        use std::sync::atomic::Ordering;
        self.counters.snapshot_calls.fetch_add(1, Ordering::SeqCst);
        if self.counters.pause_snapshot.load(Ordering::SeqCst) {
            self.counters.snapshot_entered.notify_waiters();
            while self.counters.pause_snapshot.load(Ordering::SeqCst) {
                let notified = self.counters.snapshot_release.notified();
                if !self.counters.pause_snapshot.load(Ordering::SeqCst) {
                    break;
                }
                notified.await;
            }
        }
        self.inner.snapshot(id).await
    }
}

#[tokio::test]
async fn freshness_authority_end_to_end_post_ttl_and_write_fencing() {
    use crate::api::ApiConfig;
    use crate::api::native::{
        NamespaceRef, NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
    };
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use crate::query::Filter;
    use s3v_catalog::Catalog;
    use std::sync::atomic::Ordering;

    const SHARD_COUNT: usize = 32;
    let counters = Arc::new(FreshnessTestCounters::default());
    let inner_store = Arc::new(object_store::memory::InMemory::new());
    let counting_store = Arc::new(FreshnessCountingStore {
        inner: inner_store,
        counters: counters.clone(),
    });
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(
            counting_store.clone(),
            64,
            Duration::from_secs(5),
        )
        .unwrap(),
    );
    let inner_meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let counting_meta = Arc::new(FreshnessCountingMetadata {
        inner: inner_meta.clone(),
        counters: counters.clone(),
    });
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(inner_meta.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            inner_meta.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let reader_engine = Arc::new(
        Engine::with_limits_and_metrics(
            counting_meta.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );
    let principal = Principal::local("fresh-e2e-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "fresh-idx",
            &schema,
            Vec::new(),
            SHARD_COUNT,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let results: Vec<(usize, Snapshot)> = futures::stream::iter(shards.iter().cloned().enumerate())
        .map(|(i, shard_id)| {
            let writer_engine = writer_engine.clone();
            let inner_meta = inner_meta.clone();
            let principal = principal.clone();
            let schema = schema.clone();
            async move {
                writer_engine
                    .create_index(&principal, &shard_id, &schema)
                    .await
                    .unwrap();
                let writer = writer_engine
                    .claim_writer(&principal, &shard_id, "w-fresh")
                    .await
                    .unwrap();
                let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
                for d in 0..s3v_index::MIN_RECORDS {
                    let mut meta = BTreeMap::new();
                    meta.insert("shard_id".into(), serde_json::json!(i as i64));
                    mutations.push(Mutation::Upsert {
                        document: Document {
                            key: format!("s{i}-doc-{d:04}"),
                            vector: vec![1.0, (d % 13) as f32 * 0.01, 0.0, 0.0],
                            metadata: meta,
                            text: None,
                        },
                    });
                }
                for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                    writer_engine
                        .apply(
                            &principal,
                            &shard_id,
                            &writer,
                            &format!("fresh-req-{i}-{chunk_idx}"),
                            chunk.to_vec(),
                        )
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&principal, &shard_id, &writer, 0)
                    .await
                    .unwrap();
                (i, inner_meta.snapshot(&shard_id).await.unwrap())
            }
        })
        .buffer_unordered(8)
        .collect()
        .await;

    let api = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-fresh".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "fresh-idx".into(),
    };

    // (a) Prewarm all 32 shards (populates snapshot + checkpoint summary caches),
    // build GroupDirectory, then backdate resident snapshots as expired (10s old).
    for (i, snap) in &results {
        reader_engine.seed_cached_eventual_snapshot_for_test(&shards[*i], snap.clone());
        assert!(reader_engine.prewarm_index_from_storage(&shards[*i]).await);
    }
    let members = reader_engine.collect_resident_group_directory_members(&shards, 3_600_000);
    assert_eq!(members.len(), SHARD_COUNT);
    let gd_binding = Api::group_directory_binding_for_record(&record);
    api.refresh_group_directory_from_member_summaries(gd_binding, 16, &members, 1_000)
        .unwrap();
    reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    // Publish authoritative FreshnessHead (all 32 shards clean).
    let pub_res = native
        .publish_freshness_authority(&principal, &ns_ref)
        .await
        .unwrap();
    assert_eq!(pub_res.shard_count, SHARD_COUNT);
    assert_eq!(pub_res.active_shards, 0);
    assert_eq!(pub_res.clean_shards, SHARD_COUNT);

    let filter_s0 = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(0),
    };
    let make_req = |filter: Option<Filter>| NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter,
        fusion: crate::text::FusionStrategy::default(),
        include_vector: false,
        include_metadata: true,
        include_text: false,
    };

    // (b1) First post-TTL selective_shard0 loads head + bitmap (2 GETs), 0 snapshot GETs.
    counters.reset();
    let resp1 = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s0.clone())),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        counters.snapshot_calls(),
        0,
        "must issue 0 per-shard snapshot GETs"
    );
    assert_eq!(
        counters.freshness_gets(),
        2,
        "first refresh fetches head + bitmap"
    );
    assert!(!resp1.hits.is_empty());
    assert!(resp1.hits.iter().all(|h| h.key.starts_with("s0-")));
    if let Some(ex) = resp1.explain.as_ref() {
        assert_eq!(ex.observed.eligible_shards, 1);
        assert_eq!(ex.observed.pruned_empty_shards, 31);
    }

    // (c) Within TTL: brand-new filter (shard_id == 1) AND unfiltered query use 0 GETs.
    let filter_s1 = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(1),
    };
    counters.reset();
    let resp_s1 = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s1)),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(counters.snapshot_calls(), 0);
    assert_eq!(counters.freshness_gets(), 0);
    assert!(resp_s1.hits.iter().all(|h| h.key.starts_with("s1-")));
    if let Some(ex) = resp_s1.explain.as_ref() {
        assert_eq!(ex.observed.eligible_shards, 1);
        assert_eq!(ex.observed.pruned_empty_shards, 31);
    }
    counters.reset();
    let resp_unfiltered = native
        .query_with_options(
            &principal,
            make_req(None),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(counters.snapshot_calls(), 0);
    assert_eq!(counters.freshness_gets(), 0);
    assert_eq!(resp_unfiltered.hits.len(), 4);

    // (b2) Second post-TTL refresh reuses cached bitmap (1 head GET), 0 snapshot GETs.
    tokio::time::sleep(Duration::from_millis(130)).await;
    counters.reset();
    let resp2 = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s0)),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 100,
                },
                explain: true,
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(counters.snapshot_calls(), 0);
    assert_eq!(
        counters.freshness_gets(),
        1,
        "unchanged head must reuse bitmap"
    );
    assert!(resp2.hits.iter().all(|h| h.key.starts_with("s0-")));
    if let Some(ex) = resp2.explain.as_ref() {
        assert_eq!(ex.observed.eligible_shards, 1);
        assert_eq!(ex.observed.pruned_empty_shards, 31);
    }

    // (d) Mutate shard 17 via write_mutations_sharded -> marks shard 17 active before write.
    let mut late_meta = BTreeMap::new();
    late_meta.insert("shard_id".into(), serde_json::json!(17_i64));
    let late_doc = Document {
        key: "s17-late-fresh-doc".into(),
        vector: vec![1.0, 0.0, 0.0, 0.0],
        metadata: late_meta,
        text: None,
    };
    let mut write_res = None;
    for candidate_idx in 0..1000 {
        let candidate_key = format!("late-key-{candidate_idx}");
        if s3v_format::shard_for_key(&candidate_key, SHARD_COUNT) == 17 {
            let mut doc = late_doc.clone();
            doc.key = candidate_key.clone();
            let writer_api = Api::new(
                writer_engine.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-fresh".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(true);
            super::write_mutations_sharded(
                &writer_api,
                &principal,
                &record,
                "late-mut-17",
                vec![Mutation::Upsert { document: doc }],
                false,
                true,
            )
            .await
            .unwrap();
            write_res = Some(candidate_key);
            break;
        }
    }
    let late_key = write_res.expect("found key hashing to shard 17");
    let binding = Api::freshness_binding_for_record(&record);
    let incarnation = Api::freshness_incarnation_for_record(&record);
    let (head_after_write, _) = crate::checkpoint::snapshot_freshness::load_freshness_head(
        blobs.as_ref(),
        &binding.tenant,
        &binding.logical_index,
    )
    .await
    .unwrap()
    .expect("head exists");
    let bitmap_after_write = crate::checkpoint::snapshot_freshness::load_freshness_bitmap(
        blobs.as_ref(),
        &binding,
        head_after_write.epoch,
        &head_after_write.bitmap_ref,
    )
    .await
    .unwrap();
    assert!(
        bitmap_after_write.active_writer_mask().contains(17),
        "shard 17 must be marked active before write"
    );
    assert!(
        !bitmap_after_write.active_writer_mask().contains(0),
        "unrelated shard 0 must stay clean"
    );

    // Post-TTL eventual query sees the new doc on shard 17 while keeping group 0 pruned.
    let filter_s17 = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(17),
    };
    tokio::time::sleep(Duration::from_millis(130)).await;
    counters.reset();
    let resp_s17 = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s17.clone())),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 100,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(
        resp_s17.hits.iter().any(|h| h.key == late_key),
        "post-TTL eventual query must observe mutated shard 17 doc"
    );

    // (e) Strong read immediately sees mutated doc bypassing IndexFreshnessCache.
    let resp_strong = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s17)),
            NativeQueryOptions {
                consistency: ReadConsistency::Strong,
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(resp_strong.hits.iter().any(|h| h.key == late_key));

    // (f) Concurrent cas_mark_shards_active during publish_freshness_authority fails with GenerationConflict.
    counters.pause_snapshot.store(true, Ordering::SeqCst);
    let native_pub = NativeApi::new(api.clone());
    let principal_pub = principal.clone();
    let ns_pub = ns_ref.clone();
    let pub_task = tokio::spawn(async move {
        native_pub
            .publish_freshness_authority(&principal_pub, &ns_pub)
            .await
    });
    tokio::time::timeout(Duration::from_secs(5), counters.snapshot_entered.notified())
        .await
        .expect("publish entered snapshot scan");
    crate::checkpoint::snapshot_freshness::cas_mark_shards_active(
        blobs.as_ref(),
        &binding,
        &incarnation,
        &[5],
        2_000,
    )
    .await
    .unwrap();
    counters.pause_snapshot.store(false, Ordering::SeqCst);
    counters.snapshot_release.notify_waiters();
    let conflict = pub_task.await.unwrap().unwrap_err();
    assert!(
        matches!(conflict, Error::GenerationConflict),
        "expected GenerationConflict, got {conflict:?}"
    );
}

#[tokio::test]
async fn freshness_publish_waits_for_paused_writer_and_preserves_dirty_bit() {
    use crate::api::ApiConfig;
    use crate::api::native::{
        NamespaceRef, NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
    };
    use crate::checkpoint::snapshot_freshness::{
        cas_mark_shards_active, load_freshness_bitmap, load_freshness_head,
    };
    use crate::model::Document;
    use crate::query::Filter;

    for scenario in ["clean_shard", "already_active_shard", "absent_head"] {
        let tenant = format!("fresh-c1-{scenario}");
        let fx = setup_auto_gd_fixture(&tenant, 32).await;
        let blobs = fx.engine.blob_store();
        let binding = Api::freshness_binding_for_record(&fx.record);
        let incarnation = Api::freshness_incarnation_for_record(&fx.record);
        let ns_ref = NamespaceRef {
            namespace: "bucket".into(),
            index: "auto-gd".into(),
        };
        let enabled_api = Arc::new(
            Api::new(
                fx.writer_engine.clone(),
                fx.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-auto-gd".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(true),
        );
        let native_pub = NativeApi::new(enabled_api.clone());

        if scenario != "absent_head" {
            let pub0 = native_pub
                .publish_freshness_authority(&fx.principal, &ns_ref)
                .await
                .unwrap();
            assert_eq!(
                pub0.active_shards, 0,
                "{scenario}: initial head must be clean"
            );
        }
        if scenario == "already_active_shard" {
            cas_mark_shards_active(blobs, &binding, &incarnation, &[7], 1_500)
                .await
                .unwrap();
        }

        // Find a key hashing to shard 7.
        let key7 = (0..2000)
            .map(|i| format!("c1-{scenario}-{i}"))
            .find(|k| s3v_format::shard_for_key(k, 32) == 7)
            .expect("key hashing to shard 7");
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!("gamma_c1"));
        let doc = Document {
            key: key7.clone(),
            vector: vec![0.5, 0.5, 0.0, 0.0],
            metadata: meta,
            text: None,
        };

        let pause = super::mutations::FreshnessPostMarkPause::new();
        let pause_writer = pause.clone();
        let writer_api = enabled_api.clone();
        let principal_w = fx.principal.clone();
        let record_w = fx.record.clone();
        let writer_task = tokio::spawn(super::mutations::FRESHNESS_POST_MARK_HOOK.scope(
            pause_writer,
            async move {
                super::write_mutations_sharded(
                    &writer_api,
                    &principal_w,
                    &record_w,
                    "c1-mut-7",
                    vec![Mutation::Upsert { document: doc }],
                    false,
                    true,
                )
                .await
            },
        ));

        tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
            .await
            .expect("writer paused after freshness mark");

        // Publisher must wait on freshness_write_fence until writer finishes committing.
        let pub_api = enabled_api.clone();
        let principal_p = fx.principal.clone();
        let ns_p = ns_ref.clone();
        let pub_task = tokio::spawn(async move {
            NativeApi::new(pub_api)
                .publish_freshness_authority(&principal_p, &ns_p)
                .await
        });
        tokio::task::yield_now().await;
        assert!(
            !pub_task.is_finished(),
            "{scenario}: publisher must block on writer holding freshness_write_fence"
        );

        pause.release();
        writer_task.await.unwrap().unwrap();
        let pub_res = pub_task.await.unwrap().unwrap();
        assert!(
            pub_res.active_shards >= 1,
            "{scenario}: publisher must observe uncompacted WAL on shard 7"
        );

        let (head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("head exists");
        let bitmap = load_freshness_bitmap(blobs, &binding, head.epoch, &head.bitmap_ref)
            .await
            .unwrap();
        assert!(
            bitmap.active_writer_mask().contains(7),
            "{scenario}: shard 7 must remain active after publication"
        );

        // Expire resident snapshots and confirm eventual filtered query sees the new doc.
        fx.engine
            .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
        let reader_api = Arc::new(
            Api::new(
                fx.engine.clone(),
                fx.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "r-c1".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(true),
        );
        let resp = NativeApi::new(reader_api)
            .query_with_options(
                &fx.principal,
                NativeQueryRequest {
                    namespace: ns_ref,
                    mode: NativeQueryMode::Vector,
                    vector: Some(vec![0.5, 0.5, 0.0, 0.0]),
                    text_query: None,
                    top_k: 4,
                    filter: Some(Filter::Eq {
                        field: "tag".into(),
                        value: serde_json::json!("gamma_c1"),
                    }),
                    fusion: crate::text::FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: false,
                },
                NativeQueryOptions {
                    consistency: ReadConsistency::Eventual {
                        max_staleness_ms: 500,
                    },
                    ..NativeQueryOptions::default()
                },
            )
            .await
            .unwrap();
        assert!(
            resp.hits.iter().any(|h| h.key == key7),
            "{scenario}: eventual query must observe mutated doc on shard 7"
        );
    }
}

#[tokio::test]
async fn verified_group_directory_fast_path_no_deadlock_and_epoch_fenced() {
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("gd-h1-m1-tenant", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    let binding = Api::group_directory_binding_for_record(&fx.record);
    fx.api
        .refresh_group_directory_from_member_summaries(binding.clone(), 16, &members, 1_000)
        .unwrap();

    // Populate verified view + eligibility cache.
    let view = fx
        .api
        .get_or_build_verified_group_directory_view(&fx.record, 30_000)
        .expect("verified view");
    let filter_beta = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("beta"),
    };
    let (elig, _) = ShardFilterEligibility::from_verified_view_and_cache_with_freshness_proof(
        &fx.engine,
        &fx.shards,
        30_000,
        &filter_beta,
        &view,
        &fx.api.filter_eligibility_cache,
        None,
    )
    .expect("eligibility miss populates cache");
    assert_eq!(elig.eligible_count(), 16);

    // Concurrent loader + fast-path query loop must complete within deadline (no lock inversion).
    let api_q = fx.api.clone();
    let rec_q = fx.record.clone();
    let query_task = tokio::spawn(async move {
        for _ in 0..200 {
            let _ = api_q.get_or_build_verified_group_directory_view(&rec_q, 30_000);
            tokio::task::yield_now().await;
        }
    });
    let api_l = fx.api.clone();
    let members_l = members.clone();
    let binding_l = binding.clone();
    let loader_task = tokio::spawn(async move {
        for step in 0..200u64 {
            let _ = api_l.refresh_group_directory_from_member_summaries(
                binding_l.clone(),
                16,
                &members_l,
                2_000 + step,
            );
            tokio::task::yield_now().await;
        }
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        query_task.await.unwrap();
        loader_task.await.unwrap();
    })
    .await
    .expect("verified view fast path and loader must not deadlock");

    // Mutate snapshot cache epoch between view capture and eligibility cache hit -> must fail closed.
    let stale_view = fx
        .api
        .get_or_build_verified_group_directory_view(&fx.record, 30_000)
        .expect("fresh verified view");
    let _ = ShardFilterEligibility::from_verified_view_and_cache_with_freshness_proof(
        &fx.engine,
        &fx.shards,
        30_000,
        &filter_beta,
        &stale_view,
        &fx.api.filter_eligibility_cache,
        None,
    )
    .expect("cache populated");
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(1));
    use crate::metadata::Metadata;
    let snap0 = fx.metadata.snapshot(&fx.shards[0]).await.unwrap();
    let mut bumped = snap0.clone();
    bumped.cursor = bumped.cursor.saturating_add(1);
    fx.engine
        .seed_cached_eventual_snapshot_for_test(&fx.shards[0], bumped);
    assert!(
        ShardFilterEligibility::from_verified_view_and_cache_with_freshness_proof(
            &fx.engine,
            &fx.shards,
            30_000,
            &filter_beta,
            &stale_view,
            &fx.api.filter_eligibility_cache,
            None,
        )
        .is_none(),
        "eligibility cache hit must fail closed after content_epoch change"
    );
}

#[tokio::test]
async fn disabled_freshness_authority_blocks_publish_and_marks_all_active_on_first_write() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi};
    use crate::checkpoint::snapshot_freshness::{load_freshness_bitmap, load_freshness_head};
    use crate::model::Document;

    let fx = setup_auto_gd_fixture("fresh-h2-tenant", 32).await;
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    let enabled_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(true),
    );
    let pub0 = NativeApi::new(enabled_api)
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    let disabled_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(false),
    );
    let disabled_err = NativeApi::new(disabled_api.clone())
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap_err();
    assert!(matches!(disabled_err, Error::Invalid(_)));

    // First write on a disabled writer must mark ALL shards active in the existing head.
    super::write_mutations_sharded(
        &disabled_api,
        &fx.principal,
        &fx.record,
        "disabled-mut-1",
        vec![Mutation::Upsert {
            document: Document {
                key: "disabled-doc-1".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();

    let binding = Api::freshness_binding_for_record(&fx.record);
    let (head, _) = load_freshness_head(
        fx.engine.blob_store(),
        &binding.tenant,
        &binding.logical_index,
    )
    .await
    .unwrap()
    .expect("head exists");
    let bitmap = load_freshness_bitmap(
        fx.engine.blob_store(),
        &binding,
        head.epoch,
        &head.bitmap_ref,
    )
    .await
    .unwrap();
    assert_eq!(
        bitmap.active_writer_mask().count_ones(),
        32,
        "disabled writer must mark all shards active before writing under an existing head"
    );

    // Checkpoint the mutated shard so the subsequent publish establishes an all-clean head.
    let s1 = s3v_format::shard_for_key("disabled-doc-1", 32);
    let shard1_id = fx.record.effective_shards()[s1].clone();
    let w1 = fx
        .writer_engine
        .claim_writer(&fx.principal, &shard1_id, "w-auto-gd")
        .await
        .unwrap();
    fx.writer_engine
        .checkpoint(&fx.principal, &shard1_id, &w1, 1)
        .await
        .unwrap();

    // Publish a fresh clean head between writes on a separate enabled API instance.
    let enabled_api2 = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(true),
    );
    let pub1 = NativeApi::new(enabled_api2)
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    assert_eq!(pub1.active_shards, 0);

    // Immediate second write on the disabled writer must re-check and mark all shards active.
    super::write_mutations_sharded(
        &disabled_api,
        &fx.principal,
        &fx.record,
        "disabled-mut-2",
        vec![Mutation::Upsert {
            document: Document {
                key: "disabled-doc-2".into(),
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();
    let (head2, _) = load_freshness_head(
        fx.engine.blob_store(),
        &binding.tenant,
        &binding.logical_index,
    )
    .await
    .unwrap()
    .expect("head exists after second disabled write");
    let bitmap2 = load_freshness_bitmap(
        fx.engine.blob_store(),
        &binding,
        head2.epoch,
        &head2.bitmap_ref,
    )
    .await
    .unwrap();
    assert_eq!(
        bitmap2.active_writer_mask().count_ones(),
        32,
        "disabled writer must re-mark all shards active after intervening clean publish"
    );
}

struct ObjectFreshnessNode {
    metadata: Arc<crate::metadata::object::ObjectMetadata>,
    engine: Arc<Engine>,
    api: Arc<Api>,
}

struct ObjectFreshnessCluster {
    store: Arc<dyn object_store::ObjectStore>,
    blobs: Arc<crate::storage::ObjectStoreBlob>,
    bucket_prefix: String,
    principal: Principal,
    ns_ref: crate::api::native::NamespaceRef,
    record: IndexRecord,
}

impl ObjectFreshnessCluster {
    async fn new(tenant: &str, shard_count: usize) -> Self {
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let blobs =
            Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let bucket_prefix = format!("obj-fresh-{tenant}");
        let principal = Principal::local(tenant.into()).unwrap();
        let ns_ref = crate::api::native::NamespaceRef {
            namespace: "bucket".into(),
            index: "docs".into(),
        };
        let bootstrap_meta = Arc::new(
            crate::metadata::object::ObjectMetadata::new(store.clone(), &bucket_prefix, None)
                .unwrap(),
        );
        let bootstrap_cat = Arc::new(
            crate::catalog::ObjectCatalog::new(
                store.clone(),
                &bucket_prefix,
                None,
                bootstrap_meta.clone(),
            )
            .unwrap(),
        );
        let bootstrap_eng = Arc::new(Engine::new(bootstrap_meta, blobs.clone()));
        let bootstrap_api = Arc::new(
            Api::new(
                bootstrap_eng,
                bootstrap_cat,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "bootstrap-owner".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(true),
        );
        let record = crate::api::native::NativeApi::new(bootstrap_api)
            .create_namespace_with_shards(
                &principal,
                &ns_ref,
                &crate::model::IndexSchema {
                    version: crate::model::FORMAT_VERSION,
                    dimension: 4,
                    metric: crate::model::Metric::Cosine,
                },
                Vec::new(),
                Some(shard_count),
            )
            .await
            .unwrap();
        Self {
            store,
            blobs,
            bucket_prefix,
            principal,
            ns_ref,
            record,
        }
    }

    fn open_node(&self, enabled: bool, writer_owner: &str) -> ObjectFreshnessNode {
        let metadata = Arc::new(
            crate::metadata::object::ObjectMetadata::new(
                self.store.clone(),
                &self.bucket_prefix,
                None,
            )
            .unwrap(),
        );
        let catalog = Arc::new(
            crate::catalog::ObjectCatalog::new(
                self.store.clone(),
                &self.bucket_prefix,
                None,
                metadata.clone(),
            )
            .unwrap(),
        );
        let engine = Arc::new(Engine::new(metadata.clone(), self.blobs.clone()));
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: writer_owner.into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(enabled),
        );
        ObjectFreshnessNode {
            metadata,
            engine,
            api,
        }
    }
}

impl ObjectFreshnessNode {
    async fn seed_and_checkpoint_all_shards(
        &self,
        cluster: &ObjectFreshnessCluster,
        writer_owner: &str,
    ) {
        use crate::metadata::Metadata;
        use crate::model::Document;
        let shards = cluster.record.effective_shards();
        for (idx, shard_id) in shards.iter().enumerate() {
            let key = (0..2000)
                .map(|i| format!("seed-s{idx}-{i}"))
                .find(|k| s3v_format::shard_for_key(k, shards.len()) == idx)
                .expect("seed key for shard");
            let tok = self
                .metadata
                .ensure_api_writer(shard_id, writer_owner)
                .await
                .unwrap();
            let snap = self.metadata.snapshot(shard_id).await.unwrap();
            let expected_gen = snap.manifest.as_ref().map_or(0, |m| m.generation);
            self.engine
                .apply(
                    &cluster.principal,
                    shard_id,
                    &tok,
                    &format!("seed-{idx}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key,
                            vector: vec![1.0, 0.0, 0.0, 0.0],
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            self.engine
                .checkpoint(&cluster.principal, shard_id, &tok, expected_gen)
                .await
                .unwrap();
        }
    }
}

#[tokio::test]
async fn disabled_writer_concurrent_publish_after_mark_re_marks_active_before_apply() {
    use crate::api::native::{NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest};
    use crate::checkpoint::snapshot_freshness::{load_freshness_bitmap, load_freshness_head};
    use crate::engine::ReadConsistency;
    use crate::model::Document;
    use crate::query::Filter;

    let cluster = ObjectFreshnessCluster::new("fresh-cross-post-mark", 4).await;
    let pub_node = cluster.open_node(true, "w-fresh");
    pub_node
        .seed_and_checkpoint_all_shards(&cluster, "w-fresh")
        .await;
    let disabled_node = cluster.open_node(false, "w-fresh");
    let pub0 = NativeApi::new(pub_node.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    let key = (0..2000)
        .map(|i| format!("cross-post-mark-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    let mut meta = BTreeMap::new();
    meta.insert("tag".into(), serde_json::json!("cross_post_mark"));
    let doc = Document {
        key: key.clone(),
        vector: vec![0.5, 0.5, 0.0, 0.0],
        metadata: meta,
        text: None,
    };

    let pause = super::mutations::FreshnessPostMarkPause::new();
    let pause_writer = pause.clone();
    let writer_api = disabled_node.api.clone();
    let principal_w = cluster.principal.clone();
    let record_w = cluster.record.clone();
    let writer_task = tokio::spawn(super::mutations::FRESHNESS_POST_MARK_HOOK.scope(
        pause_writer,
        async move {
            super::write_mutations_sharded(
                &writer_api,
                &principal_w,
                &record_w,
                "cross-post-mark-mut",
                vec![Mutation::Upsert { document: doc }],
                false,
                true,
            )
            .await
        },
    ));

    tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
        .await
        .expect("disabled writer paused after active mark");

    // Separate ObjectMetadata/Engine/Api process publishes a clean head while writer is paused.
    let pub1 = NativeApi::new(pub_node.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub1.active_shards, 0);

    pause.release();
    writer_task
        .await
        .unwrap()
        .expect("disabled writer must re-mark active after writer resolve and commit");

    let binding = Api::freshness_binding_for_record(&cluster.record);
    let blobs = cluster.blobs.as_ref();
    let (head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
        .await
        .unwrap()
        .expect("head exists");
    assert!(
        head.epoch > pub1.epoch,
        "disabled writer must advance head past intervening clean publish ({} > {})",
        head.epoch,
        pub1.epoch
    );
    assert!(!head.publish_fencing);
    let bitmap = load_freshness_bitmap(blobs, &binding, head.epoch, &head.bitmap_ref)
        .await
        .unwrap();
    assert_eq!(
        bitmap.active_writer_mask().count_ones(),
        4,
        "all shards must be active after resumed disabled write"
    );

    let reader_node = cluster.open_node(true, "r-cross-post-mark");
    let resp = NativeApi::new(reader_node.api)
        .query_with_options(
            &cluster.principal,
            NativeQueryRequest {
                namespace: cluster.ns_ref,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.5, 0.5, 0.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("cross_post_mark"),
                }),
                fusion: crate::text::FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(
        resp.hits.iter().any(|h| h.key == key),
        "cold reader must observe doc written after concurrent clean publish"
    );
}

#[tokio::test]
async fn disabled_writer_paused_before_apply_is_fenced_by_concurrent_publish() {
    use crate::api::native::NativeApi;
    use crate::checkpoint::snapshot_freshness::{load_freshness_bitmap, load_freshness_head};
    use crate::model::Document;

    let cluster = ObjectFreshnessCluster::new("fresh-cross-pre-apply", 4).await;
    let pub_node = cluster.open_node(true, "w-fresh");
    pub_node
        .seed_and_checkpoint_all_shards(&cluster, "w-fresh")
        .await;
    let disabled_node = cluster.open_node(false, "w-fresh");
    let pub0 = NativeApi::new(pub_node.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    let key = (0..2000)
        .map(|i| format!("cross-pre-apply-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    let doc = Document {
        key,
        vector: vec![0.5, 0.5, 0.0, 0.0],
        metadata: BTreeMap::new(),
        text: None,
    };

    let pause = super::mutations::FreshnessPostMarkPause::new();
    let pause_writer = pause.clone();
    let writer_api = disabled_node.api.clone();
    let principal_w = cluster.principal.clone();
    let record_w = cluster.record.clone();
    let writer_task = tokio::spawn(super::mutations::FRESHNESS_PRE_APPLY_HOOK.scope(
        pause_writer,
        async move {
            super::write_mutations_sharded(
                &writer_api,
                &principal_w,
                &record_w,
                "cross-pre-apply-mut",
                vec![Mutation::Upsert { document: doc }],
                false,
                true,
            )
            .await
        },
    ));

    tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
        .await
        .expect("disabled writer paused before apply");

    // Superseded publisher whose local writer attempt was displaced by disabled_node
    // must fail closed with Error::Fenced rather than publishing over the newer writer.
    let stale_pub_err = NativeApi::new(pub_node.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .expect_err("superseded publisher must fail closed with Error::Fenced");
    assert!(
        matches!(stale_pub_err, Error::Fenced),
        "expected Error::Fenced from superseded publisher, got {stale_pub_err:?}"
    );

    // Fresh publisher process taking over writer_owner claims epoch + 1, fencing
    // the paused disabled writer's token before publishing a clean head.
    let pub_node2 = cluster.open_node(true, "w-fresh");
    let pub1 = NativeApi::new(pub_node2.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub1.active_shards, 0);

    pause.release();
    let write_err = writer_task
        .await
        .unwrap()
        .expect_err("paused disabled writer must be fenced after concurrent publish");
    assert!(
        matches!(write_err.error.as_ref(), Error::Fenced),
        "expected Error::Fenced, got {:?}",
        write_err.error
    );

    let binding = Api::freshness_binding_for_record(&cluster.record);
    let blobs = cluster.blobs.as_ref();
    let (head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
        .await
        .unwrap()
        .expect("head exists");
    assert_eq!(head.epoch, pub1.epoch);
    assert!(!head.publish_fencing);
    let bitmap = load_freshness_bitmap(blobs, &binding, head.epoch, &head.bitmap_ref)
        .await
        .unwrap();
    assert_eq!(
        bitmap.active_writer_mask().count_ones(),
        0,
        "clean head must remain clean when fenced write was rejected"
    );
}

#[tokio::test]
async fn publish_paused_before_cas_conflicts_with_concurrent_cross_instance_writes() {
    use crate::api::native::{NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest};
    use crate::checkpoint::snapshot_freshness::{
        cas_mark_all_shards_active, load_freshness_bitmap, load_freshness_head,
    };
    use crate::engine::ReadConsistency;
    use crate::model::Document;
    use crate::query::Filter;

    for (scenario, writer_enabled) in [
        ("disabled_writer_all_active", false),
        ("enabled_writer_all_active", true),
    ] {
        let cluster = ObjectFreshnessCluster::new(&format!("fresh-pub-cas-{scenario}"), 4).await;
        let pub_node = cluster.open_node(true, "w-fresh");
        pub_node
            .seed_and_checkpoint_all_shards(&cluster, "w-fresh")
            .await;
        let writer_node = cluster.open_node(writer_enabled, "w-fresh");
        let pub0 = NativeApi::new(pub_node.api.clone())
            .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
            .await
            .unwrap();
        assert_eq!(pub0.active_shards, 0, "{scenario}: initial head clean");

        // Mark all shards active so the concurrent writer would take the 0-PUT fast path
        // without publish_fencing = true.
        let binding = Api::freshness_binding_for_record(&cluster.record);
        let blobs = cluster.blobs.as_ref();
        cas_mark_all_shards_active(blobs, &binding.tenant, &binding.logical_index, 1_500)
            .await
            .unwrap();

        let pause = super::mutations::FreshnessPostMarkPause::new();
        let pause_pub = pause.clone();
        let pub_api_task = pub_node.api.clone();
        let principal_p = cluster.principal.clone();
        let ns_p = cluster.ns_ref.clone();
        let pub_task = tokio::spawn(super::mutations::FRESHNESS_PUBLISH_PRE_CAS_HOOK.scope(
            pause_pub,
            async move {
                NativeApi::new(pub_api_task)
                    .publish_freshness_authority(&principal_p, &ns_p)
                    .await
            },
        ));

        tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
            .await
            .expect("publish paused before final CAS");

        let (fenced_head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("fenced head exists");
        assert!(
            fenced_head.publish_fencing,
            "{scenario}: publish must set publish_fencing before writer resolve and sample"
        );

        let tag = format!("pub_cas_{scenario}");
        let key = (0..2000)
            .map(|i| format!("pub-cas-{scenario}-{i}"))
            .find(|k| s3v_format::shard_for_key(k, 4) == 2)
            .expect("key hashing to shard 2");
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!(tag));
        let doc = Document {
            key: key.clone(),
            vector: vec![0.5, 0.5, 0.0, 0.0],
            metadata: meta,
            text: None,
        };
        super::write_mutations_sharded(
            &writer_node.api,
            &cluster.principal,
            &cluster.record,
            &format!("pub-cas-mut-{scenario}"),
            vec![Mutation::Upsert { document: doc }],
            false,
            true,
        )
        .await
        .expect("concurrent cross-process write must advance fenced head and commit");

        pause.release();
        let pub_err = pub_task
            .await
            .unwrap()
            .expect_err("publish must conflict with concurrent write during publish_fencing");
        assert!(
            matches!(pub_err, Error::GenerationConflict),
            "{scenario}: expected GenerationConflict, got {pub_err:?}"
        );

        let (final_head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("final head exists");
        assert!(
            !final_head.publish_fencing,
            "{scenario}: write must clear publish_fencing"
        );
        let final_bitmap =
            load_freshness_bitmap(blobs, &binding, final_head.epoch, &final_head.bitmap_ref)
                .await
                .unwrap();
        assert!(
            final_bitmap.active_writer_mask().contains(2),
            "{scenario}: shard 2 must remain active after conflicted publish"
        );

        let reader_node = cluster.open_node(true, "r-pub-cas");
        let resp = NativeApi::new(reader_node.api)
            .query_with_options(
                &cluster.principal,
                NativeQueryRequest {
                    namespace: cluster.ns_ref,
                    mode: NativeQueryMode::Vector,
                    vector: Some(vec![0.5, 0.5, 0.0, 0.0]),
                    text_query: None,
                    top_k: 4,
                    filter: Some(Filter::Eq {
                        field: "tag".into(),
                        value: serde_json::json!(tag),
                    }),
                    fusion: crate::text::FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: false,
                },
                NativeQueryOptions {
                    consistency: ReadConsistency::Eventual {
                        max_staleness_ms: 5_000,
                    },
                    ..NativeQueryOptions::default()
                },
            )
            .await
            .unwrap();
        assert!(
            resp.hits.iter().any(|h| h.key == key),
            "{scenario}: cold reader must observe doc written during fenced publish"
        );
    }
}

#[tokio::test]
async fn repeated_freshness_publish_does_not_consume_writer_claims() {
    use crate::api::native::NativeApi;
    use crate::checkpoint::snapshot_freshness::cas_mark_shards_active;
    use crate::metadata::Metadata;
    use crate::model::Document;

    let cluster = ObjectFreshnessCluster::new("fresh-no-claim-burn", 4).await;
    let node = cluster.open_node(true, "w-steady");
    node.seed_and_checkpoint_all_shards(&cluster, "w-steady")
        .await;
    let shard_ids = cluster.record.effective_shards();
    let shard2_id = shard_ids[2].clone();
    let binding = Api::freshness_binding_for_record(&cluster.record);
    let incarnation = Api::freshness_incarnation_for_record(&cluster.record);
    let blobs = cluster.blobs.as_ref();

    let key = (0..2000)
        .map(|i| format!("claim-check-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    super::write_mutations_sharded(
        &node.api,
        &cluster.principal,
        &cluster.record,
        "claim-init-mut",
        vec![Mutation::Upsert {
            document: Document {
                key,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();
    let initial_tok = node
        .metadata
        .ensure_api_writer(&shard2_id, "w-steady")
        .await
        .unwrap();
    let snap2 = node.metadata.snapshot(&shard2_id).await.unwrap();
    let gen2 = snap2.manifest.as_ref().map_or(0, |m| m.generation);
    node.engine
        .checkpoint(&cluster.principal, &shard2_id, &initial_tok, gen2)
        .await
        .unwrap();

    for cycle in 0..20u64 {
        let _ = cas_mark_shards_active(blobs, &binding, &incarnation, &[2], 2_000 + cycle * 10)
            .await
            .unwrap();
        let pub_res = NativeApi::new(node.api.clone())
            .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
            .await
            .unwrap();
        assert_eq!(
            pub_res.active_shards, 0,
            "cycle {cycle}: shard 2 must publish clean"
        );
        let (current_tok, _) = node
            .metadata
            .publication_writer_schema(&shard2_id, "w-steady", None)
            .await
            .unwrap()
            .expect("writer remains reusable without claiming");
        assert_eq!(
            current_tok.epoch, initial_tok.epoch,
            "cycle {cycle}: freshness publish must not consume writer claim epochs"
        );
    }

    let key2 = (0..2000)
        .map(|i| format!("claim-after-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("second key hashing to shard 2");
    super::write_mutations_sharded(
        &node.api,
        &cluster.principal,
        &cluster.record,
        "claim-after-mut",
        vec![Mutation::Upsert {
            document: Document {
                key: key2,
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn assigned_predecessor_writer_survives_freshness_publish_under_unchanged_route() {
    use crate::api::native::NativeApi;
    use crate::api::writer_routes::{
        PlacementAssignment, PlacementSnapshot, PlacementSource, PlacementUpdate, RouteAuthority,
        WriterRoutes,
    };
    use crate::checkpoint::snapshot_freshness::cas_mark_shards_active;
    use crate::metadata::Metadata;
    use crate::model::Document;

    struct StaticPlacementSource {
        snapshot: PlacementSnapshot,
    }

    #[async_trait::async_trait]
    impl PlacementSource for StaticPlacementSource {
        async fn snapshot(&self) -> crate::Result<PlacementUpdate> {
            Ok(PlacementUpdate::Snapshot(self.snapshot.clone()))
        }

        async fn next_update(&self) -> crate::Result<Option<PlacementUpdate>> {
            std::future::pending::<()>().await;
            Ok(None)
        }
    }

    let cluster = ObjectFreshnessCluster::new("fresh-predecessor-route", 4).await;
    let shard_ids = cluster.record.effective_shards();
    let shard2_id = shard_ids[2].clone();
    let seed_node = cluster.open_node(true, "prior-owner");
    seed_node
        .seed_and_checkpoint_all_shards(&cluster, "prior-owner")
        .await;
    let mut assignments = Vec::with_capacity(shard_ids.len());
    let mut shard2_prior_epoch = 0u64;
    for (idx, shard_id) in shard_ids.iter().enumerate() {
        let prior = seed_node
            .metadata
            .ensure_api_writer(shard_id, "prior-owner")
            .await
            .unwrap();
        if idx == 2 {
            shard2_prior_epoch = prior.epoch;
        }
        assignments.push(PlacementAssignment {
            id: shard_id.clone(),
            owner: "w-assigned".into(),
            endpoint: "http://127.0.0.1:8411".into(),
            paused: false,
            authority: RouteAuthority::Predecessor(prior),
        });
    }
    let source = StaticPlacementSource {
        snapshot: PlacementSnapshot {
            revision: 1,
            assignments,
            finish_groups: None,
        },
    };
    let routes = Arc::new(WriterRoutes::empty_with_mtls(4, None).unwrap());
    routes.sync_from(&source).await.unwrap();

    let node_meta = Arc::new(
        crate::metadata::object::ObjectMetadata::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
        )
        .unwrap(),
    );
    let node_cat = Arc::new(
        crate::catalog::ObjectCatalog::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
            node_meta.clone(),
        )
        .unwrap(),
    );
    let node_eng = Arc::new(Engine::new(node_meta.clone(), cluster.blobs.clone()));
    let node_api = Arc::new(
        Api::new(
            node_eng.clone(),
            node_cat,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-assigned".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true)
        .with_writer_routes(routes),
    );

    let key1 = (0..2000)
        .map(|i| format!("pred-route-1-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key1 hashing to shard 2");
    super::write_mutations_sharded(
        &node_api,
        &cluster.principal,
        &cluster.record,
        "pred-route-mut-1",
        vec![Mutation::Upsert {
            document: Document {
                key: key1,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();

    let (tok_after_write1, _) = node_meta
        .publication_writer_schema(&shard2_id, "w-assigned", None)
        .await
        .unwrap()
        .expect("assigned writer active after write 1");
    assert_eq!(tok_after_write1.epoch, shard2_prior_epoch + 1);

    let snap2 = node_meta.snapshot(&shard2_id).await.unwrap();
    let gen2 = snap2.manifest.as_ref().map_or(0, |m| m.generation);
    node_eng
        .checkpoint(&cluster.principal, &shard2_id, &tok_after_write1, gen2)
        .await
        .unwrap();

    let binding = Api::freshness_binding_for_record(&cluster.record);
    let incarnation = Api::freshness_incarnation_for_record(&cluster.record);
    let pub0 = NativeApi::new(node_api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    cas_mark_shards_active(cluster.blobs.as_ref(), &binding, &incarnation, &[2], 3_000)
        .await
        .unwrap();
    let pub1 = NativeApi::new(node_api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub1.active_shards, 0);

    // Second assigned write under the exact same unchanged route must succeed.
    let key2 = (0..2000)
        .map(|i| format!("pred-route-2-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key2 hashing to shard 2");
    super::write_mutations_sharded(
        &node_api,
        &cluster.principal,
        &cluster.record,
        "pred-route-mut-2",
        vec![Mutation::Upsert {
            document: Document {
                key: key2,
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();

    let (tok_after_write2, _) = node_meta
        .publication_writer_schema(&shard2_id, "w-assigned", None)
        .await
        .unwrap()
        .expect("assigned writer remains active after publish and write 2");
    assert_eq!(tok_after_write2.epoch, shard2_prior_epoch + 1);
}

#[tokio::test]
async fn separate_engines_sharing_object_metadata_serialize_publish_and_pre_apply_write() {
    use crate::api::native::{NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest};
    use crate::checkpoint::snapshot_freshness::{load_freshness_bitmap, load_freshness_head};
    use crate::engine::ReadConsistency;
    use crate::model::Document;
    use crate::query::Filter;

    let cluster = ObjectFreshnessCluster::new("fresh-shared-meta-two-eng", 4).await;
    let shared_meta = Arc::new(
        crate::metadata::object::ObjectMetadata::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
        )
        .unwrap(),
    );
    let shared_cat = Arc::new(
        crate::catalog::ObjectCatalog::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
            shared_meta.clone(),
        )
        .unwrap(),
    );
    let writer_engine = Arc::new(Engine::new(shared_meta.clone(), cluster.blobs.clone()));
    let pub_engine = Arc::new(Engine::new(shared_meta.clone(), cluster.blobs.clone()));
    let make_api = |engine: Arc<Engine>, enabled: bool| {
        Arc::new(
            Api::new(
                engine,
                shared_cat.clone(),
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-shared-meta".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(enabled),
        )
    };
    let pub_api = make_api(pub_engine, true);
    let disabled_api = make_api(writer_engine.clone(), false);

    // Seed and checkpoint all 4 shards through shared_meta.
    let seed_node = ObjectFreshnessNode {
        metadata: shared_meta,
        engine: writer_engine,
        api: disabled_api.clone(),
    };
    seed_node
        .seed_and_checkpoint_all_shards(&cluster, "w-shared-meta")
        .await;

    let pub0 = NativeApi::new(pub_api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    let key = (0..2000)
        .map(|i| format!("shared-meta-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    let mut meta = BTreeMap::new();
    meta.insert("tag".into(), serde_json::json!("shared_meta_tag"));
    let doc = Document {
        key: key.clone(),
        vector: vec![0.5, 0.5, 0.0, 0.0],
        metadata: meta,
        text: None,
    };

    let pause = super::mutations::FreshnessPostMarkPause::new();
    let pause_writer = pause.clone();
    let writer_api = disabled_api.clone();
    let principal_w = cluster.principal.clone();
    let record_w = cluster.record.clone();
    let writer_task = tokio::spawn(super::mutations::FRESHNESS_PRE_APPLY_HOOK.scope(
        pause_writer,
        async move {
            super::write_mutations_sharded(
                &writer_api,
                &principal_w,
                &record_w,
                "shared-meta-mut",
                vec![Mutation::Upsert { document: doc }],
                false,
                true,
            )
            .await
        },
    ));

    tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
        .await
        .expect("disabled writer paused before apply");

    // Publisher on a DIFFERENT Engine sharing the same ObjectMetadata must share the exact
    // metadata-scoped freshness_write_fence and reject try_write while the pre-apply writer holds it.
    let pub_fence = pub_api
        .freshness_write_fence(
            &cluster.record.id.tenant,
            &cluster.record.bucket,
            &cluster.record.name,
        )
        .expect("shared metadata provides freshness write fence");
    assert!(
        pub_fence.try_write().is_err(),
        "publisher fence must reject try_write while pre-apply writer on separate Engine holds read guard"
    );
    drop(pub_fence);

    let pub_api_task = pub_api.clone();
    let principal_p = cluster.principal.clone();
    let ns_p = cluster.ns_ref.clone();
    let pub_task = tokio::spawn(async move {
        NativeApi::new(pub_api_task)
            .publish_freshness_authority(&principal_p, &ns_p)
            .await
    });
    tokio::task::yield_now().await;
    assert!(
        !pub_task.is_finished(),
        "publisher on separate Engine sharing ObjectMetadata must wait for pre-apply writer"
    );

    pause.release();
    writer_task.await.unwrap().unwrap();
    let pub1 = pub_task.await.unwrap().unwrap();
    assert!(
        pub1.active_shards >= 1,
        "publisher must observe uncompacted WAL on shard 2 after writer finishes"
    );

    let binding = Api::freshness_binding_for_record(&cluster.record);
    let blobs = cluster.blobs.as_ref();
    let (head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
        .await
        .unwrap()
        .expect("head exists");
    let bitmap = load_freshness_bitmap(blobs, &binding, head.epoch, &head.bitmap_ref)
        .await
        .unwrap();
    assert!(
        bitmap.active_writer_mask().contains(2),
        "shard 2 must remain active in published bitmap"
    );

    let reader_node = cluster.open_node(true, "r-shared-meta");
    let resp = NativeApi::new(reader_node.api)
        .query_with_options(
            &cluster.principal,
            NativeQueryRequest {
                namespace: cluster.ns_ref,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.5, 0.5, 0.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("shared_meta_tag"),
                }),
                fusion: crate::text::FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(
        resp.hits.iter().any(|h| h.key == key),
        "cold reader must observe doc written on shared-metadata Engine"
    );
}

#[tokio::test]
async fn custom_metadata_wrapper_without_freshness_fence_fails_closed() {
    use crate::api::native::NativeApi;
    use crate::checkpoint::snapshot_freshness::load_freshness_head;
    use crate::model::Document;

    struct UnfencedDelegatingMetadata {
        inner: Arc<crate::metadata::object::ObjectMetadata>,
    }

    #[async_trait::async_trait]
    impl crate::metadata::Metadata for UnfencedDelegatingMetadata {
        async fn create_index(
            &self,
            id: &IndexId,
            schema: &crate::model::IndexSchema,
        ) -> Result<()> {
            self.inner.create_index(id, schema).await
        }

        async fn schema(&self, id: &IndexId) -> Result<crate::model::IndexSchema> {
            self.inner.schema(id).await
        }

        async fn claim_writer(
            &self,
            id: &IndexId,
            owner: &str,
        ) -> Result<crate::model::WriterToken> {
            self.inner.claim_writer(id, owner).await
        }

        async fn ensure_api_writer(
            &self,
            id: &IndexId,
            owner: &str,
        ) -> Result<crate::model::WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }

        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &crate::model::WriterToken,
            successor: &str,
        ) -> Result<crate::model::WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }

        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<crate::model::CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }

        async fn commit(
            &self,
            request: crate::metadata::CommitRequest<'_>,
        ) -> Result<crate::model::CommitToken> {
            self.inner.commit(request).await
        }

        async fn snapshot(&self, id: &IndexId) -> Result<crate::model::Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    let cluster = ObjectFreshnessCluster::new("fresh-unfenced-wrapper", 4).await;
    let inner_meta = Arc::new(
        crate::metadata::object::ObjectMetadata::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
        )
        .unwrap(),
    );
    let catalog = Arc::new(
        crate::catalog::ObjectCatalog::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
            inner_meta.clone(),
        )
        .unwrap(),
    );
    let wrapped_meta: Arc<dyn crate::metadata::Metadata> =
        Arc::new(UnfencedDelegatingMetadata { inner: inner_meta });
    let engine = Arc::new(Engine::new(wrapped_meta, cluster.blobs.clone()));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-unfenced".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );

    // 1. publish_freshness_authority fails closed with Error::Unsupported and creates no head.
    let pub_err = NativeApi::new(api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .expect_err("unfenced metadata wrapper must fail closed on publish");
    assert!(
        matches!(pub_err, Error::Unsupported(_)),
        "expected Error::Unsupported on publish, got {pub_err:?}"
    );
    let binding = Api::freshness_binding_for_record(&cluster.record);
    assert!(
        load_freshness_head(
            cluster.blobs.as_ref(),
            &binding.tenant,
            &binding.logical_index
        )
        .await
        .unwrap()
        .is_none(),
        "rejected publish must not create a FreshnessHead"
    );

    // 2. Sharded write also fails closed with Error::Unsupported before mutating any shard.
    let key = (0..2000)
        .map(|i| format!("unfenced-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    let write_err = super::write_mutations_sharded(
        &api,
        &cluster.principal,
        &cluster.record,
        "unfenced-mut",
        vec![Mutation::Upsert {
            document: Document {
                key,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .expect_err("unfenced metadata wrapper must fail closed on sharded write");
    assert!(
        matches!(write_err.error.as_ref(), Error::Unsupported(_)),
        "expected Error::Unsupported on write, got {:?}",
        write_err.error
    );
    let shard2_id = cluster.record.effective_shards()[2].clone();
    use crate::metadata::Metadata;
    let snap = crate::metadata::object::ObjectMetadata::new(
        cluster.store.clone(),
        &cluster.bucket_prefix,
        None,
    )
    .unwrap()
    .snapshot(&shard2_id)
    .await
    .unwrap();
    assert_eq!(snap.cursor, 0, "rejected write must not mutate shard 2");
}

#[tokio::test]
async fn queued_write_holds_freshness_guard_across_caller_drop_and_publish_checks_engine_capacity()
{
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi};
    use crate::checkpoint::snapshot_freshness::load_freshness_head;

    // 1. Freshness guard held inside a queued group_commit::Write blocks exclusive publish lock
    //    even after the submitting caller drops its handle.
    let fx = setup_auto_gd_fixture("fresh-c1-queue-m5", 32).await;
    let api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(true),
    );
    let fence = api
        .freshness_write_fence(&fx.record.id.tenant, &fx.record.bucket, &fx.record.name)
        .unwrap();
    let guard = Arc::new(fence.clone().read_owned().await);
    let queued = crate::api::group_commit::Write {
        _rebalance_guard: None,
        _freshness_guard: Some(Arc::clone(&guard)),
        freshness_fence: None,
        min_fence_epoch: None,
        _route_permit: None,
        predecessor: None,
        id: "queued-guard-test".into(),
        mutations: Vec::new(),
        arrived: std::time::Instant::now(),
        put_bytes: Some(1),
        fresh_server_id: false,
    };
    drop(guard); // Caller released its clone; queued Write still owns the read guard.
    assert!(
        fence.try_write().is_err(),
        "exclusive freshness publish lock must stay blocked while queued write owns guard"
    );
    drop(queued); // Publisher completes durable write and drops Write.
    assert!(
        fence.try_write().is_ok(),
        "exclusive freshness publish lock must succeed once queued write drops guard"
    );

    // 2. Engine permit exhaustion rejects publish_freshness_authority BEFORE creating a head.
    let mut held_permits = Vec::new();
    for _ in 0..fx.writer_engine.max_operations() {
        held_permits.push(fx.writer_engine.admit_operation().unwrap());
    }
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    let err = NativeApi::new(api)
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Capacity(_)),
        "expected Capacity error under exhausted engine permits, got {err:?}"
    );
    assert!(
        load_freshness_head(
            fx.writer_engine.blob_store(),
            &fx.record.id.tenant,
            &fx.record.id.index,
        )
        .await
        .unwrap()
        .is_none(),
        "rejected publish must not create a durable FreshnessHead"
    );
    drop(held_permits);
}

#[tokio::test]
async fn concurrent_writers_recover_lagging_freshness_authority_without_spurious_fencing() {
    use super::mutations::{
        FRESHNESS_BEFORE_RECOVERY_HOOK, FreshnessPostMarkPause, FreshnessRecoveryHook,
        FreshnessRecoveryOutcome, recover_lagging_freshness_authority,
    };
    use crate::api::ApiConfig;
    use crate::checkpoint::snapshot_freshness::{
        load_freshness_bitmap, load_freshness_head, publish_initial_freshness_authority,
    };
    use crate::model::{Document, Mutation};
    use s3v_format::{ShardRouting, VirtualPartitionMap};

    let shard_count = 32usize;
    let map_v1 = VirtualPartitionMap::uniform(shard_count, 64, ShardRouting::HashTag).unwrap();
    let map_v2 = VirtualPartitionMap::from_parts(
        2,
        shard_count,
        shard_count,
        ShardRouting::HashTag,
        map_v1.owners().to_vec(),
    )
    .unwrap();
    let map_v3 = VirtualPartitionMap::from_parts(
        3,
        shard_count,
        shard_count,
        ShardRouting::HashTag,
        map_v1.owners().to_vec(),
    )
    .unwrap();
    let key_s3 = (0..2000)
        .map(|i| format!("concurrent-rec-a-{i}"))
        .find(|k| map_v2.shard_for_key(k) == 3)
        .expect("key for shard 3");
    let key_s9 = (0..2000)
        .map(|i| format!("concurrent-rec-b-{i}"))
        .find(|k| map_v2.shard_for_key(k) == 9)
        .expect("key for shard 9");

    // Helper to build a clean v1 head behind a v2 catalog record.
    let setup_lagging_case = |tenant: &'static str| {
        let map_v1 = map_v1.clone();
        let map_v2 = map_v2.clone();
        async move {
            let fx = setup_auto_gd_fixture(tenant, shard_count).await;
            let mut record_v1 = fx.record.clone();
            record_v1.virtual_partition_map = Some(map_v1);
            let mut record_v2 = fx.record.clone();
            record_v2.virtual_partition_map = Some(map_v2);
            let binding_v1 = Api::freshness_binding_for_record(&record_v1);
            let incarnation = Api::freshness_incarnation_for_record(&record_v1);
            let api = Arc::new(
                Api::new(
                    fx.writer_engine.clone(),
                    fx.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "w-auto-gd".into(),
                    },
                )
                .unwrap()
                .with_freshness_authority_enabled(true),
            );
            (fx, api, record_v1, record_v2, binding_v1, incarnation)
        }
    };

    // 1. Sequential interleaving: Writer B hits Error::Fenced, pauses before recovery,
    //    Writer A transitions v1 -> v2 and commits, then Writer B resumes, observes
    //    AlreadyCurrent, retries active marking, and also commits.
    {
        let (fx, api, _record_v1, record_v2, binding_v1, incarnation) =
            setup_lagging_case("fresh-rec-pause").await;
        let blobs = fx.writer_engine.blob_store();
        publish_initial_freshness_authority(
            blobs,
            &binding_v1,
            &incarnation,
            &vec![(0u64, 0u64, false); shard_count],
            1_000,
        )
        .await
        .unwrap();

        let pause = FreshnessPostMarkPause::new();
        let pause_b = pause.clone();
        let api_b = api.clone();
        let principal_b = fx.principal.clone();
        let record_b = record_v2.clone();
        let key_b = key_s9.clone();
        let writer_b = tokio::spawn(FRESHNESS_BEFORE_RECOVERY_HOOK.scope(
            FreshnessRecoveryHook::Pause(pause_b),
            async move {
                super::write_mutations_sharded(
                    &api_b,
                    &principal_b,
                    &record_b,
                    "rec-pause-b",
                    vec![Mutation::Upsert {
                        document: Document {
                            key: key_b,
                            vector: vec![0.0, 0.0, 0.0, 1.0],
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                    false,
                    true,
                )
                .await
            },
        ));

        tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
            .await
            .expect("writer B paused after initial Error::Fenced");

        // Writer A transitions v1 -> v2 and commits while Writer B is paused before recovery.
        super::write_mutations_sharded(
            &api,
            &fx.principal,
            &record_v2,
            "rec-pause-a",
            vec![Mutation::Upsert {
                document: Document {
                    key: key_s3.clone(),
                    vector: vec![0.0, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
            false,
            true,
        )
        .await
        .unwrap();

        let binding_v2 = Api::freshness_binding_for_record(&record_v2);
        let (head_after_a, _) =
            load_freshness_head(blobs, &binding_v2.tenant, &binding_v2.logical_index)
                .await
                .unwrap()
                .expect("head exists after writer A");
        assert_eq!(head_after_a.binding, binding_v2);

        pause.release();
        writer_b
            .await
            .unwrap()
            .expect("writer B must succeed after AlreadyCurrent recovery");

        let (head_final, _) =
            load_freshness_head(blobs, &binding_v2.tenant, &binding_v2.logical_index)
                .await
                .unwrap()
                .expect("head exists after both writers");
        let bm =
            load_freshness_bitmap(blobs, &binding_v2, head_final.epoch, &head_final.bitmap_ref)
                .await
                .unwrap();
        assert!(bm.active_writer_mask().contains(3));
        assert!(bm.active_writer_mask().contains(9));
        let shard3 = &record_v2.effective_shards()[3];
        let shard9 = &record_v2.effective_shards()[9];
        assert!(
            fx.writer_engine
                .search_documents(&fx.principal, shard3, &[0.0, 0.0, 1.0, 0.0], 4, None)
                .await
                .unwrap()
                .1
                .contains_key(&key_s3)
        );
        assert!(
            fx.writer_engine
                .search_documents(&fx.principal, shard9, &[0.0, 0.0, 0.0, 1.0], 4, None)
                .await
                .unwrap()
                .1
                .contains_key(&key_s9)
        );
    }

    // 2. Simultaneous barrier race: both writers hit Error::Fenced on v1, synchronize
    //    at the barrier before recovery, race into recovery, and both succeed.
    {
        let (fx, api, _record_v1, record_v2, binding_v1, incarnation) =
            setup_lagging_case("fresh-rec-barrier").await;
        let blobs = fx.writer_engine.blob_store();
        publish_initial_freshness_authority(
            blobs,
            &binding_v1,
            &incarnation,
            &vec![(0u64, 0u64, false); shard_count],
            1_000,
        )
        .await
        .unwrap();

        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let spawn_writer = |write_id: &'static str, key: String, vector: Vec<f32>| {
            let api = api.clone();
            let principal = fx.principal.clone();
            let record = record_v2.clone();
            let barrier = barrier.clone();
            tokio::spawn(FRESHNESS_BEFORE_RECOVERY_HOOK.scope(
                FreshnessRecoveryHook::Barrier(barrier),
                async move {
                    super::write_mutations_sharded(
                        &api,
                        &principal,
                        &record,
                        write_id,
                        vec![Mutation::Upsert {
                            document: Document {
                                key,
                                vector,
                                metadata: BTreeMap::new(),
                                text: None,
                            },
                        }],
                        false,
                        true,
                    )
                    .await
                },
            ))
        };

        let wa = spawn_writer("rec-bar-a", key_s3.clone(), vec![1.0, 0.0, 0.0, 0.0]);
        let wb = spawn_writer("rec-bar-b", key_s9.clone(), vec![0.0, 1.0, 0.0, 0.0]);
        let (ra, rb) =
            tokio::time::timeout(Duration::from_secs(10), async { tokio::join!(wa, wb) })
                .await
                .expect("barrier recovery writers finished");
        ra.unwrap().expect("barrier writer A must succeed");
        rb.unwrap().expect("barrier writer B must succeed");

        let binding_v2 = Api::freshness_binding_for_record(&record_v2);
        let (head_final, _) =
            load_freshness_head(blobs, &binding_v2.tenant, &binding_v2.logical_index)
                .await
                .unwrap()
                .expect("head exists");
        assert_eq!(head_final.binding, binding_v2);
        let bm =
            load_freshness_bitmap(blobs, &binding_v2, head_final.epoch, &head_final.bitmap_ref)
                .await
                .unwrap();
        assert_eq!(bm.active_writer_mask().count_ones(), shard_count);
    }

    // 3. Fail-closed contract checks on recover_lagging_freshness_authority.
    {
        let (fx, _api, record_v1, record_v2, binding_v1, incarnation) =
            setup_lagging_case("fresh-rec-fenced").await;
        let blobs = fx.writer_engine.blob_store();
        assert_eq!(
            recover_lagging_freshness_authority(blobs, &record_v2, 1_100)
                .await
                .unwrap(),
            FreshnessRecoveryOutcome::NoHead
        );
        assert!(!FreshnessRecoveryOutcome::NoHead.should_retry_active_mark());

        // Head at v3 -> record at v2 is a version regression (must fail closed).
        let mut record_v3 = fx.record.clone();
        record_v3.virtual_partition_map = Some(map_v3);
        let binding_v3 = Api::freshness_binding_for_record(&record_v3);
        publish_initial_freshness_authority(
            blobs,
            &binding_v3,
            &incarnation,
            &vec![(0u64, 0u64, false); shard_count],
            1_000,
        )
        .await
        .unwrap();
        assert!(matches!(
            recover_lagging_freshness_authority(blobs, &record_v2, 1_200).await,
            Err(Error::Fenced)
        ));

        // Same version v3 with mismatched shard_count/map_hash must fail closed.
        let mut bad_same_ver = record_v3.clone();
        bad_same_ver.virtual_partition_map = Some(
            VirtualPartitionMap::from_parts(3, shard_count, shard_count, ShardRouting::HashTag, {
                let mut owners = record_v3
                    .virtual_partition_map
                    .as_ref()
                    .unwrap()
                    .owners()
                    .to_vec();
                owners.swap(0, 1);
                owners
            })
            .unwrap(),
        );
        assert!(matches!(
            recover_lagging_freshness_authority(blobs, &bad_same_ver, 1_250).await,
            Err(Error::Fenced)
        ));

        // Incarnation mismatch must fail closed.
        let mut other_inc = fx.record.clone();
        other_inc.virtual_partition_map = record_v1.virtual_partition_map.clone();
        other_inc.created_at_ms = other_inc.created_at_ms.saturating_add(1);
        assert!(matches!(
            recover_lagging_freshness_authority(blobs, &other_inc, 1_300).await,
            Err(Error::Fenced)
        ));
        let _ = binding_v1;
    }
}

#[tokio::test]
async fn encrypted_freshness_authority_publish_write_and_post_ttl_read_roundtrip() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::checkpoint::snapshot_freshness::{
        gc_unreferenced_freshness_bitmaps, load_freshness_bitmap, load_freshness_head,
    };
    use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
    use crate::engine::ReadConsistency;
    use crate::model::{Document, IndexSchema, Metric, Mutation};
    use crate::query::Filter;
    use s3v_catalog::Catalog;

    let shard_count = 32usize;
    let tenant = "fresh-encrypted-e2e";
    let inner = Arc::new(object_store::memory::InMemory::new());
    let counter = Arc::new(GdGetCountStore::new(inner));
    let keys =
        LocalKeyManager::new(tenant.into(), "kek-v1".into(), SecretKey::new([42u8; 32])).unwrap();
    let codec = Arc::new(EnvelopeCodec::with_cpu_budget(
        Arc::new(keys),
        Arc::new(tokio::sync::Semaphore::new(16)),
    ));
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(counter.clone(), 64, Duration::from_secs(5))
            .unwrap()
            .with_encryption(codec.clone())
            .with_conditional_blobs(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let reader_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );

    let principal = Principal::local(tenant.into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "enc-idx",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    for (i, shard_id) in shards.iter().enumerate() {
        writer_engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = writer_engine
            .claim_writer(&principal, shard_id, "w-enc")
            .await
            .unwrap();
        let mut docs = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for d in 0..s3v_index::MIN_RECORDS {
            let mut meta = BTreeMap::new();
            meta.insert(
                "tag".into(),
                serde_json::json!(if i == 0 { "s0" } else { "other" }),
            );
            docs.push(Mutation::Upsert {
                document: Document {
                    key: format!("enc-s{i}-d{d}"),
                    vector: vec![1.0, (d % 11) as f32 * 0.01, 0.0, 0.0],
                    metadata: meta,
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in docs.chunks(256).enumerate() {
            writer_engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("seed-{i}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }

    let writer_api = Arc::new(
        Api::new(
            writer_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-enc".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "enc-idx".into(),
    };
    let pub0 = NativeApi::new(writer_api.clone())
        .publish_freshness_authority(&principal, &ns_ref)
        .await
        .expect("encrypted publish_freshness_authority must succeed");
    assert_eq!(pub0.shard_count, shard_count);
    assert_eq!(pub0.active_shards, 0);
    assert_eq!(pub0.clean_shards, shard_count);
    assert!(pub0.epoch >= 2);

    // Write under encryption to shard 5 and confirm encrypted head marks shard 5 active.
    let key5 = (0..2000)
        .map(|i| format!("enc-live-{i}"))
        .find(|k| s3v_format::shard_for_key(k, shard_count) == 5)
        .expect("key hashing to shard 5");
    let mut new_meta = BTreeMap::new();
    new_meta.insert("tag".into(), serde_json::json!("enc_fresh_tag"));
    super::write_mutations_sharded(
        &writer_api,
        &principal,
        &record,
        "enc-write-5",
        vec![Mutation::Upsert {
            document: Document {
                key: key5.clone(),
                vector: vec![0.0, 0.0, 1.0, 0.0],
                metadata: new_meta,
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .expect("encrypted write_mutations_sharded must succeed");

    let binding = Api::freshness_binding_for_record(&record);
    let (head, _) = load_freshness_head(blobs.as_ref(), &binding.tenant, &binding.logical_index)
        .await
        .unwrap()
        .expect("encrypted head exists");
    let bitmap = load_freshness_bitmap(blobs.as_ref(), &binding, head.epoch, &head.bitmap_ref)
        .await
        .unwrap();
    assert!(bitmap.active_writer_mask().contains(5));
    assert!(!bitmap.active_writer_mask().contains(0));

    // Reader prewarms all 32 shards, populates GroupDirectory, expires TTL, and
    // proves the encrypted post-TTL query consumes the decrypted FreshnessHead +
    // ChangedShardBitmap instead of falling back.
    for shard_id in &shards {
        assert!(reader_engine.prewarm_index_from_storage(shard_id).await);
    }
    let reader_api = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "r-enc".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let reader_native = NativeApi::new(reader_api.clone());
    let _warm = reader_native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns_ref.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("enc_fresh_tag"),
                }),
                fusion: crate::text::FusionStrategy::default(),
                include_metadata: true,
                include_vector: false,
                include_text: false,
            },
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    let parse_metric_sum = |rendered: &str, prefix: &str| -> u64 {
        rendered
            .lines()
            .filter(|line| line.starts_with(prefix))
            .filter_map(|line| line.rsplit_once(' ')?.1.parse::<u64>().ok())
            .sum()
    };
    let parse_metric_line = |rendered: &str, exact_prefix: &str| -> u64 {
        rendered
            .lines()
            .filter(|line| line.starts_with(exact_prefix))
            .filter_map(|line| line.rsplit_once(' ')?.1.parse::<u64>().ok())
            .sum()
    };
    // Ensure a fresh proof TTL expiry forces a real encrypted head+bitmap refresh.
    reader_api
        .index_freshness_cache
        .invalidate_index(&record.id.tenant, &record.id.index);
    reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
    let before_metrics = reader_engine.metrics().render_prometheus_text().unwrap();
    let gets_before = parse_metric_sum(&before_metrics, "s3search_index_freshness_gets_total");
    let verified_before = parse_metric_line(
        &before_metrics,
        "s3search_index_freshness_shards_total{outcome=\"verified\"}",
    );
    let active_before = parse_metric_line(
        &before_metrics,
        "s3search_index_freshness_shards_total{outcome=\"active_writer\"}",
    );
    let post_ttl = reader_native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns_ref,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("enc_fresh_tag"),
                }),
                fusion: crate::text::FusionStrategy::default(),
                include_metadata: true,
                include_vector: false,
                include_text: false,
            },
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    let after_metrics = reader_engine.metrics().render_prometheus_text().unwrap();
    let gets_delta =
        parse_metric_sum(&after_metrics, "s3search_index_freshness_gets_total") - gets_before;
    let verified_delta = parse_metric_line(
        &after_metrics,
        "s3search_index_freshness_shards_total{outcome=\"verified\"}",
    ) - verified_before;
    let active_delta = parse_metric_line(
        &after_metrics,
        "s3search_index_freshness_shards_total{outcome=\"active_writer\"}",
    ) - active_before;
    assert_eq!(
        parse_metric_line(
            &after_metrics,
            "s3search_index_freshness_refresh_total{outcome=\"error\"}"
        ),
        0,
        "encrypted freshness refresh must have 0 errors"
    );
    assert_eq!(
        parse_metric_line(
            &after_metrics,
            "s3search_index_freshness_refresh_total{outcome=\"fallback\"}"
        ),
        0,
        "encrypted freshness refresh must have 0 fallbacks"
    );
    assert!(
        gets_delta >= 2,
        "expected encrypted post-TTL query to fetch head + bitmap, got delta={gets_delta}"
    );
    assert!(
        verified_delta >= 1 && active_delta >= 1,
        "expected encrypted proof to verify clean shards and observe active shard 5, got verified_delta={verified_delta} active_delta={active_delta}\nmetrics:\n{after_metrics}"
    );
    assert!(
        post_ttl.hits.iter().any(|h| h.key == key5),
        "encrypted post-TTL query must observe newly written key on active shard 5"
    );

    // Encrypted orphan bitmap GC pass succeeds cleanly.
    let gc = gc_unreferenced_freshness_bitmaps(
        blobs.as_ref(),
        &binding.tenant,
        &binding.logical_index,
        writer_api.now_ms(),
        crate::storage::ORPHAN_GRACE_MS,
        64,
    )
    .await
    .expect("encrypted gc_unreferenced_freshness_bitmaps must succeed");
    assert!(gc.skipped_live >= 1);
}

#[tokio::test]
async fn encrypted_rebalance_idempotency_receipt_create_replay_and_conflict() {
    use crate::api::ApiConfig;
    use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
    use crate::model::{Document, IndexSchema, Metric, Mutation};
    use crate::storage::BlobStore;
    use s3v_catalog::Catalog;
    use s3v_format::{ShardRouting, VirtualPartitionMap};

    let shard_count = 32usize;
    let tenant = "enc-receipt-tenant";
    let inner = Arc::new(object_store::memory::InMemory::new());
    let keys =
        LocalKeyManager::new(tenant.into(), "kek-v1".into(), SecretKey::new([77u8; 32])).unwrap();
    let codec = Arc::new(EnvelopeCodec::with_cpu_budget(
        Arc::new(keys),
        Arc::new(tokio::sync::Semaphore::new(16)),
    ));
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(inner, 64, Duration::from_secs(5))
            .unwrap()
            .with_encryption(codec)
            .with_conditional_blobs(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata,
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap(),
    );
    let principal = Principal::local(tenant.into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let mut record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "enc-rec-idx",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    for shard_id in record.effective_shards() {
        writer_engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
    }
    record.virtual_partition_map =
        Some(VirtualPartitionMap::uniform(shard_count, 64, ShardRouting::HashTag).unwrap());
    let api = Arc::new(
        Api::new(
            writer_engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-enc-rec".into(),
            },
        )
        .unwrap(),
    );

    let write_id = "enc-receipt-req-1";
    let muts = vec![Mutation::Upsert {
        document: Document {
            key: "enc-rec-doc-1".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect("encrypted receipt creation and completion must succeed");

    let receipt_key = format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    );
    let (raw, _) = blobs
        .read_cas_bytes(&receipt_key)
        .await
        .expect("encrypted receipt read must succeed")
        .expect("encrypted receipt must exist");
    let text = String::from_utf8(raw.to_vec()).unwrap();
    assert!(
        text.contains("\"completed\":true"),
        "expected completed encrypted receipt, got: {text}"
    );

    // Exact replay succeeds idempotently.
    super::write_mutations_sharded(&api, &principal, &record, write_id, muts, false, true)
        .await
        .expect("encrypted receipt replay must succeed");

    // Conflicting payload under the same write_id fails closed with IdempotencyConflict.
    let conflict_muts = vec![Mutation::Upsert {
        document: Document {
            key: "enc-rec-doc-1".into(),
            vector: vec![0.0, 1.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    let err = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        conflict_muts,
        false,
        true,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err.error.as_ref(), Error::IdempotencyConflict),
        "expected IdempotencyConflict on conflicting replay, got {err:?}"
    );
}

#[tokio::test]
async fn freshness_proof_propagates_through_filtered_expansion_without_shard_metadata_gets() {
    use crate::api::ApiConfig;
    use crate::api::native::{NativeQueryMode, NativeQueryRequest};
    use crate::checkpoint::{
        GlobalReadTreeManifest, LoadedGlobalReadTree,
        global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
    };
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use crate::query::Filter;
    use s3v_catalog::Catalog;
    use std::sync::atomic::AtomicUsize;

    const SHARD_COUNT: usize = 16;
    let counters = Arc::new(FreshnessTestCounters::default());
    let inner_store = Arc::new(object_store::memory::InMemory::new());
    let counting_store = Arc::new(FreshnessCountingStore {
        inner: inner_store,
        counters: counters.clone(),
    });
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(counting_store, 64, Duration::from_secs(5))
            .unwrap(),
    );
    let inner_meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let counting_meta = Arc::new(FreshnessCountingMetadata {
        inner: inner_meta.clone(),
        counters: counters.clone(),
    });
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(inner_meta.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            inner_meta.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let reader_engine = Arc::new(
        Engine::with_limits_and_metrics(
            counting_meta,
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );
    let principal = Principal::local("fresh-exp-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "fresh-exp-idx",
            &schema,
            Vec::new(),
            SHARD_COUNT,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let mut snaps = Vec::with_capacity(SHARD_COUNT);
    for (i, shard_id) in shards.iter().enumerate() {
        writer_engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = writer_engine
            .claim_writer(&principal, shard_id, "w-exp")
            .await
            .unwrap();
        let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for d in 0..s3v_index::MIN_RECORDS {
            let mut meta = BTreeMap::new();
            meta.insert("shard_id".into(), serde_json::json!(i as i64));
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("s{i}-doc-{d:04}"),
                    vector: vec![1.0, (d % 13) as f32 * 0.01, 0.0, 0.0],
                    metadata: meta,
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
            writer_engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("exp-req-{i}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
        snaps.push(inner_meta.snapshot(shard_id).await.unwrap());
    }

    let api = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-exp".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true)
        .with_global_tree_shard_probes(8),
    );
    for (i, snap) in snaps.iter().enumerate() {
        reader_engine.seed_cached_eventual_snapshot_for_test(&shards[i], snap.clone());
        assert!(reader_engine.prewarm_index_from_storage(&shards[i]).await);
    }
    reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    let native = crate::api::native::NativeApi::new(api.clone());
    let ns_ref = crate::api::native::NamespaceRef {
        namespace: "bucket".into(),
        index: "fresh-exp-idx".into(),
    };
    let pub_res = native
        .publish_freshness_authority(&principal, &ns_ref)
        .await
        .unwrap();
    assert_eq!(pub_res.clean_shards, SHARD_COUNT);
    assert_eq!(pub_res.active_shards, 0);

    let proof = api
        .refresh_index_freshness_proof(&record, 500)
        .await
        .expect("clean freshness proof must load");

    let centers: Vec<Vec<f64>> = (0..SHARD_COUNT)
        .map(|i| vec![if i < 8 { 1.0 } else { -1.0 }, 0.0, 0.0, 0.0])
        .collect();
    let tree = Arc::new(LoadedGlobalReadTree {
        manifest: GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: record.id.tenant.clone(),
            logical_index: record.id.index.clone(),
            shard_count: SHARD_COUNT,
            shard_ids: shards.clone(),
            l0_count: SHARD_COUNT,
            l0_centers: Vec::new(),
            coarse_shard_routing: (0..SHARD_COUNT).map(|i| vec![i]).collect(),
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            partition_map_version: None,
            partition_map_digest: None,
            created_at_ms: 1,
        },
        l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
        l0_centers: centers,
    });

    let all_eligible = || {
        let mut bits = s3v_format::ShardBitSet::new(SHARD_COUNT);
        let sparse: Vec<usize> = (0..SHARD_COUNT).collect();
        for &idx in &sparse {
            bits.insert(idx);
        }
        super::ShardFilterEligibility::from_cached_parts(
            Arc::new(bits),
            Arc::from(sparse.into_boxed_slice()),
            SHARD_COUNT,
            SHARD_COUNT,
            0,
        )
    };
    let initial_indices: Vec<usize> = (0..8).collect();
    let initial_snaps: BTreeMap<usize, Snapshot> = (0..8).map(|i| (i, snaps[i].clone())).collect();
    let make_req = |filter: Filter| NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(filter),
        fusion: crate::text::FusionStrategy::default(),
        include_vector: false,
        include_metadata: true,
        include_text: false,
    };

    // (1) Clean post-TTL expansion: zero-match forces expanding shards 8..16 with 0 metadata GETs.
    counters.reset();
    let collector = Arc::new(s3v_query::snapshot::explain::QueryExplainCollector::new());
    let hedge_budget = AtomicUsize::new(0);
    let (resp, _, _) = s3v_query::snapshot::explain::scope(
        Arc::clone(&collector),
        super::execute_native_vector_query_sharded_with_eligibility_and_budget(
            &api,
            &principal,
            &record,
            Some(initial_indices.clone()),
            Some(Arc::clone(&tree)),
            initial_snaps.clone(),
            ReadConsistency::Eventual {
                max_staleness_ms: 500,
            },
            0,
            Some(all_eligible()),
            Some(&proof),
            make_req(Filter::Eq {
                field: "shard_id".into(),
                value: serde_json::json!(-1),
            }),
            Vec::new(),
            0,
            &hedge_budget,
            tokio::time::Instant::now() + Duration::from_secs(10),
        ),
    )
    .await
    .unwrap();
    let explain = collector.finish();
    assert!(resp.hits.is_empty());
    assert!(explain.plan.expansion_rounds > 0, "expansion must execute");
    assert_eq!(explain.observed.initial_selected_shards, Some(8));
    assert_eq!(explain.observed.expansion_selected_shards, Some(8));
    assert_eq!(
        explain.observed.proof_verified_expansion_shards,
        Some(8),
        "all 8 expired clean expansion shards must verify via freshness proof"
    );
    assert_eq!(
        counters.snapshot_calls(),
        0,
        "proof-verified expansion shards must issue 0 ordinary snapshot metadata GETs"
    );

    // (2) Active/changed member in the expansion set (shard 12) MUST fall back authoritatively.
    let late_key = (0..1000)
        .map(|k| format!("exp-late-key-{k}"))
        .find(|k| s3v_format::shard_for_key(k, SHARD_COUNT) == 12)
        .expect("find key hashing to shard 12");
    let mut late_meta = BTreeMap::new();
    late_meta.insert("shard_id".into(), serde_json::json!(12_i64));
    late_meta.insert("tag".into(), serde_json::json!("late-s12"));
    super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        "exp-active-s12",
        vec![Mutation::Upsert {
            document: Document {
                key: late_key.clone(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: late_meta,
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();
    let binding = Api::freshness_binding_for_record(&record);
    let incarnation = Api::freshness_incarnation_for_record(&record);
    let (active_proof, _) = api
        .index_freshness_cache
        .get_or_refresh(blobs.as_ref(), &binding, &incarnation, Duration::ZERO)
        .await
        .unwrap()
        .expect("updated proof with active shard 12 must load");
    assert!(
        active_proof.bitmap.active_writer_mask().contains(12),
        "shard 12 must be marked active in updated freshness proof"
    );
    counters.reset();
    let collector2 = Arc::new(s3v_query::snapshot::explain::QueryExplainCollector::new());
    let (resp2, _, _) = s3v_query::snapshot::explain::scope(
        Arc::clone(&collector2),
        super::execute_native_vector_query_sharded_with_eligibility_and_budget(
            &api,
            &principal,
            &record,
            Some(initial_indices.clone()),
            Some(Arc::clone(&tree)),
            initial_snaps.clone(),
            ReadConsistency::Eventual {
                max_staleness_ms: 500,
            },
            0,
            Some(all_eligible()),
            Some(&active_proof),
            make_req(Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("late-s12"),
            }),
            Vec::new(),
            0,
            &hedge_budget,
            tokio::time::Instant::now() + Duration::from_secs(10),
        ),
    )
    .await
    .unwrap();
    let explain2 = collector2.finish();
    assert!(
        resp2.hits.iter().any(|h| h.key == late_key),
        "active shard in expansion set must return newly written doc {late_key}, got {:?}",
        resp2.hits
    );
    assert!(
        counters.snapshot_calls() >= 1,
        "active shard 12 must fall back to authoritative snapshot read"
    );
    assert!(
        explain2
            .observed
            .proof_verified_expansion_shards
            .unwrap_or(0)
            < 8,
        "active shard 12 must not be counted as proof-verified"
    );
    assert!(
        active_proof.verified_at.elapsed() < Duration::from_secs(10),
        "proof sanity check"
    );

    // (3) Expired proof cannot authorize stale reuse during expansion.
    reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
    let mut expired_proof = (*proof).clone();
    expired_proof.verified_at = std::time::Instant::now() - Duration::from_secs(10);
    counters.reset();
    let collector3 = Arc::new(s3v_query::snapshot::explain::QueryExplainCollector::new());
    let _ = s3v_query::snapshot::explain::scope(
        Arc::clone(&collector3),
        super::execute_native_vector_query_sharded_with_eligibility_and_budget(
            &api,
            &principal,
            &record,
            Some(initial_indices),
            Some(tree),
            initial_snaps,
            ReadConsistency::Eventual {
                max_staleness_ms: 500,
            },
            0,
            Some(all_eligible()),
            Some(&expired_proof),
            make_req(Filter::Eq {
                field: "shard_id".into(),
                value: serde_json::json!(-1),
            }),
            Vec::new(),
            0,
            &hedge_budget,
            tokio::time::Instant::now() + Duration::from_secs(10),
        ),
    )
    .await
    .unwrap();
    let explain3 = collector3.finish();
    assert!(
        counters.snapshot_calls() >= 8,
        "expired proof must not suppress expansion snapshot GETs, got {}",
        counters.snapshot_calls()
    );
    assert_eq!(
        explain3.observed.proof_verified_expansion_shards,
        Some(0),
        "expired proof must verify 0 expansion shards"
    );
}

#[tokio::test]
async fn fallback_eligibility_preserves_pruning_with_freshness_proof() {
    use crate::api::ApiConfig;
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use crate::query::Filter;
    use s3v_catalog::Catalog;

    const SHARD_COUNT: usize = 16;
    let inner_store = Arc::new(object_store::memory::InMemory::new());
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(inner_store, 64, Duration::from_secs(5))
            .unwrap(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );
    let principal = Principal::local("fresh-fb-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "fresh-fb-idx",
            &schema,
            Vec::new(),
            SHARD_COUNT,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    for (i, shard_id) in shards.iter().enumerate() {
        writer_engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = writer_engine
            .claim_writer(&principal, shard_id, "w-fb")
            .await
            .unwrap();
        let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for d in 0..s3v_index::MIN_RECORDS {
            let mut meta = BTreeMap::new();
            meta.insert("shard_id".into(), serde_json::json!(i as i64));
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("fb-s{i}-doc-{d:04}"),
                    vector: vec![1.0, (d % 11) as f32 * 0.01, 0.0, 0.0],
                    metadata: meta,
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
            writer_engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("fb-req-{i}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
        let snap = metadata.snapshot(shard_id).await.unwrap();
        engine.seed_cached_eventual_snapshot_for_test(shard_id, snap);
        assert!(engine.prewarm_index_from_storage(shard_id).await);
    }

    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-fb".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let native = crate::api::native::NativeApi::new(api.clone());
    let ns_ref = crate::api::native::NamespaceRef {
        namespace: "bucket".into(),
        index: "fresh-fb-idx".into(),
    };
    let members = engine.collect_resident_group_directory_members(&shards, 3_600_000);
    let gd_binding = Api::group_directory_binding_for_record(&record);
    let (gd, _) = api
        .refresh_group_directory_from_member_summaries(gd_binding.clone(), 8, &members, 1_000)
        .unwrap();
    engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    native
        .publish_freshness_authority(&principal, &ns_ref)
        .await
        .unwrap();
    let proof = api
        .refresh_index_freshness_proof(&record, 500)
        .await
        .unwrap();

    let zero_filter = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(-1),
    };
    let s0_filter = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(0),
    };

    // (a) Absent group directory: proof-aware fallback still prunes expired clean shards.
    let elig_absent =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&zero_filter),
            None,
            Some(&proof),
        )
        .unwrap();
    assert_eq!(elig_absent.eligible_count(), 0);
    assert!(elig_absent.skipped_max_age_ms() < 500);

    let elig_absent_s0 =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&s0_filter),
            None,
            Some(&proof),
        )
        .unwrap();
    assert_eq!(elig_absent_s0.eligible_count(), 1);
    assert!(elig_absent_s0.allows(0));

    // (b) Present group directory with expired resident snapshots: proof verifies groups cleanly.
    let elig_gd =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&s0_filter),
            Some((&gd, &gd_binding)),
            Some(&proof),
        )
        .unwrap();
    assert_eq!(elig_gd.eligible_count(), 1);
    assert!(elig_gd.allows(0));

    // (c) Mismatched directory binding falls back to proof-aware per-shard pruning.
    let mut bad_binding = gd_binding.clone();
    bad_binding.logical_index = "other-index".into();
    let elig_bad_dir =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&s0_filter),
            Some((&gd, &bad_binding)),
            Some(&proof),
        )
        .unwrap();
    assert_eq!(elig_bad_dir.eligible_count(), 1);
    assert!(elig_bad_dir.allows(0));

    // (d) Without proof, expired snapshots lose pruning conservatively.
    let elig_no_proof =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&s0_filter),
            Some((&gd, &gd_binding)),
            None,
        )
        .unwrap();
    assert_eq!(elig_no_proof.eligible_count(), SHARD_COUNT);
}

#[tokio::test]
async fn proof_aware_group_directory_bootstrap_and_eligibility_cache_hit() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::engine::ReadConsistency;
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("proof-gd-boot", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();

    // Expire all resident snapshots past max_staleness_ms=5_000 while keeping them clean.
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(30));
    let proof = api
        .refresh_index_freshness_proof(&fx.record, 5_000)
        .await
        .unwrap();

    // Legacy proof-less collector still omits expired snapshots.
    assert!(
        fx.engine
            .collect_resident_group_directory_members(&fx.shards, 5_000)
            .is_empty()
    );
    // Proof-aware collector admits expired clean snapshots without mutating fetched_at.
    assert_eq!(
        fx.engine
            .collect_resident_group_directory_members_with_proof(&fx.shards, 5_000, Some(&proof))
            .len(),
        32
    );
    assert!(
        fx.engine
            .collect_resident_group_directory_members(&fx.shards, 5_000)
            .is_empty(),
        "proof-aware collection must not refresh original fetched_at"
    );
    assert!(
        api.cached_group_directory(fx.record.id.tenant.as_str(), fx.record.id.index.as_str())
            .is_none()
    );

    let filter_beta = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("beta"),
    };
    let make_req = || NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(filter_beta.clone()),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_text: false,
        include_vector: false,
    };
    let make_opts = || crate::api::native::NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
        explain: true,
        ..crate::api::native::NativeQueryOptions::default()
    };
    // First filtered query triggers proof-aware background GroupDirectory bootstrap.
    let _ = native
        .query_with_options(&fx.principal, make_req(), make_opts())
        .await
        .unwrap();

    let key = crate::checkpoint::GroupDirectoryCacheKey::new(
        fx.record.id.tenant.as_str(),
        fx.record.id.index.as_str(),
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if api
                .cached_group_directory(&key.tenant, &key.logical_index)
                .is_some_and(|d| d.groups().iter().all(|g| g.complete))
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("proof-aware background refresh must populate a complete GroupDirectory");

    // Subsequent filtered query resolves via proof_view / warm_view and caches eligibility.
    let second = native
        .query_with_options(&fx.principal, make_req(), make_opts())
        .await
        .unwrap();
    let second_obs = &second.explain.as_ref().expect("explain on second").observed;
    assert!(
        matches!(
            second_obs.eligibility_source.as_deref(),
            Some("proof_view" | "warm_view")
        ),
        "expected proof_view/warm_view after bootstrap, got {:?}",
        second_obs.eligibility_source
    );
    assert_eq!(second_obs.io.by_family.wal.attempts, 0);
    assert_eq!(second_obs.io.by_family.other.attempts, 0);
    let hits_before_third = api
        .filter_eligibility_cache
        .hits
        .load(std::sync::atomic::Ordering::Relaxed);
    let third = native
        .query_with_options(&fx.principal, make_req(), make_opts())
        .await
        .unwrap();
    let third_obs = &third.explain.as_ref().expect("explain on third").observed;
    assert!(
        api.filter_eligibility_cache
            .hits
            .load(std::sync::atomic::Ordering::Relaxed)
            > hits_before_third,
        "repeated identical filter must hit filter_eligibility_cache"
    );
    assert_eq!(third_obs.io.by_family.wal.attempts, 0);
    assert_eq!(third_obs.io.by_family.other.attempts, 0);

    // A no-op incremental refresh with unchanged resident members must preserve
    // publish_seq and keep filter_eligibility_cache warm.
    let seq_before = api
        .group_directory_publish_order
        .lock()
        .published_seq_of(&key)
        .expect("published_seq after bootstrap");
    let full_members = fx
        .engine
        .collect_resident_group_directory_members_with_proof(&fx.shards, 5_000, Some(&proof));
    let binding = Api::group_directory_binding_for_record(&fx.record);
    let (_, rebuilt) = api
        .refresh_group_directory_from_member_summaries(binding, 16, &full_members, 9_999)
        .unwrap();
    assert_eq!(
        rebuilt, 0,
        "unchanged members must be a no-op incremental refresh"
    );
    assert_eq!(
        api.group_directory_publish_order
            .lock()
            .published_seq_of(&key),
        Some(seq_before),
        "no-op incremental refresh must not bump publish_seq"
    );
    let hits_before_fourth = api
        .filter_eligibility_cache
        .hits
        .load(std::sync::atomic::Ordering::Relaxed);
    let _fourth = native
        .query_with_options(&fx.principal, make_req(), make_opts())
        .await
        .unwrap();
    assert!(
        api.filter_eligibility_cache
            .hits
            .load(std::sync::atomic::Ordering::Relaxed)
            > hits_before_fourth,
        "public no-op refresh must keep filter_eligibility_cache warm"
    );
    let rendered = String::from_utf8(fx.engine.metrics().encode_for_test().unwrap()).unwrap();
    let metric_val = |metric: &str, outcome: &str| -> u64 {
        let needle = format!("{metric}{{outcome=\"{outcome}\"}} ");
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(&needle))
            .unwrap_or_else(|| panic!("missing metric series {needle} in:\n{rendered}"))
            .parse::<u64>()
            .unwrap_or_else(|e| panic!("invalid counter value for {needle}: {e}"))
    };
    assert_eq!(
        metric_val(
            "s3search_group_directory_member_collect_total",
            "stale_without_proof"
        ),
        64,
        "two legacy proof-less collections of 32 stale shards must record exactly 64 stale_without_proof"
    );
    assert_eq!(
        metric_val(
            "s3search_group_directory_member_collect_total",
            "missing_snapshot"
        ),
        0
    );
    assert!(
        metric_val(
            "s3search_group_directory_member_collect_total",
            "complete_member"
        ) >= 64,
        "two explicit proof-aware collections of 32 shards must record at least 64 complete_member"
    );
    assert!(
        metric_val(
            "s3search_group_directory_group_verify_total",
            "verified_group"
        ) >= 2,
        "proof_view verification over two 16-shard groups must record at least 2 verified_group"
    );
    assert_eq!(
        metric_val(
            "s3search_group_directory_group_verify_total",
            "incomplete_group"
        ),
        0
    );
}

#[tokio::test]
async fn proof_aware_partial_group_directory_upgrades_without_bg_refresh() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::engine::ReadConsistency;
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("proof-gd-upgrade", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let all_members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    assert_eq!(all_members.len(), 32);

    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    // Seed a partial directory (only shards 0..8 complete; remaining groups incomplete).
    let partial_members: Vec<_> = all_members
        .iter()
        .cloned()
        .map(|mut m| {
            if m.shard >= 8 {
                m.page_filter = None;
                m.filter_hints = None;
            }
            m
        })
        .collect();
    let binding = Api::group_directory_binding_for_record(&fx.record);
    let (partial_dir, _) = api
        .refresh_group_directory_from_member_summaries(binding, 8, &partial_members, 1_000)
        .unwrap();
    assert!(partial_dir.groups().iter().any(|g| !g.complete));

    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    let req = NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("beta"),
        }),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_text: false,
        include_vector: false,
    };
    let res = native
        .query_with_options(
            &fx.principal,
            req,
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    let elig_src = res
        .explain
        .as_ref()
        .and_then(|e| e.observed.eligibility_source.as_deref());
    assert_eq!(elig_src, Some("proof_view"));

    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if api
                .cached_group_directory(fx.record.id.tenant.as_str(), fx.record.id.index.as_str())
                .is_some_and(|d| d.groups().iter().all(|g| g.complete))
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("partial GroupDirectory must upgrade to complete groups under freshness authority");
}

#[tokio::test]
async fn collect_resident_group_directory_members_with_proof_negative_controls() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi};
    use crate::checkpoint::snapshot_freshness::{ChangedShardBitmap, VerifiedIndexFreshnessProof};

    let fx = setup_auto_gd_fixture("proof-gd-neg", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
    let base = api
        .refresh_index_freshness_proof(&fx.record, 500)
        .await
        .unwrap();

    let mut active_mask = base.bitmap.active_writer_mask().clone();
    active_mask.insert(0);
    let active_bitmap = ChangedShardBitmap::new(
        base.binding.clone(),
        base.epoch,
        active_mask,
        base.bitmap.shard_generations().to_vec(),
        base.bitmap.covered_wal_positions().to_vec(),
    )
    .unwrap();
    let mut changed_gens = base.bitmap.shard_generations().to_vec();
    changed_gens[1] = changed_gens[1].saturating_add(1);
    let changed_bitmap = ChangedShardBitmap::new(
        base.binding.clone(),
        base.epoch,
        base.bitmap.active_writer_mask().clone(),
        changed_gens,
        base.bitmap.covered_wal_positions().to_vec(),
    )
    .unwrap();

    let make_proof =
        |binding, incarnation, epoch, bitmap, verified_at| VerifiedIndexFreshnessProof {
            binding,
            incarnation,
            epoch,
            bitmap_ref: base.bitmap_ref.clone(),
            bitmap: Arc::new(bitmap),
            verified_at,
        };
    let mut bad_idx_binding = base.binding.clone();
    bad_idx_binding.logical_index = "other-idx".into();
    let bad_idx_bitmap = ChangedShardBitmap::new(
        bad_idx_binding.clone(),
        base.epoch,
        base.bitmap.active_writer_mask().clone(),
        base.bitmap.shard_generations().to_vec(),
        base.bitmap.covered_wal_positions().to_vec(),
    )
    .unwrap();
    let bad_idx_proof = Arc::new(make_proof(
        bad_idx_binding.clone(),
        base.incarnation.clone(),
        base.epoch,
        bad_idx_bitmap,
        std::time::Instant::now(),
    ));
    let mut bad_tenant_binding = base.binding.clone();
    bad_tenant_binding.tenant = "other-tenant".into();
    let mut bad_count_binding = base.binding.clone();
    bad_count_binding.shard_count = 16;

    let cases: Vec<(&str, Option<VerifiedIndexFreshnessProof>, usize)> = vec![
        ("missing_proof", None, 0),
        (
            "expired_proof",
            Some(make_proof(
                base.binding.clone(),
                base.incarnation.clone(),
                base.epoch,
                (*base.bitmap).clone(),
                std::time::Instant::now()
                    .checked_sub(Duration::from_secs(10))
                    .unwrap(),
            )),
            0,
        ),
        (
            "active_writer_shard0",
            Some(make_proof(
                base.binding.clone(),
                base.incarnation.clone(),
                base.epoch,
                active_bitmap,
                std::time::Instant::now(),
            )),
            31,
        ),
        (
            "changed_shard1",
            Some(make_proof(
                base.binding.clone(),
                base.incarnation.clone(),
                base.epoch,
                changed_bitmap,
                std::time::Instant::now(),
            )),
            31,
        ),
        (
            "mismatched_logical_index_bitmap",
            Some(make_proof(
                bad_idx_binding.clone(),
                base.incarnation.clone(),
                base.epoch,
                (*base.bitmap).clone(),
                std::time::Instant::now(),
            )),
            0,
        ),
        (
            "mismatched_tenant",
            Some(make_proof(
                bad_tenant_binding,
                base.incarnation.clone(),
                base.epoch,
                (*base.bitmap).clone(),
                std::time::Instant::now(),
            )),
            0,
        ),
        (
            "mismatched_shard_count",
            Some(make_proof(
                bad_count_binding,
                base.incarnation.clone(),
                base.epoch,
                (*base.bitmap).clone(),
                std::time::Instant::now(),
            )),
            0,
        ),
    ];

    for (name, proof, expected_len) in cases {
        let got = fx
            .engine
            .collect_resident_group_directory_members_with_proof(&fx.shards, 500, proof.as_ref());
        assert_eq!(
            got.len(),
            expected_len,
            "case {name}: unexpected member count"
        );
        if name == "active_writer_shard0" {
            assert!(
                got.iter().all(|m| m.shard != 0),
                "case {name}: shard 0 must be omitted"
            );
        }
        if name == "changed_shard1" {
            assert!(
                got.iter().all(|m| m.shard != 1),
                "case {name}: shard 1 must be omitted"
            );
        }
    }

    // Mismatched incarnation passed to maybe_refresh_group_directory_from_resident_cache_with_proof
    // must be dropped so expired snapshots cannot publish a directory.
    let bad_inc_proof = Arc::new(make_proof(
        base.binding.clone(),
        format!("{}-mismatch", base.incarnation),
        base.epoch,
        (*base.bitmap).clone(),
        std::time::Instant::now(),
    ));
    let handle = api
        .maybe_refresh_group_directory_from_resident_cache_with_proof_handle(
            &fx.record,
            500,
            Some(bad_inc_proof),
        )
        .expect("refresh task should be admitted and scheduled");
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("scheduled refresh must finish within deadline")
        .expect("scheduled refresh must not panic");
    assert!(
        api.cached_group_directory(fx.record.id.tenant.as_str(), fx.record.id.index.as_str())
            .is_none(),
        "mismatched incarnation proof must be dropped before directory refresh"
    );

    // Self-consistent foreign logical_index proof + bitmap must also be dropped at
    // the refresh boundary before collecting expired resident snapshots.
    let api_foreign_idx = Api::new(
        fx.engine.clone(),
        fx.catalog.clone(),
        ApiConfig {
            region: "us-east-1".into(),
            account_id: "000000000000".into(),
            writer_owner: "auto-gd-reader".into(),
        },
    )
    .unwrap()
    .with_group_directory_enabled(true)
    .with_freshness_authority_enabled(true);
    let foreign_handle = api_foreign_idx
        .maybe_refresh_group_directory_from_resident_cache_with_proof_handle(
            &fx.record,
            500,
            Some(bad_idx_proof),
        )
        .expect("foreign-index refresh task should be admitted and scheduled");
    tokio::time::timeout(Duration::from_secs(5), foreign_handle)
        .await
        .expect("foreign-index refresh must finish within deadline")
        .expect("foreign-index refresh must not panic");
    assert!(
        api_foreign_idx
            .cached_group_directory(fx.record.id.tenant.as_str(), fx.record.id.index.as_str())
            .is_none(),
        "self-consistent foreign logical_index proof must be dropped before directory refresh"
    );
}

#[tokio::test]
async fn all_unmergeable_directory_suppresses_fallback_refresh_until_cut_changes() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::engine::ReadConsistency;
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("all-unmerge-fb", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();

    // Build an all-unmergeable 32-shard directory where every group has valid
    // member summaries whose combined field count exceeds 64.
    let mut hints_a = s3v_index::centroid_blocks::ClusterFilterHints::default();
    let mut hints_b = s3v_index::centroid_blocks::ClusterFilterHints::default();
    let mut meta_a = BTreeMap::new();
    let mut meta_b = BTreeMap::new();
    for i in 0..40 {
        meta_a.insert(format!("fa_{i}"), serde_json::json!(i));
        meta_b.insert(format!("fb_{i}"), serde_json::json!(i));
    }
    hints_a.observe_metadata(&meta_a);
    hints_b.observe_metadata(&meta_b);
    let mut members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    assert_eq!(members.len(), 32);
    for (idx, m) in members.iter_mut().enumerate() {
        m.filter_hints = Some(if idx % 2 == 0 {
            hints_a.clone()
        } else {
            hints_b.clone()
        });
    }
    let binding = Api::group_directory_binding_for_record(&fx.record);
    let (dir, _) = api
        .refresh_group_directory_from_member_summaries(binding, 16, &members, 1_000)
        .unwrap();
    assert!(
        dir.groups()
            .iter()
            .all(|g| g.complete && g.aggregate_page_filter.is_some() && g.merged_hints.is_none()),
        "every group must be Bloom-only complete when hints exceed 64 merged fields"
    );

    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
    let proof = api
        .refresh_index_freshness_proof(&fx.record, 500)
        .await
        .unwrap();
    let filter_beta = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("beta"),
    };
    let (res, reason) = api.resolve_warm_filter_eligibility_with_proof_detailed(
        &fx.record,
        500,
        &filter_beta,
        &proof,
    );
    assert!(
        res.is_some(),
        "Bloom-only complete groups must stay eligible through verified proof view"
    );
    assert_eq!(reason, None);

    let key = crate::checkpoint::GroupDirectoryCacheKey::new(
        fx.record.id.tenant.as_str(),
        fx.record.id.index.as_str(),
    );
    let cached = api.cached_group_directory(&key.tenant, &key.logical_index);
    assert!(
        !api.cached_group_directory_needs_refresh(&fx.record, cached.as_deref()),
        "all-unmergeable Bloom-only directory with unchanged member cuts must suppress fallback refresh"
    );
    let seq_before = api
        .group_directory_publish_order
        .lock()
        .published_seq_of(&key);
    let out = native
        .query_with_options(
            &fx.principal,
            NativeQueryRequest {
                namespace: ns_ref,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(filter_beta),
                fusion: crate::text::FusionStrategy::default(),
                include_metadata: false,
                include_text: false,
                include_vector: false,
            },
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        out.explain
            .as_ref()
            .and_then(|e| e.observed.proof_eligibility_fallback_reason.as_deref()),
        None
    );
    assert!(
        api.group_directory_refresh_last_ms
            .lock()
            .peek(&key)
            .is_none(),
        "proof view path must not schedule a background refresh for unchanged all-unmergeable groups"
    );
    assert_eq!(
        api.group_directory_publish_order
            .lock()
            .published_seq_of(&key),
        seq_before
    );

    // Advancing shard 0's cached snapshot cut must re-enable refresh.
    use crate::metadata::Metadata;
    let mut updated_snap = fx.metadata.snapshot(&fx.shards[0]).await.unwrap();
    if let Some(m) = updated_snap.manifest.as_mut() {
        m.generation = m.generation.saturating_add(1);
    }
    fx.engine
        .seed_cached_eventual_snapshot_for_test(&fx.shards[0], updated_snap);
    assert!(
        api.cached_group_directory_needs_refresh(&fx.record, cached.as_deref()),
        "changed member cut must re-enable fallback directory refresh"
    );
}

#[tokio::test]
async fn bloom_only_collection_metrics_and_same_cut_hint_upgrade_through_proof_view() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::engine::ReadConsistency;
    use crate::metadata::Metadata;
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("bloom-same-cut", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }

    let full_members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    assert_eq!(full_members.len(), 32);
    assert!(
        full_members
            .iter()
            .all(|m| m.page_filter.is_some() && m.filter_hints.is_some())
    );

    // Override shard 0 as PageFilterOnly and shard 1 as truncated hints (with valid PageFilter).
    let snap0 = fx.metadata.snapshot(&fx.shards[0]).await.unwrap();
    let snap1 = fx.metadata.snapshot(&fx.shards[1]).await.unwrap();
    let pf0 = full_members[0].page_filter.clone();
    let pf1 = full_members[1].page_filter.clone();
    let mut truncated_hints = full_members[1].filter_hints.clone().unwrap();
    truncated_hints.fields_truncated = true;
    fx.engine.override_shard_filter_summary_for_test(
        &fx.shards[0],
        &snap0,
        pf0.clone(),
        None,
        false,
    );
    fx.engine.override_shard_filter_summary_for_test(
        &fx.shards[1],
        &snap1,
        pf1.clone(),
        Some(truncated_hints),
        false,
    );

    let metric_val = |rendered: &str, outcome: &str| -> u64 {
        let needle =
            format!("s3search_group_directory_member_collect_total{{outcome=\"{outcome}\"}} ");
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(&needle))
            .unwrap_or_else(|| panic!("missing metric series {needle} in:\n{rendered}"))
            .parse::<u64>()
            .unwrap()
    };
    let before_rendered =
        String::from_utf8(fx.engine.metrics().encode_for_test().unwrap()).unwrap();
    let pfo_before = metric_val(&before_rendered, "page_filter_only");
    let invalid_before = metric_val(&before_rendered, "invalid_or_truncated_hints");
    let complete_before = metric_val(&before_rendered, "complete_member");

    let degraded_members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    assert_eq!(degraded_members.len(), 32);
    assert!(degraded_members[0].page_filter.is_some());
    assert!(degraded_members[0].filter_hints.is_none());
    assert!(degraded_members[1].page_filter.is_some());
    assert!(degraded_members[1].filter_hints.is_none());

    let after_rendered = String::from_utf8(fx.engine.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(
        metric_val(&after_rendered, "page_filter_only") - pfo_before,
        1,
        "shard 0 must emit exactly one page_filter_only collection outcome"
    );
    assert_eq!(
        metric_val(&after_rendered, "invalid_or_truncated_hints") - invalid_before,
        1,
        "shard 1 must emit exactly one invalid_or_truncated_hints collection outcome"
    );
    assert_eq!(
        metric_val(&after_rendered, "complete_member") - complete_before,
        30
    );

    // Seed verified GroupDirectory with group 0 Bloom-only complete (not unmergeable).
    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    // Bootstrap the initial Bloom-only GroupDirectory via the resident-cache refresh path
    // so the pre-collection scoped hint-upgrade token is captured by production code.
    let key = crate::checkpoint::GroupDirectoryCacheKey::new(
        fx.record.id.tenant.as_str(),
        fx.record.id.index.as_str(),
    );
    let proof = api
        .refresh_index_freshness_proof(&fx.record, 500)
        .await
        .unwrap();
    api.maybe_refresh_group_directory_from_resident_cache_with_proof(&fx.record, 500, Some(proof));
    let seeded_dir = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(d) = api.cached_group_directory(&key.tenant, &key.logical_index) {
                break d;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("resident-cache refresh must publish initial Bloom-only GroupDirectory");
    assert!(seeded_dir.groups()[0].complete);
    assert!(seeded_dir.groups()[0].aggregate_page_filter.is_some());
    assert!(seeded_dir.groups()[0].merged_hints.is_none());

    // Before hint promotion, verified query stays Bloom-only and does not churn.
    assert!(
        !api.cached_group_directory_needs_refresh(&fx.record, Some(seeded_dir.as_ref())),
        "Bloom-only directory without hint promotion must stay quiet"
    );

    // Unrelated hint upgrades (different tenant AND different index in same tenant)
    // must NOT mark this Bloom-only directory for refresh.
    let unrelated_other_tenant = IndexId {
        tenant: "unrelated-tenant".into(),
        index: "other-s0".into(),
    };
    let unrelated_same_tenant = IndexId {
        tenant: fx.record.id.tenant.clone(),
        index: "other-logical-s0".into(),
    };
    fx.engine.override_shard_filter_summary_for_test(
        &unrelated_other_tenant,
        &snap0,
        pf0.clone(),
        full_members[0].filter_hints.clone(),
        true,
    );
    fx.engine.override_shard_filter_summary_for_test(
        &unrelated_same_tenant,
        &snap0,
        pf0.clone(),
        full_members[0].filter_hints.clone(),
        true,
    );
    assert!(
        !api.cached_group_directory_needs_refresh(&fx.record, Some(seeded_dir.as_ref())),
        "unrelated tenant or sibling index hint upgrades must not churn Bloom-only directory"
    );

    // Promote hints for shards 0 and 1 on the SAME cut (generation & WAL unchanged).
    fx.engine.override_shard_filter_summary_for_test(
        &fx.shards[0],
        &snap0,
        pf0.clone(),
        full_members[0].filter_hints.clone(),
        true,
    );
    fx.engine.override_shard_filter_summary_for_test(
        &fx.shards[1],
        &snap1,
        pf1.clone(),
        full_members[1].filter_hints.clone(),
        true,
    );
    assert!(
        api.cached_group_directory_needs_refresh(&fx.record, Some(seeded_dir.as_ref())),
        "hint upgrade token bump on member shard must mark Bloom-only directory for refresh"
    );

    // Caller-supplied refresh_group_directory_from_member_summaries with stale Bloom-only
    // members must NOT swallow the already-committed same-cut hint upgrade.
    let binding = Api::group_directory_binding_for_record(&fx.record);
    let (caller_seeded, _) = api
        .refresh_group_directory_from_member_summaries(binding, 16, &degraded_members, 1_500)
        .unwrap();
    assert!(caller_seeded.groups()[0].merged_hints.is_none());
    assert!(
        api.cached_group_directory_needs_refresh(&fx.record, Some(caller_seeded.as_ref())),
        "caller-supplied stale summaries must not acknowledge newer same-cut hint upgrades"
    );

    // Clear the bootstrap refresh cooldown so the proof_view query can immediately
    // schedule the same-cut hint upgrade refresh without waiting 2s in the test.
    api.group_directory_refresh_last_ms.lock().pop(&key);

    let req = NativeQueryRequest {
        namespace: ns_ref,
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("beta"),
        }),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_text: false,
        include_vector: false,
    };
    let out = native
        .query_with_options(
            &fx.principal,
            req,
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        out.explain
            .as_ref()
            .and_then(|e| e.observed.eligibility_source.as_deref()),
        Some("proof_view")
    );

    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if api
                .cached_group_directory(&key.tenant, &key.logical_index)
                .is_some_and(|d| {
                    d.groups()
                        .iter()
                        .all(|g| g.complete && g.merged_hints.is_some())
                })
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("same-cut hint promotion must upgrade Bloom-only GroupDirectory via proof_view");
}
