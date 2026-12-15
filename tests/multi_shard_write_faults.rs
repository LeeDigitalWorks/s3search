//! Wave 34 deterministic fault-injection integration tests for multi-shard write
//! partial completion, idempotent retry, conflicting digest fail-closed checks,
//! writer fencing/handoff, and post-ACK cold-reader visibility.

use async_trait::async_trait;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use s3search::{
    CellPlacementFence, Error,
    api::{
        Api, ApiConfig, NativeApi,
        native::{
            NamespaceRef, NativeDeleteRequest, NativeGetRequest, NativeQueryMode,
            NativeQueryOptions, NativeQueryRequest, NativeUpsertRequest,
        },
    },
    catalog::{Catalog, IndexRecord, ObjectCatalog},
    engine::{Engine, Principal, ReadConsistency},
    metadata::object::ObjectMetadata,
    model::{Document, FORMAT_VERSION, IndexSchema, Metric},
    storage::ObjectStoreBlob,
    text::FusionStrategy,
};
use s3v_format::shard_for_key;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error as StdError,
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::Notify;

#[derive(Debug)]
struct TransientInjectedError {
    shard_index: String,
    stage: &'static str,
}

impl fmt::Display for TransientInjectedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "injected transient fault on shard {} during {}",
            self.shard_index, self.stage
        )
    }
}

impl StdError for TransientInjectedError {}

struct ShardFaultPlan {
    wait_for_shard: Option<(String, usize)>,
    target_shard: String,
    remaining_failures: AtomicUsize,
    apply_before_fail: bool,
    applied: AtomicBool,
    remaining_get_failures: AtomicUsize,
}

struct FaultInjectingStore {
    inner: Arc<InMemory>,
    slot_puts_by_shard: Mutex<BTreeMap<String, usize>>,
    slot_put_attempts_by_shard: Mutex<BTreeMap<String, usize>>,
    slot_committed_notify: Notify,
    active_fault: Mutex<Option<Arc<ShardFaultPlan>>>,
    injected_faults: AtomicUsize,
    applied_faults: AtomicUsize,
    readback_faults: AtomicUsize,
    gate_timed_out: AtomicBool,
}

impl FaultInjectingStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(InMemory::new()),
            slot_puts_by_shard: Mutex::new(BTreeMap::new()),
            slot_put_attempts_by_shard: Mutex::new(BTreeMap::new()),
            slot_committed_notify: Notify::new(),
            active_fault: Mutex::new(None),
            injected_faults: AtomicUsize::new(0),
            applied_faults: AtomicUsize::new(0),
            readback_faults: AtomicUsize::new(0),
            gate_timed_out: AtomicBool::new(false),
        }
    }

    fn slot_puts_for(&self, shard_index: &str) -> usize {
        self.slot_puts_by_shard
            .lock()
            .expect("slot_puts lock")
            .get(shard_index)
            .copied()
            .unwrap_or(0)
    }

    fn slot_put_attempts_for(&self, shard_index: &str) -> usize {
        self.slot_put_attempts_by_shard
            .lock()
            .expect("slot_put_attempts lock")
            .get(shard_index)
            .copied()
            .unwrap_or(0)
    }

    fn injected_faults(&self) -> usize {
        self.injected_faults.load(Ordering::SeqCst)
    }

    fn applied_faults(&self) -> usize {
        self.applied_faults.load(Ordering::SeqCst)
    }

    fn readback_faults(&self) -> usize {
        self.readback_faults.load(Ordering::SeqCst)
    }

    fn clear_fault(&self) {
        *self.active_fault.lock().expect("fault lock") = None;
    }

    /// Arm a deterministic fault on `target_shard`'s `/wal/slots/` put:
    /// if `wait_for_shard` is `Some((shard, target_slot_puts))`, hold `target_shard`
    /// until `shard` has durably committed at least `target_slot_puts` slot puts,
    /// then inject `failures` transient `ObjectStore::Generic` errors.
    fn arm_slot_fault(
        &self,
        wait_for_shard: Option<(String, usize)>,
        target_shard: String,
        failures: usize,
        apply_before_fail: bool,
    ) {
        self.arm_slot_fault_with_readback(
            wait_for_shard,
            target_shard,
            failures,
            apply_before_fail,
            0,
        );
    }

    fn arm_slot_fault_with_readback(
        &self,
        wait_for_shard: Option<(String, usize)>,
        target_shard: String,
        failures: usize,
        apply_before_fail: bool,
        get_failures_after_apply: usize,
    ) {
        assert!(failures > 0);
        *self.active_fault.lock().expect("fault lock") = Some(Arc::new(ShardFaultPlan {
            wait_for_shard,
            target_shard,
            remaining_failures: AtomicUsize::new(failures),
            apply_before_fail,
            applied: AtomicBool::new(false),
            remaining_get_failures: AtomicUsize::new(get_failures_after_apply),
        }));
    }
}

impl fmt::Debug for FaultInjectingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FaultInjectingStore")
            .finish_non_exhaustive()
    }
}

impl fmt::Display for FaultInjectingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("fault-injecting object store")
    }
}

fn shard_index_from_slot_path(path: &str) -> Option<&str> {
    if !path.contains("/wal/slots/") {
        return None;
    }
    let (_, rest) = path.split_once("/indexes/")?;
    let (index_id, _) = rest.split_once('/')?;
    Some(index_id)
}

#[async_trait]
impl ObjectStore for FaultInjectingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        let shard_idx = shard_index_from_slot_path(location.as_ref()).map(str::to_owned);
        if let Some(idx) = &shard_idx {
            *self
                .slot_put_attempts_by_shard
                .lock()
                .expect("slot_put_attempts lock")
                .entry(idx.clone())
                .or_insert(0) += 1;
        }
        let matching_plan = shard_idx.as_deref().and_then(|idx| {
            self.active_fault
                .lock()
                .expect("fault lock")
                .as_ref()
                .filter(|plan| plan.target_shard == idx)
                .cloned()
        });

        if let Some(plan) = matching_plan {
            if let Some((ref wait_shard, required_puts)) = plan.wait_for_shard {
                let wait_res = tokio::time::timeout(Duration::from_secs(5), async {
                    loop {
                        let notified = self.slot_committed_notify.notified();
                        if self.slot_puts_for(wait_shard) >= required_puts {
                            break;
                        }
                        notified.await;
                    }
                })
                .await;
                if wait_res.is_err() {
                    self.gate_timed_out.store(true, Ordering::SeqCst);
                    return Err(object_store::Error::Generic {
                        store: "multi_shard_write_faults",
                        source: Box::new(TransientInjectedError {
                            shard_index: plan.target_shard.clone(),
                            stage: "timed_out_waiting_for_peer_shard_commit",
                        }),
                    });
                }
            }

            let prev =
                plan.remaining_failures
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| cur.checked_sub(1));
            if prev.is_ok() {
                self.injected_faults.fetch_add(1, Ordering::SeqCst);
                if plan.apply_before_fail {
                    let applied = self.inner.put_opts(location, payload, options).await;
                    if applied.is_ok() {
                        plan.applied.store(true, Ordering::SeqCst);
                        self.applied_faults.fetch_add(1, Ordering::SeqCst);
                        if let Some(idx) = &shard_idx {
                            *self
                                .slot_puts_by_shard
                                .lock()
                                .expect("slot_puts lock")
                                .entry(idx.clone())
                                .or_insert(0) += 1;
                            self.slot_committed_notify.notify_waiters();
                        }
                    }
                }
                return Err(object_store::Error::Generic {
                    store: "multi_shard_write_faults",
                    source: Box::new(TransientInjectedError {
                        shard_index: plan.target_shard.clone(),
                        stage: if plan.apply_before_fail {
                            "lost_slot_ack"
                        } else {
                            "transient_slot_put_failure"
                        },
                    }),
                });
            }
        }

        let result = self.inner.put_opts(location, payload, options).await;
        if result.is_ok()
            && let Some(idx) = shard_idx
        {
            *self
                .slot_puts_by_shard
                .lock()
                .expect("slot_puts lock")
                .entry(idx)
                .or_insert(0) += 1;
            self.slot_committed_notify.notify_waiters();
        }
        result
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let shard_idx = shard_index_from_slot_path(location.as_ref()).map(str::to_owned);
        let matching_plan = shard_idx.as_deref().and_then(|idx| {
            self.active_fault
                .lock()
                .expect("fault lock")
                .as_ref()
                .filter(|plan| plan.target_shard == idx && plan.applied.load(Ordering::SeqCst))
                .cloned()
        });
        if let Some(plan) = matching_plan
            && plan
                .remaining_get_failures
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| cur.checked_sub(1))
                .is_ok()
        {
            self.injected_faults.fetch_add(1, Ordering::SeqCst);
            self.readback_faults.fetch_add(1, Ordering::SeqCst);
            return Err(object_store::Error::Generic {
                store: "multi_shard_write_faults",
                source: Box::new(TransientInjectedError {
                    shard_index: plan.target_shard.clone(),
                    stage: "transient_slot_readback_failure",
                }),
            });
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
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

struct Stack {
    engine: Arc<Engine>,
    api: Arc<Api>,
    native: NativeApi,
    catalog: Arc<ObjectCatalog>,
}

fn build_stack(
    store: Arc<dyn ObjectStore>,
    ns_prefix: &str,
    writer_owner: &str,
    fence: Option<Arc<CellPlacementFence>>,
    cache_bytes: usize,
) -> Stack {
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), ns_prefix, None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog =
        Arc::new(ObjectCatalog::new(store.clone(), ns_prefix, None, metadata.clone()).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let mut engine = Engine::new(metadata, blobs);
    if cache_bytes > 0 {
        engine = engine.with_checkpoint_cache(cache_bytes);
    }
    if let Some(ref f) = fence {
        engine = engine.with_cell_placement_fence(Arc::clone(f));
    }
    let engine = Arc::new(engine);
    let mut api = Api::new(
        Arc::clone(&engine),
        catalog.clone(),
        ApiConfig {
            region: "us-west-2".into(),
            account_id: "123456789012".into(),
            writer_owner: writer_owner.into(),
        },
    )
    .unwrap();
    if let Some(f) = fence {
        api = api.with_cell_placement_fence(f);
    }
    let api = Arc::new(api);
    let native = NativeApi::new(Arc::clone(&api));
    Stack {
        engine,
        api,
        native,
        catalog,
    }
}

fn key_for_shard(prefix: &str, target_shard: usize, shard_count: usize, nth: usize) -> String {
    let mut seen = 0usize;
    for i in 0..10_000usize {
        let candidate = format!("{prefix}-k{i}");
        if shard_for_key(&candidate, shard_count) == target_shard {
            if seen == nth {
                return candidate;
            }
            seen += 1;
        }
    }
    panic!("could not find key for shard {target_shard} / {shard_count}");
}

fn doc(key: &str, vector: [f32; 4], tag: &str, rev: i64) -> Document {
    Document {
        key: key.to_owned(),
        vector: vector.to_vec(),
        metadata: BTreeMap::from([
            ("tag".to_owned(), json!(tag)),
            ("rev".to_owned(), json!(rev)),
        ]),
        text: None,
    }
}

fn schema_4d() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    }
}

async fn create_sharded_ns(
    native: &NativeApi,
    catalog: &ObjectCatalog,
    principal: &Principal,
    ns: &NamespaceRef,
    shard_count: usize,
) -> IndexRecord {
    native
        .create_namespace_with_shards(principal, ns, &schema_4d(), Vec::new(), Some(shard_count))
        .await
        .unwrap();
    let record = catalog
        .get_index(principal.tenant(), &ns.namespace, &ns.index)
        .await
        .unwrap();
    assert!(record.is_sharded());
    assert_eq!(record.shard_count(), shard_count);
    record
}

fn by_key(docs: Vec<Document>) -> BTreeMap<String, Document> {
    docs.into_iter().map(|d| (d.key.clone(), d)).collect()
}

#[tokio::test]
async fn multi_shard_mid_batch_partial_completion_and_idempotent_retry() {
    let store = Arc::new(FaultInjectingStore::new());
    let stack = build_stack(
        store.clone(),
        "wave34-case1",
        "writer-case1",
        None,
        4 * 1024 * 1024,
    );
    let principal = Principal::local("tenant-wave34-c1".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "ns-case1".into(),
        index: "default".into(),
    };
    let shard_count = 4usize;
    let record =
        create_sharded_ns(&stack.native, &stack.catalog, &principal, &ns, shard_count).await;
    let shards = record.effective_shards();
    let shard0 = shards[0].index.clone();
    let shard1 = shards[1].index.clone();

    // Pick deterministic keys mapped across shards 0, 1, and 2.
    let s0_keep = key_for_shard("c1", 0, shard_count, 0);
    let s0_del = key_for_shard("c1", 0, shard_count, 1);
    let s0_new = key_for_shard("c1", 0, shard_count, 2);
    let s1_keep = key_for_shard("c1", 1, shard_count, 0);
    let s1_del = key_for_shard("c1", 1, shard_count, 1);
    let s1_new = key_for_shard("c1", 1, shard_count, 2);
    let s2_keep = key_for_shard("c1", 2, shard_count, 0);

    // Seed baseline state across shards 0, 1, 2.
    stack
        .native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    doc(&s0_keep, [1.0, 0.0, 0.0, 0.0], "seed", 1),
                    doc(&s0_del, [0.9, 0.1, 0.0, 0.0], "seed-del", 1),
                    doc(&s1_keep, [0.0, 1.0, 0.0, 0.0], "seed", 1),
                    doc(&s1_del, [0.0, 0.9, 0.1, 0.0], "seed-del", 1),
                    doc(&s2_keep, [0.0, 0.0, 1.0, 0.0], "seed", 1),
                ],
                idempotency_key: Some("c1-seed-001".into()),
            },
        )
        .await
        .unwrap();
    let s0_after_seed = store.slot_puts_for(&shard0);
    let s1_after_seed = store.slot_puts_for(&shard1);
    assert!(s0_after_seed >= 1);
    assert!(s1_after_seed >= 1);

    // Part A: Multi-shard upsert across shards 0 and 1 where shard 0 commits durably
    // (slot put count reaches `s0_after_seed + 1`) and shard 1 fails mid-batch with a transient error.
    let upsert_req = NativeUpsertRequest {
        namespace: ns.clone(),
        documents: vec![
            doc(&s0_keep, [1.0, 0.0, 0.0, 0.0], "updated-s0", 2),
            doc(&s0_new, [0.8, 0.2, 0.0, 0.0], "new-s0", 2),
            doc(&s1_new, [0.0, 0.8, 0.2, 0.0], "new-s1", 2),
        ],
        idempotency_key: Some("wave34-c1-upsert-req".into()),
    };
    store.arm_slot_fault(
        Some((shard0.clone(), s0_after_seed + 1)),
        shard1.clone(),
        4,
        false,
    );
    let first_err = stack
        .native
        .upsert(&principal, upsert_req.clone())
        .await
        .unwrap_err();
    assert!(
        matches!(
            first_err,
            Error::ObjectStorage { .. } | Error::Dependency(_) | Error::UnknownOutcome
        ),
        "expected transient failure on shard 1, got {first_err:?}"
    );
    assert!(!store.gate_timed_out.load(Ordering::SeqCst));
    assert!(store.injected_faults() >= 1);
    assert_eq!(
        store.slot_puts_for(&shard0),
        s0_after_seed + 1,
        "shard 0 must have committed durably"
    );
    assert_eq!(
        store.slot_puts_for(&shard1),
        s1_after_seed,
        "shard 1 must not have committed the failed upsert"
    );

    // Partial visibility semantics: shard 0 mutations are cleanly visible while shard 1's
    // failed mutation is absent.
    let partial_docs = by_key(
        stack
            .native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: vec![
                        s0_keep.clone(),
                        s0_new.clone(),
                        s1_keep.clone(),
                        s1_new.clone(),
                        s2_keep.clone(),
                    ],
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap(),
    );
    assert_eq!(partial_docs.len(), 4);
    assert_eq!(partial_docs[&s0_keep].metadata["tag"], json!("updated-s0"));
    assert_eq!(partial_docs[&s0_keep].metadata["rev"], json!(2));
    assert_eq!(partial_docs[&s0_new].metadata["tag"], json!("new-s0"));
    assert!(!partial_docs.contains_key(&s1_new));
    assert_eq!(partial_docs[&s1_keep].metadata["rev"], json!(1));
    assert_eq!(partial_docs[&s2_keep].metadata["rev"], json!(1));

    // Clear the transient fault and retry with identical request_id + payload.
    store.clear_fault();
    let s0_puts_before_retry = store.slot_puts_for(&shard0);
    stack
        .native
        .upsert(&principal, upsert_req.clone())
        .await
        .unwrap();

    // Shard 0 must NOT commit a duplicate WAL slot on idempotent replay; shard 1 commits cleanly.
    assert_eq!(
        store.slot_puts_for(&shard0),
        s0_puts_before_retry,
        "idempotent retry must not append a duplicate slot to shard 0"
    );
    assert_eq!(store.slot_puts_for(&shard1), s1_after_seed + 1);

    let after_upsert_docs = by_key(
        stack
            .native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: vec![s0_keep.clone(), s0_new.clone(), s1_new.clone()],
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap(),
    );
    assert_eq!(after_upsert_docs.len(), 3);
    assert_eq!(after_upsert_docs[&s0_keep].metadata["rev"], json!(2));
    assert_eq!(after_upsert_docs[&s0_new].metadata["rev"], json!(2));
    assert_eq!(after_upsert_docs[&s1_new].metadata["tag"], json!("new-s1"));
    assert_eq!(after_upsert_docs[&s1_new].vector, vec![0.0, 0.8, 0.2, 0.0]);

    // Part B: Multi-shard delete across shards 0 and 1 where shard 0 deletes durably
    // (slot put count reaches `s0_before_del + 1`) and shard 1 fails mid-batch with a transient error.
    let s0_before_del = store.slot_puts_for(&shard0);
    let s1_before_del = store.slot_puts_for(&shard1);
    let del_req = NativeDeleteRequest {
        namespace: ns.clone(),
        keys: vec![s0_del.clone(), s1_del.clone()],
        idempotency_key: Some("wave34-c1-delete-req".into()),
    };
    store.arm_slot_fault(
        Some((shard0.clone(), s0_before_del + 1)),
        shard1.clone(),
        4,
        false,
    );
    let del_err = stack
        .native
        .delete(&principal, del_req.clone())
        .await
        .unwrap_err();
    assert!(
        matches!(
            del_err,
            Error::ObjectStorage { .. } | Error::Dependency(_) | Error::UnknownOutcome
        ),
        "expected transient failure on shard 1 delete, got {del_err:?}"
    );
    assert!(!store.gate_timed_out.load(Ordering::SeqCst));
    assert_eq!(store.slot_puts_for(&shard0), s0_before_del + 1);
    assert_eq!(store.slot_puts_for(&shard1), s1_before_del);

    // Partial visibility: s0_del is deleted while s1_del remains present.
    let partial_after_del = by_key(
        stack
            .native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: vec![
                        s0_del.clone(),
                        s1_del.clone(),
                        s0_keep.clone(),
                        s1_new.clone(),
                    ],
                    include_vector: false,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap(),
    );
    assert!(!partial_after_del.contains_key(&s0_del));
    assert!(partial_after_del.contains_key(&s1_del));
    assert!(partial_after_del.contains_key(&s0_keep));
    assert!(partial_after_del.contains_key(&s1_new));

    // Retry delete with identical request_id + keys after fault clears.
    store.clear_fault();
    let s0_puts_before_del_retry = store.slot_puts_for(&shard0);
    stack.native.delete(&principal, del_req).await.unwrap();
    assert_eq!(store.slot_puts_for(&shard0), s0_puts_before_del_retry);
    assert_eq!(store.slot_puts_for(&shard1), s1_before_del + 1);

    // Verify full strong query consistency: 5 live docs remain, zero duplicates, zero deleted docs.
    let strong_query = stack
        .native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some([1.0, 0.0, 0.0, 0.0].into()),
                text_query: None,
                top_k: 20,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Strong,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let hit_keys: BTreeSet<String> = strong_query.hits.iter().map(|h| h.key.clone()).collect();
    assert_eq!(
        hit_keys,
        BTreeSet::from([s0_keep, s0_new, s1_keep, s1_new, s2_keep])
    );
    assert_eq!(strong_query.hits.len(), 5);
}

#[tokio::test]
async fn multi_shard_conflicting_digest_on_same_request_id_fails_closed() {
    let store = Arc::new(FaultInjectingStore::new());
    let stack = build_stack(
        store.clone(),
        "wave34-case2",
        "writer-case2",
        None,
        4 * 1024 * 1024,
    );
    let principal = Principal::local("tenant-wave34-c2".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "ns-case2".into(),
        index: "default".into(),
    };
    let shard_count = 4usize;
    let record =
        create_sharded_ns(&stack.native, &stack.catalog, &principal, &ns, shard_count).await;
    let shards = record.effective_shards();
    let shard0 = shards[0].index.clone();
    let shard1 = shards[1].index.clone();

    let s0_seed = key_for_shard("c2seed", 0, shard_count, 0);
    let s1_seed = key_for_shard("c2seed", 1, shard_count, 0);
    stack
        .native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    doc(&s0_seed, [0.5, 0.5, 0.5, 0.5], "seed", 1),
                    doc(&s1_seed, [0.5, 0.5, 0.5, 0.5], "seed", 1),
                ],
                idempotency_key: Some("wave34-c2-seed".into()),
            },
        )
        .await
        .unwrap();
    let s0_base = store.slot_puts_for(&shard0);
    let s1_base = store.slot_puts_for(&shard1);

    let s0_k = key_for_shard("c2", 0, shard_count, 0);
    let s1_k = key_for_shard("c2", 1, shard_count, 0);

    // 2A: Partial failure where shard 0 commits with request_id "wave34-c2-partial"
    // and shard 1 fails transiently.
    let partial_req = NativeUpsertRequest {
        namespace: ns.clone(),
        documents: vec![
            doc(&s0_k, [1.0, 0.0, 0.0, 0.0], "orig", 10),
            doc(&s1_k, [0.0, 1.0, 0.0, 0.0], "orig", 10),
        ],
        idempotency_key: Some("wave34-c2-partial".into()),
    };
    store.arm_slot_fault(
        Some((shard0.clone(), s0_base + 1)),
        shard1.clone(),
        4,
        false,
    );
    assert!(
        stack
            .native
            .upsert(&principal, partial_req.clone())
            .await
            .is_err()
    );
    assert!(!store.gate_timed_out.load(Ordering::SeqCst));
    assert_eq!(store.slot_puts_for(&shard0), s0_base + 1);
    assert_eq!(store.slot_puts_for(&shard1), s1_base);
    store.clear_fault();

    // Retry same request_id with conflicting metadata digest on shard 0 -> must fail closed.
    let s0_puts_before = store.slot_puts_for(&shard0);
    let conflict_meta = NativeUpsertRequest {
        namespace: ns.clone(),
        documents: vec![
            doc(&s0_k, [1.0, 0.0, 0.0, 0.0], "tampered-meta", 99),
            doc(&s1_k, [0.0, 1.0, 0.0, 0.0], "orig", 10),
        ],
        idempotency_key: Some("wave34-c2-partial".into()),
    };
    let meta_err = stack
        .native
        .upsert(&principal, conflict_meta)
        .await
        .unwrap_err();
    assert!(
        matches!(
            meta_err,
            Error::IdempotencyConflict | Error::GenerationConflict
        ),
        "expected conflict error for metadata mismatch, got {meta_err:?}"
    );

    // Retry same request_id with conflicting vector digest on shard 0 -> must fail closed.
    let conflict_vec = NativeUpsertRequest {
        namespace: ns.clone(),
        documents: vec![
            doc(&s0_k, [0.6, 0.8, 0.0, 0.0], "orig", 10),
            doc(&s1_k, [0.0, 1.0, 0.0, 0.0], "orig", 10),
        ],
        idempotency_key: Some("wave34-c2-partial".into()),
    };
    let vec_err = stack
        .native
        .upsert(&principal, conflict_vec)
        .await
        .unwrap_err();
    assert!(
        matches!(
            vec_err,
            Error::IdempotencyConflict | Error::GenerationConflict
        ),
        "expected conflict error for vector mismatch, got {vec_err:?}"
    );

    // Committed shard 0 state must remain completely untouched, and shard 1 still empty of s1_k.
    assert_eq!(store.slot_puts_for(&shard0), s0_puts_before);
    assert_eq!(store.slot_puts_for(&shard1), s1_base);
    let snapshot_mid = by_key(
        stack
            .native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: vec![s0_k.clone(), s1_k.clone()],
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap(),
    );
    assert_eq!(snapshot_mid.len(), 1);
    assert_eq!(snapshot_mid[&s0_k].vector, vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(snapshot_mid[&s0_k].metadata["tag"], json!("orig"));
    assert_eq!(snapshot_mid[&s0_k].metadata["rev"], json!(10));

    // Retrying with the original unmodified payload completes shard 1 idempotently.
    stack.native.upsert(&principal, partial_req).await.unwrap();
    assert_eq!(store.slot_puts_for(&shard0), s0_base + 1);
    assert_eq!(store.slot_puts_for(&shard1), s1_base + 1);

    // 2B: Complete multi-shard commit with S3Vectors PutVectors + clientToken, followed by
    // conflicting digest retry via both PutVectors and NativeApi::delete.
    let s0_k2 = key_for_shard("c2b", 0, shard_count, 0);
    let s1_k2 = key_for_shard("c2b", 1, shard_count, 0);
    let put_ok = stack
        .api
        .dispatch(
            &principal,
            "PutVectors",
            &serde_json::to_vec(&json!({
                "vectorBucketName": ns.namespace,
                "indexName": ns.index,
                "vectors": [
                    { "key": s0_k2, "data": { "float32": [0.0, 0.0, 1.0, 0.0] }, "metadata": { "v": 1 } },
                    { "key": s1_k2, "data": { "float32": [0.0, 0.0, 0.0, 1.0] }, "metadata": { "v": 1 } }
                ],
                "clientToken": "wave34-c2-s3v-token"
            }))
            .unwrap(),
        )
        .await;
    assert_eq!(
        put_ok.status, 200,
        "initial PutVectors failed: {}",
        put_ok.body
    );

    let put_conflict = stack
        .api
        .dispatch(
            &principal,
            "PutVectors",
            &serde_json::to_vec(&json!({
                "vectorBucketName": ns.namespace,
                "indexName": ns.index,
                "vectors": [
                    { "key": s0_k2, "data": { "float32": [0.0, 0.0, 1.0, 0.0] }, "metadata": { "v": 2 } },
                    { "key": s1_k2, "data": { "float32": [0.0, 0.0, 0.0, 1.0] }, "metadata": { "v": 1 } }
                ],
                "clientToken": "wave34-c2-s3v-token"
            }))
            .unwrap(),
        )
        .await;
    assert_eq!(put_conflict.status, 409);
    assert_eq!(put_conflict.error_code, Some("ConflictException"));

    // Verify s0_k2 / s1_k2 remain untouched at v=1.
    let final_docs = by_key(
        stack
            .native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: vec![s0_k2.clone(), s1_k2.clone()],
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap(),
    );
    assert_eq!(final_docs[&s0_k2].metadata["v"], json!(1));
    assert_eq!(final_docs[&s1_k2].metadata["v"], json!(1));

    // 2C: Multi-shard delete with conflicting key set on same idempotency_key fails closed.
    stack
        .native
        .delete(
            &principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec![s0_k2.clone(), s1_k2.clone()],
                idempotency_key: Some("wave34-c2-del-token".into()),
            },
        )
        .await
        .unwrap();
    let del_conflict_err = stack
        .native
        .delete(
            &principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec![s0_k.clone(), s1_k2.clone()],
                idempotency_key: Some("wave34-c2-del-token".into()),
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            del_conflict_err,
            Error::IdempotencyConflict | Error::GenerationConflict
        ),
        "expected conflict error on conflicting delete key set, got {del_conflict_err:?}"
    );
    let survived = stack
        .native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec![s0_k.clone(), s1_k.clone()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(survived.len(), 2, "untargeted keys must remain untouched");
}

#[tokio::test]
async fn multi_shard_post_ack_visibility_after_writer_handoff_and_reader_replacement() {
    let store = Arc::new(FaultInjectingStore::new());
    let tenant = "tenant-wave34-c3";
    let principal = Principal::local(tenant.into()).unwrap();
    let ns = NamespaceRef {
        namespace: "ns-case3".into(),
        index: "default".into(),
    };
    let shard_count = 4usize;

    let placement_epoch1 = serde_json::to_vec(&json!({
        tenant: {
            "org_id": tenant,
            "cell_id": "cell-a",
            "placement_version": 1,
            "writer_fence_epoch": 1
        }
    }))
    .unwrap();
    let fence_a =
        Arc::new(CellPlacementFence::from_json("cell-a".into(), &placement_epoch1).unwrap());
    let writer_a = build_stack(
        store.clone(),
        "wave34-case3",
        "writer-cell-a",
        Some(Arc::clone(&fence_a)),
        4 * 1024 * 1024,
    );
    let record = create_sharded_ns(
        &writer_a.native,
        &writer_a.catalog,
        &principal,
        &ns,
        shard_count,
    )
    .await;

    let s0_a = key_for_shard("c3", 0, shard_count, 0);
    let s1_a = key_for_shard("c3", 1, shard_count, 0);
    let s2_a = key_for_shard("c3", 2, shard_count, 0);
    let s3_a = key_for_shard("c3", 3, shard_count, 0);
    let s0_del = key_for_shard("c3", 0, shard_count, 1);
    let s2_del = key_for_shard("c3", 2, shard_count, 1);

    // Writer A acknowledges initial multi-shard batch spanning all 4 shards.
    writer_a
        .native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    doc(&s0_a, [1.0, 0.0, 0.0, 0.0], "writer-a", 1),
                    doc(&s1_a, [0.0, 1.0, 0.0, 0.0], "writer-a", 1),
                    doc(&s2_a, [0.0, 0.0, 1.0, 0.0], "writer-a", 1),
                    doc(&s3_a, [0.0, 0.0, 0.0, 1.0], "writer-a", 1),
                    doc(&s0_del, [0.7, 0.7, 0.0, 0.0], "to-delete", 1),
                    doc(&s2_del, [0.0, 0.7, 0.7, 0.0], "to-delete", 1),
                ],
                idempotency_key: Some("wave34-c3-writer-a".into()),
            },
        )
        .await
        .unwrap();

    // Warm an existing reader's eventual snapshot cache prior to handoff.
    let warm_reader = build_stack(
        store.clone(),
        "wave34-case3",
        "warm-reader",
        None,
        4 * 1024 * 1024,
    );
    let warm_pre = warm_reader
        .native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some([1.0, 0.0, 0.0, 0.0].into()),
                text_query: None,
                top_k: 20,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(warm_pre.hits.len(), 6);

    // Fence Writer A and hand off tenant ownership to Cell B at writer_fence_epoch = 2.
    let placement_epoch2 = serde_json::to_vec(&json!({
        tenant: {
            "org_id": tenant,
            "cell_id": "cell-b",
            "placement_version": 2,
            "writer_fence_epoch": 2
        }
    }))
    .unwrap();
    fence_a.reload_from_json(&placement_epoch2).unwrap();
    let fence_b =
        Arc::new(CellPlacementFence::from_json("cell-b".into(), &placement_epoch2).unwrap());
    let writer_b = build_stack(
        store.clone(),
        "wave34-case3",
        "writer-cell-b",
        Some(fence_b),
        4 * 1024 * 1024,
    );

    // Stale Writer A must fail closed with Error::Fenced.
    let s1_stale = key_for_shard("c3", 1, shard_count, 1);
    let fenced_err = writer_a
        .native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc(&s1_stale, [0.5, 0.5, 0.0, 0.0], "stale-a", 99)],
                idempotency_key: Some("wave34-c3-stale-a".into()),
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(fenced_err, Error::Fenced | Error::GenerationConflict),
        "fenced writer A must fail with conflict/fenced, got {fenced_err:?}"
    );
    let engine_fence_err = writer_a
        .engine
        .claim_writer(&principal, &record.effective_shards()[0], "writer-cell-a")
        .await
        .unwrap_err();
    assert!(
        matches!(engine_fence_err, Error::Fenced),
        "engine claim_writer on fenced cell must fail with Error::Fenced, got {engine_fence_err:?}"
    );

    // Writer B takes over across all shards: updates s0_a, inserts s1_b & s3_b, deletes s0_del & s2_del.
    let s1_b = key_for_shard("c3", 1, shard_count, 2);
    let s3_b = key_for_shard("c3", 3, shard_count, 1);
    writer_b
        .native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    doc(&s0_a, [1.0, 0.0, 0.0, 0.0], "writer-b-updated", 2),
                    doc(&s1_b, [0.1, 0.9, 0.0, 0.0], "writer-b-new", 2),
                    doc(&s3_b, [0.0, 0.0, 0.1, 0.9], "writer-b-new", 2),
                ],
                idempotency_key: Some("wave34-c3-writer-b-upsert".into()),
            },
        )
        .await
        .unwrap();
    writer_b
        .native
        .delete(
            &principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec![s0_del.clone(), s2_del.clone()],
                idempotency_key: Some("wave34-c3-writer-b-delete".into()),
            },
        )
        .await
        .unwrap();

    // Spin up a completely fresh independent cold reader sharing only the backing ObjectStore.
    let cold_reader = build_stack(store, "wave34-case3", "cold-reader", None, 4 * 1024 * 1024);

    let expected_live: BTreeMap<String, (&str, i64)> = BTreeMap::from([
        (s0_a.clone(), ("writer-b-updated", 2)),
        (s1_a.clone(), ("writer-a", 1)),
        (s1_b.clone(), ("writer-b-new", 2)),
        (s2_a.clone(), ("writer-a", 1)),
        (s3_a.clone(), ("writer-a", 1)),
        (s3_b.clone(), ("writer-b-new", 2)),
    ]);
    let all_checked_keys = vec![
        s0_a.clone(),
        s1_a.clone(),
        s1_b.clone(),
        s2_a.clone(),
        s3_a.clone(),
        s3_b.clone(),
        s0_del.clone(),
        s2_del.clone(),
        s1_stale.clone(),
    ];

    // Cold reader point-lookup immediately sees every ACKed mutation and zero deleted/fenced keys.
    let cold_get = by_key(
        cold_reader
            .native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: all_checked_keys,
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap(),
    );
    assert_eq!(cold_get.len(), expected_live.len());
    for (k, (tag, rev)) in &expected_live {
        let doc = cold_get
            .get(k)
            .unwrap_or_else(|| panic!("missing ACKed key {k} on cold reader"));
        assert_eq!(doc.metadata["tag"], json!(tag));
        assert_eq!(doc.metadata["rev"], json!(rev));
    }
    assert!(!cold_get.contains_key(&s0_del));
    assert!(!cold_get.contains_key(&s2_del));
    assert!(!cold_get.contains_key(&s1_stale));

    // Cold reader immediately observes every ACKed mutation under BOTH Strong and Eventual
    // consistency (a cold reader's empty eventual cache reads the authoritative cut on first query).
    for consistency in [
        ReadConsistency::Strong,
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
    ] {
        let resp = cold_reader
            .native
            .query_with_options(
                &principal,
                NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Vector,
                    vector: Some([1.0, 0.0, 0.0, 0.0].into()),
                    text_query: None,
                    top_k: 20,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: false,
                },
                NativeQueryOptions {
                    consistency,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let keys: BTreeSet<String> = resp.hits.iter().map(|h| h.key.clone()).collect();
        let expected_keys: BTreeSet<String> = expected_live.keys().cloned().collect();
        assert_eq!(
            keys, expected_keys,
            "cold reader consistency {consistency:?} lost ACKed mutations"
        );
        for hit in &resp.hits {
            let meta = hit.metadata.as_ref().unwrap();
            let (tag, rev) = expected_live[&hit.key];
            assert_eq!(meta["tag"], json!(tag));
            assert_eq!(meta["rev"], json!(rev));
        }
    }

    // Warm reader's Strong query bypasses its pre-handoff eventual snapshot cache and sees
    // all post-handoff mutations immediately with zero lost ACKs.
    let warm_strong = warm_reader
        .native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some([1.0, 0.0, 0.0, 0.0].into()),
                text_query: None,
                top_k: 20,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Strong,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let warm_keys: BTreeSet<String> = warm_strong.hits.iter().map(|h| h.key.clone()).collect();
    assert_eq!(
        warm_keys,
        expected_live.keys().cloned().collect::<BTreeSet<_>>()
    );
    for hit in &warm_strong.hits {
        let meta = hit.metadata.as_ref().unwrap();
        let (tag, rev) = expected_live[&hit.key];
        assert_eq!(meta["tag"], json!(tag));
        assert_eq!(meta["rev"], json!(rev));
    }
    assert!(!warm_keys.contains(&s0_del));
    assert!(!warm_keys.contains(&s2_del));
    assert!(!warm_keys.contains(&s1_stale));

    // Before staleness expires, warm_reader's Eventual cache still serves the pre-handoff cut.
    let warm_stale = warm_reader
        .native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some([1.0, 0.0, 0.0, 0.0].into()),
                text_query: None,
                top_k: 20,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let warm_stale_by_key: BTreeMap<String, _> = warm_stale
        .hits
        .iter()
        .map(|h| (h.key.clone(), h.metadata.as_ref().unwrap()))
        .collect();
    assert_eq!(warm_stale_by_key[&s0_a]["tag"], json!("writer-a"));
    assert_eq!(warm_stale_by_key[&s0_a]["rev"], json!(1));
    assert!(warm_stale_by_key.contains_key(&s0_del));
    assert!(warm_stale_by_key.contains_key(&s2_del));

    // After deterministic staleness expiration, Eventual consistency refreshes from S3 and
    // observes the post-handoff live set with exact tag/rev and zero deleted/fenced keys.
    warm_reader
        .engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(60));
    let warm_refreshed = warm_reader
        .native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns,
                mode: NativeQueryMode::Vector,
                vector: Some([1.0, 0.0, 0.0, 0.0].into()),
                text_query: None,
                top_k: 20,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 100,
                },
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let refreshed_keys: BTreeSet<String> =
        warm_refreshed.hits.iter().map(|h| h.key.clone()).collect();
    assert_eq!(
        refreshed_keys,
        expected_live.keys().cloned().collect::<BTreeSet<_>>()
    );
    for hit in &warm_refreshed.hits {
        let meta = hit.metadata.as_ref().unwrap();
        let (tag, rev) = expected_live[&hit.key];
        assert_eq!(meta["tag"], json!(tag));
        assert_eq!(meta["rev"], json!(rev));
    }
    assert!(!refreshed_keys.contains(&s0_del));
    assert!(!refreshed_keys.contains(&s2_del));
    assert!(!refreshed_keys.contains(&s1_stale));
}

#[tokio::test]
async fn multi_shard_lost_acknowledgment_after_durable_write_reconciles_without_duplicate_slot() {
    let store = Arc::new(FaultInjectingStore::new());
    let stack = build_stack(
        store.clone(),
        "wave34-case4",
        "writer-case4",
        None,
        4 * 1024 * 1024,
    );
    let principal = Principal::local("tenant-wave34-c4".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "ns-case4".into(),
        index: "default".into(),
    };
    let shard_count = 4usize;
    let record =
        create_sharded_ns(&stack.native, &stack.catalog, &principal, &ns, shard_count).await;
    let shards = record.effective_shards();
    let shard0 = shards[0].index.clone();
    let shard1 = shards[1].index.clone();

    let s0_seed = key_for_shard("c4seed", 0, shard_count, 0);
    let s1_seed = key_for_shard("c4seed", 1, shard_count, 0);
    stack
        .native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    doc(&s0_seed, [0.5, 0.5, 0.0, 0.0], "seed", 1),
                    doc(&s1_seed, [0.0, 0.5, 0.5, 0.0], "seed", 1),
                ],
                idempotency_key: Some("wave34-c4-seed".into()),
            },
        )
        .await
        .unwrap();

    // Subcase A: Lost slot ACK (`apply_before_fail = true`) on shard 1 with healthy `get_opts`.
    // `write_immutable` reconciles in-call via readback and returns `Ok(())` without a duplicate PUT;
    // an identical replay also preserves the single WAL slot.
    let s0_before_a = store.slot_puts_for(&shard0);
    let s1_before_a = store.slot_puts_for(&shard1);
    let s0_att_before_a = store.slot_put_attempts_for(&shard0);
    let s1_att_before_a = store.slot_put_attempts_for(&shard1);
    assert!(s0_before_a >= 1);
    assert!(s1_before_a >= 1);

    let s0_a = key_for_shard("c4a", 0, shard_count, 0);
    let s1_a = key_for_shard("c4a", 1, shard_count, 0);
    let req_a = NativeUpsertRequest {
        namespace: ns.clone(),
        documents: vec![
            doc(&s0_a, [1.0, 0.0, 0.0, 0.0], "subcase-a-s0", 2),
            doc(&s1_a, [0.0, 1.0, 0.0, 0.0], "subcase-a-s1", 2),
        ],
        idempotency_key: Some("wave34-c4-lost-ack-a".into()),
    };

    store.arm_slot_fault(
        Some((shard0.clone(), s0_before_a + 1)),
        shard1.clone(),
        4,
        true,
    );
    stack
        .native
        .upsert(&principal, req_a.clone())
        .await
        .unwrap();
    assert!(!store.gate_timed_out.load(Ordering::SeqCst));
    assert!(store.injected_faults() >= 1);
    assert_eq!(store.applied_faults(), 1);
    assert_eq!(store.readback_faults(), 0);
    assert_eq!(store.slot_puts_for(&shard0), s0_before_a + 1);
    assert_eq!(store.slot_put_attempts_for(&shard0), s0_att_before_a + 1);
    assert_eq!(
        store.slot_puts_for(&shard1),
        s1_before_a + 1,
        "write_immutable readback reconciliation must not issue a duplicate WAL slot PUT"
    );
    assert_eq!(
        store.slot_put_attempts_for(&shard1),
        s1_att_before_a + 1,
        "write_immutable readback reconciliation must issue exactly 1 slot PUT attempt on shard 1"
    );

    store.clear_fault();
    stack.native.upsert(&principal, req_a).await.unwrap();
    assert_eq!(store.slot_puts_for(&shard0), s0_before_a + 1);
    assert_eq!(store.slot_put_attempts_for(&shard0), s0_att_before_a + 1);
    assert_eq!(
        store.slot_puts_for(&shard1),
        s1_before_a + 1,
        "idempotent replay after in-call reconciliation must not issue a duplicate WAL slot PUT"
    );
    assert_eq!(
        store.slot_put_attempts_for(&shard1),
        s1_att_before_a + 1,
        "idempotent replay after in-call reconciliation must issue 0 additional slot PUT attempts"
    );

    // Subcase B: Lost slot ACK (`apply_before_fail = true`) + transient readback failure (`get_opts`)
    // on shard 1 -> caller receives a transient/unknown-outcome error, and retrying with the same
    // idempotency_key + payload reconciles cleanly without issuing a duplicate WAL slot PUT.
    let s0_before_b = store.slot_puts_for(&shard0);
    let s1_before_b = store.slot_puts_for(&shard1);
    let s0_att_before_b = store.slot_put_attempts_for(&shard0);
    let s1_att_before_b = store.slot_put_attempts_for(&shard1);
    let faults_before_b = store.injected_faults();
    let applied_before_b = store.applied_faults();
    let readback_before_b = store.readback_faults();

    let s0_b = key_for_shard("c4b", 0, shard_count, 0);
    let s1_b = key_for_shard("c4b", 1, shard_count, 0);
    let req_b = NativeUpsertRequest {
        namespace: ns.clone(),
        documents: vec![
            doc(&s0_b, [0.8, 0.2, 0.0, 0.0], "subcase-b-s0", 3),
            doc(&s1_b, [0.2, 0.8, 0.0, 0.0], "subcase-b-s1", 3),
        ],
        idempotency_key: Some("wave34-c4-lost-ack-b".into()),
    };

    store.arm_slot_fault_with_readback(
        Some((shard0.clone(), s0_before_b + 1)),
        shard1.clone(),
        4,
        true,
        8,
    );
    let err = stack
        .native
        .upsert(&principal, req_b.clone())
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::ObjectStorage { .. } | Error::Dependency(_) | Error::UnknownOutcome
        ),
        "expected transient/unknown-outcome error when both slot ACK and readback fail, got {err:?}"
    );
    assert!(!store.gate_timed_out.load(Ordering::SeqCst));
    assert!(store.injected_faults() >= faults_before_b + 2);
    assert_eq!(store.applied_faults(), applied_before_b + 1);
    assert!(
        store.readback_faults() > readback_before_b,
        "expected transient get_opts readback fault to trigger during subcase B"
    );
    assert_eq!(store.slot_puts_for(&shard0), s0_before_b + 1);
    assert_eq!(store.slot_put_attempts_for(&shard0), s0_att_before_b + 1);
    assert_eq!(
        store.slot_puts_for(&shard1),
        s1_before_b + 1,
        "shard 1 durable PUT must have completed on storage before the lost-ACK + readback error"
    );
    assert_eq!(
        store.slot_put_attempts_for(&shard1),
        s1_att_before_b + 1,
        "initial subcase B attempt must issue exactly 1 slot PUT attempt on shard 1"
    );

    store.clear_fault();
    stack.native.upsert(&principal, req_b).await.unwrap();
    assert_eq!(
        store.slot_puts_for(&shard0),
        s0_before_b + 1,
        "idempotent retry must not issue a duplicate WAL slot PUT on shard 0"
    );
    assert_eq!(
        store.slot_put_attempts_for(&shard0),
        s0_att_before_b + 1,
        "idempotent retry must issue 0 additional slot PUT attempts on shard 0"
    );
    assert_eq!(
        store.slot_puts_for(&shard1),
        s1_before_b + 1,
        "caller retry reconciliation after lost ACK must not issue a duplicate WAL slot PUT on shard 1"
    );
    assert_eq!(
        store.slot_put_attempts_for(&shard1),
        s1_att_before_b + 1,
        "write_immutable reconciles via readback on caller retry with 0 additional slot PUT attempts"
    );

    let expected: BTreeMap<String, (&str, i64)> = BTreeMap::from([
        (s0_seed.clone(), ("seed", 1)),
        (s1_seed.clone(), ("seed", 1)),
        (s0_a.clone(), ("subcase-a-s0", 2)),
        (s1_a.clone(), ("subcase-a-s1", 2)),
        (s0_b.clone(), ("subcase-b-s0", 3)),
        (s1_b.clone(), ("subcase-b-s1", 3)),
    ]);

    let strong_get = by_key(
        stack
            .native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: expected.keys().cloned().collect(),
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap(),
    );
    assert_eq!(strong_get.len(), expected.len());
    for (k, (tag, rev)) in &expected {
        let doc = &strong_get[k];
        assert_eq!(doc.metadata["tag"], json!(tag));
        assert_eq!(doc.metadata["rev"], json!(rev));
    }

    let strong_query = stack
        .native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns,
                mode: NativeQueryMode::Vector,
                vector: Some([1.0, 0.0, 0.0, 0.0].into()),
                text_query: None,
                top_k: 20,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Strong,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let hit_keys: BTreeSet<String> = strong_query.hits.iter().map(|h| h.key.clone()).collect();
    assert_eq!(hit_keys, expected.keys().cloned().collect::<BTreeSet<_>>());
    for hit in &strong_query.hits {
        let meta = hit.metadata.as_ref().unwrap();
        let (tag, rev) = expected[&hit.key];
        assert_eq!(meta["tag"], json!(tag));
        assert_eq!(meta["rev"], json!(rev));
    }
}
