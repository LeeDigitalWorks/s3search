//! Online `Api::execute_online_rebalance` integration rehearsal suite.
//!
//! Exercises real `Api` / `NativeApi` / `ObjectCatalog` / `Engine` execution across:
//! 1. Concurrent `4 -> 8` online split with live upserts, overwrites, deletes, point reads,
//!    `ListVectors`, and vector search queries.
//! 2. Targeted `plan_hot_shard_split` (`4 -> 5`) chained with `plan_rebalance_balanced` (`5 -> 8`),
//!    verifying untouched non-donating shards stay unmutated during targeted splits.
//! 3. Fault injection across every `RebalanceFaultPoint`, stale/conflicting fencing tokens, and
//!    pre-reclaim delete/overwrite non-resurrection before idempotent `reclaim_moved_source_keys`.

use async_trait::async_trait;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use s3search::{
    Error,
    api::{
        Api, ApiConfig, ApiResponse, NativeApi,
        native::{
            NamespaceRef, NativeDeleteRequest, NativeGetRequest, NativeQueryMode,
            NativeQueryRequest, NativeUpsertRequest,
        },
        rebalance::{RebalanceFaultPoint, RebalanceOptions},
    },
    catalog::{
        BucketRecord, BucketScopeFilter, Catalog, CatalogError, CatalogResult,
        CommittedRebalanceReceipt, IndexRecord, ListRequest, ObjectCatalog, Page, PartitionMove,
        PendingRebalance, PendingRebalancePhase, RebalancePlan, RebalanceStaging, TagTarget,
        VirtualPartitionMap,
    },
    engine::{Engine, Principal},
    metadata::object::ObjectMetadata,
    model::{Document, FORMAT_VERSION, IndexSchema, Metric},
    storage::ObjectStoreBlob,
    text::FusionStrategy,
};
use s3v_format::ShardRouting;
use s3v_query::compare_search_hits;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::sync::{Mutex, Notify};

#[derive(Debug)]
struct InjectedStoreError(&'static str);

impl fmt::Display for InjectedStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for InjectedStoreError {}

struct WalPauseHook {
    predicate: Arc<dyn Fn(&str) -> bool + Send + Sync>,
    skip_hits: AtomicUsize,
    entered: Option<tokio::sync::oneshot::Sender<()>>,
    release: tokio::sync::oneshot::Receiver<()>,
}

struct WalFailRule {
    needle: String,
    skip_puts: AtomicUsize,
    remaining_failures: AtomicUsize,
}

struct FaultingObjectStore {
    inner: Arc<dyn ObjectStore>,
    pause_wal: std::sync::Mutex<Option<WalPauseHook>>,
    pause_get: std::sync::Mutex<Vec<WalPauseHook>>,
    get_locations: std::sync::Mutex<Vec<String>>,
    fail_wal: std::sync::Mutex<Option<Arc<WalFailRule>>>,
    fail_get: std::sync::Mutex<Option<Arc<WalFailRule>>>,
}

impl fmt::Display for FaultingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("faulting-object-store")
    }
}

impl fmt::Debug for FaultingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FaultingObjectStore")
            .finish_non_exhaustive()
    }
}

impl FaultingObjectStore {
    fn new(inner: Arc<dyn ObjectStore>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            pause_wal: std::sync::Mutex::new(None),
            pause_get: std::sync::Mutex::new(Vec::new()),
            get_locations: std::sync::Mutex::new(Vec::new()),
            fail_wal: std::sync::Mutex::new(None),
            fail_get: std::sync::Mutex::new(None),
        })
    }

    fn count_gets_ending_with(&self, suffix: &str) -> usize {
        self.get_locations
            .lock()
            .unwrap()
            .iter()
            .filter(|loc| loc.ends_with(suffix))
            .count()
    }

    fn arm_pause_wal_once(
        &self,
        shard_id: &str,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let needle = format!("/indexes/{shard_id}/wal/");
        self.arm_pause_wal_predicate_once(move |loc| loc.contains(&needle))
    }

    fn arm_pause_staged_wal_once(
        &self,
        source_shard_id: &str,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let source_needle = format!("/indexes/{source_shard_id}/");
        self.arm_pause_wal_predicate_once(move |loc| {
            !loc.contains(&source_needle)
                && ((loc.contains("/wal/slots/") && !loc.ends_with("/00000000000000000001"))
                    || (loc.contains("/wal/") && !loc.contains("/wal/slots/")))
        })
    }

    fn arm_pause_wal_predicate_once<F>(
        &self,
        predicate: F,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    )
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        *self.pause_wal.lock().unwrap() = Some(WalPauseHook {
            predicate: Arc::new(predicate),
            skip_hits: AtomicUsize::new(0),
            entered: Some(entered_tx),
            release: release_rx,
        });
        (entered_rx, release_tx)
    }

    fn arm_pause_get_predicate_once<F>(
        &self,
        predicate: F,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    )
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        self.arm_pause_get_after_skips(0, predicate)
    }

    fn arm_pause_get_after_skips<F>(
        &self,
        skip_hits: usize,
        predicate: F,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    )
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        self.pause_get.lock().unwrap().push(WalPauseHook {
            predicate: Arc::new(predicate),
            skip_hits: AtomicUsize::new(skip_hits),
            entered: Some(entered_tx),
            release: release_rx,
        });
        (entered_rx, release_tx)
    }

    fn arm_fail_wal_put(&self, shard_id: &str, skip_puts: usize, failures: usize) {
        self.arm_fail_put_needle(&format!("/indexes/{shard_id}/wal/"), skip_puts, failures);
    }

    fn arm_fail_put_needle(&self, needle: &str, skip_puts: usize, failures: usize) {
        *self.fail_wal.lock().unwrap() = Some(Arc::new(WalFailRule {
            needle: needle.to_owned(),
            skip_puts: AtomicUsize::new(skip_puts),
            remaining_failures: AtomicUsize::new(failures),
        }));
    }

    fn arm_fail_get_needle(&self, needle: &str, skip_gets: usize, failures: usize) {
        *self.fail_get.lock().unwrap() = Some(Arc::new(WalFailRule {
            needle: needle.to_owned(),
            skip_puts: AtomicUsize::new(skip_gets),
            remaining_failures: AtomicUsize::new(failures),
        }));
    }

    fn should_inject_failure(slot: &std::sync::Mutex<Option<Arc<WalFailRule>>>, loc: &str) -> bool {
        let rule = {
            let guard = slot.lock().unwrap();
            guard.as_ref().filter(|r| loc.contains(&r.needle)).cloned()
        };
        if let Some(rule) = rule {
            let skip = rule
                .skip_puts
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1));
            if skip.is_err()
                && rule
                    .remaining_failures
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1))
                    .is_ok()
            {
                return true;
            }
        }
        false
    }
}

#[async_trait]
impl ObjectStore for FaultingObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        let loc = location.as_ref();

        let hook = {
            let mut guard = self.pause_wal.lock().unwrap();
            if guard.as_ref().is_some_and(|h| (h.predicate)(loc)) {
                guard.take()
            } else {
                None
            }
        };
        if let Some(mut h) = hook {
            if let Some(entered) = h.entered.take() {
                let _ = entered.send(());
            }
            let _ = h.release.await;
        }

        if Self::should_inject_failure(&self.fail_wal, loc) {
            return Err(object_store::Error::Generic {
                store: "faulting_object_store",
                source: Box::new(InjectedStoreError("injected shard wal put failure")),
            });
        }

        self.inner.put_opts(location, payload, options).await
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
        let loc = location.as_ref();
        self.get_locations.lock().unwrap().push(loc.to_owned());
        let hook = {
            let mut guard = self.pause_get.lock().unwrap();
            guard
                .iter()
                .position(|h| {
                    (h.predicate)(loc)
                        && h.skip_hits
                            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1))
                            .is_err()
                })
                .map(|pos| guard.remove(pos))
        };
        if let Some(mut h) = hook {
            if let Some(entered) = h.entered.take() {
                let _ = entered.send(());
            }
            let _ = h.release.await;
        }
        if Self::should_inject_failure(&self.fail_get, loc) {
            return Err(object_store::Error::Generic {
                store: "faulting_object_store",
                source: Box::new(InjectedStoreError("injected storage get failure")),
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

type CutoverGate = (
    tokio::sync::oneshot::Sender<()>,
    tokio::sync::oneshot::Receiver<()>,
);

struct UnknownCommitCatalog {
    inner: Arc<ObjectCatalog>,
    fail_commit_unknown_once: AtomicBool,
    competing_plan_on_unknown: std::sync::Mutex<Option<(String, RebalancePlan)>>,
    cutover_gate: std::sync::Mutex<Option<CutoverGate>>,
}

impl UnknownCommitCatalog {
    fn new(inner: Arc<ObjectCatalog>, fail_commit_unknown_once: bool) -> Arc<Self> {
        Arc::new(Self {
            inner,
            fail_commit_unknown_once: AtomicBool::new(fail_commit_unknown_once),
            competing_plan_on_unknown: std::sync::Mutex::new(None),
            cutover_gate: std::sync::Mutex::new(None),
        })
    }

    fn arm_cutover_gate(
        &self,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        *self.cutover_gate.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((entered_tx, release_rx));
        (entered_rx, release_tx)
    }

    fn with_competing_commit_on_unknown(
        inner: Arc<ObjectCatalog>,
        competing_token: String,
        competing_plan: RebalancePlan,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner,
            fail_commit_unknown_once: AtomicBool::new(true),
            competing_plan_on_unknown: std::sync::Mutex::new(Some((
                competing_token,
                competing_plan,
            ))),
            cutover_gate: std::sync::Mutex::new(None),
        })
    }
}

#[async_trait]
impl Catalog for UnknownCommitCatalog {
    async fn list_retired_indexes(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        self.inner.list_retired_indexes(tenant, request).await
    }

    async fn complete_index_retirement(
        &self,
        tenant: &str,
        expected: &s3search::model::IndexId,
    ) -> CatalogResult<()> {
        self.inner.complete_index_retirement(tenant, expected).await
    }

    async fn guarded_delete_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected: &s3search::model::IndexId,
    ) -> CatalogResult<()> {
        self.inner
            .guarded_delete_index(tenant, bucket, name, expected)
            .await
    }

    async fn guarded_delete_bucket(
        &self,
        tenant: &str,
        name: &str,
        expected_bucket_id: &str,
    ) -> CatalogResult<()> {
        self.inner
            .guarded_delete_bucket(tenant, name, expected_bucket_id)
            .await
    }

    async fn create_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
        self.inner.create_bucket(tenant, name).await
    }

    async fn get_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
        self.inner.get_bucket(tenant, name).await
    }

    async fn list_buckets(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<BucketRecord>> {
        self.inner.list_buckets(tenant, request).await
    }

    async fn list_buckets_scoped(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
        filter: BucketScopeFilter<'_>,
    ) -> CatalogResult<Page<BucketRecord>> {
        self.inner
            .list_buckets_scoped(tenant, request, filter)
            .await
    }

    async fn create_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
    ) -> CatalogResult<IndexRecord> {
        self.inner.create_index(tenant, bucket, name, schema).await
    }

    async fn create_index_with_metadata_config(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
    ) -> CatalogResult<IndexRecord> {
        self.inner
            .create_index_with_metadata_config(
                tenant,
                bucket,
                name,
                schema,
                non_filterable_metadata_keys,
            )
            .await
    }

    async fn create_sharded_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: usize,
    ) -> CatalogResult<IndexRecord> {
        self.inner
            .create_sharded_index(
                tenant,
                bucket,
                name,
                schema,
                non_filterable_metadata_keys,
                shard_count,
            )
            .await
    }

    async fn create_sharded_index_with_routing(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: usize,
        shard_routing: ShardRouting,
    ) -> CatalogResult<IndexRecord> {
        self.inner
            .create_sharded_index_with_routing(
                tenant,
                bucket,
                name,
                schema,
                non_filterable_metadata_keys,
                shard_count,
                shard_routing,
            )
            .await
    }

    async fn create_sharded_index_with_virtual_partitions(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: usize,
        virtual_partitions: usize,
        shard_routing: ShardRouting,
    ) -> CatalogResult<IndexRecord> {
        self.inner
            .create_sharded_index_with_virtual_partitions(
                tenant,
                bucket,
                name,
                schema,
                non_filterable_metadata_keys,
                shard_count,
                virtual_partitions,
                shard_routing,
            )
            .await
    }

    async fn prepare_index_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        plan: &RebalancePlan,
    ) -> CatalogResult<RebalanceStaging> {
        self.inner
            .prepare_index_rebalance(
                tenant,
                bucket,
                name,
                expected_map_version,
                fencing_token,
                plan,
            )
            .await
    }

    async fn begin_index_rebalance_cutover(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        expected_executor_epoch: u64,
    ) -> CatalogResult<PendingRebalance> {
        let gate = self
            .cutover_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some((entered_tx, release_rx)) = gate {
            let _ = entered_tx.send(());
            let _ = release_rx.await;
        }
        self.inner
            .begin_index_rebalance_cutover(
                tenant,
                bucket,
                name,
                expected_map_version,
                fencing_token,
                expected_executor_epoch,
            )
            .await
    }

    async fn commit_index_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        expected_executor_epoch: u64,
    ) -> CatalogResult<IndexRecord> {
        if self.fail_commit_unknown_once.swap(false, Ordering::SeqCst) {
            let competing = self
                .competing_plan_on_unknown
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some((competing_token, competing_plan)) = competing {
                let _ = self
                    .inner
                    .abort_index_rebalance(
                        tenant,
                        bucket,
                        name,
                        expected_map_version,
                        fencing_token,
                        None,
                    )
                    .await?;
                let staging = self
                    .inner
                    .prepare_index_rebalance(
                        tenant,
                        bucket,
                        name,
                        expected_map_version,
                        &competing_token,
                        &competing_plan,
                    )
                    .await?;
                let cutover = self
                    .inner
                    .begin_index_rebalance_cutover(
                        tenant,
                        bucket,
                        name,
                        expected_map_version,
                        &competing_token,
                        staging.pending.executor_epoch,
                    )
                    .await?;
                let _ = self
                    .inner
                    .commit_index_rebalance(
                        tenant,
                        bucket,
                        name,
                        expected_map_version,
                        &competing_token,
                        cutover.executor_epoch,
                    )
                    .await?;
                return Err(CatalogError::UnknownOutcome);
            }
            // Persist commit remotely, then inject UnknownOutcome so API reconciliation is exercised.
            let res = self
                .inner
                .commit_index_rebalance(
                    tenant,
                    bucket,
                    name,
                    expected_map_version,
                    fencing_token,
                    expected_executor_epoch,
                )
                .await;
            let _ = res?;
            return Err(CatalogError::UnknownOutcome);
        }
        self.inner
            .commit_index_rebalance(
                tenant,
                bucket,
                name,
                expected_map_version,
                fencing_token,
                expected_executor_epoch,
            )
            .await
    }

    async fn abort_index_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected_map_version: u64,
        fencing_token: &str,
        expected_executor_epoch: Option<u64>,
    ) -> CatalogResult<Vec<s3search::model::IndexId>> {
        self.inner
            .abort_index_rebalance(
                tenant,
                bucket,
                name,
                expected_map_version,
                fencing_token,
                expected_executor_epoch,
            )
            .await
    }

    async fn get_pending_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<Option<PendingRebalance>> {
        self.inner.get_pending_rebalance(tenant, bucket, name).await
    }

    async fn put_bucket_policy(
        &self,
        tenant: &str,
        bucket: &str,
        policy: String,
    ) -> CatalogResult<()> {
        self.inner.put_bucket_policy(tenant, bucket, policy).await
    }

    async fn get_bucket_policy(&self, tenant: &str, bucket: &str) -> CatalogResult<Option<String>> {
        self.inner.get_bucket_policy(tenant, bucket).await
    }

    async fn delete_bucket_policy(&self, tenant: &str, bucket: &str) -> CatalogResult<()> {
        self.inner.delete_bucket_policy(tenant, bucket).await
    }

    async fn tag_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
        tags: BTreeMap<String, String>,
    ) -> CatalogResult<()> {
        self.inner.tag_resource(tenant, target, tags).await
    }

    async fn untag_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
        tag_keys: &[String],
    ) -> CatalogResult<()> {
        self.inner.untag_resource(tenant, target, tag_keys).await
    }

    async fn list_tags_for_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
    ) -> CatalogResult<BTreeMap<String, String>> {
        self.inner.list_tags_for_resource(tenant, target).await
    }

    async fn get_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> CatalogResult<IndexRecord> {
        self.inner.get_index(tenant, bucket, name).await
    }

    async fn list_indexes(
        &self,
        tenant: &str,
        bucket: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        self.inner.list_indexes(tenant, bucket, request).await
    }
}

struct OnlineHarness {
    store: Arc<dyn ObjectStore>,
    api: Arc<Api>,
    native: Arc<NativeApi>,
    catalog: Arc<ObjectCatalog>,
    engine: Arc<Engine>,
    principal: Principal,
}

impl OnlineHarness {
    async fn new(tenant: &str) -> Self {
        Self::with_store(tenant, Arc::new(InMemory::new())).await
    }

    async fn with_store(tenant: &str, store: Arc<dyn ObjectStore>) -> Self {
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "rebal-test", None).unwrap());
        let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
        let catalog = Arc::new(
            ObjectCatalog::new(store.clone(), "rebal-test", None, metadata.clone())
                .unwrap()
                .with_bucket_pool(pool),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(8 * 1024 * 1024));
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "rebalance_test_writer".into(),
                },
            )
            .unwrap(),
        );
        let native = Arc::new(NativeApi::new(api.clone()));
        let principal = Principal::local(tenant.into()).unwrap();
        catalog.create_bucket(tenant, "bkt").await.unwrap();
        Self {
            store,
            api,
            native,
            catalog,
            engine,
            principal,
        }
    }
}

fn test_doc(key: &str, seed: usize, tag: &str) -> Document {
    let mut prng = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut next_f32 = || -> f32 {
        prng ^= prng << 13;
        prng ^= prng >> 7;
        prng ^= prng << 17;
        ((prng & 0xFFFF) as f32 / 32_768.0) - 1.0
    };
    let mut vec = vec![0.0_f32; 8];
    vec[seed % 8] += 2.0;
    for slot in &mut vec {
        *slot += next_f32() * 0.25;
    }
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for slot in &mut vec {
        *slot /= norm;
    }
    Document {
        key: key.to_owned(),
        vector: vec,
        metadata: BTreeMap::from([("tag".into(), json!(tag)), ("seed".into(), json!(seed))]),
        text: None,
    }
}

async fn list_all_keys_s3vectors(
    api: &Api,
    principal: &Principal,
    bucket: &str,
    index: &str,
) -> Vec<String> {
    let mut keys = Vec::new();
    let mut next_token: Option<String> = None;
    loop {
        let mut body = json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "maxResults": 25,
        });
        if let Some(tok) = &next_token {
            body["nextToken"] = json!(tok);
        }
        let resp: ApiResponse = api
            .dispatch(
                principal,
                "ListVectors",
                &serde_json::to_vec(&body).unwrap(),
            )
            .await;
        assert_eq!(
            resp.status, 200,
            "ListVectors failed ({}): {}",
            resp.status, resp.body
        );
        for item in resp.body["vectors"].as_array().unwrap() {
            keys.push(item["key"].as_str().unwrap().to_owned());
        }
        next_token = resp
            .body
            .get("nextToken")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if next_token.is_none() {
            break;
        }
    }
    keys
}

fn reference_top_k(
    truth: &BTreeMap<String, Document>,
    query_vec: &[f32],
    top_k: usize,
) -> Vec<(String, f64)> {
    let mut scored: Vec<s3v_query::SearchHit> = truth
        .values()
        .map(|doc| {
            let dot: f64 = query_vec
                .iter()
                .zip(&doc.vector)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let dist = 1.0 - dot;
            s3v_query::SearchHit {
                key: doc.key.clone(),
                distance: dist,
                sequence: 0,
            }
        })
        .collect();
    scored.sort_by(compare_search_hits);
    scored.truncate(top_k);
    scored.into_iter().map(|h| (h.key, h.distance)).collect()
}

async fn assert_full_parity_and_clean_shards(
    harness: &OnlineHarness,
    ns: &NamespaceRef,
    committed: &IndexRecord,
    truth: &BTreeMap<String, Document>,
    deleted_keys: &[String],
) {
    // 1. Every live key matches via GetVectors, and every deleted key is absent.
    let live_keys: Vec<String> = truth.keys().cloned().collect();
    for chunk in live_keys.chunks(100) {
        let fetched = harness
            .native
            .get(
                &harness.principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: chunk.to_vec(),
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        let got_by_key: BTreeMap<String, Document> =
            fetched.into_iter().map(|d| (d.key.clone(), d)).collect();
        for key in chunk {
            let got = got_by_key
                .get(key)
                .unwrap_or_else(|| panic!("missing live key {key} after rebalance"));
            assert_eq!(got, &truth[key], "document mismatch for {key}");
        }
    }
    if !deleted_keys.is_empty() {
        for chunk in deleted_keys.chunks(100) {
            let fetched = harness
                .native
                .get(
                    &harness.principal,
                    NativeGetRequest {
                        namespace: ns.clone(),
                        keys: chunk.to_vec(),
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                )
                .await
                .unwrap();
            assert!(
                fetched.is_empty(),
                "deleted keys resurrected via GetVectors: {fetched:?}"
            );
        }
    }

    // 2. ListVectors matches truth keys in ascending order with zero duplicates/zombies.
    let listed =
        list_all_keys_s3vectors(&harness.api, &harness.principal, &ns.namespace, &ns.index).await;
    assert_eq!(listed, live_keys, "ListVectors parity mismatch");

    // 3. Vector query top-k parity against single-shard brute-force reference.
    for probe_seed in [3usize, 17, 41] {
        let qvec = test_doc("probe", probe_seed, "probe").vector;
        let expected = reference_top_k(truth, &qvec, 10);
        let resp = harness
            .native
            .query(
                &harness.principal,
                NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Vector,
                    vector: Some(qvec),
                    text_query: None,
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: false,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        let actual: Vec<(String, f64)> = resp
            .hits
            .iter()
            .map(|h| (h.key.clone(), h.distance.unwrap()))
            .collect();
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_eq!(a.0, e.0, "query rank key mismatch");
            assert!(
                (a.1 - e.1).abs() < 1e-4,
                "distance mismatch for {}: {} vs {}",
                a.0,
                a.1,
                e.1
            );
        }
    }

    // 4. Every key physically persisted on shard i is owned by shard i under committed map.
    let mut stored_total = 0usize;
    for (shard_idx, shard_id) in committed.effective_shards().iter().enumerate() {
        let read = harness
            .engine
            .read(&harness.principal, shard_id)
            .await
            .unwrap();
        for key in read.records.keys() {
            assert_eq!(
                committed.shard_for_key(key),
                shard_idx,
                "key {key} left behind on non-owning shard {shard_idx}"
            );
        }
        stored_total += read.records.len();
    }
    assert_eq!(stored_total, truth.len());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn online_split_4_to_8_under_concurrent_writes_and_reads() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let harness =
        Arc::new(OnlineHarness::with_store("tenant-split-4to8", fault_store.clone()).await);
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let initial = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::HashTag,
        )
        .await
        .unwrap();
    let old_shard_ids = initial.shard_ids.clone();
    let old_shard_buckets = initial.shard_buckets.clone();

    let mut init_docs = Vec::new();
    let truth = Arc::new(Mutex::new(BTreeMap::<String, Document>::new()));
    let deleted_keys = Arc::new(Mutex::new(Vec::<String>::new()));

    for i in 0..60 {
        let doc = test_doc(&format!("k-{i:04}"), i, "init");
        init_docs.push(doc.clone());
        truth.lock().await.insert(doc.key.clone(), doc);
    }
    for shard_ord in 0..4 {
        let doc = test_doc(&format!("s{shard_ord}__pinned"), 1000 + shard_ord, "pinned");
        init_docs.push(doc.clone());
        truth.lock().await.insert(doc.key.clone(), doc);
    }
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: init_docs,
                idempotency_key: Some("seed-init".into()),
            },
        )
        .await
        .unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let staging_window = Arc::new(AtomicBool::new(false));
    let v2_window = Arc::new(AtomicBool::new(false));
    let writes_during_staging = Arc::new(AtomicUsize::new(0));
    let reads_during_staging = Arc::new(AtomicUsize::new(0));
    let writes_after_v2 = Arc::new(AtomicUsize::new(0));
    let reads_after_v2 = Arc::new(AtomicUsize::new(0));
    let staging_ops_ready = Arc::new(Notify::new());
    let post_v2_ops_ready = Arc::new(Notify::new());
    let writer_started = Arc::new(Notify::new());
    let reader_started = Arc::new(Notify::new());
    let writer_harness = Arc::clone(&harness);
    let writer_ns = ns.clone();
    let writer_truth = Arc::clone(&truth);
    let writer_deleted = Arc::clone(&deleted_keys);
    let writer_stop = Arc::clone(&stop);
    let writer_staging = Arc::clone(&staging_window);
    let writer_v2 = Arc::clone(&v2_window);
    let writer_staging_count = Arc::clone(&writes_during_staging);
    let writer_v2_count = Arc::clone(&writes_after_v2);
    let writer_staging_notify = Arc::clone(&staging_ops_ready);
    let writer_v2_notify = Arc::clone(&post_v2_ops_ready);
    let writer_ready = Arc::clone(&writer_started);
    let writer_task = tokio::spawn(async move {
        let mut step = 0usize;
        while !writer_stop.load(Ordering::Relaxed) || step < 24 {
            let in_staging = writer_staging.load(Ordering::SeqCst);
            let in_v2 = writer_v2.load(Ordering::SeqCst);
            let mod_op = step % 3;
            match mod_op {
                0 => {
                    let key = format!("concurrent-{step:04}");
                    let doc = test_doc(&key, 2000 + step, "conc-insert");
                    writer_harness
                        .native
                        .upsert(
                            &writer_harness.principal,
                            NativeUpsertRequest {
                                namespace: writer_ns.clone(),
                                documents: vec![doc.clone()],
                                idempotency_key: None,
                            },
                        )
                        .await
                        .expect("concurrent upsert must never drop ACK");
                    writer_truth.lock().await.insert(key, doc);
                }
                1 => {
                    let target = format!("k-{:04}", step % 20);
                    let doc = test_doc(&target, 3000 + step, "conc-overwrite");
                    writer_harness
                        .native
                        .upsert(
                            &writer_harness.principal,
                            NativeUpsertRequest {
                                namespace: writer_ns.clone(),
                                documents: vec![doc.clone()],
                                idempotency_key: None,
                            },
                        )
                        .await
                        .expect("concurrent overwrite must never drop ACK");
                    writer_truth.lock().await.insert(target, doc);
                }
                _ => {
                    let del_idx = 20 + (step % 10);
                    let target = format!("k-{del_idx:04}");
                    writer_harness
                        .native
                        .delete(
                            &writer_harness.principal,
                            NativeDeleteRequest {
                                namespace: writer_ns.clone(),
                                keys: vec![target.clone()],
                                idempotency_key: None,
                            },
                        )
                        .await
                        .expect("concurrent delete must never drop ACK");
                    writer_truth.lock().await.remove(&target);
                    let mut del = writer_deleted.lock().await;
                    if !del.contains(&target) {
                        del.push(target);
                    }
                }
            }
            if in_staging {
                writer_staging_count.fetch_add(1, Ordering::SeqCst);
                writer_staging_notify.notify_waiters();
            }
            if in_v2 {
                writer_v2_count.fetch_add(1, Ordering::SeqCst);
                writer_v2_notify.notify_waiters();
            }
            step += 1;
            if step == 4 {
                writer_ready.notify_one();
            }
            if step >= 5000 {
                break;
            }
            tokio::task::yield_now().await;
        }
        step
    });

    let reader_harness = Arc::clone(&harness);
    let reader_ns = ns.clone();
    let reader_stop = Arc::clone(&stop);
    let reader_staging = Arc::clone(&staging_window);
    let reader_v2 = Arc::clone(&v2_window);
    let reader_staging_count = Arc::clone(&reads_during_staging);
    let reader_v2_count = Arc::clone(&reads_after_v2);
    let reader_staging_notify = Arc::clone(&staging_ops_ready);
    let reader_v2_notify = Arc::clone(&post_v2_ops_ready);
    let reader_ready = Arc::clone(&reader_started);
    let reader_task = tokio::spawn(async move {
        let mut qcount = 0usize;
        while !reader_stop.load(Ordering::Relaxed) {
            let in_staging = reader_staging.load(Ordering::SeqCst);
            let in_v2 = reader_v2.load(Ordering::SeqCst);
            let resp = reader_harness
                .native
                .query(
                    &reader_harness.principal,
                    NativeQueryRequest {
                        namespace: reader_ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(test_doc("rprobe", qcount, "r").vector),
                        text_query: None,
                        top_k: 5,
                        filter: None,
                        fusion: FusionStrategy::Rrf { k: 60 },
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                )
                .await
                .expect("concurrent reader query must not fail");
            assert_eq!(resp.hits.len(), 5);
            let _ = reader_harness
                .native
                .get(
                    &reader_harness.principal,
                    NativeGetRequest {
                        namespace: reader_ns.clone(),
                        keys: vec!["s0__pinned".into(), "s3__pinned".into()],
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                )
                .await
                .expect("concurrent pinned point read must not fail");
            if in_staging {
                reader_staging_count.fetch_add(1, Ordering::SeqCst);
                reader_staging_notify.notify_waiters();
            }
            if in_v2 {
                reader_v2_count.fetch_add(1, Ordering::SeqCst);
                reader_v2_notify.notify_waiters();
            }
            qcount += 1;
            if qcount == 4 {
                reader_ready.notify_one();
            }
            tokio::task::yield_now().await;
        }
        qcount
    });

    // Deterministically wait until both concurrent writer and reader loops are actively executing.
    writer_started.notified().await;
    reader_started.notified().await;
    let plan = initial
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(8)
        .unwrap();
    let old_needles: Vec<String> = old_shard_ids
        .iter()
        .map(|s| format!("/indexes/{}/", s.index))
        .collect();
    let (stage2_entered, stage2_release) = fault_store.arm_pause_wal_predicate_once(move |loc| {
        !old_needles.iter().any(|n| loc.contains(n))
            && ((loc.contains("/wal/slots/") && !loc.ends_with("/00000000000000000001"))
                || (loc.contains("/wal/") && !loc.contains("/wal/slots/")))
    });

    let rebal_handle = tokio::spawn({
        let harness = Arc::clone(&harness);
        let ns = ns.clone();
        let plan = plan.clone();
        async move {
            harness
                .api
                .execute_online_rebalance(
                    &harness.principal,
                    &ns.namespace,
                    &ns.index,
                    &plan,
                    RebalanceOptions::default(),
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), stage2_entered)
        .await
        .expect("rebalance timed out entering Stage 2 on staged shards")
        .unwrap();

    // Deterministically verify concurrent writes and reads strictly inside PendingRebalancePhase::Staging.
    staging_window.store(true, Ordering::SeqCst);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let waiter = staging_ops_ready.notified();
            tokio::pin!(waiter);
            waiter.as_mut().enable();
            if writes_during_staging.load(Ordering::SeqCst) >= 3
                && reads_during_staging.load(Ordering::SeqCst) >= 2
            {
                break;
            }
            waiter.await;
        }
    })
    .await
    .expect("timed out waiting for concurrent writes and reads during Staging");
    let pending_mid = harness
        .api
        .get_pending_rebalance(&harness.principal, &ns.namespace, &ns.index)
        .await
        .unwrap()
        .expect("pending rebalance must be present during Stage 2 pause");
    assert_eq!(pending_mid.phase, PendingRebalancePhase::Staging);
    staging_window.store(false, Ordering::SeqCst);

    let _ = stage2_release.send(());
    let report = rebal_handle.await.unwrap().unwrap();

    // Also deterministically verify post-cutover concurrent writes and reads on v2 before stopping.
    v2_window.store(true, Ordering::SeqCst);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let waiter = post_v2_ops_ready.notified();
            tokio::pin!(waiter);
            waiter.as_mut().enable();
            if writes_after_v2.load(Ordering::SeqCst) >= 3
                && reads_after_v2.load(Ordering::SeqCst) >= 2
            {
                break;
            }
            waiter.await;
        }
    })
    .await
    .expect("timed out waiting for post-cutover writes and reads on v2");
    v2_window.store(false, Ordering::SeqCst);

    stop.store(true, Ordering::Relaxed);
    let writes = writer_task.await.unwrap();
    let reads = reader_task.await.unwrap();
    assert!(
        writes >= 24,
        "expected sustained concurrent writes, got {writes}"
    );
    assert!(
        reads >= 4,
        "expected sustained concurrent reads, got {reads}"
    );
    assert!(writes_during_staging.load(Ordering::SeqCst) >= 3);
    assert!(reads_during_staging.load(Ordering::SeqCst) >= 2);
    assert!(writes_after_v2.load(Ordering::SeqCst) >= 3);
    assert!(reads_after_v2.load(Ordering::SeqCst) >= 2);

    assert_eq!(report.from_version, 1);
    assert_eq!(report.to_version, 2);
    assert_eq!(report.from_shards, 4);
    assert_eq!(report.to_shards, 8);
    assert_eq!(&report.committed_record.shard_ids[..4], &old_shard_ids[..4]);
    assert_eq!(
        &report.committed_record.shard_buckets[..4],
        &old_shard_buckets[..4]
    );
    assert_eq!(report.committed_record.shard_ids.len(), 8);
    assert_eq!(report.committed_record.shard_buckets.len(), 8);

    // Pinned s0..s3 keys stayed physically on shards 0..3.
    for shard_ord in 0..4 {
        let read = harness
            .engine
            .read(
                &harness.principal,
                &report.committed_record.shard_ids[shard_ord],
            )
            .await
            .unwrap();
        assert!(read.records.contains_key(&format!("s{shard_ord}__pinned")));
    }

    let final_truth = truth.lock().await.clone();
    let final_deleted = std::mem::take(&mut *deleted_keys.lock().await);
    assert_full_parity_and_clean_shards(
        &harness,
        &ns,
        &report.committed_record,
        &final_truth,
        &final_deleted,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn targeted_hot_shard_split_then_balanced_rebalance_5_to_8() {
    let harness = OnlineHarness::new("tenant-hot-then-bal").await;
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();

    let mut truth = BTreeMap::new();
    let mut seed_docs = Vec::new();
    for i in 0..64 {
        let doc = test_doc(&format!("hot-{i:04}"), i, "seed");
        truth.insert(doc.key.clone(), doc.clone());
        seed_docs.push(doc);
    }
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: seed_docs,
                idempotency_key: Some("hot-seed".into()),
            },
        )
        .await
        .unwrap();

    let v1_map = v1.virtual_partition_map.clone().unwrap();
    let hot_shard = 1usize;
    let pre_cursors: Vec<u64> = {
        let mut out = Vec::new();
        for sid in &v1.shard_ids {
            out.push(
                harness
                    .engine
                    .read(&harness.principal, sid)
                    .await
                    .unwrap()
                    .cursor,
            );
        }
        out
    };

    let hot_plan = v1_map.plan_hot_shard_split(hot_shard, 5).unwrap();
    let r1 = harness
        .api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &hot_plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(r1.from_version, 1);
    assert_eq!(r1.to_version, 2);
    assert_eq!(r1.from_shards, 4);
    assert_eq!(r1.to_shards, 5);

    // Non-donating shards (0, 2, 3) were untouched during the targeted 4 -> 5 split.
    for untouched in [0usize, 2, 3] {
        let post_cursor = harness
            .engine
            .read(
                &harness.principal,
                &r1.committed_record.shard_ids[untouched],
            )
            .await
            .unwrap()
            .cursor;
        assert_eq!(
            post_cursor, pre_cursors[untouched],
            "non-donating shard {untouched} must not be mutated during targeted hot-shard split"
        );
    }
    assert_full_parity_and_clean_shards(&harness, &ns, &r1.committed_record, &truth, &[]).await;

    // Interleave post-split mutation before chaining 5 -> 8 balanced rebalance.
    let extra_doc = test_doc("hot-post-v2", 9001, "post-v2");
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![extra_doc.clone()],
                idempotency_key: Some("post-v2".into()),
            },
        )
        .await
        .unwrap();
    truth.insert(extra_doc.key.clone(), extra_doc);

    let v2_map = r1.committed_record.virtual_partition_map.clone().unwrap();
    let bal_plan = v2_map.plan_rebalance_balanced(8).unwrap();
    let r2 = harness
        .api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &bal_plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(r2.from_version, 2);
    assert_eq!(r2.to_version, 3);
    assert_eq!(r2.from_shards, 5);
    assert_eq!(r2.to_shards, 8);

    assert_full_parity_and_clean_shards(&harness, &ns, &r2.committed_record, &truth, &[]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rebalance_fault_injection_fencing_and_pre_reclaim_non_resurrection() {
    let harness = OnlineHarness::new("tenant-faults").await;
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::HashTag,
        )
        .await
        .unwrap();

    let mut truth = BTreeMap::new();
    let mut docs = Vec::new();
    for i in 0..48 {
        let doc = test_doc(&format!("flt-{i:04}"), i, "orig");
        truth.insert(doc.key.clone(), doc.clone());
        docs.push(doc);
    }
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: docs,
                idempotency_key: Some("fault-seed".into()),
            },
        )
        .await
        .unwrap();

    let v1_map = v1.virtual_partition_map.clone().unwrap();
    let plan = v1_map.plan_expand(8).unwrap();

    // Every pre-commit fault cleanly rolls back catalog state to v1 and clears pending rebalance.
    for fault in [
        RebalanceFaultPoint::AfterPrepare,
        RebalanceFaultPoint::AfterInitialCopy,
        RebalanceFaultPoint::BeforeFenceCommit,
        RebalanceFaultPoint::BeforeCatalogCommit,
    ] {
        let err = harness
            .api
            .execute_online_rebalance_with_fault(
                &harness.principal,
                &ns.namespace,
                &ns.index,
                &plan,
                RebalanceOptions::default(),
                Some(fault),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Dependency(_)),
            "unexpected error for {fault:?}: {err:?}"
        );
        let current = harness
            .catalog
            .get_index(harness.principal.tenant(), &ns.namespace, &ns.index)
            .await
            .unwrap();
        assert_eq!(current.shard_ids, v1.shard_ids);
        assert_eq!(
            current
                .virtual_partition_map
                .as_ref()
                .unwrap()
                .map_version(),
            1
        );
    }

    // Stale plan (wrong next map_version) fails cleanly before copying.
    let stale_plan = s3v_format::RebalancePlan::from_parts(
        s3v_format::VirtualPartitionMap::from_parts(
            9,
            8,
            plan.next_map().pin_shard_count(),
            plan.next_map().routing(),
            plan.next_map().owners().to_vec(),
        )
        .unwrap(),
        plan.moves().to_vec(),
    )
    .unwrap();
    assert!(
        harness
            .api
            .execute_online_rebalance(
                &harness.principal,
                &ns.namespace,
                &ns.index,
                &stale_plan,
                RebalanceOptions::default(),
            )
            .await
            .is_err()
    );

    // Crash after commit before reclaim preserves v2 cutover while source shards still retain moved keys.
    let crash_id = "crash-after-commit-id";
    let err = harness
        .api
        .execute_online_rebalance_with_fault(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions {
                rebalance_id: Some(crash_id.into()),
                ..RebalanceOptions::default()
            },
            Some(RebalanceFaultPoint::AfterCommitBeforeReclaim),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Dependency(_)));

    let committed = harness
        .catalog
        .get_index(harness.principal.tenant(), &ns.namespace, &ns.index)
        .await
        .unwrap();
    assert_eq!(
        committed
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .map_version(),
        2
    );
    assert_eq!(committed.shard_ids.len(), 8);

    // Identify two keys that moved away from shards 0..4 onto shards 4..8 and mutate them BEFORE reclaim.
    let moved_keys: Vec<String> = truth
        .keys()
        .filter(|k| committed.shard_for_key(k) >= 4)
        .cloned()
        .collect();
    assert!(moved_keys.len() >= 2);
    let key_deleted = moved_keys[0].clone();
    let key_overwritten = moved_keys[1].clone();

    harness
        .native
        .delete(
            &harness.principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec![key_deleted.clone()],
                idempotency_key: Some("pre-reclaim-del".into()),
            },
        )
        .await
        .unwrap();
    truth.remove(&key_deleted);

    let updated_doc = test_doc(&key_overwritten, 7777, "overwritten-pre-reclaim");
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![updated_doc.clone()],
                idempotency_key: Some("pre-reclaim-ovw".into()),
            },
        )
        .await
        .unwrap();
    truth.insert(key_overwritten.clone(), updated_doc);

    // Pre-reclaim reads must not resurrect key_deleted or serve stale key_overwritten from donating shards.
    let fetched_del = harness
        .native
        .get(
            &harness.principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec![key_deleted.clone(), key_overwritten.clone()],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(fetched_del.len(), 1);
    assert_eq!(fetched_del[0], truth[&key_overwritten]);

    let pre_reclaim_listed =
        list_all_keys_s3vectors(&harness.api, &harness.principal, &ns.namespace, &ns.index).await;
    let expected_keys: Vec<String> = truth.keys().cloned().collect();
    assert_eq!(pre_reclaim_listed, expected_keys);

    let pre_reclaim_q = harness
        .native
        .query(
            &harness.principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(truth[&key_overwritten].vector.clone()),
                text_query: None,
                top_k: 5,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert!(!pre_reclaim_q.hits.iter().any(|h| h.key == key_deleted));
    let hit = pre_reclaim_q
        .hits
        .iter()
        .find(|h| h.key == key_overwritten)
        .unwrap();
    assert_eq!(
        hit.metadata.as_ref().unwrap()["tag"],
        json!("overwritten-pre-reclaim")
    );

    // Reclaim moved keys idempotently and assert full parity + zero leftover unowned keys.
    let donating: BTreeSet<usize> = plan
        .moves()
        .iter()
        .map(|m| usize::from(m.from_shard))
        .collect();
    let donating_vec: Vec<usize> = donating.into_iter().collect();
    let reclaimed_first = harness
        .api
        .reclaim_moved_source_keys(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &donating_vec,
            2,
            crash_id,
        )
        .await
        .unwrap();
    assert!(reclaimed_first > 0);
    let reclaimed_second = harness
        .api
        .reclaim_moved_source_keys(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &donating_vec,
            2,
            crash_id,
        )
        .await
        .unwrap();
    assert_eq!(reclaimed_second, 0);

    assert_full_parity_and_clean_shards(&harness, &ns, &committed, &truth, &[key_deleted]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c3_stale_reclaim_fenced_after_subsequent_move_back() {
    let harness = OnlineHarness::new("tenant-c3-fenced-reclaim").await;
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();

    let mut truth = BTreeMap::new();
    let mut seed = Vec::new();
    for i in 0..48 {
        let doc = test_doc(&format!("c3-{i:04}"), i, "v1");
        truth.insert(doc.key.clone(), doc.clone());
        seed.push(doc);
    }
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: seed,
                idempotency_key: Some("c3-seed".into()),
            },
        )
        .await
        .unwrap();

    // v1 -> v2 (4 -> 8) WITHOUT reclaiming moved keys from shards 0..4.
    let plan_v2 = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(8)
        .unwrap();
    let moved_v1_to_v2: Vec<usize> = plan_v2
        .moves()
        .iter()
        .map(|m| usize::from(m.from_shard))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let r2 = harness
        .api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &plan_v2,
            RebalanceOptions {
                reclaim_source_keys: false,
                rebalance_id: Some("c3-rebal-v2".into()),
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r2.to_version, 2);

    // Build v2 -> v3 moving every previously migrated partition back to its v1 donor shard!
    let v2_map = r2.committed_record.virtual_partition_map.as_ref().unwrap();
    let mut v3_owners = v2_map.owners().to_vec();
    let mut back_moves = Vec::new();
    for mv in plan_v2.moves() {
        let vp = usize::from(mv.virtual_partition);
        v3_owners[vp] = mv.from_shard;
        back_moves.push(s3v_format::PartitionMove {
            virtual_partition: mv.virtual_partition,
            from_shard: mv.to_shard,
            to_shard: mv.from_shard,
        });
    }
    let v3_map = s3v_format::VirtualPartitionMap::from_parts(
        3,
        8,
        v2_map.pin_shard_count(),
        v2_map.routing(),
        v3_owners,
    )
    .unwrap();
    let plan_v3 = s3v_format::RebalancePlan::from_parts(v3_map, back_moves).unwrap();
    let r3 = harness
        .api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &plan_v3,
            RebalanceOptions {
                reclaim_source_keys: false,
                rebalance_id: Some("c3-rebal-v3".into()),
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r3.to_version, 3);

    // Update a moved-back key on v3 so shards 0..4 hold fresh authoritative v3 data.
    let v3_fresh_key = truth
        .keys()
        .find(|k| {
            r2.committed_record.shard_for_key(k) != v1.shard_for_key(k)
                && r3.committed_record.shard_for_key(k) == v1.shard_for_key(k)
        })
        .unwrap()
        .clone();
    let v3_doc = test_doc(&v3_fresh_key, 9999, "v3-authoritative");
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![v3_doc.clone()],
                idempotency_key: Some("c3-v3-write".into()),
            },
        )
        .await
        .unwrap();
    truth.insert(v3_fresh_key.clone(), v3_doc);

    // Stale v2 reclamation targeting original donor shards MUST be fenced and delete nothing!
    let err = harness
        .api
        .reclaim_moved_source_keys(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &moved_v1_to_v2,
            2,
            "c3-rebal-v2",
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Fenced),
        "expected Error::Fenced, got {err:?}"
    );

    let got = harness
        .native
        .get(
            &harness.principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec![v3_fresh_key.clone()],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(got, vec![truth[&v3_fresh_key].clone()]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c4_single_shard_1_to_2_expansion_fences_in_flight_write() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let harness = Arc::new(OnlineHarness::with_store("tenant-c4-1to2", fault_store.clone()).await);
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    assert_eq!(v1.shard_count(), 1);
    assert!(v1.uses_sharded_routing());

    let mut truth = BTreeMap::new();
    let mut seed = Vec::new();
    for i in 0..24 {
        let doc = test_doc(&format!("c4-{i:04}"), i, "seed");
        truth.insert(doc.key.clone(), doc.clone());
        seed.push(doc);
    }
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: seed,
                idempotency_key: Some("c4-seed".into()),
            },
        )
        .await
        .unwrap();

    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let next_map = plan.next_map();
    let moving_key = (0..200usize)
        .map(|i| format!("c4-inflight-{i:04}"))
        .find(|k| next_map.shard_for_key(k) == 1)
        .expect("expected key routed to shard 1 after 1->2 expansion");
    let inflight_doc = test_doc(&moving_key, 5555, "inflight-c4");

    // Prepare target shard 1 ID beforehand? No: pause any WAL write on shard 0 while concurrent
    // write runs, and observe rebalance entering fence wait via get_pending_rebalance/notify.
    let (write_entered, write_release) = fault_store.arm_pause_wal_once(&v1.id.index);

    let w_harness = Arc::clone(&harness);
    let w_ns = ns.clone();
    let w_doc = inflight_doc.clone();
    let writer_handle = tokio::spawn(async move {
        w_harness
            .native
            .upsert(
                &w_harness.principal,
                NativeUpsertRequest {
                    namespace: w_ns,
                    documents: vec![w_doc],
                    idempotency_key: Some("c4-inflight-key".into()),
                },
            )
            .await
    });

    // Wait until the single-shard VPM writer has acquired rebalance fence read guard and is writing shard 0 WAL.
    tokio::time::timeout(Duration::from_secs(5), write_entered)
        .await
        .expect("in-flight writer timed out reaching WAL put")
        .unwrap();

    let r_harness = Arc::clone(&harness);
    let r_ns = ns.clone();
    let r_plan = plan.clone();
    let rebal_handle = tokio::spawn(async move {
        r_harness
            .api
            .execute_online_rebalance(
                &r_harness.principal,
                &r_ns.namespace,
                &r_ns.index,
                &r_plan,
                RebalanceOptions::default(),
            )
            .await
    });

    // Wait deterministically until initial Stage-2 copy has populated staged_target AND the
    // coordinator is visibly contended on the paused v1 writer's HeldRebalanceFenceGuard.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if harness.api.is_rebalance_fence_write_contended(
                harness.principal.tenant(),
                &ns.namespace,
                &ns.index,
            ) && let Some(pending) = harness
                .api
                .get_pending_rebalance(&harness.principal, &ns.namespace, &ns.index)
                .await
                .unwrap()
                && !pending.staged_shard_ids.is_empty()
                && harness
                    .engine
                    .read(&harness.principal, &pending.staged_shard_ids[0])
                    .await
                    .is_ok_and(|snap| snap.cursor > 0)
            {
                assert_eq!(
                    pending.phase,
                    PendingRebalancePhase::Staging,
                    "rebalance must wait for paused v1 writer before entering CuttingOver"
                );
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("rebalance timed out blocking at cutover write fence for paused v1 writer");

    // Release the paused v1 writer so it finishes shard 0 write, ACKs, and releases its fence guard.
    let _ = write_release.send(());
    writer_handle
        .await
        .unwrap()
        .expect("paused concurrent write must ACK without error");
    truth.insert(moving_key.clone(), inflight_doc);

    let report = rebal_handle.await.unwrap().unwrap();
    assert_eq!(report.from_shards, 1);
    assert_eq!(report.to_shards, 2);
    assert_eq!(report.committed_record.shard_ids.len(), 2);

    assert_full_parity_and_clean_shards(&harness, &ns, &report.committed_record, &truth, &[]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h1_two_api_instances_evict_cache_reloads_v2_routing() {
    let shared_harness = OnlineHarness::new("tenant-h1-integ").await;
    let blobs =
        Arc::new(ObjectStoreBlob::new(shared_harness.store.clone()).with_conditional_blobs());
    let meta =
        Arc::new(ObjectMetadata::new(shared_harness.store.clone(), "rebal-test", None).unwrap());
    let router_engine = Arc::new(Engine::new(meta, blobs).with_checkpoint_cache(4 * 1024 * 1024));
    let router_api = Arc::new(
        Api::new(
            router_engine,
            shared_harness.catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "router_pod_2".into(),
            },
        )
        .unwrap(),
    );
    let router_native = Arc::new(NativeApi::new(Arc::clone(&router_api)));

    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = shared_harness
        .native
        .create_namespace_with_virtual_partitions(
            &shared_harness.principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();

    // Warm router_api's index_cache with v1, then execute rebalance on coordinator shared_harness.api.
    router_native
        .get(
            &shared_harness.principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["probe-warm".into()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();

    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(8)
        .unwrap();
    let report = shared_harness
        .api
        .execute_online_rebalance(
            &shared_harness.principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    let v2 = &report.committed_record;

    // Evict router_api's index cache so resolve_fenced_record must reload authoritative v2.
    router_api.evict_tenant_cache(shared_harness.principal.tenant());

    let moved_key = (0..500usize)
        .map(|i| format!("h1-moved-{i:04}"))
        .find(|k| v1.shard_for_key(k) != v2.shard_for_key(k))
        .unwrap();
    let doc = test_doc(&moved_key, 123, "via-router");
    router_native
        .upsert(
            &shared_harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc.clone()],
                idempotency_key: Some("h1-router-upsert".into()),
            },
        )
        .await
        .unwrap();

    // Physically verify router_api routed the write to v2's shard, NOT v1's donor shard.
    let v1_snap = shared_harness
        .engine
        .read(
            &shared_harness.principal,
            &v1.shard_ids[v1.shard_for_key(&moved_key)],
        )
        .await
        .unwrap();
    assert!(!v1_snap.records.contains_key(&moved_key));
    let v2_snap = shared_harness
        .engine
        .read(
            &shared_harness.principal,
            &v2.shard_ids[v2.shard_for_key(&moved_key)],
        )
        .await
        .unwrap();
    assert_eq!(
        v2_snap.records.get(&moved_key).map(|v| &v.document),
        Some(&doc)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h2_cross_version_client_idempotency_no_resurrection_and_partial_retry() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let harness = OnlineHarness::with_store("tenant-h2-idem", fault_store.clone()).await;
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();

    // (a) Full commit with explicit client idempotency_key on v1 -> rebalance v1->v2 -> delete on v2 ->
    // replay original request on v2 must succeed without resurrecting deleted key, while altered payload conflicts.
    let doc_a0 = test_doc("h2-idem-a0", 10, "orig-a");
    let doc_a1 = test_doc("h2-idem-a1", 11, "orig-a");
    let client_id = "client-upsert-v1-a".to_string();
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc_a0.clone(), doc_a1.clone()],
                idempotency_key: Some(client_id.clone()),
            },
        )
        .await
        .unwrap();

    // Partial failure on v1 (shards 0 and 1 targeted; fail shard 1 once BEFORE rebalance).
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(8)
        .unwrap();
    let v2_preview = plan.next_map();
    let key_s0 = (0..500usize)
        .map(|i| format!("h2-partial-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0 && v2_preview.shard_for_key(k) != 0)
        .unwrap();
    let key_s1 = (0..500usize)
        .map(|i| format!("h2-partial-s1-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 1 && v2_preview.shard_for_key(k) != 0)
        .unwrap();
    let p_doc0 = test_doc(&key_s0, 21, "partial");
    let p_doc1 = test_doc(&key_s1, 22, "partial");

    fault_store.arm_fail_wal_put(&v1.shard_ids[1].index, 0, 1);
    let partial_id = "client-partial-v1".to_string();
    let partial_err = harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![p_doc0.clone(), p_doc1.clone()],
                idempotency_key: Some(partial_id.clone()),
            },
        )
        .await
        .unwrap_err();
    assert!(
        !matches!(partial_err, Error::IdempotencyConflict),
        "injected shard failure should not be IdempotencyConflict: {partial_err:?}"
    );
    // Confirm p_doc0 committed on shard 0 while p_doc1 did not commit on shard 1.
    assert!(
        harness
            .engine
            .read(&harness.principal, &v1.shard_ids[0])
            .await
            .unwrap()
            .records
            .contains_key(&key_s0)
    );
    assert!(
        !harness
            .engine
            .read(&harness.principal, &v1.shard_ids[1])
            .await
            .unwrap()
            .records
            .contains_key(&key_s1)
    );

    // Execute v1 -> v2 rebalance.
    let report = harness
        .api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);

    // Delete doc_a0 on v2.
    harness
        .native
        .delete(
            &harness.principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec![doc_a0.key.clone()],
                idempotency_key: Some("delete-a0-on-v2".into()),
            },
        )
        .await
        .unwrap();

    // Replay exact original v1 upsert on v2: must return Ok and NOT resurrect doc_a0.
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc_a0.clone(), doc_a1.clone()],
                idempotency_key: Some(client_id.clone()),
            },
        )
        .await
        .unwrap();
    let got_a = harness
        .native
        .get(
            &harness.principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec![doc_a0.key.clone(), doc_a1.key.clone()],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(got_a, vec![doc_a1.clone()]);

    // Replaying same client_id with mutated payload must fail with IdempotencyConflict.
    let mutated_a0 = test_doc(&doc_a0.key, 999, "mutated");
    let conflict_err = harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![mutated_a0, doc_a1],
                idempotency_key: Some(client_id),
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            conflict_err,
            Error::GenerationConflict | Error::IdempotencyConflict
        ),
        "expected IdempotencyConflict / 409 conflict, got {conflict_err:?}"
    );

    // (b) Retrying the partial write on v2 must complete cleanly without IdempotencyConflict and persist p_doc1.
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![p_doc0.clone(), p_doc1.clone()],
                idempotency_key: Some(partial_id),
            },
        )
        .await
        .unwrap();
    let got_partial = harness
        .native
        .get(
            &harness.principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec![key_s0, key_s1],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(got_partial.len(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h3_crash_after_prepare_discovery_abort_and_resume() {
    let harness = OnlineHarness::new("tenant-h3-crash-prepare").await;
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let seed: Vec<Document> = (0..16)
        .map(|i| test_doc(&format!("h3-{i:04}"), i, "seed"))
        .collect();
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: seed,
                idempotency_key: Some("h3-seed".into()),
            },
        )
        .await
        .unwrap();

    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(8)
        .unwrap();
    let staging = harness
        .catalog
        .prepare_index_rebalance(
            harness.principal.tenant(),
            &ns.namespace,
            &ns.index,
            1,
            "h3-crashed-token",
            &plan,
        )
        .await
        .unwrap();
    let crashed_staged_shards = staging.pending.staged_shard_ids.clone();

    // Simulated restart: fresh Api instance discovers pending rebalance and aborts it cleanly.
    let fresh_api = Api::new(
        harness.engine.clone(),
        harness.catalog.clone(),
        ApiConfig {
            region: "us-west-2".into(),
            account_id: "123456789012".into(),
            writer_owner: "rebalance_test_writer".into(),
        },
    )
    .unwrap();
    let discovered = fresh_api
        .get_pending_rebalance(&harness.principal, &ns.namespace, &ns.index)
        .await
        .unwrap()
        .expect("fresh Api must discover stranded PendingRebalance");
    assert_eq!(discovered.fencing_token, "h3-crashed-token");
    assert_eq!(discovered.expected_map_version, 1);

    let retired = fresh_api
        .abort_pending_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            discovered.expected_map_version,
            &discovered.fencing_token,
        )
        .await
        .unwrap();
    assert_eq!(retired, crashed_staged_shards);
    assert!(
        fresh_api
            .get_pending_rebalance(&harness.principal, &ns.namespace, &ns.index)
            .await
            .unwrap()
            .is_none()
    );

    // Also verify resuming a staged rebalance with matching rebalance_id succeeds cleanly.
    harness
        .catalog
        .prepare_index_rebalance(
            harness.principal.tenant(),
            &ns.namespace,
            &ns.index,
            1,
            "h3-resume-token",
            &plan,
        )
        .await
        .unwrap();
    let resumed_report = fresh_api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions {
                rebalance_id: Some("h3-resume-token".into()),
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(resumed_report.to_version, 2);
    assert_eq!(resumed_report.committed_record.shard_ids.len(), 8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h4_commit_unknown_outcome_reconciles_without_aborting_v2() {
    let backing = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(backing.clone(), "rebal-h4", None).unwrap());
    let pool: Vec<String> = (0..8).map(|i| format!("h4-pool-{i}")).collect();
    let inner_catalog = Arc::new(
        ObjectCatalog::new(backing.clone(), "rebal-h4", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool),
    );
    let fault_catalog = UnknownCommitCatalog::new(inner_catalog.clone(), true);
    let blobs = Arc::new(ObjectStoreBlob::new(backing).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(4 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            engine.clone(),
            fault_catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h4_writer".into(),
            },
        )
        .unwrap(),
    );
    let native = Arc::new(NativeApi::new(api.clone()));
    let principal = Principal::local("tenant-h4-unknown".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    fault_catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let v1 = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();

    let mut truth = BTreeMap::new();
    let mut docs = Vec::new();
    for i in 0..32 {
        let doc = test_doc(&format!("h4-{i:04}"), i, "seed");
        truth.insert(doc.key.clone(), doc.clone());
        docs.push(doc);
    }
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: docs,
                idempotency_key: Some("h4-seed".into()),
            },
        )
        .await
        .unwrap();

    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(8)
        .unwrap();
    let report = api
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions::default(),
        )
        .await
        .expect("UnknownOutcome after durable remote commit must reconcile cleanly");
    assert_eq!(report.to_version, 2);
    assert_eq!(report.committed_record.shard_ids.len(), 8);

    // Ensure v2 shards were NOT retired and live reads/writes succeed on v2.
    let retired = inner_catalog
        .list_retired_indexes(
            principal.tenant(),
            ListRequest {
                prefix: "",
                max_results: 50,
                next_token: None,
            },
        )
        .await
        .unwrap();
    assert!(retired.items.is_empty());

    let post_doc = test_doc("h4-post-cutover", 777, "v2");
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![post_doc.clone()],
                idempotency_key: Some("h4-post".into()),
            },
        )
        .await
        .unwrap();
    let got = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec!["h4-0000".into(), post_doc.key.clone()],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(got.len(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h5_pre_top_k_ownership_filtering_for_vector_lexical_and_hybrid_top1() {
    let harness = OnlineHarness::new("tenant-h5-topk").await;
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(8)
        .unwrap();
    let v2_map = plan.next_map();

    // Find a moved key (shard D -> dest >= 4) and an owned key (stays on shard D) sharing donor shard D.
    let k_moved = (0..1000usize)
        .map(|i| format!("h5-mv-{i:04}"))
        .find(|k| v2_map.shard_for_key(k) >= 4)
        .unwrap();
    let donor = v1.shard_for_key(&k_moved);
    let k_owned = (0..1000usize)
        .map(|i| format!("h5-own-{i:04}"))
        .find(|k| v1.shard_for_key(k) == donor && v2_map.shard_for_key(k) == donor)
        .unwrap();

    // k_moved matches query vector exactly (distance 0.0) and has higher TF for "quasar".
    // k_owned has nonzero distance (~0.2) and lower TF for "quasar".
    let query_vec = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let doc_moved = Document {
        key: k_moved.clone(),
        vector: query_vec.clone(),
        metadata: BTreeMap::from([("role".into(), json!("stale-moved"))]),
        text: Some("quasar quasar quasar quasar pulsar".into()),
    };
    let norm_owned = {
        let mut v = vec![0.8_f32, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for s in &mut v {
            *s /= n;
        }
        v
    };
    let doc_owned = Document {
        key: k_owned.clone(),
        vector: norm_owned,
        metadata: BTreeMap::from([("role".into(), json!("owned-winner"))]),
        text: Some("quasar background filler tokens".into()),
    };

    // Add unrelated filler documents with orthogonal vectors & non-matching text so BM25 IDF stays positive.
    let mut seed = vec![doc_moved, doc_owned];
    for i in 0..8 {
        seed.push(Document {
            key: format!("h5-filler-{i:02}"),
            vector: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: Some(format!("nebula galaxy cluster filler_{i}")),
        });
    }
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: seed,
                idempotency_key: Some("h5-seed".into()),
            },
        )
        .await
        .unwrap();

    // Execute v1 -> v2 WITHOUT reclaiming donor shard D, then delete k_moved on its v2 owner.
    harness
        .api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions {
                reclaim_source_keys: false,
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    harness
        .native
        .delete(
            &harness.principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec![k_moved.clone()],
                idempotency_key: Some("h5-del-moved".into()),
            },
        )
        .await
        .unwrap();

    // Donor shard D still physically contains unreclaimed stale k_moved (distance 0.0 & 4x "quasar").
    // With top_k = 1, Vector, Lexical, and Hybrid MUST all filter pre-top-K and return k_owned.
    let vec_res = harness
        .native
        .query(
            &harness.principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec.clone()),
                text_query: None,
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(vec_res.hits.len(), 1);
    assert_eq!(vec_res.hits[0].key, k_owned);

    let lex_res = harness
        .native
        .query(
            &harness.principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Lexical,
                vector: None,
                text_query: Some("quasar".into()),
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(lex_res.hits.len(), 1);
    assert_eq!(lex_res.hits[0].key, k_owned);

    let hyb_res = harness
        .native
        .query(
            &harness.principal,
            NativeQueryRequest {
                namespace: ns,
                mode: NativeQueryMode::Hybrid,
                vector: Some(query_vec),
                text_query: Some("quasar".into()),
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(hyb_res.hits.len(), 1);
    assert_eq!(hyb_res.hits[0].key, k_owned);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m1_multi_chunk_partial_reclamation_over_256_keys_retries_idempotently() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let harness = OnlineHarness::with_store("tenant-m1-reclaim", fault_store.clone()).await;
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    // 1 -> 2 expansion: shard 0 holds 320 moved keys (> REBALANCE_PAGE_SIZE = 256).
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let v2_map = plan.next_map();

    let mut truth = BTreeMap::new();
    let mut moved_keys = Vec::new();
    let mut stayed_keys = Vec::new();
    let mut seq = 0usize;
    while moved_keys.len() < 320 || stayed_keys.len() < 20 {
        let key = format!("m1-{seq:05}");
        let dst = v2_map.shard_for_key(&key);
        if dst == 1 && moved_keys.len() < 320 {
            moved_keys.push(key.clone());
            truth.insert(key.clone(), test_doc(&key, seq, "moved"));
        } else if dst == 0 && stayed_keys.len() < 20 {
            stayed_keys.push(key.clone());
            truth.insert(key.clone(), test_doc(&key, seq, "stayed"));
        }
        seq += 1;
    }

    let all_docs: Vec<Document> = truth.values().cloned().collect();
    for (idx, chunk) in all_docs.chunks(100).enumerate() {
        harness
            .native
            .upsert(
                &harness.principal,
                NativeUpsertRequest {
                    namespace: ns.clone(),
                    documents: chunk.to_vec(),
                    idempotency_key: Some(format!("m1-seed-{idx}")),
                },
            )
            .await
            .unwrap();
    }

    let report = harness
        .api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions {
                reclaim_source_keys: false,
                rebalance_id: Some("m1-rebal-id".into()),
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);

    // Allow page 1's reclaim delete WAL put to commit, then fail page 2's delete WAL put once.
    fault_store.arm_fail_wal_put(&v1.id.index, 1, 1);
    let partial_err = harness
        .api
        .reclaim_moved_source_keys(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &[0],
            2,
            "m1-rebal-id",
        )
        .await
        .unwrap_err();
    assert!(
        !matches!(partial_err, Error::IdempotencyConflict),
        "expected transient failure on page 2, got {partial_err:?}"
    );

    // Retry with the exact same rebalance_id must complete remaining moved pages without conflict.
    let retry_reclaimed = harness
        .api
        .reclaim_moved_source_keys(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &[0],
            2,
            "m1-rebal-id",
        )
        .await
        .unwrap();
    assert!(retry_reclaimed > 0);

    // Repeating once more is a clean no-op, and donor shard 0 now holds zero moved keys.
    assert_eq!(
        harness
            .api
            .reclaim_moved_source_keys(
                &harness.principal,
                &ns.namespace,
                &ns.index,
                &[0],
                2,
                "m1-rebal-id",
            )
            .await
            .unwrap(),
        0
    );
    assert_full_parity_and_clean_shards(&harness, &ns, &report.committed_record, &truth, &[]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c_01_warm_cache_api_b_across_cutover_refreshes_and_preserves_writes() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();

    let meta_coord = Arc::new(ObjectMetadata::new(store.clone(), "c01-test", None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "c01-test", None, meta_coord.clone())
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs_coord = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
    let eng_coord =
        Arc::new(Engine::new(meta_coord, blobs_coord).with_checkpoint_cache(8 * 1024 * 1024));
    let api_coord = Arc::new(
        Api::new(
            eng_coord,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "shared_cluster_writer".into(),
            },
        )
        .unwrap(),
    );
    let native_coord = Arc::new(NativeApi::new(api_coord.clone()));

    let meta_router = Arc::new(ObjectMetadata::new(store.clone(), "c01-test", None).unwrap());
    let blobs_router = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
    let eng_router =
        Arc::new(Engine::new(meta_router, blobs_router).with_checkpoint_cache(8 * 1024 * 1024));
    let api_router = Arc::new(
        Api::new(
            eng_router,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "shared_cluster_writer".into(),
            },
        )
        .unwrap(),
    );
    let native_router = Arc::new(NativeApi::new(api_router.clone()));

    let principal = Principal::local("tenant-c01-warm".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    let v1 = native_router
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_hot_shard_split(0, 5)
        .unwrap();
    let v2_map = plan.next_map();

    let key_moved_warm = (0..1000usize)
        .map(|i| format!("c01-warm-0-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0 && v2_map.shard_for_key(k) == 4)
        .unwrap();
    let key_moved_new = (0..1000usize)
        .map(|i| format!("c01-new-4-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0 && v2_map.shard_for_key(k) == 4)
        .unwrap();
    let key_stay_warm = (0..1000usize)
        .map(|i| format!("c01-stay-warm-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 1 && v2_map.shard_for_key(k) == 1)
        .unwrap();
    let key_stay_new = (0..1000usize)
        .map(|i| format!("c01-stay-new-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 1 && v2_map.shard_for_key(k) == 1)
        .unwrap();

    let mut truth = BTreeMap::from([
        (
            key_moved_warm.clone(),
            test_doc(&key_moved_warm, 1, "warm-moved"),
        ),
        (
            key_stay_warm.clone(),
            test_doc(&key_stay_warm, 2, "warm-stay"),
        ),
    ]);
    // Warm api_router's index_cache, rebalance_fence, and writer slots at v1.
    native_router
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: truth.values().cloned().collect(),
                idempotency_key: Some("c01-warm-seed".into()),
            },
        )
        .await
        .unwrap();

    // Coordinator cuts over v1 -> v2 and reclaims donor shard 0; api_router receives NO manual eviction.
    let report = api_coord
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);

    // Mixed batch via warm-cache api_router spanning unchanged shard 1 and moved shard 0->4.
    let doc_stay_new = test_doc(&key_stay_new, 3, "post-cutover-stay");
    let doc_moved_new = test_doc(&key_moved_new, 4, "post-cutover-moved");
    truth.insert(key_stay_new.clone(), doc_stay_new.clone());
    truth.insert(key_moved_new.clone(), doc_moved_new.clone());
    native_router
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc_stay_new, doc_moved_new],
                idempotency_key: Some("c01-post-cutover-mixed".into()),
            },
        )
        .await
        .unwrap();

    let keys: Vec<String> = truth.keys().cloned().collect();
    for (label, reader) in [("coord", &native_coord), ("router", &native_router)] {
        let fetched = reader
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: keys.clone(),
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        let by_key: BTreeMap<String, Document> =
            fetched.into_iter().map(|d| (d.key.clone(), d)).collect();
        for (key, expected) in &truth {
            assert_eq!(
                by_key.get(key),
                Some(expected),
                "{label} missing/stale {key}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c_02_superseded_rebalance_executor_fenced_after_takeover_and_abort() {
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    // Part A1: Superseded Stage-2 executor writing to newly staged shard T_new is fenced after takeover + commit.
    {
        let backing = Arc::new(InMemory::new());
        let fault_store = FaultingObjectStore::new(backing);
        let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
        let meta_cat =
            Arc::new(ObjectMetadata::new(fault_store.clone(), "c02-tnew", None).unwrap());
        let meta_1 = Arc::new(ObjectMetadata::new(fault_store.clone(), "c02-tnew", None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(fault_store.clone(), "c02-tnew", None, meta_cat)
                .unwrap()
                .with_bucket_pool(pool),
        );
        let eng_1 = Arc::new(Engine::new(
            meta_1,
            Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
        ));
        let api_1 = Arc::new(
            Api::new(
                eng_1,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "exec_one_writer".into(),
                },
            )
            .unwrap(),
        );
        let native_1 = Arc::new(NativeApi::new(api_1.clone()));

        let meta_2 = Arc::new(ObjectMetadata::new(fault_store.clone(), "c02-tnew", None).unwrap());
        let eng_2 = Arc::new(Engine::new(
            meta_2,
            Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
        ));
        let api_2 = Arc::new(
            Api::new(
                eng_2.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "shared_c02_writer".into(),
                },
            )
            .unwrap(),
        );
        let native_2 = Arc::new(NativeApi::new(api_2.clone()));

        let principal = Principal::local("tenant-c02-tnew".into()).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bkt")
            .await
            .unwrap();
        let ns = NamespaceRef {
            namespace: "bkt".into(),
            index: "idx".into(),
        };
        let v1 = native_1
            .create_namespace_with_virtual_partitions(
                &principal,
                &ns,
                &schema,
                Vec::new(),
                1,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let plan = v1
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .plan_expand(2)
            .unwrap();
        let v2_map = plan.next_map();
        let moved_key = (0..1000usize)
            .map(|i| format!("c02-tnew-{i:04}"))
            .find(|k| v2_map.shard_for_key(k) == 1)
            .unwrap();
        let stale_doc = test_doc(&moved_key, 10, "stale-seed");
        native_1
            .upsert(
                &principal,
                NativeUpsertRequest {
                    namespace: ns.clone(),
                    documents: vec![stale_doc],
                    idempotency_key: Some("c02-seed".into()),
                },
            )
            .await
            .unwrap();

        let (entered, release) =
            fault_store.arm_pause_staged_wal_once(&v1.effective_shards()[0].index);
        let rebal_1 = tokio::spawn({
            let api_1 = api_1.clone();
            let principal = principal.clone();
            let plan = plan.clone();
            async move {
                api_1
                    .execute_online_rebalance(
                        &principal,
                        "bkt",
                        "idx",
                        &plan,
                        RebalanceOptions {
                            rebalance_id: Some("c02-shared-tok".into()),
                            ..RebalanceOptions::default()
                        },
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), entered)
            .await
            .expect("exec 1 timed out reaching Stage-2 WAL write on T_new")
            .unwrap();

        // Executor 2 takes over the staged rebalance, completes cutover, and a client updates moved_key.
        let report_2 = api_2
            .execute_online_rebalance(
                &principal,
                "bkt",
                "idx",
                &plan,
                RebalanceOptions {
                    rebalance_id: Some("c02-shared-tok".into()),
                    ..RebalanceOptions::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(report_2.to_version, 2);
        let fresh_doc = test_doc(&moved_key, 11, "fresh-v2-after-takeover");
        native_2
            .upsert(
                &principal,
                NativeUpsertRequest {
                    namespace: ns.clone(),
                    documents: vec![fresh_doc.clone()],
                    idempotency_key: Some("c02-client-fresh".into()),
                },
            )
            .await
            .unwrap();

        let _ = release.send(());
        let err_1 = rebal_1
            .await
            .unwrap()
            .expect_err("superseded executor 1 must be fenced out");
        assert!(
            matches!(err_1, Error::Fenced),
            "expected Error::Fenced for superseded exec 1 on T_new, got {err_1:?}"
        );

        let got = native_2
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns,
                    keys: vec![moved_key],
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(got, vec![fresh_doc]);
    }

    // Part A2 & B: Superseded Stage-2 executor writing to surviving shard T_existing is fenced
    // both after takeover + commit and after abort_pending_rebalance.
    for test_abort in [false, true] {
        let backing = Arc::new(InMemory::new());
        let fault_store = FaultingObjectStore::new(backing);
        let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
        let ns_name = if test_abort {
            "c02-texist-abort"
        } else {
            "c02-texist-take"
        };
        let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
        let meta_1 = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
                .unwrap()
                .with_bucket_pool(pool),
        );
        let eng_1 = Arc::new(Engine::new(
            meta_1,
            Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
        ));
        let api_1 = Arc::new(
            Api::new(
                eng_1,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "exec_one_writer".into(),
                },
            )
            .unwrap(),
        );
        let native_1 = Arc::new(NativeApi::new(api_1.clone()));

        let meta_2 = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
        let eng_2 = Arc::new(Engine::new(
            meta_2,
            Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
        ));
        let api_2 = Arc::new(
            Api::new(
                eng_2.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "shared_c02_writer".into(),
                },
            )
            .unwrap(),
        );
        let native_2 = Arc::new(NativeApi::new(api_2.clone()));

        let principal = Principal::local(format!("tenant-{ns_name}")).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bkt")
            .await
            .unwrap();
        let ns = NamespaceRef {
            namespace: "bkt".into(),
            index: "idx".into(),
        };
        let v1 = native_1
            .create_namespace_with_virtual_partitions(
                &principal,
                &ns,
                &schema,
                Vec::new(),
                2,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let mut owners_v2 = v1.virtual_partition_map.as_ref().unwrap().owners().to_vec();
        let vp_to_move = owners_v2
            .iter()
            .position(|&s| s == 0)
            .expect("shard 0 owns at least one partition");
        owners_v2[vp_to_move] = 1;
        let next_map =
            VirtualPartitionMap::from_parts(2, 2, 2, ShardRouting::KeyHash, owners_v2).unwrap();
        let plan = RebalancePlan::from_parts(
            next_map.clone(),
            vec![PartitionMove {
                virtual_partition: vp_to_move as u16,
                from_shard: 0,
                to_shard: 1,
            }],
        )
        .unwrap();
        let moved_key = (0..1000usize)
            .map(|i| format!("c02-texist-{i:04}"))
            .find(|k| v1.shard_for_key(k) == 0 && next_map.shard_for_key(k) == 1)
            .unwrap();
        let shard1_key = (0..1000usize)
            .map(|i| format!("c02-stay1-{i:04}"))
            .find(|k| v1.shard_for_key(k) == 1 && next_map.shard_for_key(k) == 1)
            .unwrap();

        native_1
            .upsert(
                &principal,
                NativeUpsertRequest {
                    namespace: ns.clone(),
                    documents: vec![test_doc(&moved_key, 20, "stale-texist")],
                    idempotency_key: Some("c02-texist-seed".into()),
                },
            )
            .await
            .unwrap();

        // Pause exec 1 right on T_existing (shard 1)'s WAL put.
        let (entered, release) = fault_store.arm_pause_wal_once(&v1.shard_ids[1].index);
        let tok = "c02-texist-tok";
        let rebal_1 = tokio::spawn({
            let api_1 = api_1.clone();
            let principal = principal.clone();
            let plan = plan.clone();
            async move {
                api_1
                    .execute_online_rebalance(
                        &principal,
                        "bkt",
                        "idx",
                        &plan,
                        RebalanceOptions {
                            rebalance_id: Some(tok.into()),
                            ..RebalanceOptions::default()
                        },
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), entered)
            .await
            .expect("exec 1 timed out reaching Stage-2 WAL write on T_existing")
            .unwrap();

        let client_expected_key: String;
        let client_expected_doc: Document;
        if test_abort {
            api_2
                .abort_pending_rebalance(&principal, "bkt", "idx", 1, tok)
                .await
                .unwrap();
            client_expected_key = shard1_key;
            client_expected_doc = test_doc(&client_expected_key, 21, "client-shard1-after-abort");
        } else {
            let report_2 = api_2
                .execute_online_rebalance(
                    &principal,
                    "bkt",
                    "idx",
                    &plan,
                    RebalanceOptions {
                        rebalance_id: Some(tok.into()),
                        ..RebalanceOptions::default()
                    },
                )
                .await
                .unwrap();
            assert_eq!(report_2.to_version, 2);
            client_expected_key = moved_key.clone();
            client_expected_doc =
                test_doc(&client_expected_key, 22, "client-texist-after-takeover");
        }
        native_2
            .upsert(
                &principal,
                NativeUpsertRequest {
                    namespace: ns.clone(),
                    documents: vec![client_expected_doc.clone()],
                    idempotency_key: Some("c02-texist-client-fresh".into()),
                },
            )
            .await
            .unwrap();

        let _ = release.send(());
        let err_1 = rebal_1
            .await
            .unwrap()
            .expect_err("superseded exec 1 must be fenced on T_existing");
        assert!(
            matches!(err_1, Error::Fenced),
            "expected Error::Fenced for T_existing (abort={test_abort}), got {err_1:?}"
        );

        if test_abort {
            let shard1_snap = eng_2.read(&principal, &v1.shard_ids[1]).await.unwrap();
            assert!(
                !shard1_snap.records.contains_key(&moved_key),
                "aborted stale exec 1 copy must NOT resurrect/land on T_existing"
            );
        }
        let got = native_2
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns,
                    keys: vec![client_expected_key],
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(got, vec![client_expected_doc]);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h_01_group_commit_cancelled_client_drains_under_rebalance_fence() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let metadata = Arc::new(ObjectMetadata::new(fault_store.clone(), "h01-gc", None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), "h01-gc", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(8 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h01_gc_writer".into(),
            },
        )
        .unwrap()
        .with_group_commit_queue(Duration::from_millis(25), 1024 * 1024),
    );
    let native = Arc::new(NativeApi::new(api.clone()));
    let principal = Principal::local("tenant-h01-gc".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    let v1 = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let v2_map = plan.next_map();
    let moved_keys: Vec<String> = (0..1000usize)
        .map(|i| format!("h01-moved-{i:04}"))
        .filter(|k| v1.shard_for_key(k) == 0 && v2_map.shard_for_key(k) == 1)
        .take(2)
        .collect();
    let seed_key = moved_keys[0].clone();
    let moved_key = moved_keys[1].clone();
    let seed_doc = test_doc(&seed_key, 32, "seed-before-gc");
    let moved_doc = test_doc(&moved_key, 33, "cancelled-client-gc");

    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![seed_doc.clone()],
                idempotency_key: Some("h01-seed".into()),
            },
        )
        .await
        .unwrap();

    // Pause the group-commit publisher WAL put for donor shard 0 AFTER dequeue, then drop the client future.
    let (entered, release) = fault_store.arm_pause_wal_once(&v1.effective_shards()[0].index);
    let client_handle = tokio::spawn({
        let native = native.clone();
        let principal = principal.clone();
        let ns = ns.clone();
        let doc = moved_doc.clone();
        async move {
            native
                .upsert(
                    &principal,
                    NativeUpsertRequest {
                        namespace: ns,
                        documents: vec![doc],
                        idempotency_key: Some("h01-cancelled-client".into()),
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), entered)
        .await
        .expect("group-commit write timed out before WAL put")
        .unwrap();
    client_handle.abort();
    let _ = client_handle.await;

    // Trigger rebalance_fences map pruning (> 128 keys) AFTER client cancellation while the
    // background group-commit worker still holds HeldRebalanceFenceGuard; the active entry
    // must remain strong-referenced and unpruned.
    for i in 0..140usize {
        api.touch_rebalance_fence_for_test("prune-tenant", "prune-bkt", &format!("dummy-{i}"));
    }

    // Start online rebalance concurrently; wait deterministically until Stage-2 init finishes copying
    // seed_key to the staged shard AND Stage-3 write fence is visibly contended on the cancelled
    // client's HeldRebalanceFenceGuard.
    let rebal_handle = tokio::spawn({
        let api = api.clone();
        let principal = principal.clone();
        let plan = plan.clone();
        async move {
            api.execute_online_rebalance(
                &principal,
                "bkt",
                "idx",
                &plan,
                RebalanceOptions::default(),
            )
            .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if api.is_rebalance_fence_write_contended(principal.tenant(), "bkt", "idx")
                && let Some(pending) = catalog
                    .get_pending_rebalance(principal.tenant(), "bkt", "idx")
                    .await
                    .unwrap()
                && !pending.staged_shard_ids.is_empty()
                && engine
                    .read(&principal, &pending.staged_shard_ids[0])
                    .await
                    .is_ok_and(|snap| snap.records.contains_key(&seed_key))
            {
                assert_eq!(
                    pending.phase,
                    PendingRebalancePhase::Staging,
                    "cutover must wait for cancelled group-commit client guard before entering CuttingOver"
                );
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("rebalance timed out blocking on cancelled client's HeldRebalanceFenceGuard");

    let _ = release.send(());

    let report = tokio::time::timeout(Duration::from_secs(10), rebal_handle)
        .await
        .expect("rebalance timed out after releasing group-commit WAL put")
        .unwrap()
        .unwrap();
    assert_eq!(report.to_version, 2);

    let got = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec![seed_key, moved_key],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        got,
        vec![seed_doc, moved_doc],
        "v2 must retain committed write from client cancelled during group-commit WAL put"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h_02_unknown_outcome_rejects_competing_commit_at_same_version() {
    let base = OnlineHarness::new("tenant-h02-competing").await;
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = base
        .native
        .create_namespace_with_virtual_partitions(
            &base.principal,
            &ns,
            &schema,
            Vec::new(),
            2,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();

    // Two distinct plans both advancing v1 -> v2.
    let v1_map = v1.virtual_partition_map.as_ref().unwrap();
    let plan_orig = v1_map.plan_hot_shard_split(0, 3).unwrap();
    let plan_competing = v1_map.plan_hot_shard_split(1, 3).unwrap();
    assert_ne!(plan_orig.next_map(), plan_competing.next_map());

    let orig_moved_key = (0..1000usize)
        .map(|i| format!("h02-orig-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0 && plan_orig.next_map().shard_for_key(k) != 0)
        .unwrap();
    base.native
        .upsert(
            &base.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![test_doc(&orig_moved_key, 44, "orig-shard0")],
                idempotency_key: Some("h02-seed".into()),
            },
        )
        .await
        .unwrap();

    let fault_catalog = UnknownCommitCatalog::with_competing_commit_on_unknown(
        base.catalog.clone(),
        "competing-tok".into(),
        plan_competing.clone(),
    );
    let api_fault = Api::new(
        base.engine.clone(),
        fault_catalog,
        ApiConfig {
            region: "us-west-2".into(),
            account_id: "123456789012".into(),
            writer_owner: "rebalance_test_writer".into(),
        },
    )
    .unwrap();

    let err = api_fault
        .execute_online_rebalance(
            &base.principal,
            &ns.namespace,
            &ns.index,
            &plan_orig,
            RebalanceOptions {
                rebalance_id: Some("orig-tok".into()),
                reclaim_source_keys: true,
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::UnknownOutcome),
        "must reject competing commit at same version with UnknownOutcome, got {err:?}"
    );

    let current = base
        .catalog
        .get_index(base.principal.tenant(), &ns.namespace, &ns.index)
        .await
        .unwrap();
    assert_eq!(
        current.virtual_partition_map.as_ref(),
        Some(plan_competing.next_map())
    );
    assert_eq!(
        current.last_committed_rebalance,
        Some(CommittedRebalanceReceipt {
            fencing_token: "competing-tok".into(),
            from_version: 1,
            to_version: 2,
            executor_epoch: current
                .last_committed_rebalance
                .as_ref()
                .unwrap()
                .executor_epoch,
        })
    );
    // Donor shard 0 MUST NOT have been reclaimed by the superseded orig executor.
    let donor_snap = base
        .engine
        .read(&base.principal, &v1.shard_ids[0])
        .await
        .unwrap();
    assert!(
        donor_snap.records.contains_key(&orig_moved_key),
        "donor shard 0 key must remain untouched when competing commit won"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m_02_rebalance_write_preserves_capacity_error_through_internal_path() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let metadata = Arc::new(ObjectMetadata::new(fault_store.clone(), "m02-cap", None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), "m02-cap", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(8 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "m02_cap_writer".into(),
            },
        )
        .unwrap()
        .with_group_commit_queue(Duration::from_millis(5), 64 * 1024)
        .with_group_commit_capacity(1, 1)
        .unwrap(),
    );
    let native = Arc::new(NativeApi::new(api.clone()));
    let principal = Principal::local("tenant-m02-cap".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    let blocker_rec = catalog
        .create_index(principal.tenant(), "bkt", "blocker-idx", &schema)
        .await
        .unwrap();
    let target_ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "target-idx".into(),
    };
    let v1 = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &target_ns,
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let moved_key = (0..1000usize)
        .map(|i| format!("m02-moved-{i:04}"))
        .find(|k| plan.next_map().shard_for_key(k) == 1)
        .unwrap();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: target_ns.clone(),
                documents: vec![test_doc(&moved_key, 55, "m02-seed")],
                idempotency_key: Some("m02-seed".into()),
            },
        )
        .await
        .unwrap();

    // Saturate group-commit's sole pod-write permit via an unrelated paused WAL write.
    let (entered, release) = fault_store.arm_pause_wal_once(&blocker_rec.id.index);
    let blocker_ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "blocker-idx".into(),
    };
    let blocker_handle = tokio::spawn({
        let native = native.clone();
        let principal = principal.clone();
        async move {
            native
                .upsert(
                    &principal,
                    NativeUpsertRequest {
                        namespace: blocker_ns,
                        documents: vec![test_doc("blocker-k", 1, "blocker")],
                        idempotency_key: Some("m02-blocker".into()),
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), entered)
        .await
        .expect("blocker write timed out before saturating pod write permit")
        .unwrap();

    // Stage 1 reads succeed; Stage 2 copy hits group-commit pod capacity and must preserve Error::Capacity.
    let err = api
        .execute_online_rebalance(
            &principal,
            &target_ns.namespace,
            &target_ns.index,
            &plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap_err();
    let _ = release.send(());
    blocker_handle.await.unwrap().unwrap();
    assert!(
        matches!(err, Error::Capacity(_)),
        "expected Error::Capacity preserved across rebalance write path, got {err:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c3_01_cell_placement_advance_cannot_authorize_stale_rebalance_writer() {
    use s3search::{CellPlacementFence, metadata::Metadata};
    use s3v_commit::{
        WriterFenceEpochs, parse_cell_fence_epoch, parse_rebalance_fence_epoch,
        parse_writer_fence_epochs,
    };

    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let tenant = "tenant-c3-01";
    let cell_v5 = br#"{
        "tenant-c3-01": {
            "org_id": "tenant-c3-01",
            "cell_id": "cell-a",
            "placement_version": 5,
            "writer_fence_epoch": 5
        }
    }"#;
    let cell_fence_1 = Arc::new(CellPlacementFence::from_json("cell-a".into(), cell_v5).unwrap());
    let cell_fence_2 = Arc::new(CellPlacementFence::from_json("cell-a".into(), cell_v5).unwrap());
    let cell_fence_mig = Arc::new(CellPlacementFence::from_json("cell-a".into(), cell_v5).unwrap());
    let cell_fence_reclaim =
        Arc::new(CellPlacementFence::from_json("cell-a".into(), cell_v5).unwrap());

    let metadata_1 = Arc::new(ObjectMetadata::new(fault_store.clone(), "c3-01", None).unwrap());
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), "c3-01", None, metadata_1.clone())
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let make_api = |tag: &str, meta: Arc<ObjectMetadata>, fence: Arc<CellPlacementFence>| {
        let eng = Arc::new(
            Engine::new(meta, blobs.clone())
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_cell_placement_fence(Arc::clone(&fence)),
        );
        let api = Arc::new(
            Api::new(
                eng.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: format!("c301_{tag}"),
                },
            )
            .unwrap()
            .with_cell_placement_fence(fence),
        );
        (eng, api)
    };
    let (_eng_1, api_1) = make_api("writer_1", metadata_1.clone(), Arc::clone(&cell_fence_1));
    let metadata_2 = Arc::new(ObjectMetadata::new(fault_store.clone(), "c3-01", None).unwrap());
    let (eng_2, api_2) = make_api("writer_2", metadata_2.clone(), Arc::clone(&cell_fence_2));
    let metadata_mig = Arc::new(ObjectMetadata::new(fault_store.clone(), "c3-01", None).unwrap());
    let (_eng_mig, api_mig) = make_api("writer_mig", metadata_mig, Arc::clone(&cell_fence_mig));
    let metadata_reclaim =
        Arc::new(ObjectMetadata::new(fault_store.clone(), "c3-01", None).unwrap());
    let (_eng_reclaim, api_reclaim) = make_api(
        "writer_reclaim",
        metadata_reclaim,
        Arc::clone(&cell_fence_reclaim),
    );
    let native_1 = Arc::new(NativeApi::new(api_1.clone()));
    let native_2 = Arc::new(NativeApi::new(api_2.clone()));
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, "bkt").await.unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    let v1 = native_1
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan_1_to_2 = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let v1_to_s1_key = (0..1000usize)
        .map(|i| format!("c301-reclaim-{i:04}"))
        .find(|k| plan_1_to_2.next_map().shard_for_key(k) == 1)
        .unwrap();
    native_2
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![test_doc(&v1_to_s1_key, 11, "reclaim-seed")],
                idempotency_key: Some("c301-seed-reclaim".into()),
            },
        )
        .await
        .unwrap();
    let v2_report = api_2
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan_1_to_2,
            RebalanceOptions {
                reclaim_source_keys: false,
                rebalance_id: Some("c301-v1-v2".into()),
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    let v2_map = v2_report
        .committed_record
        .virtual_partition_map
        .clone()
        .unwrap();

    let s1_seed_key = (0..1000usize)
        .map(|i| format!("c301-s1-seed-{i:04}"))
        .find(|k| v2_map.shard_for_key(k) == 1)
        .unwrap();
    native_2
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![test_doc(&s1_seed_key, 12, "mig-seed")],
                idempotency_key: Some("c301-seed-mig".into()),
            },
        )
        .await
        .unwrap();

    let moved_key = (0..1000usize)
        .map(|i| format!("c301-paused-{i:04}"))
        .find(|k| v2_map.shard_for_key(k) == 0 && k != &v1_to_s1_key)
        .unwrap();
    let moved_vp = v2_map.virtual_partition_for_key(&moved_key);
    let mut owners_v3 = v2_map.owners().to_vec();
    owners_v3[moved_vp] = 1;
    let map_v3 = VirtualPartitionMap::from_parts(
        3,
        2,
        v2_map.pin_shard_count(),
        ShardRouting::KeyHash,
        owners_v3,
    )
    .unwrap();
    let plan_2_to_3 = RebalancePlan::from_parts(
        map_v3,
        vec![PartitionMove {
            virtual_partition: u16::try_from(moved_vp).unwrap(),
            from_shard: 0,
            to_shard: 1,
        }],
    )
    .unwrap();

    let s1_mig_vp = v2_map.virtual_partition_for_key(&s1_seed_key);
    let mut owners_mig = v2_map.owners().to_vec();
    owners_mig[s1_mig_vp] = 0;
    let map_mig = VirtualPartitionMap::from_parts(
        3,
        2,
        v2_map.pin_shard_count(),
        ShardRouting::KeyHash,
        owners_mig,
    )
    .unwrap();
    let plan_stale_mig = RebalancePlan::from_parts(
        map_mig,
        vec![PartitionMove {
            virtual_partition: u16::try_from(s1_mig_vp).unwrap(),
            from_shard: 1,
            to_shard: 0,
        }],
    )
    .unwrap();

    let paused_doc = test_doc(&moved_key, 31, "paused-v2-cell5");
    let s0_id = v1.id.index.clone();
    let control_suffix = format!("/slot-control/{s0_id}");

    // 1. Pause a real V2/cell=5 client write strictly at `/slot-control/{s0_id}` GET (after `/requests/`).
    let client_suffix = control_suffix.clone();
    let (client_entered, client_release) =
        fault_store.arm_pause_get_predicate_once(move |loc| loc.ends_with(&client_suffix));
    let paused_client_task = tokio::spawn({
        let native_1 = Arc::clone(&native_1);
        let principal = principal.clone();
        let ns = ns.clone();
        let doc = paused_doc.clone();
        async move {
            native_1
                .upsert(
                    &principal,
                    NativeUpsertRequest {
                        namespace: ns,
                        documents: vec![doc],
                        idempotency_key: Some("c301-paused-write".into()),
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), client_entered)
        .await
        .expect("paused v2 client write timed out before slot-control GET")
        .unwrap();

    // 2. Pause a real V2/cell=5 source reclamation caller strictly at `/slot-control/{s0_id}` claim GET.
    let reclaim_ctrl_gets_before = fault_store.count_gets_ending_with(&control_suffix);
    let reclaim_suffix = control_suffix.clone();
    let (reclaim_entered, reclaim_release) =
        fault_store.arm_pause_get_after_skips(1, move |loc| loc.ends_with(&reclaim_suffix));
    let paused_reclaim_task = tokio::spawn({
        let api_reclaim = Arc::clone(&api_reclaim);
        let principal = principal.clone();
        let ns = ns.clone();
        async move {
            api_reclaim
                .reclaim_moved_source_keys(
                    &principal,
                    &ns.namespace,
                    &ns.index,
                    &[0],
                    2,
                    "c301-paused-reclaim",
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), reclaim_entered)
        .await
        .expect("paused v2 reclaim timed out before slot-control claim GET")
        .unwrap();
    assert_eq!(
        fault_store.count_gets_ending_with(&control_suffix) - reclaim_ctrl_gets_before,
        2,
        "reclamation must finish snapshot read GET before pausing at claim GET"
    );

    // 3. Pause a real V2/cell=5 migration executor targeting `s0` strictly at `/slot-control/{s0_id}` claim GET.
    let mig_ctrl_gets_before = fault_store.count_gets_ending_with(&control_suffix);
    let mig_suffix = control_suffix.clone();
    let (mig_entered, mig_release) =
        fault_store.arm_pause_get_after_skips(1, move |loc| loc.ends_with(&mig_suffix));
    let paused_mig_task = tokio::spawn({
        let api_mig = Arc::clone(&api_mig);
        let principal = principal.clone();
        let ns = ns.clone();
        async move {
            api_mig
                .execute_online_rebalance(
                    &principal,
                    &ns.namespace,
                    &ns.index,
                    &plan_stale_mig,
                    RebalanceOptions {
                        rebalance_id: Some("c301-stale-mig".into()),
                        ..RebalanceOptions::default()
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), mig_entered)
        .await
        .expect("paused v2 migration timed out before slot-control claim GET")
        .unwrap();
    assert_eq!(
        fault_store.count_gets_ending_with(&control_suffix) - mig_ctrl_gets_before,
        2,
        "migration must complete destination snapshot GET before pausing at claim GET"
    );

    // Abort stalled migration and advance V2 -> V3 under cell 5 BEFORE cell 6 placement arrives.
    catalog
        .abort_index_rebalance(tenant, &ns.namespace, &ns.index, 2, "c301-stale-mig", None)
        .await
        .unwrap();
    let report = api_2
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan_2_to_3,
            RebalanceOptions {
                rebalance_id: Some("c301-v2-v3".into()),
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    let shard0 = &report.committed_record.shard_ids[0];
    let rebal_epoch = report.committed_record.write_fence_epoch;
    assert!(rebal_epoch > v2_report.committed_record.write_fence_epoch);

    // Advance placement fences to cell 6 BEFORE any legitimate cell=6 claim has occurred.
    let cell_v6 = br#"{
        "tenant-c3-01": {
            "org_id": "tenant-c3-01",
            "cell_id": "cell-a",
            "placement_version": 6,
            "writer_fence_epoch": 6
        }
    }"#;
    cell_fence_1.reload_from_json(cell_v6).unwrap();
    cell_fence_2.reload_from_json(cell_v6).unwrap();
    cell_fence_mig.reload_from_json(cell_v6).unwrap();
    cell_fence_reclaim.reload_from_json(cell_v6).unwrap();

    let metadata_stale = Arc::new(ObjectMetadata::new(fault_store.clone(), "c3-01", None).unwrap());
    let stale_rebal_owner =
        s3v_commit::format_scoped_writer_owner("w-stale-client", Some(6), None).unwrap();
    let stale_rebal = metadata_stale
        .claim_writer_for_fence_epochs(
            shard0,
            &stale_rebal_owner,
            WriterFenceEpochs {
                cell: 6,
                rebalance: 0,
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(stale_rebal, Error::Fenced),
        "higher cell epoch must NOT override newer rebalance epoch: {stale_rebal:?}"
    );
    let stale_cell_owner =
        s3v_commit::format_scoped_writer_owner("w-cell5", Some(5), Some(rebal_epoch)).unwrap();
    let stale_cell_tok = s3search::model::WriterToken {
        owner: stale_cell_owner,
        epoch: 1,
    };
    assert!(matches!(
        cell_fence_1.verify_write_token(tenant, Some(&stale_cell_tok)),
        Err(Error::Fenced)
    ));

    // Release paused V2/cell=5 production migration, reclamation, and client callers.
    let _ = mig_release.send(());
    let mig_err = paused_mig_task.await.unwrap().unwrap_err();
    assert!(
        matches!(mig_err, Error::Fenced),
        "paused stale V2 migration must fail closed after V3/cell=6: {mig_err:?}"
    );

    let _ = reclaim_release.send(());
    let reclaim_err = paused_reclaim_task.await.unwrap().unwrap_err();
    assert!(
        matches!(reclaim_err, Error::Fenced),
        "paused stale V2 reclamation must fail closed after V3/cell=6: {reclaim_err:?}"
    );

    let _ = client_release.send(());
    paused_client_task
        .await
        .unwrap()
        .expect("paused client write must fence old shard 0 and retry cleanly on v3/cell=6");
    let shard0_snap = eng_2.read(&principal, shard0).await.unwrap();
    assert!(
        !shard0_snap.records.contains_key(&moved_key),
        "fenced v2/cell=5 write must NOT land on shard 0 after cell=6 + v3 commit"
    );
    assert!(
        !shard0_snap.records.contains_key(&s1_seed_key),
        "fenced v2/cell=5 migration must NOT write s1_seed_key onto shard 0"
    );
    let shard1_snap = eng_2
        .read(&principal, &report.committed_record.shard_ids[1])
        .await
        .unwrap();
    assert_eq!(
        shard1_snap.records.get(&moved_key).map(|v| &v.document),
        Some(&paused_doc)
    );

    let post_doc = test_doc("c301-live", 7, "post-cell-6");
    native_2
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![post_doc.clone()],
                idempotency_key: Some("c301-live".into()),
            },
        )
        .await
        .unwrap();
    let got = native_2
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec!["c301-live".into()],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(got, vec![post_doc]);

    let live_owner =
        s3v_commit::format_scoped_writer_owner("c301_writer_2", Some(6), Some(rebal_epoch))
            .unwrap();
    let live_tok = metadata_2
        .claim_writer_for_fence_epochs(
            shard0,
            &live_owner,
            WriterFenceEpochs {
                cell: 6,
                rebalance: rebal_epoch,
            },
        )
        .await
        .expect("current (cell=6, rebalance=current) claim must succeed");
    assert_eq!(parse_cell_fence_epoch(&live_tok.owner), Some(6));
    assert_eq!(
        parse_rebalance_fence_epoch(&live_tok.owner),
        Some(rebal_epoch)
    );
    assert_eq!(
        parse_writer_fence_epochs(&live_tok.owner),
        WriterFenceEpochs {
            cell: 6,
            rebalance: rebal_epoch,
        }
    );
    cell_fence_2
        .verify_write_token(tenant, Some(&live_tok))
        .expect("cell fence verify_write_token must accept cell=6");

    let stale_cell_durable =
        s3v_commit::format_scoped_writer_owner("w-durable-cell5", Some(5), Some(rebal_epoch))
            .unwrap();
    let durable_err = metadata_stale
        .claim_writer_for_fence_epochs(
            shard0,
            &stale_cell_durable,
            WriterFenceEpochs {
                cell: 5,
                rebalance: rebal_epoch,
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(durable_err, Error::Fenced),
        "durable cell=6 must reject stale cell=5 claim at current rebalance epoch: {durable_err:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h3_01_superseded_executor_cannot_abort_active_replacement() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let ns_name = "h3-01";
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let meta_1 = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng_1 = Arc::new(Engine::new(
        meta_1,
        Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
    ));
    let api_1 = Arc::new(
        Api::new(
            eng_1,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "exec_1_writer".into(),
            },
        )
        .unwrap(),
    );
    let meta_2 = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng_2 = Arc::new(Engine::new(
        meta_2,
        Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
    ));
    let api_2 = Arc::new(
        Api::new(
            eng_2,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "exec_2_writer".into(),
            },
        )
        .unwrap(),
    );
    let native_1 = Arc::new(NativeApi::new(api_1.clone()));
    let principal = Principal::local("tenant-h3-01".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = native_1
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let moved_key = (0..1000usize)
        .map(|i| format!("h301-{i:04}"))
        .find(|k| plan.next_map().shard_for_key(k) == 1)
        .unwrap();
    let seed_doc = test_doc(&moved_key, 17, "h301-seed");
    native_1
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![seed_doc.clone()],
                idempotency_key: Some("h301-seed".into()),
            },
        )
        .await
        .unwrap();

    // Pause exec 1 mid Stage 2 WAL copy on T_new.
    let (entered_1, release_1) =
        fault_store.arm_pause_staged_wal_once(&v1.effective_shards()[0].index);
    let rebal_1 = tokio::spawn({
        let api_1 = api_1.clone();
        let principal = principal.clone();
        let plan = plan.clone();
        async move {
            api_1
                .execute_online_rebalance(
                    &principal,
                    "bkt",
                    "idx",
                    &plan,
                    RebalanceOptions {
                        rebalance_id: Some("h301-shared-tok".into()),
                        ..RebalanceOptions::default()
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), entered_1)
        .await
        .expect("exec 1 timed out in Stage 2")
        .unwrap();

    // Arm second pause for exec 2's Stage 2 WAL copy BEFORE commit (while exec 2 holds epoch=2 in Staging).
    let (entered_2, release_2) =
        fault_store.arm_pause_staged_wal_once(&v1.effective_shards()[0].index);
    let rebal_2 = tokio::spawn({
        let api_2 = api_2.clone();
        let principal = principal.clone();
        let plan = plan.clone();
        async move {
            api_2
                .execute_online_rebalance(
                    &principal,
                    "bkt",
                    "idx",
                    &plan,
                    RebalanceOptions {
                        rebalance_id: Some("h301-shared-tok".into()),
                        ..RebalanceOptions::default()
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), entered_2)
        .await
        .expect("exec 2 timed out in Stage 2 takeover")
        .unwrap();

    // Release superseded exec 1 while exec 2 is STILL Staging (not yet committed!):
    // exec 1 hits Error::Fenced, runs automatic AbortAndFail cleanup, and MUST NOT abort exec 2!
    let _ = release_1.send(());
    let err_1 = rebal_1
        .await
        .unwrap()
        .expect_err("superseded exec 1 must return Error::Fenced");
    assert!(matches!(err_1, Error::Fenced), "{err_1:?}");

    let pending_after_1 = catalog
        .get_pending_rebalance(principal.tenant(), "bkt", "idx")
        .await
        .unwrap()
        .expect("exec 2 pending rebalance must remain active after exec 1 AbortAndFail");
    assert_eq!(pending_after_1.phase, PendingRebalancePhase::Staging);
    assert!(pending_after_1.executor_epoch >= 2);

    // Release exec 2 and confirm clean commit + full parity.
    let _ = release_2.send(());
    let report_2 = rebal_2
        .await
        .unwrap()
        .expect("exec 2 replacement must commit cleanly");
    assert_eq!(report_2.to_version, 2);

    let got = NativeApi::new(api_2)
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec![moved_key],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(got, vec![seed_doc]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h3_02_cross_instance_read_revalidates_against_concurrent_donor_reclamation() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let ns_name = "h3-02";
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let meta_a = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng_a = Arc::new(Engine::new(
        meta_a,
        Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
    ));
    let api_a = Arc::new(
        Api::new(
            eng_a,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h302_a".into(),
            },
        )
        .unwrap(),
    );
    let meta_b = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng_b = Arc::new(Engine::new(
        meta_b,
        Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
    ));
    let api_b = Arc::new(
        Api::new(
            eng_b,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h302_b".into(),
            },
        )
        .unwrap(),
    );
    let native_a = Arc::new(NativeApi::new(api_a.clone()));
    let native_b = Arc::new(NativeApi::new(api_b.clone()));

    let principal = Principal::local("tenant-h3-02".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = native_a
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let moved_key = (0..1000usize)
        .map(|i| format!("h302-{i:04}"))
        .find(|k| plan.next_map().shard_for_key(k) == 1)
        .unwrap();
    let doc = test_doc(&moved_key, 29, "h302-live");
    native_a
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc.clone()],
                idempotency_key: Some("h302-seed".into()),
            },
        )
        .await
        .unwrap();

    // Warm Api B cache on v1 and keep cache warm; pause Api B on donor S_0 WAL/slot GET.
    assert_eq!(
        native_b
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: vec![moved_key.clone()],
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap(),
        vec![doc.clone()]
    );
    let s0_id = v1.effective_shards()[0].index.clone();
    let (entered_get, release_get) = fault_store
        .arm_pause_get_predicate_once(move |loc| loc.contains(&format!("/indexes/{s0_id}/")));

    let read_task = tokio::spawn({
        let native_b = native_b.clone();
        let principal = principal.clone();
        let ns = ns.clone();
        let moved_key = moved_key.clone();
        async move {
            native_b
                .get(
                    &principal,
                    NativeGetRequest {
                        namespace: ns,
                        keys: vec![moved_key],
                        include_vector: true,
                        include_metadata: true,
                        include_text: false,
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), entered_get)
        .await
        .expect("Api B GET on donor S_0 timed out")
        .unwrap();

    // Api A executes full split + donor reclamation on S_0 while Api B is paused before reading S_0.
    let report = api_a
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions {
                reclaim_source_keys: true,
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);

    // Release Api B; S_0 no longer has moved_key, so Api B must revalidate routing to v2, retry on S_1,
    // and still return the live document.
    let _ = release_get.send(());
    let got = read_task
        .await
        .unwrap()
        .expect("cross-instance read after concurrent donor reclamation must succeed on v2");
    assert_eq!(got, vec![doc]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h3_03_concurrent_logical_retries_across_map_versions_never_resurrect() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let ns_name = "h3-03";
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let meta_1 = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng_1 = Arc::new(Engine::new(
        meta_1,
        Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
    ));
    let api_1 = Arc::new(
        Api::new(
            eng_1,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h303_a".into(),
            },
        )
        .unwrap(),
    );
    let meta_2 = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng_2 = Arc::new(Engine::new(
        meta_2,
        Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs()),
    ));
    let api_2 = Arc::new(
        Api::new(
            eng_2,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h303_b".into(),
            },
        )
        .unwrap(),
    );
    let native_1 = Arc::new(NativeApi::new(api_1.clone()));
    let native_2 = Arc::new(NativeApi::new(api_2.clone()));

    let principal = Principal::local("tenant-h3-03".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = native_1
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_hot_shard_split(0, 5)
        .unwrap();
    let k_moved = (0..1000usize)
        .map(|i| format!("h303-move-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0 && plan.next_map().shard_for_key(k) == 4)
        .unwrap();
    let k_keep = (0..1000usize)
        .map(|i| format!("h303-keep-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 3 && plan.next_map().shard_for_key(k) == 3)
        .unwrap();

    let doc_moved = test_doc(&k_moved, 10, "moved");
    let doc_keep = test_doc(&k_keep, 11, "keep");
    let idem = "h303-shared-idem".to_owned();

    // Request A on Api 1 pauses right on unaffected S_keep (shard 3) WAL PUT.
    let (entered_keep, release_keep) = fault_store.arm_pause_wal_once(&v1.shard_ids[3].index);
    let req_a = tokio::spawn({
        let native_1 = native_1.clone();
        let principal = principal.clone();
        let ns = ns.clone();
        let docs = vec![doc_moved.clone(), doc_keep.clone()];
        let idem = idem.clone();
        async move {
            native_1
                .upsert(
                    &principal,
                    NativeUpsertRequest {
                        namespace: ns,
                        documents: docs,
                        idempotency_key: Some(idem),
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), entered_keep)
        .await
        .expect("Request A timed out before S_keep WAL PUT")
        .unwrap();

    // Rebalance splits ONLY shard 0 -> v2 while S_keep (shard 3) is unaffected and Request A is paused.
    let report = api_2
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);

    // Retry B on Api 2 (v2) with same idempotency_key completes both keys cleanly.
    native_2
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc_moved.clone(), doc_keep],
                idempotency_key: Some(idem),
            },
        )
        .await
        .unwrap();

    // Client deletes k_keep on v2.
    native_2
        .delete(
            &principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec![k_keep.clone()],
                idempotency_key: Some("h303-del-keep".into()),
            },
        )
        .await
        .unwrap();

    // Release delayed Request A on S_keep: identical stable_chunk_write_id deduplicates it cleanly -> zero resurrection!
    let _ = release_keep.send(());
    req_a
        .await
        .unwrap()
        .expect("delayed Request A deduplicated cleanly on S_keep");

    let got_keep = native_2
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec![k_keep, k_moved.clone()],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        got_keep,
        vec![doc_moved],
        "deleted k_keep must NOT resurrect from delayed cross-version Request A"
    );

    // Final receipt CAS failure must surface Error::UnknownOutcome instead of false Ok(()).
    fault_store.arm_fail_put_needle("rebalance-idempotency/", 1, 1);
    let receipt_err = native_2
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns,
                documents: vec![test_doc("h303-receipt-fail", 42, "fail-complete")],
                idempotency_key: Some("h303-receipt-fail-key".into()),
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(receipt_err, Error::UnknownOutcome),
        "failed final receipt completion must return Error::UnknownOutcome, got {receipt_err:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m3_02_public_native_sharded_writes_preserve_429_capacity() {
    use s3search::engine::EngineLimits;

    for use_group_commit in [false, true] {
        let backing = Arc::new(InMemory::new());
        let fault_store = FaultingObjectStore::new(backing);
        let ns_tag = if use_group_commit {
            "m302-gc"
        } else {
            "m302-eng"
        };
        let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_tag, None).unwrap());
        let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
        let catalog = Arc::new(
            ObjectCatalog::new(fault_store.clone(), ns_tag, None, meta.clone())
                .unwrap()
                .with_bucket_pool(pool),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
        let engine = if use_group_commit {
            Arc::new(Engine::new(meta, blobs))
        } else {
            Arc::new(
                Engine::with_limits(
                    meta,
                    blobs,
                    EngineLimits {
                        operations: 1,
                        cpu_tasks: 1,
                        background_operations: 1,
                    },
                )
                .unwrap(),
            )
        };
        let mut api = Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: format!("{ns_tag}_writer"),
            },
        )
        .unwrap();
        if use_group_commit {
            api = api
                .with_group_commit_queue(Duration::from_millis(5), 64 * 1024)
                .with_group_commit_capacity(1, 1)
                .unwrap();
        }
        let native = Arc::new(NativeApi::new(Arc::new(api)));
        let principal = Principal::local(format!("tenant-{ns_tag}")).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bkt")
            .await
            .unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let blocker_rec = catalog
            .create_index(principal.tenant(), "bkt", "blocker", &schema)
            .await
            .unwrap();
        let sharded_ns = NamespaceRef {
            namespace: "bkt".into(),
            index: "sharded".into(),
        };
        native
            .create_namespace_with_virtual_partitions(
                &principal,
                &sharded_ns,
                &schema,
                Vec::new(),
                2,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let single_ns = NamespaceRef {
            namespace: "bkt".into(),
            index: "single".into(),
        };
        native
            .create_namespace(&principal, &single_ns, &schema)
            .await
            .unwrap();

        let (entered, release) = fault_store.arm_pause_wal_once(&blocker_rec.id.index);
        let blocker_task = tokio::spawn({
            let native = native.clone();
            let principal = principal.clone();
            async move {
                native
                    .upsert(
                        &principal,
                        NativeUpsertRequest {
                            namespace: NamespaceRef {
                                namespace: "bkt".into(),
                                index: "blocker".into(),
                            },
                            documents: vec![test_doc("b", 1, "b")],
                            idempotency_key: Some("b-1".into()),
                        },
                    )
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), entered)
            .await
            .expect("blocker write timed out before saturating capacity")
            .unwrap();

        let err_sharded = native
            .upsert(
                &principal,
                NativeUpsertRequest {
                    namespace: sharded_ns,
                    documents: vec![test_doc("m302-s", 3, "cap")],
                    idempotency_key: Some("m302-s".into()),
                },
            )
            .await
            .unwrap_err();
        let err_single = native
            .upsert(
                &principal,
                NativeUpsertRequest {
                    namespace: single_ns,
                    documents: vec![test_doc("m302-1", 4, "cap")],
                    idempotency_key: Some("m302-1".into()),
                },
            )
            .await
            .unwrap_err();

        let _ = release.send(());
        blocker_task.await.unwrap().unwrap();
        assert!(
            matches!(err_sharded, Error::Capacity(_)),
            "sharded NativeApi::upsert (group_commit={use_group_commit}) must preserve Capacity: {err_sharded:?}"
        );
        assert!(
            matches!(err_single, Error::Capacity(_)),
            "single-shard NativeApi::upsert (group_commit={use_group_commit}) must preserve Capacity: {err_single:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m3_03_concurrent_rebalance_is_bounded_by_semaphore() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), "m303-sem", None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), "m303-sem", None, meta.clone())
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let engine = Arc::new(Engine::new(meta, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "m303_sem".into(),
            },
        )
        .unwrap()
        .with_max_concurrent_rebalances(1)
        .unwrap(),
    );
    let native = Arc::new(NativeApi::new(api.clone()));
    let principal = Principal::local("tenant-m303-sem".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    let v1_a = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &NamespaceRef {
                namespace: "bkt".into(),
                index: "idx-a".into(),
            },
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let v1_b = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &NamespaceRef {
                namespace: "bkt".into(),
                index: "idx-b".into(),
            },
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan_a = v1_a
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let plan_b = v1_b
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let moved_a = (0..1000usize)
        .map(|i| format!("m303-a-{i:04}"))
        .find(|k| plan_a.next_map().shard_for_key(k) == 1)
        .unwrap();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: NamespaceRef {
                    namespace: "bkt".into(),
                    index: "idx-a".into(),
                },
                documents: vec![test_doc(&moved_a, 1, "a")],
                idempotency_key: Some("m303-a".into()),
            },
        )
        .await
        .unwrap();

    let (entered, release) =
        fault_store.arm_pause_staged_wal_once(&v1_a.effective_shards()[0].index);
    let rebal_a = tokio::spawn({
        let api = api.clone();
        let principal = principal.clone();
        let plan_a = plan_a.clone();
        async move {
            api.execute_online_rebalance(
                &principal,
                "bkt",
                "idx-a",
                &plan_a,
                RebalanceOptions::default(),
            )
            .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), entered)
        .await
        .expect("rebalance idx-a timed out in Stage 2")
        .unwrap();

    // Concurrent second rebalance AND standalone reclaim must immediately return Error::Capacity.
    let err_rebal_b = api
        .execute_online_rebalance(
            &principal,
            "bkt",
            "idx-b",
            &plan_b,
            RebalanceOptions::default(),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err_rebal_b, Error::Capacity(_)),
        "expected Capacity while rebalance semaphore is full: {err_rebal_b:?}"
    );
    let err_reclaim = api
        .reclaim_moved_source_keys(&principal, "bkt", "idx-b", &[0], 1, "tok")
        .await
        .unwrap_err();
    assert!(
        matches!(err_reclaim, Error::Capacity(_)),
        "expected Capacity on concurrent reclaim while semaphore is full: {err_reclaim:?}"
    );

    // Release idx-a and confirm it succeeds (including its internal reclaim_moved_source_keys_inner!).
    let _ = release.send(());
    let report_a = rebal_a.await.unwrap().unwrap();
    assert_eq!(report_a.to_version, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h4_01_regrouped_retry_chunk_never_resurrects_deleted_committed_key() {
    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let harness = Arc::new(OnlineHarness::with_store("tenant-h4-01", fault_store.clone()).await);
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = harness
        .native
        .create_namespace_with_virtual_partitions(
            &harness.principal,
            &ns,
            &schema,
            Vec::new(),
            2,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();

    let v1_map = v1.virtual_partition_map.as_ref().unwrap();
    let k_x = (0..1000usize)
        .map(|i| format!("h401-x-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0)
        .unwrap();
    let k_y = (0..1000usize)
        .map(|i| format!("h401-y-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 1)
        .unwrap();
    let vp_x = v1_map.virtual_partition_for_key(&k_x);
    let doc_x = test_doc(&k_x, 12, "committed-x");
    let doc_y = test_doc(&k_y, 13, "failed-y");
    let idem = "h401-partial-idem".to_owned();

    // Inject WAL PUT failure on shard 1 so X (shard 0) commits while Y (shard 1) fails.
    fault_store.arm_fail_wal_put(&v1.shard_ids[1].index, 0, 1);
    let err = harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc_x, doc_y.clone()],
                idempotency_key: Some(idem.clone()),
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Dependency(_) | Error::UnknownOutcome),
        "expected dependency or unknown outcome error, got {err:?}"
    );

    // Confirm X committed, then client deletes X cleanly before rebalance.
    assert_eq!(
        harness
            .native
            .get(
                &harness.principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: vec![k_x.clone(), k_y.clone()],
                    include_vector: true,
                    include_metadata: true,
                    include_text: false,
                },
            )
            .await
            .unwrap()
            .len(),
        1
    );
    harness
        .native
        .delete(
            &harness.principal,
            NativeDeleteRequest {
                namespace: ns.clone(),
                keys: vec![k_x.clone()],
                idempotency_key: Some("h401-del-x".into()),
            },
        )
        .await
        .unwrap();

    // Rebalance moving vp_x from shard 0 -> shard 1 so both X and Y hash to destination shard 1.
    let mut owners_v2 = v1_map.owners().to_vec();
    owners_v2[vp_x as usize] = 1;
    let map_v2 = VirtualPartitionMap::from_parts(
        2,
        2,
        v1_map.pin_shard_count(),
        ShardRouting::KeyHash,
        owners_v2,
    )
    .unwrap();
    let plan = RebalancePlan::from_parts(
        map_v2,
        vec![PartitionMove {
            virtual_partition: vp_x as u16,
            from_shard: 0,
            to_shard: 1,
        }],
    )
    .unwrap();
    let report = harness
        .api
        .execute_online_rebalance(
            &harness.principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);

    // Retry original request on v2: regrouped chunk on shard 1 must exclude already-committed X
    // and publish ONLY Y so deleted X is never resurrected.
    harness
        .native
        .upsert(
            &harness.principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![test_doc(&k_x, 12, "committed-x"), doc_y.clone()],
                idempotency_key: Some(idem),
            },
        )
        .await
        .unwrap();

    let got = harness
        .native
        .get(
            &harness.principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec![k_x.clone(), k_y.clone()],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        got,
        vec![doc_y.clone()],
        "deleted k_x must never resurrect in regrouped destination chunk"
    );
    let snap1 = harness
        .engine
        .read(&harness.principal, &report.committed_record.shard_ids[1])
        .await
        .unwrap();
    assert!(!snap1.records.contains_key(&k_x));
    assert_eq!(snap1.records.get(&k_y).map(|v| &v.document), Some(&doc_y));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h4_02_progressive_filtered_strong_query_revalidates_after_expansion() {
    use s3search::{
        checkpoint::build_and_publish_global_read_tree_from_representatives,
        metering::{MeteringSink, UsageEvent, UsageMeter},
    };

    struct RecordingSink(std::sync::Mutex<Vec<UsageEvent>>);

    #[async_trait]
    impl MeteringSink for RecordingSink {
        async fn emit_batch(&self, events: &[UsageEvent]) -> s3search::Result<()> {
            self.0.lock().unwrap().extend_from_slice(events);
            Ok(())
        }
    }

    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let ns_name = "h4-02";
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let meta_a = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng_a = Arc::new(Engine::new(meta_a, blobs.clone()));
    let api_a = Arc::new(
        Api::new(
            eng_a,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h402_a".into(),
            },
        )
        .unwrap(),
    );
    let meta_b = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng_b = Arc::new(Engine::new(meta_b, blobs.clone()));
    let sink = Arc::new(RecordingSink(std::sync::Mutex::new(Vec::new())));
    let usage_meter = Arc::new(
        UsageMeter::new(
            sink.clone(),
            eng_b.metrics(),
            16,
            64,
            Duration::from_secs(60),
        )
        .unwrap(),
    );
    let api_b = Arc::new(
        Api::new(
            eng_b,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h402_b".into(),
            },
        )
        .unwrap()
        .with_global_tree_shard_probes(1)
        .with_usage_meter(usage_meter.clone()),
    );
    let native_a = Arc::new(NativeApi::new(api_a.clone()));
    let native_b = Arc::new(NativeApi::new(api_b.clone()));

    let principal = Principal::local("tenant-h4-02".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = native_a
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let v1_map = v1.virtual_partition_map.as_ref().unwrap();
    let plan = v1_map.plan_hot_shard_split(3, 5).unwrap();
    let decoy_key = (0..1000usize)
        .map(|i| format!("h402-decoy-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0)
        .unwrap();
    let target_key = (0..1000usize)
        .map(|i| format!("h402-target-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 3 && plan.next_map().shard_for_key(k) == 4)
        .unwrap();

    let decoy_doc = Document {
        key: decoy_key,
        vector: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        metadata: BTreeMap::from([("kind".into(), json!("decoy"))]),
        text: None,
    };
    let target_doc = Document {
        key: target_key.clone(),
        vector: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        metadata: BTreeMap::from([("kind".into(), json!("target"))]),
        text: None,
    };
    native_a
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![decoy_doc, target_doc],
                idempotency_key: Some("h402-seed".into()),
            },
        )
        .await
        .unwrap();

    // Publish Global Read Tree routing query_vec=[1,0,...] initially to shard 0 ONLY (max_probes=1).
    let shard0_rep = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let distant_rep = vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    build_and_publish_global_read_tree_from_representatives(
        blobs.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        vec![
            vec![shard0_rep],
            vec![distant_rep.clone()],
            vec![distant_rep.clone()],
            vec![distant_rep],
        ],
        vec!["00".repeat(32); 4],
        4,
        1,
    )
    .await
    .unwrap();

    // Warm GlobalReadTree + v1 catalog on Api B.
    let warm_ok = native_b
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 1,
                filter: Some(s3search::query::Filter::Eq {
                    field: "kind".into(),
                    value: json!("target"),
                }),
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(warm_ok.hits.len(), 1);
    assert_eq!(warm_ok.hits[0].key, target_key);

    // Gate Api B ONLY on donor shard 3 (S_donor) GET, which is NOT in initial routed [0]
    // and is only touched during filtered expansion!
    let s3_id = v1.shard_ids[3].index.clone();
    let (entered_expand, release_expand) = fault_store
        .arm_pause_get_predicate_once(move |loc| loc.contains(&format!("/indexes/{s3_id}/")));

    let query_task = tokio::spawn({
        let native_b = Arc::clone(&native_b);
        let principal = principal.clone();
        let ns = ns.clone();
        async move {
            native_b
                .query(
                    &principal,
                    NativeQueryRequest {
                        namespace: ns,
                        mode: NativeQueryMode::Vector,
                        vector: Some(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                        text_query: None,
                        top_k: 1,
                        filter: Some(s3search::query::Filter::Eq {
                            field: "kind".into(),
                            value: json!("target"),
                        }),
                        fusion: FusionStrategy::Rrf { k: 60 },
                        include_vector: false,
                        include_metadata: true,
                        include_text: false,
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), entered_expand)
        .await
        .expect("Api B filtered expansion timed out reaching donor shard 3")
        .unwrap();

    // While Api B is gated on filtered expansion to shard 3 (AFTER initial v1 revalidation passed!),
    // Api A splits shard 3 -> 5 shards and reclaims k_target from shard 3.
    let report = api_a
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions {
                reclaim_source_keys: true,
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);

    // Release Api B: post-expansion revalidation must catch v2, retry, and return target_key.
    let _ = release_expand.send(());
    let resp = query_task
        .await
        .unwrap()
        .expect("progressive strong query across concurrent split+reclaim must succeed");
    assert_eq!(resp.hits.len(), 1);
    assert_eq!(resp.hits[0].key, target_key);

    // Run a clean post-v2 baseline query and verify the retried query's UsageEvent
    // accumulated scanned_vectors across both the discarded v1 attempt and the v2 retry.
    let post_clean = native_b
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 1,
                filter: Some(s3search::query::Filter::Eq {
                    field: "kind".into(),
                    value: json!("target"),
                }),
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(post_clean.hits.len(), 1);
    assert_eq!(post_clean.hits[0].key, target_key);

    usage_meter.flush().await.unwrap();
    let events: Vec<UsageEvent> = sink
        .0
        .lock()
        .unwrap()
        .iter()
        .filter(|e| e.operation == "query")
        .cloned()
        .collect();
    assert_eq!(
        events.len(),
        3,
        "expected warm v1 + retried + clean v2 events"
    );
    let v1_scanned = events[0].scanned_vectors;
    let retried_scanned = events[1].scanned_vectors;
    let clean_v2_scanned = events[2].scanned_vectors;
    assert!(v1_scanned > 0 && clean_v2_scanned > 0);
    assert_eq!(
        retried_scanned,
        v1_scanned + clean_v2_scanned,
        "retried strong query must accumulate work across both attempts"
    );
    assert!(retried_scanned > clean_v2_scanned);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m4_01_s3vectors_sharded_admission_rejection_returns_429() {
    for grouped in [false, true] {
        let backing = Arc::new(InMemory::new());
        let fault_store = FaultingObjectStore::new(backing);
        let ns_tag = if grouped { "m401-gc" } else { "m401-direct" };
        let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_tag, None).unwrap());
        let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
        let catalog = Arc::new(
            ObjectCatalog::new(fault_store.clone(), ns_tag, None, meta.clone())
                .unwrap()
                .with_bucket_pool(pool),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
        let engine = Arc::new(Engine::new(meta, blobs));
        let mut api = Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: format!("{ns_tag}_writer"),
            },
        )
        .unwrap();
        api = if grouped {
            api.with_group_commit_queue(Duration::from_millis(5), 64 * 1024)
                .with_group_commit_capacity(1, 1)
                .unwrap()
        } else {
            api.with_index_write_wait(Duration::ZERO)
        };
        let api = Arc::new(api);
        let native = NativeApi::new(api.clone());
        let principal = Principal::local(format!("tenant-{ns_tag}")).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bkt")
            .await
            .unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let blocker = catalog
            .create_index(principal.tenant(), "bkt", "blocker", &schema)
            .await
            .unwrap();
        let sharded = native
            .create_namespace_with_virtual_partitions(
                &principal,
                &NamespaceRef {
                    namespace: "bkt".into(),
                    index: "idx".into(),
                },
                &schema,
                Vec::new(),
                2,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();

        // Direct path saturates the shard-0 WriteLane (ACTIVE_WRITES = 2) with 2 concurrent
        // paused writes; grouped path saturates the sole pod write permit via `blocker`.
        let mut releases = Vec::new();
        let mut blocker_tasks = Vec::new();
        if grouped {
            let (entered, release) = fault_store.arm_pause_wal_once(&blocker.id.index);
            let api_c = Arc::clone(&api);
            let principal_c = principal.clone();
            let body = serde_json::to_vec(&json!({
                "vectorBucketName": "bkt",
                "indexName": "blocker",
                "vectors": [{
                    "key": "m401-hold-0000",
                    "data": { "float32": test_doc("hold", 1, "h").vector }
                }]
            }))
            .unwrap();
            blocker_tasks.push(tokio::spawn(async move {
                api_c
                    .dispatch_authenticated(&principal_c, "tok", "PutVectors", &body, None)
                    .await
            }));
            tokio::time::timeout(Duration::from_secs(5), entered)
                .await
                .expect("grouped saturation blocker timed out before WAL PUT")
                .unwrap();
            releases.push(release);
        } else {
            let hold_keys: Vec<String> = (0..1000usize)
                .map(|i| format!("m401-hold-{i:04}"))
                .filter(|k| sharded.shard_for_key(k) == 0)
                .take(2)
                .collect();
            let shard0_id = sharded.shard_ids[0].index.clone();
            for (slot, hold_key) in hold_keys.into_iter().enumerate() {
                let (entered, release) = if slot == 0 {
                    fault_store.arm_pause_wal_once(&shard0_id)
                } else {
                    let needle = format!("/indexes/{shard0_id}/");
                    fault_store.arm_pause_get_predicate_once(move |loc| {
                        loc.contains(&needle) && !loc.contains("/snapshot-freshness/")
                    })
                };
                let api_c = Arc::clone(&api);
                let principal_c = principal.clone();
                let body = serde_json::to_vec(&json!({
                    "vectorBucketName": "bkt",
                    "indexName": "idx",
                    "vectors": [{
                        "key": hold_key,
                        "data": { "float32": test_doc(&format!("hold-{slot}"), 1 + slot, "h").vector }
                    }]
                }))
                .unwrap();
                blocker_tasks.push(tokio::spawn(async move {
                    api_c
                        .dispatch_authenticated(&principal_c, "tok", "PutVectors", &body, None)
                        .await
                }));
                tokio::time::timeout(Duration::from_secs(5), entered)
                    .await
                    .expect("direct lane blocker timed out")
                    .unwrap();
                releases.push(release);
            }
        }

        let target_key = (0..1000usize)
            .map(|i| format!("m401-victim-{i:04}"))
            .find(|k| sharded.shard_for_key(k) == 0)
            .unwrap();
        let put_body = serde_json::to_vec(&json!({
            "vectorBucketName": "bkt",
            "indexName": "idx",
            "vectors": [{
                "key": target_key,
                "data": { "float32": test_doc("vic", 2, "v").vector }
            }]
        }))
        .unwrap();
        let put_resp = api
            .dispatch_authenticated(&principal, "tok", "PutVectors", &put_body, None)
            .await;
        assert_eq!(
            put_resp.status, 429,
            "S3 Vectors sharded PutVectors saturation (grouped={grouped}) must return HTTP 429: status={} error={:?} body={}",
            put_resp.status, put_resp.error_code, put_resp.body,
        );
        assert_eq!(put_resp.error_code, Some("TooManyRequestsException"));

        let del_body = serde_json::to_vec(&json!({
            "vectorBucketName": "bkt",
            "indexName": "idx",
            "keys": [target_key]
        }))
        .unwrap();
        let del_resp = api
            .dispatch_authenticated(&principal, "tok", "DeleteVectors", &del_body, None)
            .await;
        assert_eq!(
            del_resp.status, 429,
            "S3 Vectors sharded DeleteVectors saturation (grouped={grouped}) must return HTTP 429: status={} error={:?} body={}",
            del_resp.status, del_resp.error_code, del_resp.body,
        );
        assert_eq!(del_resp.error_code, Some("TooManyRequestsException"));

        for release in releases {
            let _ = release.send(());
        }
        for blocker_task in blocker_tasks {
            let blocker_resp = blocker_task.await.unwrap();
            assert_eq!(blocker_resp.status, 200);
        }

        let metrics_text = engine.metrics().render_prometheus_text().unwrap();
        assert!(
            metrics_text.contains("s3search_api_index_write_rejections_total{"),
            "expected write rejection counter to be recorded: {metrics_text}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m5_02_s3vectors_sharded_engine_capacity_returns_429_and_storage_dependency_stays_503() {
    use s3search::engine::EngineLimits;

    for grouped in [false, true] {
        let backing = Arc::new(InMemory::new());
        let fault_store = FaultingObjectStore::new(backing);
        let ns_tag = if grouped { "m502-gc" } else { "m502-direct" };
        let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_tag, None).unwrap());
        let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
        let catalog = Arc::new(
            ObjectCatalog::new(fault_store.clone(), ns_tag, None, meta.clone())
                .unwrap()
                .with_bucket_pool(pool),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
        let engine = Arc::new(
            Engine::with_limits(
                meta,
                blobs,
                EngineLimits {
                    operations: 1,
                    cpu_tasks: 1,
                    background_operations: 1,
                },
            )
            .unwrap(),
        );
        let mut api = Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: format!("{ns_tag}_writer"),
            },
        )
        .unwrap();
        if grouped {
            api = api
                .with_group_commit_queue(Duration::from_millis(5), 64 * 1024)
                .with_group_commit_capacity(8, 8)
                .unwrap();
        }
        let api = Arc::new(api);
        let native = NativeApi::new(api.clone());
        let principal = Principal::local(format!("tenant-{ns_tag}")).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bkt")
            .await
            .unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };
        let blocker = catalog
            .create_index(principal.tenant(), "bkt", "blocker", &schema)
            .await
            .unwrap();
        let sharded = native
            .create_namespace_with_virtual_partitions(
                &principal,
                &NamespaceRef {
                    namespace: "bkt".into(),
                    index: "idx".into(),
                },
                &schema,
                Vec::new(),
                2,
                16,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();

        // Exhaust the sole Engine operation permit while publication admission remains open.
        let (entered, release) = fault_store.arm_pause_wal_once(&blocker.id.index);
        let blocker_task = tokio::spawn({
            let api = Arc::clone(&api);
            let principal = principal.clone();
            let body = serde_json::to_vec(&json!({
                "vectorBucketName": "bkt",
                "indexName": "blocker",
                "vectors": [{
                    "key": "m502-hold",
                    "data": { "float32": test_doc("hold", 1, "h").vector }
                }]
            }))
            .unwrap();
            async move {
                api.dispatch_authenticated(&principal, "tok", "PutVectors", &body, None)
                    .await
            }
        });
        tokio::time::timeout(Duration::from_secs(5), entered)
            .await
            .expect("blocker timed out before WAL PUT")
            .unwrap();

        let target_key = (0..1000usize)
            .map(|i| format!("m502-victim-{i:04}"))
            .find(|k| sharded.shard_for_key(k) == 0)
            .unwrap();
        let put_body = serde_json::to_vec(&json!({
            "vectorBucketName": "bkt",
            "indexName": "idx",
            "vectors": [{
                "key": target_key,
                "data": { "float32": test_doc("vic", 2, "v").vector }
            }]
        }))
        .unwrap();
        let put_resp = api
            .dispatch_authenticated(&principal, "tok", "PutVectors", &put_body, None)
            .await;
        assert_eq!(
            put_resp.status, 429,
            "S3 Vectors PutVectors engine capacity exhaustion (grouped={grouped}) must return 429: status={} error={:?} body={}",
            put_resp.status, put_resp.error_code, put_resp.body
        );
        assert_eq!(put_resp.error_code, Some("TooManyRequestsException"));

        let del_body = serde_json::to_vec(&json!({
            "vectorBucketName": "bkt",
            "indexName": "idx",
            "keys": [target_key]
        }))
        .unwrap();
        let del_resp = api
            .dispatch_authenticated(&principal, "tok", "DeleteVectors", &del_body, None)
            .await;
        assert_eq!(
            del_resp.status, 429,
            "S3 Vectors DeleteVectors engine capacity exhaustion (grouped={grouped}) must return 429: status={} error={:?} body={}",
            del_resp.status, del_resp.error_code, del_resp.body
        );
        assert_eq!(del_resp.error_code, Some("TooManyRequestsException"));

        let _ = release.send(());
        let blocker_resp = blocker_task.await.unwrap();
        assert_eq!(blocker_resp.status, 200);

        let metrics_text = engine.metrics().render_prometheus_text().unwrap();
        assert!(
            metrics_text
                .contains("s3search_api_index_write_rejections_total{reason=\"engine_capacity\"}"),
            "expected engine_capacity write rejection metric: {metrics_text}"
        );

        // Storage dependency failure on sharded write still maps to 503 ServiceUnavailableException.
        let shard0_key = (0..1000usize)
            .map(|i| format!("m502-dep-{i:04}"))
            .find(|k| sharded.shard_for_key(k) == 0)
            .unwrap();
        let dep_body = serde_json::to_vec(&json!({
            "vectorBucketName": "bkt",
            "indexName": "idx",
            "vectors": [{
                "key": shard0_key,
                "data": { "float32": test_doc("dep", 3, "d").vector }
            }]
        }))
        .unwrap();
        fault_store.arm_fail_get_needle(&format!("/indexes/{}/", sharded.shard_ids[0].index), 0, 8);
        let dep_resp = api
            .dispatch_authenticated(&principal, "tok", "PutVectors", &dep_body, None)
            .await;
        assert_eq!(
            dep_resp.status, 503,
            "storage dependency failure on sharded write must stay 503: status={} error={:?} body={}",
            dep_resp.status, dep_resp.error_code, dep_resp.body
        );
        assert_eq!(dep_resp.error_code, Some("ServiceUnavailableException"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m5_04_same_shard_count_rebalance_bypasses_obsolete_global_tree_warm_and_cold() {
    use s3search::checkpoint::{
        build_and_publish_global_read_tree_from_representatives_with_partition_map,
        load_global_read_tree, virtual_partition_map_digest,
    };

    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let ns_name = "m5-04";
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let make_api = |tag: &str| {
        let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
        let eng = Arc::new(Engine::new(meta, blobs.clone()));
        let api = Arc::new(
            Api::new(
                eng,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: format!("m504_{tag}"),
                },
            )
            .unwrap()
            .with_global_tree_shard_probes(1),
        );
        let native = Arc::new(NativeApi::new(api.clone()));
        (api, native)
    };
    let (api_warm, native_warm) = make_api("warm");
    let principal = Principal::local("tenant-m5-04".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = native_warm
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            2,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let v1_map = v1.virtual_partition_map.as_ref().unwrap();
    let moved_key = (0..1000usize)
        .map(|i| format!("m504-move-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0)
        .unwrap();
    let vp_move = v1_map.virtual_partition_for_key(&moved_key);
    let stay_shard1_key = (0..1000usize)
        .map(|i| format!("m504-s1-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 1)
        .unwrap();

    let moved_doc = Document {
        key: moved_key.clone(),
        vector: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        metadata: Default::default(),
        text: None,
    };
    let decoy_doc = Document {
        key: stay_shard1_key,
        vector: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        metadata: Default::default(),
        text: None,
    };
    native_warm
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![moved_doc, decoy_doc],
                idempotency_key: Some("m504-seed".into()),
            },
        )
        .await
        .unwrap();

    // Publish 1-probe tree bound to v1 where query [1,0,...] probes ONLY shard 0.
    build_and_publish_global_read_tree_from_representatives_with_partition_map(
        blobs.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        vec![
            vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            vec![vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        ],
        vec!["00".repeat(32); 2],
        2,
        1,
        Some(v1_map),
    )
    .await
    .unwrap();

    let query_req = || NativeQueryRequest {
        namespace: ns.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 1,
        filter: None,
        fusion: FusionStrategy::Rrf { k: 60 },
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };

    // Warm v1 tree + catalog on api_warm.
    let pre = native_warm.query(&principal, query_req()).await.unwrap();
    assert_eq!(pre.hits.len(), 1);
    assert_eq!(pre.hits[0].key, moved_key);

    // Move vp_move from shard 0 -> shard 1 (same shard count = 2, identical shard IDs) and reclaim donor.
    let mut owners_v2 = v1_map.owners().to_vec();
    owners_v2[vp_move as usize] = 1;
    let map_v2 = VirtualPartitionMap::from_parts(
        2,
        2,
        v1_map.pin_shard_count(),
        ShardRouting::KeyHash,
        owners_v2,
    )
    .unwrap();
    let plan = RebalancePlan::from_parts(
        map_v2.clone(),
        vec![PartitionMove {
            virtual_partition: u16::try_from(vp_move).unwrap(),
            from_shard: 0,
            to_shard: 1,
        }],
    )
    .unwrap();
    let report = api_warm
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions {
                reclaim_source_keys: true,
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);
    assert_eq!(report.committed_record.shard_ids, v1.shard_ids);

    // Warm API instance must bypass obsolete v1 tree and return moved_key from shard 1.
    let warm_post = native_warm.query(&principal, query_req()).await.unwrap();
    assert_eq!(
        warm_post.hits.first().map(|h| h.key.as_str()),
        Some(moved_key.as_str()),
        "warm instance must bypass stale v1 global tree after same-shard-count rebalance"
    );

    // Cold API instance reading v2 catalog + v1 tree from storage must also bypass stale v1 tree.
    let (_api_cold, native_cold) = make_api("cold");
    let cold_post = native_cold.query(&principal, query_req()).await.unwrap();
    assert_eq!(
        cold_post.hits.first().map(|h| h.key.as_str()),
        Some(moved_key.as_str()),
        "cold instance must bypass stale v1 global tree after same-shard-count rebalance"
    );

    // Publishing a new global tree stamped for v2 restores matching tree metadata and hits.
    build_and_publish_global_read_tree_from_representatives_with_partition_map(
        blobs.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &report.committed_record.shard_ids,
        vec![
            vec![vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        ],
        vec!["00".repeat(32); 2],
        2,
        1,
        Some(&map_v2),
    )
    .await
    .unwrap();
    let loaded_v2 = load_global_read_tree(blobs.as_ref(), principal.tenant(), &v1.id.index)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(loaded_v2.manifest.partition_map_version, Some(2));
    assert_eq!(
        loaded_v2.manifest.partition_map_digest.as_deref(),
        Some(virtual_partition_map_digest(&map_v2).as_str())
    );
    let (_api_cold2, native_cold2) = make_api("cold2");
    let v2_routed = native_cold2.query(&principal, query_req()).await.unwrap();
    assert_eq!(
        v2_routed.hits.first().map(|h| h.key.as_str()),
        Some(moved_key.as_str())
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn c6_01_unscoped_lease_takeover_preserves_durable_rebalance_fence() {
    use s3search::{metadata::Metadata, object_runtime::WriterLeaseSupervisor};
    use s3v_commit::parse_rebalance_fence_epoch;

    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let tenant = "tenant-c6-01";
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), "c6-01", None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), "c6-01", None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let make_api = |tag: &str| {
        let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), "c6-01", None).unwrap());
        let eng = Arc::new(Engine::new(meta.clone(), blobs.clone()));
        let api = Arc::new(
            Api::new(
                eng.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: format!("c601_{tag}"),
                },
            )
            .unwrap(),
        );
        (meta, eng, api)
    };
    let (_meta_1, _eng_1, api_1) = make_api("client");
    let (_meta_2, eng_2, api_2) = make_api("exec");
    let (_meta_mig, _eng_mig, api_mig) = make_api("mig");
    let (_meta_reclaim, _eng_reclaim, api_reclaim) = make_api("reclaim");
    let native_1 = Arc::new(NativeApi::new(api_1));
    let native_2 = Arc::new(NativeApi::new(api_2.clone()));

    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, "bkt").await.unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = native_2
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            1,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan_1_to_2 = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(2)
        .unwrap();
    let v1_to_s1_key = (0..1000usize)
        .map(|i| format!("c601-reclaim-{i:04}"))
        .find(|k| plan_1_to_2.next_map().shard_for_key(k) == 1)
        .unwrap();
    native_2
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![test_doc(&v1_to_s1_key, 1, "reclaim-seed")],
                idempotency_key: Some("c601-seed-reclaim".into()),
            },
        )
        .await
        .unwrap();
    let v2_report = api_2
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan_1_to_2,
            RebalanceOptions {
                reclaim_source_keys: false,
                rebalance_id: Some("c601-v1-v2".into()),
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    let v2_map = v2_report
        .committed_record
        .virtual_partition_map
        .clone()
        .unwrap();
    assert!(v2_report.committed_record.write_fence_epoch >= 1);

    let s1_seed_key = (0..1000usize)
        .map(|i| format!("c601-s1-seed-{i:04}"))
        .find(|k| v2_map.shard_for_key(k) == 1)
        .unwrap();
    native_2
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![test_doc(&s1_seed_key, 2, "mig-seed")],
                idempotency_key: Some("c601-seed-mig".into()),
            },
        )
        .await
        .unwrap();

    let moved_key = (0..1000usize)
        .map(|i| format!("c601-moved-{i:04}"))
        .find(|k| v2_map.shard_for_key(k) == 0 && k != &v1_to_s1_key)
        .unwrap();
    let moved_vp = v2_map.virtual_partition_for_key(&moved_key);
    let mut owners_v3 = v2_map.owners().to_vec();
    owners_v3[moved_vp] = 1;
    let map_v3 = VirtualPartitionMap::from_parts(
        3,
        2,
        v2_map.pin_shard_count(),
        ShardRouting::KeyHash,
        owners_v3,
    )
    .unwrap();
    let plan_2_to_3 = RebalancePlan::from_parts(
        map_v3,
        vec![PartitionMove {
            virtual_partition: u16::try_from(moved_vp).unwrap(),
            from_shard: 0,
            to_shard: 1,
        }],
    )
    .unwrap();

    let s1_mig_vp = v2_map.virtual_partition_for_key(&s1_seed_key);
    let mut owners_mig = v2_map.owners().to_vec();
    owners_mig[s1_mig_vp] = 0;
    let map_mig = VirtualPartitionMap::from_parts(
        3,
        2,
        v2_map.pin_shard_count(),
        ShardRouting::KeyHash,
        owners_mig,
    )
    .unwrap();
    let plan_stale_mig = RebalancePlan::from_parts(
        map_mig,
        vec![PartitionMove {
            virtual_partition: u16::try_from(s1_mig_vp).unwrap(),
            from_shard: 1,
            to_shard: 0,
        }],
    )
    .unwrap();

    let s0_id = v1.id.index.clone();
    let control_suffix = format!("/slot-control/{s0_id}");
    let paused_doc = test_doc(&moved_key, 41, "c601-moved-doc");

    // 1. Pause V2 client at exact `/slot-control/{s0_id}` GET before claim.
    let sfx1 = control_suffix.clone();
    let (client_entered, client_release) =
        fault_store.arm_pause_get_predicate_once(move |loc| loc.ends_with(&sfx1));
    let paused_client_task = tokio::spawn({
        let native_1 = Arc::clone(&native_1);
        let principal = principal.clone();
        let ns = ns.clone();
        let doc = paused_doc.clone();
        async move {
            native_1
                .upsert(
                    &principal,
                    NativeUpsertRequest {
                        namespace: ns,
                        documents: vec![doc],
                        idempotency_key: Some("c601-client-write".into()),
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), client_entered)
        .await
        .expect("v2 client timed out before slot-control claim GET")
        .unwrap();

    // 2. Pause V2 reclamation at exact `/slot-control/{s0_id}` claim GET.
    let reclaim_ctrl_gets_before = fault_store.count_gets_ending_with(&control_suffix);
    let sfx2 = control_suffix.clone();
    let (reclaim_entered, reclaim_release) =
        fault_store.arm_pause_get_after_skips(1, move |loc| loc.ends_with(&sfx2));
    let paused_reclaim_task = tokio::spawn({
        let api_reclaim = Arc::clone(&api_reclaim);
        let principal = principal.clone();
        let ns = ns.clone();
        async move {
            api_reclaim
                .reclaim_moved_source_keys(
                    &principal,
                    &ns.namespace,
                    &ns.index,
                    &[0],
                    2,
                    "c601-paused-reclaim",
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), reclaim_entered)
        .await
        .expect("v2 reclaim timed out before slot-control claim GET")
        .unwrap();
    assert_eq!(
        fault_store.count_gets_ending_with(&control_suffix) - reclaim_ctrl_gets_before,
        2,
        "reclamation must finish snapshot read GET before pausing at claim GET"
    );

    // 3. Pause V2 migration targeting `s0` at exact `/slot-control/{s0_id}` claim GET.
    let mig_ctrl_gets_before = fault_store.count_gets_ending_with(&control_suffix);
    let sfx3 = control_suffix.clone();
    let (mig_entered, mig_release) =
        fault_store.arm_pause_get_after_skips(1, move |loc| loc.ends_with(&sfx3));
    let paused_mig_task = tokio::spawn({
        let api_mig = Arc::clone(&api_mig);
        let principal = principal.clone();
        let ns = ns.clone();
        async move {
            api_mig
                .execute_online_rebalance(
                    &principal,
                    &ns.namespace,
                    &ns.index,
                    &plan_stale_mig,
                    RebalanceOptions {
                        rebalance_id: Some("c601-stale-mig".into()),
                        ..RebalanceOptions::default()
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), mig_entered)
        .await
        .expect("v2 migration timed out before slot-control claim GET")
        .unwrap();
    assert_eq!(
        fault_store.count_gets_ending_with(&control_suffix) - mig_ctrl_gets_before,
        2,
        "migration must complete destination snapshot GET before pausing at claim GET"
    );

    // Abort stalled V2 migration and commit V3 moving `moved_key` from s0 -> s1.
    catalog
        .abort_index_rebalance(tenant, &ns.namespace, &ns.index, 2, "c601-stale-mig", None)
        .await
        .unwrap();
    let v3_report = api_2
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan_2_to_3,
            RebalanceOptions {
                rebalance_id: Some("c601-v2-v3".into()),
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    let rebal_v3 = v3_report.committed_record.write_fence_epoch;
    assert!(rebal_v3 > v2_report.committed_record.write_fence_epoch);

    // Acquire a real writer lease on `s0` WITHOUT cell placement (`cell_placement = None`).
    // Durable slot control must keep V3's rebalance generation instead of resetting it to 0.
    let meta_lease = Arc::new(ObjectMetadata::new(fault_store.clone(), "c6-01", None).unwrap());
    let supervisor = WriterLeaseSupervisor::new(
        meta_lease.clone(),
        "c601-lease-holder".into(),
        "http://127.0.0.1:19001".into(),
        Duration::from_secs(30),
        vec![v1.id.clone()],
    )
    .unwrap();
    let step_outcomes = supervisor.step().await;
    assert!(
        step_outcomes.get(&v1.id).is_some_and(Result::is_ok),
        "unplaced writer lease supervisor acquisition must succeed: {step_outcomes:?}"
    );
    let meta_verify = Arc::new(ObjectMetadata::new(fault_store.clone(), "c6-01", None).unwrap());
    let stale_v2_owner = s3v_commit::format_scoped_writer_owner(
        "c601-stale-probe",
        None,
        Some(v2_report.committed_record.write_fence_epoch),
    )
    .unwrap();
    let stale_v2_err = meta_verify
        .claim_writer_for_fence_epochs(
            &v1.id,
            &stale_v2_owner,
            s3v_commit::WriterFenceEpochs {
                cell: 0,
                rebalance: v2_report.committed_record.write_fence_epoch,
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(stale_v2_err, Error::Fenced),
        "unplaced lease takeover must preserve durable V3 rebalance epoch {rebal_v3}: {stale_v2_err:?}"
    );

    // Resume stale V2 migration, reclamation, and client callers immediately after unplaced lease takeover.
    let _ = mig_release.send(());
    let mig_err = paused_mig_task.await.unwrap().unwrap_err();
    assert!(
        matches!(mig_err, Error::Fenced),
        "paused V2 migration must stay fenced after unplaced lease takeover: {mig_err:?}"
    );

    let _ = reclaim_release.send(());
    let reclaim_err = paused_reclaim_task.await.unwrap().unwrap_err();
    assert!(
        matches!(reclaim_err, Error::Fenced),
        "paused V2 reclamation must stay fenced after unplaced lease takeover: {reclaim_err:?}"
    );

    let _ = client_release.send(());
    paused_client_task.await.unwrap().expect(
        "paused client write must fence old shard 0 and succeed on authoritative V3 shard 1",
    );

    // While the active lease holds durable `rebal_v3`, a non-lease caller at the same `rebal_v3`
    // must be fenced, while advancing to `rebal_v3 + 1` succeeds and preserves `cell: 0`.
    let competing_v3_owner =
        s3v_commit::format_scoped_writer_owner("c601-v3-probe", None, Some(rebal_v3)).unwrap();
    let competing_v3_err = meta_verify
        .claim_writer_for_fence_epochs(
            &v1.id,
            &competing_v3_owner,
            s3v_commit::WriterFenceEpochs {
                cell: 0,
                rebalance: rebal_v3,
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(competing_v3_err, Error::Fenced),
        "non-lease claim at same rebal_v3 must not preempt active lease holder: {competing_v3_err:?}"
    );

    let rebal_v4 = rebal_v3 + 1;
    let fresh_v4_owner =
        s3v_commit::format_scoped_writer_owner("c601-v4-probe", None, Some(rebal_v4)).unwrap();
    let v4_tok = meta_verify
        .claim_writer_for_fence_epochs(
            &v1.id,
            &fresh_v4_owner,
            s3v_commit::WriterFenceEpochs {
                cell: 0,
                rebalance: rebal_v4,
            },
        )
        .await
        .unwrap();
    assert_eq!(parse_rebalance_fence_epoch(&v4_tok.owner), Some(rebal_v4));

    let s0_final = eng_2.read(&principal, &v1.id).await.unwrap();
    assert!(
        !s0_final.records.contains_key(&moved_key),
        "fenced V2 write must NOT land on former donor shard 0 after unscoped lease takeover"
    );
    assert!(
        !s0_final.records.contains_key(&s1_seed_key),
        "fenced V2 migration must NOT write s1_seed_key onto shard 0 after unscoped lease takeover"
    );
    let s1_final = eng_2
        .read(&principal, &v3_report.committed_record.shard_ids[1])
        .await
        .unwrap();
    assert_eq!(
        s1_final.records.get(&moved_key).map(|v| &v.document),
        Some(&paused_doc)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m6_01_post_rebalance_tree_rebuild_before_checkpoint_advancement_reflects_wal_and_ownership()
 {
    use s3search::checkpoint::{
        build_and_publish_global_read_tree_with_partition_map, load_global_read_tree,
    };
    use s3search::metadata::Metadata;

    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let ns_name = "m6-01";
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let make_api = |tag: &str| {
        let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
        let eng = Arc::new(Engine::new(meta.clone(), blobs.clone()));
        let api = Arc::new(
            Api::new(
                eng.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: format!("m601_{tag}"),
                },
            )
            .unwrap()
            .with_global_tree_shard_probes(1),
        );
        let native = Arc::new(NativeApi::new(api.clone()));
        (meta, eng, api, native)
    };
    let (meta_warm, eng_warm, api_warm, native_warm) = make_api("warm");
    let principal = Principal::local("tenant-m6-01".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = native_warm
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            2,
            16,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let v1_map = v1.virtual_partition_map.clone().unwrap();

    // Seed `moved_key` ([1,0,..]) on shard 0 alongside a non-moved decoy on shard 0, plus a decoy on shard 1.
    let moved_key = (0..1000usize)
        .map(|i| format!("m601-move-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0)
        .unwrap();
    let vp_move = v1_map.virtual_partition_for_key(&moved_key);
    let keep_s0_key = (0..1000usize)
        .map(|i| format!("m601-keep0-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 0 && v1_map.virtual_partition_for_key(k) != vp_move)
        .unwrap();
    let decoy_s1_key = (0..1000usize)
        .map(|i| format!("m601-decoy1-{i:04}"))
        .find(|k| v1.shard_for_key(k) == 1)
        .unwrap();

    native_warm
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    Document {
                        key: moved_key.clone(),
                        vector: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                    Document {
                        key: keep_s0_key,
                        vector: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                    Document {
                        key: decoy_s1_key,
                        vector: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                ],
                idempotency_key: Some("m601-seed".into()),
            },
        )
        .await
        .unwrap();

    // Populate checkpoints on BOTH physical shards before rebalance using the active writer owner.
    let ckpt_owner = if v1.write_fence_epoch > 0 {
        s3v_commit::format_scoped_writer_owner("m601_warm", None, Some(v1.write_fence_epoch))
            .unwrap()
    } else {
        "m601_warm".to_string()
    };
    for shard_id in &v1.shard_ids {
        let writer = meta_warm
            .claim_writer_for_fence_epochs(
                shard_id,
                &ckpt_owner,
                s3v_commit::WriterFenceEpochs {
                    cell: 0,
                    rebalance: v1.write_fence_epoch,
                },
            )
            .await
            .unwrap();
        eng_warm
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
        let snap = meta_warm.snapshot(shard_id).await.unwrap();
        assert!(
            snap.manifest.is_some(),
            "expected checkpoint manifest on {}",
            shard_id.index
        );
    }

    // Publish V1 global tree from populated checkpoints: query [1,0,..] routes to shard 0.
    build_and_publish_global_read_tree_with_partition_map(
        blobs.as_ref(),
        meta_warm.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        2,
        1,
        Some(&v1_map),
    )
    .await
    .unwrap();

    let query_req = || NativeQueryRequest {
        namespace: ns.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 1,
        filter: None,
        fusion: FusionStrategy::Rrf { k: 60 },
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };
    let pre = native_warm.query(&principal, query_req()).await.unwrap();
    assert_eq!(
        pre.hits.first().map(|h| h.key.as_str()),
        Some(moved_key.as_str())
    );

    // Same-count redistribution moving `vp_move` from shard 0 -> shard 1 + donor reclamation,
    // WITHOUT advancing checkpoints on either shard.
    let mut owners_v2 = v1_map.owners().to_vec();
    owners_v2[vp_move] = 1;
    let map_v2 = VirtualPartitionMap::from_parts(
        2,
        2,
        v1_map.pin_shard_count(),
        ShardRouting::KeyHash,
        owners_v2,
    )
    .unwrap();
    let plan = RebalancePlan::from_parts(
        map_v2.clone(),
        vec![PartitionMove {
            virtual_partition: u16::try_from(vp_move).unwrap(),
            from_shard: 0,
            to_shard: 1,
        }],
    )
    .unwrap();
    let report = api_warm
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions {
                reclaim_source_keys: true,
                ..RebalanceOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(report.committed_record.shard_ids, v1.shard_ids);

    // Rebuild the global tree immediately BEFORE checkpoint advancement.
    build_and_publish_global_read_tree_with_partition_map(
        blobs.as_ref(),
        meta_warm.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &report.committed_record.shard_ids,
        2,
        1,
        Some(&map_v2),
    )
    .await
    .unwrap();

    let rebuilt = load_global_read_tree(blobs.as_ref(), principal.tenant(), &v1.id.index)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(rebuilt.manifest.partition_map_version, Some(2));
    assert_eq!(
        rebuilt.route_shards(Metric::Cosine, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1),
        vec![1],
        "rebuilt V2 global tree must incorporate migration WAL + V2 ownership before checkpoint advancement"
    );

    let warm_post = native_warm.query(&principal, query_req()).await.unwrap();
    assert_eq!(
        warm_post.hits.first().map(|h| h.key.as_str()),
        Some(moved_key.as_str()),
        "warm 1-probe query against rebuilt V2 tree must find moved_key on shard 1"
    );

    let (_meta_cold, _eng_cold, _api_cold, native_cold) = make_api("cold");
    let cold_post = native_cold.query(&principal, query_req()).await.unwrap();
    assert_eq!(
        cold_post.hits.first().map(|h| h.key.as_str()),
        Some(moved_key.as_str()),
        "cold 1-probe query against rebuilt V2 tree must find moved_key on shard 1"
    );
}

struct PeakWalBudgetObserver {
    budget: std::sync::OnceLock<s3search::query::snapshot::SharedWalBatchBudget>,
    peak_bytes: std::sync::atomic::AtomicUsize,
    admitted: std::sync::atomic::AtomicU64,
    rejected: std::sync::atomic::AtomicU64,
}

impl PeakWalBudgetObserver {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            budget: std::sync::OnceLock::new(),
            peak_bytes: std::sync::atomic::AtomicUsize::new(0),
            admitted: std::sync::atomic::AtomicU64::new(0),
            rejected: std::sync::atomic::AtomicU64::new(0),
        })
    }

    fn set_budget(&self, budget: s3search::query::snapshot::SharedWalBatchBudget) {
        let _ = self.budget.set(budget);
    }

    fn peak_bytes(&self) -> usize {
        self.peak_bytes.load(Ordering::SeqCst)
    }

    fn rejected(&self) -> u64 {
        self.rejected.load(Ordering::SeqCst)
    }

    fn reset_peak(&self) {
        self.peak_bytes.store(0, Ordering::SeqCst);
        self.admitted.store(0, Ordering::SeqCst);
        self.rejected.store(0, Ordering::SeqCst);
    }
}

impl s3v_query::snapshot::SnapshotObserver for PeakWalBudgetObserver {
    fn observe_checkpoint_load(&self, _: &'static str) {}
    fn observe_centroid_page_lookup(&self, _: bool) {}
    fn observe_centroid_page_read(&self, _: usize) {}
    fn observe_compact_page_read(&self, _: &'static str) {}
    fn observe_filtered_page_lookup(&self, _: bool) {}
    fn observe_centroid_query_route(&self, _: &'static str) {}

    fn adjust_decoded_wal_batch_reserved(&self, _delta: i64) {
        if let Some(budget) = self.budget.get() {
            self.peak_bytes
                .fetch_max(budget.reserved_bytes(), Ordering::SeqCst);
        }
    }

    fn observe_decoded_wal_batch(&self, outcome: &'static str) {
        match outcome {
            "admitted" => {
                self.admitted.fetch_add(1, Ordering::SeqCst);
            }
            "rejected" => {
                self.rejected.fetch_add(1, Ordering::SeqCst);
            }
            _ => {}
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m7_01_global_tree_rebuild_enforces_wal_memory_budget_and_recovers() {
    use s3search::checkpoint::{
        build_and_publish_global_read_tree_with_partition_map_and_budget, load_global_read_tree,
    };
    use s3search::metadata::Metadata;
    use s3search::query::snapshot::SharedWalBatchBudget;

    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let ns_name = "m7-01";
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng = Arc::new(Engine::new(meta.clone(), blobs.clone()));
    let api = Arc::new(
        Api::new(
            eng.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "m701_writer".into(),
            },
        )
        .unwrap(),
    );
    let native = Arc::new(NativeApi::new(api.clone()));

    let principal = Principal::local("tenant-m7-01".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let dim = 64;
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: dim,
        metric: Metric::Cosine,
    };
    let v1 = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let v1_map = v1.virtual_partition_map.clone().unwrap();

    let mut seed_keys = Vec::new();
    for s in 0..4usize {
        let key = (0..2000usize)
            .map(|i| format!("m701-seed-{s}-{i:04}"))
            .find(|k| v1.shard_for_key(k) == s)
            .unwrap();
        seed_keys.push(key);
    }
    let moved_key = seed_keys[0].clone();
    let moved_vp = v1_map.virtual_partition_for_key(&moved_key);
    let mut moved_vec = vec![0.0_f32; dim];
    moved_vec[0] = 1.0;

    let seed_docs: Vec<Document> = seed_keys
        .iter()
        .enumerate()
        .map(|(s, key)| {
            let mut vec = vec![0.0_f32; dim];
            if s == 0 {
                vec[0] = 1.0;
            } else {
                vec[s.min(dim - 1)] = 1.0;
            }
            Document {
                key: key.clone(),
                vector: vec,
                metadata: Default::default(),
                text: None,
            }
        })
        .collect();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: seed_docs,
                idempotency_key: Some("m701-seed".into()),
            },
        )
        .await
        .unwrap();

    let ckpt_owner = if v1.write_fence_epoch > 0 {
        s3v_commit::format_scoped_writer_owner("m701_writer", None, Some(v1.write_fence_epoch))
            .unwrap()
    } else {
        "m701_writer".to_string()
    };
    for shard_id in &v1.shard_ids {
        let writer = meta
            .claim_writer_for_fence_epochs(
                shard_id,
                &ckpt_owner,
                s3v_commit::WriterFenceEpochs {
                    cell: 0,
                    rebalance: v1.write_fence_epoch,
                },
            )
            .await
            .unwrap();
        eng.checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }

    // Rebalance `moved_vp` from shard 0 -> shard 2 without advancing checkpoints.
    let mut owners_v2 = v1_map.owners().to_vec();
    owners_v2[moved_vp] = 2;
    let map_v2 = VirtualPartitionMap::from_parts(
        2,
        4,
        v1_map.pin_shard_count(),
        ShardRouting::KeyHash,
        owners_v2,
    )
    .unwrap();
    let plan = RebalancePlan::from_parts(
        map_v2.clone(),
        vec![PartitionMove {
            virtual_partition: u16::try_from(moved_vp).unwrap(),
            from_shard: 0,
            to_shard: 2,
        }],
    )
    .unwrap();
    api.execute_online_rebalance(
        &principal,
        &ns.namespace,
        &ns.index,
        &plan,
        RebalanceOptions {
            reclaim_source_keys: true,
            ..RebalanceOptions::default()
        },
    )
    .await
    .unwrap();

    // Append many post-checkpoint WAL batches overwriting a bounded set of shard-local keys
    // so aggregate raw WAL bytes exceed the constrained tree-rebuild budget.
    let mut decoy_keys: Vec<Vec<String>> = vec![Vec::new(); 4];
    for (s, shard_keys) in decoy_keys.iter_mut().enumerate() {
        for j in 0..10usize {
            let k = (0..10_000usize)
                .map(|i| format!("m701-wal-{s}-{j}-{i:04}"))
                .find(|k| map_v2.shard_for_key(k) == s && *k != moved_key)
                .unwrap();
            shard_keys.push(k);
        }
    }
    for round in 0..18usize {
        let mut docs = Vec::new();
        for (s, shard_keys) in decoy_keys.iter().enumerate() {
            for k in shard_keys {
                let mut vec = vec![0.0_f32; dim];
                vec[(s + 1).min(dim - 1)] = 1.0;
                vec[(round + 8) % dim] = 0.05;
                docs.push(Document {
                    key: k.clone(),
                    vector: vec,
                    metadata: Default::default(),
                    text: None,
                });
            }
        }
        native
            .upsert(
                &principal,
                NativeUpsertRequest {
                    namespace: ns.clone(),
                    documents: docs,
                    idempotency_key: Some(format!("m701-wal-round-{round}")),
                },
            )
            .await
            .unwrap();
    }

    let mut total_raw_wal_bytes = 0_u64;
    for shard_id in &v1.shard_ids {
        let snap = meta.snapshot(shard_id).await.unwrap();
        let indexed_through = snap.manifest.as_ref().map_or(0, |m| m.indexed_through);
        total_raw_wal_bytes += snap
            .wal
            .iter()
            .filter(|w| w.token.last_sequence > indexed_through)
            .map(|w| w.object.bytes)
            .sum::<u64>();
    }
    assert!(
        total_raw_wal_bytes > 160 * 1024,
        "expected >160 KiB raw migration+tail WAL across 4 shards, got {total_raw_wal_bytes}"
    );

    // 1. Tight budget deterministically rejects with Error::Capacity and leaks zero reservations.
    let tiny_obs = PeakWalBudgetObserver::new();
    let tiny_budget = SharedWalBatchBudget::with_capacity(2048, tiny_obs.clone()).unwrap();
    tiny_obs.set_budget(tiny_budget.clone());
    let tiny_err = build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs.as_ref(),
        meta.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        4,
        1,
        Some(&map_v2),
        Some(&tiny_budget),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(tiny_err, Error::Capacity(_)),
        "expected Error::Capacity under 2 KiB WAL budget, got {tiny_err:?}"
    );
    assert!(tiny_obs.rejected() >= 1);
    assert_eq!(tiny_budget.reserved_bytes(), 0);
    assert!(tiny_obs.peak_bytes() <= tiny_budget.capacity_bytes());

    // 2. Shared budget smaller than aggregate raw WAL rejects when contended and recovers cleanly.
    let budget_bytes = ((total_raw_wal_bytes as usize) * 3 / 4).max(112 * 1024);
    assert!(
        (budget_bytes as u64) < total_raw_wal_bytes,
        "recovery budget ({budget_bytes}) must be strictly smaller than total raw WAL ({total_raw_wal_bytes})"
    );
    let obs = PeakWalBudgetObserver::new();
    let recovery_budget = SharedWalBatchBudget::with_capacity(budget_bytes, obs.clone()).unwrap();
    obs.set_budget(recovery_budget.clone());

    let held = recovery_budget
        .try_reserve_bytes((budget_bytes - 512) as u64)
        .unwrap();
    let contended_err = build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs.as_ref(),
        meta.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        4,
        1,
        Some(&map_v2),
        Some(&recovery_budget),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(contended_err, Error::Capacity(_)),
        "expected Error::Capacity under contended WAL budget, got {contended_err:?}"
    );
    assert_eq!(recovery_budget.reserved_bytes(), held.bytes() as usize);

    // 3. Release contention -> rebuild succeeds within budget and routes moved_key to V2 shard 2.
    drop(held);
    assert_eq!(recovery_budget.reserved_bytes(), 0);
    obs.reset_peak();
    build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs.as_ref(),
        meta.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        4,
        1,
        Some(&map_v2),
        Some(&recovery_budget),
    )
    .await
    .expect("windowed rebuild must succeed cleanly once WAL memory headroom returns");
    assert!(obs.peak_bytes() > 0);
    assert!(obs.peak_bytes() <= recovery_budget.capacity_bytes());
    assert_eq!(recovery_budget.reserved_bytes(), 0);

    let rebuilt = load_global_read_tree(blobs.as_ref(), principal.tenant(), &v1.id.index)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(rebuilt.manifest.partition_map_version, Some(2));
    assert_eq!(
        rebuilt.route_shards(Metric::Cosine, &moved_vec, 1),
        vec![2],
        "budgeted V2 global tree rebuild must route moved_key to destination shard 2"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m8_01_aggregate_retained_representatives_enforce_budget_and_recover() {
    use s3search::checkpoint::{
        build_and_publish_global_read_tree_with_partition_map_and_budget, load_global_read_tree,
    };
    use s3search::metadata::Metadata;
    use s3search::query::snapshot::SharedWalBatchBudget;

    let backing = Arc::new(InMemory::new());
    let fault_store = FaultingObjectStore::new(backing);
    let ns_name = "m8-01";
    let pool: Vec<String> = (0..8).map(|i| format!("rebal-pool-{i}")).collect();
    let meta_cat = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(fault_store.clone(), ns_name, None, meta_cat)
            .unwrap()
            .with_bucket_pool(pool),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fault_store.clone()).with_conditional_blobs());
    let meta = Arc::new(ObjectMetadata::new(fault_store.clone(), ns_name, None).unwrap());
    let eng = Arc::new(Engine::new(meta.clone(), blobs.clone()));
    let api = Arc::new(
        Api::new(
            eng.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "m801_writer".into(),
            },
        )
        .unwrap(),
    );
    let native = Arc::new(NativeApi::new(api.clone()));

    let principal = Principal::local("tenant-m8-01".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let dim = 256;
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: dim,
        metric: Metric::Cosine,
    };
    let v1 = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            8,
            64,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let v1_map = v1.virtual_partition_map.clone().unwrap();

    // Seed 16 distinct vectors on each of the 8 shards (128 total; ~16.8 KiB/shard, ~131 KiB total).
    let mut docs = Vec::with_capacity(8 * 16);
    for s in 0..8usize {
        let mut found = 0usize;
        for i in 0..50_000usize {
            let k = format!("m801-s{s}-{i:05}");
            if v1.shard_for_key(&k) == s {
                let mut vec = vec![0.0_f32; dim];
                vec[(s * 16 + found) % dim] = 1.0;
                docs.push(Document {
                    key: k,
                    vector: vec,
                    metadata: Default::default(),
                    text: None,
                });
                found += 1;
                if found == 16 {
                    break;
                }
            }
        }
        assert_eq!(found, 16);
    }
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: docs,
                idempotency_key: Some("m801-seed".into()),
            },
        )
        .await
        .unwrap();

    let ckpt_owner = if v1.write_fence_epoch > 0 {
        s3v_commit::format_scoped_writer_owner("m801_writer", None, Some(v1.write_fence_epoch))
            .unwrap()
    } else {
        "m801_writer".to_string()
    };
    for shard_id in &v1.shard_ids {
        let writer = meta
            .claim_writer_for_fence_epochs(
                shard_id,
                &ckpt_owner,
                s3v_commit::WriterFenceEpochs {
                    cell: 0,
                    rebalance: v1.write_fence_epoch,
                },
            )
            .await
            .unwrap();
        eng.checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }

    // 1. An individual shard fits comfortably within a 120 KiB budget.
    let single_obs = PeakWalBudgetObserver::new();
    let single_budget =
        SharedWalBatchBudget::with_capacity(120 * 1024, single_obs.clone()).unwrap();
    single_obs.set_budget(single_budget.clone());
    build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs.as_ref(),
        meta.as_ref(),
        principal.tenant(),
        &format!("{}-single", v1.id.index),
        &v1.schema,
        &v1.shard_ids[..1],
        4,
        1,
        None,
        Some(&single_budget),
    )
    .await
    .expect("single shard sampling must fit comfortably under 120 KiB budget");
    assert_eq!(single_budget.reserved_bytes(), 0);
    assert!(single_obs.peak_bytes() > 16 * 1024);
    assert!(single_obs.peak_bytes() <= single_budget.capacity_bytes());

    // 2. Combining all 8 shards under that same 120 KiB budget fails with Error::Capacity because
    //    retained representatives (~131 KiB aggregate) exceed the budget even though each shard fits.
    let agg_obs = PeakWalBudgetObserver::new();
    let agg_budget = SharedWalBatchBudget::with_capacity(120 * 1024, agg_obs.clone()).unwrap();
    agg_obs.set_budget(agg_budget.clone());
    let agg_err = build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs.as_ref(),
        meta.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        8,
        1,
        Some(&v1_map),
        Some(&agg_budget),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(agg_err, Error::Capacity(_)),
        "expected Error::Capacity when aggregate representatives exceed 120 KiB, got {agg_err:?}"
    );
    assert!(agg_obs.rejected() >= 1);
    assert_eq!(agg_budget.reserved_bytes(), 0);
    assert!(agg_obs.peak_bytes() <= agg_budget.capacity_bytes());

    // 3. With sufficient capacity (1 MiB), full 8-shard build succeeds and tracks live aggregate retention.
    let ok_obs = PeakWalBudgetObserver::new();
    let ok_budget = SharedWalBatchBudget::with_capacity(1024 * 1024, ok_obs.clone()).unwrap();
    ok_obs.set_budget(ok_budget.clone());
    build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs.as_ref(),
        meta.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        8,
        1,
        Some(&v1_map),
        Some(&ok_budget),
    )
    .await
    .expect("1 MiB budget must admit full 8-shard tree build");
    let min_expected_live = 128 * (dim * std::mem::size_of::<f32>() + 24);
    assert!(
        ok_obs.peak_bytes() >= min_expected_live,
        "expected peak reservation >= {min_expected_live} bytes for 128 retained reps, got {}",
        ok_obs.peak_bytes()
    );
    assert!(ok_obs.peak_bytes() <= ok_budget.capacity_bytes());
    assert_eq!(ok_budget.reserved_bytes(), 0);

    // 4. Incremental rebuild (7 cached shards + 1 mutated shard) still accounts for cached reps.
    let s0_new_key = (0..50_000usize)
        .map(|i| format!("m801-s0-wal-{i:05}"))
        .find(|k| v1.shard_for_key(k) == 0)
        .unwrap();
    let mut wal_vec = vec![0.0_f32; dim];
    wal_vec[dim - 1] = 1.0;
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![Document {
                    key: s0_new_key,
                    vector: wal_vec,
                    metadata: Default::default(),
                    text: None,
                }],
                idempotency_key: Some("m801-s0-delta".into()),
            },
        )
        .await
        .unwrap();

    agg_obs.reset_peak();
    let delta_err = build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs.as_ref(),
        meta.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        8,
        1,
        Some(&v1_map),
        Some(&agg_budget),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(delta_err, Error::Capacity(_)),
        "expected Error::Capacity when cached + delta reps exceed 80 KiB, got {delta_err:?}"
    );
    assert_eq!(agg_budget.reserved_bytes(), 0);

    ok_obs.reset_peak();
    build_and_publish_global_read_tree_with_partition_map_and_budget(
        blobs.as_ref(),
        meta.as_ref(),
        principal.tenant(),
        &v1.id.index,
        &v1.schema,
        &v1.shard_ids,
        8,
        1,
        Some(&v1_map),
        Some(&ok_budget),
    )
    .await
    .expect("incremental rebuild must succeed under 512 KiB budget");
    assert_eq!(ok_budget.reserved_bytes(), 0);
    assert!(
        load_global_read_tree(blobs.as_ref(), principal.tenant(), &v1.id.index)
            .await
            .unwrap()
            .is_some()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m12_03_rebalance_retry_after_abort_does_not_deduplicate_repair_write() {
    let backing = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(backing.clone(), "rebal-m1203", None).unwrap());
    let pool: Vec<String> = (0..4).map(|i| format!("m1203-pool-{i}")).collect();
    let inner_catalog = Arc::new(
        ObjectCatalog::new(backing.clone(), "rebal-m1203", None, metadata.clone())
            .unwrap()
            .with_bucket_pool(pool),
    );
    let gated_catalog = UnknownCommitCatalog::new(inner_catalog, false);
    let blobs = Arc::new(ObjectStoreBlob::new(backing).with_conditional_blobs());
    let engine =
        Arc::new(Engine::new(metadata.clone(), blobs).with_checkpoint_cache(4 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            engine.clone(),
            gated_catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "m1203_writer".into(),
            },
        )
        .unwrap(),
    );
    let native = Arc::new(NativeApi::new(api.clone()));
    let principal = Principal::local("tenant-m12-03".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    gated_catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let v1 = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            8,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let v1_map = v1.virtual_partition_map.clone().unwrap();

    // Find a key on shard 0 and move its partition onto existing shard 1.
    let key = (0..10_000usize)
        .map(|i| format!("m1203-key-{i:04}"))
        .find(|k| v1_map.shard_for_key(k) == 0)
        .unwrap();
    let moved_partition = v1_map.virtual_partition_for_key(&key);
    let mut next_owners = v1_map.owners().to_vec();
    next_owners[moved_partition] = 1;
    let v2_map = s3v_format::VirtualPartitionMap::from_parts(
        2,
        4,
        v1_map.pin_shard_count(),
        v1_map.routing(),
        next_owners,
    )
    .unwrap();
    let plan = s3v_format::RebalancePlan::from_parts(
        v2_map,
        vec![s3v_format::PartitionMove {
            virtual_partition: moved_partition as u16,
            from_shard: 0,
            to_shard: 1,
        }],
    )
    .unwrap();

    let mut val_a = test_doc(&key, 101, "val-A");
    val_a.vector = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut val_b = test_doc(&key, 202, "val-B");
    val_b.vector = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut val_c = test_doc(&key, 303, "val-C");
    val_c.vector = vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // 1. Seed source key with B.
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![val_b.clone()],
                idempotency_key: Some("seed-b".into()),
            },
        )
        .await
        .unwrap();

    // 2. Attempt 1 with token "R" and 0 catchup rounds: init copies B, cutover gate mutates source
    //    to A, final writes A to shard 1 under executor_epoch=1, then BeforeCatalogCommit aborts.
    let (entered1_rx, release1_tx) = gated_catalog.arm_cutover_gate();
    let attempt1_opts = RebalanceOptions {
        max_catchup_rounds: 0,
        rebalance_id: Some("R".into()),
        ..RebalanceOptions::default()
    };
    let engine_ref = engine.clone();
    let metadata_ref = metadata.clone();
    let principal_ref = principal.clone();
    let src_shard = v1.shard_ids[0].clone();
    let val_a_1 = val_a.clone();
    let (res1, _) = tokio::join!(
        api.execute_online_rebalance_with_fault(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            attempt1_opts,
            Some(RebalanceFaultPoint::BeforeCatalogCommit),
        ),
        async move {
            use s3search::metadata::Metadata as _;
            entered1_rx.await.unwrap();
            let owner = if v1.write_fence_epoch > 0 {
                s3v_commit::format_scoped_writer_owner(
                    "m1203_writer",
                    None,
                    Some(v1.write_fence_epoch),
                )
                .unwrap()
            } else {
                "m1203_writer".to_string()
            };
            let writer = metadata_ref
                .claim_writer_for_fence_epochs(
                    &src_shard,
                    &owner,
                    s3v_commit::WriterFenceEpochs {
                        cell: 0,
                        rebalance: v1.write_fence_epoch,
                    },
                )
                .await
                .unwrap();
            engine_ref
                .apply(
                    &principal_ref,
                    &src_shard,
                    &writer,
                    "direct-a-1",
                    vec![s3search::model::Mutation::Upsert { document: val_a_1 }],
                )
                .await
                .unwrap();
            let _ = release1_tx.send(());
        }
    );
    assert!(matches!(res1.unwrap_err(), Error::Dependency(_)));

    // 3. Between attempts, update source key to C and retry with the same rebalance_id "R".
    let after_abort = gated_catalog
        .get_index(principal.tenant(), &ns.namespace, &ns.index)
        .await
        .unwrap();
    assert_eq!(
        after_abort
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .map_version(),
        1
    );
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![val_c.clone()],
                idempotency_key: Some("update-c".into()),
            },
        )
        .await
        .unwrap();

    // 4. Attempt 2: init writes C onto shard 1, cutover gate restores source to A, final must
    //    overwrite C -> A rather than deduplicating against attempt 1's finalized write ID of A.
    let (entered2_rx, release2_tx) = gated_catalog.arm_cutover_gate();
    let attempt2_opts = RebalanceOptions {
        max_catchup_rounds: 0,
        rebalance_id: Some("R".into()),
        ..RebalanceOptions::default()
    };
    let engine_ref2 = engine.clone();
    let metadata_ref2 = metadata.clone();
    let principal_ref2 = principal.clone();
    let src_shard2 = v1.shard_ids[0].clone();
    let val_a_2 = val_a.clone();
    let fence_epoch_2 = after_abort.write_fence_epoch;
    let (res2, _) = tokio::join!(
        api.execute_online_rebalance(&principal, &ns.namespace, &ns.index, &plan, attempt2_opts,),
        async move {
            use s3search::metadata::Metadata as _;
            entered2_rx.await.unwrap();
            let owner = if fence_epoch_2 > 0 {
                s3v_commit::format_scoped_writer_owner("m1203_writer", None, Some(fence_epoch_2))
                    .unwrap()
            } else {
                "m1203_writer".to_string()
            };
            let writer = metadata_ref2
                .claim_writer_for_fence_epochs(
                    &src_shard2,
                    &owner,
                    s3v_commit::WriterFenceEpochs {
                        cell: 0,
                        rebalance: fence_epoch_2,
                    },
                )
                .await
                .unwrap();
            engine_ref2
                .apply(
                    &principal_ref2,
                    &src_shard2,
                    &writer,
                    "direct-a-2",
                    vec![s3search::model::Mutation::Upsert { document: val_a_2 }],
                )
                .await
                .unwrap();
            let _ = release2_tx.send(());
        }
    );
    let report2 =
        res2.expect("retry after aborted attempt must repair C -> A without Error::Corrupt");
    assert_eq!(report2.to_version, 2);
    assert_eq!(report2.committed_record.shard_for_key(&key), 1);

    // Verify committed read (routed to shard 1 under v2) reflects A.
    let fetched = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec![key.clone()],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(fetched, vec![val_a]);
}

#[tokio::test]
async fn online_rebalance_transitions_freshness_head_without_manual_republish() {
    use s3search::checkpoint::snapshot_freshness::{
        FreshnessBinding, load_freshness_bitmap, load_freshness_head,
        reset_freshness_authority_for_new_incarnation,
    };

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(store.clone(), "h3-rebal", None).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
    let catalog =
        Arc::new(ObjectCatalog::new(store.clone(), "h3-rebal", None, metadata.clone()).unwrap());
    let engine = Arc::new(Engine::new(metadata, blobs.clone()));
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "123456789012".into(),
                writer_owner: "h3_rebal_writer".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(true),
    );
    let native = Arc::new(NativeApi::new(api.clone()));
    let principal = Principal::local("tenant-h3-rebal".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let ns = NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let v1 = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            4,
            32,
            ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    test_doc("h3-seed-1", 1, "seed1"),
                    test_doc("h3-seed-2", 2, "seed2"),
                ],
                idempotency_key: Some("h3-seed".into()),
            },
        )
        .await
        .unwrap();
    let pub1 = native
        .publish_freshness_authority(&principal, &ns)
        .await
        .unwrap();
    assert_eq!(pub1.shard_count, 4);

    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_hot_shard_split(0, 5)
        .unwrap();
    let report = api
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(report.to_version, 2);

    let v2 = &report.committed_record;
    let (head_after, _) = load_freshness_head(blobs.as_ref(), &v2.id.tenant, &v2.id.index)
        .await
        .unwrap()
        .expect("freshness head persists across rebalance");
    assert_eq!(head_after.binding.shard_count, 5);
    assert_eq!(head_after.binding.partition_map_version, Some(2));
    let bitmap_after = load_freshness_bitmap(
        blobs.as_ref(),
        &head_after.binding,
        head_after.epoch,
        &head_after.bitmap_ref,
    )
    .await
    .unwrap();
    assert_eq!(bitmap_after.active_writer_mask().count_ones(), 5);

    // Immediate normal write without manual republish succeeds.
    let doc_post = test_doc("h3-post-cutover", 3, "post");
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc_post.clone()],
                idempotency_key: Some("h3-post".into()),
            },
        )
        .await
        .unwrap();

    // Simulate interrupted transition: head stuck at v1 binding while catalog is at v2.
    let (cur_head, cur_etag) = load_freshness_head(blobs.as_ref(), &v2.id.tenant, &v2.id.index)
        .await
        .unwrap()
        .unwrap();
    let v1_binding = FreshnessBinding::from_partition_map(
        &v1.id.tenant,
        &v1.id.index,
        v1.virtual_partition_map.as_ref().unwrap(),
    );
    let inc = format!("{}:{}", v2.id.index, v2.created_at_ms);
    reset_freshness_authority_for_new_incarnation(
        blobs.as_ref(),
        cur_head.epoch,
        cur_etag.as_deref().unwrap(),
        &v1_binding,
        &inc,
        2_000,
    )
    .await
    .unwrap();

    // Next normal write recovers automatically via last_committed_rebalance receipt.
    let doc_recov = test_doc("h3-recovered", 4, "recov");
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc_recov.clone()],
                idempotency_key: Some("h3-recov".into()),
            },
        )
        .await
        .unwrap();
    let (recovered_head, _) = load_freshness_head(blobs.as_ref(), &v2.id.tenant, &v2.id.index)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(recovered_head.binding.shard_count, 5);
    assert_eq!(recovered_head.binding.partition_map_version, Some(2));

    // Advance v2 -> v3, then simulate TWO missed transitions (head stuck at v1 while catalog is v3).
    let plan_v3 = v2
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_hot_shard_split(1, 6)
        .unwrap();
    let report_v3 = api
        .execute_online_rebalance(
            &principal,
            &ns.namespace,
            &ns.index,
            &plan_v3,
            RebalanceOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(report_v3.to_version, 3);
    let v3 = &report_v3.committed_record;
    let (cur_head_v3, cur_etag_v3) =
        load_freshness_head(blobs.as_ref(), &v3.id.tenant, &v3.id.index)
            .await
            .unwrap()
            .unwrap();
    let inc_v3 = format!("{}:{}", v3.id.index, v3.created_at_ms);
    reset_freshness_authority_for_new_incarnation(
        blobs.as_ref(),
        cur_head_v3.epoch,
        cur_etag_v3.as_deref().unwrap(),
        &v1_binding,
        &inc_v3,
        3_000,
    )
    .await
    .unwrap();
    let doc_multi = test_doc("h3-multi-missed", 5, "multi");
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![doc_multi.clone()],
                idempotency_key: Some("h3-multi".into()),
            },
        )
        .await
        .unwrap();
    let (recovered_v3, _) = load_freshness_head(blobs.as_ref(), &v3.id.tenant, &v3.id.index)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(recovered_v3.binding.shard_count, 6);
    assert_eq!(recovered_v3.binding.partition_map_version, Some(3));

    let fetched = native
        .get(
            &principal,
            NativeGetRequest {
                namespace: ns,
                keys: vec![
                    "h3-post-cutover".into(),
                    "h3-recovered".into(),
                    "h3-multi-missed".into(),
                ],
                include_vector: true,
                include_metadata: true,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(fetched, vec![doc_post, doc_recov, doc_multi]);
}
