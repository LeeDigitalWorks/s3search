use super::*;
use crate::{
    api::{
        ApiConfig,
        native::{NamespaceRef, NativeApi, NativeSearchRequest},
    },
    catalog::MemoryCatalog,
    checkpoint::build_and_publish_global_read_tree,
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::EngineLimits,
    metadata::memory::MemoryMetadata,
    model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation, ObjectRef},
    storage::{BlobStore, ObjectStoreBlob, PlaintextRangeTarget, PreparedBlob, UploadedObject},
    text::FusionStrategy,
};
use bytes::Bytes;
use object_store::memory::InMemory;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tokio::sync::Notify;

struct CountingReadObjectStore {
    inner: Arc<InMemory>,
    get_calls: AtomicUsize,
    rerank_get_calls: AtomicUsize,
    rerank_range_calls: AtomicUsize,
}

impl CountingReadObjectStore {
    fn new(inner: Arc<InMemory>) -> Self {
        Self {
            inner,
            get_calls: AtomicUsize::new(0),
            rerank_get_calls: AtomicUsize::new(0),
            rerank_range_calls: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.get_calls.store(0, Ordering::SeqCst);
        self.rerank_get_calls.store(0, Ordering::SeqCst);
        self.rerank_range_calls.store(0, Ordering::SeqCst);
    }
}

impl std::fmt::Display for CountingReadObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingReadObjectStore")
    }
}

impl std::fmt::Debug for CountingReadObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingReadObjectStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for CountingReadObjectStore {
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
        if !is_head {
            self.get_calls.fetch_add(1, Ordering::SeqCst);
            if location.as_ref().contains("l1-rerank") {
                self.rerank_get_calls.fetch_add(1, Ordering::SeqCst);
            }
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        if location.as_ref().contains("l1-rerank") {
            self.rerank_range_calls.fetch_add(1, Ordering::SeqCst);
        }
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

struct CountingReadStore {
    inner: Arc<dyn BlobStore>,
    rerank_gets: AtomicUsize,
    rerank_range_calls: AtomicUsize,
    rerank_range_slices: AtomicUsize,
    rerank_range_bytes: AtomicUsize,
    rerank_range_keys: Mutex<Vec<String>>,
    stage_a_range_calls: AtomicUsize,
    stage_a_range_slices: AtomicUsize,
    stage_b_range_calls: AtomicUsize,
    stage_b_range_slices: AtomicUsize,
    stage_b_shards: Mutex<std::collections::BTreeSet<String>>,
    stage_b_fetched_slices: Mutex<Vec<Bytes>>,
    max_rerank_object_bytes: AtomicUsize,
    stage_b_gate_key: Mutex<Option<String>>,
    stage_b_entered: Arc<Notify>,
    stage_b_release: Arc<Notify>,
    range_gate_shard: Mutex<Option<String>>,
    range_gate_primary_only: AtomicBool,
    range_gate_remaining: AtomicUsize,
    range_gate_entered_count: AtomicUsize,
    range_gate_release_epoch: AtomicUsize,
    range_gate_entered: Arc<Notify>,
    range_gate_release: Arc<Notify>,
    range_fail_shard: Mutex<Option<String>>,
    range_fail_duplicate_only: AtomicBool,
    range_fail_entered: Arc<Notify>,
    range_not_found_shard: Mutex<Option<String>>,
    wave_watch_prefixes: Mutex<Vec<String>>,
    wave_watch_hit: Arc<Notify>,
    stage_b_inflight: AtomicUsize,
    stage_b_max_inflight: AtomicUsize,
}

struct InflightCounterGuard<'a>(Option<&'a AtomicUsize>);

impl Drop for InflightCounterGuard<'_> {
    fn drop(&mut self) {
        if let Some(counter) = self.0 {
            counter.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl CountingReadStore {
    fn new(inner: Arc<dyn BlobStore>) -> Self {
        Self {
            inner,
            rerank_gets: AtomicUsize::new(0),
            rerank_range_calls: AtomicUsize::new(0),
            rerank_range_slices: AtomicUsize::new(0),
            rerank_range_bytes: AtomicUsize::new(0),
            rerank_range_keys: Mutex::new(Vec::new()),
            stage_a_range_calls: AtomicUsize::new(0),
            stage_a_range_slices: AtomicUsize::new(0),
            stage_b_range_calls: AtomicUsize::new(0),
            stage_b_range_slices: AtomicUsize::new(0),
            stage_b_shards: Mutex::new(std::collections::BTreeSet::new()),
            stage_b_fetched_slices: Mutex::new(Vec::new()),
            max_rerank_object_bytes: AtomicUsize::new(0),
            stage_b_gate_key: Mutex::new(None),
            stage_b_entered: Arc::new(Notify::new()),
            stage_b_release: Arc::new(Notify::new()),
            range_gate_shard: Mutex::new(None),
            range_gate_primary_only: AtomicBool::new(false),
            range_gate_remaining: AtomicUsize::new(1),
            range_gate_entered_count: AtomicUsize::new(0),
            range_gate_release_epoch: AtomicUsize::new(0),
            range_gate_entered: Arc::new(Notify::new()),
            range_gate_release: Arc::new(Notify::new()),
            range_fail_shard: Mutex::new(None),
            range_fail_duplicate_only: AtomicBool::new(false),
            range_fail_entered: Arc::new(Notify::new()),
            range_not_found_shard: Mutex::new(None),
            wave_watch_prefixes: Mutex::new(Vec::new()),
            wave_watch_hit: Arc::new(Notify::new()),
            stage_b_inflight: AtomicUsize::new(0),
            stage_b_max_inflight: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.rerank_gets.store(0, Ordering::SeqCst);
        self.rerank_range_calls.store(0, Ordering::SeqCst);
        self.rerank_range_slices.store(0, Ordering::SeqCst);
        self.rerank_range_bytes.store(0, Ordering::SeqCst);
        self.rerank_range_keys.lock().unwrap().clear();
        self.stage_a_range_calls.store(0, Ordering::SeqCst);
        self.stage_a_range_slices.store(0, Ordering::SeqCst);
        self.stage_b_range_calls.store(0, Ordering::SeqCst);
        self.stage_b_range_slices.store(0, Ordering::SeqCst);
        self.stage_b_shards.lock().unwrap().clear();
        self.stage_b_fetched_slices.lock().unwrap().clear();
    }

    fn release_range_gate(&self) {
        let _gate = self.range_gate_shard.lock().unwrap();
        self.range_gate_release_epoch.fetch_add(1, Ordering::SeqCst);
        self.range_gate_release.notify_waiters();
    }

    fn release_and_clear_range_gate(&self) {
        let mut gate = self.range_gate_shard.lock().unwrap();
        *gate = None;
        self.range_gate_release_epoch.fetch_add(1, Ordering::SeqCst);
        self.range_gate_release.notify_waiters();
    }

    fn rerank_totals(&self) -> (usize, usize, usize, usize) {
        (
            self.rerank_gets.load(Ordering::SeqCst),
            self.rerank_range_calls.load(Ordering::SeqCst),
            self.rerank_range_slices.load(Ordering::SeqCst),
            self.rerank_range_bytes.load(Ordering::SeqCst),
        )
    }

    fn stage_a_totals(&self) -> (usize, usize) {
        (
            self.stage_a_range_calls.load(Ordering::SeqCst),
            self.stage_a_range_slices.load(Ordering::SeqCst),
        )
    }

    fn stage_b_totals(&self) -> (usize, usize) {
        (
            self.stage_b_range_calls.load(Ordering::SeqCst),
            self.stage_b_range_slices.load(Ordering::SeqCst),
        )
    }

    fn stage_b_shards(&self) -> std::collections::BTreeSet<String> {
        self.stage_b_shards.lock().unwrap().clone()
    }

    fn stage_b_fetched_row_tags(
        &self,
        shard_count: usize,
        total_docs: usize,
    ) -> std::collections::BTreeSet<(usize, usize)> {
        let slices = self.stage_b_fetched_slices.lock().unwrap();
        let mut found = std::collections::BTreeSet::new();
        for slice in slices.iter() {
            let bytes = slice.as_ref();
            for s in 0..shard_count {
                for row in 0..total_docs {
                    let pat = format!("common-token shard-{s} row-{row}");
                    let pbytes = pat.as_bytes();
                    let mut pos = 0;
                    while let Some(offset) =
                        bytes[pos..].windows(pbytes.len()).position(|w| w == pbytes)
                    {
                        let after = pos + offset + pbytes.len();
                        let next_is_digit = bytes.get(after).is_some_and(|b| b.is_ascii_digit());
                        if !next_is_digit {
                            found.insert((s, row));
                            break;
                        }
                        pos += offset + 1;
                    }
                }
            }
        }
        found
    }

    async fn enter_rerank_range_call(
        &self,
        key: &str,
        ranges: &[std::ops::Range<u64>],
    ) -> (bool, bool, InflightCounterGuard<'_>, bool) {
        self.rerank_range_calls.fetch_add(1, Ordering::SeqCst);
        self.rerank_range_slices
            .fetch_add(ranges.len(), Ordering::SeqCst);
        let bytes: usize = ranges.iter().map(|r| (r.end - r.start) as usize).sum();
        self.rerank_range_bytes.fetch_add(bytes, Ordering::SeqCst);
        self.rerank_range_keys.lock().unwrap().push(key.to_owned());
        let is_offset_probe = !ranges.is_empty() && ranges.iter().all(|r| r.end - r.start == 8);
        // Stage B winner materialization begins on each winning shard with an 8-byte
        // metadata offset-entry read, followed by the winning metadata blob read(s).
        let is_stage_b = {
            let mut shards = self.stage_b_shards.lock().unwrap();
            if shards.contains(key) || is_offset_probe {
                shards.insert(key.to_owned());
                true
            } else {
                false
            }
        };
        let guard = if is_stage_b {
            self.stage_b_range_calls.fetch_add(1, Ordering::SeqCst);
            self.stage_b_range_slices
                .fetch_add(ranges.len(), Ordering::SeqCst);
            let active = self.stage_b_inflight.fetch_add(1, Ordering::SeqCst) + 1;
            self.stage_b_max_inflight
                .fetch_max(active, Ordering::SeqCst);
            InflightCounterGuard(Some(&self.stage_b_inflight))
        } else {
            self.stage_a_range_calls.fetch_add(1, Ordering::SeqCst);
            self.stage_a_range_slices
                .fetch_add(ranges.len(), Ordering::SeqCst);
            InflightCounterGuard(None)
        };
        if !is_stage_b {
            let watch_hit = self
                .wave_watch_prefixes
                .lock()
                .unwrap()
                .iter()
                .any(|prefix| key.contains(prefix));
            if watch_hit {
                self.wave_watch_hit.notify_waiters();
            }
            let is_dup = is_hedge_duplicate_attempt();
            let gate_wait_epoch = if !self.range_gate_primary_only.load(Ordering::SeqCst) || !is_dup
            {
                let mut gate = self.range_gate_shard.lock().unwrap();
                if gate.as_deref().is_some_and(|sub| key.contains(sub)) {
                    let rem = self
                        .range_gate_remaining
                        .load(Ordering::SeqCst)
                        .saturating_sub(1);
                    self.range_gate_remaining.store(rem, Ordering::SeqCst);
                    if rem == 0 {
                        *gate = None;
                    }
                    Some(self.range_gate_release_epoch.load(Ordering::SeqCst))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(wait_epoch) = gate_wait_epoch {
                self.range_gate_entered_count.fetch_add(1, Ordering::SeqCst);
                self.range_gate_entered.notify_waiters();
                loop {
                    let released = self.range_gate_release.notified();
                    tokio::pin!(released);
                    released.as_mut().enable();
                    if self.range_gate_release_epoch.load(Ordering::SeqCst) != wait_epoch {
                        break;
                    }
                    released.await;
                }
            }
            let fail_hit = if !self.range_fail_duplicate_only.load(Ordering::SeqCst) || is_dup {
                let mut fail = self.range_fail_shard.lock().unwrap();
                if fail.as_deref().is_some_and(|sub| key.contains(sub)) {
                    *fail = None;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if fail_hit {
                self.range_fail_entered.notify_waiters();
                return (is_stage_b, is_offset_probe, guard, true);
            }
        }
        self.maybe_gate_stage_b(key, ranges).await;
        (is_stage_b, is_offset_probe, guard, false)
    }

    async fn maybe_gate_stage_b(&self, key: &str, ranges: &[std::ops::Range<u64>]) {
        let matches = {
            let guard = self.stage_b_gate_key.lock().unwrap();
            guard.as_deref().is_some_and(|sub| {
                key.contains("l1-rerank")
                    && key.contains(sub)
                    && !ranges.is_empty()
                    && ranges.iter().all(|r| r.end - r.start == 8)
            })
        };
        if matches {
            {
                let mut guard = self.stage_b_gate_key.lock().unwrap();
                *guard = None;
            }
            let released = self.stage_b_release.notified();
            tokio::pin!(released);
            released.as_mut().enable();
            self.stage_b_entered.notify_one();
            released.await;
        }
    }
}

#[async_trait::async_trait]
impl BlobStore for CountingReadStore {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        if key.contains("l1-rerank") {
            self.max_rerank_object_bytes
                .fetch_max(bytes.len(), Ordering::SeqCst);
        }
        self.inner.put(key, bytes).await
    }

    async fn put_with_range_descriptor(&self, key: &str, bytes: Bytes) -> Result<UploadedObject> {
        if key.contains("l1-rerank") {
            self.max_rerank_object_bytes
                .fetch_max(bytes.len(), Ordering::SeqCst);
        }
        self.inner.put_with_range_descriptor(key, bytes).await
    }

    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        self.inner.prepare_put(key, payload).await
    }

    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        if prepared.reference().key.contains("l1-rerank") {
            self.max_rerank_object_bytes
                .fetch_max(prepared.payload().len(), Ordering::SeqCst);
        }
        self.inner.put_prepared(prepared).await
    }

    async fn put_prepared_with_range_descriptor(
        &self,
        prepared: PreparedBlob,
    ) -> Result<UploadedObject> {
        let payload_len = prepared.payload().len();
        let uploaded = self
            .inner
            .put_prepared_with_range_descriptor(prepared)
            .await?;
        if uploaded.reference.key.contains("l1-rerank") {
            self.max_rerank_object_bytes
                .fetch_max(payload_len, Ordering::SeqCst);
        }
        Ok(uploaded)
    }

    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        self.inner.delete(id, reference).await
    }

    fn evict_tenant_cipher_cache(&self, tenant: &str) {
        self.inner.evict_tenant_cipher_cache(tenant);
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        if reference.key.contains("l1-rerank") {
            self.rerank_gets.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.get(reference).await
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        if reference.key.contains("l1-rerank") {
            let (is_stage_b, is_offset_probe, _guard, inject_fail) =
                self.enter_rerank_range_call(&reference.key, ranges).await;
            if self
                .range_not_found_shard
                .lock()
                .unwrap()
                .as_deref()
                .is_some_and(|sub| reference.key.contains(sub))
            {
                *self.range_not_found_shard.lock().unwrap() = None;
                return Err(Error::NotFound);
            }
            if inject_fail {
                return Err(Error::Dependency("injected range failure".into()));
            }
            let res = self.inner.get_plaintext_ranges(reference, ranges).await;
            if is_stage_b
                && !is_offset_probe
                && let Ok(slices) = &res
            {
                self.stage_b_fetched_slices
                    .lock()
                    .unwrap()
                    .extend(slices.iter().cloned());
            }
            return res;
        }
        self.inner.get_plaintext_ranges(reference, ranges).await
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        if target.reference.key.contains("l1-rerank") {
            let (is_stage_b, is_offset_probe, _guard, inject_fail) = self
                .enter_rerank_range_call(&target.reference.key, ranges)
                .await;
            if self
                .range_not_found_shard
                .lock()
                .unwrap()
                .as_deref()
                .is_some_and(|sub| target.reference.key.contains(sub))
            {
                *self.range_not_found_shard.lock().unwrap() = None;
                return Err(Error::NotFound);
            }
            if inject_fail {
                return Err(Error::Dependency("injected range failure".into()));
            }
            let res = self
                .inner
                .get_plaintext_ranges_with_descriptor(target, ranges)
                .await;
            if is_stage_b
                && !is_offset_probe
                && let Ok(slices) = &res
            {
                self.stage_b_fetched_slices
                    .lock()
                    .unwrap()
                    .extend(slices.iter().cloned());
            }
            return res;
        }
        self.inner
            .get_plaintext_ranges_with_descriptor(target, ranges)
            .await
    }

    fn max_concurrent_range_batches(&self) -> usize {
        self.inner.max_concurrent_range_batches()
    }

    async fn read_global_tree_head(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        self.inner.read_global_tree_head(key).await
    }

    async fn cas_put_global_tree_head(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<ObjectRef> {
        self.inner
            .cas_put_global_tree_head(key, bytes, expected_etag)
            .await
    }
}

struct ShardedColdFixture {
    metadata: Arc<MemoryMetadata>,
    catalog: Arc<MemoryCatalog>,
    obj_store: Arc<CountingReadObjectStore>,
    _blobs: Arc<CountingReadStore>,
    keys: Arc<LocalKeyManager>,
    principal: Principal,
    schema: IndexSchema,
    _record: IndexRecord,
    shards: Vec<IndexId>,
    writers: Vec<crate::model::WriterToken>,
    all_docs: BTreeMap<String, VersionedDocument>,
}

async fn dispatch_query_vectors(
    api: &Api,
    principal: &Principal,
    body: serde_json::Value,
) -> serde_json::Value {
    let bytes = serde_json::to_vec(&body).unwrap();
    let resp = api.dispatch(principal, "QueryVectors", &bytes).await;
    assert_eq!(
        resp.status, 200,
        "QueryVectors failed with status {}: {}",
        resp.status, resp.body
    );
    resp.body
}

fn build_cold_reader_api(
    fixture: &ShardedColdFixture,
    limits: EngineLimits,
    rerank_limit: usize,
) -> (Arc<Engine>, Arc<Api>) {
    let cold_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(cold_codec),
    )));
    build_cold_reader_api_with_store(fixture, reader_blobs, limits, rerank_limit)
}

fn build_cold_reader_api_with_store(
    fixture: &ShardedColdFixture,
    reader_blobs: Arc<CountingReadStore>,
    limits: EngineLimits,
    rerank_limit: usize,
) -> (Arc<Engine>, Arc<Api>) {
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let engine = Arc::new(
        Engine::with_limits(fixture.metadata.clone(), reader_blobs, limits)
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(rerank_limit), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            fixture.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "cold-reader-test".into(),
            },
        )
        .unwrap(),
    );
    (engine, api)
}

async fn setup_cold_encrypted_sharded_fixture(
    tenant: &str,
    shard_count: usize,
    rerank_limit: usize,
) -> ShardedColdFixture {
    setup_cold_encrypted_sharded_fixture_named(tenant, "bucket", "idx", shard_count, rerank_limit)
        .await
}

async fn setup_cold_encrypted_sharded_fixture_named(
    tenant: &str,
    bucket_name: &str,
    index_name: &str,
    shard_count: usize,
    rerank_limit: usize,
) -> ShardedColdFixture {
    use crate::catalog::Catalog;

    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mem = Arc::new(InMemory::new());
    let obj_store = Arc::new(CountingReadObjectStore::new(mem));
    let principal = Principal::local(tenant.to_owned()).unwrap();
    let keys = Arc::new(
        LocalKeyManager::new(
            principal.tenant().to_owned(),
            "kek-sharded-deferred".into(),
            SecretKey::new([9; 32]),
        )
        .unwrap(),
    );
    let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
    )));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let writer_engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(rerank_limit), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 64,
        metric: Metric::Euclidean,
    };
    catalog
        .create_bucket(principal.tenant(), bucket_name)
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            bucket_name,
            index_name,
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let mut writers = Vec::with_capacity(shard_count);
    let mut all_docs = BTreeMap::new();
    let total_docs = s3v_index::MIN_RECORDS.max(256);
    for (s, id) in shards.iter().enumerate() {
        let w = writer_engine
            .claim_writer(&principal, id, "w-cold")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(16) {
            let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; schema.dimension];
                    // Row 0 on each shard sits near the query origin with unique distance.
                    vector[0] = if row == 0 {
                        0.05 * (s as f32 + 1.0)
                    } else {
                        (row + 1) as f32
                    };
                    vector[1] = (row % 7) as f32;
                    let doc = Document {
                        key: format!("s{s}-doc-{row:04}"),
                        vector,
                        text: Some(format!("common-token shard-{s} row-{row}")),
                        metadata: BTreeMap::from([
                            ("shard".into(), serde_json::json!(s)),
                            ("row".into(), serde_json::json!(row)),
                            (
                                "group".into(),
                                serde_json::json!(if row % 2 == 0 { "even" } else { "odd" }),
                            ),
                            ("pad".into(), serde_json::json!("p".repeat(320))),
                        ]),
                    };
                    Mutation::Upsert { document: doc }
                })
                .collect();
            let token = writer_engine
                .apply(
                    &principal,
                    id,
                    &w,
                    &format!("seed-{s}-{start}"),
                    mutations.clone(),
                )
                .await
                .unwrap();
            for mutation in mutations {
                if let Mutation::Upsert { document } = mutation {
                    all_docs.insert(
                        document.key.clone(),
                        VersionedDocument {
                            document,
                            sequence: token.last_sequence,
                        },
                    );
                }
            }
        }
        writer_engine
            .checkpoint(&principal, id, &w, 0)
            .await
            .unwrap();
        writers.push(w);
    }
    assert!(
        blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024,
        "fixture rerank page must exceed 64 KiB threshold"
    );
    let _ = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &schema,
        &shards,
        shard_count,
        1,
    )
    .await
    .unwrap();
    obj_store.reset();
    blobs.reset();
    ShardedColdFixture {
        metadata,
        catalog,
        obj_store,
        _blobs: blobs,
        keys,
        principal,
        schema,
        _record: record,
        shards,
        writers,
        all_docs,
    }
}

#[tokio::test]
async fn sharded_cold_encrypted_late_materialization_reads_only_top_k_winners() {
    let fixture = setup_cold_encrypted_sharded_fixture("tenant-late-mat", 4, 24).await;
    let query_vec = vec![0.0_f32; fixture.schema.dimension];
    let top_k = 3usize;
    let expected =
        crate::query::exact_search(&fixture.schema, &fixture.all_docs, &query_vec, top_k, None)
            .unwrap();
    assert_eq!(expected.len(), top_k);

    // Baseline cold run with skip_matched_records=true (Stage A only, 0 metadata reads).
    let skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_codec),
    )));
    let (_, skip_api) =
        build_cold_reader_api_with_store(&fixture, skip_blobs.clone(), EngineLimits::default(), 24);
    fixture.obj_store.reset();
    let skip_res = dispatch_query_vectors(
        &skip_api,
        &fixture.principal,
        serde_json::json!({
            "vectorBucketName": "bucket",
            "indexName": "idx",
            "topK": top_k,
            "queryVector": { "float32": query_vec },
            "returnDistance": true,
            "returnMetadata": false
        }),
    )
    .await;
    let (_, skip_range_calls, skip_slices, _) = skip_blobs.rerank_totals();
    assert_eq!(
        skip_blobs.stage_b_totals(),
        (0, 0),
        "cold skip query must perform zero Stage B metadata reads (skip_range_calls={skip_range_calls}, skip_slices={skip_slices})"
    );
    assert_eq!(
        fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst),
        0,
        "cold skip query must make zero S3SE header probe GETs"
    );
    let skip_keys: Vec<String> = skip_res["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap().to_owned())
        .collect();
    let expected_keys: Vec<String> = expected.iter().map(|h| h.key.clone()).collect();
    assert_eq!(skip_keys, expected_keys);

    // Cold run with returnMetadata=true: Stage A + Stage B only on top_k=3 winners.
    let meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(meta_codec),
    )));
    let (_, meta_api) =
        build_cold_reader_api_with_store(&fixture, meta_blobs.clone(), EngineLimits::default(), 24);
    fixture.obj_store.reset();
    let meta_res = dispatch_query_vectors(
        &meta_api,
        &fixture.principal,
        serde_json::json!({
            "vectorBucketName": "bucket",
            "indexName": "idx",
            "topK": top_k,
            "queryVector": { "float32": query_vec },
            "returnDistance": true,
            "returnMetadata": true
        }),
    )
    .await;
    assert_eq!(
        fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst),
        0,
        "cold returnMetadata=true must make zero S3SE header probe GETs"
    );
    let (meta_gets, meta_range_calls, meta_slices, _) = meta_blobs.rerank_totals();
    assert_eq!(meta_gets, 0);
    let (meta_stage_a_calls, meta_stage_a_slices) = meta_blobs.stage_a_totals();
    let (meta_stage_b_calls, meta_stage_b_slices) = meta_blobs.stage_b_totals();
    assert!(
        meta_stage_b_calls > 0
            && meta_stage_b_calls <= top_k * 2
            && meta_stage_b_slices > 0
            && meta_stage_b_slices <= top_k * 2,
        "Stage B must materialize <= top_k ({top_k}) winner rows across all 4 shards (stage_b_calls={meta_stage_b_calls}, stage_b_slices={meta_stage_b_slices}, stage_a_calls={meta_stage_a_calls}, stage_a_slices={meta_stage_a_slices}, total_calls={meta_range_calls}, total_slices={meta_slices})"
    );
    let meta_stage_b_shards = meta_blobs.stage_b_shards();
    for s in 0..3 {
        assert!(
            meta_stage_b_shards
                .iter()
                .any(|k| k.contains(&fixture.shards[s].index)),
            "Stage B missing winning shard {s}: {meta_stage_b_shards:?}"
        );
    }
    assert!(
        !meta_stage_b_shards
            .iter()
            .any(|k| k.contains(&fixture.shards[3].index)),
        "Stage B must not touch non-winning shard 3: {meta_stage_b_shards:?}"
    );
    let expected_winner_rows = std::collections::BTreeSet::from([(0usize, 0usize), (1, 0), (2, 0)]);
    let fetched_meta_rows =
        meta_blobs.stage_b_fetched_row_tags(fixture.shards.len(), s3v_index::MIN_RECORDS.max(256));
    assert_eq!(
        fetched_meta_rows, expected_winner_rows,
        "Stage B must fetch metadata ONLY for exact winning rows"
    );

    let vectors = meta_res["vectors"].as_array().unwrap();
    assert_eq!(vectors.len(), top_k);
    for (actual, exp) in vectors.iter().zip(expected.iter()) {
        assert_eq!(actual["key"].as_str().unwrap(), exp.key);
        assert!((actual["distance"].as_f64().unwrap() - exp.distance).abs() < 1e-4);
        let exp_meta = serde_json::to_value(&fixture.all_docs[&exp.key].document.metadata).unwrap();
        assert_eq!(actual["metadata"], exp_meta);
    }

    // NativeApi::query path on cold encrypted reader with include_metadata=false vs true.
    let native_skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let native_skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(native_skip_codec),
    )));
    let (_, native_skip_api) = build_cold_reader_api_with_store(
        &fixture,
        native_skip_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    fixture.obj_store.reset();
    let native_skip = NativeApi::new(native_skip_api);
    let native_skip_resp = native_skip
        .query(
            &fixture.principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "idx".into(),
                },
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec.clone()),
                text_query: None,
                top_k,
                filter: None,
                fusion: FusionStrategy::default(),
                include_metadata: false,
                include_vector: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        native_skip_blobs.stage_b_totals(),
        (0, 0),
        "cold NativeApi include_metadata=false must perform zero Stage B reads"
    );
    assert_eq!(native_skip_resp.hits.len(), top_k);
    for (hit, exp) in native_skip_resp.hits.iter().zip(expected.iter()) {
        assert_eq!(hit.key, exp.key);
        assert!(hit.metadata.is_none());
    }

    let native_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let native_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(native_codec),
    )));
    let (_, native_api) = build_cold_reader_api_with_store(
        &fixture,
        native_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    fixture.obj_store.reset();
    let native = NativeApi::new(native_api);
    let native_resp = native
        .query(
            &fixture.principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "idx".into(),
                },
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec),
                text_query: None,
                top_k,
                filter: None,
                fusion: FusionStrategy::default(),
                include_metadata: true,
                include_vector: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
    let (native_gets, native_range_calls, native_slices, _) = native_blobs.rerank_totals();
    assert_eq!(native_gets, 0);
    let (native_stage_a_calls, native_stage_a_slices) = native_blobs.stage_a_totals();
    let (native_stage_b_calls, native_stage_b_slices) = native_blobs.stage_b_totals();
    assert!(
        native_stage_b_calls > 0
            && native_stage_b_calls <= top_k * 2
            && native_stage_b_slices > 0
            && native_stage_b_slices <= top_k * 2,
        "NativeApi Stage B must materialize <= top_k ({top_k}) winner rows across all 4 shards (stage_b_calls={native_stage_b_calls}, stage_b_slices={native_stage_b_slices}, stage_a_calls={native_stage_a_calls}, stage_a_slices={native_stage_a_slices}, total_calls={native_range_calls}, total_slices={native_slices})"
    );
    let native_stage_b_shards = native_blobs.stage_b_shards();
    for s in 0..3 {
        assert!(
            native_stage_b_shards
                .iter()
                .any(|k| k.contains(&fixture.shards[s].index)),
            "NativeApi Stage B missing winning shard {s}: {native_stage_b_shards:?}"
        );
    }
    assert!(
        !native_stage_b_shards
            .iter()
            .any(|k| k.contains(&fixture.shards[3].index)),
        "NativeApi Stage B must not touch non-winning shard 3: {native_stage_b_shards:?}"
    );
    let fetched_native_rows = native_blobs
        .stage_b_fetched_row_tags(fixture.shards.len(), s3v_index::MIN_RECORDS.max(256));
    assert_eq!(
        fetched_native_rows, expected_winner_rows,
        "NativeApi Stage B must fetch metadata ONLY for exact winning rows"
    );
    assert_eq!(native_resp.hits.len(), top_k);
    for (hit, exp) in native_resp.hits.iter().zip(expected.iter()) {
        assert_eq!(hit.key, exp.key);
        assert_eq!(
            hit.metadata.as_ref().unwrap(),
            &fixture.all_docs[&exp.key].document.metadata
        );
    }
}

#[tokio::test]
async fn sharded_skip_matched_records_fast_path_reads_zero_metadata() {
    let fixture = setup_cold_encrypted_sharded_fixture("tenant-skip-fast", 4, 24).await;
    let query_vec = vec![0.0_f32; fixture.schema.dimension];
    let top_k = 3usize;
    let expected =
        crate::query::exact_search(&fixture.schema, &fixture.all_docs, &query_vec, top_k, None)
            .unwrap();

    // 1. QueryVectors with returnMetadata=false.
    let qv_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let qv_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(qv_codec),
    )));
    let (_, qv_api) =
        build_cold_reader_api_with_store(&fixture, qv_blobs.clone(), EngineLimits::default(), 24);
    fixture.obj_store.reset();
    let qv_res = dispatch_query_vectors(
        &qv_api,
        &fixture.principal,
        serde_json::json!({
            "vectorBucketName": "bucket",
            "indexName": "idx",
            "topK": top_k,
            "queryVector": { "float32": query_vec },
            "returnDistance": true,
            "returnMetadata": false
        }),
    )
    .await;
    let qv_totals = qv_blobs.rerank_totals();
    assert_eq!(qv_totals.0, 0);
    assert_eq!(
        qv_totals.1, 4,
        "skip fast path must only issue Stage A vector reads"
    );
    assert_eq!(qv_blobs.stage_b_totals(), (0, 0));
    assert_eq!(qv_blobs.stage_a_totals().0, 4);
    assert_eq!(qv_blobs.stage_a_totals().1, qv_totals.2);
    assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);

    // 2. NativeApi::search with include_metadata=false.
    let ns_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let ns_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(ns_codec),
    )));
    let (_, ns_api) =
        build_cold_reader_api_with_store(&fixture, ns_blobs.clone(), EngineLimits::default(), 24);
    fixture.obj_store.reset();
    let native = NativeApi::new(ns_api);
    let ns_resp = native
        .search(
            &fixture.principal,
            NativeSearchRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "idx".into(),
                },
                vector: query_vec.clone(),
                top_k,
                filter: None,
                include_metadata: false,
            },
        )
        .await
        .unwrap();
    let ns_totals = ns_blobs.rerank_totals();
    assert_eq!(
        ns_totals.0, 0,
        "NativeApi skip fast path must do 0 full rerank GETs"
    );
    assert_eq!(
        ns_blobs.stage_b_totals(),
        (0, 0),
        "NativeApi skip fast path must read zero Stage B metadata ranges"
    );
    assert_eq!(
        ns_blobs.stage_a_totals().0,
        4,
        "NativeApi skip fast path must issue Stage A vector reads across shards"
    );
    assert_eq!(ns_totals.1, 4);
    assert!(ns_totals.2 > 0);
    assert_eq!(
        ns_blobs.stage_a_totals().1,
        ns_totals.2,
        "every rerank range slice must be a Stage A vector slice"
    );
    assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
    assert_eq!(ns_resp.hits.len(), top_k);
    let qv_keys: Vec<String> = qv_res["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap().to_owned())
        .collect();
    let ns_keys: Vec<String> = ns_resp.hits.iter().map(|h| h.key.clone()).collect();
    let exp_keys: Vec<String> = expected.iter().map(|h| h.key.clone()).collect();
    assert_eq!(qv_keys, exp_keys);
    assert_eq!(ns_keys, exp_keys);
    assert!(ns_resp.hits.iter().all(|h| h.metadata.is_none()));

    // 3. NativeApi::search with include_metadata=true materializes metadata on the exact same hits.
    let ns_meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let ns_meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(ns_meta_codec),
    )));
    let (_, ns_meta_api) = build_cold_reader_api_with_store(
        &fixture,
        ns_meta_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    let native_meta = NativeApi::new(ns_meta_api);
    let ns_meta_resp = native_meta
        .search(
            &fixture.principal,
            NativeSearchRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "idx".into(),
                },
                vector: query_vec,
                top_k,
                filter: None,
                include_metadata: true,
            },
        )
        .await
        .unwrap();
    let ns_meta_stage_b = ns_meta_blobs.stage_b_totals();
    assert!(
        ns_meta_stage_b.0 > 0 && ns_meta_stage_b.1 > 0,
        "include_metadata=true must execute Stage B metadata reads"
    );
    for (hit, exp) in ns_meta_resp.hits.iter().zip(expected.iter()) {
        assert_eq!(hit.key, exp.key);
        assert_eq!(
            hit.metadata.as_ref().unwrap(),
            &fixture.all_docs[&exp.key].document.metadata
        );
    }
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn sharded_hybrid_post_fusion_stage_b_skips_fusion_losers() {
    use crate::catalog::Catalog;

    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mem = Arc::new(InMemory::new());
    let obj_store = Arc::new(CountingReadObjectStore::new(mem));
    let principal = Principal::local("tenant-hybrid-post-fusion".into()).unwrap();
    let keys = Arc::new(
        LocalKeyManager::new(
            principal.tenant().to_owned(),
            "kek-hybrid-stage-b".into(),
            SecretKey::new([5; 32]),
        )
        .unwrap(),
    );
    let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
    )));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let writer_engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 64,
        metric: Metric::Euclidean,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "hybrid-idx",
            &schema,
            Vec::new(),
            4,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let total_docs = s3v_index::MIN_RECORDS.max(256);
    for (s, id) in shards.iter().enumerate() {
        let w = writer_engine
            .claim_writer(&principal, id, "w-hyb")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(16) {
            let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; schema.dimension];
                    // Shard 2 row 0 and Shard 3 row 0 sit at query origin (top vector hits),
                    // while Shard 0 row 0 and Shard 1 row 0 match the rare lexical query
                    // and sit far from the query vector so they lose vector top-k.
                    let (key, text) = if s == 0 && row == 0 {
                        vector[0] = 500.0;
                        (
                            "lex-win-0".to_owned(),
                            "rarekeyword rarealpha signal".to_owned(),
                        )
                    } else if s == 1 && row == 0 {
                        vector[0] = 501.0;
                        (
                            "lex-win-1".to_owned(),
                            "rarekeyword rarebeta signal".to_owned(),
                        )
                    } else if s == 2 && row == 0 {
                        vector[0] = 0.0;
                        ("vec-win-2".to_owned(), "background filler words".to_owned())
                    } else if s == 3 && row == 0 {
                        vector[0] = 0.5;
                        (
                            "vec-loser-3".to_owned(),
                            "background filler words".to_owned(),
                        )
                    } else {
                        vector[0] = (row + 10) as f32;
                        (format!("s{s}-r{row:04}"), "background filler".to_owned())
                    };
                    Mutation::Upsert {
                        document: Document {
                            key,
                            vector,
                            text: Some(text),
                            metadata: BTreeMap::from([
                                ("shard".into(), serde_json::json!(s)),
                                ("pad".into(), serde_json::json!("h".repeat(320))),
                            ]),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(&principal, id, &w, &format!("hyb-{s}-{start}"), mutations)
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, id, &w, 0)
            .await
            .unwrap();
    }
    assert!(blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024);

    let _ = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &schema,
        &shards,
        4,
        1,
    )
    .await
    .unwrap();
    let fixture = ShardedColdFixture {
        metadata,
        catalog,
        obj_store,
        _blobs: blobs,
        keys,
        principal: principal.clone(),
        schema: schema.clone(),
        _record: record.clone(),
        shards: shards.clone(),
        writers: Vec::new(),
        all_docs: BTreeMap::new(),
    };
    let query_vec = vec![0.0_f32; schema.dimension];

    // Cold Stage A baseline (include_metadata=false): zero Stage B reads.
    let skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_codec),
    )));
    let (_, skip_api) =
        build_cold_reader_api_with_store(&fixture, skip_blobs.clone(), EngineLimits::default(), 24);
    let skip_native = NativeApi::new(skip_api);
    let skip_resp = skip_native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "hybrid-idx".into(),
                },
                mode: NativeQueryMode::Hybrid,
                vector: Some(query_vec.clone()),
                text_query: Some("rarekeyword".into()),
                top_k: 2,
                filter: None,
                fusion: FusionStrategy::Linear { alpha: 0.1 },
                include_metadata: false,
                include_vector: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    let (_, skip_calls, skip_slices, _) = skip_blobs.rerank_totals();

    // Cold include_metadata=true: lexical winners take top_k=2; vector top hits lose fusion!
    // Stage B must NOT read any l1-rerank metadata ranges for those vector fusion losers.
    let meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(meta_codec),
    )));
    let (_, meta_api) =
        build_cold_reader_api_with_store(&fixture, meta_blobs.clone(), EngineLimits::default(), 24);
    let meta_native = NativeApi::new(meta_api);
    let meta_resp = meta_native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "hybrid-idx".into(),
                },
                mode: NativeQueryMode::Hybrid,
                vector: Some(query_vec.clone()),
                text_query: Some("rarekeyword".into()),
                top_k: 2,
                filter: None,
                fusion: FusionStrategy::Linear { alpha: 0.1 },
                include_metadata: true,
                include_vector: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(meta_resp.hits.len(), 2);
    assert_eq!(skip_resp.hits.len(), 2);
    assert!(
        meta_resp
            .hits
            .iter()
            .all(|h| h.key.starts_with("lex-win-") && h.vector_rank.is_none()),
        "expected lexical winners to displace vector candidates in fusion: {:?}",
        meta_resp
            .hits
            .iter()
            .map(|h| (&h.key, h.vector_rank, h.lexical_rank))
            .collect::<Vec<_>>()
    );
    assert!(
        meta_resp.hits.iter().all(|h| h.metadata.is_some()),
        "winning lexical hits must retain metadata"
    );
    assert_eq!(
        meta_blobs.rerank_totals(),
        (0, skip_calls, skip_slices, skip_blobs.rerank_totals().3),
        "Stage B must perform zero l1-rerank metadata reads when all vector hits lose fusion"
    );

    // Second case: one lexical winner ("lex-win-0") and one vector winner ("vec-win-2")
    // survive top_k=2 fusion while "vec-loser-3" loses fusion.
    // Stage B must materialize ONLY shard 2 ("vec-win-2") and never touch shard 3 ("vec-loser-3").
    let mixed_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let mixed_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(mixed_codec),
    )));
    let (_, mixed_api) = build_cold_reader_api_with_store(
        &fixture,
        mixed_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    let mixed_native = NativeApi::new(mixed_api);
    let mixed_resp = mixed_native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "hybrid-idx".into(),
                },
                mode: NativeQueryMode::Hybrid,
                vector: Some(query_vec),
                text_query: Some("rarealpha".into()),
                top_k: 2,
                filter: None,
                fusion: FusionStrategy::Linear { alpha: 0.5 },
                include_metadata: true,
                include_vector: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(mixed_resp.hits.len(), 2);
    let mixed_keys: Vec<&str> = mixed_resp.hits.iter().map(|h| h.key.as_str()).collect();
    assert!(mixed_keys.contains(&"lex-win-0"));
    assert!(mixed_keys.contains(&"vec-win-2"));
    assert!(!mixed_keys.contains(&"vec-loser-3"));
    assert!(mixed_resp.hits.iter().all(|h| h.metadata.is_some()));

    let (_, mixed_calls, mixed_slices, _) = mixed_blobs.rerank_totals();
    assert!(
        mixed_calls.saturating_sub(skip_calls) <= 2
            && mixed_slices.saturating_sub(skip_slices) <= 2,
        "Stage B must materialize only the single surviving vector winner (calls={mixed_calls} vs skip={skip_calls}, slices={mixed_slices} vs skip={skip_slices})"
    );
    let touched = mixed_blobs.rerank_range_keys.lock().unwrap();
    let s2_touches = touched
        .iter()
        .filter(|k| k.contains(&shards[2].index))
        .count();
    let s3_touches = touched
        .iter()
        .filter(|k| k.contains(&shards[3].index))
        .count();
    assert!(
        s2_touches > 1,
        "winning vector shard 2 must undergo Stage B"
    );
    assert_eq!(
        s3_touches, 1,
        "fusion-losing vector shard 3 must only be read in Stage A (never Stage B)"
    );
}

#[tokio::test]
async fn sharded_stage_a_to_stage_b_cut_isolation_under_concurrent_mutation() {
    use crate::metadata::Metadata;

    let mut fixture = setup_cold_encrypted_sharded_fixture("tenant-cut-iso", 4, 24).await;
    let query_vec = vec![0.0_f32; fixture.schema.dimension];
    let top_k = 3usize;
    let expected =
        crate::query::exact_search(&fixture.schema, &fixture.all_docs, &query_vec, top_k, None)
            .unwrap();
    assert_eq!(expected[0].key, "s0-doc-0000");
    assert_eq!(expected[1].key, "s1-doc-0000");

    // Gate Stage B on shard 0's l1-rerank metadata offset read.
    let reader_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let gated_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reader_codec),
    )));
    {
        let mut guard = gated_blobs.stage_b_gate_key.lock().unwrap();
        *guard = Some(fixture.shards[0].index.clone());
    }
    let stage_b_entered = Arc::clone(&gated_blobs.stage_b_entered);
    let stage_b_release = Arc::clone(&gated_blobs.stage_b_release);

    let (_, reader_api) = build_cold_reader_api_with_store(
        &fixture,
        gated_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    let principal = fixture.principal.clone();
    let qv_fut = tokio::spawn({
        let api = Arc::clone(&reader_api);
        let principal = principal.clone();
        let query_vec = query_vec.clone();
        async move {
            dispatch_query_vectors(
                &api,
                &principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "topK": top_k,
                    "queryVector": { "float32": query_vec },
                    "returnDistance": true,
                    "returnMetadata": true
                }),
            )
            .await
        }
    });

    // Wait until Stage A has completed and Stage B is about to read shard 0 metadata.
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        stage_b_entered.notified(),
    )
    .await
    .expect("Stage B barrier must be reached");

    // Mutate shard 0 (delete winner #0) and shard 1 (overwrite winner #1) + checkpoint shard 0.
    let mut_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let mut_blobs =
        Arc::new(ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(mut_codec));
    let writer_engine = Engine::new(fixture.metadata.clone(), mut_blobs)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
    writer_engine
        .apply(
            &fixture.principal,
            &fixture.shards[0],
            &fixture.writers[0],
            "between-stage-a-and-b-delete",
            vec![Mutation::Delete {
                key: "s0-doc-0000".into(),
            }],
        )
        .await
        .unwrap();
    let snap_s0 = fixture.metadata.snapshot(&fixture.shards[0]).await.unwrap();
    writer_engine
        .checkpoint(
            &fixture.principal,
            &fixture.shards[0],
            &fixture.writers[0],
            snap_s0.manifest.map_or(0, |m| m.generation),
        )
        .await
        .unwrap();
    writer_engine
        .apply(
            &fixture.principal,
            &fixture.shards[1],
            &fixture.writers[1],
            "between-stage-a-and-b-overwrite",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s1-doc-0000".into(),
                    vector: vec![0.0_f32; fixture.schema.dimension],
                    text: Some("mutated-after-stage-a".into()),
                    metadata: BTreeMap::from([("mutated".into(), serde_json::json!(true))]),
                },
            }],
        )
        .await
        .unwrap();

    // Release Stage B and verify it materialized the exact Stage A snapshot cut.
    stage_b_release.notify_one();
    let res = tokio::time::timeout(std::time::Duration::from_secs(10), qv_fut)
        .await
        .expect("query must complete after barrier release")
        .unwrap();
    let vectors = res["vectors"].as_array().unwrap();
    assert_eq!(vectors.len(), top_k);
    for (actual, exp) in vectors.iter().zip(expected.iter()) {
        assert_eq!(actual["key"].as_str().unwrap(), exp.key);
        let exp_meta = serde_json::to_value(&fixture.all_docs[&exp.key].document.metadata).unwrap();
        assert_eq!(
            actual["metadata"], exp_meta,
            "Stage B must reflect Stage A cut for {}",
            exp.key
        );
    }
    // Also drop unused writer tokens cleanly.
    fixture.writers.clear();
}

#[tokio::test]
async fn sharded_adaptive_wave_admission_under_tight_limits() {
    let fixture = setup_cold_encrypted_sharded_fixture("tenant-tight-limits", 6, 24).await;
    let query_vec = vec![0.0_f32; fixture.schema.dimension];
    let top_k = 3usize;
    let even_filter = Filter::Eq {
        field: "group".into(),
        value: serde_json::json!("even"),
    };
    let expected_unfiltered =
        crate::query::exact_search(&fixture.schema, &fixture.all_docs, &query_vec, top_k, None)
            .unwrap();
    let expected_filtered = crate::query::exact_search(
        &fixture.schema,
        &fixture.all_docs,
        &query_vec,
        top_k,
        Some(&even_filter),
    )
    .unwrap();

    let tight_limits = EngineLimits {
        operations: 1,
        cpu_tasks: 1,
        background_operations: 1,
    };
    let (_, tight_api) = build_cold_reader_api(&fixture, tight_limits, 24);
    let native = NativeApi::new(Arc::clone(&tight_api));

    // 1. Unfiltered & filtered QueryVectors (probe_vector_shards, enforces_per_shard_ops=true).
    let qv_unfiltered = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        dispatch_query_vectors(
            &tight_api,
            &fixture.principal,
            serde_json::json!({
                "vectorBucketName": "bucket",
                "indexName": "idx",
                "topK": top_k,
                "queryVector": { "float32": query_vec },
                "returnDistance": true,
                "returnMetadata": true
            }),
        ),
    )
    .await
    .expect("QueryVectors unfiltered under tight limits must not deadlock");
    let qv_keys: Vec<String> = qv_unfiltered["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        qv_keys,
        expected_unfiltered
            .iter()
            .map(|h| h.key.clone())
            .collect::<Vec<_>>()
    );

    let qv_filtered = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        dispatch_query_vectors(
            &tight_api,
            &fixture.principal,
            serde_json::json!({
                "vectorBucketName": "bucket",
                "indexName": "idx",
                "topK": top_k,
                "queryVector": { "float32": query_vec },
                "filter": { "group": "even" },
                "returnDistance": true,
                "returnMetadata": true
            }),
        ),
    )
    .await
    .expect("QueryVectors filtered under tight limits must not deadlock");
    let qv_f_keys: Vec<String> = qv_filtered["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        qv_f_keys,
        expected_filtered
            .iter()
            .map(|h| h.key.clone())
            .collect::<Vec<_>>()
    );

    // 2. Unfiltered & filtered NativeApi::query (probe_vector_snapshots, outer permit held).
    for (filter, expected) in [
        (None, &expected_unfiltered),
        (Some(even_filter), &expected_filtered),
    ] {
        let resp = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            native.query(
                &fixture.principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "idx".into(),
                    },
                    mode: NativeQueryMode::Vector,
                    vector: Some(query_vec.clone()),
                    text_query: None,
                    top_k,
                    filter,
                    fusion: FusionStrategy::default(),
                    include_metadata: true,
                    include_vector: false,
                    include_text: false,
                },
            ),
        )
        .await
        .expect("NativeApi::query under tight limits must not deadlock")
        .expect("NativeApi::query must not return capacity error");
        assert_eq!(resp.hits.len(), expected.len());
        for (hit, exp) in resp.hits.iter().zip(expected.iter()) {
            assert_eq!(hit.key, exp.key);
            assert_eq!(
                hit.metadata.as_ref().unwrap(),
                &fixture.all_docs[&exp.key].document.metadata
            );
        }
    }
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn sharded_hybrid_preserves_shard_and_sequence_provenance() {
    use crate::api::native::{FacetBucket, NativeQueryOptions};
    use crate::catalog::Catalog;

    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mem = Arc::new(InMemory::new());
    let obj_store = Arc::new(CountingReadObjectStore::new(mem));
    let principal = Principal::local("tenant-hybrid-provenance".into()).unwrap();
    let keys = Arc::new(
        LocalKeyManager::new(
            principal.tenant().to_owned(),
            "kek-hybrid-prov".into(),
            SecretKey::new([11; 32]),
        )
        .unwrap(),
    );
    let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
    )));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let writer_engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 64,
        metric: Metric::Euclidean,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "hybrid-prov",
            &schema,
            Vec::new(),
            2,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let total_docs = s3v_index::MIN_RECORDS.max(256);

    // Seed shard 0: "shared-doc" at sequence 1 near origin; "s0-same-doc" for same-shard overlap.
    let w0 = writer_engine
        .claim_writer(&principal, &shards[0], "w-s0")
        .await
        .unwrap();
    for start in (0..total_docs).step_by(32) {
        let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
            .map(|row| {
                let mut vector = vec![0.0_f32; schema.dimension];
                let (key, text, tag) = match row {
                    0 => (
                        "shared-doc".to_owned(),
                        "shard0 shared body commonwords".to_owned(),
                        "from-shard-0",
                    ),
                    1 => {
                        vector[0] = 0.2;
                        (
                            "s0-same-doc".to_owned(),
                            "sameoverlap_unique shard0".to_owned(),
                            "same-shard-0",
                        )
                    }
                    2 => {
                        vector[0] = 100.0;
                        (
                            "s0-lex-top1".to_owned(),
                            "lextrunc_tok lextrunc_tok lextrunc_tok lextrunc_tok".to_owned(),
                            "s0-lex",
                        )
                    }
                    3 => {
                        vector[0] = 101.0;
                        (
                            "s0-lex-top2".to_owned(),
                            "lextrunc_tok lextrunc_tok lextrunc_tok".to_owned(),
                            "s0-lex",
                        )
                    }
                    4 => {
                        vector[1] = 10.0;
                        (
                            "trunc-diffseq".to_owned(),
                            "shard0 trunc body commonwords".to_owned(),
                            "from-shard-0",
                        )
                    }
                    _ => {
                        vector[0] = (row + 20) as f32;
                        (
                            format!("s0-bg-{row:04}"),
                            "background filler".to_owned(),
                            "bg-0",
                        )
                    }
                };
                Mutation::Upsert {
                    document: Document {
                        key,
                        vector,
                        text: Some(text),
                        metadata: BTreeMap::from([
                            ("tag".into(), serde_json::json!(tag)),
                            ("shard".into(), serde_json::json!(0)),
                            ("pad".into(), serde_json::json!("a".repeat(320))),
                        ]),
                    },
                }
            })
            .collect();
        writer_engine
            .apply(
                &principal,
                &shards[0],
                &w0,
                &format!("s0-{start}"),
                mutations,
            )
            .await
            .unwrap();
    }
    writer_engine
        .checkpoint(&principal, &shards[0], &w0, 0)
        .await
        .unwrap();

    // Seed shard 1: "shared-doc" at matching sequence 1 for cross-shard fusion overlap, plus
    // a later apply giving shard 1's "trunc-diffseq" a strictly higher sequence.
    let w1 = writer_engine
        .claim_writer(&principal, &shards[1], "w-s1")
        .await
        .unwrap();
    for start in (0..total_docs).step_by(32) {
        let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
            .map(|row| {
                let mut vector = vec![0.0_f32; schema.dimension];
                let (key, text, tag) = if row == 0 {
                    vector[0] = 50.0;
                    (
                        "shared-doc".to_owned(),
                        "lexwin_a lexwin_a lexwin_a".to_owned(),
                        "from-shard-1",
                    )
                } else if row == 1 {
                    vector[0] = 200.0;
                    (
                        "s1-lex-top1".to_owned(),
                        "lextrunc_tok lextrunc_tok lextrunc_tok lextrunc_tok".to_owned(),
                        "s1-lex",
                    )
                } else {
                    vector[0] = (row + 30) as f32;
                    (
                        format!("s1-bg-{row:04}"),
                        "background filler".to_owned(),
                        "bg-1",
                    )
                };
                Mutation::Upsert {
                    document: Document {
                        key,
                        vector,
                        text: Some(text),
                        metadata: BTreeMap::from([
                            ("tag".into(), serde_json::json!(tag)),
                            ("shard".into(), serde_json::json!(1)),
                            ("pad".into(), serde_json::json!("b".repeat(320))),
                        ]),
                    },
                }
            })
            .collect();
        writer_engine
            .apply(
                &principal,
                &shards[1],
                &w1,
                &format!("s1-{start}"),
                mutations,
            )
            .await
            .unwrap();
    }
    let mut s1_trunc_vec = vec![0.0_f32; schema.dimension];
    s1_trunc_vec[0] = 50.0;
    let s1_shared_tok = writer_engine
        .apply(
            &principal,
            &shards[1],
            &w1,
            "s1-trunc-higher-seq",
            vec![Mutation::Upsert {
                document: Document {
                    key: "trunc-diffseq".to_owned(),
                    vector: s1_trunc_vec,
                    text: Some("lextrunc_tok".to_owned()),
                    metadata: BTreeMap::from([
                        ("tag".into(), serde_json::json!("from-shard-1")),
                        ("shard".into(), serde_json::json!(1)),
                        ("pad".into(), serde_json::json!("f".repeat(320))),
                    ]),
                },
            }],
        )
        .await
        .unwrap();
    assert!(s1_shared_tok.last_sequence > 1);
    writer_engine
        .checkpoint(&principal, &shards[1], &w1, 0)
        .await
        .unwrap();
    assert!(blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024);

    let fixture = ShardedColdFixture {
        metadata,
        catalog,
        obj_store,
        _blobs: blobs,
        keys,
        principal: principal.clone(),
        schema: schema.clone(),
        _record: record,
        shards: shards.clone(),
        writers: Vec::new(),
        all_docs: BTreeMap::new(),
    };

    // (a) Overlapping vector (shard 0) + lexical (shard 1, higher sequence) winner:
    // fused hit for "shared-doc" must retain shard 0's distance, vector, metadata, text, and facets.
    let overlap_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let overlap_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(overlap_codec),
    )));
    let (_, overlap_api) = build_cold_reader_api_with_store(
        &fixture,
        overlap_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    let overlap_native = NativeApi::new(overlap_api);
    let overlap_resp = overlap_native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "hybrid-prov".into(),
                },
                mode: NativeQueryMode::Hybrid,
                vector: Some(vec![0.0_f32; schema.dimension]),
                text_query: Some("lexwin_a".into()),
                top_k: 2,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
            NativeQueryOptions {
                text_fields: None,
                consistency: ReadConsistency::Strong,
                facets: vec!["tag".into()],
                explain: false,
            },
        )
        .await
        .unwrap();
    let shared_a = overlap_resp
        .hits
        .iter()
        .find(|h| h.key == "shared-doc")
        .expect("shared-doc must appear in overlap hybrid result");
    assert_eq!(shared_a.vector_rank, Some(1));
    assert_eq!(shared_a.lexical_rank, Some(1));
    assert!(shared_a.distance.unwrap().abs() < 1e-5);
    assert!(shared_a.vector.as_ref().unwrap()[0].abs() < 1e-5);
    assert_eq!(
        shared_a.metadata.as_ref().unwrap().get("tag"),
        Some(&serde_json::json!("from-shard-0"))
    );
    assert_eq!(
        shared_a.text.as_deref(),
        Some("shard0 shared body commonwords")
    );
    assert_eq!(
        overlap_resp.facets.get("tag"),
        Some(&vec![
            FacetBucket {
                value: serde_json::json!("from-shard-0"),
                count: 1,
            },
            FacetBucket {
                value: serde_json::json!("same-shard-0"),
                count: 1,
            },
        ])
    );

    // (b) Shard 1 lexical candidate "trunc-diffseq" (strictly higher sequence) is returned by
    // shard 1's local lexical search but truncated out of global lexical top_k=2; shard 0 wins vector rank 1.
    // Stage B must materialize shard 0's document (never shard 1's lex_docs!).
    let mut trunc_qvec = vec![0.0_f32; schema.dimension];
    trunc_qvec[1] = 10.0;
    let trunc_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let trunc_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(trunc_codec),
    )));
    let (_, trunc_api) = build_cold_reader_api_with_store(
        &fixture,
        trunc_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    let trunc_native = NativeApi::new(trunc_api);
    let trunc_resp = trunc_native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "hybrid-prov".into(),
                },
                mode: NativeQueryMode::Hybrid,
                vector: Some(trunc_qvec),
                text_query: Some("lextrunc_tok".into()),
                top_k: 2,
                filter: None,
                fusion: FusionStrategy::Linear { alpha: 0.9 },
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
            NativeQueryOptions {
                text_fields: None,
                consistency: ReadConsistency::Strong,
                facets: vec!["tag".into()],
                explain: false,
            },
        )
        .await
        .unwrap();
    let shared_b = trunc_resp
        .hits
        .iter()
        .find(|h| h.key == "trunc-diffseq")
        .expect("trunc-diffseq must win fused top_k via vector branch");
    assert_eq!(shared_b.vector_rank, Some(1));
    assert_eq!(shared_b.lexical_rank, None);
    assert!(shared_b.distance.unwrap().abs() < 1e-5);
    assert!((shared_b.vector.as_ref().unwrap()[1] - 10.0).abs() < 1e-5);
    assert_eq!(
        shared_b.metadata.as_ref().unwrap().get("tag"),
        Some(&serde_json::json!("from-shard-0"))
    );
    assert_eq!(
        shared_b.text.as_deref(),
        Some("shard0 trunc body commonwords")
    );
    let tag_facets_b = trunc_resp.facets.get("tag").unwrap();
    assert!(
        tag_facets_b
            .iter()
            .any(|b| b.value == serde_json::json!("from-shard-0") && b.count == 1)
    );
    assert!(
        !tag_facets_b
            .iter()
            .any(|b| b.value == serde_json::json!("from-shard-1"))
    );
    let s0_touches_b = trunc_blobs
        .rerank_range_keys
        .lock()
        .unwrap()
        .iter()
        .filter(|k| k.contains(&shards[0].index))
        .count();
    assert!(
        s0_touches_b > 1,
        "shard 0 must undergo Stage B when shard 1 lexical hit was truncated"
    );

    // (c) Same-shard, same-sequence overlap reuses lexical doc with zero Stage B reads.
    let mut same_qvec = vec![0.0_f32; schema.dimension];
    same_qvec[0] = 0.2;
    let skip_same_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let skip_same_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_same_codec),
    )));
    let (_, skip_same_api) = build_cold_reader_api_with_store(
        &fixture,
        skip_same_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    let skip_same_native = NativeApi::new(skip_same_api);
    let _ = skip_same_native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "hybrid-prov".into(),
                },
                mode: NativeQueryMode::Hybrid,
                vector: Some(same_qvec.clone()),
                text_query: Some("sameoverlap_unique".into()),
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            NativeQueryOptions::default(),
        )
        .await
        .unwrap();

    let reuse_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reuse_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reuse_codec),
    )));
    let (_, reuse_api) = build_cold_reader_api_with_store(
        &fixture,
        reuse_blobs.clone(),
        EngineLimits::default(),
        24,
    );
    let reuse_native = NativeApi::new(reuse_api);
    let reuse_resp = reuse_native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "hybrid-prov".into(),
                },
                mode: NativeQueryMode::Hybrid,
                vector: Some(same_qvec),
                text_query: Some("sameoverlap_unique".into()),
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
            NativeQueryOptions {
                text_fields: None,
                consistency: ReadConsistency::Strong,
                facets: vec!["tag".into()],
                explain: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(reuse_resp.hits.len(), 1);
    let same_hit = &reuse_resp.hits[0];
    assert_eq!(same_hit.key, "s0-same-doc");
    assert_eq!(same_hit.vector_rank, Some(1));
    assert_eq!(same_hit.lexical_rank, Some(1));
    assert!((same_hit.vector.as_ref().unwrap()[0] - 0.2).abs() < 1e-5);
    assert_eq!(
        same_hit.metadata.as_ref().unwrap().get("tag"),
        Some(&serde_json::json!("same-shard-0"))
    );
    assert_eq!(same_hit.text.as_deref(), Some("sameoverlap_unique shard0"));
    assert_eq!(
        reuse_resp.facets.get("tag"),
        Some(&vec![FacetBucket {
            value: serde_json::json!("same-shard-0"),
            count: 1,
        }])
    );
    assert_eq!(
        reuse_blobs.rerank_totals(),
        skip_same_blobs.rerank_totals(),
        "same-shard same-sequence hybrid hit must reuse lexical doc with zero Stage B reads"
    );
}

#[tokio::test]
async fn sharded_incremental_wave_pruning_bounds_unproven_ready_workspace() {
    use crate::catalog::Catalog;

    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mem = Arc::new(InMemory::new());
    let obj_store = Arc::new(CountingReadObjectStore::new(mem));
    let principal = Principal::local("tenant-wave-prune-budget".into()).unwrap();
    let keys = Arc::new(
        LocalKeyManager::new(
            principal.tenant().to_owned(),
            "kek-wave-prune".into(),
            SecretKey::new([13; 32]),
        )
        .unwrap(),
    );
    let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
    )));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let writer_engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(8), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 64,
        metric: Metric::Euclidean,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let shard_count = 10usize;
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "wave-prune-idx",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let total_docs = s3v_index::MIN_RECORDS.max(256);
    let big_text = "t".repeat(56 * 1024);
    let big_nine_text = format!("shard_nine_lex {}", "t".repeat(55 * 1024));
    let big_pad = "p".repeat(12 * 1024);

    for (s, id) in shards.iter().enumerate() {
        let w = writer_engine
            .claim_writer(&principal, id, "w-wave")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(32) {
            let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; schema.dimension];
                    vector[0] = if row == 0 {
                        0.05 * (s as f32 + 1.0)
                    } else {
                        (row + 10) as f32
                    };
                    let (tag, text, pad) = if row == 0 {
                        let body = if s == 9 {
                            big_nine_text.clone()
                        } else {
                            big_text.clone()
                        };
                        ("keep", Some(body), big_pad.clone())
                    } else {
                        ("drop", None, String::new())
                    };
                    let mut meta_map = BTreeMap::from([
                        ("tag".into(), serde_json::json!(tag)),
                        (
                            "n".into(),
                            serde_json::json!(if row == 0 { 10 } else { row }),
                        ),
                        ("shard".into(), serde_json::json!(s)),
                    ]);
                    if !pad.is_empty() {
                        meta_map.insert("pad".into(), serde_json::json!(pad));
                    }
                    Mutation::Upsert {
                        document: Document {
                            key: format!("s{s}-doc-{row:04}"),
                            vector,
                            text,
                            metadata: meta_map,
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(&principal, id, &w, &format!("wp-{s}-{start}"), mutations)
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, id, &w, 0)
            .await
            .unwrap();
    }

    let fixture = ShardedColdFixture {
        metadata,
        catalog,
        obj_store,
        _blobs: blobs,
        keys,
        principal: principal.clone(),
        schema: schema.clone(),
        _record: record.clone(),
        shards,
        writers: Vec::new(),
        all_docs: BTreeMap::new(),
    };

    let build_tight_api = |workspace_bytes: u64| {
        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let tight_limits = EngineLimits {
            operations: 1,
            cpu_tasks: 1,
            background_operations: 1,
        };
        let engine = Arc::new(
            Engine::with_limits(fixture.metadata.clone(), reader_blobs, tight_limits)
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(8), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_compact_workspace_budget(workspace_bytes)
                .unwrap(),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                fixture.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "wave-prune-reader".into(),
                },
            )
            .unwrap(),
        );
        (engine, api)
    };

    let query_vec = vec![0.0_f32; schema.dimension];
    let unresolved_filter = Filter::And {
        filters: vec![
            Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("keep"),
            },
            Filter::NumericEq {
                field: "n".into(),
                value: serde_json::Number::from(10),
            },
        ],
    };

    // 1. Narrow waves (1 shard/wave across 10 shards) succeed for top_k=3 when
    // surviving 3 Ready docs (~207 KiB) + 1 active wave (~220 KiB transient) fit inside 520 KiB,
    // whereas unpruned accumulation across all 10 waves (~690 KiB retained alone) would exceed it.
    let (shards_engine, shards_api) = build_tight_api(520 * 1024);
    let mut stage = VectorReadStage::default();
    let (shard_hits, shard_docs, _) = query_vectors_sharded(
        &shards_api,
        &principal,
        &record,
        &query_vec,
        3,
        Some(&unresolved_filter),
        None,
        &mut stage,
    )
    .await
    .expect("multi-wave probe_vector_shards must succeed with incremental pruning");
    let shard_keys: Vec<&str> = shard_hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(
        shard_keys,
        vec!["s0-doc-0000", "s1-doc-0000", "s2-doc-0000"]
    );
    assert!(shard_docs.contains_key("s0-doc-0000"));
    assert_eq!(
        shards_engine.compact_workspace_budget().reserved_bytes(),
        0,
        "workspace reservations must return to zero after probe_vector_shards completion"
    );

    let (snap_engine, snap_api) = build_tight_api(520 * 1024);
    let snap_native = NativeApi::new(snap_api);
    let snap_resp = snap_native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "wave-prune-idx".into(),
                },
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec.clone()),
                text_query: None,
                top_k: 3,
                filter: Some(unresolved_filter.clone()),
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .expect("multi-wave probe_vector_snapshots must succeed with incremental pruning");
    let snap_keys: Vec<&str> = snap_resp.hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(snap_keys, vec!["s0-doc-0000", "s1-doc-0000", "s2-doc-0000"]);
    assert!(snap_resp.hits.iter().all(|h| h.metadata.is_some()));
    assert!(snap_resp.hits.iter().all(|h| h.text.is_some()));
    assert_eq!(
        snap_engine.compact_workspace_budget().reserved_bytes(),
        0,
        "workspace reservations must return to zero after probe_vector_snapshots completion"
    );

    // 2. Tightening the workspace below surviving retained Ready docs + active wave (280 KiB)
    // allows Wave 0 (~220 KiB) but fails cleanly with Error::Capacity once retained Ready docs
    // accumulate across waves, leaking zero reserved bytes.
    let (cap_shards_engine, cap_shards_api) = build_tight_api(280 * 1024);
    let mut cap_stage = VectorReadStage::default();
    let cap_shards_err = query_vectors_sharded(
        &cap_shards_api,
        &principal,
        &record,
        &query_vec,
        3,
        Some(&unresolved_filter),
        None,
        &mut cap_stage,
    )
    .await
    .expect_err("tight workspace below surviving Ready docs must fail probe_vector_shards");
    assert!(
        matches!(cap_shards_err, Error::Capacity(_)),
        "expected Error::Capacity, got {cap_shards_err:?}"
    );
    assert_eq!(
        cap_shards_engine
            .compact_workspace_budget()
            .reserved_bytes(),
        0
    );

    let (cap_snap_engine, cap_snap_api) = build_tight_api(280 * 1024);
    let cap_snap_native = NativeApi::new(cap_snap_api);
    let cap_snap_err = cap_snap_native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "wave-prune-idx".into(),
                },
                mode: NativeQueryMode::Vector,
                vector: Some(query_vec.clone()),
                text_query: None,
                top_k: 3,
                filter: Some(unresolved_filter.clone()),
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .expect_err("tight workspace below surviving Ready docs must fail probe_vector_snapshots");
    assert!(
        matches!(cap_snap_err, Error::Capacity(_)),
        "expected Error::Capacity, got {cap_snap_err:?}"
    );
    assert_eq!(
        cap_snap_engine.compact_workspace_budget().reserved_bytes(),
        0
    );

    #[cfg(feature = "lexical-search")]
    {
        let (hyb_engine, hyb_api) = build_tight_api(520 * 1024);
        let hyb_native = NativeApi::new(hyb_api);
        let hyb_resp = hyb_native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "wave-prune-idx".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(query_vec.clone()),
                    text_query: Some("shard_nine_lex".into()),
                    top_k: 3,
                    filter: Some(unresolved_filter.clone()),
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .expect("hybrid scatter must succeed with incremental wave pruning");
        assert_eq!(hyb_resp.hits.len(), 3);
        assert!(hyb_resp.hits.iter().all(|h| h.metadata.is_some()));
        assert!(hyb_resp.hits.iter().all(|h| h.text.is_some()));
        assert_eq!(hyb_engine.compact_workspace_budget().reserved_bytes(), 0);

        let (cap_hyb_engine, cap_hyb_api) = build_tight_api(280 * 1024);
        let cap_hyb_native = NativeApi::new(cap_hyb_api);
        let cap_hyb_err = cap_hyb_native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "wave-prune-idx".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(query_vec),
                    text_query: Some("shard_nine_lex".into()),
                    top_k: 3,
                    filter: Some(unresolved_filter),
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .expect_err("tight workspace below surviving Ready docs must fail hybrid");
        assert!(
            matches!(cap_hyb_err, Error::Capacity(_)),
            "expected Error::Capacity, got {cap_hyb_err:?}"
        );
        assert_eq!(
            cap_hyb_engine.compact_workspace_budget().reserved_bytes(),
            0
        );
    }
    #[cfg(not(feature = "lexical-search"))]
    let _ = (query_vec, unresolved_filter);
}

#[tokio::test]
async fn sharded_stage_b_shared_page_budget_bounds_concurrent_page_reads() {
    let shard_count = 16usize;
    let top_k = 32usize;
    let fixture =
        setup_cold_encrypted_sharded_fixture("tenant-stage-b-page-budget", shard_count, 32).await;
    let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
    )));
    let limits = EngineLimits {
        operations: 64,
        cpu_tasks: 16,
        background_operations: 4,
    };
    let (engine, api) =
        build_cold_reader_api_with_store(&fixture, Arc::clone(&reader_blobs), limits, 32);
    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 1.0;

    let body = dispatch_query_vectors(
        &api,
        &fixture.principal,
        serde_json::json!({
            "vectorBucketName": "bucket",
            "indexName": "idx",
            "queryVector": { "float32": query_vec },
            "topK": top_k,
            "returnDistance": true,
            "returnMetadata": true
        }),
    )
    .await;
    let vectors = body["vectors"].as_array().unwrap();
    assert_eq!(vectors.len(), top_k);
    assert!(
        (1..=STAGE_B_SHARED_PAGE_BUDGET)
            .contains(&reader_blobs.stage_b_max_inflight.load(Ordering::SeqCst)),
        "Stage B inflight out of expected [1, {STAGE_B_SHARED_PAGE_BUDGET}] range"
    );

    let metrics_text = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
    assert!(
        metrics_text
            .contains("s3search_sharded_stage_duration_seconds_count{stage=\"stage_b_merge\"} 1")
    );
    let stage_b_pages_val: u64 = metrics_text
        .lines()
        .find_map(|line| {
            line.strip_prefix("s3search_sharded_fanout_shards_total{kind=\"stage_b_pages\"} ")
                .and_then(|v| v.trim().parse::<u64>().ok())
        })
        .expect("stage_b_pages counter exported");
    assert!(stage_b_pages_val > 0, "expected positive stage_b_pages");
    assert!(
        metrics_text
            .contains("s3search_sharded_stage_duration_seconds_count{stage=\"wave_quorum_gap\"}")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sharded_bounded_wave_overlap_dispatches_next_wave_while_straggler_gated() {
    let shard_count = 8usize;
    let top_k = 3usize;
    let fixture =
        setup_cold_encrypted_sharded_fixture("tenant-overlap-gate", shard_count, 24).await;
    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 0.01;

    for overlap_enabled in [false, true] {
        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 4,
            cpu_tasks: 8,
            background_operations: 2,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let engine = Arc::new(
            Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_bounded_wave_overlap(overlap_enabled),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                fixture.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "overlap-test".into(),
                },
            )
            .unwrap(),
        );

        // Gate shard 0 in wave 0 and watch wave 1 shards (4..8).
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
        *reader_blobs.wave_watch_prefixes.lock().unwrap() = fixture.shards[4..]
            .iter()
            .map(|id| id.index.clone())
            .collect();

        let gate_entered = reader_blobs.range_gate_entered.notified();
        let wave1_hit = reader_blobs.wave_watch_hit.notified();
        tokio::pin!(gate_entered);
        tokio::pin!(wave1_hit);
        gate_entered.as_mut().enable();
        wave1_hit.as_mut().enable();

        let api_clone = Arc::clone(&api);
        let principal = fixture.principal.clone();
        let qvec = query_vec.clone();
        let query_task = tokio::spawn(async move {
            dispatch_query_vectors(
                &api_clone,
                &principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "queryVector": { "float32": qvec },
                    "topK": top_k,
                    "returnDistance": true,
                    "returnMetadata": true
                }),
            )
            .await
        });

        tokio::time::timeout(std::time::Duration::from_secs(5), gate_entered)
            .await
            .expect("wave 0 gated shard must reach range read");

        if overlap_enabled {
            tokio::time::timeout(std::time::Duration::from_secs(5), wave1_hit)
                .await
                .expect("wave 1 must dispatch while wave 0 straggler is gated");
        } else {
            assert!(
                tokio::time::timeout(std::time::Duration::from_millis(80), wave1_hit)
                    .await
                    .is_err(),
                "wave 1 must wait for wave 0 when bounded overlap is disabled"
            );
        }

        reader_blobs.release_and_clear_range_gate();
        let body = tokio::time::timeout(std::time::Duration::from_secs(5), query_task)
            .await
            .expect("query finishes after releasing gate")
            .unwrap();
        let vectors = body["vectors"].as_array().unwrap();
        assert_eq!(vectors.len(), top_k);
        assert_eq!(vectors[0]["key"].as_str().unwrap(), "s0-doc-0000");

        let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        let overlap_events: u64 = prom
            .lines()
            .find_map(|line| {
                line.strip_prefix("s3search_sharded_stage_events_total{stage=\"wave_overlap\"} ")
                    .and_then(|v| v.trim().parse::<u64>().ok())
            })
            .unwrap_or(0);
        if overlap_enabled {
            assert!(overlap_events > 0);
        } else {
            assert_eq!(overlap_events, 0);
        }
    }
}

fn stage_event_count(prom: &str, stage: &str) -> u64 {
    let prefix = format!("s3search_sharded_stage_events_total{{stage=\"{stage}\"}} ");
    prom.lines()
        .find_map(|line| {
            line.strip_prefix(&prefix)
                .and_then(|v| v.trim().parse::<u64>().ok())
        })
        .unwrap_or(0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn work_stealing_completes_remaining_shards_while_earlier_shard_gated_and_preserves_results()
{
    let shard_count = 8usize;
    let top_k = 3usize;
    let fixture = setup_cold_encrypted_sharded_fixture("tenant-work-steal", shard_count, 24).await;
    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 0.01;

    let build_api = || {
        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 4,
            cpu_tasks: 8,
            background_operations: 2,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let engine = Arc::new(
            Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_bounded_wave_overlap(true),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                fixture.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "work-steal-test".into(),
                },
            )
            .unwrap(),
        );
        (engine, api, reader_blobs)
    };

    // Baseline without fault injection.
    let (_, baseline_api, _) = build_api();
    let baseline = dispatch_query_vectors(
        &baseline_api,
        &fixture.principal,
        serde_json::json!({
            "vectorBucketName": "bucket",
            "indexName": "idx",
            "queryVector": { "float32": query_vec },
            "topK": top_k,
            "returnDistance": true,
            "returnMetadata": true
        }),
    )
    .await;

    // Gate shard 0 and watch the last shard (index 7): worker slots must steal shard 7
    // before shard 0 unblocks.
    let (engine, api, reader_blobs) = build_api();
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
    *reader_blobs.wave_watch_prefixes.lock().unwrap() = vec![fixture.shards[7].index.clone()];

    let gate_entered = reader_blobs.range_gate_entered.notified();
    let tail_shard_hit = reader_blobs.wave_watch_hit.notified();
    tokio::pin!(gate_entered);
    tokio::pin!(tail_shard_hit);
    gate_entered.as_mut().enable();
    tail_shard_hit.as_mut().enable();

    let api_clone = Arc::clone(&api);
    let principal = fixture.principal.clone();
    let qvec = query_vec.clone();
    let query_task = tokio::spawn(async move {
        dispatch_query_vectors(
            &api_clone,
            &principal,
            serde_json::json!({
                "vectorBucketName": "bucket",
                "indexName": "idx",
                "queryVector": { "float32": qvec },
                "topK": top_k,
                "returnDistance": true,
                "returnMetadata": true
            }),
        )
        .await
    });

    tokio::time::timeout(std::time::Duration::from_secs(5), gate_entered)
        .await
        .expect("gated shard 0 must enter range read");
    tokio::time::timeout(std::time::Duration::from_secs(5), tail_shard_hit)
        .await
        .expect("work-stealing workers must pull tail shard 7 while shard 0 is gated");

    reader_blobs.release_and_clear_range_gate();
    let stolen_body = tokio::time::timeout(std::time::Duration::from_secs(5), query_task)
        .await
        .expect("query completes after gate release")
        .unwrap();
    assert_eq!(stolen_body["vectors"], baseline["vectors"]);

    let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
    assert!(
        stage_event_count(&prom, "work_steal") > 0,
        "expected work_steal counter > 0: {prom}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn snapshot_pinned_eventual_hedge_cuts_straggler_and_cancels_loser_and_charges_work() {
    use crate::admission::{AdmissionClock, AdmissionConfig, LocalAdmission};
    use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
    use crate::catalog::Catalog;
    use crate::policy::{
        AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
    };

    struct FixedZeroClock;
    impl AdmissionClock for FixedZeroClock {
        fn now(&self) -> Duration {
            Duration::ZERO
        }
    }

    let shard_count = 4usize;
    let top_k = 3usize;
    let fixture = setup_cold_encrypted_sharded_fixture("tenant-hedge-win", shard_count, 24).await;
    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 0.01;

    let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
    )));
    let limits = EngineLimits {
        operations: 8,
        cpu_tasks: 8,
        background_operations: 2,
    };
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let policy = Arc::new(
        StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_hedge_delay: Duration::from_millis(20),
            max_hedge_delay: Duration::from_millis(40),
            ewma_multiplier_bps: 20_000,
            ewma_half_life_ms: 2_000,
            max_hedges_per_request: 1,
            max_global_inflight_hedges: 4,
            max_queue_delay: Duration::from_millis(5),
            min_headroom_pct: 50,
        })
        .with_test_allowed_shard(fixture.shards[0].index.clone()),
    );
    let build_engine = |with_policy: bool| {
        let mut eng = Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
        if with_policy {
            eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
        }
        Arc::new(eng)
    };
    let engine = build_engine(false);

    let record = fixture
        .catalog
        .get_index(fixture.principal.tenant(), "bucket", "idx")
        .await
        .unwrap();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 5_000,
    };
    let (snapshots, _) =
        select_sharded_query_snapshots(&engine, &fixture.principal, &record, eventual)
            .await
            .unwrap();
    let targets: Vec<(IndexId, Snapshot)> = record
        .effective_shards()
        .iter()
        .cloned()
        .zip(snapshots)
        .collect();

    // Ungated baseline.
    let mut base_deferred = Vec::new();
    let base_budget = new_request_hedge_budget(&engine, eventual);
    let baseline = probe_vector_snapshots(
        &engine,
        targets.clone(),
        &query_vec,
        top_k,
        None,
        eventual,
        vector_read_deadline(),
        &mut base_deferred,
        &base_budget,
    )
    .await
    .unwrap();
    let hedged_engine = build_engine(true);

    // Setup AdmissionPermit to confirm both primary + hedge attempts are charged.
    let proc_id = uuid::Uuid::new_v4().to_string();
    let admission = LocalAdmission::new(
        AdmissionConfig {
            cell: "hedge_cell".into(),
            process: proc_id.clone(),
            tenants: vec![fixture.principal.tenant().to_owned()],
            tenant_foreground_concurrency: 4,
            tenant_maintenance_concurrency: 1,
            refresh_concurrency: 2,
            clock_uncertainty: Duration::from_secs(1),
        },
        Arc::new(FixedZeroClock),
    )
    .unwrap();
    let attempt = admission
        .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
        .unwrap();
    let mut pol_limits = Limits::development();
    pol_limits.max_concurrency = 4;
    pol_limits.budgets[BudgetClass::Query.index()].burst = 20;
    pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 20;
    admission
        .install(
            &attempt,
            AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: fixture.principal.tenant().to_owned(),
                cell: "hedge_cell".into(),
                process: proc_id,
                budget: BudgetClass::Query,
                epoch: 1,
                policy_revision: 1,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: 20,
                concurrency: 4,
                policy: EffectivePolicy {
                    tenant: fixture.principal.tenant().to_owned(),
                    revision: 1,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits: pol_limits,
                    revoked_access_keys: vec![],
                    effective_by_ms: 30_000,
                },
            },
        )
        .unwrap();
    let permit = admission
        .admit_estimated(fixture.principal.tenant(), None, BudgetClass::Query, 2)
        .unwrap();

    reader_blobs
        .range_gate_primary_only
        .store(true, Ordering::SeqCst);
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

    let mut hedged_deferred = Vec::new();
    let hedged_budget = new_request_hedge_budget(&hedged_engine, eventual);
    let hedged = tokio::time::timeout(
        Duration::from_secs(3),
        crate::api::ACTIVE_WORK_ACCOUNTING.scope(
            permit.work_handle(),
            probe_vector_snapshots(
                &hedged_engine,
                targets,
                &query_vec,
                top_k,
                None,
                eventual,
                vector_read_deadline(),
                &mut hedged_deferred,
                &hedged_budget,
            ),
        ),
    )
    .await
    .expect("hedged read must finish before gated primary releases")
    .unwrap();

    // Release any waiter and check metrics, results, accounting, and clean loser cancellation.
    reader_blobs.release_and_clear_range_gate();
    assert_eq!(hedged.payloads.len(), baseline.payloads.len());
    for (h, b) in hedged.payloads.iter().zip(baseline.payloads.iter()) {
        assert_eq!(h.search_hit().key, b.search_hit().key);
    }

    let summary = permit.reconcile_actual(2);
    // 2 base + 1 duplicate hedge attempt = 3 units total charged.
    assert_eq!(summary.effective_actual_units, 3);
    assert_eq!(summary.overrun_debited_units, 1);

    let prom = String::from_utf8(hedged_engine.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
    assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
    assert_eq!(stage_event_count(&prom, "hedge_suppressed_pressure"), 0);

    // Cancelled loser released all engine permits cleanly.
    drop(hedged_deferred);
    drop(base_deferred);
    let pressure = hedged_engine.wave_pressure();
    assert_eq!(pressure.operation_headroom, pressure.max_operations);
    assert_eq!(pressure.cpu_headroom, pressure.cpu_tasks);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn straggler_hedging_suppressed_under_pressure_and_strong_reads_never_hedge() {
    use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
    use crate::catalog::Catalog;

    let shard_count = 4usize;
    let top_k = 3usize;
    let fixture = setup_cold_encrypted_sharded_fixture("tenant-hedge-gates", shard_count, 24).await;
    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 0.01;

    let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
    )));
    let limits = EngineLimits {
        operations: 8,
        cpu_tasks: 8,
        background_operations: 2,
    };
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let policy = Arc::new(
        StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_hedge_delay: Duration::from_millis(5),
            max_hedge_delay: Duration::from_millis(10),
            ewma_multiplier_bps: 20_000,
            ewma_half_life_ms: 2_000,
            max_hedges_per_request: 2,
            max_global_inflight_hedges: 4,
            max_queue_delay: Duration::from_millis(5),
            min_headroom_pct: 50,
        })
        .with_test_allowed_shard(fixture.shards[0].index.clone()),
    );
    let engine = Arc::new(
        Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
            .with_straggler_hedge_policy(Arc::clone(&policy)),
    );

    let record = fixture
        .catalog
        .get_index(fixture.principal.tenant(), "bucket", "idx")
        .await
        .unwrap();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 5_000,
    };
    let (ev_snaps, _) =
        select_sharded_query_snapshots(&engine, &fixture.principal, &record, eventual)
            .await
            .unwrap();
    let ev_targets: Vec<(IndexId, Snapshot)> = record
        .effective_shards()
        .iter()
        .cloned()
        .zip(ev_snaps)
        .collect();

    // 1. Pressure suppression: hold 5/8 operation permits (< 50% headroom).
    let held_ops: Vec<_> = (0..5).map(|_| engine.admit_operation().unwrap()).collect();
    reader_blobs
        .range_gate_primary_only
        .store(true, Ordering::SeqCst);
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
    let gate_entered = reader_blobs.range_gate_entered.notified();
    tokio::pin!(gate_entered);
    gate_entered.as_mut().enable();

    let eng1 = Arc::clone(&engine);
    let qv1 = query_vec.clone();
    let task_pressure = tokio::spawn(async move {
        let mut def = Vec::new();
        let budget = new_request_hedge_budget(&eng1, eventual);
        probe_vector_snapshots(
            &eng1,
            ev_targets,
            &qv1,
            top_k,
            None,
            eventual,
            vector_read_deadline(),
            &mut def,
            &budget,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), gate_entered)
        .await
        .unwrap();
    let pressure_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let prom_mid = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        if stage_event_count(&prom_mid, "hedge_suppressed_pressure") >= 1 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < pressure_deadline,
            "timed out waiting for hedge_suppressed_pressure >= 1: {prom_mid}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        !task_pressure.is_finished(),
        "under pressure, hedge must not launch to bypass gate"
    );
    reader_blobs.release_and_clear_range_gate();
    let res_pressure = task_pressure.await.unwrap().unwrap();
    assert_eq!(res_pressure.payloads.len(), top_k);
    drop(held_ops);

    let prom_after_pressure =
        String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(stage_event_count(&prom_after_pressure, "hedge_launched"), 0);
    assert!(
        stage_event_count(&prom_after_pressure, "hedge_suppressed_pressure") >= 1,
        "expected hedge_suppressed_pressure >= 1: {prom_after_pressure}"
    );

    // 2. Strong reads NEVER hedge even with healthy pressure and gated straggler.
    let (strong_snaps, _) = select_sharded_query_snapshots(
        &engine,
        &fixture.principal,
        &record,
        ReadConsistency::Strong,
    )
    .await
    .unwrap();
    let strong_targets: Vec<(IndexId, Snapshot)> = record
        .effective_shards()
        .iter()
        .cloned()
        .zip(strong_snaps)
        .collect();
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
    let gate_entered2 = reader_blobs.range_gate_entered.notified();
    tokio::pin!(gate_entered2);
    gate_entered2.as_mut().enable();

    let eng2 = Arc::clone(&engine);
    let qv2 = query_vec.clone();
    let task_strong = tokio::spawn(async move {
        let mut def = Vec::new();
        let budget = new_request_hedge_budget(&eng2, ReadConsistency::Strong);
        probe_vector_snapshots(
            &eng2,
            strong_targets,
            &qv2,
            top_k,
            None,
            ReadConsistency::Strong,
            vector_read_deadline(),
            &mut def,
            &budget,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), gate_entered2)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        !task_strong.is_finished(),
        "Strong read must never hedge past gate"
    );
    reader_blobs.release_and_clear_range_gate();
    let res_strong = task_strong.await.unwrap().unwrap();
    assert_eq!(res_strong.payloads.len(), top_k);

    // 3. Mutable absence probe / non-snapshot-pinned gate check: never eligible to hedge.
    assert!(!StragglerHedgePolicy::can_hedge_read(
        ReadConsistency::Strong,
        true
    ));
    assert!(!StragglerHedgePolicy::can_hedge_read(eventual, false));

    let prom_final = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(stage_event_count(&prom_final, "hedge_launched"), 0);
    assert_eq!(stage_event_count(&prom_final, "hedge_won"), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h1_bounded_replenishing_scheduler_completes_hundreds_of_shards_while_shard_zero_gated() {
    use crate::catalog::Catalog;

    let shard_count = 4usize;
    let total_probed = 200usize;
    let top_k = 3usize;
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let keys = Arc::new(
        LocalKeyManager::new(
            "tenant-h1-bounded".into(),
            "kek-h1".into(),
            SecretKey::new([9; 32]),
        )
        .unwrap(),
    );
    let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let blobs = Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
    let principal = Principal::local("tenant-h1-bounded".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();

    let dim = 16usize;
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: dim,
        metric: Metric::Euclidean,
    };
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let writer_engine = Engine::with_limits(
        metadata.clone(),
        blobs,
        EngineLimits {
            operations: 8,
            cpu_tasks: 4,
            background_operations: 2,
        },
    )
    .unwrap()
    .with_vector_only_checkpoints(true)
    .with_hierarchical_ivf(hier_opts)
    .unwrap()
    .with_rabitq_compact_candidates(Some(16), true)
    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "h1-idx",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let total_docs = s3v_index::MIN_RECORDS.max(256);
    let big_text = "t".repeat(20 * 1024);
    for (s, id) in shards.iter().enumerate() {
        let w = writer_engine
            .claim_writer(&principal, id, "w-h1")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(32) {
            let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; dim];
                    vector[0] = if row == 0 {
                        0.05 * (s as f32 + 1.0)
                    } else {
                        (row + 10) as f32
                    };
                    let (tag, text) = if row == 0 {
                        ("keep", Some(big_text.clone()))
                    } else {
                        ("drop", None)
                    };
                    Mutation::Upsert {
                        document: Document {
                            key: format!("s{s}-doc-{row:04}"),
                            vector,
                            text,
                            metadata: BTreeMap::from([
                                ("tag".into(), serde_json::json!(tag)),
                                (
                                    "n".into(),
                                    serde_json::json!(if row == 0 { 10 } else { row }),
                                ),
                            ]),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(&principal, id, &w, &format!("h1-{s}-{start}"), mutations)
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, id, &w, 0)
            .await
            .unwrap();
    }

    let codec = Arc::new(EnvelopeCodec::new(keys));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(obj_store).with_encryption(codec),
    )));
    let workspace_limit = 1024 * 1024_u64;
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            reader_blobs.clone(),
            EngineLimits {
                operations: 4,
                cpu_tasks: 4,
                background_operations: 1,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_centroid_probes(4)
        .with_rabitq_compact_candidates(Some(16), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
        .with_compact_workspace_budget(workspace_limit)
        .unwrap()
        .with_bounded_wave_overlap(true),
    );

    let (snaps, _) = select_sharded_query_snapshots(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
    )
    .await
    .unwrap();
    let targets: Vec<(IndexId, Snapshot)> = (0..total_probed)
        .map(|i| {
            let idx = i % shard_count;
            (shards[idx].clone(), snaps[idx].clone())
        })
        .collect();

    // Gate shard 0 on first entry; remaining 199 targets must complete incrementally
    // within the tight workspace without accumulating unpruned WaveShardResults.
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());
    let gate_entered = reader_blobs.range_gate_entered.notified();
    tokio::pin!(gate_entered);
    gate_entered.as_mut().enable();

    let query_vec = vec![0.0_f32; dim];
    let unresolved_filter = Filter::And {
        filters: vec![
            Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("keep"),
            },
            Filter::NumericEq {
                field: "n".into(),
                value: serde_json::Number::from(10),
            },
        ],
    };
    let eng_probe = Arc::clone(&engine);
    let qv_probe = query_vec.clone();
    let probe_task = tokio::spawn(async move {
        let mut deferred = Vec::new();
        let budget = new_request_hedge_budget(
            &eng_probe,
            ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            },
        );
        let out = probe_vector_snapshots(
            &eng_probe,
            targets,
            &qv_probe,
            top_k,
            Some(&unresolved_filter),
            ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            },
            vector_read_deadline(),
            &mut deferred,
            &budget,
        )
        .await;
        (out, deferred)
    });

    tokio::time::timeout(Duration::from_secs(5), gate_entered)
        .await
        .expect("shard 0 must enter gate");

    let mut peak_reserved = 0usize;
    let wait_start = tokio::time::Instant::now();
    while reader_blobs.stage_a_totals().0 < total_probed {
        peak_reserved = peak_reserved.max(engine.compact_workspace_budget().reserved_bytes());
        assert!(
            wait_start.elapsed() < Duration::from_secs(10),
            "remaining shards must make progress while shard 0 is gated; stage_a={:?}",
            reader_blobs.stage_a_totals()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // Wait briefly for in-flight non-gated shards to finish folding while shard 0 stays gated.
    let fold_start = tokio::time::Instant::now();
    while engine.compact_workspace_budget().reserved_bytes() > 256 * 1024 {
        if fold_start.elapsed() > Duration::from_secs(2) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let retained_while_gated = engine.compact_workspace_budget().reserved_bytes();
    assert!(
        retained_while_gated <= (workspace_limit as usize),
        "retained workspace {retained_while_gated} exceeded budget {workspace_limit}"
    );
    assert!(
        peak_reserved <= (workspace_limit as usize),
        "peak workspace {peak_reserved} exceeded budget {workspace_limit}"
    );

    reader_blobs.release_and_clear_range_gate();
    let (probe_res, deferred) = tokio::time::timeout(Duration::from_secs(5), probe_task)
        .await
        .expect("probe completes after gate release")
        .unwrap();
    let outcome = probe_res.expect("bounded scheduler must succeed under tight workspace");
    assert_eq!(outcome.payloads.len(), top_k);
    assert_eq!(outcome.payloads[0].search_hit().key, "s0-doc-0000");
    drop(outcome);
    drop(deferred);
    assert_eq!(engine.compact_workspace_budget().reserved_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m1_mid_query_pressure_spike_throttles_replenishment() {
    let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let engine = Arc::new(
        Engine::with_limits(
            Arc::new(MemoryMetadata::new()),
            Arc::new(ObjectStoreBlob::new(obj_store)),
            EngineLimits {
                operations: 8,
                cpu_tasks: 8,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_bounded_wave_overlap(true),
    );
    let plan = GlobalRerankPlan::new(&engine, 24, 3, false);
    let mut payloads = Vec::new();
    let mut deferred = Vec::new();
    let mut scanned = 0u64;
    let mut raw_hits = 0usize;

    let shard0_entered = Arc::new(Notify::new());
    let shard0_release = Arc::new(Notify::new());
    let batch2_entered = Arc::new(Notify::new());
    let batch2_release = Arc::new(Notify::new());
    let active_count = Arc::new(AtomicUsize::new(0));
    let started_count = Arc::new(AtomicUsize::new(0));
    let max_inflight_after_spike = Arc::new(AtomicUsize::new(0));
    let spike_injected = Arc::new(std::sync::atomic::AtomicBool::new(false));

    let s0_ent = shard0_entered.clone();
    let s0_rel = shard0_release.clone();
    let b2_ent = batch2_entered.clone();
    let b2_rel = batch2_release.clone();
    let act_ref = active_count.clone();
    let start_ref = started_count.clone();
    let max_after_ref = max_inflight_after_spike.clone();
    let spike_ref = spike_injected.clone();

    let targets: Vec<usize> = (0..24).collect();
    let eng_run = Arc::clone(&engine);
    let runner = tokio::spawn(async move {
        run_coordinated_waves(
            &eng_run,
            targets,
            &plan,
            false,
            false,
            &mut payloads,
            &mut deferred,
            &mut scanned,
            &mut raw_hits,
            None,
            3,
            0,
            move |_, item, _| {
                let s0_ent = s0_ent.clone();
                let s0_rel = s0_rel.clone();
                let b2_ent = b2_ent.clone();
                let b2_rel = b2_rel.clone();
                let act = act_ref.clone();
                let started = start_ref.clone();
                let max_after = max_after_ref.clone();
                let spike = spike_ref.clone();
                async move {
                    started.fetch_add(1, Ordering::SeqCst);
                    let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
                    if spike.load(Ordering::SeqCst) {
                        max_after.fetch_max(cur, Ordering::SeqCst);
                    }
                    if item == 0 {
                        let rel = s0_rel.notified();
                        tokio::pin!(rel);
                        rel.as_mut().enable();
                        s0_ent.notify_one();
                        rel.await;
                    } else if (8..15).contains(&item) {
                        let rel = b2_rel.notified();
                        tokio::pin!(rel);
                        rel.as_mut().enable();
                        b2_ent.notify_waiters();
                        rel.await;
                    }
                    act.fetch_sub(1, Ordering::SeqCst);
                    let id = IndexId {
                        tenant: "t".into(),
                        index: format!("s{item}"),
                    };
                    Ok((
                        id,
                        EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                            cursor: 0,
                            hits: Vec::new(),
                        }),
                        None,
                        0,
                        Duration::from_millis(1),
                    ))
                }
                .boxed()
            },
        )
        .await
    });

    // Wait for shard 0 and overlap shards (8..15) to be concurrently active.
    let s0_wait = shard0_entered.notified();
    tokio::pin!(s0_wait);
    s0_wait.as_mut().enable();
    tokio::time::timeout(Duration::from_secs(2), s0_wait)
        .await
        .unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while active_count.load(Ordering::SeqCst) < 5 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    // Inject mid-query pressure spike: hold 6/8 operation permits and record queue delay.
    let held_ops: Vec<_> = (0..6).map(|_| engine.admit_operation().unwrap()).collect();
    engine.record_permit_wait(Duration::from_millis(50));
    spike_injected.store(true, Ordering::SeqCst);

    // Release overlap batch (8..15): under pressure (admitted width <= 2), scheduler must
    // let active shards drain and throttle replenishment rather than launching up to 8.
    batch2_release.notify_waiters();
    tokio::time::sleep(Duration::from_millis(40)).await;

    assert!(
        active_count.load(Ordering::SeqCst) <= 2,
        "active shards must drain to throttled width <= 2, got {}",
        active_count.load(Ordering::SeqCst)
    );
    assert!(
        started_count.load(Ordering::SeqCst) < 24,
        "replenishment must throttle instead of draining remaining targets under pressure"
    );

    // Clear pressure spike and release shard 0: all remaining targets complete.
    drop(held_ops);
    let _ = engine.admit_operation().unwrap();
    shard0_release.notify_waiters();
    tokio::time::timeout(Duration::from_secs(2), runner)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(started_count.load(Ordering::SeqCst), 24);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m2_large_worker_pool_propagates_error_immediately_while_worker_zero_gated() {
    struct DropFlag(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let engine = Arc::new(
        Engine::with_limits(
            Arc::new(MemoryMetadata::new()),
            Arc::new(ObjectStoreBlob::new(obj_store)),
            EngineLimits {
                operations: 32,
                cpu_tasks: 32,
                background_operations: 2,
            },
        )
        .unwrap(),
    );

    // 1. run_work_stealing_fanout with 32+ workers: worker 0 gated forever, worker 31 errors.
    let fanout_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let fanout_dropped_clone = fanout_dropped.clone();
    let fanout_targets: Vec<usize> = (0..36).collect();
    let fanout_res = tokio::time::timeout(
        Duration::from_secs(2),
        run_work_stealing_fanout(&engine, fanout_targets, 32, move |idx, _| {
            let dropped = fanout_dropped_clone.clone();
            async move {
                if idx == 0 {
                    let _guard = DropFlag(dropped);
                    futures::future::pending::<()>().await;
                } else if idx == 31 {
                    return Err(Error::Dependency("worker 31 immediate failure".into()));
                }
                Ok((
                    IndexId {
                        tenant: "t".into(),
                        index: format!("s{idx}"),
                    },
                    EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                        cursor: 0,
                        hits: Vec::new(),
                    }),
                    None,
                    0,
                    Duration::from_millis(1),
                ))
            }
            .boxed()
        }),
    )
    .await
    .expect("work-stealing fanout must propagate worker 31 error without waiting on worker 0");
    assert!(matches!(fanout_res, Err(Error::Dependency(_))));
    assert!(
        fanout_dropped.load(Ordering::SeqCst),
        "gated worker 0 future must be dropped promptly on error"
    );

    // 2. run_coordinated_waves with 32+ workers: shard 0 gated forever, shard 31 errors.
    let coord_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let coord_dropped_clone = coord_dropped.clone();
    let plan = GlobalRerankPlan::new(&engine, 36, 3, false);
    let mut payloads = Vec::new();
    let mut deferred = Vec::new();
    let mut scanned = 0u64;
    let mut raw_hits = 0usize;
    let coord_targets: Vec<usize> = (0..36).collect();
    let coord_res = tokio::time::timeout(
        Duration::from_secs(2),
        run_coordinated_waves(
            &engine,
            coord_targets,
            &plan,
            false,
            false,
            &mut payloads,
            &mut deferred,
            &mut scanned,
            &mut raw_hits,
            None,
            3,
            0,
            move |_, item, _| {
                let dropped = coord_dropped_clone.clone();
                async move {
                    if item == 0 {
                        let _guard = DropFlag(dropped);
                        futures::future::pending::<()>().await;
                    } else if item == 31 {
                        return Err(Error::Dependency("shard 31 immediate failure".into()));
                    }
                    Ok((
                        IndexId {
                            tenant: "t".into(),
                            index: format!("s{item}"),
                        },
                        EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                            cursor: 0,
                            hits: Vec::new(),
                        }),
                        None,
                        0,
                        Duration::from_millis(1),
                    ))
                }
                .boxed()
            },
        ),
    )
    .await
    .expect("coordinated waves must propagate shard 31 error without waiting on shard 0");
    assert!(matches!(coord_res, Err(Error::Dependency(_))));
    assert!(
        coord_dropped.load(Ordering::SeqCst),
        "gated shard 0 future must be dropped promptly on error"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn h2_hedged_shared_cutoff_with_three_plus_shards_matches_unhedged_tie_keys() {
    use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
    use crate::catalog::Catalog;

    let shard_count = 6usize;
    let top_k = 4usize;
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let keys = Arc::new(
        LocalKeyManager::new(
            "tenant-h2-cutoff-ties".into(),
            "kek-h2".into(),
            SecretKey::new([9; 32]),
        )
        .unwrap(),
    );
    let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let blobs = Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
    let principal = Principal::local("tenant-h2-cutoff-ties".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();

    let dim = 16usize;
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: dim,
        metric: Metric::Euclidean,
    };
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let writer_engine = Engine::with_limits(
        metadata.clone(),
        blobs,
        EngineLimits {
            operations: 8,
            cpu_tasks: 6,
            background_operations: 2,
        },
    )
    .unwrap()
    .with_vector_only_checkpoints(true)
    .with_hierarchical_ivf(hier_opts)
    .unwrap()
    .with_rabitq_compact_candidates(Some(16), true)
    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "h2-idx",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let total_docs = s3v_index::MIN_RECORDS.max(128);
    for (s, id) in shards.iter().enumerate() {
        let w = writer_engine
            .claim_writer(&principal, id, "w-h2")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(32) {
            let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; dim];
                    // Equal-distance tie across all 6 shards for row == 0.
                    vector[0] = if row == 0 {
                        0.50
                    } else if row == 1 {
                        0.25 + 0.05 * (s as f32)
                    } else {
                        (row + 10) as f32
                    };
                    Mutation::Upsert {
                        document: Document {
                            key: format!("s{s}-doc-{row:04}"),
                            vector,
                            text: None,
                            metadata: BTreeMap::new(),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(&principal, id, &w, &format!("h2-{s}-{start}"), mutations)
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, id, &w, 0)
            .await
            .unwrap();
    }

    let codec = Arc::new(EnvelopeCodec::new(keys));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(obj_store).with_encryption(codec),
    )));
    let limits = EngineLimits {
        operations: 3,
        cpu_tasks: 6,
        background_operations: 2,
    };
    let policy = Arc::new(
        StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_hedge_delay: Duration::from_millis(10),
            max_hedge_delay: Duration::from_millis(20),
            ewma_multiplier_bps: 20_000,
            ewma_half_life_ms: 2_000,
            max_hedges_per_request: 1,
            max_global_inflight_hedges: 4,
            max_queue_delay: Duration::from_millis(5),
            min_headroom_pct: 50,
        })
        .with_test_allowed_shard(shards[0].index.clone()),
    );
    let build_engine = |with_policy: bool| {
        let mut eng = Engine::with_limits(metadata.clone(), reader_blobs.clone(), limits)
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(4), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
        if with_policy {
            eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
        }
        Arc::new(eng)
    };

    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 5_000,
    };
    let unhedged_engine = build_engine(false);
    let (snapshots, _) =
        select_sharded_query_snapshots(&unhedged_engine, &principal, &record, eventual)
            .await
            .unwrap();
    let targets: Vec<(IndexId, Snapshot)> = shards.iter().cloned().zip(snapshots).collect();
    let query_vec = vec![0.0_f32; dim];

    let mut base_deferred = Vec::new();
    let base_budget = new_request_hedge_budget(&unhedged_engine, eventual);
    let baseline = probe_vector_snapshots(
        &unhedged_engine,
        targets.clone(),
        &query_vec,
        top_k,
        None,
        eventual,
        vector_read_deadline(),
        &mut base_deferred,
        &base_budget,
    )
    .await
    .unwrap();
    let baseline_keys: Vec<String> = baseline
        .payloads
        .iter()
        .map(|p| p.search_hit().key.clone())
        .collect();

    // Gate BOTH primary and duplicate attempts on shard 0 after candidate submission
    // (Stage A rerank range read happens after GlobalRerankCoordinator::submit_and_wait).
    let hedged_engine = build_engine(true);
    reader_blobs.range_gate_remaining.store(2, Ordering::SeqCst);
    reader_blobs
        .range_gate_entered_count
        .store(0, Ordering::SeqCst);
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());

    let eng_run = Arc::clone(&hedged_engine);
    let qv_run = query_vec.clone();
    let hedged_task = tokio::spawn(async move {
        let mut def = Vec::new();
        let budget = new_request_hedge_budget(&eng_run, eventual);
        probe_vector_snapshots(
            &eng_run,
            targets,
            &qv_run,
            top_k,
            None,
            eventual,
            vector_read_deadline(),
            &mut def,
            &budget,
        )
        .await
    });

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 2 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "both primary and speculative duplicate must enter Stage A gate after submit"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    reader_blobs.release_and_clear_range_gate();

    let hedged = tokio::time::timeout(Duration::from_secs(5), hedged_task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let hedged_keys: Vec<String> = hedged
        .payloads
        .iter()
        .map(|p| p.search_hit().key.clone())
        .collect();
    assert_eq!(hedged_keys, baseline_keys);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m8_request_hedge_budget_bounds_total_hedges_across_initial_and_expansion_waves() {
    use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
    use crate::catalog::Catalog;

    let shard_count = 6usize;
    let top_k = 3usize;
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let keys = Arc::new(
        LocalKeyManager::new(
            "tenant-m8-budget".into(),
            "kek-m8".into(),
            SecretKey::new([9; 32]),
        )
        .unwrap(),
    );
    let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
    let blobs = Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
    let principal = Principal::local("tenant-m8-budget".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();

    let dim = 16usize;
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: dim,
        metric: Metric::Euclidean,
    };
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let writer_engine = Engine::with_limits(
        metadata.clone(),
        blobs,
        EngineLimits {
            operations: 8,
            cpu_tasks: 6,
            background_operations: 2,
        },
    )
    .unwrap()
    .with_vector_only_checkpoints(true)
    .with_hierarchical_ivf(hier_opts)
    .unwrap()
    .with_rabitq_compact_candidates(Some(16), true)
    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "m8-idx",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let total_docs = s3v_index::MIN_RECORDS.max(128);
    for (s, id) in shards.iter().enumerate() {
        let w = writer_engine
            .claim_writer(&principal, id, "w-m8")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(32) {
            let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; dim];
                    vector[0] = (row + 1) as f32;
                    // Give shard 0 a single match (< top_k=3) so it is not pruned
                    // before Stage A while still triggering filtered expansion.
                    let group_val = if s >= 2 || (s == 0 && row == 0) { 1 } else { 0 };
                    Mutation::Upsert {
                        document: Document {
                            key: format!("s{s}-doc-{row:04}"),
                            vector,
                            text: None,
                            metadata: BTreeMap::from([(
                                "group".into(),
                                serde_json::json!(group_val),
                            )]),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(&principal, id, &w, &format!("m8-{s}-{start}"), mutations)
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, id, &w, 0)
            .await
            .unwrap();
    }

    let codec = Arc::new(EnvelopeCodec::new(keys));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(obj_store).with_encryption(codec),
    )));
    let policy = Arc::new(StragglerHedgePolicy::new(StragglerHedgeConfig {
        enabled: true,
        min_hedge_delay: Duration::from_millis(10),
        max_hedge_delay: Duration::from_millis(15),
        ewma_multiplier_bps: 20_000,
        ewma_half_life_ms: 2_000,
        max_hedges_per_request: 1,
        max_global_inflight_hedges: 4,
        max_queue_delay: Duration::from_millis(5),
        min_headroom_pct: 50,
    }));
    policy.set_test_allowed_shards(Some(vec![shards[0].index.clone(), shards[2].index.clone()]));
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            reader_blobs.clone(),
            EngineLimits {
                operations: 8,
                cpu_tasks: 6,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_centroid_probes(4)
        .with_rabitq_compact_candidates(Some(16), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
        .with_straggler_hedge_policy(Arc::clone(&policy)),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "m8-reader".into(),
            },
        )
        .unwrap(),
    );

    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 5_000,
    };
    let (initial_snaps, snapshot_age_ms) =
        select_sharded_query_snapshots_for(&engine, &principal, &record, eventual, Some(&[0, 1]))
            .await
            .unwrap();

    // Gate both primary and duplicate on shard 0 so neither exits Stage A before
    // shard 2 is armed for the expansion wave, deterministically eliminating any race.
    reader_blobs.range_gate_remaining.store(2, Ordering::SeqCst);
    reader_blobs
        .range_gate_entered_count
        .store(0, Ordering::SeqCst);
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());

    let req = NativeQueryRequest {
        namespace: NamespaceRef {
            namespace: "bucket".into(),
            index: "m8-idx".into(),
        },
        mode: NativeQueryMode::Vector,
        vector: Some(vec![0.0_f32; dim]),
        text_query: None,
        top_k,
        filter: Some(Filter::NumericEq {
            field: "group".into(),
            value: serde_json::Number::from(1),
        }),
        fusion: FusionStrategy::default(),
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };

    let api_run = Arc::clone(&api);
    let principal_run = principal.clone();
    let rec_run = record.clone();
    let query_task = tokio::spawn(async move {
        execute_native_vector_query_sharded_with_eligibility(
            &api_run,
            &principal_run,
            &rec_run,
            Some(vec![0, 1]),
            initial_snaps,
            eventual,
            snapshot_age_ms,
            None,
            req,
            Vec::new(),
            0,
        )
        .await
    });

    // Wait until BOTH primary and duplicate attempts on shard 0 have entered the gate,
    // then arm shard 2 before releasing shard 0 so the expansion gate is guaranteed armed.
    let wait_launch = tokio::time::Instant::now();
    while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 2 {
        assert!(
            wait_launch.elapsed() < Duration::from_secs(5),
            "timed out waiting for primary + duplicate shard 0 attempts"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[2].index.clone());
    reader_blobs.release_range_gate();

    // Wait for expansion wave to gate shard 2; confirm budget=1 prevents a 2nd hedge.
    let gate2_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 3 {
        let remaining = gate2_deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for expansion wave shard 2 gate"
        );
        let gate_entered2 = reader_blobs.range_gate_entered.notified();
        tokio::pin!(gate_entered2);
        gate_entered2.as_mut().enable();
        if reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) >= 3 {
            break;
        }
        tokio::time::timeout(remaining, gate_entered2)
            .await
            .unwrap();
    }
    let m8_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let prom_mid = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        if stage_event_count(&prom_mid, "hedge_budget_exhausted") >= 1 {
            assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
            break;
        }
        assert!(
            tokio::time::Instant::now() < m8_deadline,
            "timed out waiting for expansion-wave hedge_budget_exhausted >= 1: {prom_mid}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    reader_blobs.release_and_clear_range_gate();

    let (resp, _, probed) = tokio::time::timeout(Duration::from_secs(5), query_task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(resp.hits.len(), top_k);
    assert!(probed.len() > 2, "must have expanded past initial shards");
    let prom_final = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(
        stage_event_count(&prom_final, "hedge_launched"),
        1,
        "max_hedges_per_request=1 must bound total hedges across initial + expansion probes"
    );
    assert!(
        stage_event_count(&prom_final, "hedge_budget_exhausted") >= 1,
        "expected expansion-wave hedge_budget_exhausted >= 1: {prom_final}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn m9_failed_duplicate_preserves_successful_primary_without_counting_hedge_win() {
    use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
    use crate::catalog::Catalog;

    let shard_count = 4usize;
    let top_k = 3usize;
    let fixture = setup_cold_encrypted_sharded_fixture("tenant-m9-dup-fail", shard_count, 24).await;
    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 0.01;

    let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
    )));
    let limits = EngineLimits {
        operations: 8,
        cpu_tasks: 8,
        background_operations: 2,
    };
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let policy = Arc::new(
        StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_hedge_delay: Duration::from_millis(10),
            max_hedge_delay: Duration::from_millis(20),
            ewma_multiplier_bps: 20_000,
            ewma_half_life_ms: 2_000,
            max_hedges_per_request: 1,
            max_global_inflight_hedges: 4,
            max_queue_delay: Duration::from_millis(5),
            min_headroom_pct: 50,
        })
        .with_test_allowed_shard(fixture.shards[0].index.clone()),
    );
    let build_engine = |with_policy: bool| {
        let mut eng = Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
        if with_policy {
            eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
        }
        Arc::new(eng)
    };
    let base_engine = build_engine(false);
    let engine = build_engine(true);

    let record = fixture
        .catalog
        .get_index(fixture.principal.tenant(), "bucket", "idx")
        .await
        .unwrap();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 5_000,
    };
    let (snapshots, _) =
        select_sharded_query_snapshots(&base_engine, &fixture.principal, &record, eventual)
            .await
            .unwrap();
    let targets: Vec<(IndexId, Snapshot)> = record
        .effective_shards()
        .iter()
        .cloned()
        .zip(snapshots)
        .collect();

    // Ungated baseline keys.
    let mut base_def = Vec::new();
    let base_budget = new_request_hedge_budget(&base_engine, eventual);
    let baseline = probe_vector_snapshots(
        &base_engine,
        targets.clone(),
        &query_vec,
        top_k,
        None,
        eventual,
        vector_read_deadline(),
        &mut base_def,
        &base_budget,
    )
    .await
    .unwrap();
    let baseline_keys: Vec<String> = baseline
        .payloads
        .iter()
        .map(|p| p.search_hit().key.clone())
        .collect();

    // Gate only primary shard 0 and inject failure only on the speculative duplicate,
    // making attempt routing and failure order independent of task scheduling.
    reader_blobs
        .range_gate_primary_only
        .store(true, Ordering::SeqCst);
    reader_blobs
        .range_fail_duplicate_only
        .store(true, Ordering::SeqCst);
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
    *reader_blobs.range_fail_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
    let gate_entered = reader_blobs.range_gate_entered.notified();
    let fail_entered = reader_blobs.range_fail_entered.notified();
    tokio::pin!(gate_entered);
    tokio::pin!(fail_entered);
    gate_entered.as_mut().enable();
    fail_entered.as_mut().enable();

    let eng_run = Arc::clone(&engine);
    let qv_run = query_vec.clone();
    let targets_run = targets.clone();
    let query_task = tokio::spawn(async move {
        let mut def = Vec::new();
        let budget = new_request_hedge_budget(&eng_run, eventual);
        probe_vector_snapshots(
            &eng_run,
            targets_run,
            &qv_run,
            top_k,
            None,
            eventual,
            vector_read_deadline(),
            &mut def,
            &budget,
        )
        .await
    });

    tokio::time::timeout(Duration::from_secs(5), gate_entered)
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), fail_entered)
        .await
        .expect("duplicate attempt must hit injected immediate failure");
    tokio::time::timeout(Duration::from_secs(5), policy.wait_global_inflight_zero())
        .await
        .expect("select loop must process duplicate failure and release hedge slot");
    reader_blobs.release_and_clear_range_gate();

    let res = tokio::time::timeout(Duration::from_secs(5), query_task)
        .await
        .unwrap()
        .unwrap()
        .expect("failed duplicate must fall back to primary and succeed");
    let res_keys: Vec<String> = res
        .payloads
        .iter()
        .map(|p| p.search_hit().key.clone())
        .collect();
    assert_eq!(res_keys, baseline_keys);

    let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
    assert_eq!(stage_event_count(&prom, "hedge_won"), 0);
}

struct NativeHttpHedgeZeroClock;

impl crate::admission::AdmissionClock for NativeHttpHedgeZeroClock {
    fn now(&self) -> Duration {
        Duration::ZERO
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_http_query_route_executes_straggler_hedge_and_reconciles_extra_work() {
    use crate::admission::{AdmissionConfig, LocalAdmission};
    use crate::api::auth::{BearerCredential, SigV4Verifier};
    use crate::api::{Api, ApiConfig, NativeApi, native_http};
    use crate::config::server::{ConfigResolver, ServerConfig};
    use crate::policy::{
        AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
    };
    use axum::{
        body::{Body, to_bytes},
        http::Request,
    };
    use tower::ServiceExt;

    let shard_count = 4usize;
    let fixture = setup_cold_encrypted_sharded_fixture_named(
        "tenant-http-hedge",
        "http-ns",
        NativeApi::DEFAULT_INDEX_NAME,
        shard_count,
        24,
    )
    .await;

    let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
    )));
    let limits = EngineLimits {
        operations: 16,
        cpu_tasks: 16,
        background_operations: 2,
    };
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let server_cfg = ServerConfig::from_json_str(
        r#"{
                "indexing": {
                    "straggler_hedge": {
                        "enabled": true,
                        "min_hedge_delay_ms": 15,
                        "max_hedge_delay_ms": 30,
                        "ewma_multiplier_bps": 20000,
                        "ewma_half_life_ms": 2000,
                        "max_hedges_per_request": 1,
                        "max_global_inflight_hedges": 4,
                        "max_queue_delay_ms": 5,
                        "min_headroom_pct": 50
                    }
                }
            }"#,
    )
    .expect("valid server config with straggler_hedge");
    let empty_env = std::collections::BTreeMap::<String, String>::new();
    let hedge_cfg = ConfigResolver::new(Some(&server_cfg), &empty_env)
        .resolve_straggler_hedge_config()
        .expect("resolved straggler hedge config");
    let hedged_engine = Arc::new(
        Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
            .with_straggler_hedge_config(hedge_cfg),
    );
    hedged_engine
        .straggler_hedge_policy()
        .unwrap()
        .set_test_allowed_shards(Some(vec![fixture.shards[0].index.clone()]));
    reader_blobs
        .range_gate_primary_only
        .store(true, Ordering::SeqCst);

    let proc_id = uuid::Uuid::new_v4().to_string();
    let admission = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "hedge_http_cell".into(),
                process: proc_id.clone(),
                tenants: vec![fixture.principal.tenant().to_owned()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 2,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(NativeHttpHedgeZeroClock),
        )
        .unwrap(),
    );
    let attempt = admission
        .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
        .unwrap();
    let mut pol_limits = Limits::development();
    pol_limits.max_concurrency = 4;
    pol_limits.budgets[BudgetClass::Query.index()].burst = 100;
    pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 100;
    admission
        .install(
            &attempt,
            AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: fixture.principal.tenant().to_owned(),
                cell: "hedge_http_cell".into(),
                process: proc_id,
                budget: BudgetClass::Query,
                epoch: 1,
                policy_revision: 1,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: 100,
                concurrency: 4,
                policy: EffectivePolicy {
                    tenant: fixture.principal.tenant().to_owned(),
                    revision: 1,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits: pol_limits,
                    revoked_access_keys: vec![],
                    effective_by_ms: 30_000,
                },
            },
        )
        .unwrap();

    let api = Arc::new(
        Api::new(
            hedged_engine.clone(),
            fixture.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "native-http-hedge".into(),
            },
        )
        .unwrap()
        .with_admission(admission.clone()),
    );
    let tok_secret = "s3s_live_httphedge_secretvalue0001".to_string();
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "httphedge".into(),
                tok_secret.clone(),
                fixture.principal.tenant().to_owned(),
            )])
            .unwrap(),
    );
    let router = native_http::router(api.clone(), verifier);

    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 0.01;
    let body_json = serde_json::json!({
        "mode": "vector",
        "vector": query_vec,
        "top_k": 3,
        "consistency": "eventual",
        "max_staleness_ms": 5000
    });
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

    let req = Request::builder()
        .method("POST")
        .uri("/v1/namespaces/http-ns/query")
        .header("authorization", format!("Bearer {tok_secret}"))
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body_json).unwrap()))
        .unwrap();
    let resp = tokio::time::timeout(Duration::from_secs(5), router.oneshot(req))
        .await
        .expect("native HTTP query with hedged straggler must complete before gate opens")
        .unwrap();
    reader_blobs.release_and_clear_range_gate();

    assert_eq!(resp.status(), 200);
    let resp_bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let resp_json: serde_json::Value = serde_json::from_slice(&resp_bytes).unwrap();
    let hits = resp_json["hits"].as_array().expect("hits array");
    assert_eq!(hits.len(), 3);
    assert!(
        hits.iter().any(|h| h["key"] == "s0-doc-0000"),
        "expected hedged shard 0 nearest hit s0-doc-0000 in HTTP results: {resp_json}"
    );

    // Base vector query costs 1 unit + 1 duplicate hedge attempt = 2 units total (98 remaining).
    assert_eq!(
        admission
            .remaining_units(fixture.principal.tenant(), BudgetClass::Query)
            .unwrap(),
        Some(98)
    );
    assert_eq!(admission.snapshot().unwrap().active_requests, 0);

    let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
    assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
    assert!(prom.contains(r#"s3search_admission_reconcile_total{outcome="overrun"} 1"#));
}

#[test]
fn h1_current_thread_scheduler_makes_progress_when_stage_a_done_and_stage_b_gated() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current_thread runtime");
        let res = rt.block_on(async {
            let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
            let engine = Arc::new(
                Engine::with_limits(
                    Arc::new(MemoryMetadata::new()),
                    Arc::new(ObjectStoreBlob::new(obj_store)),
                    EngineLimits {
                        operations: 4,
                        cpu_tasks: 4,
                        background_operations: 2,
                    },
                )
                .unwrap()
                .with_bounded_wave_overlap(true),
            );
            let plan = GlobalRerankPlan::new(&engine, 8, 3, false);
            let targets: Vec<usize> = (0..8).collect();
            let stage_a_done = Arc::new(AtomicUsize::new(0));
            let stage_b_entered = Arc::new(AtomicUsize::new(0));
            let stage_b_release = Arc::new(tokio::sync::Notify::new());
            let stage_b_notify = Arc::new(tokio::sync::Notify::new());
            let completed_shards = Arc::new(AtomicUsize::new(0));

            let entered_check = Arc::clone(&stage_b_entered);
            let notify_check = Arc::clone(&stage_b_notify);
            let release_handle = Arc::clone(&stage_b_release);
            let releaser = tokio::spawn(async move {
                while entered_check.load(Ordering::SeqCst) < 4 {
                    notify_check.notified().await;
                }
                // Yield once on current_thread so run_coordinated_waves must reach
                // active_futs.next().await without spinning on wait_quorum_or_done().
                tokio::task::yield_now().await;
                release_handle.notify_waiters();
            });

            let mut payloads = Vec::new();
            let mut deferred = Vec::new();
            let mut scanned = 0u64;
            let mut raw_hits = 0usize;
            let sa_ref = &stage_a_done;
            let sb_entered_ref = &stage_b_entered;
            let sb_notify_ref = &stage_b_notify;
            let sb_release_ref = &stage_b_release;
            let done_ref = &completed_shards;

            run_coordinated_waves(
                &engine,
                targets,
                &plan,
                false,
                false,
                &mut payloads,
                &mut deferred,
                &mut scanned,
                &mut raw_hits,
                None,
                3,
                0,
                |slot, item, coord| {
                    async move {
                        // Complete Stage A coordinator submission/exit so pending_count == 0
                        // for the first wave before entering the Stage B gate.
                        s3v_query::snapshot::with_global_rerank_shard(
                            Arc::clone(&coord),
                            slot,
                            async {},
                        )
                        .await;
                        sa_ref.fetch_add(1, Ordering::SeqCst);
                        if item < 4 {
                            let released = sb_release_ref.notified();
                            tokio::pin!(released);
                            released.as_mut().enable();
                            sb_entered_ref.fetch_add(1, Ordering::SeqCst);
                            sb_notify_ref.notify_one();
                            released.await;
                        }
                        done_ref.fetch_add(1, Ordering::SeqCst);
                        Ok((
                            IndexId {
                                tenant: "t".into(),
                                index: format!("s{item}"),
                            },
                            EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                                cursor: 0,
                                hits: Vec::new(),
                            }),
                            None,
                            0,
                            Duration::from_millis(1),
                        ))
                    }
                    .boxed()
                },
            )
            .await?;
            releaser.await.expect("releaser joins");
            assert_eq!(stage_a_done.load(Ordering::SeqCst), 8);
            assert_eq!(completed_shards.load(Ordering::SeqCst), 8);
            Ok::<_, Error>(())
        });
        let _ = tx.send(res);
    });
    rx.recv_timeout(Duration::from_secs(5))
        .expect("current_thread scheduler must yield and complete without spinning")
        .expect("coordinated waves succeed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn h2_multi_shard_losing_primary_never_contaminates_shared_cutoff() {
    let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let engine = Arc::new(
        Engine::with_limits(
            Arc::new(MemoryMetadata::new()),
            Arc::new(ObjectStoreBlob::new(obj_store)),
            EngineLimits {
                operations: 8,
                cpu_tasks: 8,
                background_operations: 2,
            },
        )
        .unwrap(),
    );
    let plan = GlobalRerankPlan::new(&engine, 6, 2, false).with_isolated_wave_cutoff(true);
    let shared = plan.shared_cutoff().expect("shared cutoff enabled");
    let coord = plan.coordinator(3, false);
    assert_eq!(coord.expected_shards(), 3);

    let s0 = IndexId {
        tenant: "t".into(),
        index: "s0".into(),
    };
    let s1 = IndexId {
        tenant: "t".into(),
        index: "s1".into(),
    };
    let s2 = IndexId {
        tenant: "t".into(),
        index: "s2".into(),
    };
    coord.set_slot_shard_id(0, &s0);
    coord.set_slot_shard_id(1, &s1);
    coord.set_slot_shard_id(2, &s2);

    // Multi-shard coordinator finalizes all 3 primary slots; slot 0 has distance 0.05 (seq 111)
    // which would displace all worse entries if primary contaminated shared_cutoff.
    let (ok0, ok1, ok2) = tokio::join!(
        coord.submit_test_candidate(0, 0.05, 111, true),
        coord.submit_test_candidate(1, 0.25, 333, true),
        coord.submit_test_candidate(2, 0.35, 444, true),
    );
    assert!(ok0 && ok1 && ok2);
    assert!(
        shared.snapshot_entries_for_test().is_empty(),
        "coordinator finalization alone must not mutate shared_cutoff"
    );

    // Slot 0 stalls in Stage B and loses to a hedge duplicate returning (0.15, seq=222);
    // slots 1 & 2 win as primaries.
    let dup_iso = shared.snapshot_isolated();
    let dup_coord = plan.coordinator_with_cutoff(1, false, Some(Arc::clone(&dup_iso)));
    dup_coord.set_slot_shard_id(0, &s0);
    assert!(dup_coord.submit_test_candidate(0, 0.15, 222, true).await);

    publish_duplicate_cutoff(Some(shared), Some(&dup_iso));
    publish_primary_cutoff(Some(shared), Some(&(1usize, Arc::clone(&coord))));
    publish_primary_cutoff(Some(shared), Some(&(2usize, Arc::clone(&coord))));

    let entries = shared.snapshot_entries_for_test();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].1, 222);
    assert!((entries[0].0 - 0.15).abs() < 1e-12);
    assert_eq!(entries[1].1, 333);
    assert!((entries[1].0 - 0.25).abs() < 1e-12);
    assert_eq!(entries[2].1, 444);
    assert!((entries[2].0 - 0.35).abs() < 1e-12);
    assert!(
        entries.iter().all(|(_, seq, _)| *seq != 111),
        "losing primary candidate seq=111 must never appear in shared_cutoff: {entries:?}"
    );

    // A failed primary slot in another multi-shard coordinator also leaves shared_cutoff clean.
    let coord_next = plan.coordinator(2, false);
    let s3 = IndexId {
        tenant: "t".into(),
        index: "s3".into(),
    };
    let s4 = IndexId {
        tenant: "t".into(),
        index: "s4".into(),
    };
    coord_next.set_slot_shard_id(0, &s3);
    coord_next.set_slot_shard_id(1, &s4);
    let (next0, next1) = tokio::join!(
        coord_next.submit_test_candidate(0, 0.01, 555, true),
        coord_next.submit_test_candidate(1, 0.50, 666, true),
    );
    assert!(next0 && next1);
    // Slot 0 errors in Stage B before winning -> neither slot 0 nor failed data enters shared.
    assert_eq!(shared.snapshot_entries_for_test(), entries);
}

#[tokio::test]
async fn split_two_shard_width_one_probe_preserves_siblings_and_seeds_followup() {
    use crate::catalog::Catalog;

    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let mem = Arc::new(InMemory::new());
    let blobs = Arc::new(ObjectStoreBlob::new(mem));
    let principal = Principal::local("tenant-split-cutoff".to_owned()).unwrap();
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 11,
        ..Default::default()
    };
    let writer_engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(4), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 64,
        metric: Metric::Euclidean,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 2)
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let total_docs = s3v_index::MIN_RECORDS.max(256);
    for (s, id) in shards.iter().enumerate() {
        let w = writer_engine
            .claim_writer(&principal, id, "w-split")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(16) {
            let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; schema.dimension];
                    // Shard 0 sits close to origin; shard 1 sits far away (> 50.0).
                    vector[0] = if s == 0 {
                        0.01 * (row as f32 + 1.0)
                    } else {
                        50.0 + row as f32
                    };
                    Mutation::Upsert {
                        document: Document {
                            key: format!("s{s}-doc-{row:04}"),
                            vector,
                            text: None,
                            metadata: BTreeMap::from([("row".into(), serde_json::json!(row))]),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(&principal, id, &w, &format!("split-{s}-{start}"), mutations)
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, id, &w, 0)
            .await
            .unwrap();
    }

    // cpu_tasks=1 forces the 2-shard initial probe to execute as two width-1 coordinators.
    let reader_hier = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 11,
        ..Default::default()
    };
    let reader = Engine::with_limits(
        metadata,
        blobs,
        EngineLimits {
            operations: 8,
            cpu_tasks: 1,
            background_operations: 1,
        },
    )
    .unwrap()
    .with_vector_only_checkpoints(true)
    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
    .with_hierarchical_ivf(reader_hier)
    .unwrap()
    .with_centroid_probes(4)
    .with_rabitq_compact_candidates(None, true)
    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
    .with_global_approx_cutoff_enabled(true);
    let snap0 = reader
        .select_list_snapshot(&principal, &shards[0])
        .await
        .unwrap();
    let snap1 = reader
        .select_list_snapshot(&principal, &shards[1])
        .await
        .unwrap();
    let query_vec = vec![0.0_f32; schema.dimension];
    let filter = Filter::Gte {
        field: "row".into(),
        value: serde_json::Number::from(0),
    };
    let shared_cutoff = new_query_shared_cutoff(&reader, 1).expect("cutoff enabled");
    assert!(!shared_cutoff.is_seeded());

    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let budget = std::sync::atomic::AtomicUsize::new(0);
    let mut deferred = Vec::new();
    let collector1 = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
    let _pass1 = s3v_query::snapshot::explain::scope(Arc::clone(&collector1), async {
        probe_vector_snapshots_with_owner(
            &reader,
            vec![
                (shards[0].clone(), snap0.clone()),
                (shards[1].clone(), snap1.clone()),
            ],
            &query_vec,
            1,
            Some(&filter),
            ReadConsistency::Strong,
            deadline,
            None,
            &mut deferred,
            &budget,
            Some(Arc::clone(&shared_cutoff)),
        )
        .await
    })
    .await
    .unwrap();
    assert!(
        shared_cutoff.is_seeded(),
        "initial 2-shard width-1 probe must seed shared_cutoff"
    );
    let reranked_pass1 = collector1.finish().observed.reranked_rows;
    assert!(
        reranked_pass1 > 128,
        "both width-1 coordinators in initial 2-shard probe must rerank without pruning against shard 0 (got {reranked_pass1})"
    );

    // Follow-up 1-shard probe of far shard 1 reuses the seeded cutoff and prunes it.
    let mut deferred2 = Vec::new();
    let collector2 = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
    let pass2 = s3v_query::snapshot::explain::scope(Arc::clone(&collector2), async {
        probe_vector_snapshots_with_owner(
            &reader,
            vec![(shards[1].clone(), snap1)],
            &query_vec,
            1,
            Some(&filter),
            ReadConsistency::Strong,
            deadline,
            None,
            &mut deferred2,
            &budget,
            Some(Arc::clone(&shared_cutoff)),
        )
        .await
    })
    .await
    .unwrap();
    assert!(
        pass2.payloads.is_empty(),
        "follow-up probe of far shard 1 must be pruned against seeded shared_cutoff, got {} hits",
        pass2.payloads.len()
    );
    assert_eq!(
        collector2.finish().observed.reranked_rows,
        0,
        "follow-up probe of far shard 1 must be pruned before reranking"
    );
    assert_eq!(
        pass2.effective_raw_hits, 1,
        "pruned follow-up shard must still report proven saturation count"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_http_query_batch_route_enforces_batch_wide_hedge_budget_and_reconciles() {
    use crate::admission::{AdmissionConfig, LocalAdmission};
    use crate::api::auth::{BearerCredential, SigV4Verifier};
    use crate::api::{Api, ApiConfig, NativeApi, native_http};
    use crate::config::server::{ConfigResolver, ServerConfig};
    use crate::policy::{
        AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
    };
    use axum::{
        body::{Body, to_bytes},
        http::Request,
    };
    use tower::ServiceExt;

    let shard_count = 4usize;
    let fixture = setup_cold_encrypted_sharded_fixture_named(
        "tenant-http-batch-hedge",
        "http-batch-ns",
        NativeApi::DEFAULT_INDEX_NAME,
        shard_count,
        24,
    )
    .await;

    let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
    )));
    let limits = EngineLimits {
        operations: 16,
        cpu_tasks: 16,
        background_operations: 2,
    };
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let server_cfg = ServerConfig::from_json_str(
        r#"{
                "indexing": {
                    "straggler_hedge": {
                        "enabled": true,
                        "min_hedge_delay_ms": 200,
                        "max_hedge_delay_ms": 250,
                        "ewma_multiplier_bps": 20000,
                        "ewma_half_life_ms": 2000,
                        "max_hedges_per_request": 1,
                        "max_global_inflight_hedges": 4,
                        "max_queue_delay_ms": 5,
                        "min_headroom_pct": 50
                    }
                }
            }"#,
    )
    .expect("valid server config with straggler_hedge");
    let empty_env = std::collections::BTreeMap::<String, String>::new();
    let hedge_cfg = ConfigResolver::new(Some(&server_cfg), &empty_env)
        .resolve_straggler_hedge_config()
        .expect("resolved straggler hedge config");
    let hedged_engine = Arc::new(
        Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
            .with_straggler_hedge_config(hedge_cfg),
    );
    hedged_engine
        .straggler_hedge_policy()
        .unwrap()
        .set_test_allowed_shards(Some(vec![fixture.shards[0].index.clone()]));
    reader_blobs
        .range_gate_primary_only
        .store(true, Ordering::SeqCst);

    let proc_id = uuid::Uuid::new_v4().to_string();
    let admission = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "hedge_batch_cell".into(),
                process: proc_id.clone(),
                tenants: vec![fixture.principal.tenant().to_owned()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 2,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(NativeHttpHedgeZeroClock),
        )
        .unwrap(),
    );
    let attempt = admission
        .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
        .unwrap();
    let mut pol_limits = Limits::development();
    pol_limits.max_concurrency = 4;
    pol_limits.budgets[BudgetClass::Query.index()].burst = 100;
    pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 100;
    admission
        .install(
            &attempt,
            AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: fixture.principal.tenant().to_owned(),
                cell: "hedge_batch_cell".into(),
                process: proc_id,
                budget: BudgetClass::Query,
                epoch: 1,
                policy_revision: 1,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: 100,
                concurrency: 4,
                policy: EffectivePolicy {
                    tenant: fixture.principal.tenant().to_owned(),
                    revision: 1,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits: pol_limits,
                    revoked_access_keys: vec![],
                    effective_by_ms: 30_000,
                },
            },
        )
        .unwrap();

    let api = Arc::new(
        Api::new(
            hedged_engine.clone(),
            fixture.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "native-http-batch-hedge".into(),
            },
        )
        .unwrap()
        .with_admission(admission.clone()),
    );
    let tok_secret = "s3s_live_httpbatchhedge_secret01".to_string();
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "httpbatchhedge".into(),
                tok_secret.clone(),
                fixture.principal.tenant().to_owned(),
            )])
            .unwrap(),
    );
    let router = native_http::router(api.clone(), verifier);

    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 0.01;
    let body_json = serde_json::json!({
        "consistency": "eventual",
        "max_staleness_ms": 5000,
        "queries": [
            { "mode": "vector", "vector": query_vec, "top_k": 3 },
            { "mode": "vector", "vector": query_vec, "top_k": 3 },
            { "mode": "vector", "vector": query_vec, "top_k": 3 }
        ]
    });

    // Gate shard 0 primaries for all 3 batch items so only 1 item acquires the
    // batch-wide max_hedges_per_request=1 budget while the other 2 items wait.
    reader_blobs.range_gate_remaining.store(3, Ordering::SeqCst);
    reader_blobs
        .range_gate_entered_count
        .store(0, Ordering::SeqCst);
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

    let req = Request::builder()
        .method("POST")
        .uri("/v1/namespaces/http-batch-ns/queries")
        .header("authorization", format!("Bearer {tok_secret}"))
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body_json).unwrap()))
        .unwrap();
    let batch_task = tokio::spawn(async move { router.oneshot(req).await });

    let wait_deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 3 {
        assert!(
            tokio::time::Instant::now() < wait_deadline,
            "all 3 batch item primaries must enter shard 0 gate"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    // Wait deterministically until the single batch-wide hedge duplicate launches and wins,
    // AND both remaining gated items hit BudgetExhausted before releasing primaries.
    let hedge_deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let prom_mid = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        if stage_event_count(&prom_mid, "hedge_won") >= 1
            && stage_event_count(&prom_mid, "hedge_budget_exhausted") >= 2
        {
            assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
            break;
        }
        assert!(
            tokio::time::Instant::now() < hedge_deadline,
            "expected 1 batch-wide hedge win and 2 budget_exhausted observations: {prom_mid}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        !batch_task.is_finished(),
        "batch must wait on remaining gated items once batch-wide hedge budget=1 is spent"
    );
    reader_blobs.release_and_clear_range_gate();

    let resp = tokio::time::timeout(Duration::from_secs(5), batch_task)
        .await
        .expect("HTTP batch query finishes once gated primaries release")
        .unwrap()
        .unwrap();
    assert_eq!(resp.status(), 200);
    let resp_bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let resp_json: serde_json::Value = serde_json::from_slice(&resp_bytes).unwrap();
    let results = resp_json["results"].as_array().expect("results array");
    assert_eq!(results.len(), 3);
    for item_res in results {
        let hits = item_res["hits"].as_array().expect("hits array");
        assert_eq!(hits.len(), 3);
        assert!(hits.iter().any(|h| h["key"] == "s0-doc-0000"));
    }

    // 3 base batch query units + 1 batch-wide duplicate hedge attempt = 4 units (96 remaining).
    assert_eq!(
        admission
            .remaining_units(fixture.principal.tenant(), BudgetClass::Query)
            .unwrap(),
        Some(96)
    );
    assert_eq!(admission.snapshot().unwrap().active_requests, 0);

    let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
    assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
    assert_eq!(stage_event_count(&prom, "hedge_budget_exhausted"), 2);
    assert!(prom.contains(r#"s3search_admission_reconcile_total{outcome="overrun"} 1"#));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_query_batch_catalog_refresh_retry_shares_hedge_budget() {
    use crate::api::native::{
        NamespaceRef, NativeApi, NativeQueryBatchItem, NativeQueryMode, NativeQueryRequest,
    };
    use crate::catalog::Catalog;
    use crate::config::server::{ConfigResolver, ServerConfig};
    use crate::text::FusionStrategy;

    let fixture =
        setup_cold_encrypted_sharded_fixture_named("tenant-hedge-retry", "retry-bkt", "idx", 2, 24)
            .await;

    let hedge_json = r#"{
            "indexing": {
                "straggler_hedge": {
                    "enabled": true,
                    "min_hedge_delay_ms": 15,
                    "max_hedge_delay_ms": 30,
                    "ewma_multiplier_bps": 20000,
                    "ewma_half_life_ms": 2000,
                    "max_hedges_per_request": 1,
                    "max_global_inflight_hedges": 4,
                    "max_queue_delay_ms": 5,
                    "min_headroom_pct": 50
                }
            }
        }"#;
    let cfg = ServerConfig::from_json_str(hedge_json).unwrap();
    let empty_env = std::collections::BTreeMap::<String, String>::new();
    let hedge_cfg = ConfigResolver::new(Some(&cfg), &empty_env)
        .resolve_straggler_hedge_config()
        .unwrap();

    let reader_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reader_codec),
    )));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let reader_engine = Arc::new(
        Engine::with_limits(
            fixture.metadata.clone(),
            reader_blobs.clone(),
            EngineLimits::default(),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_centroid_probes(4)
        .with_rabitq_compact_candidates(Some(24), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
        .with_straggler_hedge_config(hedge_cfg),
    );
    let reader_api = Arc::new(
        Api::new(
            reader_engine,
            fixture.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "api-hedge-retry".into(),
            },
        )
        .unwrap(),
    );
    let native = Arc::new(NativeApi::new(reader_api.clone()));
    let ns_ref = NamespaceRef {
        namespace: "retry-bkt".into(),
        index: "idx".into(),
    };
    let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
    query_vec[0] = 0.01;
    let base_req = NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(query_vec.clone()),
        text_query: None,
        top_k: 3,
        filter: None,
        fusion: FusionStrategy::default(),
        include_vector: false,
        include_metadata: true,
        include_text: false,
    };

    // Warm read-index cache via a Lexical miss (`from_cache == true` on next batch query)
    // without polluting the vector/rerank cache on `old_shards`.
    let _warm = native
        .query(
            &fixture.principal,
            NativeQueryRequest {
                namespace: ns_ref.clone(),
                mode: NativeQueryMode::Lexical,
                vector: None,
                text_query: Some("warm-cache-miss-token".into()),
                top_k: 1,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    let old_shards = fixture.shards.clone();

    // Gate `old_shards[0]` Stage A primary (`range_gate_shard`) so it spends the single
    // batch hedge (`hedge_launched == 1, hedge_won == 1`), while holding `old_shards[1]`
    // at its Stage B 8-byte offset read (`stage_b_gate_key`).
    reader_blobs
        .range_gate_primary_only
        .store(true, Ordering::SeqCst);
    reader_api
        .engine
        .straggler_hedge_policy()
        .unwrap()
        .set_test_allowed_shards(Some(vec![old_shards[0].index.clone()]));
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(old_shards[0].index.clone());
    reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
    *reader_blobs.stage_b_gate_key.lock().unwrap() = Some(old_shards[1].index.clone());
    let stage_b_hit = reader_blobs.stage_b_entered.notified();
    tokio::pin!(stage_b_hit);
    stage_b_hit.as_mut().enable();

    let native_clone = Arc::clone(&native);
    let principal = fixture.principal.clone();
    let item = NativeQueryBatchItem {
        request: base_req,
        text_fields: None,
        facets: Vec::new(),
    };
    let ns_clone = ns_ref.clone();
    let batch_task = tokio::spawn(async move {
        native_clone
            .query_batch(
                &principal,
                &ns_clone,
                vec![item],
                ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
            )
            .await
    });

    let hedge_deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let prom_mid = String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
        if stage_event_count(&prom_mid, "hedge_won") >= 1 {
            assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
            break;
        }
        if batch_task.is_finished() {
            let outcome = batch_task.await.unwrap();
            panic!(
                "batch_task finished unexpectedly before hedge won: outcome={outcome:?}\n{prom_mid}"
            );
        }
        assert!(
            tokio::time::Instant::now() < hedge_deadline,
            "expected attempt 1 hedge to launch and win: {prom_mid}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::timeout(Duration::from_secs(5), stage_b_hit)
        .await
        .expect("old_shards[1] must enter Stage B gate");

    // While `old_shards[1]` is paused, replace `"retry-bkt"/"idx"` in the catalog and seed
    // + checkpoint `new_shards` so `refresh_read_index` resolves the new shards.
    fixture
        .catalog
        .delete_index(fixture.principal.tenant(), "retry-bkt", "idx")
        .await
        .unwrap();
    let new_record = fixture
        .catalog
        .create_sharded_index(
            fixture.principal.tenant(),
            "retry-bkt",
            "idx",
            &fixture.schema,
            Vec::new(),
            2,
        )
        .await
        .unwrap();
    let new_shards = new_record.effective_shards().to_vec();
    let writer_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
    let writer_blobs = Arc::new(CountingReadStore::new(Arc::new(
        ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(writer_codec),
    )));
    let writer_engine = Arc::new(
        Engine::new(fixture.metadata.clone(), writer_blobs)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let total_docs = s3v_index::MIN_RECORDS.max(256);
    for (s, id) in new_shards.iter().enumerate() {
        let w = writer_engine
            .claim_writer(&fixture.principal, id, "w-fresh")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(16) {
            let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; fixture.schema.dimension];
                    vector[0] = if row == 0 {
                        0.05 * (s as f32 + 1.0)
                    } else {
                        (row + 1) as f32
                    };
                    vector[1] = (row % 7) as f32;
                    Mutation::Upsert {
                        document: Document {
                            key: format!("fresh-s{s}-doc-{row:04}"),
                            vector,
                            text: None,
                            metadata: BTreeMap::from([(
                                "pad".into(),
                                serde_json::json!("p".repeat(320)),
                            )]),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(
                    &fixture.principal,
                    id,
                    &w,
                    &format!("fresh-{s}-{start}"),
                    mutations,
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&fixture.principal, id, &w, 0)
            .await
            .unwrap();
    }

    // Now arm `old_shards[1]` to fail with NotFound on its subsequent Stage B metadata read
    // (triggering `refresh_read_index`), and arm `new_shards[0]` slow gate for Attempt 2.
    reader_blobs.release_and_clear_range_gate();
    reader_api
        .engine
        .straggler_hedge_policy()
        .unwrap()
        .set_test_allowed_shards(Some(vec![new_shards[0].index.clone()]));
    *reader_blobs.range_not_found_shard.lock().unwrap() = Some(old_shards[1].index.clone());
    *reader_blobs.range_gate_shard.lock().unwrap() = Some(new_shards[0].index.clone());
    reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
    reader_blobs.stage_b_release.notify_waiters();

    let retry_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let prom_retry =
            String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
        if stage_event_count(&prom_retry, "hedge_budget_exhausted") >= 1 {
            assert_eq!(stage_event_count(&prom_retry, "hedge_launched"), 1);
            reader_blobs.release_and_clear_range_gate();
            break;
        }
        assert!(
            tokio::time::Instant::now() < retry_deadline,
            "expected catalog-refresh retry attempt 2 to hit hedge_budget_exhausted: {prom_retry}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let batch_res = tokio::time::timeout(Duration::from_secs(5), batch_task)
        .await
        .expect("catalog-refresh retry completes")
        .unwrap()
        .unwrap();
    assert_eq!(batch_res.results.len(), 1);
    assert!(
        batch_res.results[0]
            .hits
            .iter()
            .any(|h| h.key.starts_with("fresh-s")),
        "retry must return docs from refreshed index: {:?}",
        batch_res.results[0].hits
    );
    let prom_end = String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(
        stage_event_count(&prom_end, "hedge_launched"),
        1,
        "catalog-refresh retry must share the same batch hedge budget (expected 1 launch total): {prom_end}"
    );
    assert_eq!(stage_event_count(&prom_end, "hedge_budget_exhausted"), 1);
}

#[tokio::test]
async fn fenced_sharded_entrypoints_reload_authoritative_record_after_cache_eviction() {
    use crate::{
        api::ApiConfig,
        catalog::ObjectCatalog,
        metadata::object::ObjectMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use s3v_catalog::Catalog;
    use s3v_format::ShardRouting;

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(store.clone(), "h1-unit", None).unwrap());
    let catalog =
        Arc::new(ObjectCatalog::new(store.clone(), "h1-unit", None, metadata.clone()).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs));
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "h1-test-writer".into(),
            },
        )
        .unwrap(),
    );
    let principal = Principal::local("tenant-h1-unit".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let v1 = catalog
        .create_sharded_index_with_virtual_partitions(
            principal.tenant(),
            "bkt",
            "idx",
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
    let staged = catalog
        .prepare_index_rebalance(principal.tenant(), "bkt", "idx", 1, "h1-tok", &plan)
        .await
        .unwrap();
    let cutover = catalog
        .begin_index_rebalance_cutover(
            principal.tenant(),
            "bkt",
            "idx",
            1,
            "h1-tok",
            staged.pending.executor_epoch,
        )
        .await
        .unwrap();
    let v2 = catalog
        .commit_index_rebalance(
            principal.tenant(),
            "bkt",
            "idx",
            1,
            "h1-tok",
            cutover.executor_epoch,
        )
        .await
        .unwrap();

    // Evict both index_cache and fence.authoritative before calling fenced entrypoints with stale v1.
    api.invalidate_cached_index(principal.tenant(), "bkt", "idx");
    api.clear_rebalance_fence_key(principal.tenant(), "bkt", "idx");

    let moved_key = (0..500usize)
        .map(|i| format!("h1-key-{i:04}"))
        .find(|k| v1.shard_for_key(k) != v2.shard_for_key(k))
        .expect("expected key whose owner changed in 4 -> 8 expansion");
    let old_shard_idx = v1.shard_for_key(&moved_key);
    let new_shard_idx = v2.shard_for_key(&moved_key);
    let doc = Document {
        key: moved_key.clone(),
        vector: vec![1.0, 0.0, 0.0, 0.0],
        metadata: BTreeMap::new(),
        text: None,
    };

    write_mutations_sharded(
        &api,
        &principal,
        &v1,
        "h1-client-write-1",
        vec![Mutation::Upsert {
            document: doc.clone(),
        }],
        false,
        true,
    )
    .await
    .unwrap();

    let old_snap = engine
        .read(&principal, &v1.shard_ids[old_shard_idx])
        .await
        .unwrap();
    assert!(
        !old_snap.records.contains_key(&moved_key),
        "write with stale v1 snapshot after eviction must NOT land on old shard {old_shard_idx}"
    );
    let new_snap = engine
        .read(&principal, &v2.shard_ids[new_shard_idx])
        .await
        .unwrap();
    assert!(
        new_snap.records.contains_key(&moved_key),
        "write with stale v1 snapshot after eviction must reload v2 and land on new shard {new_shard_idx}"
    );

    // Repeat eviction and pass stale v1 to get_vectors_sharded.
    api.invalidate_cached_index(principal.tenant(), "bkt", "idx");
    api.clear_rebalance_fence_key(principal.tenant(), "bkt", "idx");
    let mut stage = VectorReadStage::default();
    let got = get_vectors_sharded(
        &api,
        &principal,
        &v1,
        std::slice::from_ref(&moved_key),
        &mut stage,
    )
    .await
    .unwrap();
    assert_eq!(got.get(&moved_key).map(|v| &v.document), Some(&doc));
}

#[test]
fn m_01_logical_idempotency_receipt_enforces_attempt_and_size_bounds() {
    let mk_attempt = |version: u64, key_len: usize| LogicalIdempotencyAttempt {
        map_version: version,
        chunks: vec![LogicalIdempotencyChunk {
            shard_id: IndexId {
                tenant: "t".into(),
                index: "shard-0".into(),
            },
            write_id: format!("w-{version}"),
            digest: "00".repeat(32),
            keys: vec!["k".repeat(key_len)],
        }],
    };

    let at_limit = LogicalIdempotencyReceipt {
        digest: "11".repeat(32),
        completed: false,
        attempts: (1..=MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS as u64)
            .map(|v| mk_attempt(v, 8))
            .collect(),
    };
    let encoded = encode_logical_receipt(&at_limit).expect("at-limit receipt encodes");
    let decoded = decode_logical_receipt(&encoded).expect("at-limit receipt decodes");
    assert_eq!(decoded.attempts.len(), MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS);

    let too_many_attempts = LogicalIdempotencyReceipt {
        digest: "11".repeat(32),
        completed: false,
        attempts: (1..=(MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS as u64 + 1))
            .map(|v| mk_attempt(v, 4))
            .collect(),
    };
    assert!(matches!(
        encode_logical_receipt(&too_many_attempts),
        Err(Error::Invalid(_))
    ));
    let too_many_raw = serde_json::to_vec(&too_many_attempts).unwrap();
    assert!(matches!(
        decode_logical_receipt(&too_many_raw),
        Err(Error::Corrupt(_))
    ));

    let oversized = LogicalIdempotencyReceipt {
        digest: "11".repeat(32),
        completed: false,
        attempts: vec![mk_attempt(1, MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES)],
    };
    assert!(matches!(
        encode_logical_receipt(&oversized),
        Err(Error::Invalid(_))
    ));
    let oversized_raw = vec![b'{'; MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES + 1];
    assert!(matches!(
        decode_logical_receipt(&oversized_raw),
        Err(Error::Corrupt(_))
    ));

    use std::io::Write;
    let mut bounded = BoundedVecWriter {
        buf: Vec::new(),
        max_bytes: 16,
    };
    bounded.write_all(b"0123456789abcdef").unwrap();
    let err = bounded.write_all(b"x").unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::WriteZero);
    assert_eq!(bounded.buf.len(), 16);
}

#[tokio::test]
async fn m_02_write_fenced_engine_preserves_capacity_error_direct_and_queued() {
    use crate::{
        api::ApiConfig,
        catalog::ObjectCatalog,
        engine::EngineLimits,
        metadata::object::ObjectMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use s3v_catalog::Catalog;
    use std::time::Duration;

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(store.clone(), "m02-unit", None).unwrap());
    let catalog =
        Arc::new(ObjectCatalog::new(store.clone(), "m02-unit", None, metadata.clone()).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 1,
                cpu_tasks: 1,
                background_operations: 1,
            },
        )
        .unwrap(),
    );
    let principal = Principal::local("tenant-m02-unit".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let rec = catalog
        .create_index(principal.tenant(), "bkt", "idx", &schema)
        .await
        .unwrap();

    let doc = Document {
        key: "k-m02".into(),
        vector: vec![1.0, 0.0, 0.0, 0.0],
        metadata: BTreeMap::new(),
        text: None,
    };
    let make_cfg = || ApiConfig {
        region: "us-east-1".into(),
        account_id: "000000000000".into(),
        writer_owner: "m02-writer".into(),
    };
    let direct_api = Arc::new(Api::new(engine.clone(), catalog.clone(), make_cfg()).unwrap());
    let queued_api = Arc::new(
        Api::new(engine.clone(), catalog, make_cfg())
            .unwrap()
            .with_group_commit_queue(Duration::from_millis(1), 64 * 1024),
    );

    // Hold the sole Engine::operations permit so commit_mutations_inner returns Error::Capacity.
    let _permit = engine.admit().unwrap();
    let direct_err = direct_api
        .write_fenced_engine(
            &principal,
            &rec.id,
            "m02-direct",
            vec![Mutation::Upsert {
                document: doc.clone(),
            }],
            Some(64),
            false,
            None,
            None,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(direct_err, Error::Capacity(_)),
        "direct write_fenced_engine must preserve Error::Capacity, got {direct_err:?}"
    );

    let queued_err = queued_api
        .write_fenced_engine(
            &principal,
            &rec.id,
            "m02-queued",
            vec![Mutation::Upsert { document: doc }],
            Some(64),
            false,
            None,
            None,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(queued_err, Error::Capacity(_)),
        "queued write_fenced_engine must preserve Error::Capacity, got {queued_err:?}"
    );
}

#[tokio::test]
async fn m6_02_sharded_list_vectors_retained_page_capacity_returns_429_with_metrics_and_recovers() {
    use crate::{
        catalog::{Catalog, ObjectCatalog},
        metadata::object::ObjectMetadata,
    };
    use serde_json::json;

    let store = Arc::new(InMemory::new());
    let meta = Arc::new(ObjectMetadata::new(store.clone(), "m6-02", None).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
    let catalog = Arc::new(
        ObjectCatalog::new(store, "m6-02", None, meta.clone())
            .unwrap()
            .with_bucket_pool(vec!["p0".into(), "p1".into()]),
    );
    let engine = Arc::new(
        Engine::new(meta, blobs)
            .with_decoded_wal_batch_budget(64 * 1024)
            .unwrap(),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "m602-writer".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api.clone());
    let principal = Principal::local("tenant-m6-02".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "bkt")
        .await
        .unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let ns = crate::api::native::NamespaceRef {
        namespace: "bkt".into(),
        index: "idx".into(),
    };
    let sharded = native
        .create_namespace_with_virtual_partitions(
            &principal,
            &ns,
            &schema,
            vec!["blob".to_string()],
            2,
            16,
            s3v_format::ShardRouting::KeyHash,
        )
        .await
        .unwrap();

    // `document_charge` applies an 8x metadata multiplier: 1.3 KiB metadata ≈ 10.8 KiB charge.
    // 3 docs on shard 0 (~32.5 KiB retained) + 1 on shard 1 (~10.9 KiB) fit inside 64 KiB solo,
    // while holding shard 0's 3-doc page (~32.5 KiB) leaves ~31.5 KiB and rejects ListVectors (429).
    let shard0_keys: Vec<String> = (0..1000usize)
        .map(|i| format!("m602-k-{i:04}"))
        .filter(|k| sharded.shard_for_key(k) == 0)
        .take(3)
        .collect();
    let shard1_keys: Vec<String> = (0..1000usize)
        .map(|i| format!("m602-k-{i:04}"))
        .filter(|k| sharded.shard_for_key(k) == 1)
        .take(1)
        .collect();
    let large_pad = "x".repeat(1300);
    let mut vectors = Vec::new();
    for key in shard0_keys.iter().chain(shard1_keys.iter()) {
        vectors.push(json!({
            "key": key,
            "data": { "float32": [1.0, 0.0, 0.0, 0.0] },
            "metadata": { "blob": large_pad },
        }));
    }
    let put_body = serde_json::to_vec(&json!({
        "vectorBucketName": "bkt",
        "indexName": "idx",
        "vectors": vectors,
    }))
    .unwrap();
    let put_resp = api
        .dispatch_authenticated(&principal, "m602-seed", "PutVectors", &put_body, None)
        .await;
    assert_eq!(
        put_resp.status, 200,
        "seed PutVectors failed: {}",
        put_resp.body
    );

    // Hold shard 0's retained page (~32.5 KiB of the 64 KiB budget) alive across ListVectors.
    let cut = engine
        .select_list_snapshot(&principal, &sharded.shard_ids[0])
        .await
        .unwrap();
    let held_page = engine
        .read_vector_page(&principal, &sharded.shard_ids[0], &cut, "", 3)
        .await
        .unwrap();
    assert_eq!(held_page.len(), 3);

    let list_body = serde_json::to_vec(&json!({
        "vectorBucketName": "bkt",
        "indexName": "idx",
        "maxResults": 10,
        "returnMetadata": true,
    }))
    .unwrap();
    let rejected = api
        .dispatch_authenticated(&principal, "m602-list-1", "ListVectors", &list_body, None)
        .await;
    assert_eq!(
        rejected.status, 429,
        "sharded ListVectors under retained-page capacity exhaustion must return 429: status={} error={:?} body={}",
        rejected.status, rejected.error_code, rejected.body
    );
    assert_eq!(rejected.error_code, Some("TooManyRequestsException"));

    let metrics_text = engine.metrics().render_prometheus_text().unwrap();
    let metric_at_least_one = |prefix: &str| {
        metrics_text.lines().any(|line| {
            line.strip_prefix(prefix)
                .and_then(|rest| rest.trim().parse::<f64>().ok())
                .is_some_and(|val| val >= 1.0)
        })
    };
    assert!(
        metric_at_least_one("s3search_operations_total{operation=\"read\",outcome=\"capacity\"}"),
        "expected read capacity outcome metric >= 1: {metrics_text}"
    );
    assert!(
        metric_at_least_one("s3search_decoded_wal_batch_reservations_total{outcome=\"rejected\"}"),
        "expected rejected WAL batch reservation metric >= 1: {metrics_text}"
    );

    // Releasing the held page restores headroom so retrying ListVectors succeeds.
    drop(held_page);
    let retry = api
        .dispatch_authenticated(&principal, "m602-list-2", "ListVectors", &list_body, None)
        .await;
    assert_eq!(
        retry.status, 200,
        "ListVectors retry after releasing page must succeed: status={} body={}",
        retry.status, retry.body
    );
    let listed_keys: Vec<&str> = retry.body["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap())
        .collect();
    assert_eq!(listed_keys.len(), 4);
}

#[test]
fn wave_overlap_healthy_checks_workspace_and_hydration_thresholds() {
    use s3v_query::snapshot::ColdHydrationPressure;
    let base = crate::api::wave_policy::WavePressure {
        operation_headroom: 16,
        max_operations: 16,
        cpu_headroom: 16,
        cpu_tasks: 16,
        workspace_headroom_bytes: 1_000,
        workspace_limit_bytes: 1_000,
        pool_used_bytes: 0,
        pool_limit_bytes: 1_000,
        hydration: ColdHydrationPressure::default(),
        queue_delay: Duration::ZERO,
    };
    for (name, limit, headroom, expected) in [
        ("unbounded_workspace", 0usize, 0usize, true),
        ("below_25_pct", 1_000, 249, false),
        ("at_25_pct", 1_000, 250, true),
        ("between_25_and_50_pct", 1_000, 300, true),
        ("at_50_pct", 1_000, 500, true),
        ("full_headroom", 1_000, 1_000, true),
    ] {
        let mut pressure = base;
        pressure.workspace_limit_bytes = limit;
        pressure.workspace_headroom_bytes = headroom;
        assert_eq!(
            super::super::is_wave_overlap_healthy(pressure),
            expected,
            "workspace case={name}"
        );
    }
    for (name, hydration, expected) in [
        ("default_unbounded", ColdHydrationPressure::default(), true),
        (
            "healthy_hydration",
            ColdHydrationPressure {
                leader_headroom: 2,
                leader_limit: 8,
                metadata_headroom: 2,
                metadata_limit: 8,
                non_metadata_bytes_used: 74,
                non_metadata_bytes_limit: 100,
                total_bytes_used: 74,
                total_bytes_limit: 100,
                active_waiters: 0,
            },
            true,
        ),
        (
            "active_waiter",
            ColdHydrationPressure {
                leader_headroom: 8,
                leader_limit: 8,
                active_waiters: 1,
                ..Default::default()
            },
            false,
        ),
        (
            "leader_below_25_pct",
            ColdHydrationPressure {
                leader_headroom: 24,
                leader_limit: 100,
                ..Default::default()
            },
            false,
        ),
        (
            "metadata_below_25_pct",
            ColdHydrationPressure {
                metadata_headroom: 24,
                metadata_limit: 100,
                ..Default::default()
            },
            false,
        ),
        (
            "non_metadata_bytes_at_75_pct",
            ColdHydrationPressure {
                non_metadata_bytes_used: 75,
                non_metadata_bytes_limit: 100,
                ..Default::default()
            },
            false,
        ),
        (
            "total_bytes_at_75_pct",
            ColdHydrationPressure {
                total_bytes_used: 75,
                total_bytes_limit: 100,
                ..Default::default()
            },
            false,
        ),
    ] {
        let mut pressure = base;
        pressure.hydration = hydration;
        assert_eq!(
            super::super::is_wave_overlap_healthy(pressure),
            expected,
            "hydration case={name}"
        );
    }
}

#[tokio::test]
async fn filtered_expansion_planner_reuses_loaded_global_tree_without_cache_fetch() {
    use crate::{
        checkpoint::{
            GlobalReadTreeManifest, LoadedGlobalReadTree,
            global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
        },
        model::Metric,
    };

    let metadata = Arc::new(MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(Engine::new(metadata, blobs));
    let api = Api::new(
        engine,
        catalog,
        ApiConfig {
            region: "us-east-1".into(),
            account_id: "000000000000".into(),
            writer_owner: "tree-reuse-test".into(),
        },
    )
    .expect("api init");
    let shards: Vec<IndexId> = (0..4)
        .map(|i| IndexId {
            tenant: "t-reuse".into(),
            index: format!("s{i}"),
        })
        .collect();
    let record = IndexRecord {
        bucket: "bucket".into(),
        name: "logical".into(),
        id: shards[0].clone(),
        shard_ids: shards.clone(),
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema: IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        },
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };
    let centers = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.8, 0.6, 0.0, 0.0],
        vec![0.95, 0.31, 0.0, 0.0],
    ];
    let tree = LoadedGlobalReadTree {
        manifest: GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: "t-reuse".into(),
            logical_index: "logical".into(),
            shard_count: 4,
            shard_ids: shards,
            l0_count: 4,
            l0_centers: Vec::new(),
            coarse_shard_routing: vec![vec![0], vec![1], vec![2], vec![3]],
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            partition_map_version: None,
            partition_map_digest: None,
            created_at_ms: 1,
        },
        l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
        l0_centers: centers,
    };
    let mut age_ms = 0u64;
    let planner = super::super::FilteredExpansionPlanner::new(
        &api,
        &record,
        Some(&tree),
        &[1.0, 0.0, 0.0, 0.0],
        &[0],
        None,
        None,
        ReadConsistency::Eventual {
            max_staleness_ms: 10_000,
        },
        &mut age_ms,
        1,
        0,
    )
    .await
    .expect("planner should succeed using pre-loaded tree");
    let ordered: Vec<usize> = planner.plan.remaining.iter().map(|&(idx, _)| idx).collect();
    assert_eq!(
        ordered,
        vec![3, 2, 1],
        "pre-loaded tree must order remaining shards closest-first without cache refetch"
    );
    assert!(
        api.global_tree_cache
            .read()
            .expect("global tree cache lock")
            .slot_version(&("t-reuse", "logical") as &dyn crate::api::GlobalTreeKeyRef)
            == 0,
        "passing Some(tree) must not trigger a cache fetch/insert"
    );
}
