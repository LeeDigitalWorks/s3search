//! Calibrated DigitalOcean Spaces / S3 `ObjectStore` simulator wrapping
//! `object_store::memory::InMemory`.
//!
//! Models configurable per-operation RTT (`get_rtt`, `head_rtt`, `put_rtt`,
//! `list_rtt`, `delete_rtt`), per-bucket concurrency semaphores and token-bucket
//! RPS limits (`bucket_count`: 4, 8, 16), simulated `503 SlowDown` rejections
//! when a bucket saturates, and full per-op / per-bucket telemetry.

use async_trait::async_trait;
use bytes::Bytes;
use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
    path::Path,
};
use parking_lot::Mutex;
use s3search::storage::StripedObjectStore;
use std::{
    fmt,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore},
    time::Instant,
};

/// Latency and per-bucket throttling configuration for [`CalibratedSpacesStore`].
#[derive(Clone, Debug)]
pub struct CalibratedSpacesConfig {
    pub get_rtt: Duration,
    pub head_rtt: Duration,
    pub put_rtt: Duration,
    pub list_rtt: Duration,
    pub delete_rtt: Duration,
    pub bucket_count: usize,
    /// Per-bucket concurrent in-flight operation ceiling before returning `503 SlowDown`.
    pub max_concurrent_per_bucket: Option<usize>,
    /// Per-bucket sustained RPS cap enforced via token bucket before returning `503 SlowDown`.
    pub max_rps_per_bucket: Option<f64>,
    /// Optional explicit token-bucket burst size per bucket.
    /// When `None`, defaults to `(max_rps_per_bucket * 0.1).max(1.0)`.
    pub rps_burst_per_bucket: Option<f64>,
}

impl CalibratedSpacesConfig {
    /// Zero-RTT, uncapped configuration for pure CPU `perf record` profiling.
    pub fn zero_rtt_cpu_profile(bucket_count: usize) -> Self {
        Self {
            get_rtt: Duration::ZERO,
            head_rtt: Duration::ZERO,
            put_rtt: Duration::ZERO,
            list_rtt: Duration::ZERO,
            delete_rtt: Duration::ZERO,
            bucket_count: bucket_count.max(1),
            max_concurrent_per_bucket: None,
            max_rps_per_bucket: None,
            rps_burst_per_bucket: None,
        }
    }

    /// Calibrated DigitalOcean Spaces RTT profile (`4ms` HEAD, `18ms` GET, `22ms` PUT).
    pub fn spaces_realistic(
        bucket_count: usize,
        max_concurrent_per_bucket: Option<usize>,
        max_rps_per_bucket: Option<f64>,
    ) -> Self {
        Self {
            get_rtt: Duration::from_millis(18),
            head_rtt: Duration::from_millis(4),
            put_rtt: Duration::from_millis(22),
            list_rtt: Duration::from_millis(18),
            delete_rtt: Duration::from_millis(18),
            bucket_count: bucket_count.max(1),
            max_concurrent_per_bucket,
            max_rps_per_bucket,
            rps_burst_per_bucket: None,
        }
    }

    pub fn with_rps_burst(mut self, burst: f64) -> Self {
        self.rps_burst_per_bucket = Some(burst.max(1.0));
        self
    }
}

/// Point-in-time snapshot of [`SpacesTelemetry`].
#[derive(Clone, Debug, Default)]
pub struct SpacesTelemetrySnapshot {
    pub get_calls: u64,
    pub get_range_calls: u64,
    pub get_ranges_calls: u64,
    pub get_ranges_segments: u64,
    /// Counts admitted provider RTT operations across calls (distinct from concurrent wall-clock depth).
    pub admitted_rtt_ops: u64,
    pub head_calls: u64,
    pub put_calls: u64,
    pub list_calls: u64,
    pub delete_calls: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub slowdowns_503: u64,
    pub peak_in_flight: usize,
    pub posting_get_calls: u64,
    pub rerank_get_calls: u64,
    pub global_tree_get_calls: u64,
    pub coord_read_calls: u64,
    pub per_bucket_calls: Vec<u64>,
    pub per_bucket_slowdowns_503: Vec<u64>,
}

impl SpacesTelemetrySnapshot {
    /// Total logical read operations (`get_calls + get_ranges_calls`).
    pub fn total_get_ops(&self) -> u64 {
        self.get_calls.saturating_add(self.get_ranges_calls)
    }

    /// Total physical HTTP GET operations (`get_calls + get_ranges_segments`).
    ///
    /// Note: `get_opts` increments `get_calls` for both full GETs and single-range
    /// `get_range` calls (`get_range_calls` is a subset counter), while `get_ranges`
    /// issues one physical HTTP GET per byte-range segment (`get_ranges_segments`).
    pub fn physical_get_ops(&self) -> u64 {
        self.get_calls.saturating_add(self.get_ranges_segments)
    }

    /// Returns `(min_calls, max_calls)` across all configured buckets.
    pub fn bucket_call_min_max(&self) -> (u64, u64) {
        let min = self.per_bucket_calls.iter().copied().min().unwrap_or(0);
        let max = self.per_bucket_calls.iter().copied().max().unwrap_or(0);
        (min, max)
    }
}

/// Lock-free atomic telemetry shared across all buckets of a simulated Spaces pool.
pub struct SpacesTelemetry {
    pub get_calls: AtomicU64,
    pub get_range_calls: AtomicU64,
    pub get_ranges_calls: AtomicU64,
    pub get_ranges_segments: AtomicU64,
    /// Counts admitted provider RTT operations across calls (distinct from concurrent wall-clock depth).
    pub admitted_rtt_ops: AtomicU64,
    pub head_calls: AtomicU64,
    pub put_calls: AtomicU64,
    pub list_calls: AtomicU64,
    pub delete_calls: AtomicU64,
    pub bytes_read: AtomicU64,
    pub bytes_written: AtomicU64,
    pub slowdowns_503: AtomicU64,
    pub in_flight: AtomicUsize,
    pub peak_in_flight: AtomicUsize,
    pub posting_get_calls: AtomicU64,
    pub rerank_get_calls: AtomicU64,
    pub global_tree_get_calls: AtomicU64,
    pub coord_read_calls: AtomicU64,
    pub per_bucket_calls: Vec<AtomicU64>,
    pub per_bucket_slowdowns_503: Vec<AtomicU64>,
}

impl fmt::Debug for SpacesTelemetry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpacesTelemetry")
            .field("snapshot", &self.snapshot())
            .finish()
    }
}

impl SpacesTelemetry {
    pub fn new(bucket_count: usize) -> Self {
        let count = bucket_count.max(1);
        let mut per_bucket_calls = Vec::with_capacity(count);
        let mut per_bucket_slowdowns_503 = Vec::with_capacity(count);
        for _ in 0..count {
            per_bucket_calls.push(AtomicU64::new(0));
            per_bucket_slowdowns_503.push(AtomicU64::new(0));
        }
        Self {
            get_calls: AtomicU64::new(0),
            get_range_calls: AtomicU64::new(0),
            get_ranges_calls: AtomicU64::new(0),
            get_ranges_segments: AtomicU64::new(0),
            admitted_rtt_ops: AtomicU64::new(0),
            head_calls: AtomicU64::new(0),
            put_calls: AtomicU64::new(0),
            list_calls: AtomicU64::new(0),
            delete_calls: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            slowdowns_503: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
            posting_get_calls: AtomicU64::new(0),
            rerank_get_calls: AtomicU64::new(0),
            global_tree_get_calls: AtomicU64::new(0),
            coord_read_calls: AtomicU64::new(0),
            per_bucket_calls,
            per_bucket_slowdowns_503,
        }
    }

    pub fn reset(&self) {
        self.get_calls.store(0, Ordering::SeqCst);
        self.get_range_calls.store(0, Ordering::SeqCst);
        self.get_ranges_calls.store(0, Ordering::SeqCst);
        self.get_ranges_segments.store(0, Ordering::SeqCst);
        self.admitted_rtt_ops.store(0, Ordering::SeqCst);
        self.head_calls.store(0, Ordering::SeqCst);
        self.put_calls.store(0, Ordering::SeqCst);
        self.list_calls.store(0, Ordering::SeqCst);
        self.delete_calls.store(0, Ordering::SeqCst);
        self.bytes_read.store(0, Ordering::SeqCst);
        self.bytes_written.store(0, Ordering::SeqCst);
        self.slowdowns_503.store(0, Ordering::SeqCst);
        self.peak_in_flight
            .store(self.in_flight.load(Ordering::SeqCst), Ordering::SeqCst);
        self.posting_get_calls.store(0, Ordering::SeqCst);
        self.rerank_get_calls.store(0, Ordering::SeqCst);
        self.global_tree_get_calls.store(0, Ordering::SeqCst);
        self.coord_read_calls.store(0, Ordering::SeqCst);
        for slot in &self.per_bucket_calls {
            slot.store(0, Ordering::SeqCst);
        }
        for slot in &self.per_bucket_slowdowns_503 {
            slot.store(0, Ordering::SeqCst);
        }
    }

    pub fn snapshot(&self) -> SpacesTelemetrySnapshot {
        SpacesTelemetrySnapshot {
            get_calls: self.get_calls.load(Ordering::SeqCst),
            get_range_calls: self.get_range_calls.load(Ordering::SeqCst),
            get_ranges_calls: self.get_ranges_calls.load(Ordering::SeqCst),
            get_ranges_segments: self.get_ranges_segments.load(Ordering::SeqCst),
            admitted_rtt_ops: self.admitted_rtt_ops.load(Ordering::SeqCst),
            head_calls: self.head_calls.load(Ordering::SeqCst),
            put_calls: self.put_calls.load(Ordering::SeqCst),
            list_calls: self.list_calls.load(Ordering::SeqCst),
            delete_calls: self.delete_calls.load(Ordering::SeqCst),
            bytes_read: self.bytes_read.load(Ordering::SeqCst),
            bytes_written: self.bytes_written.load(Ordering::SeqCst),
            slowdowns_503: self.slowdowns_503.load(Ordering::SeqCst),
            peak_in_flight: self.peak_in_flight.load(Ordering::SeqCst),
            posting_get_calls: self.posting_get_calls.load(Ordering::SeqCst),
            rerank_get_calls: self.rerank_get_calls.load(Ordering::SeqCst),
            global_tree_get_calls: self.global_tree_get_calls.load(Ordering::SeqCst),
            coord_read_calls: self.coord_read_calls.load(Ordering::SeqCst),
            per_bucket_calls: self
                .per_bucket_calls
                .iter()
                .map(|c| c.load(Ordering::SeqCst))
                .collect(),
            per_bucket_slowdowns_503: self
                .per_bucket_slowdowns_503
                .iter()
                .map(|c| c.load(Ordering::SeqCst))
                .collect(),
        }
    }

    fn record_bucket_call(&self, bucket: usize) {
        if let Some(slot) = self.per_bucket_calls.get(bucket) {
            slot.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_slowdown(&self, bucket: usize) {
        self.slowdowns_503.fetch_add(1, Ordering::Relaxed);
        if let Some(slot) = self.per_bucket_slowdowns_503.get(bucket) {
            slot.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_read_path_class(&self, path: &Path) {
        let key = path.as_ref();
        if key.contains("/l1-postings/") || key.contains("/postings/") {
            self.posting_get_calls.fetch_add(1, Ordering::Relaxed);
        } else if key.contains("/l1-rerank/") || key.contains("/rerank/") {
            self.rerank_get_calls.fetch_add(1, Ordering::Relaxed);
        } else if key.contains("/global-trees/") {
            self.global_tree_get_calls.fetch_add(1, Ordering::Relaxed);
        } else if key.starts_with("s3search-coordination/") {
            self.coord_read_calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn enter_in_flight(self: &Arc<Self>) -> InFlightGuard {
        let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        self.peak_in_flight.fetch_max(cur, Ordering::AcqRel);
        InFlightGuard {
            telemetry: Arc::clone(self),
        }
    }
}

struct InFlightGuard {
    telemetry: Arc<SpacesTelemetry>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.telemetry.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

struct TokenBucketState {
    tokens: f64,
    capacity: f64,
    rate_per_sec: f64,
    last_refill: Instant,
}

struct BucketTokenBucket {
    state: Mutex<TokenBucketState>,
}

impl BucketTokenBucket {
    fn new(rate_per_sec: f64, burst: f64) -> Self {
        let cap = burst.max(1.0);
        Self {
            state: Mutex::new(TokenBucketState {
                tokens: cap,
                capacity: cap,
                rate_per_sec: rate_per_sec.max(1.0),
                last_refill: Instant::now(),
            }),
        }
    }

    fn try_take(&self, cost: f64) -> bool {
        let mut guard = self.state.lock();
        let now = Instant::now();
        let elapsed = now
            .saturating_duration_since(guard.last_refill)
            .as_secs_f64();
        if elapsed > 0.0 {
            guard.tokens = (guard.tokens + elapsed * guard.rate_per_sec).min(guard.capacity);
            guard.last_refill = now;
        }
        if guard.tokens >= cost {
            guard.tokens -= cost;
            true
        } else {
            false
        }
    }
}

struct BucketLimiter {
    semaphore: Option<Arc<Semaphore>>,
    token_bucket: Option<BucketTokenBucket>,
}

impl BucketLimiter {
    fn from_config(config: &CalibratedSpacesConfig) -> Self {
        let semaphore = config
            .max_concurrent_per_bucket
            .map(|cap| Arc::new(Semaphore::new(cap.max(1))));
        let token_bucket = config.max_rps_per_bucket.map(|rps| {
            let burst = config
                .rps_burst_per_bucket
                .unwrap_or_else(|| (rps * 0.1).max(1.0));
            BucketTokenBucket::new(rps, burst)
        });
        Self {
            semaphore,
            token_bucket,
        }
    }

    fn try_admit(&self) -> Option<Option<OwnedSemaphorePermit>> {
        let permit = match &self.semaphore {
            Some(sem) => Some(Arc::clone(sem).try_acquire_owned().ok()?),
            None => None,
        };
        if let Some(tb) = &self.token_bucket
            && !tb.try_take(1.0)
        {
            return None;
        }
        Some(permit)
    }
}

struct BucketPermitGuard {
    _permit: Option<OwnedSemaphorePermit>,
    _in_flight: InFlightGuard,
}

fn slowdown_503_error(bucket_idx: usize, op: &'static str) -> object_store::Error {
    object_store::Error::Generic {
        store: "CalibratedSpacesStore",
        source: Box::new(std::io::Error::other(format!(
            "503 SlowDown: simulated Spaces bucket {bucket_idx} saturated on {op}"
        ))),
    }
}

/// Extracts the physical shard/index ID from an object path, matching
/// [`StripedObjectStore::bucket_index_for_path`].
pub fn index_id_for_path(path: &Path) -> Option<&str> {
    let mut parts = path.as_ref().split('/');
    match parts.next()? {
        "v1" => {
            if parts.next()? == "tenants" && parts.next().is_some() && parts.next()? == "indexes" {
                parts.next().filter(|id| !id.is_empty())
            } else {
                None
            }
        }
        "s3search-coordination" => {
            if parts.next()? == "v1"
                && parts.next().is_some()
                && parts.next().is_some()
                && matches!(
                    parts.next()?,
                    "slot-control" | "head" | "writer-lease" | "requests" | "request-members"
                )
            {
                parts.next().filter(|id| !id.is_empty())
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Deterministically maps an object path to a bucket ordinal in `0..bucket_count`.
pub fn route_bucket_for_path(path: &Path, bucket_count: usize) -> usize {
    if bucket_count <= 1 {
        return 0;
    }
    match index_id_for_path(path) {
        Some(index_id) => s3v_format::bucket_index_for_index(index_id, bucket_count),
        None => 0,
    }
}

/// Calibrated Spaces / S3 `ObjectStore` simulator backed by `InMemory`.
///
/// Can be used either directly as a single `Arc<dyn ObjectStore>` (routing keys
/// by shard/prefix across `config.bucket_count` virtual bucket limiters) OR as
/// physical per-bucket backends composed inside [`StripedObjectStore`].
#[derive(Clone)]
pub struct CalibratedSpacesStore {
    inner: Arc<InMemory>,
    config: CalibratedSpacesConfig,
    fixed_bucket: Option<usize>,
    limiters: Arc<Vec<BucketLimiter>>,
    telemetry: Arc<SpacesTelemetry>,
}

impl fmt::Debug for CalibratedSpacesStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CalibratedSpacesStore")
            .field("config", &self.config)
            .field("fixed_bucket", &self.fixed_bucket)
            .finish()
    }
}

impl fmt::Display for CalibratedSpacesStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.fixed_bucket {
            Some(ord) => write!(
                f,
                "CalibratedSpacesStore(bucket={ord}/{})",
                self.config.bucket_count
            ),
            None => write!(
                f,
                "CalibratedSpacesStore(buckets={})",
                self.config.bucket_count
            ),
        }
    }
}

impl CalibratedSpacesStore {
    /// Creates a standalone calibrated simulator wrapping a fresh `InMemory` store.
    pub fn new(config: CalibratedSpacesConfig) -> Self {
        Self::with_inner(Arc::new(InMemory::new()), config)
    }

    /// Creates a standalone calibrated simulator wrapping an existing `InMemory` store.
    pub fn with_inner(inner: Arc<InMemory>, config: CalibratedSpacesConfig) -> Self {
        let bucket_count = config.bucket_count.max(1);
        let limiters = Arc::new(
            (0..bucket_count)
                .map(|_| BucketLimiter::from_config(&config))
                .collect(),
        );
        let telemetry = Arc::new(SpacesTelemetry::new(bucket_count));
        Self {
            inner,
            config,
            fixed_bucket: None,
            limiters,
            telemetry,
        }
    }

    /// Partitions all objects from a seeded master `InMemory` store into
    /// `config.bucket_count` physical `InMemory` buckets wrapped in
    /// [`CalibratedSpacesStore`] and composed via real [`StripedObjectStore`].
    ///
    /// Uses zero-copy `Bytes` references so re-partitioning across `4`/`8`/`16`
    /// buckets takes only milliseconds without re-seeding shards.
    pub async fn build_striped_from_master(
        master: &InMemory,
        config: CalibratedSpacesConfig,
    ) -> (Arc<StripedObjectStore>, Arc<SpacesTelemetry>) {
        let bucket_count = config.bucket_count.max(1);
        let raw_buckets: Vec<Arc<InMemory>> = (0..bucket_count)
            .map(|_| Arc::new(InMemory::new()))
            .collect();
        let limiters = Arc::new(
            (0..bucket_count)
                .map(|_| BucketLimiter::from_config(&config))
                .collect(),
        );
        let telemetry = Arc::new(SpacesTelemetry::new(bucket_count));

        let bucket_stores: Vec<Arc<dyn ObjectStore>> = raw_buckets
            .iter()
            .enumerate()
            .map(|(ord, mem)| {
                Arc::new(Self {
                    inner: Arc::clone(mem),
                    config: config.clone(),
                    fixed_bucket: Some(ord),
                    limiters: Arc::clone(&limiters),
                    telemetry: Arc::clone(&telemetry),
                }) as Arc<dyn ObjectStore>
            })
            .collect();
        let striped = Arc::new(
            StripedObjectStore::new(bucket_stores).expect("non-empty calibrated striped buckets"),
        );

        let metas: Vec<ObjectMeta> = master
            .list(None)
            .try_collect()
            .await
            .expect("list master InMemory store");
        for meta in metas {
            let payload = master
                .get(&meta.location)
                .await
                .expect("read master object")
                .bytes()
                .await
                .expect("collect master object bytes");
            let ord = striped.bucket_index_for_path(&meta.location);
            raw_buckets[ord]
                .put(&meta.location, PutPayload::from_bytes(payload))
                .await
                .expect("seed physical bucket object");
        }

        (striped, telemetry)
    }

    pub fn telemetry(&self) -> Arc<SpacesTelemetry> {
        Arc::clone(&self.telemetry)
    }

    fn bucket_for(&self, location: &Path) -> usize {
        match self.fixed_bucket {
            Some(ord) => ord,
            None => route_bucket_for_path(location, self.config.bucket_count),
        }
    }

    fn bucket_for_optional(&self, prefix: Option<&Path>) -> usize {
        match self.fixed_bucket {
            Some(ord) => ord,
            None => match prefix {
                Some(path) => route_bucket_for_path(path, self.config.bucket_count),
                None => 0,
            },
        }
    }

    fn admit_bucket(
        &self,
        bucket: usize,
        op: &'static str,
    ) -> object_store::Result<BucketPermitGuard> {
        self.telemetry.record_bucket_call(bucket);
        let limiter = &self.limiters[bucket];
        match limiter.try_admit() {
            Some(permit) => Ok(BucketPermitGuard {
                _permit: permit,
                _in_flight: self.telemetry.enter_in_flight(),
            }),
            None => {
                self.telemetry.record_slowdown(bucket);
                Err(slowdown_503_error(bucket, op))
            }
        }
    }

    async fn apply_rtt(rtt: Duration) {
        if !rtt.is_zero() {
            tokio::time::sleep(rtt).await;
        }
    }
}

#[async_trait]
impl ObjectStore for CalibratedSpacesStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let bucket = self.bucket_for(location);
        let _guard = self.admit_bucket(bucket, "PUT")?;
        self.telemetry.put_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .admitted_rtt_ops
            .fetch_add(1, Ordering::Relaxed);
        let written = payload.content_length() as u64;
        Self::apply_rtt(self.config.put_rtt).await;
        let res = self.inner.put_opts(location, payload, opts).await?;
        self.telemetry
            .bytes_written
            .fetch_add(written, Ordering::Relaxed);
        Ok(res)
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        let bucket = self.bucket_for(location);
        let _guard = self.admit_bucket(bucket, "PUT_MULTIPART")?;
        self.telemetry.put_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .admitted_rtt_ops
            .fetch_add(1, Ordering::Relaxed);
        Self::apply_rtt(self.config.put_rtt).await;
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let bucket = self.bucket_for(location);
        let is_head = options.head;
        let is_range = options.range.is_some();
        let op = if is_head {
            "HEAD"
        } else if is_range {
            "GET_RANGE"
        } else {
            "GET"
        };
        let _guard = self.admit_bucket(bucket, op)?;
        if is_head {
            self.telemetry.head_calls.fetch_add(1, Ordering::Relaxed);
            self.telemetry
                .admitted_rtt_ops
                .fetch_add(1, Ordering::Relaxed);
            Self::apply_rtt(self.config.head_rtt).await;
            return self.inner.get_opts(location, options).await;
        }

        self.telemetry.get_calls.fetch_add(1, Ordering::Relaxed);
        if is_range {
            self.telemetry
                .get_range_calls
                .fetch_add(1, Ordering::Relaxed);
        }
        self.telemetry
            .admitted_rtt_ops
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry.record_read_path_class(location);
        Self::apply_rtt(self.config.get_rtt).await;
        let res = self.inner.get_opts(location, options).await?;
        let bytes = res.range.end.saturating_sub(res.range.start);
        self.telemetry
            .bytes_read
            .fetch_add(bytes, Ordering::Relaxed);
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let bucket = self.bucket_for(location);
        let _guard = self.admit_bucket(bucket, "GET_RANGES")?;
        self.telemetry
            .get_ranges_calls
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .get_ranges_segments
            .fetch_add(ranges.len() as u64, Ordering::Relaxed);
        // Each `get_ranges` call is executed as one concurrent RTT batch (`1 * get_rtt`).
        self.telemetry
            .admitted_rtt_ops
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry.record_read_path_class(location);
        Self::apply_rtt(self.config.get_rtt).await;
        let chunks = self.inner.get_ranges(location, ranges).await?;
        let bytes: u64 = chunks.iter().map(|b| b.len() as u64).sum();
        self.telemetry
            .bytes_read
            .fetch_add(bytes, Ordering::Relaxed);
        Ok(chunks)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let this = self.clone();
        locations
            .and_then(move |location| {
                let this = this.clone();
                async move {
                    let bucket = this.bucket_for(&location);
                    let _guard = this.admit_bucket(bucket, "DELETE")?;
                    this.telemetry.delete_calls.fetch_add(1, Ordering::Relaxed);
                    this.telemetry
                        .admitted_rtt_ops
                        .fetch_add(1, Ordering::Relaxed);
                    Self::apply_rtt(this.config.delete_rtt).await;
                    this.inner.delete(&location).await?;
                    Ok(location)
                }
            })
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let bucket = self.bucket_for_optional(prefix);
        let this = self.clone();
        let owned_prefix = prefix.cloned();
        stream::once(async move {
            let _guard = this.admit_bucket(bucket, "LIST")?;
            this.telemetry.list_calls.fetch_add(1, Ordering::Relaxed);
            this.telemetry
                .admitted_rtt_ops
                .fetch_add(1, Ordering::Relaxed);
            Self::apply_rtt(this.config.list_rtt).await;
            Ok::<_, object_store::Error>(this.inner.list(owned_prefix.as_ref()))
        })
        .try_flatten()
        .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let bucket = self.bucket_for_optional(prefix);
        let this = self.clone();
        let owned_prefix = prefix.cloned();
        let owned_offset = offset.clone();
        stream::once(async move {
            let _guard = this.admit_bucket(bucket, "LIST_OFFSET")?;
            this.telemetry.list_calls.fetch_add(1, Ordering::Relaxed);
            this.telemetry
                .admitted_rtt_ops
                .fetch_add(1, Ordering::Relaxed);
            Self::apply_rtt(this.config.list_rtt).await;
            Ok::<_, object_store::Error>(
                this.inner
                    .list_with_offset(owned_prefix.as_ref(), &owned_offset),
            )
        })
        .try_flatten()
        .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let bucket = self.bucket_for_optional(prefix);
        let _guard = self.admit_bucket(bucket, "LIST_DELIM")?;
        self.telemetry.list_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .admitted_rtt_ops
            .fetch_add(1, Ordering::Relaxed);
        Self::apply_rtt(self.config.list_rtt).await;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        let bucket = self.bucket_for(to);
        let _guard = self.admit_bucket(bucket, "COPY")?;
        self.telemetry.put_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .admitted_rtt_ops
            .fetch_add(1, Ordering::Relaxed);
        Self::apply_rtt(self.config.put_rtt).await;
        self.inner.copy_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn get_ranges_records_physical_segments_and_admitted_rtt_ops() {
        let store = CalibratedSpacesStore::new(CalibratedSpacesConfig::zero_rtt_cpu_profile(4));
        let path = Path::from("v1/tenants/t1/indexes/11111111-2222-4333-8444-000000000001/obj.bin");
        let payload = Bytes::from(vec![0x5Au8; 1024]);
        store
            .put(&path, PutPayload::from_bytes(payload))
            .await
            .unwrap();
        store.telemetry().reset();

        let slices = store
            .get_ranges(&path, &[0..64, 128..192, 256..320, 512..640])
            .await
            .unwrap();
        assert_eq!(slices.len(), 4);

        let snap = store.telemetry().snapshot();
        assert_eq!(snap.get_calls, 0);
        assert_eq!(snap.get_range_calls, 0);
        assert_eq!(snap.get_ranges_calls, 1);
        assert_eq!(snap.get_ranges_segments, 4);
        assert!(snap.admitted_rtt_ops >= 1);
        assert_eq!(snap.admitted_rtt_ops, 1);
        assert_eq!(snap.total_get_ops(), 1);
        assert_eq!(snap.physical_get_ops(), 4);
    }

    #[tokio::test(start_paused = true)]
    async fn parallel_vs_serial_get_ranges_distinguish_admitted_rtt_ops_from_wall_clock() {
        let mut cfg = CalibratedSpacesConfig::zero_rtt_cpu_profile(4);
        cfg.get_rtt = Duration::from_millis(25);
        cfg.max_rps_per_bucket = Some(10_000.0);
        cfg.rps_burst_per_bucket = Some(1_000.0);
        let store = CalibratedSpacesStore::new(cfg);
        let path = Path::from("v1/tenants/t1/indexes/11111111-2222-4333-8444-000000000001/obj.bin");
        let payload = Bytes::from(vec![0x5Au8; 1024]);
        store
            .put(&path, PutPayload::from_bytes(payload))
            .await
            .unwrap();
        let ranges = [0..64, 128..192, 256..320, 512..640];

        store.telemetry().reset();
        let par_start = tokio::time::Instant::now();
        let par_results =
            futures::future::join_all((0..4).map(|_| store.get_ranges(&path, &ranges))).await;
        let par_elapsed = par_start.elapsed();
        for res in par_results {
            assert_eq!(res.unwrap().len(), 4);
        }
        let par_snap = store.telemetry().snapshot();
        assert_eq!(par_snap.admitted_rtt_ops, 4);
        assert_eq!(par_snap.physical_get_ops(), 16);
        assert_eq!(par_snap.peak_in_flight, 4);
        assert_eq!(par_elapsed, Duration::from_millis(25));

        store.telemetry().reset();
        let ser_start = tokio::time::Instant::now();
        for _ in 0..4 {
            assert_eq!(store.get_ranges(&path, &ranges).await.unwrap().len(), 4);
        }
        let ser_elapsed = ser_start.elapsed();
        let ser_snap = store.telemetry().snapshot();
        assert_eq!(ser_snap.admitted_rtt_ops, 4);
        assert_eq!(ser_snap.physical_get_ops(), 16);
        assert_eq!(ser_snap.peak_in_flight, 1);
        assert_eq!(ser_elapsed, Duration::from_millis(100));
    }
}
