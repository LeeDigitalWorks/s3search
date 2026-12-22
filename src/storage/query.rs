//! Read-only storage adapters for protected snapshot execution.
use crate::{
    Error, Result,
    model::ObjectRef,
    storage::{BlobStore, PlaintextRangeTarget, PreparedBlob, UploadedObject},
};
use async_trait::async_trait;
use bytes::Bytes;
use s3v_query::{
    QueryError,
    snapshot::{QueryRouteWork, SnapshotRead, SnapshotReadRef},
};
use tokio::time::{Instant, timeout_at};

tokio::task_local! {
    pub(crate) static VECTOR_QUERY_REQUEST_DEADLINE: Instant;
}

/// Explicit captured read deadline + storage [`s3v_objstore::IoContext`] + CPU tenant + optional `EXPLAIN` collector propagated across spawns.
#[derive(Clone, Default)]
pub(crate) struct ReadContext {
    pub(crate) deadline: Option<Instant>,
    pub(crate) io: s3v_objstore::IoContext,
    pub(crate) cpu_tenant: Option<std::sync::Arc<str>>,
    pub(crate) cpu_contention: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub(crate) io_contention: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pub(crate) explain: Option<std::sync::Arc<s3v_query::snapshot::QueryExplainCollector>>,
}

struct ExplainPhysicalIoObserver(std::sync::Arc<s3v_query::snapshot::QueryExplainCollector>);

impl s3v_objstore::PhysicalIoObserver for ExplainPhysicalIoObserver {
    #[inline]
    fn begin_get(&self, key: &str) -> u8 {
        let family =
            s3v_query::snapshot::IoFamily::from_label(crate::read_trace::object_family(key));
        self.0.record_io_attempt(family);
        family.tag()
    }

    #[inline]
    fn add_get_bytes(&self, tag: u8, bytes: u64) {
        self.0
            .record_io_stored_bytes(s3v_query::snapshot::IoFamily::from_tag(tag), bytes);
    }

    #[inline]
    fn finish_get(&self, tag: u8, succeeded: bool) {
        self.0
            .record_io_finish(s3v_query::snapshot::IoFamily::from_tag(tag), succeeded);
    }

    #[inline]
    fn record_disk_cache_hit(&self, _key: &str) {
        self.0.record_disk_cache_hit();
    }
}

/// Scope both query `EXPLAIN` collection and physical backend I/O attribution to `fut`.
pub(crate) async fn scope_explain<F: Future>(
    collector: std::sync::Arc<s3v_query::snapshot::QueryExplainCollector>,
    fut: F,
) -> F::Output {
    let observer: std::sync::Arc<dyn s3v_objstore::PhysicalIoObserver> =
        std::sync::Arc::new(ExplainPhysicalIoObserver(std::sync::Arc::clone(&collector)));
    s3v_objstore::with_physical_io_observer(
        observer,
        s3v_query::snapshot::explain::scope(collector, fut),
    )
    .await
}

impl ReadContext {
    pub(crate) fn capture() -> Self {
        Self {
            deadline: VECTOR_QUERY_REQUEST_DEADLINE.try_with(|d| *d).ok(),
            io: s3v_objstore::IoContext::capture(),
            cpu_tenant: s3v_query::snapshot::current_cpu_tenant(),
            cpu_contention: s3v_query::snapshot::current_cpu_contention_tracker(),
            io_contention: s3v_objstore::current_io_contention_tracker(),
            explain: s3v_query::snapshot::explain::capture(),
        }
    }

    pub(crate) async fn scope<T>(self, future: impl Future<Output = T> + Send) -> T {
        let cpu_tenant = self.cpu_tenant;
        let cpu_contention = self.cpu_contention;
        let io_contention = self.io_contention;
        let inner = s3v_objstore::with_optional_io_contention_tracker(
            io_contention,
            s3v_query::snapshot::with_optional_cpu_tenant(
                cpu_tenant,
                s3v_query::snapshot::with_optional_cpu_contention_tracker(cpu_contention, future),
            ),
        );
        match (self.deadline, self.explain) {
            (Some(deadline), Some(explain)) => {
                scope_explain(
                    explain,
                    Box::pin(async move {
                        VECTOR_QUERY_REQUEST_DEADLINE
                            .scope(deadline, self.io.scope(inner))
                            .await
                    }),
                )
                .await
            }
            (Some(deadline), None) => {
                VECTOR_QUERY_REQUEST_DEADLINE
                    .scope(deadline, self.io.scope(inner))
                    .await
            }
            (None, Some(explain)) => {
                scope_explain(explain, Box::pin(async move { self.io.scope(inner).await })).await
            }
            (None, None) => self.io.scope(inner).await,
        }
    }
}

pub(crate) struct DeadlineQueryStore<'a> {
    pub(crate) store: &'a dyn BlobStore,
    pub(crate) deadline: Instant,
    #[cfg(test)]
    pub(crate) posting_wait: std::time::Duration,
}

pub(crate) fn check_query_deadline(deadline: Instant) -> Result<()> {
    if Instant::now() >= deadline {
        return Err(query_deadline_error());
    }
    Ok(())
}

pub(crate) fn query_deadline_error() -> Error {
    Error::Dependency("query deadline exceeded".into())
}

#[async_trait]
impl BlobStore for DeadlineQueryStore<'_> {
    async fn put(&self, _: &str, _: Bytes) -> Result<ObjectRef> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }

    async fn put_with_range_descriptor(&self, _: &str, _: Bytes) -> Result<UploadedObject> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }

    async fn put_prepared_with_range_descriptor(&self, _: PreparedBlob) -> Result<UploadedObject> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        check_query_deadline(self.deadline)?;
        let mut traced = crate::read_trace::start_object_read(&reference.key);
        let read = self.store.get(reference);
        #[cfg(test)]
        let read = async {
            if !self.posting_wait.is_zero()
                && crate::read_trace::object_family(&reference.key) == "posting"
            {
                s3v_objstore::with_snapshot_pending_wait(self.posting_wait, read).await
            } else {
                read.await
            }
        };
        let bytes = timeout_at(self.deadline, read)
            .await
            .map_err(|_| query_deadline_error())?
            .inspect_err(|error| {
                if matches!(error, Error::Capacity(reason) if reason == "storage pending operation limit") {
                    crate::read_trace::pending_get(&reference.key);
                }
            })?;
        check_query_deadline(self.deadline)?;
        if let Some(trace) = traced.as_mut() {
            trace.success(reference.bytes, bytes.len());
        }
        if s3v_query::snapshot::explain::is_active() {
            let family = s3v_query::snapshot::IoFamily::from_label(
                crate::read_trace::object_family(&reference.key),
            );
            s3v_query::snapshot::explain::record_returned_bytes(family, bytes.len() as u64);
        }
        Ok(bytes)
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.get_plaintext_ranges_with_descriptor(PlaintextRangeTarget::new(reference), ranges)
            .await
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        check_query_deadline(self.deadline)?;
        let result = timeout_at(
            self.deadline,
            self.store
                .get_plaintext_ranges_with_descriptor(target, ranges),
        )
        .await
        .map_err(|_| query_deadline_error());
        let slices = match result {
            Ok(Ok(slices)) => slices,
            Ok(Err(error)) => {
                if matches!(&error, Error::Capacity(reason) if reason == "storage pending operation limit")
                {
                    crate::read_trace::pending_get(&target.reference.key);
                }
                return Err(error);
            }
            Err(error) => {
                return Err(error);
            }
        };
        if s3v_query::snapshot::explain::is_active() {
            let family = s3v_query::snapshot::IoFamily::from_label(
                crate::read_trace::object_family(&target.reference.key),
            );
            let returned = slices
                .iter()
                .fold(0u64, |acc, s| acc.saturating_add(s.len() as u64));
            s3v_query::snapshot::explain::record_returned_bytes(family, returned);
        }
        check_query_deadline(self.deadline)?;
        Ok(slices)
    }

    fn max_concurrent_range_batches(&self) -> usize {
        self.store.max_concurrent_range_batches()
    }

    async fn read_global_tree_head(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        check_query_deadline(self.deadline)?;
        let result = timeout_at(self.deadline, self.store.read_global_tree_head(key))
            .await
            .map_err(|_| query_deadline_error())??;
        check_query_deadline(self.deadline)?;
        Ok(result)
    }

    async fn cas_put_global_tree_head(
        &self,
        _: &str,
        _: Bytes,
        _: Option<&str>,
    ) -> Result<ObjectRef> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }
}

/// Forward the original Root BlobStore read path, retaining its concrete Root
/// Error—including ObjectStorage, JSON and Corrupt—as a typed query source.
pub(crate) struct RootQueryStore<'a> {
    store: &'a dyn BlobStore,
    work: Option<&'a QueryRouteWork>,
}

impl<'a> RootQueryStore<'a> {
    pub(crate) fn new(store: &'a dyn BlobStore) -> Self {
        Self { store, work: None }
    }

    pub(crate) fn with_route_work(mut self, work: Option<&'a QueryRouteWork>) -> Self {
        self.work = work;
        self
    }
}

#[async_trait]
impl SnapshotRead for RootQueryStore<'_> {
    async fn get(&self, reference: &ObjectRef) -> s3v_query::Result<Bytes> {
        if let Some(work) = self.work {
            work.start_object_get();
        }
        let bytes = self
            .store
            .get(reference)
            .await
            .map_err(QueryError::backend)?;
        if let Some(work) = self.work {
            work.complete_object_get(reference);
        }
        Ok(bytes)
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> s3v_query::Result<Vec<Bytes>> {
        self.get_plaintext_ranges_with_descriptor(reference, None, ranges)
            .await
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        reference: &ObjectRef,
        descriptor: Option<&s3v_format::EnvelopeRangeDescriptor>,
        ranges: &[std::ops::Range<u64>],
    ) -> s3v_query::Result<Vec<Bytes>> {
        if let Some(work) = self.work {
            work.start_object_get();
        }
        let slices = self
            .store
            .get_plaintext_ranges_with_descriptor(
                PlaintextRangeTarget::with_checkpoint_descriptor(reference, descriptor),
                ranges,
            )
            .await
            .map_err(QueryError::backend)?;
        if let Some(work) = self.work {
            let bytes: u64 = slices.iter().map(|s| s.len() as u64).sum();
            work.complete_object_range_get(bytes);
        }
        Ok(slices)
    }

    fn max_concurrent_range_batches(&self) -> usize {
        self.store.max_concurrent_range_batches()
    }

    fn route_work(&self) -> Option<&QueryRouteWork> {
        self.work
    }
}

/// Reuse the existing root checkpoint readers with the narrow query read port.
/// There are deliberately no write, prepared-upload, publication or deletion
/// capabilities on either adapter, and no independent object/store ownership.
pub(crate) struct QueryStore<'a>(SnapshotReadRef<'a>);

impl<'a> QueryStore<'a> {
    pub(crate) fn new(store: SnapshotReadRef<'a>) -> Self {
        Self(store)
    }
}

#[async_trait]
impl BlobStore for QueryStore<'_> {
    async fn put(&self, _: &str, _: Bytes) -> Result<ObjectRef> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }

    async fn put_with_range_descriptor(&self, _: &str, _: Bytes) -> Result<UploadedObject> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }

    async fn put_prepared_with_range_descriptor(&self, _: PreparedBlob) -> Result<UploadedObject> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.0.get(reference).await.map_err(Error::from)
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.0
            .get_plaintext_ranges(reference, ranges)
            .await
            .map_err(Error::from)
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        if target.descriptor.is_some()
            && target.descriptor_provenance
                != crate::storage::RangeDescriptorProvenance::AuthenticatedCheckpoint
        {
            return Err(Error::Corrupt(
                "query range descriptor requires authenticated checkpoint provenance".into(),
            ));
        }
        self.0
            .get_plaintext_ranges_with_descriptor(target.reference, target.descriptor, ranges)
            .await
            .map_err(Error::from)
    }

    fn max_concurrent_range_batches(&self) -> usize {
        self.0.max_concurrent_range_batches()
    }

    async fn delete(&self, _: &crate::model::IndexId, _: &ObjectRef) -> Result<()> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }

    async fn cas_put_global_tree_head(
        &self,
        _: &str,
        _: Bytes,
        _: Option<&str>,
    ) -> Result<ObjectRef> {
        Err(Error::Invalid("read-only query checkpoint store".into()))
    }
}

#[cfg(test)]
mod deadline_tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        time::Duration,
    };

    struct NonYieldingStore(AtomicUsize);

    #[async_trait]
    impl BlobStore for NonYieldingStore {
        async fn put(&self, _: &str, _: Bytes) -> Result<ObjectRef> {
            unreachable!()
        }

        async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
            self.0.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(150));
            Ok(Bytes::from_static(b"late"))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn posting_wait_shares_capacity_and_obeys_the_query_deadline() {
        use crate::storage::ObjectStoreBlob;
        use object_store::memory::InMemory;
        use std::sync::Arc;

        let blobs = ObjectStoreBlob::new(Arc::new(InMemory::new()));
        let bytes = Bytes::from_static(b"page");
        let page = blobs
            .put(
                "v1/tenants/t/indexes/i/checkpoints/c/packed-centroids/1",
                bytes.clone(),
            )
            .await
            .unwrap();
        let wal = blobs
            .put("v1/tenants/t/indexes/i/wal/slots/1", bytes.clone())
            .await
            .unwrap();
        let io = blobs.io_budget();
        let all_pending = io
            .pending_owner()
            .acquire_many_owned(io.capacity().1 as u32)
            .await
            .unwrap();
        let query = DeadlineQueryStore {
            store: &blobs,
            deadline: Instant::now() + Duration::from_secs(1),
            posting_wait: Duration::from_millis(20),
        };
        assert!(matches!(query.get(&wal).await, Err(Error::Capacity(_))));
        let mut waiting = Box::pin(query.get(&page));
        assert!(futures::poll!(&mut waiting).is_pending());
        let short = DeadlineQueryStore {
            deadline: Instant::now() + Duration::from_millis(2),
            ..query
        };
        assert!(
            matches!(short.get(&page).await, Err(Error::Dependency(reason)) if reason == "query deadline exceeded")
        );
        let mut replacement = Box::pin(query.get(&page));
        assert!(futures::poll!(&mut replacement).is_pending());
        assert!(matches!(query.get(&page).await, Err(Error::Capacity(_))));
        drop(all_pending);
        assert_eq!(waiting.await.unwrap(), bytes);
        assert_eq!(replacement.await.unwrap(), bytes);
        assert_eq!(io.available_pending(), io.capacity().1);
    }

    #[tokio::test]
    async fn a_non_yielding_read_cannot_return_late_or_start_the_next_get() {
        let inner = NonYieldingStore(AtomicUsize::new(0));
        let store = DeadlineQueryStore {
            store: &inner,
            posting_wait: Duration::ZERO,
            deadline: Instant::now() + Duration::from_millis(50),
        };
        let object = ObjectRef {
            key: "synthetic-test-object".into(),
            bytes: 1,
            sha256: String::new(),
        };
        for _ in 0..2 {
            assert!(matches!(
                store.get(&object).await,
                Err(Error::Dependency(message)) if message == "query deadline exceeded"
            ));
        }
        assert_eq!(inner.0.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn read_context_propagates_deadline_and_io_owner_across_spawn() {
        let deadline = Instant::now() + Duration::from_secs(5);
        let observed = s3v_objstore::with_io_owner(
            s3v_objstore::IoOwner::HotQuery,
            VECTOR_QUERY_REQUEST_DEADLINE.scope(deadline, async {
                let ctx = ReadContext::capture();
                tokio::spawn(ctx.scope(async {
                    (
                        VECTOR_QUERY_REQUEST_DEADLINE.try_with(|d| *d).ok(),
                        s3v_objstore::current_io_owner(),
                    )
                }))
                .await
                .unwrap()
            }),
        )
        .await;
        assert_eq!(observed.0, Some(deadline));
        assert_eq!(observed.1, Some(s3v_objstore::IoOwner::HotQuery));
    }

    #[tokio::test]
    async fn read_context_propagates_io_tenant_across_spawn() {
        let tenant: std::sync::Arc<str> = std::sync::Arc::from("iso-quiet");
        let observed = s3v_objstore::with_io_tenant(
            tenant.clone(),
            s3v_query::snapshot::with_cpu_tenant(tenant.clone(), async {
                let ctx = ReadContext::capture();
                tokio::spawn(ctx.scope(async {
                    (
                        s3v_objstore::current_io_tenant(),
                        s3v_query::snapshot::current_cpu_tenant(),
                    )
                }))
                .await
                .unwrap()
            }),
        )
        .await;
        assert_eq!(observed.0.as_deref(), Some("iso-quiet"));
        assert_eq!(observed.1.as_deref(), Some("iso-quiet"));
    }
}
