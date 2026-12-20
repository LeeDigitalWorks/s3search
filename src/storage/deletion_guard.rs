//! Composition-owned recovery fencing at the actual engine deletion boundary.
use super::{BlobStore, PlaintextRangeTarget, PrefixListingPage, PreparedBlob, UploadedObject};
use crate::{
    Result,
    metadata::Metadata,
    model::{IndexId, ObjectRef},
};
use async_trait::async_trait;
use bytes::Bytes;
use std::sync::Arc;

struct DeleteGuard {
    metadata: Arc<dyn Metadata>,
    inner: Arc<dyn BlobStore>,
}

#[async_trait]
impl BlobStore for DeleteGuard {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn put_with_range_descriptor(&self, key: &str, bytes: Bytes) -> Result<UploadedObject> {
        self.inner.put_with_range_descriptor(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.inner.get(reference).await
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.inner.get_plaintext_ranges(reference, ranges).await
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.inner
            .get_plaintext_ranges_with_descriptor(target, ranges)
            .await
    }

    fn max_concurrent_range_batches(&self) -> usize {
        self.inner.max_concurrent_range_batches()
    }

    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        self.inner.prepare_put(key, payload).await
    }

    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        self.inner.put_prepared(prepared).await
    }

    async fn put_prepared_with_range_descriptor(
        &self,
        prepared: PreparedBlob,
    ) -> Result<UploadedObject> {
        self.inner
            .put_prepared_with_range_descriptor(prepared)
            .await
    }

    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        // Ticket creation/advancement and Root-backed holds share the durable
        // Root CAS. Re-read the authoritative Root at the deletion boundary;
        // a planner receipt or prior no-hold read is not deletion authority.
        self.metadata.ensure_deletion_allowed(id).await?;
        self.inner.delete(id, reference).await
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

    async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        self.inner.read_cas_bytes(key).await
    }

    async fn cas_put_bytes(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<()> {
        self.inner.cas_put_bytes(key, bytes, expected_etag).await
    }

    async fn list_freshness_bitmaps(
        &self,
        prefix: &str,
        after: Option<&str>,
        max_entries: usize,
    ) -> Result<PrefixListingPage> {
        self.inner
            .list_freshness_bitmaps(prefix, after, max_entries)
            .await
    }

    async fn delete_freshness_bitmap_orphan(
        &self,
        tenant: &str,
        logical_index: &str,
        key: &str,
        now_ms: u64,
        last_modified_ms: u64,
    ) -> Result<()> {
        self.inner
            .delete_freshness_bitmap_orphan(tenant, logical_index, key, now_ms, last_modified_ms)
            .await
    }
}

pub(crate) fn with_guard(
    metadata: &Arc<dyn Metadata>,
    inner: Arc<dyn BlobStore>,
) -> Arc<dyn BlobStore> {
    Arc::new(DeleteGuard {
        metadata: metadata.clone(),
        inner,
    })
}
